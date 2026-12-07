"""Deep models with a scikit-learn style API: MLP, GRU, LSTM, ALSTM, TCN, Transformer.

``TorchRegressor`` / ``TorchClassifier`` implement ``fit(X, y, sample_weight=None)``,
``predict`` (and ``predict_proba`` / ``classes_`` for the classifier), so they drop into
:func:`vietquant.ml.fit_predict_walk_forward` through :func:`torch_factory` or
``model_factory("gru", step_len=20, n_features=6)``.  The sequence models read the
``(N, step_len * n_features)`` time-major matrix of
:meth:`vietquant.ml.datasets.TSDataset.to_flat_panel`
(or a 3-D ``(N, T, F)`` array) and reshape it; ``mlp`` uses the flat matrix as is.

Training is deterministic for a fixed ``seed``: weights, dropout and batch order draw from a
generator seeded in ``fit`` and the global torch RNG is restored afterwards.  Early stopping
uses a validation split carved from the *end* of the training rows handed to ``fit`` (rows come
in time order from the walk-forward, so the newest ``val_fraction`` of the train window is
held out, optionally separated by ``val_gap`` unused rows); the best-validation weights are
restored.  Test rows are never seen.  Features and (for regression) the target are
standardised with statistics of the fitted part only.

Needs PyTorch (``vietquant[drl]``), imported lazily.  Limits: CPU, one process; no
cross-sectional or graph models (GATs, TRA, HIST); on the small VN universes these models
rarely beat gradient boosting [inference, not benchmarked here].
"""

from __future__ import annotations

import math
from typing import Any

from vietquant.ml.models import ModelFactory, _import, models

ARCHITECTURES = ("mlp", "gru", "lstm", "alstm", "tcn", "transformer")
TORCH_MODELS = (*ARCHITECTURES, *(f"{a}_clf" for a in ARCHITECTURES))


def _torch() -> Any:
    return _import("torch", "torch")


def _build_net(torch: Any, arch: str, n_features: int, step_len: int, cfg: dict[str, Any]) -> Any:
    """The ``nn.Module`` for ``arch``: maps ``(N, T, F)`` (``mlp``: ``(N, T*F)``) to ``(N,)``."""
    nn = torch.nn
    hidden, layers, dropout = cfg["hidden"], cfg["layers"], cfg["dropout"]
    rnn_drop = dropout if layers > 1 else 0.0

    class MLP(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            blocks: list[Any] = []
            width = n_features * step_len
            for _ in range(layers):
                blocks += [nn.Linear(width, hidden), nn.ReLU(), nn.Dropout(dropout)]
                width = hidden
            self.body = nn.Sequential(*blocks)
            self.head = nn.Linear(width, 1)

        def forward(self, x: Any) -> Any:
            return self.head(self.body(x.reshape(x.shape[0], -1))).squeeze(-1)

    class Recurrent(nn.Module):
        def __init__(self, cell: Any, attention: bool) -> None:
            super().__init__()
            self.rnn = cell(
                n_features, hidden, num_layers=layers, dropout=rnn_drop, batch_first=True
            )
            self.attention = attention
            if attention:
                self.att = nn.Sequential(
                    nn.Linear(hidden, max(hidden // 2, 1)),
                    nn.Tanh(),
                    nn.Dropout(dropout),
                    nn.Linear(max(hidden // 2, 1), 1, bias=False),
                )
            self.head = nn.Linear(hidden * (2 if attention else 1), 1)

        def forward(self, x: Any) -> Any:
            out, _ = self.rnn(x)
            last = out[:, -1, :]
            if self.attention:
                weights = torch.softmax(self.att(out), dim=1)
                last = torch.cat([last, (out * weights).sum(dim=1)], dim=-1)
            return self.head(last).squeeze(-1)

    class Block(nn.Module):
        def __init__(self, c_in: int, c_out: int, dilation: int) -> None:
            super().__init__()
            k = cfg["kernel_size"]
            self.trim = (k - 1) * dilation
            self.c1 = nn.Conv1d(c_in, c_out, k, padding=self.trim, dilation=dilation)
            self.c2 = nn.Conv1d(c_out, c_out, k, padding=self.trim, dilation=dilation)
            self.drop = nn.Dropout(dropout)
            self.skip = nn.Conv1d(c_in, c_out, 1) if c_in != c_out else nn.Identity()

        def forward(self, x: Any) -> Any:  # causal: drop the right-hand padding
            y = self.drop(torch.relu(self.c1(x)[..., : x.shape[-1]]))
            y = self.drop(torch.relu(self.c2(y)[..., : x.shape[-1]]))
            return torch.relu(y + self.skip(x))

    class TCN(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            chans = [n_features] + [hidden] * layers
            self.blocks = nn.Sequential(
                *[Block(chans[i], chans[i + 1], 2**i) for i in range(layers)]
            )
            self.head = nn.Linear(hidden, 1)

        def forward(self, x: Any) -> Any:
            y = self.blocks(x.transpose(1, 2))
            return self.head(y[:, :, -1]).squeeze(-1)

    class Transformer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            if hidden % cfg["nhead"]:
                raise ValueError("hidden must be divisible by nhead")
            self.embed = nn.Linear(n_features, hidden)
            position = torch.arange(step_len, dtype=torch.float32).unsqueeze(1)
            div = torch.exp(
                torch.arange(0, hidden, 2, dtype=torch.float32) * (-math.log(10000.0) / hidden)
            )
            pe = torch.zeros(step_len, hidden)
            pe[:, 0::2] = torch.sin(position * div)
            pe[:, 1::2] = torch.cos(position * div)[:, : hidden // 2]
            self.register_buffer("pe", pe)
            layer = nn.TransformerEncoderLayer(
                hidden, cfg["nhead"], hidden * 2, dropout, batch_first=True
            )
            self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
            self.head = nn.Linear(hidden, 1)

        def forward(self, x: Any) -> Any:
            y = self.encoder(self.embed(x) + self.pe)
            return self.head(y[:, -1, :]).squeeze(-1)

    if arch == "mlp":
        return MLP()
    if arch == "gru":
        return Recurrent(nn.GRU, False)
    if arch == "lstm":
        return Recurrent(nn.LSTM, False)
    if arch == "alstm":
        return Recurrent(nn.LSTM, True)
    if arch == "tcn":
        return TCN()
    return Transformer()


class _TorchEstimator:
    """Shared fit/predict machinery; use :class:`TorchRegressor` / :class:`TorchClassifier`."""

    _classification = False

    def __init__(
        self,
        arch: str = "gru",
        *,
        step_len: int = 1,
        n_features: int | None = None,
        hidden: int = 32,
        layers: int = 2,
        dropout: float = 0.1,
        nhead: int = 2,
        kernel_size: int = 3,
        epochs: int = 50,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        batch_size: int = 256,
        patience: int = 5,
        val_fraction: float = 0.2,
        val_gap: int = 0,
        seed: int = 0,
    ) -> None:
        if arch not in ARCHITECTURES:
            raise ValueError(
                f"unknown architecture {arch!r}; choose from {', '.join(ARCHITECTURES)}"
            )
        for key, value, low in (
            ("step_len", step_len, 1),
            ("hidden", hidden, 1),
            ("layers", layers, 1),
            ("nhead", nhead, 1),
            ("kernel_size", kernel_size, 1),
            ("epochs", epochs, 1),
            ("batch_size", batch_size, 1),
            ("patience", patience, 1),
            ("val_gap", val_gap, 0),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < low:
                raise ValueError(f"{key} must be an integer >= {low}")
        if n_features is not None and (
            isinstance(n_features, bool) or not isinstance(n_features, int) or n_features < 1
        ):
            raise ValueError("n_features must be a positive integer")
        if not (0.0 <= val_fraction < 1.0):
            raise ValueError("val_fraction must lie in [0, 1)")
        if not (0.0 <= dropout < 1.0):
            raise ValueError("dropout must lie in [0, 1)")
        if not (math.isfinite(lr) and lr > 0 and math.isfinite(weight_decay) and weight_decay >= 0):
            raise ValueError("lr must be positive and weight_decay >= 0")
        if arch == "transformer" and hidden % nhead:
            raise ValueError("hidden must be divisible by nhead")
        self.arch, self.step_len, self.n_features = arch, step_len, n_features
        self.hidden, self.layers, self.dropout = hidden, layers, dropout
        self.nhead, self.kernel_size = nhead, kernel_size
        self.epochs, self.lr, self.weight_decay = epochs, lr, weight_decay
        self.batch_size, self.patience = batch_size, patience
        self.val_fraction, self.val_gap, self.seed = val_fraction, val_gap, seed

    # ---------------------------------------------------------------- helpers

    def _cfg(self) -> dict[str, Any]:
        return {
            "hidden": self.hidden,
            "layers": self.layers,
            "dropout": self.dropout,
            "nhead": self.nhead,
            "kernel_size": self.kernel_size,
        }

    def _shape(self, np: Any, X: Any) -> Any:
        X = np.asarray(X, dtype=np.float32)
        if X.ndim == 3:
            if X.shape[1] != self.step_len and self.step_len != 1:
                raise ValueError(f"X has {X.shape[1]} steps, step_len is {self.step_len}")
            return X
        if X.ndim != 2:
            raise ValueError("X must be 2-D (N, step_len * n_features) or 3-D (N, T, F)")
        if self.arch == "mlp" and self.step_len == 1 and self.n_features is None:
            return X.reshape(len(X), 1, X.shape[1])
        n_features = self.n_features or X.shape[1] // self.step_len
        if n_features * self.step_len != X.shape[1]:
            raise ValueError(
                f"X has {X.shape[1]} columns, expected step_len * n_features = "
                f"{self.step_len * n_features}"
            )
        return X.reshape(len(X), self.step_len, n_features)

    def _network(self, torch: Any) -> Any:
        net = getattr(self, "_net", None)
        if net is None:
            net = _build_net(torch, self.arch, self.n_features_, self.step_len_, self._cfg())
            net.load_state_dict({k: torch.as_tensor(v) for k, v in self.state_.items()})
            net.eval()
            self._net = net
        return net

    def __getstate__(self) -> dict[str, Any]:
        state = dict(self.__dict__)
        state.pop("_net", None)
        return state

    # ---------------------------------------------------------------- fit / predict

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> _TorchEstimator:
        torch = _torch()
        np = _import("numpy", "numpy")
        X = self._shape(np, X)
        y = np.asarray(y, dtype=np.float64).ravel()
        if len(X) != len(y) or len(y) < 4:
            raise ValueError("need matching X and y with at least 4 rows")
        w = None if sample_weight is None else np.asarray(sample_weight, dtype=np.float64).ravel()
        if w is not None and (len(w) != len(y) or (w < 0).any() or not np.isfinite(w).all()):
            raise ValueError("sample_weight must be finite, >= 0, one per row")
        self.n_features_, self.step_len_ = int(X.shape[2]), int(X.shape[1])
        if self._classification:
            self.classes_ = np.unique(y)
            if len(self.classes_) == 1:
                self.state_ = {}
                self._net = None
                return self
            if not np.isin(y, (0.0, 1.0)).all():
                raise ValueError("classification labels must be 0/1")
        n = len(y)
        n_val = int(n * self.val_fraction)
        n_fit = n - n_val - (self.val_gap if n_val else 0)
        if n_fit < 2:
            n_val, n_fit = 0, n
        fit_x, fit_y = X[:n_fit], y[:n_fit]
        fit_w = None if w is None else w[:n_fit]
        val = (
            (X[n - n_val :], y[n - n_val :], None if w is None else w[n - n_val :])
            if n_val
            else None
        )
        self.x_mean_ = fit_x.reshape(-1, X.shape[2]).mean(axis=0)
        x_std = fit_x.reshape(-1, X.shape[2]).std(axis=0)
        self.x_std_ = np.where(x_std > 0, x_std, 1.0).astype(np.float32)
        self.y_mean_, self.y_std_ = 0.0, 1.0
        if not self._classification:
            self.y_mean_ = float(fit_y.mean())
            std = float(fit_y.std())
            self.y_std_ = std if std > 0 else 1.0

        def prep(a: Any, b: Any, c: Any) -> tuple[Any, Any, Any]:
            xt = torch.as_tensor(((a - self.x_mean_) / self.x_std_).astype(np.float32))
            yt = torch.as_tensor(((b - self.y_mean_) / self.y_std_).astype(np.float32))
            wt = None if c is None else torch.as_tensor(c.astype(np.float32))
            return xt, yt, wt

        tx, ty, tw = prep(fit_x, fit_y, fit_w)
        vx = vy = vw = None
        if val is not None:
            vx, vy, vw = prep(*val)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(self.seed)
            gen = torch.Generator().manual_seed(self.seed)
            net = _build_net(torch, self.arch, self.n_features_, self.step_len_, self._cfg())
            opt = torch.optim.Adam(net.parameters(), lr=self.lr, weight_decay=self.weight_decay)

            def loss_of(pred: Any, target: Any, weight: Any) -> Any:
                if self._classification:
                    per = torch.nn.functional.binary_cross_entropy_with_logits(
                        pred, target, reduction="none"
                    )
                else:
                    per = (pred - target) ** 2
                if weight is None:
                    return per.mean()
                total = weight.sum()
                return (per * weight).sum() / total if total > 0 else per.mean()

            best, best_state, stale = math.inf, None, 0
            self.epochs_run_ = 0
            for _ in range(self.epochs):
                net.train()
                order = torch.randperm(len(tx), generator=gen)
                for start in range(0, len(order), self.batch_size):
                    idx = order[start : start + self.batch_size]
                    opt.zero_grad()
                    loss = loss_of(net(tx[idx]), ty[idx], None if tw is None else tw[idx])
                    loss.backward()
                    opt.step()
                self.epochs_run_ += 1
                if vx is None:
                    continue
                net.eval()
                with torch.no_grad():
                    score = float(loss_of(net(vx), vy, vw))
                if score < best - 1e-12:
                    best, stale = score, 0
                    best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
                else:
                    stale += 1
                    if stale >= self.patience:
                        break
            if best_state is not None:
                net.load_state_dict(best_state)
            self.best_val_loss_ = None if vx is None else best
        net.eval()
        self.state_ = {k: v.detach().cpu().numpy() for k, v in net.state_dict().items()}
        self._net = net
        return self

    def _raw(self, X: Any) -> Any:
        torch = _torch()
        np = _import("numpy", "numpy")
        if not hasattr(self, "n_features_"):
            raise ValueError("model is not fitted")
        X = self._shape(np, X)
        if not self.state_:
            return None
        net = self._network(torch)
        z = torch.as_tensor(((X - self.x_mean_) / self.x_std_).astype(np.float32))
        with torch.no_grad():
            return net(z).numpy().astype(np.float64)


class TorchRegressor(_TorchEstimator):
    """Deep regressor (MSE on the standardised target); ``predict`` returns label units."""

    def predict(self, X: Any) -> Any:
        raw = self._raw(X)
        return raw * self.y_std_ + self.y_mean_


class TorchClassifier(_TorchEstimator):
    """Deep binary classifier (logistic loss) with ``predict_proba`` and ``classes_``."""

    _classification = True

    def predict_proba(self, X: Any) -> Any:
        np = _import("numpy", "numpy")
        raw = self._raw(X)
        if raw is None:
            return np.ones((len(self._shape(np, X)), 1))
        p1 = 1.0 / (1.0 + np.exp(-raw))
        return np.column_stack([1.0 - p1, p1])

    def predict(self, X: Any) -> Any:
        proba = self.predict_proba(X)
        return self.classes_[proba.argmax(axis=1)]


def torch_factory(name: str, **params: Any) -> ModelFactory:
    """Factory for a deep model: ``mlp, gru, lstm, alstm, tcn, transformer`` (regression) or the
    same with a ``_clf`` suffix (binary classification; needs a 0/1 label).

    ``params`` are the keyword arguments of :class:`TorchRegressor` / :class:`TorchClassifier`
    (``step_len``, ``n_features``, ``hidden``, ``layers``, ``dropout``, ``epochs``, ``lr``,
    ``batch_size``, ``patience``, ``val_fraction``, ``val_gap``, ``seed`` ...).  PyTorch is
    imported eagerly so a missing extra fails here.
    """
    if name not in TORCH_MODELS:
        raise ValueError(f"unknown torch model {name!r}; choose from {', '.join(TORCH_MODELS)}")
    models.require_enabled(name)
    _torch()
    classification = name.endswith("_clf")
    arch = name.removesuffix("_clf")
    cls = TorchClassifier if classification else TorchRegressor
    try:
        cls(arch, **params)
    except TypeError as exc:
        raise ValueError(f"invalid parameters for {name}: {exc}") from None
    return lambda: cls(arch, **params)


__all__ = [
    "ARCHITECTURES",
    "TORCH_MODELS",
    "TorchClassifier",
    "TorchRegressor",
    "torch_factory",
]
