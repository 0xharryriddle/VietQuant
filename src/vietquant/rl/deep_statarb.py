"""Deep statistical arbitrage with a CNN-transformer allocator (``[drl]`` extra).

After Guijarro-Ordonez, Pelger and Zanotti, "Deep Learning Statistical Arbitrage",
*Management Science* 72(9), 2026.  The paper learns the trading signal and the allocation
jointly instead of fitting an Ornstein–Uhlenbeck model and thresholding it:

1. residual returns of a PCA factor model, estimated out of sample
   (:func:`vietquant.portfolio.statarb.pca_residuals`);
2. for each residual, the cumulative residual over the last ``lookback`` bars goes through a
   small 1-D convolutional network (local patterns) and a transformer encoder (how the
   patterns relate across the window); the last position's encoding maps to one raw weight;
3. the residual allocation ``w^ε`` becomes the asset portfolio ``Φ_t' w^ε``, normalised to unit
   L1 norm, held over ``(t, t + 1]``;
4. the network is trained end to end to maximise the Sharpe ratio of the net return (gross minus
   ``cost`` times L1 turnover) over the training bars.

:func:`deep_statarb` runs the whole pipeline on a ``T × N`` return matrix and reports the
learned policy against the Avellaneda–Lee contrarian rule (``−s``-score weights, same
normalisation and costs) on the same bars.  Simplifications, listed in ``notes``: one network
configuration (no hyper-parameter search), full-batch Adam on CPU, turnover measured against
the previous target weights (no drift), no short-sale constraint or borrow cost.  As
everywhere, a backtest on the bars given is not a forecast of live results.

Determinism: training runs with one torch thread and deterministic algorithms (as in
:mod:`vietquant.rl.offline_torch`), so equal inputs and ``seed`` give equal weights on one
machine and library version.  Importing this module needs no extra; torch loads on the first
call.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from vietquant.portfolio.statarb import ou_signals, pca_residuals
from vietquant.rl.offline_torch import _single_thread, _torch, available
from vietquant.tables import Table

__all__ = ["DeepStatArbResult", "available", "deep_statarb"]


@dataclass(frozen=True, slots=True)
class DeepStatArbResult:
    """Learned allocator and its backtest.

    ``performance``: per tradable bar ``t`` (weights set at ``t``, return over ``(t, t+1]``)
    ``t, sample, gross, cost, net, turnover, benchmark_net``.  ``weights``: ``t, asset,
    weight`` of the learned asset portfolio.  ``summary``: ``train`` / ``test`` statistics of
    the learned policy and of the ``benchmark`` (Avellaneda–Lee contrarian).  ``loss``: the
    negative training Sharpe per epoch.
    """

    performance: Table
    weights: Table
    summary: dict[str, Any]
    loss: tuple[float, ...]
    config: dict[str, Any]
    notes: tuple[str, ...] = field(default=())


def _check_int(name: str, value: object, low: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < low:
        raise ValueError(f"{name} must be an integer >= {low}")
    return value


def _check_float(name: str, value: object, *, positive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    if value < 0 or (positive and value == 0):
        raise ValueError(f"{name} must be {'> 0' if positive else '>= 0'}")
    return float(value)


def _network(lookback: int, filters: int, kernel: int, heads: int, layers: int, hidden: int) -> Any:
    torch = _torch()
    nn = torch.nn

    class CNNTransformer(nn.Module):  # type: ignore[misc,name-defined]
        def __init__(self) -> None:
            super().__init__()
            self.conv = nn.Sequential(
                nn.Conv1d(1, filters, kernel),
                nn.ReLU(),
                nn.Conv1d(filters, filters, kernel),
                nn.ReLU(),
            )
            block = nn.TransformerEncoderLayer(
                d_model=filters,
                nhead=heads,
                dim_feedforward=hidden,
                dropout=0.0,
                batch_first=True,
            )
            self.encoder = nn.TransformerEncoder(
                block, num_layers=layers, enable_nested_tensor=False
            )
            self.head = nn.Linear(filters, 1)

        def forward(self, x: Any) -> Any:  # x: (P, N, L) -> (P, N)
            p, n, length = x.shape
            h = self.conv(x.reshape(p * n, 1, length))  # (P*N, F, L')
            h = self.encoder(h.transpose(1, 2))  # (P*N, L', F)
            return self.head(h[:, -1, :]).reshape(p, n)

    if lookback - 2 * (kernel - 1) < 1:
        raise ValueError("lookback is too short for two convolutions of this kernel")
    return CNNTransformer()


def _allocate(torch: Any, raw: Any, phi: Any) -> Any:
    """Asset weights ``Φ' w`` normalised to unit L1 norm per bar."""
    assets = torch.einsum("pij,pi->pj", phi, raw)
    return assets / (assets.abs().sum(dim=1, keepdim=True) + 1e-12)


def _pnl(torch: Any, weights: Any, nxt: Any, cost: float) -> tuple[Any, Any, Any]:
    gross = (weights * nxt).sum(dim=1)
    prev = torch.cat([torch.zeros_like(weights[:1]), weights[:-1]], dim=0)
    turnover = (weights - prev).abs().sum(dim=1)
    return gross, cost * turnover, turnover


def _stats(net: Sequence[float], annualize: int) -> dict[str, Any]:
    if not net:
        return {"periods": 0}
    mean = math.fsum(net) / len(net)
    sd = (
        math.sqrt(math.fsum((v - mean) ** 2 for v in net) / (len(net) - 1)) if len(net) > 1 else 0.0
    )
    return {
        "periods": len(net),
        "mean_net": mean,
        "vol_net": sd,
        "sharpe_net": mean / sd * math.sqrt(annualize) if sd > 0 else None,
    }


def deep_statarb(
    returns: Sequence[Sequence[float]],
    *,
    train_end: int,
    n_factors: int = 2,
    window: int = 60,
    lookback: int = 30,
    filters: int = 8,
    kernel: int = 2,
    heads: int = 4,
    layers: int = 1,
    hidden: int = 16,
    epochs: int = 200,
    lr: float = 1e-3,
    cost: float = 0.0005,
    annualize: int = 252,
    seed: int = 0,
) -> DeepStatArbResult:
    """Train the CNN-transformer allocator on bars before ``train_end`` and backtest it.

    ``returns`` is a ``T × N`` matrix of simple returns (rows = bars).  Residuals come from
    :func:`~vietquant.portfolio.statarb.pca_residuals` with ``n_factors`` and ``window``.  A bar
    ``t`` is tradable once ``lookback`` residuals exist and ``t + 1 < T``; it is a training bar
    when ``t + 1 < train_end`` (its return is realised before ``train_end``).  ``cost`` is
    charged per unit of L1 turnover.  ``filters`` must be divisible by ``heads``.
    """
    torch = _torch()
    rows = [[float(v) for v in r] for r in returns]
    _check_int("lookback", lookback, 5)
    _check_int("kernel", kernel, 1)
    _check_int("filters", filters, 1)
    _check_int("heads", heads, 1)
    _check_int("layers", layers, 1)
    _check_int("hidden", hidden, 1)
    _check_int("epochs", epochs, 1)
    _check_int("train_end", train_end, 1)
    _check_float("lr", lr, positive=True)
    _check_float("cost", cost)
    if filters % heads:
        raise ValueError("filters must be divisible by heads")
    resid, comps = pca_residuals(rows, n_factors=n_factors, window=window)
    bars = [
        t
        for t in range(len(rows) - 1)
        if comps[t] is not None
        and t >= lookback - 1
        and all(r is not None for r in resid[t - lookback + 1 : t + 1])
    ]
    train = [t for t in bars if t + 1 < train_end]
    test = [t for t in bars if t + 1 >= train_end]
    if len(train) < 10:
        raise ValueError("need at least 10 tradable bars before train_end")
    n = len(rows[0])

    def cumulative(t: int) -> list[list[float]]:
        out = []
        for i in range(n):
            total, path = 0.0, []
            for r in resid[t - lookback + 1 : t + 1]:
                total += r[i]  # type: ignore[index]
                path.append(total)
            out.append(path)
        return out

    paths = [cumulative(t) for t in bars]
    flat = [v for t_paths in paths[: len(train)] for p in t_paths for v in p]
    scale = math.sqrt(math.fsum(v * v for v in flat) / len(flat)) or 1.0
    with _single_thread():
        torch.manual_seed(seed)
        x = torch.tensor(paths, dtype=torch.float64) / scale
        phi = torch.tensor([comps[t] for t in bars], dtype=torch.float64)
        nxt = torch.tensor([rows[t + 1] for t in bars], dtype=torch.float64)
        net_model = _network(lookback, filters, kernel, heads, layers, hidden).double()
        optimiser = torch.optim.Adam(net_model.parameters(), lr=lr)
        k = len(train)
        losses: list[float] = []
        for _ in range(epochs):
            optimiser.zero_grad()
            weights = _allocate(torch, net_model(x[:k]), phi[:k])
            gross, costs, _ = _pnl(torch, weights, nxt[:k], cost)
            net = gross - costs
            loss = -net.mean() / (net.std() + 1e-12)
            loss.backward()
            optimiser.step()
            losses.append(float(loss.detach()))
        with torch.no_grad():
            weights = _allocate(torch, net_model(x), phi)
            gross, costs, turnover = _pnl(torch, weights, nxt, cost)
            scores = torch.tensor(
                [[-ou_signals(p)[0] for p in t_paths] for t_paths in paths], dtype=torch.float64
            )
            bench = _allocate(torch, scores, phi)
            b_gross, b_costs, _ = _pnl(torch, bench, nxt, cost)
    gross_l, cost_l, turn_l = gross.tolist(), costs.tolist(), turnover.tolist()
    bench_net = (b_gross - b_costs).tolist()
    net_l = [g - c for g, c in zip(gross_l, cost_l, strict=True)]
    k = len(train)
    performance = Table(
        {
            "t": list(bars),
            "sample": ["train"] * k + ["test"] * len(test),
            "gross": gross_l,
            "cost": cost_l,
            "net": net_l,
            "turnover": turn_l,
            "benchmark_net": bench_net,
        },
        name="deep_statarb_performance",
    )
    w_cols: dict[str, list[Any]] = {"t": [], "asset": [], "weight": []}
    for t, row in zip(bars, weights.tolist(), strict=True):
        for i, w in enumerate(row):
            w_cols["t"].append(t)
            w_cols["asset"].append(i)
            w_cols["weight"].append(w)
    summary = {
        "train": _stats(net_l[:k], annualize),
        "test": _stats(net_l[k:], annualize),
        "benchmark_train": _stats(bench_net[:k], annualize),
        "benchmark_test": _stats(bench_net[k:], annualize),
        "mean_turnover_test": math.fsum(turn_l[k:]) / len(test) if test else None,
    }
    config = {
        "n_factors": n_factors,
        "window": window,
        "lookback": lookback,
        "filters": filters,
        "kernel": kernel,
        "heads": heads,
        "layers": layers,
        "hidden": hidden,
        "epochs": epochs,
        "lr": lr,
        "cost": cost,
        "seed": seed,
        "train_end": train_end,
    }
    return DeepStatArbResult(
        performance=performance,
        weights=Table(w_cols, name="deep_statarb_weights"),
        summary=summary,
        loss=tuple(losses),
        config=config,
        notes=(
            "one CNN-transformer configuration; no hyper-parameter search",
            "full-batch Adam on CPU; objective is the training Sharpe ratio net of costs",
            "turnover against the previous target weights (no drift); no borrow cost",
            "backtest on the given bars, not a forecast of live results",
        ),
    )
