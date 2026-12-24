"""Compact, readable DQN variants in pure PyTorch for finance research (``[drl]`` extra).

One configurable learner, :class:`TorchDQNAgent` (``torch:dqn``), switches on the extensions
of the DQN family independently, and a handful of named presets fix the common combinations:

===========================  ======================================================================
agent                        what it adds
===========================  ======================================================================
``torch:dqn``                Mnih et al. 2015: replay, target network, Huber loss (all flags off)
``torch:double_dqn``         Double DQN (van Hasselt et al. 2016): the online net *selects* the
                             next action, the target net *evaluates* it
``torch:dueling_dqn``        Dueling architecture (Wang et al. 2016): ``Q = V + A - mean(A)``
``torch:nstep_dqn``          n-step returns (Sutton 1988): ``R = sum_k gamma^k r_{t+k}`` and a
                             bootstrap from ``s_{t+n}`` (default ``n_step=3``)
``torch:per_dqn``            Prioritised replay (Schaul et al. 2016): proportional priorities via a
                             sum tree, importance weights annealed with ``beta``
``torch:c51``                Categorical distributional RL (Bellemare et al. 2017): a distribution
                             over ``n_atoms`` fixed return values, trained with the projected
                             Bellman update and cross-entropy
``torch:qrdqn``              Quantile regression DQN (Dabney et al. 2018): ``n_quantiles`` return
                             quantiles at fractions ``(2i + 1) / 2N``, trained with the quantile
                             Huber loss
``torch:rainbow_lite``       Double + dueling + 3-step + prioritised + C51 (a subset of Rainbow,
                             Hessel et al. 2018; no noisy nets)
===========================  ======================================================================

Mechanics every variant shares.  The observation is scaled to ``[-1, 1]`` by the agent's
``bounds`` (default ``"observed"``: measured from random-action episodes before training, as
in the pure-Python agents).  Exploration is epsilon-greedy with a *linear* decay over
``epsilon_decay_steps`` environment steps.  Action masks are honoured when choosing actions
and, in the bootstrap target, the next state's invalid actions are excluded.  ``terminated``
steps do not bootstrap; ``truncated`` ones do.  The target network is hard-copied every
``target_update_every`` gradient steps; gradients are clipped to norm ``max_grad_norm``.

Persistence.  ``to_dict`` stores constructor parameters, the online and target weights
(base64 ``torch.save`` of the state dicts, loaded with ``weights_only=True``), counters and
the random state.  The replay buffer and the Adam moments are *not* stored, so continued
training after a reload warms up again.

Determinism.  Weights are initialised from ``seed`` inside a forked torch RNG; replay
sampling and exploration use the agent's own seeded ``random.Random`` (reseeded by ``learn``).
Training runs on CPU, with one torch thread and deterministic algorithms (previous settings
are restored), which also avoids the macOS LightGBM/OpenMP crash described in
:mod:`vietquant.rl.sb3`.  Equal seed, parameters and library versions give equal weights.

Distribution access: :meth:`TorchDQNAgent.return_distribution` returns, per action, the
quantiles (``qr``), the atom probabilities (``c51``) or the scalar value (plain).

The environments are simulations: results say nothing about tradable performance.  There is
no recurrent agent here: ``sb3:recurrent_ppo`` (sb3-contrib) covers LSTM policies.
"""

from __future__ import annotations

import base64
import importlib.util
import io
import math
import pickle
import random
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from contextlib import contextmanager
from typing import Any, ClassVar

from vietquant.distribution import extra_install_command
from vietquant.rl.agents import Agent, Record, _argmax, _check_mask, _int, _num
from vietquant.rl.core import Env
from vietquant.rl.spaces import Box, Discrete

__all__ = [
    "AGENT_CLASSES",
    "TORCH_AGENTS",
    "C51Agent",
    "DoubleDQNAgent",
    "DuelingDQNAgent",
    "NStepDQNAgent",
    "PrioritizedDQNAgent",
    "QRDQNAgent",
    "RainbowLiteAgent",
    "SumTree",
    "TorchDQNAgent",
    "available",
]

_STATE_VERSION = 1
_DISTRIBUTIONS = ("none", "c51", "qr")


def available() -> bool:
    """Whether torch is installed."""
    return importlib.util.find_spec("torch") is not None


def _torch() -> Any:
    try:
        import torch
    except ModuleNotFoundError:
        raise ValueError(f"torch agents need PyTorch; {extra_install_command('drl')}") from None
    return torch


@contextmanager
def _guard() -> Any:
    """CPU, one thread, deterministic algorithms; the previous settings are restored."""
    torch = _torch()
    previous = torch.are_deterministic_algorithms_enabled()
    threads = torch.get_num_threads()
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    try:
        yield torch
    finally:
        torch.use_deterministic_algorithms(previous)
        torch.set_num_threads(threads)


def _flag(name: str, value: object) -> bool:
    if not isinstance(value, bool):
        raise ValueError(f"{name} must be a bool")
    return value


# ---------------------------------------------------------------------------- replay
class SumTree:
    """Binary sum tree: O(log n) priority update and prefix-sum sampling (Schaul et al. 2016)."""

    def __init__(self, capacity: int) -> None:
        self.capacity = _int("capacity", capacity)
        size = 1
        while size < capacity:
            size *= 2
        self._size = size
        self._tree = [0.0] * (2 * size)

    @property
    def total(self) -> float:
        return self._tree[1]

    def get(self, index: int) -> float:
        return self._tree[self._size + index]

    def set(self, index: int, value: float) -> None:
        if not 0 <= index < self.capacity:
            raise IndexError(index)
        node = self._size + index
        self._tree[node] = value
        node //= 2
        while node >= 1:
            self._tree[node] = self._tree[2 * node] + self._tree[2 * node + 1]
            node //= 2

    def find(self, prefix: float) -> int:
        """Leaf index whose cumulative priority interval contains ``prefix``."""
        node = 1
        while node < self._size:
            left = self._tree[2 * node]
            if prefix < left or self._tree[2 * node + 1] <= 0.0:
                node = 2 * node
            else:
                prefix -= left
                node = 2 * node + 1
        return min(node - self._size, self.capacity - 1)


class _Replay:
    """Ring buffer of transitions, uniform or proportional-priority."""

    def __init__(self, capacity: int, prioritized: bool, alpha: float, eps: float) -> None:
        self.capacity = capacity
        self.items: list[tuple[Any, ...]] = []
        self.position = 0
        self.tree = SumTree(capacity) if prioritized else None
        self.alpha, self.eps = alpha, eps
        self.max_priority = 1.0

    def __len__(self) -> int:
        return len(self.items)

    def add(self, item: tuple[Any, ...]) -> None:
        if len(self.items) < self.capacity:
            self.items.append(item)
        else:
            self.items[self.position] = item
        if self.tree is not None:
            self.tree.set(self.position, self.max_priority**self.alpha)
        self.position = (self.position + 1) % self.capacity

    def sample(
        self, batch: int, rng: random.Random, beta: float
    ) -> tuple[list[int], list[tuple[Any, ...]], list[float]]:
        n = len(self.items)
        if self.tree is None:
            idx = [rng.randrange(n) for _ in range(batch)]
            return idx, [self.items[i] for i in idx], [1.0] * batch
        total = self.tree.total
        segment = total / batch
        idx = [min(self.tree.find((k + rng.random()) * segment), n - 1) for k in range(batch)]
        probs = [max(self.tree.get(i), 1e-12) / total for i in idx]
        weights = [(n * p) ** (-beta) for p in probs]
        top = max(weights)
        return idx, [self.items[i] for i in idx], [w / top for w in weights]

    def update(self, idx: Sequence[int], priorities: Sequence[float]) -> None:
        if self.tree is None:
            return
        for i, p in zip(idx, priorities, strict=True):
            p = abs(p) + self.eps
            self.max_priority = max(self.max_priority, p)
            self.tree.set(i, p**self.alpha)


# ---------------------------------------------------------------------------- agent
def _build_net(n_in: int, n_actions: int, width: int, hidden: Sequence[int], dueling: bool) -> Any:
    """MLP torso plus heads; output shape ``(batch, actions, width)``."""
    torch = _torch()
    nn = torch.nn

    class Net(nn.Module):  # type: ignore[misc]
        def __init__(self) -> None:
            super().__init__()
            layers: list[Any] = []
            size = n_in
            for h in hidden:
                layers += [nn.Linear(size, h), nn.ReLU()]
                size = h
            self.torso = nn.Sequential(*layers)
            self.advantage = nn.Linear(size, n_actions * width)
            self.value = nn.Linear(size, width) if dueling else None
            self.n_actions, self.width = n_actions, width

        def forward(self, x: Any) -> Any:
            h = self.torso(x)
            adv = self.advantage(h).view(-1, self.n_actions, self.width)
            if self.value is None:
                return adv
            return self.value(h).unsqueeze(1) + adv - adv.mean(dim=1, keepdim=True)

    return Net()


class TorchDQNAgent(Agent):
    """DQN with optional double / dueling / n-step / prioritised replay / C51 / QR (see above).

    Parameters: ``hidden`` (layer widths), ``lr``, ``gamma``, ``batch_size``, ``buffer_size``,
    ``learning_starts`` (steps before updates begin), ``train_freq`` (env steps per gradient
    step), ``target_update_every`` (gradient steps), ``epsilon_start/end/decay_steps``,
    ``max_grad_norm``, and the switches ``double``, ``dueling``, ``n_step``, ``prioritized``
    (with ``per_alpha``, ``per_beta_start``, ``per_eps``), ``distribution`` (``"none"``,
    ``"c51"`` with ``n_atoms``/``v_min``/``v_max``, or ``"qr"`` with ``n_quantiles``/
    ``kappa``).  ``v_min``/``v_max`` must bracket the discounted episode returns.
    """

    name = "torch:dqn"
    action_kinds = (Discrete,)
    #: Parameters a preset subclass fixes (see ``_Preset``).
    PRESET: ClassVar[dict[str, Any]] = {}

    def __init__(
        self,
        observation_space: Box,
        action_space: Discrete | Box,
        *,
        hidden: Sequence[int] = (64, 64),
        lr: float = 1e-3,
        gamma: float = 0.99,
        batch_size: int = 32,
        buffer_size: int = 20_000,
        learning_starts: int = 200,
        train_freq: int = 1,
        target_update_every: int = 100,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.05,
        epsilon_decay_steps: int = 2_000,
        max_grad_norm: float = 10.0,
        double: bool = False,
        dueling: bool = False,
        n_step: int = 1,
        prioritized: bool = False,
        per_alpha: float = 0.6,
        per_beta_start: float = 0.4,
        per_eps: float = 1e-3,
        distribution: str = "none",
        n_atoms: int = 51,
        v_min: float = -10.0,
        v_max: float = 10.0,
        n_quantiles: int = 32,
        kappa: float = 1.0,
        bounds: Sequence[Sequence[float]] | str | None = "observed",
        calibration: int = 10,
        seed: int = 0,
    ) -> None:
        super().__init__(
            observation_space, action_space, bounds=bounds, calibration=calibration, seed=seed
        )
        _torch()
        self.double = _flag("double", double)
        self.dueling = _flag("dueling", dueling)
        self.n_step = _int("n_step", n_step)
        self.prioritized = _flag("prioritized", prioritized)
        if distribution not in _DISTRIBUTIONS:
            raise ValueError(f"distribution must be one of {_DISTRIBUTIONS}")
        self.distribution = distribution
        self.hidden = [_int("hidden[]", h) for h in hidden]
        if not self.hidden:
            raise ValueError("hidden must list at least one layer width")
        self.lr = _num("lr", lr, minimum=0.0, open_low=True)
        self.gamma = _num("gamma", gamma, minimum=0.0, maximum=1.0)
        self.batch_size = _int("batch_size", batch_size)
        self.buffer_size = _int("buffer_size", buffer_size)
        self.learning_starts = _int("learning_starts", learning_starts, 0)
        self.train_freq = _int("train_freq", train_freq)
        self.target_update_every = _int("target_update_every", target_update_every)
        self.epsilon_start = _num("epsilon_start", epsilon_start, minimum=0.0, maximum=1.0)
        self.epsilon_end = _num("epsilon_end", epsilon_end, minimum=0.0, maximum=1.0)
        if self.epsilon_end > self.epsilon_start:
            raise ValueError("epsilon_end must be <= epsilon_start")
        self.epsilon_decay_steps = _int("epsilon_decay_steps", epsilon_decay_steps)
        self.max_grad_norm = _num("max_grad_norm", max_grad_norm, minimum=0.0, open_low=True)
        self.per_alpha = _num("per_alpha", per_alpha, minimum=0.0, maximum=1.0)
        self.per_beta_start = _num("per_beta_start", per_beta_start, minimum=0.0, maximum=1.0)
        self.per_eps = _num("per_eps", per_eps, minimum=0.0, open_low=True)
        self.n_atoms = _int("n_atoms", n_atoms, 2)
        self.v_min = _num("v_min", v_min)
        self.v_max = _num("v_max", v_max)
        if self.v_min >= self.v_max:
            raise ValueError("v_min must be < v_max")
        self.n_quantiles = _int("n_quantiles", n_quantiles)
        self.kappa = _num("kappa", kappa, minimum=0.0, open_low=True)
        assert isinstance(action_space, Discrete)
        self._n = action_space.n
        self.steps_done = 0
        self.updates_done = 0
        self.last_records: list[Record] = []
        self._replay: _Replay | None = None
        self._width = {"none": 1, "c51": self.n_atoms, "qr": self.n_quantiles}[self.distribution]
        with _guard() as torch, torch.random.fork_rng(devices=[]):
            torch.manual_seed(self.seed)
            self._online = self._net()
            self._target = self._net()
        self._target.load_state_dict(self._online.state_dict())
        self._opt = torch.optim.Adam(self._online.parameters(), lr=self.lr)

    def _net(self) -> Any:
        return _build_net(
            self.observation_space.shape[0], self._n, self._width, self.hidden, self.dueling
        )

    # ------------------------------------------------------------------ values
    @property
    def epsilon(self) -> float:
        """Current exploration rate (linear in environment steps)."""
        frac = min(1.0, self.steps_done / self.epsilon_decay_steps)
        return self.epsilon_start + (self.epsilon_end - self.epsilon_start) * frac

    def _support(self) -> Any:
        return _torch().linspace(self.v_min, self.v_max, self.n_atoms)

    def _expected(self, out: Any) -> Any:
        """Per-action expected return from network output ``(B, A, width)``."""
        torch = _torch()
        if self.distribution == "none":
            return out[:, :, 0]
        if self.distribution == "c51":
            return (torch.softmax(out, dim=-1) * self._support()).sum(dim=-1)
        return out.mean(dim=-1)

    def q_values(self, observation: Sequence[float]) -> list[float]:
        """Expected return of each action at ``observation``."""
        torch = _torch()
        x = torch.tensor([self._scaled(observation)], dtype=torch.float32)
        with torch.no_grad():
            return [float(v) for v in self._expected(self._online(x))[0]]

    def return_distribution(self, observation: Sequence[float]) -> dict[int, list[float]]:
        """Per action: ``qr`` quantiles, ``c51`` atom probabilities, or ``[value]`` (plain)."""
        torch = _torch()
        x = torch.tensor([self._scaled(observation)], dtype=torch.float32)
        with torch.no_grad():
            out = self._online(x)[0]
            if self.distribution == "c51":
                out = torch.softmax(out, dim=-1)
        return {a: [float(v) for v in out[a]] for a in range(self._n)}

    def act(
        self,
        observation: Sequence[float],
        mask: Sequence[bool] | None = None,
        *,
        explore: bool = False,
    ) -> int:
        allowed = _check_mask(mask, self._n)
        if explore and self._rng.random() < self.epsilon:
            return Discrete(self._n).sample(self._rng, allowed)
        return _argmax(self.q_values(observation), allowed, self._rng if explore else None)

    # ------------------------------------------------------------------ learning
    def _learn(
        self, env: Env, episodes: int, seed: int, callback: Callable[[Record], None] | None
    ) -> list[Record]:
        with _guard():
            records = super()._learn(env, episodes, seed, callback)
        self.last_records = records
        return records

    def _new_replay(self) -> _Replay:
        return _Replay(self.buffer_size, self.prioritized, self.per_alpha, self.per_eps)

    def _train_episode(self, env: Env, observation: tuple[float, ...]) -> tuple[float, int, Record]:
        if self._replay is None:
            self._replay = self._new_replay()
        window: deque[tuple[list[float], int, float]] = deque()
        mask = _check_mask(env.action_mask(), self._n)
        total, steps, loss_sum, updates = 0.0, 0, 0.0, 0
        epsilon = self.epsilon
        while True:
            action = self.act(observation, mask, explore=True)
            next_obs, reward, terminated, truncated, _ = env.step(action)
            next_mask = _check_mask(env.action_mask(), self._n)
            window.append((self._scaled(observation), action, float(reward)))
            total, steps, self.steps_done = total + reward, steps + 1, self.steps_done + 1
            next_state = self._scaled(next_obs)
            done = terminated or truncated
            if len(window) == self.n_step:
                self._emit(window, next_state, next_mask, terminated)
                window.popleft()
            if done:
                while window:  # flush the shorter tails at the end of the episode
                    self._emit(window, next_state, next_mask, terminated)
                    window.popleft()
            if (
                self.steps_done >= self.learning_starts
                and self.steps_done % self.train_freq == 0
                and len(self._replay) >= self.batch_size
            ):
                loss_sum += self._update()
                updates += 1
            if done:
                break
            observation, mask = next_obs, next_mask
        return (
            total,
            steps,
            {"epsilon": epsilon, "mean_loss": loss_sum / updates if updates else 0.0},
        )

    def _emit(
        self,
        window: deque[tuple[list[float], int, float]],
        next_state: list[float],
        next_mask: Sequence[bool] | None,
        terminated: bool,
    ) -> None:
        """Store the transition that starts at ``window[0]`` (n-step return of the window)."""
        assert self._replay is not None
        ret = sum(self.gamma**k * r for k, (_, _, r) in enumerate(window))
        state, action, _ = window[0]
        item = (
            state,
            action,
            ret,
            next_state,
            1.0 if terminated else 0.0,
            self.gamma ** len(window),
            tuple(next_mask) if next_mask is not None and any(next_mask) else (True,) * self._n,
        )
        self._replay.add(item)

    @property
    def beta(self) -> float:
        """Importance-sampling exponent, annealed linearly to 1 over the epsilon horizon."""
        frac = min(1.0, self.steps_done / self.epsilon_decay_steps)
        return self.per_beta_start + (1.0 - self.per_beta_start) * frac

    def _update(self) -> float:
        torch = _torch()
        assert self._replay is not None
        idx, batch, weights = self._replay.sample(self.batch_size, self._rng, self.beta)
        s = torch.tensor([b[0] for b in batch], dtype=torch.float32)
        a = torch.tensor([b[1] for b in batch], dtype=torch.long)
        r = torch.tensor([b[2] for b in batch], dtype=torch.float32)
        s2 = torch.tensor([b[3] for b in batch], dtype=torch.float32)
        done = torch.tensor([b[4] for b in batch], dtype=torch.float32)
        disc = torch.tensor([b[5] for b in batch], dtype=torch.float32)
        mask2 = torch.tensor([b[6] for b in batch], dtype=torch.bool)
        w = torch.tensor(weights, dtype=torch.float32)
        pick = torch.arange(len(batch))
        out = self._online(s)
        with torch.no_grad():
            target_out = self._target(s2)
            select = self._online(s2) if self.double else target_out
            a2 = self._expected(select).masked_fill(~mask2, -math.inf).argmax(dim=1)
            nxt = target_out[pick, a2]  # (B, width)
            bootstrap = disc * (1.0 - done)
        if self.distribution == "none":
            q = out[pick, a, 0]
            y = r + bootstrap * nxt[:, 0]
            td = y - q
            per_sample = torch.nn.functional.huber_loss(q, y, reduction="none")
            priority = td.detach().abs()
        elif self.distribution == "c51":
            per_sample = self._c51_loss(out[pick, a], nxt, r, bootstrap)
            priority = per_sample.detach()
        else:
            per_sample = self._qr_loss(out[pick, a], nxt, r, bootstrap)
            priority = per_sample.detach()
        loss = (w * per_sample).mean()
        self._opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self._online.parameters(), self.max_grad_norm)
        self._opt.step()
        self.updates_done += 1
        if self.updates_done % self.target_update_every == 0:
            self._target.load_state_dict(self._online.state_dict())
        self._replay.update(idx, [float(p) for p in priority])
        return float(loss.detach())

    def _c51_loss(self, logits: Any, next_logits: Any, r: Any, bootstrap: Any) -> Any:
        """Cross-entropy to the projected target distribution (Bellemare et al. 2017, Alg. 1)."""
        torch = _torch()
        z = self._support()
        dz = (self.v_max - self.v_min) / (self.n_atoms - 1)
        tz = (r[:, None] + bootstrap[:, None] * z[None, :]).clamp(self.v_min, self.v_max)
        # float rounding can put tz = v_max a hair above the last atom: keep b inside the support
        b = ((tz - self.v_min) / dz).clamp(0, self.n_atoms - 1)
        lower, upper = b.floor().long(), b.ceil().long()
        probs = torch.softmax(next_logits, dim=-1)
        # when b is an integer, lower == upper and both weights below would be 0: give it all
        w_lower = probs * (upper.float() - b + (lower == upper).float())
        w_upper = probs * (b - lower.float())
        target = torch.zeros_like(probs)
        target.scatter_add_(1, lower, w_lower)
        target.scatter_add_(1, upper, w_upper)
        return -(target * torch.log_softmax(logits, dim=-1)).sum(dim=-1)

    def _qr_loss(self, theta: Any, next_theta: Any, r: Any, bootstrap: Any) -> Any:
        """Quantile Huber loss (Dabney et al. 2018, Eq. 10): sum over predicted quantiles i,
        mean over target samples j of ``|tau_i - 1{u < 0}| * Huber_kappa(u) / kappa``."""
        torch = _torch()
        n = self.n_quantiles
        tau = (torch.arange(n, dtype=torch.float32) + 0.5) / n
        target = r[:, None] + bootstrap[:, None] * next_theta  # (B, N) target samples
        u = target[:, None, :] - theta[:, :, None]  # (B, N_pred, N_target)
        abs_u = u.abs()
        huber = torch.where(
            abs_u <= self.kappa, 0.5 * u * u, self.kappa * (abs_u - 0.5 * self.kappa)
        )
        weight = (tau[None, :, None] - (u.detach() < 0).float()).abs()
        return (weight * huber / self.kappa).mean(dim=2).sum(dim=1)

    # ------------------------------------------------------------------ persistence
    def _params(self) -> dict[str, Any]:
        return {
            **super()._params(),
            "hidden": list(self.hidden),
            "lr": self.lr,
            "gamma": self.gamma,
            "batch_size": self.batch_size,
            "buffer_size": self.buffer_size,
            "learning_starts": self.learning_starts,
            "train_freq": self.train_freq,
            "target_update_every": self.target_update_every,
            "epsilon_start": self.epsilon_start,
            "epsilon_end": self.epsilon_end,
            "epsilon_decay_steps": self.epsilon_decay_steps,
            "max_grad_norm": self.max_grad_norm,
            "double": self.double,
            "dueling": self.dueling,
            "n_step": self.n_step,
            "prioritized": self.prioritized,
            "per_alpha": self.per_alpha,
            "per_beta_start": self.per_beta_start,
            "per_eps": self.per_eps,
            "distribution": self.distribution,
            "n_atoms": self.n_atoms,
            "v_min": self.v_min,
            "v_max": self.v_max,
            "n_quantiles": self.n_quantiles,
            "kappa": self.kappa,
        }

    @staticmethod
    def _dump(module: Any) -> str:
        buffer = io.BytesIO()
        _torch().save(module.state_dict(), buffer)
        return base64.b64encode(buffer.getvalue()).decode("ascii")

    @staticmethod
    def _restore(module: Any, encoded: str) -> None:
        torch = _torch()
        try:
            raw = base64.b64decode(encoded, validate=True)
            state = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
            module.load_state_dict(state)
        except (ValueError, RuntimeError, KeyError, EOFError, pickle.UnpicklingError) as exc:
            raise ValueError(
                f"malformed agent state: weights do not fit this agent ({exc})"
            ) from None

    def _state(self) -> dict[str, Any]:
        return {
            "torch_version": _STATE_VERSION,
            "online_b64": self._dump(self._online),
            "target_b64": self._dump(self._target),
            "steps_done": self.steps_done,
            "updates_done": self.updates_done,
        }

    def _load_state(self, state: Mapping[str, Any]) -> None:
        if state["torch_version"] != _STATE_VERSION:
            raise ValueError(f"unsupported torch agent state version {state['torch_version']!r}")
        self.steps_done = _int("steps_done", state["steps_done"], 0)
        self.updates_done = _int("updates_done", state["updates_done"], 0)
        with _guard():
            self._restore(self._online, state["online_b64"])
            self._restore(self._target, state["target_b64"])


# ---------------------------------------------------------------------------- presets
class _Preset(TorchDQNAgent):
    def __init__(self, observation_space: Box, action_space: Discrete | Box, **params: Any) -> None:
        for key, value in self.PRESET.items():
            if key in params and params[key] != value:
                raise ValueError(f"{self.name} fixes {key}={value!r}")
        super().__init__(observation_space, action_space, **{**self.PRESET, **params})


class DoubleDQNAgent(_Preset):
    """Double DQN (``torch:double_dqn``)."""

    name = "torch:double_dqn"
    PRESET: ClassVar[dict[str, Any]] = {"double": True}


class DuelingDQNAgent(_Preset):
    """Dueling DQN (``torch:dueling_dqn``)."""

    name = "torch:dueling_dqn"
    PRESET: ClassVar[dict[str, Any]] = {"dueling": True}


class NStepDQNAgent(_Preset):
    """DQN with 3-step returns by default (``torch:nstep_dqn``; ``n_step`` is a free parameter)."""

    name = "torch:nstep_dqn"

    def __init__(
        self,
        observation_space: Box,
        action_space: Discrete | Box,
        *,
        n_step: int = 3,
        **params: Any,
    ) -> None:
        super().__init__(observation_space, action_space, n_step=n_step, **params)


class PrioritizedDQNAgent(_Preset):
    """DQN with prioritised replay (``torch:per_dqn``)."""

    name = "torch:per_dqn"
    PRESET: ClassVar[dict[str, Any]] = {"prioritized": True}


class C51Agent(_Preset):
    """Categorical C51 (``torch:c51``); set ``v_min``/``v_max`` to bracket discounted returns."""

    name = "torch:c51"
    PRESET: ClassVar[dict[str, Any]] = {"distribution": "c51"}


class QRDQNAgent(_Preset):
    """Quantile-regression DQN (``torch:qrdqn``)."""

    name = "torch:qrdqn"
    PRESET: ClassVar[dict[str, Any]] = {"distribution": "qr"}


class RainbowLiteAgent(_Preset):
    """Double + dueling + n-step + prioritised + C51 (``torch:rainbow_lite``)."""

    name = "torch:rainbow_lite"

    def __init__(
        self,
        observation_space: Box,
        action_space: Discrete | Box,
        *,
        n_step: int = 3,
        **params: Any,
    ) -> None:
        super().__init__(observation_space, action_space, n_step=n_step, **params)

    PRESET: ClassVar[dict[str, Any]] = {
        "double": True,
        "dueling": True,
        "prioritized": True,
        "distribution": "c51",
    }


AGENT_CLASSES: dict[str, type[TorchDQNAgent]] = {
    cls.name: cls
    for cls in (
        TorchDQNAgent,
        DoubleDQNAgent,
        DuelingDQNAgent,
        NStepDQNAgent,
        PrioritizedDQNAgent,
        C51Agent,
        QRDQNAgent,
        RainbowLiteAgent,
    )
}
#: Agent names in registration order (all need the ``[drl]`` extra: torch).
TORCH_AGENTS = tuple(AGENT_CLASSES)
