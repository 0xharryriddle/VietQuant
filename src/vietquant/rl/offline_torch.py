"""Deep offline RL with PyTorch (``[drl]`` extra): FQI, CQL, IQL, discrete BCQ and BC.

Neural counterparts of :mod:`vietquant.rl.offline`, trained on a
:class:`~vietquant.rl.offline.TransitionDataset` with minibatch SGD (Adam).  All are
:class:`~vietquant.rl.agents.Agent` subclasses with ``act``, ``policy()``, ``fit(dataset)``,
``learn(env, episodes)`` (uniform random data, then ``fit``) and a JSON round trip; discrete
actions only.

* :class:`DeepFQIAgent`: offline DQN, i.e. fitted Q iteration with a target network
  (Ernst et al. 2005; Riedmiller 2005 NFQ; Mnih et al. 2015 for the target network).
* :class:`DeepCQLAgent`: the same loss plus the conservative term
  ``alpha * E_s[logsumexp_a Q(s, a) - Q(s, a_data)]`` (Kumar et al. 2020, CQL(H)).
* :class:`IQLAgent`: Implicit Q-Learning (Kostrikov, Nair & Levine 2022, ICLR): ``V`` is fitted
  by expectile regression of ``Q_target(s, a)`` (expectile ``tau``), ``Q`` regresses on
  ``r + gamma V(s')`` (no max over unseen actions is ever taken), and the policy is
  advantage-weighted regression ``exp(beta (Q - V)) log pi(a|s)`` (weights clipped at 100).
  ``act`` is the greedy action of the learned policy.
* :class:`DeepBCQAgent`: Q-learning restricted to actions whose cloned-behaviour probability is at
  least ``threshold`` times the largest (Fujimoto et al. 2019, discrete BCQ).
* :class:`DeepBCAgent`: supervised classification of the logged action.

Choices worth knowing: importing this module needs no extra (torch loads when an agent is
built); training is on CPU with one torch thread and deterministic algorithms, as in
:mod:`vietquant.rl.sb3` (this also avoids a macOS crash when LightGBM's OpenMP runtime was
loaded before torch), so equal data, hyper-parameters and seed give equal weights on one
machine and library version.  ``to_dict`` stores the network weights (base64 of a ``torch.save``
blob) but not optimiser state: ``fit`` always starts from the stored weights with a new
optimiser.  Observations are scaled to ``[-1, 1]`` like the pure-Python agents
(``bounds`` default to the observed data range for unbounded spaces).

Limits: small networks, no GPU, full dataset held as tensors.  As everywhere in offline RL the
result is only trustworthy where the data have coverage; judge it with
:func:`vietquant.rl.ope.evaluate_offline`.
"""

from __future__ import annotations

import base64
import contextlib
import importlib.util
import io
import math
from collections.abc import Callable, Iterator, Mapping, Sequence
from typing import Any, ClassVar

from vietquant.rl.agents import Agent, Record, _argmax, _check_mask, _int, _num
from vietquant.rl.core import Env
from vietquant.rl.offline import TransitionDataset, UniformPolicy, collect
from vietquant.rl.spaces import Box, Discrete

__all__ = [
    "DeepBCAgent",
    "DeepBCQAgent",
    "DeepCQLAgent",
    "DeepFQIAgent",
    "IQLAgent",
    "available",
]

_EXTRA_HINT = "install the optional [drl] extra: pip install 'vietquant[drl]'"


def available() -> bool:
    """Whether torch is installed."""
    return importlib.util.find_spec("torch") is not None


def _torch() -> Any:
    if not available():
        raise ValueError(f"deep offline RL needs torch; {_EXTRA_HINT}")
    import torch

    return torch


@contextlib.contextmanager
def _single_thread() -> Iterator[None]:
    torch = _torch()
    previous = torch.are_deterministic_algorithms_enabled()
    threads = torch.get_num_threads()
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.use_deterministic_algorithms(previous)
        torch.set_num_threads(threads)


def _mlp(inputs: int, hidden: Sequence[int], outputs: int) -> Any:
    nn = _torch().nn
    layers: list[Any] = []
    width = inputs
    for h in hidden:
        layers += [nn.Linear(width, h), nn.ReLU()]
        width = h
    layers.append(nn.Linear(width, outputs))
    return nn.Sequential(*layers)


class _TorchOffline(Agent):
    """Shared plumbing: networks, tensors, the training loop and persistence."""

    name = ""
    action_kinds = (Discrete,)
    #: network name -> output kind ("q" has n_actions outputs, "v" one)
    net_spec: ClassVar[dict[str, str]] = {"q": "q"}

    def __init__(
        self,
        observation_space: Box,
        action_space: Discrete | Box,
        *,
        hidden: Sequence[int] = (64, 64),
        gamma: float = 0.99,
        lr: float = 1e-3,
        steps: int = 2000,
        batch_size: int = 64,
        target_update: int = 100,
        bounds: Sequence[Sequence[float]] | str | None = None,
        **base: Any,
    ) -> None:
        if bounds is None and isinstance(observation_space, Box) and not observation_space.bounded:
            bounds = "observed"
        super().__init__(observation_space, action_space, bounds=bounds, **base)
        _torch()
        self.hidden = tuple(_int("hidden", h) for h in hidden)
        self.gamma = _num("gamma", gamma, minimum=0.0, maximum=1.0)
        self.lr = _num("lr", lr, minimum=0.0, open_low=True)
        self.steps = _int("steps", steps)
        self.batch_size = _int("batch_size", batch_size)
        self.target_update = _int("target_update", target_update)
        assert isinstance(action_space, Discrete)
        self._n = action_space.n
        self._obs_size = observation_space.shape[0]
        torch = _torch()
        with _single_thread():
            torch.manual_seed(self.seed)
            self.nets = {
                key: _mlp(self._obs_size, self.hidden, self._n if kind == "q" else 1)
                for key, kind in self.net_spec.items()
            }

    def _params(self) -> dict[str, Any]:
        return {
            **super()._params(),
            "hidden": list(self.hidden),
            "gamma": self.gamma,
            "lr": self.lr,
            "steps": self.steps,
            "batch_size": self.batch_size,
            "target_update": self.target_update,
        }

    # -- tensors
    def _tensors(self, dataset: TransitionDataset) -> dict[str, Any]:
        torch = _torch()
        if dataset.observation_size != self._obs_size:
            raise ValueError("dataset observation size differs from the agent's")
        if dataset.n_actions != self._n:
            raise ValueError(f"dataset has n_actions={dataset.n_actions}, the agent has {self._n}")
        if self._low is None:
            size = self._obs_size
            lows = [min(o[j] for o in dataset.observations) for j in range(size)]
            highs = [max(o[j] for o in dataset.observations) for j in range(size)]
            self._low, self._high = lows, highs
        n = len(dataset)
        all_true = (True,) * self._n
        masks = [m or all_true for m in (dataset.masks or [None] * n)]
        nmasks = [m or all_true for m in (dataset.next_masks or [None] * n)]
        return {
            "obs": torch.tensor([self._scaled(o) for o in dataset.observations]),
            "next": torch.tensor([self._scaled(o) for o in dataset.next_observations]),
            "action": torch.tensor(dataset.actions, dtype=torch.long),
            "reward": torch.tensor(dataset.rewards),
            "done": torch.tensor([float(t) for t in dataset.terminated]),
            "mask": torch.tensor(masks),
            "next_mask": torch.tensor(nmasks),
        }

    # -- training
    def _optimiser(self) -> Any:
        params = [p for net in self.nets.values() for p in net.parameters()]
        return _torch().optim.Adam(params, lr=self.lr)

    def _begin(self, data: Mapping[str, Any]) -> None:
        """Hook: called once before the first step (targets, auxiliary fits)."""

    def _loss(self, batch: Mapping[str, Any]) -> tuple[Any, dict[str, float]]:
        raise NotImplementedError

    def _after_step(self, step: int) -> None:
        """Hook: target network updates."""

    def fit(self, dataset: TransitionDataset, *, seed: int | None = None) -> list[Record]:
        """Train for ``steps`` minibatch steps; returns about ten records (``step`` plus the
        algorithm's losses, averaged over the preceding steps)."""
        torch = _torch()
        seed = self.seed if seed is None else seed
        records: list[Record] = []
        with _single_thread():
            data = self._tensors(dataset)
            torch.manual_seed(seed)
            gen = torch.Generator().manual_seed(seed)
            self._begin(data)
            opt = self._optimiser()
            size = len(dataset)
            every = max(1, self.steps // 10)
            acc: dict[str, float] = {}
            for step in range(1, self.steps + 1):
                idx = torch.randint(0, size, (min(self.batch_size, size),), generator=gen)
                batch = {k: v[idx] for k, v in data.items()}
                loss, parts = self._loss(batch)
                opt.zero_grad()
                loss.backward()
                opt.step()
                self._after_step(step)
                for k, v in parts.items():
                    acc[k] = acc.get(k, 0.0) + v
                if step % every == 0:
                    records.append({"step": step, **{k: v / every for k, v in acc.items()}})
                    acc = {}
        return records

    def learn(
        self,
        env: Env,
        episodes: int,
        *,
        seed: int,
        callback: Callable[[Record], None] | None = None,
    ) -> list[Record]:
        """Collect ``episodes`` uniformly random episodes from ``env`` and :meth:`fit` on them."""
        _int("episodes", episodes)
        _int("seed", seed, minimum=-(2**63))
        self._check_env(env)
        data = collect(env, UniformPolicy(self._n, seed), episodes, seed, True)
        history = self.fit(data, seed=seed)
        last = history[-1] if history else {}
        extra = {f"fit_{k}": v for k, v in last.items() if k != "step"}
        records: list[Record] = []
        for i, (lo, hi) in enumerate(data.episode_bounds):
            self.episodes_done += 1
            record = {"episode": i, "reward": sum(data.rewards[lo:hi]), "steps": hi - lo, **extra}
            records.append(record)
            if callback is not None:
                callback(record)
        return records

    # -- acting
    def _scores(self, observation: Sequence[float]) -> list[float]:
        """Per-action scores the greedy policy maximises (Q-values or policy logits)."""
        torch = _torch()
        with _single_thread(), torch.no_grad():
            x = torch.tensor([self._scaled(observation)])
            return [float(v) for v in self.nets["q"](x)[0]]

    def act(
        self,
        observation: Sequence[float],
        mask: Sequence[bool] | None = None,
        *,
        explore: bool = False,
    ) -> int:
        """Greedy allowed action (``explore`` is ignored); ties go to the lowest index."""
        return _argmax(self._scores(observation), _check_mask(mask, self._n), None)

    def q_values(self, observation: Sequence[float]) -> list[float]:
        """The Q-values (algorithms without a Q network raise ``ValueError``)."""
        if "q" not in self.nets:
            raise ValueError(f"{self.name} has no Q network")
        return self._scores(observation)

    # -- persistence
    def _state(self) -> dict[str, Any]:
        torch = _torch()
        buffer = io.BytesIO()
        torch.save({k: net.state_dict() for k, net in self.nets.items()}, buffer)
        return {"nets_b64": base64.b64encode(buffer.getvalue()).decode("ascii"), **self._extra()}

    def _extra(self) -> dict[str, Any]:
        return {}

    def _load_state(self, state: Mapping[str, Any]) -> None:
        torch = _torch()
        try:
            raw = base64.b64decode(state["nets_b64"], validate=True)
            weights = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
            for key, net in self.nets.items():
                net.load_state_dict(weights[key])
        except (KeyError, ValueError, RuntimeError) as exc:
            raise ValueError(f"malformed deep offline agent state: {exc}") from None
        self._load_extra(state)

    def _load_extra(self, state: Mapping[str, Any]) -> None:
        return None


def _masked_max(q: Any, mask: Any) -> Any:
    """``max_a q`` over allowed actions; 0 where nothing is allowed."""
    torch = _torch()
    top = q.masked_fill(~mask, -math.inf).max(dim=1).values
    return torch.where(torch.isfinite(top), top, torch.zeros_like(top))


class DeepFQIAgent(_TorchOffline):
    """Offline DQN: minimise ``(Q(s,a) - (r + gamma (1-terminated) max_a' Q_tgt(s',a')))^2``.

    The target network is copied every ``target_update`` steps.  Like tabular FQI it is
    over-optimistic about actions the data never took (see :class:`DeepCQLAgent`).
    """

    name = "torch:fqi"
    net_spec: ClassVar[dict[str, str]] = {"q": "q"}

    def _begin(self, data: Mapping[str, Any]) -> None:
        self._target = _mlp(self._obs_size, self.hidden, self._n)
        self._target.load_state_dict(self.nets["q"].state_dict())

    def _after_step(self, step: int) -> None:
        if step % self.target_update == 0:
            self._target.load_state_dict(self.nets["q"].state_dict())

    def _td(self, batch: Mapping[str, Any]) -> tuple[Any, Any, Any]:
        torch = _torch()
        q = self.nets["q"](batch["obs"])
        q_sa = q.gather(1, batch["action"][:, None])[:, 0]
        with torch.no_grad():
            boot = self._bootstrap(batch)
            y = batch["reward"] + self.gamma * (1.0 - batch["done"]) * boot
        return q, q_sa, y

    def _bootstrap(self, batch: Mapping[str, Any]) -> Any:
        return _masked_max(self._target(batch["next"]), batch["next_mask"])

    def _loss(self, batch: Mapping[str, Any]) -> tuple[Any, dict[str, float]]:
        _, q_sa, y = self._td(batch)
        loss = ((q_sa - y) ** 2).mean()
        return loss, {"td_loss": loss.item()}


class DeepCQLAgent(DeepFQIAgent):
    """:class:`DeepFQIAgent` plus ``alpha * mean(logsumexp_{a allowed} Q(s,a) - Q(s,a_data))``."""

    name = "torch:cql"

    def __init__(
        self,
        observation_space: Box,
        action_space: Discrete | Box,
        *,
        alpha: float = 1.0,
        **params: Any,
    ) -> None:
        super().__init__(observation_space, action_space, **params)
        self.alpha = _num("alpha", alpha, minimum=0.0)

    def _params(self) -> dict[str, Any]:
        return {**super()._params(), "alpha": self.alpha}

    def _loss(self, batch: Mapping[str, Any]) -> tuple[Any, dict[str, float]]:
        torch = _torch()
        q, q_sa, y = self._td(batch)
        td = ((q_sa - y) ** 2).mean()
        penalty = (torch.logsumexp(q.masked_fill(~batch["mask"], -math.inf), dim=1) - q_sa).mean()
        return td + self.alpha * penalty, {"td_loss": td.item(), "cql_penalty": penalty.item()}


class DeepBCAgent(_TorchOffline):
    """Behaviour cloning: cross-entropy of the logged action; ``act`` is the argmax of the logits.

    ``probs(observation, mask)`` gives the softmax over allowed actions.
    """

    name = "torch:bc"

    def _loss(self, batch: Mapping[str, Any]) -> tuple[Any, dict[str, float]]:
        loss = _torch().nn.functional.cross_entropy(self.nets["q"](batch["obs"]), batch["action"])
        return loss, {"ce_loss": loss.item()}

    def probs(
        self, observation: Sequence[float], mask: Sequence[bool] | None = None
    ) -> list[float]:
        mask = _check_mask(mask, self._n)
        scores = self._scores(observation)
        allowed = [i for i in range(self._n) if mask is None or mask[i]]
        top = max(scores[i] for i in allowed)
        ex = {i: math.exp(scores[i] - top) for i in allowed}
        total = sum(ex.values())
        return [ex.get(i, 0.0) / total for i in range(self._n)]

    def q_values(self, observation: Sequence[float]) -> list[float]:
        raise ValueError("torch:bc has no Q network; use probs")


class DeepBCQAgent(DeepFQIAgent):
    """Discrete BCQ (Fujimoto et al. 2019): Q-learning over actions with ``p_bc(a|s) >=
    threshold * max p_bc`` where ``p_bc`` is a behaviour-cloning network trained jointly."""

    name = "torch:bcq"
    net_spec: ClassVar[dict[str, str]] = {"q": "q", "bc": "q"}

    def __init__(
        self,
        observation_space: Box,
        action_space: Discrete | Box,
        *,
        threshold: float = 0.3,
        **params: Any,
    ) -> None:
        super().__init__(observation_space, action_space, **params)
        self.threshold = _num("threshold", threshold, minimum=0.0, maximum=1.0)

    def _params(self) -> dict[str, Any]:
        return {**super()._params(), "threshold": self.threshold}

    def _plausible(self, logits: Any, mask: Any) -> Any:
        torch = _torch()
        p = torch.softmax(logits.masked_fill(~mask, -math.inf), dim=1)
        return (p >= self.threshold * p.max(dim=1, keepdim=True).values) & mask

    def _bootstrap(self, batch: Mapping[str, Any]) -> Any:
        keep = self._plausible(self.nets["bc"](batch["next"]), batch["next_mask"])
        return _masked_max(self._target(batch["next"]), keep)

    def _loss(self, batch: Mapping[str, Any]) -> tuple[Any, dict[str, float]]:
        loss, parts = super()._loss(batch)
        ce = _torch().nn.functional.cross_entropy(self.nets["bc"](batch["obs"]), batch["action"])
        return loss + ce, {**parts, "ce_loss": ce.item()}

    def act(
        self,
        observation: Sequence[float],
        mask: Sequence[bool] | None = None,
        *,
        explore: bool = False,
    ) -> int:
        torch = _torch()
        mask = _check_mask(mask, self._n)
        with _single_thread(), torch.no_grad():
            x = torch.tensor([self._scaled(observation)])
            allowed = torch.tensor([list(mask) if mask is not None else [True] * self._n])
            keep = self._plausible(self.nets["bc"](x), allowed)[0]
        return _argmax(self._scores(observation), [bool(k) for k in keep], None)


class IQLAgent(_TorchOffline):
    """Implicit Q-Learning (Kostrikov et al. 2022) for discrete actions.

    Networks ``q`` (with a polyak-averaged target), ``v`` and ``pi`` (logits).  Per step:
    ``L_V = E[|tau - 1(u<0)| u^2]`` with ``u = Q_tgt(s,a) - V(s)``;
    ``L_Q = E[(r + gamma (1-terminated) V(s') - Q(s,a))^2]``;
    ``L_pi = -E[min(exp(beta (Q_tgt(s,a) - V(s))), 100) log pi(a|s)]``.
    ``tau = 0.5`` is SARSA-like policy evaluation of the behaviour; ``tau -> 1`` approaches the
    in-data maximum.  ``act`` is the argmax of ``pi`` over allowed actions.
    """

    name = "torch:iql"
    net_spec: ClassVar[dict[str, str]] = {"q": "q", "v": "v", "pi": "q"}

    def __init__(
        self,
        observation_space: Box,
        action_space: Discrete | Box,
        *,
        expectile: float = 0.8,
        beta: float = 3.0,
        polyak: float = 0.99,
        **params: Any,
    ) -> None:
        super().__init__(observation_space, action_space, **params)
        self.expectile = _num("expectile", expectile, minimum=0.0, maximum=1.0, open_low=True)
        if self.expectile >= 1.0:
            raise ValueError("expectile must be < 1")
        self.beta = _num("beta", beta, minimum=0.0)
        self.polyak = _num("polyak", polyak, minimum=0.0, maximum=1.0)

    def _params(self) -> dict[str, Any]:
        return {
            **super()._params(),
            "expectile": self.expectile,
            "beta": self.beta,
            "polyak": self.polyak,
        }

    def _begin(self, data: Mapping[str, Any]) -> None:
        self._target = _mlp(self._obs_size, self.hidden, self._n)
        self._target.load_state_dict(self.nets["q"].state_dict())

    def _after_step(self, step: int) -> None:
        torch = _torch()
        with torch.no_grad():
            for t, p in zip(self._target.parameters(), self.nets["q"].parameters(), strict=True):
                t.mul_(self.polyak).add_((1.0 - self.polyak) * p)

    def _loss(self, batch: Mapping[str, Any]) -> tuple[Any, dict[str, float]]:
        torch = _torch()
        a = batch["action"][:, None]
        with torch.no_grad():
            q_t = self._target(batch["obs"]).gather(1, a)[:, 0]
        v = self.nets["v"](batch["obs"])[:, 0]
        u = q_t - v
        weight = torch.abs(self.expectile - (u < 0).float())
        v_loss = (weight * u**2).mean()
        with torch.no_grad():
            v_next = self.nets["v"](batch["next"])[:, 0]
            y = batch["reward"] + self.gamma * (1.0 - batch["done"]) * v_next
        q_sa = self.nets["q"](batch["obs"]).gather(1, a)[:, 0]
        q_loss = ((q_sa - y) ** 2).mean()
        with torch.no_grad():
            adv_w = torch.exp(self.beta * u).clamp(max=100.0)
        logits = self.nets["pi"](batch["obs"]).masked_fill(~batch["mask"], -math.inf)
        logp = torch.log_softmax(logits, dim=1).gather(1, a)[:, 0]
        pi_loss = -(adv_w * logp).mean()
        total = v_loss + q_loss + pi_loss
        return total, {"v_loss": v_loss.item(), "q_loss": q_loss.item(), "pi_loss": pi_loss.item()}

    def _scores(self, observation: Sequence[float]) -> list[float]:
        torch = _torch()
        with _single_thread(), torch.no_grad():
            x = torch.tensor([self._scaled(observation)])
            return [float(v) for v in self.nets["pi"](x)[0]]

    def q_values(self, observation: Sequence[float]) -> list[float]:
        torch = _torch()
        with _single_thread(), torch.no_grad():
            x = torch.tensor([self._scaled(observation)])
            return [float(v) for v in self.nets["q"](x)[0]]

    def state_value(self, observation: Sequence[float]) -> float:
        """The expectile value network ``V(s)``."""
        torch = _torch()
        with _single_thread(), torch.no_grad():
            return float(self.nets["v"](torch.tensor([self._scaled(observation)]))[0, 0])


AGENT_CLASSES: dict[str, type] = {
    cls.name: cls for cls in (DeepFQIAgent, DeepCQLAgent, DeepBCAgent, DeepBCQAgent, IQLAgent)
}
TORCH_OFFLINE_AGENTS = tuple(AGENT_CLASSES)
