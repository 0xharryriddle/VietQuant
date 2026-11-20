"""Actor-critic policy-gradient agents in pure Python: A2C, natural A2C and PPO.

All three share one function-approximation layer, :class:`PolicyNet`: a softmax policy over
discrete actions or a Gaussian policy over ``Box`` actions (state-independent learned
``log sigma``, in unit coordinates where ``[-1, 1]`` spans the box), on top of a dense network
with ``tanh`` hidden layers.  ``hidden=()`` (the default) is a *linear* policy and a linear
critic; ``hidden=(16,)`` adds one hidden layer.  Gradients are exact (hand-written
back-propagation) and parameters live in one flat list, so agents serialise to JSON.

* :class:`A2CAgent` -- advantage actor-critic (Mnih et al. 2016, synchronous form) with a
  TD(lambda) critic: the critic regresses to the forward-view lambda-returns of each
  ``n_steps`` segment and the actor ascends ``A_t grad log pi`` with ``A_t = G^lambda_t -
  V(s_t)`` (the generalised advantage of Schulman et al. 2016).  ``natural=True`` replaces the
  actor's Adam step by a natural-gradient step (Kakade 2002; Peters & Schaal 2008): the
  conjugate-gradient solution ``F^-1 g`` of the empirical Fisher system, scaled to a KL
  trust region ``max_kl`` as in TRPO (Schulman et al. 2015).
* :class:`PPOAgent` -- proximal policy optimisation with the clipped surrogate objective
  (Schulman et al. 2017) and generalised advantage estimation (Schulman et al. 2016): every
  ``batch_steps`` transitions it runs ``epochs`` passes of minibatch Adam on
  ``min(r A, clip(r, 1 - eps, 1 + eps) A)``, ``r = pi_new / pi_old``, with advantage
  normalisation and optional KL early stopping.

Time limits are handled correctly: a ``terminated`` step bootstraps from 0, a ``truncated`` one
(or a segment cut by ``n_steps``/``batch_steps``) from the critic's value of the next state.
Limits: one environment, no parallel rollouts; rewards of very different scale across tasks
need ``lr_critic`` tuning (advantages are scaled for the actor, values are not).
"""

from __future__ import annotations

import math
import random
from collections.abc import Mapping, Sequence
from typing import Any, NamedTuple

from vietquant.rl.agents import (
    Agent,
    Record,
    _argmax,
    _check_mask,
    _dot,
    _int,
    _num,
)
from vietquant.rl.core import Env
from vietquant.rl.spaces import Box, Discrete

_LOG_STD_FLOOR = -12.0
_LOG_2PI = math.log(2.0 * math.pi)


# ---------------------------------------------------------------------------- network
class _MLP:
    """Dense network with ``tanh`` hidden layers and a linear output; flat parameter layout.

    Layer ``l`` stores its weights row-major (``n_out`` rows of ``n_in``) followed by its biases.
    """

    def __init__(self, sizes: Sequence[int]) -> None:
        self.sizes = [int(s) for s in sizes]
        self.layers: list[tuple[int, int, int, int]] = []
        offset = 0
        for n_in, n_out in zip(self.sizes, self.sizes[1:], strict=False):
            self.layers.append((offset, offset + n_in * n_out, n_in, n_out))
            offset += n_in * n_out + n_out
        self.n_params = offset

    def init(self, rng: random.Random, out_scale: float) -> list[float]:
        """Glorot-uniform hidden layers; output weights ``N(0, out_scale^2)``; zero biases."""
        theta = [0.0] * self.n_params
        for index, (ow, _, n_in, n_out) in enumerate(self.layers):
            last = index == len(self.layers) - 1
            for k in range(n_in * n_out):
                if last:
                    theta[ow + k] = rng.gauss(0.0, out_scale) if out_scale > 0.0 else 0.0
                else:
                    limit = math.sqrt(6.0 / (n_in + n_out))
                    theta[ow + k] = rng.uniform(-limit, limit)
        return theta

    def forward(
        self, theta: Sequence[float], x: Sequence[float]
    ) -> tuple[list[float], list[list[float]]]:
        """Output and the per-layer inputs needed by :meth:`backward`."""
        acts = [list(x)]
        a: list[float] = list(x)
        last = len(self.layers) - 1
        z: list[float] = []
        for index, (ow, ob, n_in, n_out) in enumerate(self.layers):
            z = [
                theta[ob + j] + _dot(theta[ow + j * n_in : ow + (j + 1) * n_in], a)
                for j in range(n_out)
            ]
            if index < last:
                a = [math.tanh(v) for v in z]
                acts.append(a)
        return z, acts

    def backward(
        self,
        theta: Sequence[float],
        acts: Sequence[Sequence[float]],
        d_out: Sequence[float],
        grad: list[float],
    ) -> None:
        """Add ``d_out . d output / d theta`` to ``grad``."""
        d = list(d_out)
        for index in range(len(self.layers) - 1, -1, -1):
            ow, ob, n_in, n_out = self.layers[index]
            a_in = acts[index]
            nxt = [0.0] * n_in if index > 0 else None
            for j in range(n_out):
                dj = d[j]
                if dj == 0.0:
                    continue
                grad[ob + j] += dj
                base = ow + j * n_in
                for i in range(n_in):
                    grad[base + i] += dj * a_in[i]
                if nxt is not None:
                    for i in range(n_in):
                        nxt[i] += dj * theta[base + i]
            if nxt is not None:
                d = [v * (1.0 - a * a) for v, a in zip(nxt, a_in, strict=True)]


class _Adam:
    """Adam (Kingma & Ba 2015) on a flat parameter list."""

    def __init__(self, n: int, lr: float) -> None:
        self.lr, self.t = lr, 0
        self.m, self.v = [0.0] * n, [0.0] * n

    def step(self, theta: list[float], grad: Sequence[float], *, ascent: bool) -> None:
        self.t += 1
        b1, b2 = 0.9, 0.999
        c1, c2 = 1.0 - b1**self.t, 1.0 - b2**self.t
        sign = 1.0 if ascent else -1.0
        for i, g in enumerate(grad):
            m = self.m[i] = b1 * self.m[i] + (1.0 - b1) * g
            v = self.v[i] = b2 * self.v[i] + (1.0 - b2) * g * g
            theta[i] += sign * self.lr * (m / c1) / (math.sqrt(v / c2) + 1e-8)

    def state(self) -> dict[str, Any]:
        return {"t": self.t, "m": list(self.m), "v": list(self.v)}

    def load(self, state: Mapping[str, Any]) -> None:
        m, v = [float(x) for x in state["m"]], [float(x) for x in state["v"]]
        if len(m) != len(self.m) or len(v) != len(self.v):
            raise ValueError("malformed agent state: Adam moments do not match the agent")
        self.t, self.m, self.v = _int("t", state["t"], 0), m, v


def _clip_norm(grad: list[float], limit: float | None) -> None:
    if limit is None:
        return
    norm = math.sqrt(sum(g * g for g in grad))
    if norm > limit:
        scale = limit / norm
        for i in range(len(grad)):
            grad[i] *= scale


# ---------------------------------------------------------------------------- policy
class PolicyNet:
    """A stochastic policy over discrete actions (softmax) or box actions (Gaussian).

    ``theta`` is a flat list: the network parameters, then (Gaussian) one ``log sigma`` per
    action dimension, clamped to ``[log min_std, log max_std]`` when used.  Gaussian actions
    are in unit coordinates and *not* clipped here; map them with ``Agent._unit_to_action``.
    """

    def __init__(
        self,
        n_in: int,
        action_space: Discrete | Box,
        hidden: Sequence[int] = (),
        *,
        init_std: float = 0.5,
        min_std: float = 0.02,
        max_std: float = 2.0,
    ) -> None:
        self.discrete = isinstance(action_space, Discrete)
        self.m = action_space.n if isinstance(action_space, Discrete) else action_space.shape[0]
        self.hidden = tuple(hidden)
        self.net = _MLP([n_in, *self.hidden, self.m])
        self.n_net = self.net.n_params
        self.n_params = self.n_net + (0 if self.discrete else self.m)
        self.init_std, self.min_std, self.max_std = init_std, min_std, max_std

    def init(self, rng: random.Random) -> list[float]:
        theta = self.net.init(rng, 0.01 if self.hidden else 0.0)
        if not self.discrete:
            theta += [math.log(self.init_std)] * self.m
        return theta

    def forward(
        self, theta: Sequence[float], x: Sequence[float]
    ) -> tuple[list[float], list[list[float]]]:
        return self.net.forward(theta, x)

    def stds(self, theta: Sequence[float]) -> list[float]:
        lo, hi = math.log(self.min_std), math.log(self.max_std)
        return [math.exp(min(max(s, lo), hi)) for s in theta[self.n_net :]]

    # discrete ------------------------------------------------------------------------
    @staticmethod
    def probs(logits: Sequence[float], mask: Sequence[bool] | None) -> list[float]:
        top = max(v for i, v in enumerate(logits) if mask is None or mask[i])
        e = [math.exp(v - top) if mask is None or mask[i] else 0.0 for i, v in enumerate(logits)]
        total = sum(e)
        return [v / total for v in e]

    def sample(
        self,
        theta: Sequence[float],
        out: Sequence[float],
        mask: Sequence[bool] | None,
        rng: random.Random,
    ) -> Any:
        """An int action (discrete) or a unit-coordinate vector (Gaussian)."""
        if not self.discrete:
            return [m + s * rng.gauss(0.0, 1.0) for m, s in zip(out, self.stds(theta), strict=True)]
        u, acc, last = rng.random(), 0.0, 0
        for i, p in enumerate(self.probs(out, mask)):
            if p > 0.0:
                last, acc = i, acc + p
                if u < acc:
                    return i
        return last

    def mode(self, out: Sequence[float], mask: Sequence[bool] | None) -> Any:
        return _argmax(out, mask, None) if self.discrete else list(out)

    def log_prob(
        self, theta: Sequence[float], out: Sequence[float], action: Any, mask: Sequence[bool] | None
    ) -> float:
        if self.discrete:
            return math.log(max(self.probs(out, mask)[action], 1e-300))
        total = 0.0
        for a, mu, s in zip(action, out, self.stds(theta), strict=True):
            total -= 0.5 * ((a - mu) / s) ** 2 + math.log(s) + 0.5 * _LOG_2PI
        return total

    def entropy(
        self, theta: Sequence[float], out: Sequence[float], mask: Sequence[bool] | None
    ) -> float:
        if self.discrete:
            return -sum(p * math.log(p) for p in self.probs(out, mask) if p > 0.0)
        return sum(math.log(s) + 0.5 * (1.0 + _LOG_2PI) for s in self.stds(theta))

    def accumulate(
        self,
        theta: Sequence[float],
        acts: Sequence[Sequence[float]],
        out: Sequence[float],
        action: Any,
        mask: Sequence[bool] | None,
        coef: float,
        ent_coef: float,
        grad: list[float],
    ) -> None:
        """Add ``coef * grad log pi(action) + ent_coef * grad H`` to ``grad`` (ascent direction)."""
        if self.discrete:
            p = self.probs(out, mask)
            h = -sum(q * math.log(q) for q in p if q > 0.0)
            dz = [0.0] * self.m
            for k, q in enumerate(p):
                if q > 0.0:
                    dz[k] = coef * ((1.0 if k == action else 0.0) - q)
                    if ent_coef:
                        dz[k] -= ent_coef * q * (math.log(q) + h)
        else:
            stds = self.stds(theta)
            dz = []
            for i, (a, mu, s) in enumerate(zip(action, out, stds, strict=True)):
                dz.append(coef * (a - mu) / (s * s))
                grad[self.n_net + i] += coef * (((a - mu) / s) ** 2 - 1.0) + ent_coef
        self.net.backward(theta, acts, dz, grad)


class _Step(NamedTuple):
    x: list[float]
    action: Any
    mask: Sequence[bool] | None
    logp: float
    reward: float


def gae(
    rewards: Sequence[float],
    values: Sequence[float],
    last_value: float,
    gamma: float,
    lam: float,
) -> list[float]:
    """Generalised advantages ``A_t = sum_k (gamma lam)^k delta_{t+k}`` (Schulman et al. 2016).

    ``delta_t = r_t + gamma V_{t+1} - V_t`` with ``V_T = last_value`` (0 after a terminal
    state).  ``lam = 0`` is the TD(0) advantage and ``lam = 1`` the Monte-Carlo one; ``A_t + V_t``
    is the lambda-return.
    """
    out = [0.0] * len(rewards)
    running = 0.0
    for t in range(len(rewards) - 1, -1, -1):
        nxt = values[t + 1] if t + 1 < len(rewards) else last_value
        running = rewards[t] + gamma * nxt - values[t] + gamma * lam * running
        out[t] = running
    return out


# ---------------------------------------------------------------------------- agents
class _ActorCritic(Agent):
    """Parameters, acting, persistence and the segment loop shared by A2C and PPO."""

    action_kinds = (Discrete, Box)

    def __init__(
        self,
        observation_space: Box,
        action_space: Discrete | Box,
        *,
        hidden: Sequence[int] = (),
        lr: float = 0.01,
        lr_critic: float = 0.01,
        gamma: float = 0.99,
        lam: float = 0.95,
        ent_coef: float = 0.0,
        init_std: float = 0.5,
        min_std: float = 0.02,
        max_std: float = 2.0,
        max_grad_norm: float | None = None,
        **base: Any,
    ) -> None:
        super().__init__(observation_space, action_space, **base)
        if isinstance(hidden, int) or not all(
            isinstance(h, int) and not isinstance(h, bool) and h >= 1 for h in hidden
        ):
            raise ValueError("hidden must be a sequence of positive ints")
        self.hidden = tuple(hidden)
        self.lr = _num("lr", lr, minimum=0.0, open_low=True)
        self.lr_critic = _num("lr_critic", lr_critic, minimum=0.0, open_low=True)
        self.gamma = _num("gamma", gamma, minimum=0.0, maximum=1.0)
        self.lam = _num("lam", lam, minimum=0.0, maximum=1.0)
        self.ent_coef = _num("ent_coef", ent_coef, minimum=0.0)
        self.min_std = _num("min_std", min_std, minimum=0.0, open_low=True)
        self.max_std = _num("max_std", max_std, minimum=self.min_std)
        self.init_std = _num("init_std", init_std, minimum=self.min_std, maximum=self.max_std)
        self.max_grad_norm = (
            None
            if max_grad_norm is None
            else _num("max_grad_norm", max_grad_norm, minimum=0.0, open_low=True)
        )
        n_in = observation_space.shape[0]
        self.policy_net = PolicyNet(
            n_in,
            action_space,
            self.hidden,
            init_std=self.init_std,
            min_std=self.min_std,
            max_std=self.max_std,
        )
        self.critic_net = _MLP([n_in, *self.hidden, 1])
        init_rng = random.Random(f"{self.seed}/init")
        self._theta = self.policy_net.init(init_rng)
        self._phi = self.critic_net.init(init_rng, 0.01 if self.hidden else 0.0)
        self._opt_pi = _Adam(self.policy_net.n_params, self.lr)
        self._opt_v = _Adam(self.critic_net.n_params, self.lr_critic)
        self.updates = 0
        self._buffer: list[tuple[_Step, float, float]] = []  # (step, advantage, return)

    # -- parameters ---------------------------------------------------------------------
    def _params(self) -> dict[str, Any]:
        return {
            **super()._params(),
            "hidden": list(self.hidden),
            "lr": self.lr,
            "lr_critic": self.lr_critic,
            "gamma": self.gamma,
            "lam": self.lam,
            "ent_coef": self.ent_coef,
            "init_std": self.init_std,
            "min_std": self.min_std,
            "max_std": self.max_std,
            "max_grad_norm": self.max_grad_norm,
        }

    def _state(self) -> dict[str, Any]:
        return {
            "theta": list(self._theta),
            "phi": list(self._phi),
            "opt_pi": self._opt_pi.state(),
            "opt_v": self._opt_v.state(),
            "updates": self.updates,
        }

    def _load_state(self, state: Mapping[str, Any]) -> None:
        theta = [float(v) for v in state["theta"]]
        phi = [float(v) for v in state["phi"]]
        if len(theta) != self.policy_net.n_params or len(phi) != self.critic_net.n_params:
            raise ValueError("malformed agent state: parameter counts do not match the agent")
        if not all(math.isfinite(v) for v in (*theta, *phi)):
            raise ValueError("malformed agent state: parameters must be finite")
        self._theta, self._phi = theta, phi
        self._opt_pi.load(state["opt_pi"])
        self._opt_v.load(state["opt_v"])
        self.updates = _int("updates", state["updates"], 0)

    # -- acting -------------------------------------------------------------------------
    def value(self, observation: Sequence[float]) -> float:
        """The critic's estimate of the discounted return from ``observation``."""
        return self.critic_net.forward(self._phi, self._scaled(observation))[0][0]

    def act(
        self,
        observation: Sequence[float],
        mask: Sequence[bool] | None = None,
        *,
        explore: bool = False,
    ) -> Any:
        x = self._scaled(observation)
        if self.policy_net.discrete:
            mask = _check_mask(mask, self.policy_net.m)
        out, _ = self.policy_net.forward(self._theta, x)
        if not explore:
            action = self.policy_net.mode(out, mask)
        else:
            action = self.policy_net.sample(self._theta, out, mask, self._rng)
        return action if self.policy_net.discrete else self._unit_to_action(action)

    # -- training loop -----------------------------------------------------------------
    def _batch_size(self) -> int:
        raise NotImplementedError

    def _update(self) -> None:
        raise NotImplementedError

    def _consume(self, segment: list[_Step], last_value: float) -> None:
        """Add the segment's advantages and returns to the batch; update when it is full."""
        values = [self.critic_net.forward(self._phi, s.x)[0][0] for s in segment]
        advantages = gae([s.reward for s in segment], values, last_value, self.gamma, self.lam)
        for s, adv, v in zip(segment, advantages, values, strict=True):
            self._buffer.append((s, adv, adv + v))
        if len(self._buffer) >= self._batch_size():
            self._update()

    def _learn(self, env: Env, episodes: int, seed: int, callback: Any) -> list[Record]:
        self._buffer = []
        records = super()._learn(env, episodes, seed, callback)
        if self._buffer:
            self._update()
        return records

    def _critic_step(self, xs: Sequence[Sequence[float]], targets: Sequence[float]) -> float:
        """One Adam step on ``mean 0.5 (V - target)^2``; returns the loss."""
        grad = [0.0] * self.critic_net.n_params
        loss = 0.0
        for x, g in zip(xs, targets, strict=True):
            v, acts = self.critic_net.forward(self._phi, x)
            err = v[0] - g
            loss += 0.5 * err * err
            self.critic_net.backward(self._phi, acts, [err], grad)
        n = len(xs)
        grad = [g / n for g in grad]
        _clip_norm(grad, self.max_grad_norm)
        self._opt_v.step(self._phi, grad, ascent=False)
        return loss / n

    def _train_episode(self, env: Env, observation: tuple[float, ...]) -> tuple[float, int, Record]:
        net = self.policy_net
        segment: list[_Step] = []
        total, steps = 0.0, 0
        while True:
            x = self._scaled(observation)
            mask = _check_mask(env.action_mask(), net.m) if net.discrete else None
            out, _ = net.forward(self._theta, x)
            drawn = net.sample(self._theta, out, mask, self._rng)
            logp = net.log_prob(self._theta, out, drawn, mask)
            action = drawn if net.discrete else self._unit_to_action(drawn)
            observation, reward, terminated, truncated, _ = env.step(action)
            segment.append(_Step(x, drawn, mask, logp, reward))
            total, steps = total + reward, steps + 1
            done = terminated or truncated
            if done or len(segment) >= max(self._batch_size() - len(self._buffer), 1):
                last = 0.0 if terminated else self.value(observation)
                self._consume(segment, last)
                segment = []
            if done:
                break
        x = self._scaled(observation)
        out, _ = net.forward(self._theta, x)
        key = "entropy" if net.discrete else "mean_std"
        diagnostic = (
            net.entropy(self._theta, out, None)
            if net.discrete
            else sum(net.stds(self._theta)) / net.m
        )
        return total, steps, {key: diagnostic, "updates": self.updates}


class A2CAgent(_ActorCritic):
    """Advantage actor-critic with a TD(lambda) critic; optional natural-gradient actor.

    Every ``n_steps`` transitions (or at the end of an episode) one update is made on that
    segment: ``G^lambda`` targets from :func:`gae` train the critic (Adam, ``lr_critic``) and
    the actor ascends ``mean_t (A_t / s) grad log pi(a_t|s_t) + ent_coef grad H`` where ``s``
    is a running RMS of the advantages (so ``lr`` does not depend on the reward scale).  With
    ``natural=True`` the actor direction is ``F^-1 g`` (``F`` the empirical Fisher matrix of
    the segment plus ``damping``; ``cg_iters`` conjugate-gradient steps) rescaled so that the
    quadratic KL estimate ``0.5 d' F d`` equals ``max_kl``, and ``lr`` is unused for the actor.
    ``lam=1`` gives a Monte-Carlo critic, ``lam=0`` one-step TD.  Limits: segments are short
    and correlated, so it is noisier than PPO; use small ``lr`` or the natural step for stability.
    """

    name = "a2c"

    def __init__(
        self,
        observation_space: Box,
        action_space: Discrete | Box,
        *,
        n_steps: int = 32,
        natural: bool = False,
        max_kl: float = 0.01,
        cg_iters: int = 10,
        damping: float = 0.01,
        **params: Any,
    ) -> None:
        super().__init__(observation_space, action_space, **params)
        self.n_steps = _int("n_steps", n_steps)
        if not isinstance(natural, bool):
            raise ValueError("natural must be a bool")
        self.natural = natural
        self.max_kl = _num("max_kl", max_kl, minimum=0.0, open_low=True)
        self.cg_iters = _int("cg_iters", cg_iters)
        self.damping = _num("damping", damping, minimum=0.0, open_low=True)
        self._adv_ms: float | None = None

    def _params(self) -> dict[str, Any]:
        return {
            **super()._params(),
            "n_steps": self.n_steps,
            "natural": self.natural,
            "max_kl": self.max_kl,
            "cg_iters": self.cg_iters,
            "damping": self.damping,
        }

    def _state(self) -> dict[str, Any]:
        return {**super()._state(), "adv_ms": self._adv_ms}

    def _load_state(self, state: Mapping[str, Any]) -> None:
        super()._load_state(state)
        self._adv_ms = None if state["adv_ms"] is None else float(state["adv_ms"])

    def _batch_size(self) -> int:
        return self.n_steps

    def _natural_direction(
        self, scores: Sequence[Sequence[float]], g: Sequence[float]
    ) -> list[float]:
        """``d = sqrt(2 max_kl / x'Fx) x`` with ``F x = g`` solved by conjugate gradients."""
        n = len(scores)

        def fisher_vector(v: Sequence[float]) -> list[float]:
            out = [self.damping * c for c in v]
            for s in scores:
                w = _dot(s, v) / n
                for i, si in enumerate(s):
                    out[i] += w * si
            return out

        x = [0.0] * len(g)
        r = list(g)
        p = list(r)
        rs = _dot(r, r)
        for _ in range(self.cg_iters):
            if rs < 1e-20:
                break
            fp = fisher_vector(p)
            alpha = rs / max(_dot(p, fp), 1e-30)
            x = [xi + alpha * pi for xi, pi in zip(x, p, strict=True)]
            r = [ri - alpha * fi for ri, fi in zip(r, fp, strict=True)]
            rs_new = _dot(r, r)
            p = [ri + rs_new / rs * pi for ri, pi in zip(r, p, strict=True)]
            rs = rs_new
        curvature = max(_dot(x, fisher_vector(x)), 1e-30)
        step = math.sqrt(2.0 * self.max_kl / curvature)
        return [step * xi for xi in x]

    def _update(self) -> None:
        net = self.policy_net
        batch, self._buffer = self._buffer, []
        advantages = [a for _, a, _ in batch]
        mean_sq = sum(a * a for a in advantages) / len(advantages)
        self._adv_ms = mean_sq if self._adv_ms is None else 0.9 * self._adv_ms + 0.1 * mean_sq
        scale = math.sqrt(self._adv_ms) + 1e-8
        n = len(batch)
        grad = [0.0] * net.n_params
        scores: list[list[float]] = []
        for s, adv, _ in batch:
            out, acts = net.forward(self._theta, s.x)
            if self.natural:
                score = [0.0] * net.n_params
                net.accumulate(self._theta, acts, out, s.action, s.mask, 1.0, 0.0, score)
                scores.append(score)
            net.accumulate(
                self._theta, acts, out, s.action, s.mask, adv / (scale * n), self.ent_coef / n, grad
            )
        _clip_norm(grad, self.max_grad_norm)
        if self.natural:
            direction = self._natural_direction(scores, grad)
            self._theta = [t + d for t, d in zip(self._theta, direction, strict=True)]
        else:
            self._opt_pi.step(self._theta, grad, ascent=True)
        self._critic_step([s.x for s, _, _ in batch], [g for _, _, g in batch])
        self.updates += 1


class PPOAgent(_ActorCritic):
    """PPO-clip with GAE (Schulman et al. 2017) for softmax and Gaussian policies.

    Transitions are collected (across episodes) until ``batch_steps`` are available; each
    collected segment gets generalised advantages ``A`` and returns ``A + V`` under the
    behaviour critic.  Then, for ``epochs`` passes over shuffled minibatches of ``minibatch``
    transitions, the actor ascends ``mean min(r A, clip(r, 1-clip, 1+clip) A) +
    ent_coef H`` with ``r = pi(a|s) / pi_old(a|s)`` (advantages normalised over the batch
    unless ``normalize_advantage=False``) and the critic descends ``0.5 (V - (A + V_old))^2``
    (both Adam).  A pass stops early once the mean ``log pi_old - log pi`` exceeds
    ``1.5 target_kl`` (when ``target_kl`` is set).  A partial batch left at the end of
    ``learn`` is used for a final update.  Limits: needs on the order of ``batch_steps`` times
    tens of updates of experience; the tiny pure-Python networks are for research on small
    problems, not for large-scale training (see the ``sb3:*`` agents for that).
    """

    name = "ppo"

    def __init__(
        self,
        observation_space: Box,
        action_space: Discrete | Box,
        *,
        batch_steps: int = 512,
        minibatch: int = 128,
        epochs: int = 4,
        clip: float = 0.2,
        target_kl: float | None = None,
        normalize_advantage: bool = True,
        **params: Any,
    ) -> None:
        super().__init__(observation_space, action_space, **params)
        self.batch_steps = _int("batch_steps", batch_steps)
        self.minibatch = _int("minibatch", minibatch)
        self.epochs = _int("epochs", epochs)
        self.clip = _num("clip", clip, minimum=0.0, maximum=1.0, open_low=True)
        self.target_kl = (
            None if target_kl is None else _num("target_kl", target_kl, minimum=0.0, open_low=True)
        )
        if not isinstance(normalize_advantage, bool):
            raise ValueError("normalize_advantage must be a bool")
        self.normalize_advantage = normalize_advantage

    def _params(self) -> dict[str, Any]:
        return {
            **super()._params(),
            "batch_steps": self.batch_steps,
            "minibatch": self.minibatch,
            "epochs": self.epochs,
            "clip": self.clip,
            "target_kl": self.target_kl,
            "normalize_advantage": self.normalize_advantage,
        }

    def _batch_size(self) -> int:
        return self.batch_steps

    def _update(self) -> None:
        net = self.policy_net
        batch, self._buffer = self._buffer, []
        advs = [a for _, a, _ in batch]
        if self.normalize_advantage and len(advs) > 1:
            mean = sum(advs) / len(advs)
            std = math.sqrt(sum((a - mean) ** 2 for a in advs) / len(advs)) + 1e-8
            advs = [(a - mean) / std for a in advs]
        order = list(range(len(batch)))
        for _ in range(self.epochs):
            self._rng.shuffle(order)
            kl_sum = 0.0
            for start in range(0, len(order), self.minibatch):
                idx = order[start : start + self.minibatch]
                grad = [0.0] * net.n_params
                for i in idx:
                    s, _, _ = batch[i]
                    out, acts = net.forward(self._theta, s.x)
                    logp = net.log_prob(self._theta, out, s.action, s.mask)
                    ratio = math.exp(min(max(logp - s.logp, -20.0), 20.0))
                    adv = advs[i]
                    kl_sum += s.logp - logp
                    active = ratio < 1.0 + self.clip if adv >= 0.0 else ratio > 1.0 - self.clip
                    coef = ratio * adv / len(idx) if active else 0.0
                    net.accumulate(
                        self._theta,
                        acts,
                        out,
                        s.action,
                        s.mask,
                        coef,
                        self.ent_coef / len(idx),
                        grad,
                    )
                _clip_norm(grad, self.max_grad_norm)
                self._opt_pi.step(self._theta, grad, ascent=True)
                self._critic_step([batch[i][0].x for i in idx], [batch[i][2] for i in idx])
            self.updates += 1
            if self.target_kl is not None and kl_sum / len(batch) > 1.5 * self.target_kl:
                break
