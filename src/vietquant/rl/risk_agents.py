"""Risk-sensitive reinforcement learning: tail risk, variance and exponential utility.

Risk-neutral RL maximises the *expected* return, which for trading is rarely what is wanted: a
strategy with a high mean and a fat left tail is a bad strategy.  These agents change the
objective (all pure Python, JSON round-trip, deterministic given ``seed``):

* :class:`CVaRPolicyGradientAgent` -- maximises ``CVaR_alpha`` of the *episode return* (the mean
  of the worst ``alpha`` fraction of episodes), Tamar, Glassner & Mannor (2015), *Optimizing
  the CVaR via sampling*.  With ``nu`` the ``alpha``-quantile (VaR) of the return ``R`` the
  gradient is ``grad CVaR = E[(R - nu) 1{R <= nu} grad log P(tau)] / alpha``; the agent
  estimates it from batches of episodes.
* :class:`MeanVariancePolicyGradientAgent` -- maximises ``E[R] - lambda Var[R]`` following
  Tamar, Di Castro & Mannor (2012), *Policy gradients with variance related risk criteria*:
  ``grad Var = grad E[R^2] - 2 E[R] grad E[R]`` gives the per-episode weight
  ``R (1 + 2 lambda mu) - lambda R^2`` on ``grad log P(tau)``.
* :class:`ExponentialUtilityQAgent` -- tabular Q-learning for the entropic (exponential
  utility) criterion ``(1/beta) log E exp(beta * return)`` (Howard & Matheson 1972; Borkar 2002,
  *Q-learning for risk-sensitive control*; Shen, Stannat & Obermayer 2014, *Risk-sensitive
  Markov control processes*).  The risk-sensitive Bellman equation is
  ``Q(s, a) = (1/beta) log E exp(beta (r + gamma max_a' Q(s', a')))``; its stochastic-
  approximation fixed point is reached by
  ``Q += alpha (exp(beta delta) - 1) / beta`` with the usual TD error ``delta``.  ``beta < 0``
  is risk-averse (``Q ~ mean + beta/2 * variance``), ``beta > 0`` risk-seeking, ``beta -> 0``
  ordinary Q-learning.

Policy-gradient agents act on the same policies as :mod:`vietquant.rl.policy_gradient`
(softmax or Gaussian, optional hidden layers, Adam).  They learn from *episode* returns, so
they need many short episodes or many episodes per batch (``batch_episodes``); the policy is
updated once per batch, and an incomplete last batch of ``learn`` is used too.  ``gamma`` discounts
the within-episode return that is risk-adjusted (``1`` by default: the plain episode return).
Limits: batch estimates of a tail statistic are noisy (``alpha * batch_episodes`` episodes
carry the signal), the quantile estimate is biased for small batches, and none of them
accounts for risk *across* episodes beyond the return distribution it sees.
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from vietquant.rl.agents import (
    Agent,
    QLearningAgent,
    Record,
    _check_mask,
    _int,
    _num,
)
from vietquant.rl.core import Env
from vietquant.rl.policy_gradient import PolicyNet, _Adam, _clip_norm
from vietquant.rl.spaces import Box, Discrete


def empirical_var(values: Sequence[float], alpha: float) -> float:
    """The lower ``alpha``-quantile of ``values`` (the return at the edge of the worst tail)."""
    if not values:
        raise ValueError("values must not be empty")
    ordered = sorted(values)
    return ordered[max(math.ceil(alpha * len(ordered)) - 1, 0)]


def empirical_cvar(values: Sequence[float], alpha: float) -> float:
    """Mean of the worst ``alpha`` fraction of ``values`` (at least one value)."""
    _num("alpha", alpha, minimum=0.0, open_low=True, maximum=1.0)
    nu = empirical_var(values, alpha)
    tail = [v for v in values if v <= nu]
    return sum(tail) / len(tail)


def entropic_utility(values: Sequence[float], beta: float) -> float:
    """Certainty equivalent ``(1/beta) log mean exp(beta v)`` (the mean at ``beta = 0``)."""
    beta = _num("beta", beta)
    if beta == 0.0:
        return sum(values) / len(values)
    top = max(beta * v for v in values)
    return (top + math.log(sum(math.exp(beta * v - top) for v in values) / len(values))) / beta


# ---------------------------------------------------------------------------- policy gradients
class _BatchPolicyGradient(Agent):
    """Episode-batch policy gradient with a pluggable per-episode weight ``w_i``.

    Update: ``theta += Adam(mean_i w_i sum_t grad log pi(a_t|s_t))`` over the batch, with
    ``w_i`` supplied by ``_weights(returns)``.
    """

    action_kinds = (Discrete, Box)

    def __init__(
        self,
        observation_space: Box,
        action_space: Discrete | Box,
        *,
        hidden: Sequence[int] = (),
        lr: float = 0.05,
        batch_episodes: int = 32,
        gamma: float = 1.0,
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
        self.batch_episodes = _int("batch_episodes", batch_episodes, 2)
        self.gamma = _num("gamma", gamma, minimum=0.0, maximum=1.0)
        self.ent_coef = _num("ent_coef", ent_coef, minimum=0.0)
        self.min_std = _num("min_std", min_std, minimum=0.0, open_low=True)
        self.max_std = _num("max_std", max_std, minimum=self.min_std)
        self.init_std = _num("init_std", init_std, minimum=self.min_std, maximum=self.max_std)
        self.max_grad_norm = (
            None
            if max_grad_norm is None
            else _num("max_grad_norm", max_grad_norm, minimum=0.0, open_low=True)
        )
        self.policy_net = PolicyNet(
            observation_space.shape[0],
            action_space,
            self.hidden,
            init_std=self.init_std,
            min_std=self.min_std,
            max_std=self.max_std,
        )
        self._theta = self.policy_net.init(random.Random(f"{self.seed}/init"))
        self._opt = _Adam(self.policy_net.n_params, self.lr)
        self.updates = 0
        #: Diagnostics of the last update (not persisted).
        self.last_update: dict[str, float] = {}
        self._batch: list[tuple[list[tuple[list[float], Any, Any]], float]] = []

    # -- to implement ---------------------------------------------------------------------
    def _weights(self, returns: Sequence[float]) -> list[float]:
        raise NotImplementedError

    # -- persistence ----------------------------------------------------------------------
    def _params(self) -> dict[str, Any]:
        return {
            **super()._params(),
            "hidden": list(self.hidden),
            "lr": self.lr,
            "batch_episodes": self.batch_episodes,
            "gamma": self.gamma,
            "ent_coef": self.ent_coef,
            "init_std": self.init_std,
            "min_std": self.min_std,
            "max_std": self.max_std,
            "max_grad_norm": self.max_grad_norm,
        }

    def _state(self) -> dict[str, Any]:
        return {"theta": list(self._theta), "opt": self._opt.state(), "updates": self.updates}

    def _load_state(self, state: Mapping[str, Any]) -> None:
        theta = [float(v) for v in state["theta"]]
        if len(theta) != self.policy_net.n_params or not all(math.isfinite(v) for v in theta):
            raise ValueError("malformed agent state: parameters do not match the agent")
        self._theta = theta
        self._opt.load(state["opt"])
        self.updates = _int("updates", state["updates"], 0)

    # -- acting ---------------------------------------------------------------------------
    def action_probabilities(
        self, observation: Sequence[float], mask: Sequence[bool] | None = None
    ) -> list[float]:
        """The softmax policy at ``observation`` (discrete actions only)."""
        if not self.policy_net.discrete:
            raise ValueError("action_probabilities needs a discrete action space")
        out, _ = self.policy_net.forward(self._theta, self._scaled(observation))
        return self.policy_net.probs(out, _check_mask(mask, self.policy_net.m))

    def act(
        self,
        observation: Sequence[float],
        mask: Sequence[bool] | None = None,
        *,
        explore: bool = False,
    ) -> Any:
        net = self.policy_net
        if net.discrete:
            mask = _check_mask(mask, net.m)
        out, _ = net.forward(self._theta, self._scaled(observation))
        action = net.sample(self._theta, out, mask, self._rng) if explore else net.mode(out, mask)
        return action if net.discrete else self._unit_to_action(action)

    # -- learning -------------------------------------------------------------------------
    def _learn(
        self, env: Env, episodes: int, seed: int, callback: Callable[[Record], None] | None
    ) -> list[Record]:
        self._batch = []
        records = super()._learn(env, episodes, seed, callback)
        if self._batch:
            self._update()
        return records

    def _train_episode(self, env: Env, observation: tuple[float, ...]) -> tuple[float, int, Record]:
        net = self.policy_net
        trajectory: list[tuple[list[float], Any, Any]] = []
        total, discounted, discount, steps = 0.0, 0.0, 1.0, 0
        while True:
            x = self._scaled(observation)
            mask = _check_mask(env.action_mask(), net.m) if net.discrete else None
            out, _ = net.forward(self._theta, x)
            drawn = net.sample(self._theta, out, mask, self._rng)
            action = drawn if net.discrete else self._unit_to_action(drawn)
            observation, reward, terminated, truncated, _ = env.step(action)
            trajectory.append((x, drawn, mask))
            total, steps = total + reward, steps + 1
            discounted += discount * reward
            discount *= self.gamma
            if terminated or truncated:
                break
        self._batch.append((trajectory, discounted))
        if len(self._batch) >= self.batch_episodes:
            self._update()
        return total, steps, {"updates": self.updates}

    def _update(self) -> None:
        net = self.policy_net
        batch, self._batch = self._batch, []
        returns = [r for _, r in batch]
        weights = self._weights(returns)
        grad = [0.0] * net.n_params
        n = len(batch)
        for (trajectory, _), w in zip(batch, weights, strict=True):
            for x, drawn, mask in trajectory:
                out, acts = net.forward(self._theta, x)
                net.accumulate(
                    self._theta,
                    acts,
                    out,
                    drawn,
                    mask,
                    w / n,
                    self.ent_coef / (n * len(trajectory)),
                    grad,
                )
        _clip_norm(grad, self.max_grad_norm)
        self._opt.step(self._theta, grad, ascent=True)
        self.updates += 1


def _leave_one_out_baseline(values: Sequence[float]) -> list[float]:
    """``values[i]`` minus the mean of the others: an unbiased score-function baseline."""
    n, total = len(values), sum(values)
    if n < 2:
        return list(values)
    return [v - (total - v) / (n - 1) for v in values]


class CVaRPolicyGradientAgent(_BatchPolicyGradient):
    """CVaR policy gradient (Tamar, Glassner & Mannor 2015).

    Maximises ``CVaR_alpha(R)``, the expected return of the worst ``alpha`` fraction of
    episodes.  Per batch of ``batch_episodes`` episodes with returns ``R_i`` it takes
    ``nu`` = the ``alpha``-quantile of ``R_i`` (the VaR) and the weights
    ``w_i = (R_i - nu) 1{R_i <= nu} / alpha``: only tail episodes carry gradient, in
    proportion to how far below the VaR they ended.  With ``baseline=True`` (default) the
    leave-one-out mean of the weights is subtracted, which keeps the estimator unbiased (the
    score function has zero mean) and removes most of its variance.  ``alpha = 1`` is the
    risk-neutral policy gradient.  Use ``batch_episodes * alpha >= 3`` or the tail estimate is
    pure noise.
    """

    name = "cvar_pg"

    def __init__(
        self,
        observation_space: Box,
        action_space: Discrete | Box,
        *,
        alpha: float = 0.1,
        baseline: bool = True,
        **params: Any,
    ) -> None:
        super().__init__(observation_space, action_space, **params)
        self.alpha = _num("alpha", alpha, minimum=0.0, open_low=True, maximum=1.0)
        if not isinstance(baseline, bool):
            raise ValueError("baseline must be a bool")
        self.baseline = baseline

    def _params(self) -> dict[str, Any]:
        return {**super()._params(), "alpha": self.alpha, "baseline": self.baseline}

    def _weights(self, returns: Sequence[float]) -> list[float]:
        nu = empirical_var(returns, self.alpha)
        weights = [(r - nu) / self.alpha if r <= nu else 0.0 for r in returns]
        self.last_update = {
            "var": nu,
            "cvar": empirical_cvar(returns, self.alpha),
            "mean_return": sum(returns) / len(returns),
        }
        return _leave_one_out_baseline(weights) if self.baseline else weights


class MeanVariancePolicyGradientAgent(_BatchPolicyGradient):
    """Mean-variance policy gradient (Tamar, Di Castro & Mannor 2012).

    Maximises ``J - lambda Var[R]`` for the episode return ``R`` (``lambda = risk_aversion``).
    Since ``grad Var = grad E[R^2] - 2 E[R] grad E[R]``, the gradient is
    ``E[(R (1 + 2 lambda mu) - lambda R^2) grad log P(tau)]`` with ``mu = E[R]``; the agent
    plugs in the mean of the *other* episodes of the batch for ``mu`` (so the estimate of ``mu``
    is independent of the episode it weights) and subtracts the leave-one-out mean of the
    weights as a baseline.  ``risk_aversion = 0`` is the risk-neutral policy gradient.
    """

    name = "mean_variance_pg"

    def __init__(
        self,
        observation_space: Box,
        action_space: Discrete | Box,
        *,
        risk_aversion: float = 0.1,
        **params: Any,
    ) -> None:
        super().__init__(observation_space, action_space, **params)
        self.risk_aversion = _num("risk_aversion", risk_aversion, minimum=0.0)

    def _params(self) -> dict[str, Any]:
        return {**super()._params(), "risk_aversion": self.risk_aversion}

    def _weights(self, returns: Sequence[float]) -> list[float]:
        n, total = len(returns), sum(returns)
        lam = self.risk_aversion
        weights = []
        for r in returns:
            mu = (total - r) / (n - 1)
            weights.append(r * (1.0 + 2.0 * lam * mu) - lam * r * r)
        mean = total / n
        self.last_update = {
            "mean_return": mean,
            "variance": sum((r - mean) ** 2 for r in returns) / (n - 1),
        }
        return _leave_one_out_baseline(weights)


# ---------------------------------------------------------------------------- Q-learning
class ExponentialUtilityQAgent(QLearningAgent):
    """Tabular risk-sensitive Q-learning for the entropic criterion (``beta`` = risk parameter).

    ``Q(s, a)`` estimates the certainty equivalent ``(1/beta) log E exp(beta G)`` of the
    discounted return ``G`` after ``a`` in ``s`` (then acting greedily).  After each transition
    with ``delta = r + gamma max_a' Q(s', a') - Q(s, a)`` it applies
    ``Q(s, a) += alpha (exp(beta delta) - 1) / beta``, whose expected change vanishes exactly at
    the risk-sensitive Bellman fixed point (derivation: ``E exp(beta delta) = 1``).  For small
    ``beta delta`` it is plain Q-learning; for ``beta < 0`` losses (``delta < 0``) are
    amplified and gains compressed, so the greedy policy avoids actions with a fat left tail
    even at a lower mean; ``beta > 0`` is risk-seeking.  The exponent is clipped to
    ``[-max_exponent, max_exponent]`` to avoid overflow.  Same binning, exploration and
    persistence as :class:`~vietquant.rl.agents.QLearningAgent`.  Limits: the update is a
    high-variance stochastic approximation for large ``|beta|`` (use a small ``alpha``), and
    the discounted entropic recursion is a *recursive* risk measure, not the entropic risk of
    the whole discounted return.
    """

    name = "exp_utility_q"

    def __init__(
        self,
        observation_space: Box,
        action_space: Discrete | Box,
        *,
        beta: float = -1.0,
        max_exponent: float = 20.0,
        **params: Any,
    ) -> None:
        super().__init__(observation_space, action_space, **params)
        self.beta = _num("beta", beta)
        self.max_exponent = _num("max_exponent", max_exponent, minimum=0.0, open_low=True)

    def _params(self) -> dict[str, Any]:
        return {**super()._params(), "beta": self.beta, "max_exponent": self.max_exponent}

    def _apply(self, key: tuple[int, ...], action: int, delta: float) -> None:
        if self.beta == 0.0:
            step = delta
        else:
            exponent = min(max(self.beta * delta, -self.max_exponent), self.max_exponent)
            step = math.expm1(exponent) / self.beta
        self._q.setdefault(key, list(self._default))[action] += self.alpha * step
