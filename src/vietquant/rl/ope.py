"""Off-policy evaluation (OPE): estimate a policy's value from data logged by another policy.

Given a :class:`~vietquant.rl.offline.TransitionDataset` collected with a behaviour policy
``b`` (action probabilities stored), these estimators approximate the expected discounted
return ``V(pi) = E_pi[sum_t gamma^t r_t]`` of a *different* target policy ``pi`` without running
it.  In finance this is the only honest way to vet a learned policy before it touches money.

Notation: ``rho_t = pi(a_t|s_t) / b(a_t|s_t)``, ``w_i = prod_t rho_t`` for episode ``i``,
``G_i = sum_t gamma^t r_t``.  Estimators (all over episodes, discrete actions):

* **IS**, ``mean_i w_i G_i``: unbiased, enormous variance for long horizons.
* **WIS**, ``sum_i w_i G_i / sum_i w_i``: self-normalised; biased (consistent), far lower
  variance (Precup, Sutton & Singh 2000; Thomas 2015).
* **PDIS**, ``mean_i sum_t gamma^t r_t prod_{k<=t} rho_k``: per-decision IS, unbiased, uses that a
  reward does not depend on later actions (Precup et al. 2000).
* **WPDIS**: PDIS with per-time self-normalisation (Thomas 2015, thesis section 3.7).
* **DR**, doubly robust (Jiang & Li 2016, ICML; Thomas & Brunskill 2016): with
  ``V_DR^t = Vhat(s_t) + rho_t (r_t + gamma V_DR^{t+1} - Qhat(s_t, a_t))`` and
  ``Vhat(s) = sum_a pi(a|s) Qhat(s, a)``: unbiased whatever ``Qhat`` is (it only changes the
  variance) and low-variance when ``Qhat`` is good.  ``Qhat`` is a Fitted Q Evaluation
  model fitted with cross-fitting over episodes (``folds``), so it never sees the episode it
  corrects.
* **FQE**, direct method (Le, Voloshin & Yue 2019, ICML): fit ``Q^pi`` by regression on
  ``r + gamma sum_a' pi(a'|s') Q(s', a')`` and average ``Vhat`` over initial states.  Low
  variance, biased wherever the model class or data coverage is wrong.
* **behaviour**: the mean logged return, the baseline to improve on.

Confidence intervals are percentile bootstraps over *episodes* (episodes are the iid unit);
``ess`` is Kish's effective sample size ``(sum w)^2 / sum w^2`` of the trajectory weights: a
value far below the number of episodes warns that the estimate rests on a few trajectories.
For DR and FQE the model refit is only included in the FQE interval (``fqe_n_boot`` refits);
the DR interval conditions on the cross-fitted model.

**Requirements and limits.**  Discrete actions; ``behaviour_probs`` in the dataset; the
behaviour must give positive probability to every action the target can take (coverage),
otherwise IS-type estimates are biased; the target must be a function of the observation and
the action mask only (:func:`~vietquant.rl.offline.action_probabilities`).  Truncated episodes
count as finite-horizon returns (no tail correction), so ``V`` is the value of the episodes
as logged.  ``clip`` caps each ``rho_t`` (a bias for variance trade).
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from vietquant.rl.agents import _int, _num
from vietquant.rl.core import Env
from vietquant.rl.offline import (
    FittedQAgent,
    TransitionDataset,
    action_probabilities,
)
from vietquant.rl.spaces import Box, Discrete
from vietquant.tables import Table

__all__ = [
    "METHODS",
    "doubly_robust",
    "effective_sample_size",
    "evaluate_offline",
    "fitted_q_evaluation",
    "importance_sampling",
    "monte_carlo_value",
    "per_decision_importance_sampling",
    "target_probabilities",
    "weighted_importance_sampling",
    "weighted_per_decision_importance_sampling",
]

METHODS = ("behaviour", "is", "wis", "pdis", "wpdis", "dr", "fqe")
Policy = Callable[..., Any]


def effective_sample_size(weights: Sequence[float]) -> float:
    """Kish's ``(sum w)^2 / sum w^2``; 0 when all weights are 0."""
    total = sum(weights)
    square = sum(w * w for w in weights)
    return 0.0 if square == 0.0 else total * total / square


def target_probabilities(dataset: TransitionDataset, policy: Any) -> list[float]:
    """``pi(a_t | s_t)`` of the logged action in every row."""
    _need_discrete(dataset)
    out = []
    cache: dict[tuple[Any, Any], list[float]] = {}
    n = dataset.n_actions
    assert n is not None
    for i in range(len(dataset)):
        mask = None if dataset.masks is None else dataset.masks[i]
        key = (dataset.observations[i], mask)
        if key not in cache:
            cache[key] = action_probabilities(policy, dataset.observations[i], mask, n)
        out.append(cache[key][dataset.actions[i]])
    return out


def _need_discrete(dataset: TransitionDataset) -> None:
    if not dataset.discrete:
        raise ValueError("off-policy evaluation needs discrete actions")


class _Context:
    """Per-episode quantities shared by the estimators for one (dataset, policy, gamma)."""

    def __init__(
        self, dataset: TransitionDataset, policy: Any, gamma: float, clip: float | None
    ) -> None:
        _need_discrete(dataset)
        self.dataset, self.policy = dataset, policy
        self.gamma = _num("gamma", gamma, minimum=0.0, maximum=1.0)
        if clip is not None:
            clip = _num("clip", clip, minimum=0.0, open_low=True)
        self.n = dataset.n_actions
        assert self.n is not None
        self._cache: dict[tuple[Any, Any], list[float]] = {}
        self.pi_cur = [
            self._probs(
                dataset.observations[i], None if dataset.masks is None else dataset.masks[i]
            )
            for i in range(len(dataset))
        ]
        self.bounds = dataset.episode_bounds
        self.rewards = [list(dataset.rewards[lo:hi]) for lo, hi in self.bounds]
        self._clip = clip
        self._rho: list[list[float]] | None = None
        self._models: dict[Any, Any] = {}

    def _probs(self, obs: tuple[float, ...], mask: Any) -> list[float]:
        key = (obs, mask)
        if key not in self._cache:
            self._cache[key] = action_probabilities(self.policy, obs, mask, self.n)
        return self._cache[key]

    @property
    def rho(self) -> list[list[float]]:
        """Per-step ratios ``pi / b`` (clipped) for each episode."""
        if self._rho is None:
            probs = self.dataset.behaviour_probs
            if probs is None:
                raise ValueError(
                    "the dataset has no behaviour_probs; collect with an EpsilonGreedyPolicy "
                    "(or any policy exposing probs) to use importance sampling and DR"
                )
            out = []
            for lo, hi in self.bounds:
                ratios = []
                for i in range(lo, hi):
                    r = self.pi_cur[i][self.dataset.actions[i]] / probs[i]
                    ratios.append(min(r, self._clip) if self._clip is not None else r)
                out.append(ratios)
            self._rho = out
        return self._rho

    def returns(self) -> list[float]:
        out = []
        for rewards in self.rewards:
            g = 0.0
            for r in reversed(rewards):
                g = r + self.gamma * g
            out.append(g)
        return out

    def weights(self) -> list[float]:
        return [math.prod(r) for r in self.rho]

    def pdis_terms(self) -> list[float]:
        out = []
        for rewards, rho in zip(self.rewards, self.rho, strict=True):
            cum, disc, total = 1.0, 1.0, 0.0
            for r, p in zip(rewards, rho, strict=True):
                cum *= p
                total += disc * cum * r
                disc *= self.gamma
            out.append(total)
        return out

    # -- fitted Q models
    def fqe_model(
        self,
        rows: Sequence[int] | None,
        spec: Mapping[str, Any],
        space: Box | None,
        dataset: TransitionDataset | None = None,
    ) -> FittedQAgent:
        """FQE model trained on the episodes ``rows`` (all if ``None``)."""
        data = dataset or self.dataset
        box = space or self.dataset.observation_box()
        model = FittedQAgent(box, Discrete(self.n), gamma=self.gamma, **spec)
        if rows is None:
            sub = data
            row_ids = list(range(len(data)))
        else:
            sub = data.subset(rows)
            row_ids = [i for p in rows for i in range(*self.bounds[p])]
        nxt = []
        for i in row_ids:
            mask = None if self.dataset.next_masks is None else self.dataset.next_masks[i]
            nxt.append(self._probs(self.dataset.next_observations[i], mask))
        model.fit_policy_evaluation(sub, nxt)
        return model

    def v_hat(self, model: FittedQAgent, i: int) -> tuple[float, float]:
        """``(Qhat(s_i, a_i), Vhat(s_i))`` under ``pi``."""
        q = model.q_values(self.dataset.observations[i])
        v = sum(p * x for p, x in zip(self.pi_cur[i], q, strict=True))
        return q[self.dataset.actions[i]], v

    def initial_value(self, model: FittedQAgent, pos: int) -> float:
        lo, _ = self.bounds[pos]
        return self.v_hat(model, lo)[1]


def _fqe_spec(options: Mapping[str, Any] | None) -> dict[str, Any]:
    spec = {"features": "tabular", "bins": 10, "iterations": 60}
    spec.update(options or {})
    return spec


def _dr_terms(
    ctx: _Context,
    spec: Mapping[str, Any],
    space: Box | None,
    folds: int,
    seed: int,
) -> list[float]:
    key = ("dr", tuple(sorted(spec.items(), key=str)), folds, seed)
    if key in ctx._models:
        return ctx._models[key]
    n_ep = len(ctx.bounds)
    order = list(range(n_ep))
    random.Random(seed).shuffle(order)
    fold_of = {pos: k % folds for k, pos in enumerate(order)}
    models: dict[int, FittedQAgent] = {}
    for k in range(folds):
        train = [pos for pos in range(n_ep) if fold_of[pos] != k] if folds > 1 else None
        models[k] = ctx.fqe_model(train, spec, space)
    terms = []
    for pos, (lo, hi) in enumerate(ctx.bounds):
        model = models[fold_of[pos]] if folds > 1 else models[0]
        value = 0.0
        for i in range(hi - 1, lo - 1, -1):
            q_sa, v = ctx.v_hat(model, i)
            value = v + ctx.rho[pos][i - lo] * (ctx.rewards[pos][i - lo] + ctx.gamma * value - q_sa)
        terms.append(value)
    ctx._models[key] = terms
    return terms


def _wpdis_arrays(ctx: _Context) -> tuple[list[list[float]], list[list[float]]]:
    horizon = max(len(r) for r in ctx.rewards)
    cr, cum = [], []
    for rewards, rho in zip(ctx.rewards, ctx.rho, strict=True):
        c, running = [], 1.0
        crs = []
        for t in range(horizon):
            if t < len(rewards):
                running *= rho[t]
                crs.append(running * rewards[t])
            else:
                crs.append(0.0)
            c.append(running)
        cr.append(crs)
        cum.append(c)
    return cr, cum


def _wpdis(
    idx: Sequence[int], cr: list[list[float]], cum: list[list[float]], gamma: float
) -> float:
    total = 0.0
    for t in range(len(cr[0])):
        den = sum(cum[i][t] for i in idx)
        if den > 0.0:
            total += gamma**t * sum(cr[i][t] for i in idx) / den
    return total


# ---------------------------------------------------------------------------- point estimates
def importance_sampling(
    dataset: TransitionDataset, policy: Any, *, gamma: float = 1.0, clip: float | None = None
) -> float:
    """Ordinary trajectory importance sampling ``mean_i w_i G_i`` (unbiased)."""
    ctx = _Context(dataset, policy, gamma, clip)
    w, g = ctx.weights(), ctx.returns()
    return sum(a * b for a, b in zip(w, g, strict=True)) / len(w)


def weighted_importance_sampling(
    dataset: TransitionDataset, policy: Any, *, gamma: float = 1.0, clip: float | None = None
) -> float:
    """Self-normalised IS ``sum w_i G_i / sum w_i`` (biased, consistent, lower variance)."""
    ctx = _Context(dataset, policy, gamma, clip)
    w, g = ctx.weights(), ctx.returns()
    total = sum(w)
    if total == 0.0:
        raise ValueError("all importance weights are zero: the target never plays logged actions")
    return sum(a * b for a, b in zip(w, g, strict=True)) / total


def per_decision_importance_sampling(
    dataset: TransitionDataset, policy: Any, *, gamma: float = 1.0, clip: float | None = None
) -> float:
    """Per-decision IS (Precup et al. 2000), unbiased."""
    terms = _Context(dataset, policy, gamma, clip).pdis_terms()
    return sum(terms) / len(terms)


def weighted_per_decision_importance_sampling(
    dataset: TransitionDataset, policy: Any, *, gamma: float = 1.0, clip: float | None = None
) -> float:
    """Per-decision IS with per-time self-normalisation."""
    ctx = _Context(dataset, policy, gamma, clip)
    cr, cum = _wpdis_arrays(ctx)
    return _wpdis(range(len(cr)), cr, cum, ctx.gamma)


def fitted_q_evaluation(
    dataset: TransitionDataset,
    policy: Any,
    *,
    gamma: float = 1.0,
    fqe: Mapping[str, Any] | None = None,
    observation_space: Box | None = None,
) -> float:
    """Direct-method value from Fitted Q Evaluation fitted on the whole dataset.

    ``fqe`` holds :class:`~vietquant.rl.offline.FittedQAgent` options (``features``,
    ``bins``, ``degree``, ``iterations``, ``ridge``, ``initial_q``).
    """
    ctx = _Context(dataset, policy, gamma, None)
    model = ctx.fqe_model(None, _fqe_spec(fqe), observation_space)
    return sum(ctx.initial_value(model, p) for p in range(len(ctx.bounds))) / len(ctx.bounds)


def doubly_robust(
    dataset: TransitionDataset,
    policy: Any,
    *,
    gamma: float = 1.0,
    clip: float | None = None,
    folds: int = 2,
    seed: int = 0,
    fqe: Mapping[str, Any] | None = None,
    observation_space: Box | None = None,
) -> float:
    """Doubly robust estimate (Jiang & Li 2016) with a cross-fitted FQE model.

    ``folds=1`` fits ``Qhat`` on all episodes (in-sample: slightly optimistic variance
    reduction, still consistent).
    """
    _int("folds", folds)
    ctx = _Context(dataset, policy, gamma, clip)
    if folds > len(ctx.bounds):
        raise ValueError("folds cannot exceed the number of episodes")
    terms = _dr_terms(ctx, _fqe_spec(fqe), observation_space, folds, seed)
    return sum(terms) / len(terms)


# ---------------------------------------------------------------------------- evaluate_offline
def _percentile(values: list[float], q: float) -> float:
    values = sorted(values)
    pos = q * (len(values) - 1)
    lo = math.floor(pos)
    hi = min(lo + 1, len(values) - 1)
    return values[lo] + (pos - lo) * (values[hi] - values[lo])


def _bootstrap(n: int, stat: Callable[[list[int]], float], n_boot: int, seed: int) -> list[float]:
    rng = random.Random(seed)
    return [stat(rng.choices(range(n), k=n)) for _ in range(n_boot)]


def evaluate_offline(
    dataset: TransitionDataset,
    target_policy: Any,
    methods: Sequence[str] = ("behaviour", "is", "wis", "pdis", "dr", "fqe"),
    *,
    gamma: float = 1.0,
    n_boot: int = 500,
    alpha: float = 0.05,
    seed: int = 0,
    clip: float | None = None,
    folds: int = 2,
    fqe: Mapping[str, Any] | None = None,
    fqe_n_boot: int = 30,
    observation_space: Box | None = None,
) -> Table:
    """Estimate the value of ``target_policy`` from ``dataset``; one row per method.

    ``methods`` are any of :data:`METHODS`.  Columns: ``method``, ``estimate``, ``ci_low``,
    ``ci_high`` (percentile bootstrap over episodes, ``1 - alpha``; ``None`` when
    ``n_boot == 0``), ``std_error`` (bootstrap), ``ess`` and ``ess_fraction`` (Kish effective
    sample size of the trajectory weights, for the IS family and DR, else ``None``) and
    ``n_episodes``.  ``target_policy`` is a callable ``policy(observation, info)`` (deterministic)
    or an object with ``probs(observation, mask)``.  See the module docstring for the
    estimators; ``fqe`` options go to the FQE model (default tabular, 10 bins); the FQE
    interval refits the model on ``fqe_n_boot`` resampled datasets.
    """
    unknown = [m for m in methods if m not in METHODS]
    if unknown or not methods:
        raise ValueError(f"methods must be a non-empty subset of {list(METHODS)}; got {unknown}")
    if n_boot != 0:
        _int("n_boot", n_boot, 10)
    _int("fqe_n_boot", fqe_n_boot, 10)
    _num("alpha", alpha, minimum=0.0, maximum=1.0, open_low=True)
    if alpha >= 1.0:
        raise ValueError("alpha must be < 1")
    spec = _fqe_spec(fqe)
    ctx = _Context(dataset, target_policy, gamma, clip)
    n_ep = len(ctx.bounds)
    g = ctx.returns()
    columns: dict[str, list[object]] = {
        k: []
        for k in (
            "method",
            "estimate",
            "ci_low",
            "ci_high",
            "std_error",
            "ess",
            "ess_fraction",
            "n_episodes",
        )
    }

    def mean_stat(x: list[float]) -> Callable[[list[int]], float]:
        return lambda idx: sum(x[i] for i in idx) / len(idx)

    for method in methods:
        ess: float | None = None
        stat: Callable[[list[int]], float]
        if method == "behaviour":
            stat = mean_stat(g)
        elif method in ("is", "wis", "pdis", "wpdis", "dr"):
            w = ctx.weights()
            ess = effective_sample_size(w)
            if method == "is":
                x = [a * b for a, b in zip(w, g, strict=True)]
                stat = mean_stat(x)
            elif method == "wis":
                x = [a * b for a, b in zip(w, g, strict=True)]
                if sum(w) == 0.0:
                    raise ValueError("all importance weights are zero")

                def stat(idx: list[int], x: list[float] = x, w: list[float] = w) -> float:
                    den = sum(w[i] for i in idx)
                    return sum(x[i] for i in idx) / den if den > 0.0 else float("nan")

            elif method == "pdis":
                stat = mean_stat(ctx.pdis_terms())
            elif method == "wpdis":
                cr, cum = _wpdis_arrays(ctx)

                def stat(idx: list[int], cr: list = cr, cum: list = cum) -> float:  # type: ignore[type-arg,misc]
                    return _wpdis(idx, cr, cum, ctx.gamma)

            else:
                if folds > n_ep:
                    raise ValueError("folds cannot exceed the number of episodes")
                stat = mean_stat(
                    _dr_terms(ctx, spec, observation_space, _int("folds", folds), seed)
                )
        else:  # fqe
            model = ctx.fqe_model(None, spec, observation_space)
            estimate = sum(ctx.initial_value(model, p) for p in range(n_ep)) / n_ep
            stats: list[float] = []
            if n_boot:
                rng = random.Random(seed)
                for _ in range(fqe_n_boot):
                    pos = rng.choices(range(n_ep), k=n_ep)
                    boot = ctx.fqe_model(pos, spec, observation_space)
                    stats.append(sum(ctx.initial_value(boot, p) for p in pos) / n_ep)
            _append(columns, method, estimate, stats, alpha, None, n_ep)
            continue
        estimate = stat(list(range(n_ep)))
        stats = _bootstrap(n_ep, stat, n_boot, seed) if n_boot else []
        stats = [s for s in stats if not math.isnan(s)]
        _append(columns, method, estimate, stats, alpha, ess, n_ep)
    return Table(columns, name="offline_policy_evaluation")


def _append(
    columns: dict[str, list[object]],
    method: str,
    estimate: float,
    stats: list[float],
    alpha: float,
    ess: float | None,
    n_ep: int,
) -> None:
    columns["method"].append(method)
    columns["estimate"].append(estimate)
    if stats:
        mean = sum(stats) / len(stats)
        columns["ci_low"].append(_percentile(stats, alpha / 2.0))
        columns["ci_high"].append(_percentile(stats, 1.0 - alpha / 2.0))
        columns["std_error"].append(
            math.sqrt(sum((s - mean) ** 2 for s in stats) / max(1, len(stats) - 1))
        )
    else:
        columns["ci_low"].append(None)
        columns["ci_high"].append(None)
        columns["std_error"].append(None)
    columns["ess"].append(ess)
    columns["ess_fraction"].append(None if ess is None else ess / n_ep)
    columns["n_episodes"].append(n_ep)


def monte_carlo_value(
    env: Env, policy: Any, episodes: int, *, seed: int, gamma: float = 1.0
) -> tuple[float, float]:
    """On-policy ``(mean, standard error)`` of the discounted return of ``policy`` on ``env``.

    Episode ``i`` uses ``env.reset(seed=seed + i)``.  ``policy`` is a callable or an object with
    ``probs`` (sampled with ``random.Random(seed)``).  The ground truth that OPE estimates
    are judged against when no exact solution exists.
    """
    _int("episodes", episodes, 2)
    gamma = _num("gamma", gamma, minimum=0.0, maximum=1.0)
    rng = random.Random(seed)
    sample_probs = hasattr(policy, "probs") and isinstance(env.action_space, Discrete)
    returns = []
    for i in range(episodes):
        obs, info = env.reset(seed=seed + i)
        total, disc = 0.0, 1.0
        while True:
            mask = env.action_mask()
            if sample_probs:
                probs = action_probabilities(policy, obs, mask, env.action_space.n)  # type: ignore[union-attr]
                u, acc, action = rng.random(), 0.0, 0
                for a, p in enumerate(probs):
                    if p > 0.0:
                        acc, action = acc + p, a
                        if u < acc:
                            break
            else:
                action = policy(obs, {**info, "action_mask": mask})
            obs, reward, terminated, truncated, info = env.step(action)
            total, disc = total + disc * reward, disc * gamma
            if terminated or truncated:
                break
        returns.append(total)
    mean = sum(returns) / episodes
    var = sum((r - mean) ** 2 for r in returns) / (episodes - 1)
    return mean, math.sqrt(var / episodes)
