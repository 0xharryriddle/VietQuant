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
  ``Vhat(s) = sum_a pi(a|s) Qhat(s, a)``: unbiased whatever ``Qhat`` is, as long as it does not
  depend on the episode it corrects (it only changes the variance), and low-variance when
  ``Qhat`` is good.  ``Qhat`` is a Fitted Q Evaluation model fitted with cross-fitting over
  episodes (``folds``), so it never sees the episode it corrects (``folds=1`` does).
* **FQE**, direct method (Le, Voloshin & Yue 2019, ICML): fit ``Q^pi`` by regression on
  ``r + gamma sum_a' pi(a'|s') Q(s', a')`` and average ``Vhat`` over initial states.  Low
  variance, but not unbiased: small samples and a wrong model class or poor data coverage
  bias it.  When every episode ends ``terminated`` it fits one stationary ``Q^pi`` by
  iteration.  When some episode was cut (``truncated``) the value depends on the steps left:
  from ``Q_0 = 0`` it applies the fitted backup once per step, each time on all rows
  (transitions are assumed time-homogeneous), so ``Q_k`` is the value with ``k`` steps to go,
  for ``k`` up to the longest logged episode (``iterations`` and ``tol`` are unused,
  ``initial_q`` only acts as the regression prior).  Its value at step ``t`` averages
  ``Q_{h-t}`` over the cut lengths ``h > t``, whose distribution is the Kaplan-Meier estimate
  from the logged episodes (an episode that ended in a terminal state is censored).  DR uses
  the same values, which depend only on what is known at step ``t``, not on how the episode
  ends.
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
count as finite-horizon returns (no tail correction), so ``V`` is the value of episodes cut as
the logged ones are: with cut lengths of several values, the ``h``-step values averaged over
their distribution.  The cut must be a time limit drawn independently of what happens in the
episode, not a stop that depends on the state or the actions.  ``clip`` caps each ``rho_t`` (a
bias for variance trade).
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from vietquant.rl.agents import _int, _num
from vietquant.rl.core import Env
from vietquant.rl.evaluate import reset_policy_state
from vietquant.rl.offline import (
    FittedQAgent,
    TransitionDataset,
    _chol_solve,
    _cholesky,
    _dot,
    _QModel,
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
        n = dataset.n_actions
        assert n is not None  # _need_discrete
        self.n = n
        self._cache: dict[tuple[Any, Any], list[float]] = {}
        self.pi_cur = [
            self._probs(
                dataset.observations[i], None if dataset.masks is None else dataset.masks[i]
            )
            for i in range(len(dataset))
        ]
        self.bounds = dataset.episode_bounds
        self.rewards = [list(dataset.rewards[lo:hi]) for lo, hi in self.bounds]
        self.horizon = _fqe_horizon(dataset)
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
        self, rows: Sequence[int] | None, spec: Mapping[str, Any], space: Box | None
    ) -> _FQE:
        """FQE model trained on the episodes ``rows`` (all if ``None``; repeats allowed).

        When every episode of the dataset ends ``terminated``, one stationary ``Q^pi`` by fitted
        Q iteration.  Otherwise ``Q_k`` (``k`` steps to go) by :func:`_backups`, with the
        cut lengths of the training episodes (:func:`_cut_lengths`).
        """
        box = space or self.dataset.observation_box()
        data = self.dataset
        weights = [1] * len(data) if rows is None else [0] * len(data)
        if rows is not None:
            for p in rows:
                for i in range(*self.bounds[p]):
                    weights[i] += 1
        nxt: list[list[float] | None] = [None] * len(data)
        for i, w in enumerate(weights):
            if w:
                mask = None if data.next_masks is None else data.next_masks[i]
                nxt[i] = self._probs(data.next_observations[i], mask)
        if self.horizon is None:
            agent = FittedQAgent(box, Discrete(self.n), gamma=self.gamma, **spec)
            sub = data if rows is None else data.subset(rows)
            ids = (
                range(len(data))
                if rows is None
                else [i for p in rows for i in range(*self.bounds[p])]
            )
            agent.fit_policy_evaluation(sub, [nxt[i] for i in ids])  # type: ignore[misc]
            return _FQE(agent, None, None)
        # the backups leave the agent unchanged, so refits share it and the features
        key = ("prepared", str(sorted(spec.items())), box)
        if key not in self._models:
            agent = FittedQAgent(box, Discrete(self.n), gamma=self.gamma, **spec)
            self._models[key] = (agent, agent._prepare(data))
        agent, prep = self._models[key]
        cuts = _cut_lengths(data, range(len(self.bounds)) if rows is None else rows)
        return _FQE(agent, _backups(agent, prep, data, weights, nxt, max(cuts)), cuts)

    def v_hat(self, model: _FQE, i: int) -> tuple[float, float]:
        """``(Qhat(s_i, a_i), Vhat(s_i))`` under ``pi`` for row ``i``."""
        q = model.q_values(self.dataset.observations[i], self.dataset.steps[i])
        v = sum(p * x for p, x in zip(self.pi_cur[i], q, strict=True))
        return q[self.dataset.actions[i]], v

    def initial_value(self, model: _FQE, pos: int) -> float:
        lo, _ = self.bounds[pos]
        return self.v_hat(model, lo)[1]


def _fqe_horizon(dataset: TransitionDataset) -> int | None:
    """Longest logged episode when some episode was cut (``truncated``), so that the value
    depends on the steps left; ``None`` when every episode ends ``terminated``."""
    bounds = dataset.episode_bounds
    if all(dataset.terminated[hi - 1] for _, hi in bounds):
        return None
    return max(hi - lo for lo, hi in bounds)


def _cut_lengths(dataset: TransitionDataset, episodes: Sequence[int]) -> dict[int, float]:
    """Distribution of the length at which episodes are cut, from the episodes at
    positions ``episodes`` (repeats allowed).

    Kaplan-Meier estimate: the lengths of cut episodes are the events, an episode that ended in
    a terminal state is censored (its cut would have come later), so the cut must not depend on
    what happens in the episode.  A step that ends in a terminal state is never also cut, so a
    terminal end at length ``h`` leaves the set at risk before a cut at ``h``.  Mass left after
    the last cut goes to the longest of these episodes.
    """
    ends = []
    for p in episodes:
        lo, hi = dataset.episode_bounds[p]
        ends.append((hi - lo, not dataset.terminated[hi - 1]))
    probs: dict[int, float] = {}
    alive = 1.0
    for h in sorted({n for n, cut in ends if cut}):
        events = sum(n == h and cut for n, cut in ends)
        p_h = alive * events / (events + sum(n > h for n, _ in ends))
        probs[h] = p_h
        alive -= p_h
    if alive > 0.0:
        longest = max(n for n, _ in ends)
        probs[longest] = probs.get(longest, 0.0) + alive
    return probs


def _backups(
    agent: FittedQAgent,
    prep: Mapping[str, Any],
    data: TransitionDataset,
    weights: Sequence[int],
    nxt: Sequence[Sequence[float] | None],
    horizon: int,
) -> list[_QModel]:
    """``Q_1 .. Q_horizon`` of fitted Q evaluation from ``Q_0 = 0`` on the rows with weight > 0.

    Each backup regresses ``r + gamma sum_a' pi(a'|s') Q_{k-1}(s', a')`` (``r`` on terminated
    rows) with the agent's regression.  That regression is linear in the targets and the
    targets are linear in the previous parameters, so the sums over rows are taken once and
    every backup is an affine map of the parameters: ``theta_k = c + G theta_{k-1}``.
    """
    feats, nfeats = prep["feats"], prep["nfeats"]
    gamma, lam, q0 = agent.gamma, agent.ridge, agent.initial_q
    rows = [i for i, w in enumerate(weights) if w]
    models: list[_QModel] = []
    if agent.features == "tabular":
        index: dict[tuple[Any, int], int] = {}
        for i in rows:
            index.setdefault((feats[i], data.actions[i]), len(index))
        count, total = [0.0] * len(index), [0.0] * len(index)
        flows: list[dict[tuple[Any, int], float]] = [{} for _ in index]
        for i in rows:
            g, w = index[(feats[i], data.actions[i])], weights[i]
            count[g] += w
            total[g] += w * data.rewards[i]
            if not data.terminated[i]:
                for b, p in enumerate(nxt[i]):  # type: ignore[arg-type]
                    if p:
                        key = (nfeats[i], b)
                        flows[g][key] = flows[g].get(key, 0.0) + w * p
        base = [(total[g] + lam * q0) / (count[g] + lam) for g in range(len(index))]
        const, links = [], []
        for g, flow in enumerate(flows):
            scale = gamma / (count[g] + lam)
            const.append(base[g] + scale * q0 * sum(v for k, v in flow.items() if k not in index))
            links.append([(index[k], scale * v) for k, v in flow.items() if k in index])
        theta = base  # Q_0 = 0: the first backup regresses the rewards
        for k in range(horizon):
            if k:
                theta = [
                    c + sum(x * theta[h] for h, x in link)
                    for c, link in zip(const, links, strict=True)
                ]
            model = agent._new_model()
            for (cell, a), g in index.items():
                model.table.setdefault(cell, list(model.default))[a] = theta[g]
            models.append(model)
        return models
    width, n_act = agent.n_features, agent._n
    by_action: list[list[int]] = [[] for _ in range(n_act)]
    for i in rows:
        by_action[data.actions[i]].append(i)
    chols: list[list[list[float]] | None] = []
    rhs: list[list[float]] = []
    cross: list[list[list[list[float]]]] = []  # cross[a][b][j][k]: sum w phi_j pi(b) psi_k
    for a in range(n_act):
        gram = [[0.0] * width for _ in range(width)]
        c = [lam * (q0 if j == 0 else 0.0) for j in range(width)]
        g_ab = [[[0.0] * width for _ in range(width)] for _ in range(n_act)]
        for i in by_action[a]:
            phi, w = feats[i], weights[i]
            for j in range(width):
                c[j] += w * phi[j] * data.rewards[i]
                for k in range(width):
                    gram[j][k] += w * phi[j] * phi[k]
            if not data.terminated[i]:
                psi = nfeats[i]
                for b, p in enumerate(nxt[i]):  # type: ignore[arg-type]
                    if p:
                        for j in range(width):
                            row, s = g_ab[b][j], w * p * phi[j]
                            for k in range(width):
                                row[k] += s * psi[k]
        for j in range(width):
            gram[j][j] += lam
        chols.append(_cholesky(gram) if by_action[a] else None)
        rhs.append(c)
        cross.append(g_ab)
    params = [[0.0] * width for _ in range(n_act)]  # Q_0 = 0
    for k in range(horizon):
        model = agent._new_model()
        new = []
        for a, chol in enumerate(chols):
            if chol is None:
                new.append(model.w[a])
                continue
            b = list(rhs[a])
            if k:
                for nb in range(n_act):
                    for j, row in enumerate(cross[a][nb]):
                        b[j] += gamma * _dot(row, params[nb])
            new.append(_chol_solve(chol, b))
        model.w = new
        params = new
        models.append(model)
    return models


class _FQE:
    """A fitted ``Q^pi``: the stationary model of ``agent``, or ``models[k - 1] = Q_k`` for
    ``k`` steps to go with the cut-length distribution ``cuts``.

    At step ``t`` the value to go averages ``Q_{h - t}`` over the cut lengths ``h > t``
    (weights ``cuts[h]``): it uses only what is known at ``t``, not how the episode ends.
    Past the last cut length of the training episodes it is ``Q_1``.
    """

    def __init__(
        self, agent: FittedQAgent, models: list[_QModel] | None, cuts: Mapping[int, float] | None
    ) -> None:
        self.agent, self.models, self.cuts = agent, models, cuts

    def q_values(self, observation: Sequence[float], step: int) -> list[float]:
        if self.models is None or self.cuts is None:
            return self.agent.q_values(observation)
        f = self.agent._feat(observation)
        live = [(h, p) for h, p in self.cuts.items() if h > step]
        if not live:
            return list(self.models[0].q(f))
        mass = sum(p for _, p in live)
        out = [0.0] * self.agent._n
        for h, p in live:
            for a, x in enumerate(self.models[h - step - 1].q(f)):
                out[a] += p / mass * x
        return out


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
    models: dict[int, _FQE] = {}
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
    ``bins``, ``degree``, ``iterations``, ``ridge``, ``initial_q``).  When some episode was cut,
    fitted backups (one per step, ``iterations`` unused) give the value of episodes cut as the
    logged ones are, like the importance-sampling estimates (module docstring).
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
    estimators; ``fqe`` options go to the FQE model (default tabular, 10 bins; ``iterations``
    is unused when some episode was cut); the FQE interval refits the model on ``fqe_n_boot``
    resampled datasets.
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

                def wis_stat(idx: list[int], x: list[float] = x, w: list[float] = w) -> float:
                    den = sum(w[i] for i in idx)
                    return sum(x[i] for i in idx) / den if den > 0.0 else float("nan")

                stat = wis_stat
            elif method == "pdis":
                stat = mean_stat(ctx.pdis_terms())
            elif method == "wpdis":
                cr, cum = _wpdis_arrays(ctx)

                def wpdis_stat(
                    idx: list[int], cr: list[list[float]] = cr, cum: list[list[float]] = cum
                ) -> float:
                    return _wpdis(idx, cr, cum, ctx.gamma)

                stat = wpdis_stat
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
        reset_policy_state(policy)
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
