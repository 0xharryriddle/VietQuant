"""Statistical-arbitrage models and strategies: planted mean reversion, the multiple-testing
guard, causality and the strategy rules."""

from __future__ import annotations

import math
import random
from datetime import UTC, datetime
from decimal import Decimal

import pytest

from vietquant import layers, plugins
from vietquant.backtest.config import BacktestConfig
from vietquant.backtest.engine import run_backtest
from vietquant.backtest.execution import BpsCommission
from vietquant.backtest.statarb import PairsTrading, StatArbPCA
from vietquant.core.domain import NS_PER_DAY, AssetClass, Instrument
from vietquant.portfolio.statarb import (
    OnlineHedge,
    StatArbModel,
    formation_hedge,
    pair_bands,
    pair_position,
    pca_residuals,
    residual_signals,
    select_pairs,
    stat_arb_weights,
)
from vietquant.research.lookahead import audit_lookahead
from vietquant.stats.kalman import dynamic_hedge
from vietquant.stats.meanreversion import SScoreRules, sscore_positions
from vietquant.synth.scenarios import to_market_data

D = Decimal
START = datetime(2020, 1, 1, tzinfo=UTC)


# ------------------------------------------------------------------------------ synthetic data


def residual_world(
    n: int = 10, t: int = 400, seed: int = 1, phi: float = 0.9, planted: bool = True
) -> list[list[float]]:
    """Prices driven by two common factors; with ``planted`` each stock also carries an OU
    deviation (half-life about 6.6 bars at ``phi = 0.9``) that its returns undo."""
    rng = random.Random(seed)
    loads = [[rng.uniform(0.5, 1.5), rng.gauss(0, 0.7)] for _ in range(n)]
    sig = 0.015 * math.sqrt(1 - phi * phi)
    dev = [0.0] * n
    paths = [[100.0] for _ in range(n)]
    for _ in range(t - 1):
        f = (rng.gauss(0, 0.010), rng.gauss(0, 0.006))
        for i in range(n):
            r = loads[i][0] * f[0] + loads[i][1] * f[1] + rng.gauss(0, 0.004)
            if planted:
                new = phi * dev[i] + sig * rng.gauss(0, 1)
                r += new - dev[i]
                dev[i] = new
            paths[i].append(paths[i][-1] * math.exp(r))
    return paths


def pair_world(
    n: int = 8, t: int = 700, seed: int = 3, planted: tuple[tuple[int, int], ...] = ((0, 1),),
    phi: float = 0.8,
) -> list[list[float]]:  # fmt: skip
    """Random-walk log prices with a common shock; each planted pair is cointegrated with
    ``beta = 1`` and a 3% OU spread."""
    rng = random.Random(seed)
    base = math.log(100.0)
    logs = [[base] for _ in range(n)]
    for _ in range(t - 1):
        m = rng.gauss(0, 0.008)
        for i in range(n):
            logs[i].append(logs[i][-1] + m + rng.gauss(0, 0.012))
    sig = 0.03 * math.sqrt(1 - phi * phi)
    for a, b in planted:
        u = 0.0
        for j in range(t):
            u = phi * u + sig * rng.gauss(0, 1)
            logs[a][j] = logs[b][j] + u
    return [[math.exp(v) for v in path] for path in logs]


def market(paths: list[list[float]]):
    symbols = [f"S{i:02d}" for i in range(len(paths))]
    data = to_market_data(
        paths, symbols, START, NS_PER_DAY, gap_noise=0.0, wick=0.0, tick_size="0.000001"
    )
    inst = {
        s: Instrument(s, AssetClass.EQUITY, tick_size=D("0.000001"), lot_size=D("0.01"))
        for s in symbols
    }
    return data, inst


def config(bps: str = "0") -> BacktestConfig:
    return BacktestConfig(initial_cash=D(1_000_000), max_leverage=D(20), cost=BpsCommission(D(bps)))


def sharpe(result) -> float:
    eq = [float(x) for x in result.equity]
    r = [eq[i] / eq[i - 1] - 1 for i in range(1, len(eq))]
    mean = sum(r) / len(r)
    sd = math.sqrt(sum((x - mean) ** 2 for x in r) / (len(r) - 1))
    return mean / sd * math.sqrt(252)


def returns_of(paths: list[list[float]]) -> list[list[float]]:
    return [[p[t] / p[t - 1] - 1 for p in paths] for t in range(1, len(paths[0]))]


# ------------------------------------------------------------------------------ select_pairs


def test_select_pairs_finds_the_planted_cointegrated_pair() -> None:
    paths = pair_world()
    prices = {f"S{i:02d}": p[:250] for i, p in enumerate(paths)}
    for method in ("coint", "ssd"):
        found = select_pairs(prices, method=method, top=2)
        assert {found[0].a, found[0].b} == {"S00", "S01"}
        assert found[0].beta == pytest.approx(1.0, abs=0.15)
        assert found[0].ou is not None and 1.0 < found[0].half_life < 10.0
    guarded = select_pairs(prices, method="coint")
    assert [{p.a, p.b} for p in guarded] == [{"S00", "S01"}]  # only the planted pair survives
    assert guarded[0].pvalue < 1e-3


def test_multiple_testing_guard_rejects_random_walks() -> None:
    """Independent random walks: Benjamini-Hochberg returns no pair at (almost) every draw,
    while the unguarded ranking and the distance method always return ``top`` pairs."""
    guarded = unguarded = ssd = 0
    draws = 30
    for seed in range(draws):
        rng = random.Random(seed)
        prices = {}
        for i in range(10):
            level, path = 100.0, []
            for _ in range(250):
                level *= math.exp(rng.gauss(0, 0.012))
                path.append(level)
            prices[f"R{i}"] = path
        guarded += bool(select_pairs(prices, method="coint", fdr=0.05))
        unguarded += len(select_pairs(prices, method="coint", fdr=None, top=3)) == 3
        ssd += len(select_pairs(prices, method="ssd", top=3)) == 3
    assert guarded <= 3  # level 5% per draw under the global null
    assert unguarded == draws and ssd == draws


def test_select_pairs_filters_and_validation() -> None:
    paths = pair_world(planted=((0, 1), (2, 3)))
    prices = {f"S{i:02d}": p[:250] for i, p in enumerate(paths)}
    groups = {s: "a" if s in ("S00", "S01", "S02") else "b" for s in prices}
    only = select_pairs(prices, method="coint", groups=groups)
    assert [{p.a, p.b} for p in only] == [{"S00", "S01"}]  # S02-S03 are in another sector
    both = select_pairs(prices, method="coint", max_uses=1)
    assert {frozenset((p.a, p.b)) for p in both} == {
        frozenset(("S00", "S01")),
        frozenset(("S02", "S03")),
    }
    assert select_pairs(prices, method="coint", min_half_life=50.0) == []
    with pytest.raises(ValueError, match="method"):
        select_pairs(prices, method="corr")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="fdr"):
        select_pairs(prices, fdr=1.5)
    with pytest.raises(ValueError, match="trend"):
        select_pairs(prices, trend="ct")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="equal length"):
        select_pairs({"a": prices["S00"], "b": prices["S01"][:-1]})


# ------------------------------------------------------------------------------ bands, hedge


def test_pair_bands_widen_with_cost_and_rules_are_consistent() -> None:
    paths = pair_world()
    pair = select_pairs({f"S{i:02d}": p[:250] for i, p in enumerate(paths)}, top=1)[0]
    z = pair_bands(pair, "zscore", entry_z=2.0, exit_z=0.5)
    assert (z.long_entry, z.long_exit, z.short_entry, z.short_exit) == (-2.0, -0.5, 2.0, 0.5)
    cheap = pair_bands(pair, "bertram", cost=0.0005)
    dear = pair_bands(pair, "bertram", cost=0.005)
    assert dear.long_entry < cheap.long_entry < 0.0 < cheap.short_entry < dear.short_entry
    assert cheap.long_exit == pytest.approx(cheap.short_entry)  # symmetric about the mean
    ll = pair_bands(pair, "leung_li", cost=0.001, rate=0.0002)
    assert ll.long_entry < ll.long_exit and ll.short_exit < ll.short_entry
    with pytest.raises(ValueError, match="positive cost"):
        pair_bands(pair, "leung_li", cost=0.0, rate=0.0002)
    # exit before entry; a level pair that overlaps flips in one step
    assert pair_position(1, 0.1, z) == 0 and pair_position(0, 2.5, z) == -1
    assert pair_position(-1, 0.3, z) == 0 and pair_position(0, 1.0, z) == 0
    flip = pair_bands(pair, "bertram", cost=0.0005)
    assert pair_position(1, flip.long_exit + 0.01, flip) == -1


def test_online_hedge_reproduces_dynamic_hedge() -> None:
    rng = random.Random(5)
    x, beta = [4.0], 1.0
    y = []
    for _ in range(199):
        x.append(x[-1] + rng.gauss(0, 0.01))
    for v in x:
        beta += rng.gauss(0, 0.002)
        y.append(0.1 + beta * v + rng.gauss(0, 0.01))
    kw = {"state_var": [1e-5, 1e-7], "obs_var": 1e-4}
    batch = dynamic_hedge(y, x, prior_state=[1.0, 0.0], prior_var=1e-2, **kw)
    online = OnlineHedge(prior_state=[1.0, 0.0], prior_var=1e-2, **kw)
    for t in range(len(y)):
        step = online.update(y[t], x[t])
        assert step.beta == pytest.approx(batch.predicted_beta[t], abs=1e-9)
        assert step.alpha == pytest.approx(batch.predicted_alpha[t], abs=1e-9)
        assert step.z == pytest.approx(batch.zscore[t], abs=1e-7)


def test_formation_hedge_uses_formation_data_only() -> None:
    paths = pair_world()
    prices = {f"S{i:02d}": p[:250] for i, p in enumerate(paths)}
    pair = select_pairs(prices, top=1)[0]
    ya = [math.log(v) for v in prices[pair.a]]
    yb = [math.log(v) for v in prices[pair.b]]
    hedge = formation_hedge(pair, ya, yb)
    step = hedge.update(math.log(paths[0][250]), math.log(paths[1][250]))
    assert step.beta == pytest.approx(pair.beta) and step.alpha == pytest.approx(pair.alpha)
    assert math.isfinite(step.z)


# ------------------------------------------------------------------------------ StatArbModel


def test_model_matches_the_batch_pieces() -> None:
    rows = returns_of(residual_world(n=8, t=260, seed=2))
    rules = SScoreRules()
    kw = {"n_factors": 2, "window": 60, "refit_every": 7, "lookback": 25}
    resid, _ = pca_residuals(rows, n_factors=2, window=60, refit_every=7)
    signals = residual_signals(resid, lookback=25)
    model = StatArbModel(8, rules=rules, kappa_min=1e-9, cost_bps=0.0, **kw)
    scores = [[] for _ in range(8)]
    steps = [model.update(r) for r in rows]
    for t, step in enumerate(steps):
        if signals[t] is None:
            assert not step.ready
            continue
        assert step.ready
        assert list(step.sscores) == pytest.approx(signals[t][0], abs=1e-12)
        for i in range(8):
            scores[i].append(step.sscores[i])
    first = next(t for t, s in enumerate(steps) if s.ready)
    for i in range(8):
        expected = sscore_positions(scores[i], rules)
        assert [s.positions[i] for s in steps[first:]] == expected
    assert sum(any(s.positions) for s in steps) > 20  # it does trade


def test_model_is_causal_dollar_neutral_and_hedged() -> None:
    rows = returns_of(residual_world(n=8, t=260, seed=4))
    kw = {"n_factors": 2, "window": 60, "lookback": 25, "gross": 1.0}
    full = stat_arb_weights(rows, **kw)
    for cut in (120, 190, 250):
        assert stat_arb_weights(rows[:cut], **kw) == full[:cut]  # future bars change nothing
    live = [w for w in full if w is not None]
    assert max(abs(sum(w)) for w in live) < 1e-12  # dollar neutral
    assert max(sum(abs(v) for v in w) for w in live) > 0.1
    raw = stat_arb_weights(rows, dollar_neutral=False, **kw)
    assert max(abs(sum(w)) for w in raw if w is not None) > 1e-3  # the neutralisation does work


def test_model_filters() -> None:
    rows = returns_of(residual_world(n=8, t=260, seed=4))
    kw = {"n_factors": 2, "window": 60, "lookback": 25}

    def opens(**extra) -> int:
        weights = stat_arb_weights(rows, **kw, **extra)
        return sum(1 for w in weights if w is not None and any(w))

    base = opens()
    assert base > 0
    assert opens(kappa_min=1e4) == 0  # nothing reverts that fast: speed filter
    assert opens(cost_bps=400.0) == 0  # the move to the exit never covers 4% round trip
    assert opens(cost_bps=0.0) >= base


def test_model_with_etf_factors_hedges_with_the_factor_assets() -> None:
    rng = random.Random(9)
    rows = []
    for _ in range(260):
        m = rng.gauss(0, 0.01)
        rows.append([m] + [1.2 * m + rng.gauss(0, 0.01) for _ in range(5)])
    model = StatArbModel(6, factor_columns=[0], window=60, lookback=20)
    for r in rows:
        model.update(r)
    phi = model.composition
    assert phi is not None and all(v == 0.0 for v in phi[0])  # the factor itself is not traded
    for i in range(1, 6):
        assert phi[i][i] == 1.0 and phi[i][0] == pytest.approx(-1.2, abs=0.35)
    with pytest.raises(ValueError, match="factor_columns"):
        StatArbModel(6, factor_columns=[6])
    with pytest.raises(ValueError, match="traded"):
        StatArbModel(2, factor_columns=[0, 1])


# ------------------------------------------------------------------------------ engine: PCA


def test_stat_arb_pca_earns_before_costs_and_loses_to_costs() -> None:
    paths = residual_world(n=10, t=400, seed=1)
    data, inst = market(paths)
    gross = run_backtest(data, inst, StatArbPCA(window=80, lookback=30, cost_bps=0.0), config("0"))
    net = run_backtest(data, inst, StatArbPCA(window=80, lookback=30, cost_bps=0.0), config("20"))
    assert float(gross.equity[-1]) > float(gross.equity[0]) * 1.02
    assert sharpe(gross) > 1.5
    assert float(net.equity[-1]) < float(gross.equity[-1])
    # no mean reversion planted: no edge to claim
    flat_data, flat_inst = market(residual_world(n=10, t=400, seed=1, planted=False))
    null = run_backtest(
        flat_data, flat_inst, StatArbPCA(window=80, lookback=30, cost_bps=0.0), config("0")
    )
    assert sharpe(null) < sharpe(gross) - 1.0


def test_stat_arb_pca_validation_and_registration() -> None:
    assert plugins.strategies.get("stat_arb_pca") is StatArbPCA
    assert plugins.strategies.get("pairs_trading") is PairsTrading
    assert "stat_arb_pca" in layers.slot("strategies").names()
    with pytest.raises(ValueError, match="not both"):
        StatArbPCA(n_factors=2, factor_symbols=["A"])
    with pytest.raises(ValueError, match="lookback"):
        StatArbPCA(lookback=3)
    data, inst = market(residual_world(n=4, t=30))
    with pytest.raises(ValueError, match="factor_symbols"):
        run_backtest(data, inst, StatArbPCA(factor_symbols=["XYZ"]), config())


def test_stat_arb_pca_has_no_lookahead() -> None:
    data, inst = market(residual_world(n=6, t=160, seed=6))
    report = audit_lookahead(
        lambda d: StatArbPCA(n_factors=2, window=50, lookback=20, trade_band=0.0),
        data,
        inst,
        config(),
        n_signals=4,
        n_quiet=2,
        seed=1,
    )
    assert report.status == "pass", report


# ------------------------------------------------------------------------------ engine: pairs


def pairs(**kw) -> PairsTrading:
    return PairsTrading(formation=250, trading=125, top=2, **{"cost_bps": 0.0} | kw)


def test_pairs_trading_earns_before_costs_on_a_planted_pair() -> None:
    data, inst = market(pair_world(t=800))
    results = {}
    for name, kw in {
        "zscore": {},
        "bertram": {"bands": "bertram", "cost_bps": 5.0},
        "kalman": {"hedge": "kalman"},
        "ssd": {"method": "ssd"},
    }.items():
        strat = pairs(**kw)
        results[name] = run_backtest(data, inst, strat, config("0"))
        assert float(results[name].equity[-1]) > float(results[name].equity[0]), name
        found = [{q.a, q.b} == {"S00", "S01"} for _, ps in strat.formations for q in ps]
        assert sum(found) >= 3, name  # the planted pair is selected at most reformations
    assert sharpe(results["zscore"]) > 1.0
    net = run_backtest(data, inst, pairs(), config("25"))
    assert float(net.equity[-1]) < float(results["zscore"].equity[-1])


def test_pairs_trading_guard_keeps_a_random_universe_flat() -> None:
    data, inst = market(pair_world(t=800, planted=()))
    strat = pairs()
    result = run_backtest(data, inst, strat, config("0"))
    assert sum(len(p) for _, p in strat.formations) <= 1
    if not any(p for _, p in strat.formations):
        assert len(result.fills) == 0 and float(result.equity[-1]) == float(result.equity[0])
    ssd = pairs(method="ssd")
    run_backtest(data, inst, ssd, config("0"))
    assert all(len(p) == 2 for _, p in ssd.formations)  # the distance always finds pairs


def test_pairs_trading_stop_and_maximum_holding() -> None:
    data, inst = market(pair_world(t=800))
    held = pairs(max_holding=2)
    run_backtest(data, inst, held, config("0"))
    assert held.time_stops > 0
    # a stop at the entry level cannot trade: stop_z must exceed entry_z
    with pytest.raises(ValueError, match="stop_z"):
        PairsTrading(entry_z=2.0, stop_z=2.0)
    # a spread that diverges after formation trips the divergence stop and stays flat
    paths = pair_world(t=500)
    for j in range(260, 500):
        paths[0][j] *= math.exp(0.004 * (j - 260))
    data, inst = market(paths)
    div = pairs(max_holding=None)
    run_backtest(data, inst, div, config("0"))
    assert div.stops >= 1 and div.time_stops == 0


def test_pairs_trading_validation() -> None:
    with pytest.raises(ValueError, match="kalman"):
        PairsTrading(hedge="kalman", bands="bertram")
    with pytest.raises(ValueError, match="cost_bps"):
        PairsTrading(bands="leung_li", cost_bps=0.0)
    with pytest.raises(ValueError, match="exit_z"):
        PairsTrading(exit_z=2.5)
    with pytest.raises(ValueError, match="fdr"):
        PairsTrading(fdr=0.0)
    data, inst = market(pair_world(t=60))
    with pytest.raises(ValueError, match="symbols not in the data"):
        run_backtest(data, inst, PairsTrading(symbols=["NOPE"]), config())


def test_pairs_trading_has_no_lookahead() -> None:
    data, inst = market(pair_world(n=5, t=220, planted=((0, 1),)))
    report = audit_lookahead(
        lambda d: PairsTrading(formation=60, trading=40, top=2, cost_bps=0.0),
        data,
        inst,
        config(),
        n_signals=4,
        n_quiet=2,
        seed=2,
    )
    assert report.status == "pass", report
    kalman = audit_lookahead(
        lambda d: PairsTrading(formation=60, trading=40, top=2, hedge="kalman", cost_bps=0.0),
        data,
        inst,
        config(),
        n_signals=3,
        n_quiet=2,
        seed=2,
    )
    assert kalman.status in ("pass", "inconclusive"), kalman


# ------------------------------------------------------------------------------ live parity

LIVE_CASES = [
    (
        "stat_arb_pca",
        {"n_factors": 2, "window": 40, "lookback": 15, "refit_every": 3, "trade_band": 0.0},
    ),
    (
        "pairs_trading",
        {"formation": 50, "trading": 40, "method": "ssd", "top": 2, "entry_z": 1.2, "cost_bps": 0},
    ),
]


@pytest.mark.parametrize(("name", "params"), LIVE_CASES)
def test_runs_in_the_runtime_as_bar_strategy_with_the_same_fills(name, params):
    from vietquant.data.bars import MarketData, synthetic_universe
    from vietquant.runtime.kernel import Runtime
    from vietquant.runtime.replay import bar_events
    from vietquant.runtime.rules import rules_from_instrument
    from vietquant.runtime.strategy import make_strategy
    from vietquant.runtime.venues.sim import SimulatedVenue

    start = datetime(2025, 1, 1, tzinfo=UTC)
    symbols = ["AAA", "BBB", "CCC", "DDD", "EEE", "FFF"]
    instruments, bars = synthetic_universe(symbols, start=start, periods=220, seed=5)
    cash = D(100_000)
    expected = run_backtest(
        MarketData.from_bars(bars),
        instruments,
        plugins.strategies.get(name)(**params),
        BacktestConfig(initial_cash=cash, cost=BpsCommission(D(10)), base_currency="USD"),
    )
    assert expected.fills, "the case must trade for the comparison to mean anything"
    rules = {
        f"SIM:{s}": rules_from_instrument("SIM", i, currency="USD", commission_bps=D(10))
        for s, i in instruments.items()
    }
    venue = SimulatedVenue(rules.__getitem__, max_leverage=D(1))
    runtime = Runtime(rules=rules, venue=venue, initial_cash=cash, currency="USD")
    runtime.add_strategy(
        make_strategy(f"bar:{name}", params, instruments=[f"SIM:{s}" for s in sorted(instruments)])
    )
    runtime.run(bar_events(bars))
    assert [e for _, e in runtime.equity_curve] == list(expected.equity)
