"""Fund engine strategies: equivalence with backtest_weights, mixed USD book, causality."""

from __future__ import annotations

import math
import random
from datetime import UTC, datetime
from decimal import Decimal

import pytest

from vietquant.backtest.config import BacktestConfig
from vietquant.backtest.engine import run_backtest
from vietquant.core.domain import NS_PER_DAY, AssetClass, Instrument
from vietquant.fund.signals import (
    backtest_weights,
    carry_weights,
    cross_sectional_momentum,
    rolling_risk_parity,
    trend_weights,
    tsmom_weights,
)
from vietquant.fund.strategies import (
    CarryStrategy,
    CrossSectionalMomentumLS,
    RiskParityVolTarget,
    TimeSeriesMomentum,
    TrendFollowing,
)
from vietquant.synth.scenarios import to_market_data

D = Decimal
START = datetime(2024, 1, 1, tzinfo=UTC)
N = 260
SYMBOLS = ("ES", "EURUSD", "BTCPERP")
START_PRICE = {"ES": 4000.0, "EURUSD": 1.10, "BTCPERP": 30000.0}
VOL = {"ES": 0.012, "EURUSD": 0.005, "BTCPERP": 0.03}
DRIFT = {"ES": 0.0010, "EURUSD": -0.0006, "BTCPERP": 0.0015}


def paths(n: int = N, seed: int = 11) -> dict[str, list[float]]:
    """Seeded USD prices with slowly flipping drifts so that every signal changes sign."""
    out: dict[str, list[float]] = {}
    for i, s in enumerate(SYMBOLS):
        rng = random.Random(seed + i)
        price, path = START_PRICE[s], []
        for t in range(n):
            mu = DRIFT[s] * math.sin(2 * math.pi * (t + 40 * i) / 120)
            price *= math.exp(mu + VOL[s] * rng.gauss(0, 1))
            path.append(round(price, 6))
        out[s] = path
    return out


def instruments(fractional: bool) -> dict[str, Instrument]:
    lot = D("0.001") if fractional else D("1")
    tick = D("0.000001")
    return {
        "ES": Instrument("ES", AssetClass.FUTURE, tick_size=tick, lot_size=lot, multiplier=D(50)),
        "EURUSD": Instrument("EURUSD", AssetClass.FX, tick_size=tick, lot_size=lot),
        "BTCPERP": Instrument("BTCPERP", AssetClass.PERPETUAL, tick_size=tick, lot_size=D("0.001")),
    }


def run(strategy, p: dict[str, list[float]], fractional: bool = True, cash: int = 20_000_000):
    # gap_noise = wick = 0: each open equals the previous close, i.e. a frictionless fill at the
    # decision-bar close, the timing convention of backtest_weights.
    data = to_market_data(
        [p[s] for s in SYMBOLS], list(SYMBOLS), START, NS_PER_DAY,
        gap_noise=0.0, wick=0.0, tick_size="0.000001",
    )  # fmt: skip
    cfg = BacktestConfig(initial_cash=D(cash), max_leverage=D(30))
    return run_backtest(data, instruments(fractional), strategy, cfg)


def panel_of(p: dict[str, list[float]]) -> dict[str, list[float | None]]:
    return {s: [None] + [v[i] / v[i - 1] - 1 for i in range(1, len(v))] for s, v in p.items()}


def equity_returns(result) -> list[float]:
    eq = [float(x) for x in result.equity]
    return [0.0] + [eq[i] / eq[i - 1] - 1 for i in range(1, len(eq))]


def schedule(weights: list[dict], every: int) -> list[dict | None]:
    return [w if t % every == 0 else None for t, w in enumerate(weights)]


CASES = [
    (
        "tsmom",
        lambda **kw: TimeSeriesMomentum(lookback=60, vol_target=0.15, **kw),
        lambda p: tsmom_weights(p, lookback=60, vol_target=0.15),
    ),
    (
        "trend",
        lambda **kw: TrendFollowing(lookbacks=(10, 30, 90), vol_target=0.10, **kw),
        lambda p: trend_weights(p, (10, 30, 90), vol_target=0.10),
    ),
    (
        "xs",
        lambda **kw: CrossSectionalMomentumLS(lookback=60, skip=5, gross=1.0, **kw),
        lambda p: cross_sectional_momentum(p, 60, 5, gross=1.0),
    ),
    (
        "carry",
        lambda **kw: CarryStrategy(
            carry={"ES": 0.01, "EURUSD": -0.01, "BTCPERP": 0.08}, mode="rank", **kw
        ),
        lambda p: carry_weights(
            {s: [c] * N for s, c in zip(SYMBOLS, (0.01, -0.01, 0.08), strict=True)}, "rank", 1.0
        ),
    ),
    (
        "rp",
        lambda **kw: RiskParityVolTarget(window=60, target_vol=0.10, max_leverage=3.0, **kw),
        lambda p: rolling_risk_parity(p, 60, "inverse_vol", 0.10, 3.0, 252.0),
    ),
    (
        "erc",
        lambda **kw: RiskParityVolTarget(window=60, method="erc", target_vol=0.10, **kw),
        lambda p: rolling_risk_parity(p, 60, "erc", 0.10, 3.0, 252.0),
    ),
]


@pytest.mark.parametrize(("label", "make", "pure"), CASES, ids=[c[0] for c in CASES])
def test_strategy_reproduces_backtest_weights_daily_frictionless(label, make, pure):
    p = paths()
    result = run(make(rebalance_every=1), p)
    expected = backtest_weights(panel_of(p), pure(panel_of(p)))
    got = equity_returns(result)
    assert max(abs(a - b) for a, b in zip(got[1:], expected.returns[1:], strict=True)) < 2e-6
    cumulative = math.prod(1 + r for r in expected.returns)
    assert float(result.equity[-1]) / float(result.equity[0]) == pytest.approx(cumulative, rel=1e-5)
    assert any(abs(r) > 1e-4 for r in expected.returns)  # the book actually trades


@pytest.mark.parametrize(
    ("label", "make", "pure"), CASES[:3] + CASES[4:5], ids=["tsmom", "trend", "xs", "rp"]
)
def test_strategy_with_holding_period_matches_drifting_weights(label, make, pure):
    p = paths()
    every = 5
    result = run(make(rebalance_every=every), p)
    expected = backtest_weights(panel_of(p), schedule(pure(panel_of(p)), every))
    cumulative = math.prod(1 + r for r in expected.returns)
    assert float(result.equity[-1]) / float(result.equity[0]) == pytest.approx(cumulative, rel=1e-5)


def test_carry_dated_mapping_is_as_of_and_causal():
    p = paths(80)
    dated = {
        "ES": {"2024-01-01": 0.01, "2024-02-01": -0.02},
        "EURUSD": {"2024-01-01": 0.0},
        "BTCPERP": 0.03,
    }
    result = run(CarryStrategy(carry=dated, rebalance_every=1), p)
    first = result.weights[5]
    assert first["BTCPERP"] > first["EURUSD"]  # carry 0.03 > 0.0, and ES 0.01 in between
    late = result.weights[70]
    assert late["ES"] < 0 < late["BTCPERP"]  # ES carry flipped to -2% on 1 Feb


def test_mixed_futures_fx_crypto_book_with_integer_contracts():
    p = paths()
    result = run(
        TimeSeriesMomentum(lookback=60, vol_target=0.15, rebalance_every=5),
        p,
        fractional=False,
        cash=50_000_000,
    )
    assert float(result.equity[-1]) > 0
    traded = {f.symbol for f in result.fills}
    assert traded == set(SYMBOLS)
    es = [f for f in result.fills if f.symbol == "ES"]
    assert es and all(f.quantity == int(f.quantity) for f in es)  # whole contracts
    # multiplier-aware: an ES position is quantity x 50 x price, a fraction of equity
    pos = next(x for x in result.final_positions if x.symbol == "ES")
    price = Decimal(str(p["ES"][-1]))
    value = pos.quantity * price * 50
    assert abs(float(value) / float(result.equity[-1])) < 2.5
    gross = max(float(g) for g in result.gross_exposure)
    assert 0 < gross < 30 * float(result.equity[0])


def test_every_strategy_runs_on_the_mixed_book_without_warnings_or_nans():
    p = paths(200)
    for _, make, _ in CASES:
        result = run(make(rebalance_every=10), p, fractional=False, cash=50_000_000)
        assert all(math.isfinite(float(x)) for x in result.equity)
        assert not any("reject" in w.lower() for w in result.warnings)


def test_strategies_are_causal_in_the_engine():
    p = paths(200)
    t0 = 150
    q = {
        s: v[: t0 + 1] + [round(x * 0.5, 6) for x in v[t0 + 1 :]] for s, v in p.items()
    }  # halve every later price
    for label, make, _ in CASES:
        a = run(make(rebalance_every=3), p)
        b = run(make(rebalance_every=3), q)
        assert a.fills, label
        keep = [f for f in a.fills if f.ts_ns <= a.timestamps[t0]]
        keep2 = [f for f in b.fills if f.ts_ns <= b.timestamps[t0]]
        assert keep == keep2, label
        assert a.weights[: t0 + 1] == b.weights[: t0 + 1], label
        # a bar after the change (t0 + 1) fills at an unchanged open only if decided at t0
        assert a.equity[: t0 + 1] == b.equity[: t0 + 1], label


@pytest.mark.parametrize(
    "build",
    [
        lambda: TimeSeriesMomentum(lookback=0),
        lambda: TimeSeriesMomentum(vol_target=-0.1),
        lambda: TimeSeriesMomentum(center_of_mass=0),
        lambda: TimeSeriesMomentum(max_leverage=0),
        lambda: TimeSeriesMomentum(rebalance_every=0),
        lambda: TimeSeriesMomentum(lookback=True),
        lambda: TrendFollowing(lookbacks=()),
        lambda: TrendFollowing(lookbacks=(21, 0)),
        lambda: TrendFollowing(vol_target=float("nan")),
        lambda: CrossSectionalMomentumLS(lookback=21, skip=21),
        lambda: CrossSectionalMomentumLS(gross=0),
        lambda: CarryStrategy(),
        lambda: CarryStrategy(carry={"A": 0.1}, carry_macro="c.{symbol}"),
        lambda: CarryStrategy(carry={"A": float("nan")}),
        lambda: CarryStrategy(carry={"A": {}}),
        lambda: CarryStrategy(carry={"A": {"Jan": 0.1}}),
        lambda: CarryStrategy(carry={"A": 0.1}, mode="bad"),
        lambda: CarryStrategy(carry_macro="carry"),
        lambda: RiskParityVolTarget(window=2),
        lambda: RiskParityVolTarget(method="hrp"),
        lambda: RiskParityVolTarget(target_vol=0),
        lambda: RiskParityVolTarget(max_leverage=-1),
    ],
)
def test_invalid_parameters_are_rejected(build):
    with pytest.raises(ValueError):
        build()


def test_strategy_names_docstrings_and_params():
    for cls in (
        TimeSeriesMomentum,
        TrendFollowing,
        CrossSectionalMomentumLS,
        CarryStrategy,
        RiskParityVolTarget,
    ):
        assert cls.name and cls.__doc__ and "\n" not in cls.__doc__.strip()
    assert TimeSeriesMomentum(lookback=100).params["lookback"] == 100


class _Macro:
    """Point-in-time macro feed: carry series named ``carry.<symbol>``."""

    def names(self):
        return ("carry.ES", "carry.EURUSD", "carry.BTCPERP")

    def value(self, name, ts_ns):
        return {"carry.ES": 0.0, "carry.EURUSD": -0.02, "carry.BTCPERP": 0.05}[name]


def test_carry_from_macro_series_matches_static_mapping():
    p = paths(60)
    data = to_market_data(
        [p[s] for s in SYMBOLS], list(SYMBOLS), START, NS_PER_DAY,
        gap_noise=0.0, wick=0.0, tick_size="0.000001",
    )  # fmt: skip
    cfg = BacktestConfig(initial_cash=D(20_000_000), max_leverage=D(30), macro=_Macro())
    via_macro = run_backtest(
        data, instruments(True), CarryStrategy(carry_macro="carry.{symbol}", rebalance_every=1), cfg
    )
    static = {"ES": 0.0, "EURUSD": -0.02, "BTCPERP": 0.05}
    direct = run(CarryStrategy(carry=static, rebalance_every=1), p)
    assert via_macro.equity == direct.equity


def test_engine_misses_overnight_gap_when_open_differs_from_previous_close():
    # Orders fill at the next open: with gaps the engine is NOT the close-to-close backtest.
    p = paths()
    data = to_market_data(
        [p[s] for s in SYMBOLS], list(SYMBOLS), START, NS_PER_DAY,
        gap_noise=1.0, wick=0.5, tick_size="0.000001",
    )  # fmt: skip
    cfg = BacktestConfig(initial_cash=D(20_000_000), max_leverage=D(30))
    strat = TimeSeriesMomentum(lookback=60, vol_target=0.15, rebalance_every=1)
    gapped = run_backtest(data, instruments(True), strat, cfg)
    r = panel_of(p)
    pure = math.prod(1 + x for x in backtest_weights(r, tsmom_weights(r, 60, 0.15)).returns)
    ratio = float(gapped.equity[-1]) / float(gapped.equity[0])
    assert abs(ratio - pure) > 1e-3
    assert "open equals the previous close" in " ".join(
        __import__("vietquant.fund.strategies", fromlist=["x"]).__doc__.split()
    )
