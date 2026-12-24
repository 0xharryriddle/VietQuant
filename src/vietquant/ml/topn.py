"""Top-N model picks against an index, after costs, with turnover controls.

One call, :func:`topn_study`, answers the question a stock-picking model has to survive: does
buying its ``top`` names every day beat the index once the costs of trading are paid?  It computes
Qlib's Alpha158 features, makes walk-forward out-of-sample predictions **once** (purged and
embargoed, :func:`~vietquant.ml.models.fit_predict_walk_forward`; a training label is purged up
to the bar it really ends on, two bars of its own symbol later, so a halted name's label is not
cut short), then backtests several ways of turning the *same* predictions into trades:

* ``daily``: hold the ``top`` highest predictions, re-ranked every bar (``rank`` mode);
* ``topk_drop``: Qlib's ``TopkDropoutStrategy``, at most ``n_drop`` swaps per bar, so the traded
  fraction of the book is about ``2 * n_drop / top`` (buys plus sells);
* ``buffer``: ``rank`` mode with a hysteresis band, a held name is kept until its rank is beyond
  ``top + buffer``;
* ``max_turnover``: ``rank`` mode with a cap on the one-way traded fraction of the book per bar;

and buy-and-hold of the benchmark, which is always reported.  Every strategy runs through the
event engine with the same commission and slippage, so the numbers are after costs; the gross
return is the same fills with the fees and the slippage added back.

This is a **bridge module** of the engines layer (it runs backtests; see
:mod:`vietquant.layers`).  Numpy and the model packages (``vietquant[ml]``) are imported lazily
by :func:`topn_study`; :func:`backtest_variants`, :func:`year_table` and the report types need
only the standard library.  Results are simulations on the bars given: a bar set made of
today's index members is survivor-biased, and nothing here is a live result.

Units.  ``turnover_per_day`` is one-way: half of the traded notional (buys plus sells) divided
by the average equity and by the number of bars, so replacing the whole book once is 100% of
one bar.  Annual figures use 252 bars per year, like :mod:`vietquant.analytics`; calendar years
come from the UTC date of each bar, and the first and last year may be partial.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from decimal import Decimal
from typing import Any

from vietquant import analytics
from vietquant.backtest.config import BacktestConfig
from vietquant.backtest.engine import run_backtest
from vietquant.backtest.execution import BpsCommission, FixedBpsSlippage
from vietquant.backtest.result import BacktestResult
from vietquant.core.domain import Bar, Instrument, OrderStatus, from_ns, to_ns
from vietquant.data.bars import MarketData, synthetic_universe
from vietquant.ml.strategy import MLSignalStrategy
from vietquant.tables import Table

PERIODS_PER_YEAR = 252
VARIANT_NAMES = ("daily", "topk_drop", "buffer", "max_turnover")
BENCHMARK = "benchmark"
_LABEL = "LABEL0"
_LABEL_CS = "LABEL_CSRANK"
LABEL_NORMS = ("cs_rank", "none")
_LABEL_HORIZON = 2  # Ref($close, -2) / Ref($close, -1) - 1 looks two bars ahead
_LABEL_END = f"label_end_{_LABEL_HORIZON}"  # read by fit_predict_walk_forward with horizon=2
_BPS = 10_000.0

# --------------------------------------------------------------------------- inputs


@dataclass(frozen=True, slots=True)
class TopNCosts:
    """Per-side trading costs in basis points of traded notional: a commission (a fee) and a
    slippage (a worse fill price).  The defaults, 5 bps and 5 bps, are an assumption, not a
    quote from a broker."""

    commission_bps: float = 5.0
    slippage_bps: float = 5.0

    def __post_init__(self) -> None:
        for name in ("commission_bps", "slippage_bps"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int | float):
                raise ValueError(f"{name} must be a number")
            if not (math.isfinite(value) and value >= 0):
                raise ValueError(f"{name} must be finite and >= 0")

    def to_dict(self) -> dict[str, float]:
        return {
            "commission_bps": float(self.commission_bps),
            "slippage_bps": float(self.slippage_bps),
        }


@dataclass(frozen=True, slots=True)
class Variant:
    """A way to trade the predictions: ``mode`` and the :class:`MLSignalStrategy` options."""

    name: str
    mode: str = "rank"
    options: Mapping[str, Any] = field(default_factory=dict)


def named_variants(
    names: Sequence[str | Variant],
    *,
    n_drop: int = 2,
    buffer: int = 10,
    max_turnover: float = 0.10,
) -> list[Variant]:
    """Resolve variant names (``daily``, ``topk_drop``, ``buffer``, ``max_turnover``) with the
    given settings; :class:`Variant` objects pass through.  ``benchmark`` is always added by the
    study, so it is dropped here."""
    known = {
        "daily": Variant("daily", "rank"),
        "topk_drop": Variant(
            "topk_drop",
            "topk_drop",
            {"n_drop": n_drop, "hold_bars": 1, "only_tradable": False},
        ),
        "buffer": Variant("buffer", "rank", {"buffer": buffer}),
        "max_turnover": Variant("max_turnover", "rank", {"max_turnover": max_turnover}),
    }
    out: list[Variant] = []
    for item in names:
        if isinstance(item, Variant):
            variant = item
        elif item == BENCHMARK:
            continue
        elif item in known:
            variant = known[item]
        else:
            raise ValueError(
                f"unknown variant {item!r}; choose from {', '.join((*VARIANT_NAMES, BENCHMARK))}"
            )
        if variant.name == BENCHMARK or any(v.name == variant.name for v in out):
            raise ValueError(f"duplicate or reserved variant name {variant.name!r}")
        out.append(variant)
    if not out:
        raise ValueError("variants must name at least one strategy besides the benchmark")
    return out


# --------------------------------------------------------------------------- calendar years


@dataclass(frozen=True, slots=True)
class YearRow:
    """One calendar year: the strategy's and the benchmark's return and the difference
    (``excess``, a fraction: 0.02 is two percentage points)."""

    year: int
    strategy: float | None
    benchmark: float | None
    excess: float | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "year": self.year,
            "strategy": self.strategy,
            "benchmark": self.benchmark,
            "excess": self.excess,
        }


def _year_returns(ts_ns: Sequence[int], values: Sequence[float]) -> dict[int, float | None]:
    """Return per UTC calendar year from year-end values; the first year starts at ``[0]``."""
    if len(ts_ns) != len(values):
        raise ValueError("timestamps and values must have equal length")
    last: dict[int, int] = {}
    for i, stamp in enumerate(ts_ns):
        last[datetime.fromtimestamp(stamp // 1_000_000_000, UTC).year] = i
    out: dict[int, float | None] = {}
    base = values[0] if values else 0.0
    for year, index in last.items():
        end = values[index]
        out[year] = end / base - 1.0 if base > 0.0 else None
        base = end
    return out


def year_table(
    ts_ns: Sequence[int], equity: Sequence[float], benchmark: Sequence[float]
) -> list[YearRow]:
    """Calendar-year returns of ``equity`` and ``benchmark`` (both on the timestamps ``ts_ns``)
    and the excess of the first over the second."""
    if len(benchmark) != len(equity):
        raise ValueError("equity and benchmark must have equal length")
    strategy = _year_returns(ts_ns, equity)
    index = _year_returns(ts_ns, benchmark)
    rows = []
    for year, s in strategy.items():
        b = index[year]
        rows.append(YearRow(year, s, b, None if s is None or b is None else s - b))
    return rows


def years_beaten(rows: Sequence[YearRow]) -> tuple[int, int]:
    """``(years the strategy beat the benchmark, years run)``; years with an undefined return
    are not counted as run."""
    run = [r for r in rows if r.excess is not None]
    return sum(1 for r in run if r.excess > 0.0), len(run)  # type: ignore[operator]


# --------------------------------------------------------------------------- reports


def _annualize(total: float, periods: int) -> float | None:
    if periods < 1 or total <= -1.0:
        return None
    return (1.0 + total) ** (PERIODS_PER_YEAR / periods) - 1.0


@dataclass(frozen=True, slots=True)
class VariantReport:
    """One strategy's result after costs.  Money is in the account currency.

    ``gross_*`` is the same fills with ``fees`` and ``slippage`` added back, so
    ``gross_pnl - fees - slippage == net_pnl``.  ``cost_share_of_gross`` is
    ``(fees + slippage) / gross_pnl`` and ``None`` when the gross P&L is not positive.
    ``annual_excess`` is the annual return minus the benchmark's, a fraction per year.
    """

    name: str
    options: Mapping[str, Any]
    periods: int
    initial_equity: float
    final_equity: float
    net_pnl: float
    gross_pnl: float
    total_return: float
    annual_return: float | None
    gross_total_return: float
    gross_annual_return: float | None
    fees: float
    slippage: float
    cost_share_of_gross: float | None
    fills: int
    traded_notional: float
    turnover_per_day: float | None
    annual_excess: float | None
    years: tuple[YearRow, ...]
    years_beaten: int
    years_run: int
    sharpe: float | None
    max_drawdown: float
    rejected_orders: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "options": dict(self.options),
            "periods": self.periods,
            "initial_equity": self.initial_equity,
            "final_equity": self.final_equity,
            "net_pnl": self.net_pnl,
            "gross_pnl": self.gross_pnl,
            "total_return": self.total_return,
            "annual_return": self.annual_return,
            "gross_total_return": self.gross_total_return,
            "gross_annual_return": self.gross_annual_return,
            "fees": self.fees,
            "slippage": self.slippage,
            "cost_share_of_gross": self.cost_share_of_gross,
            "fills": self.fills,
            "traded_notional": self.traded_notional,
            "turnover_per_day": self.turnover_per_day,
            "annual_excess": self.annual_excess,
            "years": [r.to_dict() for r in self.years],
            "years_beaten": self.years_beaten,
            "years_run": self.years_run,
            "sharpe": self.sharpe,
            "max_drawdown": self.max_drawdown,
            "rejected_orders": self.rejected_orders,
        }


def _slippage_cost(result: BacktestResult, data: MarketData) -> float:
    """Cash lost to fill prices worse than the bar's open, the reference of a market order."""
    total = Decimal(0)
    for fill in result.fills:
        bar = data.bar(fill.symbol, fill.ts_ns)
        if bar is not None:
            total += fill.side.sign * (fill.price - bar.open) * fill.quantity
    return float(total)


def _report(
    name: str,
    options: Mapping[str, Any],
    result: BacktestResult,
    data: MarketData,
    benchmark: Sequence[float],
) -> VariantReport:
    equity = [float(v) for v in result.equity]
    stamps = result.timestamps
    periods = len(equity) - 1
    fees = math.fsum(float(f.fee) for f in result.fills)
    slippage = _slippage_cost(result, data)
    net_pnl = equity[-1] - equity[0]
    gross_pnl = net_pnl + fees + slippage
    total = equity[-1] / equity[0] - 1.0
    gross_total = (equity[-1] + fees + slippage) / equity[0] - 1.0
    notional = math.fsum(float(f.quantity * f.price) for f in result.fills)
    average = math.fsum(equity) / len(equity)
    returns = result.returns()
    rows = year_table(stamps, equity, benchmark)
    beaten, run = years_beaten(rows)
    annual = _annualize(total, periods)
    bench_annual = _annualize(benchmark[-1] / benchmark[0] - 1.0, periods)
    return VariantReport(
        name=name,
        options=dict(options),
        periods=periods,
        initial_equity=equity[0],
        final_equity=equity[-1],
        net_pnl=net_pnl,
        gross_pnl=gross_pnl,
        total_return=total,
        annual_return=annual,
        gross_total_return=gross_total,
        gross_annual_return=_annualize(gross_total, periods),
        fees=fees,
        slippage=slippage,
        cost_share_of_gross=(fees + slippage) / gross_pnl if gross_pnl > 0 else None,
        fills=len(result.fills),
        traded_notional=notional,
        turnover_per_day=notional / 2 / average / periods if periods and average > 0 else None,
        annual_excess=None if annual is None or bench_annual is None else annual - bench_annual,
        years=tuple(rows),
        years_beaten=beaten,
        years_run=run,
        sharpe=analytics.sharpe_ratio(returns, PERIODS_PER_YEAR),
        max_drawdown=analytics.max_drawdown(equity)[0],
        rejected_orders=sum(1 for o in result.orders if o.status is OrderStatus.REJECTED),
    )


def _benchmark_report(
    symbol: str, data: MarketData, stamps: Sequence[int], cash: float
) -> tuple[VariantReport, list[float]]:
    """Buy and hold of ``symbol`` from the first bar, scaled to ``cash``; no costs (an index
    fund's fee is not modelled)."""
    closes = []
    for ts in stamps:
        bar = data.last_bar(symbol, ts)
        if bar is None:
            raise ValueError(f"benchmark {symbol!r} has no bar at or before {from_ns(ts)}")
        closes.append(float(bar.close))
    equity = [cash * c / closes[0] for c in closes]
    periods = len(equity) - 1
    total = equity[-1] / equity[0] - 1.0
    rows = year_table(stamps, equity, equity)
    annual = _annualize(total, periods)
    report = VariantReport(
        name=BENCHMARK,
        options={"symbol": symbol},
        periods=periods,
        initial_equity=equity[0],
        final_equity=equity[-1],
        net_pnl=equity[-1] - equity[0],
        gross_pnl=equity[-1] - equity[0],
        total_return=total,
        annual_return=annual,
        gross_total_return=total,
        gross_annual_return=annual,
        fees=0.0,
        slippage=0.0,
        cost_share_of_gross=None,
        fills=0,
        traded_notional=0.0,
        turnover_per_day=0.0,
        annual_excess=0.0 if annual is not None else None,
        years=tuple(rows),
        years_beaten=0,
        years_run=len(rows),
        sharpe=analytics.sharpe_ratio(analytics.simple_returns(equity), PERIODS_PER_YEAR),
        max_drawdown=analytics.max_drawdown(equity)[0],
    )
    return report, equity


@dataclass(frozen=True, slots=True)
class TopNStudy:
    """The comparison: ``reports`` has one :class:`VariantReport` per strategy in the order
    asked, then ``benchmark``; ``setup`` records what produced it (JSON-safe)."""

    setup: Mapping[str, Any]
    reports: tuple[VariantReport, ...]

    def report(self, name: str) -> VariantReport:
        for r in self.reports:
            if r.name == name:
                return r
        raise KeyError(name)

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": "topn_study",
            "version": 1,
            "setup": dict(self.setup),
            "variants": {r.name: r.to_dict() for r in self.reports},
        }

    def render(self) -> str:
        """The comparison table and the per-year table as plain text."""
        return render(self)


# --------------------------------------------------------------------------- backtests


def equity_instruments(
    symbols: Sequence[str], tick_size: Decimal = Decimal("0.0001")
) -> dict[str, Instrument]:
    """Cash equities in USD on a fine tick grid (adjusted prices are not on a cent grid)."""
    return {s: Instrument(s, tick_size=tick_size) for s in symbols}


def _window(data: MarketData, start_ns: int) -> MarketData:
    last = data.timeline[-1]
    return data.between(start_ns, last)


def backtest_variants(
    data: MarketData,
    predictions: Table,
    benchmark: str,
    *,
    top: int,
    variants: Sequence[Variant],
    costs: TopNCosts | None = None,
    initial_cash: Decimal | int | str = Decimal(100_000_000),
    gross: float = 0.99,
    instruments: Mapping[str, Instrument] | None = None,
) -> tuple[VariantReport, ...]:
    """Backtest each variant on the **same** ``predictions`` and add the benchmark.

    ``data`` holds the stocks and the ``benchmark`` symbol; the stocks are the symbols of
    ``predictions``.  The run starts at the first prediction, so every strategy and the benchmark
    cover the same bars.  Orders are sent at the close of a bar and fill at the next bar's
    open, with ``costs`` applied to every fill.
    """
    costs = costs or TopNCosts()
    if benchmark not in data.symbols:
        raise ValueError(f"benchmark {benchmark!r} is not in the data")
    stocks = sorted({str(s) for s in predictions["symbol"]})
    if benchmark in stocks:
        raise ValueError("the benchmark must not be one of the predicted symbols")
    if top > len(stocks):
        raise ValueError(f"top={top} exceeds the {len(stocks)} predicted symbols")
    first = min(to_ns(t) for t in predictions["ts"])  # type: ignore[arg-type]
    window = _window(data, first)
    book = instruments or equity_instruments(window.symbols)
    config = BacktestConfig(
        initial_cash=Decimal(str(initial_cash)),
        cost=BpsCommission(Decimal(str(costs.commission_bps))),
        slippage=FixedBpsSlippage(Decimal(str(costs.slippage_bps))),
        benchmark=benchmark,
    )
    bench, bench_equity = _benchmark_report(
        benchmark, window, window.timeline, float(config.initial_cash)
    )
    reports = []
    for variant in variants:
        strategy = MLSignalStrategy(
            predictions,
            mode=variant.mode,
            top=top,
            gross=gross,
            symbols=stocks,
            **variant.options,
        )
        result = run_backtest(window, book, strategy, config)
        if result.timestamps != window.timeline:
            raise RuntimeError("backtest timestamps differ from the data timeline")
        reports.append(_report(variant.name, variant.options, result, window, bench_equity))
    return (*reports, bench)


# --------------------------------------------------------------------------- the study


def _moment(value: datetime | date | str | None, name: str) -> datetime | None:
    if value is None:
        return None
    if isinstance(value, str):
        value = datetime.fromisoformat(value)
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=UTC)
    if isinstance(value, date):
        return datetime(value.year, value.month, value.day, tzinfo=UTC)
    raise ValueError(f"{name} must be a date, a datetime or an ISO string")


def _merge(bars: MarketData, benchmark: str | MarketData) -> tuple[MarketData, str]:
    """``bars`` plus the benchmark series; returns the data and the benchmark's symbol."""
    if isinstance(benchmark, str):
        if benchmark not in bars.symbols:
            raise ValueError(f"benchmark symbol {benchmark!r} is not in the bars")
        return bars, benchmark
    if len(benchmark.symbols) != 1:
        raise ValueError("a benchmark MarketData must hold exactly one symbol")
    symbol = benchmark.symbols[0]
    if symbol in bars.symbols:
        raise ValueError(f"benchmark symbol {symbol!r} is also among the traded symbols")
    rows: list[Bar] = [b for s in bars.symbols for b in bars.rows(s)]
    rows.extend(benchmark.rows(symbol))
    return MarketData.from_bars(rows), symbol


def _with_label_end(panel: Table) -> Table:
    """``panel`` plus ``label_end_2``: when ``LABEL0`` is known, the time of the bar two rows of
    the row's own symbol later (``alpha158`` has one row per bar, by symbol then time), else
    ``None``.  Purging by it instead of ``horizon`` timeline bars keeps a halted symbol's label,
    which spans more timestamps than the others', away from the test block it reaches."""
    stamps = panel["ts"]
    rows: dict[object, list[int]] = {}
    for i, symbol in enumerate(panel["symbol"]):
        rows.setdefault(symbol, []).append(i)
    ends: list[object] = [None] * len(panel)
    for held in rows.values():
        for p in range(len(held) - _LABEL_HORIZON):
            ends[held[p]] = stamps[held[p + _LABEL_HORIZON]]
    return Table({**{c: panel[c] for c in panel.columns}, _LABEL_END: ends}, name=panel.name)


def _cs_rank_label(panel: Table) -> Table:
    """``panel`` plus ``LABEL_CSRANK``: the label's rank among the symbols of the same bar,
    centred and scaled to unit variance (Qlib's ``CSRankNorm``).  It uses only the labels of the
    row's own timestamp, so no row sees another bar's label."""
    stamps, labels = panel["ts"], panel[_LABEL]
    groups: dict[object, list[int]] = {}
    for i, (t, y) in enumerate(zip(stamps, labels, strict=True)):
        if isinstance(y, float) and math.isfinite(y):
            groups.setdefault(t, []).append(i)
    out: list[float | None] = [None] * len(stamps)
    for rows in groups.values():
        order = sorted(rows, key=lambda i: labels[i])  # type: ignore[arg-type,return-value]
        n, k = len(order), 0
        while k < n:  # average rank over ties
            j = k
            while j + 1 < n and labels[order[j + 1]] == labels[order[k]]:
                j += 1
            average = (k + j) / 2 + 1
            for i in order[k : j + 1]:
                out[i] = (average / n - 0.5) / _CS_STD
            k = j + 1
    columns: dict[str, Sequence[object]] = {c: panel[c] for c in panel.columns}
    columns[_LABEL_CS] = out
    return Table(columns, name=panel.name)


_CS_STD = 0.28867513459481287  # the standard deviation of a uniform variable on [0, 1]


def _random_factory(seed: int) -> Any:
    """A model that ignores its features and predicts noise: the control that shows what the
    pipeline, the universe and the costs give with no skill at all."""
    import numpy as np

    class RandomModel:
        def __init__(self) -> None:
            self.rng = np.random.default_rng(seed)  # one stream per fitted model: calls differ

        def fit(self, X: Any, y: Any, sample_weight: Any = None) -> RandomModel:
            return self

        def predict(self, X: Any) -> Any:
            return self.rng.standard_normal(len(X))

    return RandomModel


def _require_numpy() -> None:
    try:
        import numpy  # noqa: F401
    except ModuleNotFoundError:
        from vietquant.distribution import extra_install_command

        raise ModuleNotFoundError(
            f"topn_study needs numpy and the model packages: {extra_install_command('ml')}",
            name="numpy",
        ) from None


def topn_study(
    bars: MarketData,
    benchmark: str | MarketData,
    *,
    top: int = 20,
    model: str | Any = "lightgbm",
    model_params: Mapping[str, Any] | None = None,
    variants: Sequence[str | Variant] = VARIANT_NAMES,
    n_drop: int = 2,
    buffer: int = 10,
    max_turnover: float = 0.10,
    costs: TopNCosts | None = None,
    initial_cash: Decimal | int | str = Decimal(100_000_000),
    gross: float = 0.99,
    start: datetime | date | str | None = None,
    end: datetime | date | str | None = None,
    min_train: int | None = None,
    test_size: int = 63,
    embargo: int = 5,
    min_rows: int = 200,
    label_norm: str = "cs_rank",
    seed: int = 0,
    instruments: Mapping[str, Instrument] | None = None,
) -> TopNStudy:
    """Walk-forward Alpha158 predictions once, then compare ways of trading them after costs.

    ``bars`` are the traded stocks (adjusted for splits and dividends, daily) and ``benchmark``
    is a symbol in ``bars`` or a one-symbol :class:`MarketData` (it is never traded).  Features
    and the label are Qlib's Alpha158 (:func:`vietquant.features.alpha158`, ``label=True``).
    ``model`` is a name of :func:`vietquant.ml.available_models` (``lightgbm``, or ``ridge`` for
    a light one) or a zero-argument factory of a model with ``fit``/``predict``;
    ``test_size`` bars are predicted by each refit, trained on rows whose label ended at least
    ``embargo`` bars before the block.  The first test block starts at ``start`` (default: half
    of the timeline), ``min_train`` overrides that with a bar count, and bars after ``end`` are
    dropped.  Everything before ``start`` is used only for training.  The model is trained on
    the label's cross-sectional rank among the symbols of the same bar (``label_norm="cs_rank"``,
    Qlib's ``CSRankNorm``), which removes the market-wide move a pooled model would otherwise
    spend its trees on; ``"none"`` trains on the raw two-bar return.  ``model="random"`` is a
    control: noise predictions from ``seed``, so the comparison shows what the universe, the
    trading rule and the costs give by themselves.

    Raises :class:`ModuleNotFoundError` naming ``vietquant[ml]`` when numpy or the model's
    package is missing.
    """
    from vietquant.features.alpha158 import alpha158, alpha158_names
    from vietquant.ml.models import evaluate_predictions, fit_predict_walk_forward, model_factory

    if isinstance(top, bool) or not isinstance(top, int) or top < 1:
        raise ValueError("top must be a positive integer")
    if label_norm not in LABEL_NORMS:
        raise ValueError(f"label_norm must be one of {', '.join(LABEL_NORMS)}")
    chosen = named_variants(variants, n_drop=n_drop, buffer=buffer, max_turnover=max_turnover)
    costs = costs or TopNCosts()
    _require_numpy()
    if model == "random":
        factory = _random_factory(seed)
    else:
        factory = (
            model_factory(model, **dict(model_params or {})) if isinstance(model, str) else model
        )
    if not callable(factory):
        raise ValueError("model must be a model name or a factory")
    data, bench = _merge(bars, benchmark)
    end_at = _moment(end, "end")
    if end_at is not None:
        data = data.between(0, to_ns(end_at))
    stocks = tuple(s for s in data.symbols if s != bench)
    if len(stocks) <= top:
        raise ValueError(f"need more than top={top} traded symbols, got {len(stocks)}")
    panel = _with_label_end(alpha158(data, symbols=stocks, label=True))
    label = _LABEL
    if label_norm == "cs_rank":
        panel, label = _cs_rank_label(panel), _LABEL_CS
    stamps = sorted(set(panel["ts"]))  # type: ignore[type-var]
    start_at = _moment(start, "start")
    if min_train is None:
        if start_at is None:
            min_train = len(stamps) // 2
        else:
            min_train = sum(1 for t in stamps if t < start_at)  # type: ignore[operator]
            if min_train == 0:
                raise ValueError("start is before the first bar; there is nothing to train on")
    walk = fit_predict_walk_forward(
        panel,
        list(alpha158_names()),
        label,
        factory,
        min_train=min_train,
        test_size=test_size,
        horizon=_LABEL_HORIZON,
        embargo=embargo,
        min_rows=min_rows,
    )
    predictions = walk.predictions
    quality = evaluate_predictions(predictions, label, horizon=1)
    reports = backtest_variants(
        data,
        predictions,
        bench,
        top=top,
        variants=chosen,
        costs=costs,
        initial_cash=initial_cash,
        gross=gross,
        instruments=instruments,
    )
    first = min(predictions["ts"])  # type: ignore[type-var]
    last = max(predictions["ts"])  # type: ignore[type-var]
    setup = {
        "model": model if isinstance(model, str) else getattr(model, "__name__", "custom"),
        "model_params": dict(model_params or {}),
        "features": "alpha158",
        "label": label,
        "top": top,
        "n_drop": n_drop,
        "buffer": buffer,
        "max_turnover": max_turnover,
        "gross": gross,
        "costs": costs.to_dict(),
        "initial_cash": str(Decimal(str(initial_cash))),
        "symbols": len(stocks),
        "benchmark": bench,
        "first_prediction": first.isoformat(),  # type: ignore[attr-defined]
        "last_prediction": last.isoformat(),  # type: ignore[attr-defined]
        "test_size": test_size,
        "embargo": embargo,
        "folds": len(walk.folds["fold"]),
        "predictions": len(predictions["prediction"]),
        "rank_ic": quality.ic_cross_sectional,
        "periods_per_year": PERIODS_PER_YEAR,
        "notes": [
            "simulation on the bars given, not a live result",
            "the traded symbols are fixed for the whole run: no point-in-time membership, so a "
            "list of today's index members is survivor-biased",
            "orders go out at a bar's close and fill at the next open with the costs above",
        ],
    }
    return TopNStudy(setup, reports)


# --------------------------------------------------------------------------- synthetic data


def synthetic_bars(
    symbols: int = 30, periods: int = 900, seed: int = 0, start: datetime | None = None
) -> tuple[MarketData, str, dict[str, Instrument]]:
    """Seeded offline bars: ``symbols`` correlated stocks and an equal-weight index ``EWI``
    (the mean of the stocks' bar returns, rebalanced every bar, on the 0.01 tick grid).
    Returns the data, the benchmark symbol and the instruments."""
    if symbols < 2 or periods < 2:
        raise ValueError("symbols and periods must be at least 2")
    start = start or datetime(2015, 1, 1, tzinfo=UTC)
    names = [f"S{i:03d}" for i in range(symbols)]
    instruments, bars = synthetic_universe(names, start=start, periods=periods, seed=seed)
    by_symbol = MarketData.from_bars(bars)
    level = Decimal(100)
    index_bars: list[Bar] = []
    previous: dict[str, Decimal] = {}
    for ts in by_symbol.timeline:
        moves = []
        for s in names:
            bar = by_symbol.bar(s, ts)
            if bar is None:
                continue
            if s in previous:
                moves.append(float(bar.close / previous[s]) - 1.0)
            previous[s] = bar.close
        if moves:
            level = level * Decimal(1.0 + math.fsum(moves) / len(moves))
        price = level.quantize(Decimal("0.01"))
        index_bars.append(Bar("EWI", ts, price, price, price, price, Decimal(1)))
    instruments["EWI"] = Instrument("EWI")
    return MarketData.from_bars([*bars, *index_bars]), "EWI", instruments


# --------------------------------------------------------------------------- text


def _pct(value: float | None, digits: int = 1) -> str:
    return "n/a" if value is None else f"{value * 100:.{digits}f}%"


def _pp(value: float | None) -> str:
    return "n/a" if value is None else f"{value * 100:+.1f}"


def _money(value: float) -> str:
    return f"{value:,.0f}"


def _grid(header: Sequence[str], rows: Sequence[Sequence[str]]) -> list[str]:
    widths = [max(len(r[i]) for r in (header, *rows)) for i in range(len(header))]
    lines = [
        "  ".join(
            c.rjust(w) if i else c.ljust(w) for i, (c, w) in enumerate(zip(r, widths, strict=True))
        )
        for r in (header, *rows)
    ]
    return lines


def render(study: TopNStudy) -> str:
    """The comparison table (one row per variant) and the per-year table as text."""
    s = study.setup
    costs = s["costs"]
    lines = [
        f"top-{s['top']} {s['model']} picks vs {s['benchmark']}, "
        f"{s['first_prediction'][:10]} to {s['last_prediction'][:10]}, "
        f"{s['symbols']} symbols, costs per side: {costs['commission_bps']:g} bps commission "
        f"+ {costs['slippage_bps']:g} bps slippage",
        "",
    ]
    header = [
        "variant", "net total", "net/yr", "gross/yr", "fees", "slippage", "cost/gross",
        "turn/day", "excess/yr", "yrs beat", "sharpe", "max dd",
    ]  # fmt: skip
    rows = []
    for r in study.reports:
        rows.append(
            [
                r.name,
                _pct(r.total_return),
                _pct(r.annual_return),
                _pct(r.gross_annual_return),
                _money(r.fees),
                _money(r.slippage),
                _pct(r.cost_share_of_gross, 0),
                _pct(r.turnover_per_day),
                _pp(r.annual_excess) + " pp",
                "-" if r.name == BENCHMARK else f"{r.years_beaten}/{r.years_run}",
                "n/a" if r.sharpe is None else f"{r.sharpe:.2f}",
                _pct(r.max_drawdown),
            ]
        )
    lines += _grid(header, rows)
    lines += [
        "",
        "calendar-year returns (excess in percentage points; first/last year may be partial)",
    ]
    years = sorted({y.year for r in study.reports for y in r.years})
    names = [r.name for r in study.reports if r.name != BENCHMARK]
    by_year = {r.name: {y.year: y for y in r.years} for r in study.reports}
    head = ["year", BENCHMARK, *[f"{n}" for n in names], *[f"{n} excess" for n in names]]
    body = []
    for year in years:
        row = [str(year), _pct(by_year[BENCHMARK][year].strategy)]
        row += [_pct(by_year[n][year].strategy) for n in names]
        row += [_pp(by_year[n][year].excess) for n in names]
        body.append(row)
    lines += _grid(head, body)
    lines += [
        "",
        "years beaten: "
        + ", ".join(
            f"{n} {study.report(n).years_beaten}/{study.report(n).years_run}" for n in names
        ),
    ]
    lines += ["", *[f"note: {n}" for n in s["notes"]]]
    return "\n".join(lines)


__all__ = [
    "BENCHMARK",
    "VARIANT_NAMES",
    "TopNCosts",
    "TopNStudy",
    "Variant",
    "VariantReport",
    "YearRow",
    "backtest_variants",
    "equity_instruments",
    "named_variants",
    "render",
    "synthetic_bars",
    "topn_study",
    "year_table",
    "years_beaten",
]
