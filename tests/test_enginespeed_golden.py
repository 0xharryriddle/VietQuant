"""Golden digests of the bar engine: speed work must not change a single fill or equity value.

The digests were computed from the engine before the EngineSpeed work (HEAD ac4dd3d plus the
OrderBoards slice).  A change in any of them means a result changed.

Regenerated after the audit fixes that change results on purpose: on-ladder slippage and trailing
levels for ruled symbols, same-ex-date cash dividends before share changes, order_target_* netting
resting orders.  The ``*/uni/*`` and ``*/vn_ca_uni/*`` digests changed when the benchmark started
to settle a delisted symbol's slice at its payoff (0 for ``uni``, the last close for
``vn_ca_uni``) instead of following its later bars, and again when the run started to warn, once
per symbol, about bars outside a symbol's listings (these universes list S00 until d1 while its
bars go on, and in ``us3`` list S01 and S02 from 2025-03-01 after their first bars).  Only
``benchmark_equity`` from the delisting bar on and that one warning per symbol differ; fills,
orders and equity are unchanged.  Eleven of them (``us1/uni/{brk0,brk1,ivol,messy}`` and every
``vn4/vn_ca_uni``) changed once more when a listing end started to take effect before the ex-dates
of its bar: S00 is delisted on d1, the date of its own split (``us1``) and 10% stock dividend
(``vn4``), and those no longer apply to shares already paid out.  ``vn4`` no longer pays the
bonus shares and their cash in lieu at S00's pre-ex-date close, a windfall (``ivol``: 2381
instead of 2619 shares closed at 99,500, equity 23,690,045.45 VND lower on d1); its benchmark
slice is no longer inflated by the bonus factor, and later sizing follows the lower equity.  In
``us1`` the payoff is 0 either way: only the closing fill (8316 shares of S00 for ``ivol``, not
16632), the orders and warnings around it and the decimal exponent of the equity values differ.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import fields, replace
from datetime import UTC, date, datetime
from decimal import Decimal as D

import pytest

from vietquant import markets
from vietquant.backtest import strategy as S
from vietquant.backtest.boards import Boards, NegotiatedBoard, OddLotBoard, PloBoard
from vietquant.backtest.config import BacktestConfig
from vietquant.backtest.engine import run_backtest
from vietquant.backtest.execution import BarExecutionModel  # noqa: F401
from vietquant.backtest.financing import Financing, RateSeries
from vietquant.backtest.margin import MarginPolicy
from vietquant.backtest.strategy import Strategy
from vietquant.core.domain import Bar, Instrument, TimeInForce
from vietquant.data.bars import MarketData, synthetic_universe
from vietquant.data.corporate import ActionType, CorporateAction
from vietquant.data.universe import Listing, Universe


class Messy(Strategy):
    name = "messy"

    def on_start(self, ctx):
        self.n = 0
        self.ids = []

    def on_bar(self, ctx):
        self.n += 1
        for k, s in enumerate(ctx.symbols):
            h = ctx.history(s, 10)
            if len(h) < 10:
                continue
            px = h[-1]
            r = (self.n * 7 + k * 3) % 11
            if r == 0:
                ctx.order_target_percent(s, 0.2)
            elif r == 1:
                ctx.order(s, D(-150), tif=TimeInForce.DAY)
            elif r == 2:
                self.ids.append(ctx.order(s, D(300), limit=px * D("0.99")))
            elif r == 3 and self.ids:
                ctx.cancel(self.ids.pop(0))
            elif r == 4:
                ctx.order(s, D(500), limit=px * D("1.01"), tif=TimeInForce.IOC)
            elif r == 5:
                ctx.order_target_quantity(s, D(0))
            elif r == 6:
                ctx.rebalance({s: 0.3})


class Brackets(Strategy):
    """Enters with brackets, trailing stops, plain stops and time exits on a fixed schedule."""

    name = "brackets"

    def __init__(self, lot: int = 100, mode: int = 0) -> None:
        super().__init__()
        self.lot, self.mode = lot, mode

    def on_start(self, ctx):
        self.n = 0

    def on_bar(self, ctx):
        self.n += 1
        for k, s in enumerate(ctx.symbols):
            h = ctx.history(s, 5)
            if len(h) < 5 or not ctx.is_flat(s) or ctx.open_orders(s):
                continue
            if (self.n + 3 * k) % 4:
                continue
            px = h[-1]
            q = D(self.lot) * (1 if (self.n + k) % 3 else -1)
            kind = (self.n + k + self.mode) % 4
            sgn = 1 if q > 0 else -1
            if kind == 0:
                ctx.bracket(
                    s, q, stop=px * (1 - D("0.02") * sgn), target=px * (1 + D("0.03") * sgn)
                )
            elif kind == 1:
                ctx.bracket(s, q, trail=D("0.02") * px, target=px * (1 + D("0.05") * sgn))
            elif kind == 2:
                ctx.bracket(s, q, stop=px * (1 - D("0.03") * sgn), time_stop_bars=6)
            else:
                ctx.order(s, q)
                ctx.stop(s, -q, px * (1 - D("0.015") * sgn), reduce_only=True)


def vnscale(bars, factor=1000):
    out = []
    for b in bars:

        def q(x):
            return (x * factor / 100).to_integral_value() * 100

        o, h, low, c = (max(D(100), q(x)) for x in (b.open, b.high, b.low, b.close))
        h = max(h, o, c)
        low = min(low, o, c)
        out.append(Bar(b.symbol, b.ts_ns, o, h, low, c, b.volume))
    return out


def make(seed, n, periods, vn=False):
    syms = [f"S{i:02d}" for i in range(n)]
    insts, bars = synthetic_universe(
        syms, start=datetime(2025, 1, 1, tzinfo=UTC), periods=periods, seed=seed
    )
    if vn:
        bars = vnscale(bars)
        insts = {s: Instrument(s, currency="VND", tick_size=D(100), lot_size=D(1)) for s in syms}
    return insts, MarketData.from_bars(bars)


_RELEASE_NOTE = re.compile(r"; next shares sellable from \d{4}-\d{2}-\d{2}\)$")


def _historical_diagnostics(res):
    """Project calendar, share release, price-limit and delisting notes to the original vocabulary.

    Keep the original financial oracle. The dated-rules tests check the actual release date;
    these 140 consecutive calendar days contain 50 non-sessions per HOSE symbol.
    """
    calendar = tuple(w for w in res.warnings if " daily bar(s) " in w and " on days " in w)
    at_limit = tuple(w for w in res.warnings if "fill(s) at the day's price limit" in w)
    if not calendar:
        assert not at_limit
        return res
    # one message for the four symbols: same calendar, same count, same first bar
    assert len(calendar) == 1 and calendar[0].startswith(
        "S00, S01, S02, S03: 50 daily bar(s) each fall on days that are not trade dates of vn.hose"
    )
    orders = tuple(
        replace(
            order,
            reason=_RELEASE_NOTE.sub(")", order.reason),
            history=tuple(
                replace(step, reason=_RELEASE_NOTE.sub(")", step.reason)) for step in order.history
            ),
        )
        if _RELEASE_NOTE.search(order.reason)
        else order
        for order in res.orders
    )
    # The fallback price is part of the oracle. Only its explanation is new.
    warnings = tuple(
        _RELEASE_NOTE.sub(")", w).replace(
            "(last close; no delisting payoff supplied, assumed 0% return)", "(last close)"
        )
        for w in res.warnings
        if w not in calendar + at_limit
    )
    return replace(res, orders=orders, warnings=warnings)


def digest(res):
    # the zero-volume report fields came after the digests were taken (empty on these runs)
    skip = {"zero_volume_refused", "volume_unknown"}
    assert not any(getattr(res, name) for name in skip)
    # so did position_events: it records changes the digested fills, positions and equity show
    later = skip | {"position_events"}
    blob = "\n".join(
        f"{f.name}={getattr(res, f.name)!r}" for f in fields(res) if f.name not in later
    )
    return hashlib.sha256(blob.encode()).hexdigest()[:16], len(res.fills)


def _strategies():
    return {
        "sma": lambda: S.SmaCrossover(5, 20, gross=0.9),
        "mom": lambda: S.CrossSectionalMomentum(lookback=20, skip=3, top=2, bottom=2),
        "zs": lambda: S.ZScoreMeanReversion(window=8, entry=1.2, exit=0.3),
        "ivol": lambda: S.InverseVolatility(7, 3),
        "messy": Messy,
        "brk0": lambda: Brackets(100, 0),
        "brk1": lambda: Brackets(7, 1),
    }


def _cases():
    out = {}
    for tag, seed, n, vn in (("us1", 0, 1, False), ("us3", 1, 3, False), ("vn4", 2, 4, True)):
        insts, data = make(seed, n, 140, vn)
        syms = data.symbols
        cash = D(10**9) if vn else D(1_000_000)
        ccy = "VND" if vn else "USD"
        d0 = datetime.fromtimestamp(data.timeline[30] / 1e9, UTC).date()
        d1 = datetime.fromtimestamp(data.timeline[70] / 1e9, UTC).date()
        base = {"initial_cash": cash, "base_currency": ccy}
        cfgs = {
            "plain": BacktestConfig(**base),
            "tight": BacktestConfig(
                initial_cash=cash // 50, base_currency=ccy, max_leverage=D("1.5")
            ),
            "bench_long": BacktestConfig(**base, benchmark=syms[0], allow_short=False),
            "optimistic": BacktestConfig(**base, intrabar="nearest", stop_latency_bars=1),
            "trail_live": BacktestConfig(
                **base, trail_update="intrabar", max_participation=D("0.01")
            ),
            "reject": BacktestConfig(**base, reject_prob=0.15, reject_seed=7),
            "fin_margin": BacktestConfig(
                **base,
                max_leverage=D(3),
                financing=Financing(
                    margin_apr=RateSeries(D("0.10")),
                    cash_apr=RateSeries(D("0.02")),
                    default_borrow=RateSeries(D("0.03")),
                ),
                margin=MarginPolicy(
                    initial=D("0.5"), maintenance=D("0.3"), warn=D("0.1"), buffer=D("0.1")
                ),
            ),
        }
        if vn:
            mk1 = {s: markets.get_market("vn.hose") for s in syms}
            mk = {s: markets.get_rulebook("vn.hose") for s in syms}
            acts = (
                CorporateAction(syms[0], d0, ActionType.CASH_DIVIDEND, D(200)),
                CorporateAction(syms[-1], d1, ActionType.SPLIT, D(2)),
                CorporateAction(syms[0], d1, ActionType.STOCK_DIVIDEND, D("0.1")),
            )
            uni = Universe(
                [Listing(syms[0], "vn.hose", start=date(2025, 1, 1), end=d1, delist_value=None)]
                + [Listing(s, "vn.hose", start=date(2025, 1, 1)) for s in syms[1:]]
            )
            cfgs["vnrules"] = BacktestConfig(**base, markets=mk1)
            cfgs["vnbook"] = BacktestConfig(**base, markets=mk)
            cfgs["vnreject"] = BacktestConfig(**base, markets=mk1, rounding="reject")
            cfgs["vn_ca_uni"] = BacktestConfig(
                **base, markets=mk, corporate_actions=acts, universe=uni, dividend_tax=D("0.05")
            )
            cfgs["vn_ca_reinv"] = BacktestConfig(
                **base, markets=mk1, corporate_actions=acts, reinvest_dividends=True
            )
            cfgs["boards"] = BacktestConfig(
                **base,
                markets=mk1,
                boards=Boards(plo=PloBoard(), negotiated=NegotiatedBoard(), odd_lot=OddLotBoard()),
            )
            cfgs["vn_fin"] = BacktestConfig(
                **base,
                markets=mk1,
                max_leverage=D(2),
                financing=Financing(margin_apr=RateSeries(D("0.12"))),
                margin=MarginPolicy(initial=D("0.5"), maintenance=D("0.3")),
            )
        else:
            acts = (
                CorporateAction(syms[0], d0, ActionType.CASH_DIVIDEND, D("1.5")),
                CorporateAction(syms[-1], d1, ActionType.SPLIT, D(2)),
            )
            uni = Universe(
                [Listing(syms[0], "us", start=date(2025, 1, 1), end=d1, delist_value=D(0))]
                + [Listing(s, "us", start=date(2025, 3, 1)) for s in syms[1:]]
            )
            cfgs["ca"] = BacktestConfig(initial_cash=cash, corporate_actions=acts)
            cfgs["uni"] = BacktestConfig(initial_cash=cash, universe=uni, corporate_actions=acts)
        for cname, cfg in cfgs.items():
            for sname, make_strategy in _strategies().items():
                out[f"{tag}/{cname}/{sname}"] = (data, insts, make_strategy, cfg)
    return out


GOLDEN: dict[str, tuple[str, int]] = {
    "us1/bench_long/brk0": ("c9d9c4d244fe5c67", 38),
    "us1/bench_long/brk1": ("61b66a566b1f0731", 38),
    "us1/bench_long/ivol": ("b8611fe824b61dbd", 40),
    "us1/bench_long/messy": ("856a08b2759ee93e", 59),
    "us1/bench_long/mom": ("1602d7370b1b90fd", 0),
    "us1/bench_long/sma": ("736a630d6973cc75", 9),
    "us1/bench_long/zs": ("40538fffa9325205", 17),
    "us1/ca/brk0": ("ba64a81dfdf21b1e", 17),
    "us1/ca/brk1": ("af70271bc2c2b973", 19),
    "us1/ca/ivol": ("8836df381a4163ef", 40),
    "us1/ca/messy": ("960ee0e0b1673b4d", 70),
    "us1/ca/mom": ("c7d018ebe3e40702", 0),
    "us1/ca/sma": ("d0f9360d0c118d88", 9),
    "us1/ca/zs": ("8a8074d0d0470e4c", 27),
    "us1/fin_margin/brk0": ("70881abe3ed72ce7", 42),
    "us1/fin_margin/brk1": ("e8a0eeac770c1eaa", 48),
    "us1/fin_margin/ivol": ("745fec2a0f8c938e", 39),
    "us1/fin_margin/messy": ("4a6808634ac49065", 70),
    "us1/fin_margin/mom": ("407d9a39f572521e", 0),
    "us1/fin_margin/sma": ("224aafe4b8293fe9", 9),
    "us1/fin_margin/zs": ("9930cbfdd3a455f0", 27),
    "us1/optimistic/brk0": ("0539a010fe7ac0cb", 42),
    "us1/optimistic/brk1": ("cf9d211d63578265", 48),
    "us1/optimistic/ivol": ("b8611fe824b61dbd", 40),
    "us1/optimistic/messy": ("bdd3cd8d44007db0", 70),
    "us1/optimistic/mom": ("1602d7370b1b90fd", 0),
    "us1/optimistic/sma": ("736a630d6973cc75", 9),
    "us1/optimistic/zs": ("56b04bbc4484eac9", 27),
    "us1/plain/brk0": ("147cf0b3d903c432", 42),
    "us1/plain/brk1": ("cf9d211d63578265", 48),
    "us1/plain/ivol": ("b8611fe824b61dbd", 40),
    "us1/plain/messy": ("bdd3cd8d44007db0", 70),
    "us1/plain/mom": ("1602d7370b1b90fd", 0),
    "us1/plain/sma": ("736a630d6973cc75", 9),
    "us1/plain/zs": ("56b04bbc4484eac9", 27),
    "us1/reject/brk0": ("a410a636e153b824", 34),
    "us1/reject/brk1": ("53bb79595772a4bc", 9),
    "us1/reject/ivol": ("d868a3dd716f8e72", 32),
    "us1/reject/messy": ("0e731dcd094fdff8", 54),
    "us1/reject/mom": ("1602d7370b1b90fd", 0),
    "us1/reject/sma": ("a53c55e3468de320", 7),
    "us1/reject/zs": ("c3b5ef640fb541eb", 25),
    "us1/tight/brk0": ("ab27802a4b878050", 42),
    "us1/tight/brk1": ("5999bb729851c20b", 48),
    "us1/tight/ivol": ("1e47d044e99ab5d3", 8),
    "us1/tight/messy": ("6362c5f9ffced3c0", 44),
    "us1/tight/mom": ("19bd82615d342279", 0),
    "us1/tight/sma": ("c98fe0bc10a52152", 9),
    "us1/tight/zs": ("f3d21b268d95bde5", 27),
    "us1/trail_live/brk0": ("147cf0b3d903c432", 42),
    "us1/trail_live/brk1": ("cf79def5edb38163", 58),
    "us1/trail_live/ivol": ("a71b934521d93d12", 44),
    "us1/trail_live/messy": ("5801baf839c08125", 72),
    "us1/trail_live/mom": ("1602d7370b1b90fd", 0),
    "us1/trail_live/sma": ("30209f4279481c83", 17),
    "us1/trail_live/zs": ("03511b531a69637f", 74),
    "us1/uni/brk0": ("4fb876c5961284ba", 18),
    "us1/uni/brk1": ("b1b3adadb2e5968e", 20),
    "us1/uni/ivol": ("acdb303f9f01869c", 19),
    "us1/uni/messy": ("14b62c976ad24654", 33),
    "us1/uni/mom": ("f56965a2f9699be2", 0),
    "us1/uni/sma": ("91c84a3a16374b83", 4),
    "us1/uni/zs": ("32765a87332e72bd", 16),
    "us3/bench_long/brk0": ("c95eed29cbcc1422", 120),
    "us3/bench_long/brk1": ("a9dcf2d0ff2a0bb6", 95),
    "us3/bench_long/ivol": ("2e8673e34811a203", 132),
    "us3/bench_long/messy": ("e28186bb3ee456f9", 187),
    "us3/bench_long/mom": ("533870bf9695357a", 0),
    "us3/bench_long/sma": ("e95c824084a9a721", 30),
    "us3/bench_long/zs": ("7104df556320d0fe", 40),
    "us3/ca/brk0": ("96def405059f2069", 136),
    "us3/ca/brk1": ("78840a6010478fac", 106),
    "us3/ca/ivol": ("da472afe7023995d", 132),
    "us3/ca/messy": ("5a4c51392ff80dce", 222),
    "us3/ca/mom": ("4b6dc4e8ac2db2a4", 0),
    "us3/ca/sma": ("f028581acba0d9a1", 30),
    "us3/ca/zs": ("c004d8d3aaf84975", 85),
    "us3/fin_margin/brk0": ("05deca0e5aab5428", 167),
    "us3/fin_margin/brk1": ("e38baa7fdd90fa51", 137),
    "us3/fin_margin/ivol": ("37b3fa37454430c2", 132),
    "us3/fin_margin/messy": ("4c6cde0a293269bf", 222),
    "us3/fin_margin/mom": ("e98f6396105efa75", 0),
    "us3/fin_margin/sma": ("3d3b22f4800ed8c2", 30),
    "us3/fin_margin/zs": ("618fa4f9862f077d", 87),
    "us3/optimistic/brk0": ("9ad7059869d9c11b", 167),
    "us3/optimistic/brk1": ("33f6c9fe8fb26e47", 137),
    "us3/optimistic/ivol": ("22c4dd69cf2c088c", 132),
    "us3/optimistic/messy": ("8fac3e3bbaf7a605", 222),
    "us3/optimistic/mom": ("7fc65f2a7cca6981", 0),
    "us3/optimistic/sma": ("bdaf2661ea2eef9d", 30),
    "us3/optimistic/zs": ("0f75a0254f6b1335", 87),
    "us3/plain/brk0": ("9ad7059869d9c11b", 167),
    "us3/plain/brk1": ("ea03c235117b3759", 137),
    "us3/plain/ivol": ("22c4dd69cf2c088c", 132),
    "us3/plain/messy": ("8fac3e3bbaf7a605", 222),
    "us3/plain/mom": ("7fc65f2a7cca6981", 0),
    "us3/plain/sma": ("bdaf2661ea2eef9d", 30),
    "us3/plain/zs": ("0f75a0254f6b1335", 87),
    "us3/reject/brk0": ("6dd91d069e1913f7", 80),
    "us3/reject/brk1": ("1ef05cce9b904c30", 50),
    "us3/reject/ivol": ("140a1a308dee4466", 107),
    "us3/reject/messy": ("71746d0153be7a5b", 188),
    "us3/reject/mom": ("7fc65f2a7cca6981", 0),
    "us3/reject/sma": ("414862be22f0ae9f", 21),
    "us3/reject/zs": ("0e4c8d2fbaa902fe", 70),
    "us3/tight/brk0": ("29ef7d4cb220121d", 167),
    "us3/tight/brk1": ("47b5fb5d1a891cfe", 137),
    "us3/tight/ivol": ("71b5d7a25a69d504", 132),
    "us3/tight/messy": ("34cae1d1ece23b30", 174),
    "us3/tight/mom": ("bd7cc50d1531a8f0", 0),
    "us3/tight/sma": ("c362b0bbe086e1e3", 30),
    "us3/tight/zs": ("aed59fbbdb69dee4", 87),
    "us3/trail_live/brk0": ("9ad7059869d9c11b", 167),
    "us3/trail_live/brk1": ("9759d43d96615b13", 139),
    "us3/trail_live/ivol": ("3ad7018ccc50e07e", 137),
    "us3/trail_live/messy": ("600314c05ef73406", 271),
    "us3/trail_live/mom": ("7fc65f2a7cca6981", 0),
    "us3/trail_live/sma": ("33b2a42f7b5ce832", 45),
    "us3/trail_live/zs": ("e9df72a1b9d9a820", 129),
    "us3/uni/brk0": ("0501389603b3148e", 64),
    "us3/uni/brk1": ("73624a34b81347e4", 44),
    "us3/uni/ivol": ("6cf1e05799c226f1", 76),
    "us3/uni/messy": ("f3215b4b2fdf4d1e", 124),
    "us3/uni/mom": ("ecba7f0b80794b07", 0),
    "us3/uni/sma": ("07824616a892c5a3", 14),
    "us3/uni/zs": ("896902a3036c42f9", 52),
    "vn4/bench_long/brk0": ("ada6a34203d2b997", 144),
    "vn4/bench_long/brk1": ("831a3696345c62eb", 139),
    "vn4/bench_long/ivol": ("bde02a868a2a4968", 176),
    "vn4/bench_long/messy": ("8f502af20ed0754e", 257),
    "vn4/bench_long/mom": ("a34f729b15509a4f", 12),
    "vn4/bench_long/sma": ("ccce7dd683e1c933", 37),
    "vn4/bench_long/zs": ("77c908eb1e5fcbe7", 53),
    "vn4/boards/brk0": ("000923de48c2d381", 106),
    "vn4/boards/brk1": ("4ca586aeee811272", 0),
    "vn4/boards/ivol": ("a51333d6dafde065", 160),
    "vn4/boards/messy": ("8771b7afe81c03e0", 193),
    "vn4/boards/mom": ("7bb2ac77ebf18e9e", 7),
    "vn4/boards/sma": ("7b307b345cbd2537", 35),
    "vn4/boards/zs": ("78ed3097d4ad027c", 50),
    "vn4/fin_margin/brk0": ("4a57bc6ce602ffa9", 188),
    "vn4/fin_margin/brk1": ("cb8f46d13285e8c2", 185),
    "vn4/fin_margin/ivol": ("fd75d21ead642f46", 176),
    "vn4/fin_margin/messy": ("0f2599c5f4754d63", 323),
    "vn4/fin_margin/mom": ("dbaf5d8fdfdc64f5", 24),
    "vn4/fin_margin/sma": ("9110ff2c79600fe0", 37),
    "vn4/fin_margin/zs": ("4f558b28d668d4ad", 109),
    "vn4/optimistic/brk0": ("b1ca44e362d3f9a8", 188),
    "vn4/optimistic/brk1": ("2e620ae8a768b261", 185),
    "vn4/optimistic/ivol": ("b35540d6db878ed0", 176),
    "vn4/optimistic/messy": ("1097a63f970c0663", 323),
    "vn4/optimistic/mom": ("b5d0b763b1922419", 24),
    "vn4/optimistic/sma": ("6f016b24e437e633", 37),
    "vn4/optimistic/zs": ("00c213ae2185d9af", 108),
    "vn4/plain/brk0": ("b1ca44e362d3f9a8", 188),
    "vn4/plain/brk1": ("2e620ae8a768b261", 185),
    "vn4/plain/ivol": ("b35540d6db878ed0", 176),
    "vn4/plain/messy": ("1097a63f970c0663", 323),
    "vn4/plain/mom": ("b5d0b763b1922419", 24),
    "vn4/plain/sma": ("6f016b24e437e633", 37),
    "vn4/plain/zs": ("00c213ae2185d9af", 108),
    "vn4/reject/brk0": ("650c3a38c0ceff22", 62),
    "vn4/reject/brk1": ("c9f9e4c8008d310f", 95),
    "vn4/reject/ivol": ("6e4808375cc5df83", 145),
    "vn4/reject/messy": ("6a865113c10ff99d", 278),
    "vn4/reject/mom": ("9d610ae5b0c40d4c", 17),
    "vn4/reject/sma": ("0f3841d52fdf8c18", 33),
    "vn4/reject/zs": ("41ffd76cb62a928e", 82),
    "vn4/tight/brk0": ("43f4436d5a8b3214", 188),
    "vn4/tight/brk1": ("29159bf04120932e", 185),
    "vn4/tight/ivol": ("06ea6d07fb861d06", 172),
    "vn4/tight/messy": ("8a345e45a8fd1ea2", 253),
    "vn4/tight/mom": ("a295146746bbe141", 23),
    "vn4/tight/sma": ("96f49f5aad084122", 37),
    "vn4/tight/zs": ("3335cccd1c0f533a", 109),
    "vn4/trail_live/brk0": ("b1ca44e362d3f9a8", 188),
    "vn4/trail_live/brk1": ("5dcd5d37438f5e8a", 197),
    "vn4/trail_live/ivol": ("f43eaa8b1b3f818a", 186),
    "vn4/trail_live/messy": ("56c5845e9ef6c005", 383),
    "vn4/trail_live/mom": ("bd18204af4edccd9", 43),
    "vn4/trail_live/sma": ("a24aabde71b71b37", 57),
    "vn4/trail_live/zs": ("28b929a98c21adb0", 177),
    "vn4/vn_ca_reinv/brk0": ("e82940267eac0a4d", 87),
    "vn4/vn_ca_reinv/brk1": ("88a6b766834ce02a", 94),
    "vn4/vn_ca_reinv/ivol": ("a6289853d785cb8d", 176),
    "vn4/vn_ca_reinv/messy": ("912f38bffa1db74d", 201),
    "vn4/vn_ca_reinv/mom": ("4d1ddca24a7a697d", 11),
    "vn4/vn_ca_reinv/sma": ("1d941764c1fc7227", 36),
    "vn4/vn_ca_reinv/zs": ("bde0417675820e86", 51),
    "vn4/vn_ca_uni/brk0": ("c0757509013c90ec", 82),
    "vn4/vn_ca_uni/brk1": ("36eb5b293c6dd311", 81),
    "vn4/vn_ca_uni/ivol": ("69f67e03511f72c2", 154),
    "vn4/vn_ca_uni/messy": ("497d70da34b605be", 171),
    "vn4/vn_ca_uni/mom": ("1954d20667208d33", 11),
    "vn4/vn_ca_uni/sma": ("4e4a251826dfdffa", 30),
    "vn4/vn_ca_uni/zs": ("f8899d44244ec062", 44),
    "vn4/vn_fin/brk0": ("000923de48c2d381", 106),
    "vn4/vn_fin/brk1": ("4acd75077b6fda96", 105),
    "vn4/vn_fin/ivol": ("8a79f504a2368af0", 176),
    "vn4/vn_fin/messy": ("46ac6690321e1411", 214),
    "vn4/vn_fin/mom": ("a8818eef174b6e38", 12),
    "vn4/vn_fin/sma": ("df7e5660df6a0222", 36),
    "vn4/vn_fin/zs": ("2be2c1d0156c351e", 52),
    "vn4/vnbook/brk0": ("db9c18aea2c1dd73", 106),
    "vn4/vnbook/brk1": ("c3f00d4987c1eda5", 105),
    "vn4/vnbook/ivol": ("8a79f504a2368af0", 176),
    "vn4/vnbook/messy": ("f7376689e4ae99ce", 195),
    "vn4/vnbook/mom": ("a8818eef174b6e38", 12),
    "vn4/vnbook/sma": ("df7e5660df6a0222", 36),
    "vn4/vnbook/zs": ("78ed3097d4ad027c", 50),
    "vn4/vnreject/brk0": ("000923de48c2d381", 106),
    "vn4/vnreject/brk1": ("4acd75077b6fda96", 105),
    "vn4/vnreject/ivol": ("d6532b9566b2c11a", 6),
    "vn4/vnreject/messy": ("3f0a069c66e85358", 97),
    "vn4/vnreject/mom": ("8b2cb8fca4856687", 0),
    "vn4/vnreject/sma": ("0b4e93b98877bc8e", 0),
    "vn4/vnreject/zs": ("83114365701c0948", 0),
    "vn4/vnrules/brk0": ("000923de48c2d381", 106),
    "vn4/vnrules/brk1": ("4acd75077b6fda96", 105),
    "vn4/vnrules/ivol": ("8a79f504a2368af0", 176),
    "vn4/vnrules/messy": ("f7376689e4ae99ce", 195),
    "vn4/vnrules/mom": ("a8818eef174b6e38", 12),
    "vn4/vnrules/sma": ("df7e5660df6a0222", 36),
    "vn4/vnrules/zs": ("78ed3097d4ad027c", 50),
}


def _run_all():
    return {
        key: digest(_historical_diagnostics(run_backtest(data, insts, mk(), cfg)))
        for key, (data, insts, mk, cfg) in _cases().items()
    }


def test_golden_digests_unchanged():
    got = _run_all()
    assert got.keys() == GOLDEN.keys()
    bad = {k: (got[k], GOLDEN[k]) for k in got if got[k] != GOLDEN[k]}
    assert not bad, f"{len(bad)} result digests changed, first: {next(iter(bad.items()))}"


def test_golden_set_is_representative():
    assert len(GOLDEN) >= 150
    assert sum(1 for _, n in GOLDEN.values() if n > 0) >= len(GOLDEN) * 0.7
    assert len({h for h, _ in GOLDEN.values()}) > len(GOLDEN) * 0.4


if __name__ == "__main__":
    pytest.main([__file__])
