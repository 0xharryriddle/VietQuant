"""Parity of the optional Rust core against the pure-Python book and auction.

Native-dependent tests skip when ``vietquant_core`` is not built; build it with
``maturin develop --release -m rust/vietquant-core/Cargo.toml``.
"""

from __future__ import annotations

import os
import random
import subprocess
import sys
import types
from collections.abc import Callable
from decimal import Decimal
from typing import Any

import pytest

from vietquant import _native as nat

if os.environ.get("VIETQUANT_REQUIRE_NATIVE") == "1" and not nat.available():
    raise RuntimeError("VIETQUANT_REQUIRE_NATIVE=1 but vietquant_core cannot be imported")
_needs_core = pytest.mark.skipif(not nat.available(), reason="vietquant_core is not built")


def needs_native(test: Callable[..., Any]) -> Callable[..., Any]:
    """Mark a test that needs the Rust core: ``native`` tier, skipped when it is not built."""
    return pytest.mark.native(_needs_core(test))


BAND = "price is outside the daily price band"


# ---- loader ---------------------------------------------------------------------------------


def test_import_vietquant_does_not_load_native() -> None:
    code = (
        "import sys, vietquant; "
        "assert 'vietquant_core' not in sys.modules; "
        "assert 'vietquant._native' not in sys.modules"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_env_disables_native(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(nat.ENV_VAR, "0")
    assert not nat.available()
    with pytest.raises(ImportError, match=nat.ENV_VAR):
        nat.load()
    assert nat.resolve_backend("auto") == "python"
    with pytest.raises(ImportError):
        nat.resolve_backend("native")


def test_missing_native_error_names_build_command(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(nat.ENV_VAR, raising=False)
    monkeypatch.setattr(nat, "_module", None)
    monkeypatch.setitem(sys.modules, "vietquant_core", None)
    assert not nat.available()
    with pytest.raises(ImportError, match="maturin develop --release"):
        nat.load()


def _install_stale_core(monkeypatch: pytest.MonkeyPatch, protocol: int | None) -> None:
    """Put a fake ``vietquant_core`` of another interface version where the loader finds it."""
    stale = types.ModuleType("vietquant_core")
    stale.VERSION = "0.0.1"  # type: ignore[attr-defined]
    if protocol is not None:
        stale.PROTOCOL = protocol  # type: ignore[attr-defined]
    monkeypatch.delenv(nat.ENV_VAR, raising=False)
    monkeypatch.setattr(nat, "_module", None)
    monkeypatch.setitem(sys.modules, "vietquant_core", stale)


@pytest.mark.parametrize("protocol", [None, nat.PROTOCOL + 1])
def test_core_of_another_protocol_is_refused(
    monkeypatch: pytest.MonkeyPatch, protocol: int | None
) -> None:
    _install_stale_core(monkeypatch, protocol)
    with pytest.raises(nat.ProtocolMismatch, match=f"speaks protocol {protocol}") as err:
        nat.load()
    assert nat.BUILD_COMMAND in str(err.value)
    with pytest.warns(RuntimeWarning, match="rebuild it with"):
        assert not nat.available()
    with pytest.warns(RuntimeWarning, match="rebuild it with"):
        assert nat.resolve_backend("auto") == "python"


def test_hft_backtest_says_why_it_runs_in_python(monkeypatch: pytest.MonkeyPatch) -> None:
    from vietquant.hft import HftAsset, HftBacktest, depth_event

    asset = HftAsset(tick_size=Decimal(1))
    tape = [depth_event(1_000, 1_500, 1, 100, 5)]
    _install_stale_core(monkeypatch, None)
    with pytest.warns(RuntimeWarning, match="rebuild it with"):
        bt = HftBacktest(tape, asset)
    assert not bt.native
    assert "speaks protocol None" in (bt.native_reason or "")
    with pytest.raises(ValueError, match="speaks protocol None"):
        HftBacktest(tape, asset, native=True)
    assert HftBacktest(tape, asset, native=False).native_reason == "native=False"
    monkeypatch.setitem(sys.modules, "vietquant_core", None)
    assert "is not installed" in (HftBacktest(tape, asset).native_reason or "")


def test_unknown_backend_rejected() -> None:
    with pytest.raises(ValueError, match="backend"):
        nat.resolve_backend("gpu")


BACKENDS = ["python", pytest.param("native", marks=[pytest.mark.native, _needs_core])]


@pytest.mark.parametrize("backend", BACKENDS)
def test_price_or_quantity_above_2_40_is_refused(backend: str) -> None:
    book = nat.make_book(backend)
    big = 2**40
    assert book.submit(1, True, 10, big)[:2] == (nat.ACCEPTED, "")
    assert book.submit(2, True, 10, big)[:2] == (nat.ACCEPTED, "")
    assert book.submit(3, False, big, 1)[:2] == (nat.ACCEPTED, "")
    assert book.depth(1) == ([(10, 2_199_023_255_552, 2)], [(big, 1, 1)])
    for price, quantity in ((10, big + 1), (10, 2**62), (big + 1, 1), (None, 2**62)):
        with pytest.raises(ValueError, match="must be at most 2\\^40"):
            book.submit(9, True, price, quantity)
        with pytest.raises(ValueError, match="must be at most 2\\^40"):
            book.apply_batch([nat.submit_op(9, True, price, quantity)])
    with pytest.raises(ValueError, match="quantity must be at most 2\\^40 lots"):
        book.modify(1, big + 1)
    with pytest.raises(ValueError, match="quantity must be at most 2\\^40 lots"):
        book.apply_batch([nat.modify_op(1, 2**62)])
    with pytest.raises(ValueError, match="price must be at most 2\\^40 ticks"):
        nat.uncross([(1, 5, big + 1)], [(2, 5, 99)], 100, backend=backend)
    assert book.depth(1) == ([(10, 2_199_023_255_552, 2)], [(big, 1, 1)])
    assert len(book) == 3


@needs_native
def test_a_panic_in_the_core_raises_instead_of_aborting() -> None:
    # the binding divides by the record interval; the public HftBacktest refuses 0 before this
    code = (
        "from vietquant import _native as nat\n"
        "try:\n"
        "    nat.load().HftCore([], 0, 0, 1.0, False, False, 0, 0, 0)\n"
        "except BaseException as exc:\n"
        "    print(type(exc).__name__)\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60)
    assert (out.returncode, out.stdout.strip()) == (0, "PanicException")


# ---- python adapter (no native needed) -------------------------------------------------------


def test_python_book_basic_flow() -> None:
    book = nat.PythonBook()
    trades, codes = book.apply_batch(
        [
            nat.submit_op(1, False, 101, 5),
            nat.submit_op(2, True, 101, 8),
            nat.cancel_op(2),
            nat.cancel_op(99),
        ]
    )
    assert trades == [(2, 1, 101, 5, True)]
    assert [nat.decode(c) for c in codes] == [
        ("accepted", ""),
        ("partially_filled", ""),
        ("cancelled", ""),
        ("rejected", "unknown order"),
    ]
    assert book.depth(3) == ([], [])
    assert len(book) == 0


def test_python_uncross_helper() -> None:
    bids, asks = [(1, 10, 101), (2, 5, None)], [(3, 8, 100)]
    price, volume, fills, imbalance, reference = nat.uncross(
        bids, asks, 100, tick=1, backend="python"
    )
    assert (price, volume, imbalance, reference) == (100, 8, 7, 100)
    assert fills == [(2, 3, 100, 5), (1, 3, 100, 3)]


@pytest.mark.parametrize("backend", ["auto", "python", "native"])
def test_the_vnx_rule_runs_in_python_whatever_the_backend(backend: str) -> None:
    bids = [(1, 1000, 9_900), (2, 200, 10_100), (3, 700, 9_800), (4, 500, 10_400)]
    price, volume, fills, _, _ = nat.uncross(
        bids, [(5, 400, 9_600)], 10_000, tick=50, backend=backend, price_rule="vnx"
    )
    assert (price, volume, fills) == (10_400, 400, [(4, 5, 10_400, 400)])


# ---- randomized streams ---------------------------------------------------------------------


def random_ops(seed: int, n: int, mid: int = 1000, spread: int = 25) -> list[tuple]:
    rng = random.Random(seed)
    ops: list[tuple] = []
    live: list[int] = []
    next_id = 1
    for _ in range(n):
        r = rng.random()
        if r < 0.20 and live:
            oid = live.pop(rng.randrange(len(live)))
            ops.append(nat.cancel_op(oid))
        elif r < 0.25 and live:
            oid = live[rng.randrange(len(live))]
            ops.append(nat.modify_op(oid, rng.randint(-1, 60)))
        elif r < 0.26:
            ops.append(nat.cancel_op(10**9 + rng.randrange(100)))  # unknown id
        else:
            if rng.random() < 0.01 and live:
                oid = rng.choice(live)  # duplicate id
            else:
                oid = next_id
                next_id += 1
            buy = rng.random() < 0.5
            kind = rng.random()
            price: int | None
            if kind < 0.07:
                price = None  # market
            elif kind < 0.075:
                price = rng.choice([0, -3])
            else:
                price = mid + rng.randint(-spread, spread)
            qty = rng.randint(1, 50) if rng.random() > 0.01 else rng.choice([0, -5])
            tif = rng.choices([nat.GTC, nat.DAY, nat.IOC, nat.FOK], [60, 10, 15, 15])[0]
            post_only = rng.random() < 0.06
            ops.append(nat.submit_op(oid, buy, price, qty, tif, post_only))
            live.append(oid)
    return ops


@needs_native
@pytest.mark.parametrize("seed", [1, 2, 3, 4])
def test_stream_parity_100k(seed: int) -> None:
    ops = random_ops(seed, 100_000)
    py = nat.run_ops(ops, "python", levels=10**6)
    rs = nat.run_ops(ops, "native", levels=10**6)
    assert rs.trades == py.trades
    assert rs.codes == py.codes
    assert rs.bids == py.bids
    assert rs.asks == py.asks
    assert rs.size == py.size
    assert py.trades  # the stream really trades
    seen = {nat.decode(c) for c in py.codes}
    for expected in (
        ("rejected", "duplicate order id"),
        ("rejected", "quantity must be positive"),
        ("rejected", "price must be positive"),
        ("rejected", "post-only order would cross"),
        ("rejected", "no liquidity for market order"),
        ("cancelled", "fill-or-kill not fully fillable"),
        ("cancelled", "unfilled remainder cancelled"),
        ("accepted", "increased: priority lost"),
        ("accepted", "reduced"),
    ):
        assert expected in seen


@needs_native
def test_per_call_matches_batch_and_order_state() -> None:
    ops = random_ops(11, 5_000, spread=8)
    py, rs, batch = nat.PythonBook(), nat.make_book("native"), nat.make_book("native")
    for op in ops:
        if op[0] == nat.SUBMIT:
            assert py.submit(*op[1:]) == rs.submit(*op[1:])
        elif op[0] == nat.CANCEL:
            assert py.cancel(op[1]) == rs.cancel(op[1])
        else:
            assert py.modify(op[1], op[2]) == rs.modify(op[1], op[2])
        assert py.best_bid() == rs.best_bid()
        assert py.best_ask() == rs.best_ask()
    assert py.depth(20) == rs.depth(20)
    batch.apply_batch(ops)
    assert batch.depth(20) == rs.depth(20)
    for oid in range(1, 400):
        assert py.order(oid) == rs.order(oid)
    assert len(py) == len(rs)


@needs_native
def test_reason_table_matches_python_book() -> None:
    assert tuple(nat.load().REASONS) == nat.reasons()


@needs_native
def test_edge_cases() -> None:
    for book in (nat.PythonBook(), nat.make_book("native")):
        assert book.best_bid() is None and book.best_ask() is None
        assert book.depth(5) == ([], [])
        assert len(book) == 0
        assert book.cancel(42) is False  # unknown id
        assert book.modify(42, 5) == (False, "unknown order")
        assert book.submit(1, True, 100, 0)[:2] == (nat.REJECTED, "quantity must be positive")
        assert book.submit(1, True, 100, -3)[:2] == (nat.REJECTED, "quantity must be positive")
        assert book.submit(1, True, 0, 5)[:2] == (nat.REJECTED, "price must be positive")
        assert book.submit(1, True, None, 5)[:2] == (nat.REJECTED, "no liquidity for market order")
        assert book.submit(1, True, 100, 5)[:2] == (nat.ACCEPTED, "")
        assert book.submit(1, False, 100, 5)[:2] == (nat.REJECTED, "duplicate order id")
        assert book.modify(1, 0) == (False, "quantity must be positive")
        # self-cross: there is no self-trade prevention, so the orders simply trade
        assert book.submit(2, False, 100, 3) == (nat.FILLED, "", [(1, 100, 3, 3, 2)], 3)
        assert book.order(1) == (True, 100, 2, 3)
        assert book.submit(4, False, 100, 1, nat.GTC, True)[:2] == (
            nat.REJECTED,
            "post-only order would cross",
        )
        assert book.submit(5, False, None, 1, nat.GTC, True)[:2] == (
            nat.REJECTED,
            "post-only requires a resting limit order",
        )
        assert book.submit(6, True, 100, 1, nat.IOC, True)[:2] == (
            nat.REJECTED,
            "post-only requires a resting limit order",
        )
        assert book.cancel(1) is True
        assert book.cancel(1) is False
        with pytest.raises(ValueError):
            book.depth(0)


# ---- phases, band, auction through the book -------------------------------------------------


def phased_script(seed: int) -> list[tuple]:
    rng = random.Random(seed)
    script: list[tuple] = [("phase", nat.OPENING_AUCTION), ("band", 950, 1050)]
    oid = 1
    for cycle in range(6):
        for _ in range(rng.randint(5, 60)):
            price = None if rng.random() < 0.15 else rng.randint(940, 1060)
            tif = rng.choice([nat.GTC, nat.GTC, nat.DAY, nat.IOC])
            qty = rng.randint(1, 40)
            op = nat.submit_op(oid, rng.random() < 0.5, price, qty, tif, rng.random() < 0.05)
            script.append(("op", op))
            oid += 1
            if rng.random() < 0.1:
                script.append(("op", nat.cancel_op(rng.randint(1, oid))))
            if rng.random() < 0.1:
                script.append(("op", nat.modify_op(rng.randint(1, oid), rng.randint(1, 30))))
        script.append(("indicative", rng.randint(960, 1040), rng.random() < 0.5))
        script.append(("phase", nat.CONTINUOUS))  # refused while crossed or holding ATO/ATC
        script.append(("uncross", rng.randint(960, 1040), rng.random() < 0.5))
        script.append(("phase", nat.CONTINUOUS))
        for _ in range(rng.randint(10, 80)):
            price = None if rng.random() < 0.1 else rng.randint(930, 1070)
            tif = rng.choice([nat.GTC, nat.IOC, nat.FOK])
            script.append(
                ("op", nat.submit_op(oid, rng.random() < 0.5, price, rng.randint(1, 40), tif))
            )
            oid += 1
        script.append(("phase", nat.BREAK))
        script.append(("op", nat.submit_op(oid, True, 1000, 1)))
        oid += 1
        script.append(("phase", nat.CLOSING_AUCTION if cycle % 2 else nat.OPENING_AUCTION))
    return script


def run_script(book: Any, script: list[tuple]) -> list:
    log: list = []
    for step in script:
        kind = step[0]
        try:
            if kind == "op":
                log.append(book.apply_batch([step[1]]))
            elif kind == "phase":
                book.set_phase(step[1])
                log.append(("phase", book.phase))
            elif kind == "band":
                book.set_price_band(step[1], step[2])
            elif kind == "indicative":
                log.append(book.indicative(step[1], step[2]))
            else:
                log.append(book.uncross(step[1], step[2]))
        except ValueError as exc:
            log.append(("error", str(exc)))
        log.append((book.depth(50), len(book), book.is_crossed()))
    return log


@needs_native
@pytest.mark.parametrize("seed", range(20))
def test_phase_and_auction_parity(seed: int) -> None:
    script = phased_script(seed)
    py = run_script(nat.PythonBook(), script)
    rs = run_script(nat.make_book("native"), script)
    assert rs == py
    assert any(e[0] == "error" for e in py)
    assert any(len(e) == 5 and e[2] for e in py)  # at least one auction traded


@needs_native
def test_band_rejects_and_invalid_phase() -> None:
    for book in (nat.PythonBook(), nat.make_book("native")):
        book.set_price_band(90, 110)
        assert book.submit(1, True, 111, 1)[:2] == (nat.REJECTED, BAND)
        assert book.submit(1, True, 89, 1)[:2] == (nat.REJECTED, BAND)
        assert book.submit(1, True, 100, 1)[:2] == (nat.ACCEPTED, "")
        with pytest.raises(ValueError):
            book.set_price_band(0, 5)
        with pytest.raises(ValueError):
            book.set_price_band(10, 5)
        with pytest.raises(ValueError):
            book.uncross(100)  # not an auction phase
        book.set_phase(nat.CLOSED)
        assert book.submit(2, True, 100, 1)[:2] == (
            nat.REJECTED,
            "order entry is closed in this phase",
        )


# ---- call auction parity --------------------------------------------------------------------


def random_auction(rng: random.Random) -> dict:
    base = rng.choice([10, 100, 1000])
    span = rng.choice([2, 5, 20])
    market_only = rng.random() < 0.15

    def side(n: int, first_id: int) -> list[tuple]:
        orders = []
        for i in range(n):
            if market_only or rng.random() < 0.15:
                price = None
            else:
                price = max(1, base + rng.randint(-span, span))
            orders.append((first_id + i, rng.randint(1, 30), price))
        return orders

    case: dict = {
        "bids": side(rng.choice([0, 1, 2, 5, 20, 40]), 1),
        "asks": side(rng.choice([0, 1, 2, 5, 20, 40]), 10_000),
        "reference": max(1, base + rng.randint(-span - 2, span + 2)),
        "tick": rng.choice([None, 1, 1, 2]),
    }
    if rng.random() < 0.4:
        case["floor"] = base - span + rng.randint(0, 3)
        case["ceiling"] = base + span - rng.randint(0, 3)
    case["market_only_shift"] = case["tick"] is not None and rng.random() < 0.5
    return case


def attempt(case: dict, backend: str) -> Any:
    try:
        return nat.uncross(**case, backend=backend)
    except ValueError as exc:
        return ("error", str(exc))


@needs_native
def test_uncross_parity_1000_books() -> None:
    rng = random.Random(2024)
    crossed = 0
    for _ in range(1000):
        case = random_auction(rng)
        py, rs = attempt(case, "python"), attempt(case, "native")
        assert rs == py, case
        crossed += py[0] is not None and py[0] != "error"
    assert crossed > 300


@needs_native
def test_uncross_input_errors_match_python() -> None:
    bids, asks = [(1, 5, 100)], [(2, 5, 99)]
    cases: list[dict] = [
        {"bids": [(1, 0, 100)], "asks": asks, "reference": 100},
        {"bids": [(1, -2, 100)], "asks": asks, "reference": 100},
        {"bids": [(1, 5, 0)], "asks": asks, "reference": 100},
        {"bids": bids, "asks": asks, "reference": 0},
        {"bids": bids, "asks": asks, "reference": 100, "tick": 0},
        {"bids": bids, "asks": asks, "reference": 100, "floor": 5, "ceiling": 4},
        {"bids": bids, "asks": asks, "reference": 100, "market_only_shift": True},
    ]
    for case in cases:
        py, rs = attempt(case, "python"), attempt(case, "native")
        assert py[0] == "error"
        assert rs == py
    assert nat.uncross([], asks, 100, backend="native") == (None, 0, [], 0, 100)
    assert nat.load().indicative(bids, asks, 100, 1) == (100, 5, 0)
