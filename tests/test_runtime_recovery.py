"""The order journal of a broker venue: write-ahead sends, what a crash leaves on disk, torn and
untrusted records, the one-process lock, bounded checkpoints and the operator's offline
resolution.  Temporary files only, no broker."""

from __future__ import annotations

import json
import shutil
from decimal import Decimal

import pytest

from vietquant.adapters.base import OrderRequest
from vietquant.core.domain import Side
from vietquant.runtime.events import FillEvent, OrderEvent, OrderState
from vietquant.runtime.orderjournal import (
    DONE,
    OPEN,
    UNRESOLVED,
    JournalError,
    JournalHold,
    OrderJournal,
    journal_path,
    repair_journal,
    resolve_journal_hold,
    resolve_journal_order,
)

D = Decimal
S = OrderState
HL = "HYPERLIQUID:BTC"


def request(cid: str, *, reduce_only: bool = False, price: str | None = "90") -> OrderRequest:
    return OrderRequest(
        client_order_id=cid,
        instrument=HL,
        side=Side.SELL if reduce_only else Side.BUY,
        quantity=D("0.5"),
        order_type="limit" if price else "market",
        price=None if price is None else D(price),
        time_in_force="gtc" if price else "ioc",
        tags={"reduce_only": "1"} if reduce_only else {},
    )


def report(cid: str, state: S, venue_id: str = "") -> OrderEvent:
    return OrderEvent(
        ts_event=1, ts_init=1, client_order_id=cid, instrument=HL, state=state, side=Side.BUY,
        quantity=D("0.5"), order_type="limit", price=D(90), venue_order_id=venue_id,
    )  # fmt: skip


def execution(cid: str, trade_id: str, quantity: str = "0.2", price: str = "90") -> FillEvent:
    return FillEvent(
        ts_event=2, ts_init=2, client_order_id=cid, instrument=HL, side=Side.BUY,
        price=D(price), quantity=D(quantity), trade_id=trade_id,
    )  # fmt: skip


def test_what_a_crash_leaves_tells_unresolved_sends_from_working_orders(tmp_path):
    path = tmp_path / "orders.jsonl"
    journal = OrderJournal.open(path)
    lost, crashed, flat, working = (
        request("A-1"),
        request("A-2", price=None),
        request("A-3", reduce_only=True),
        request("A-4"),
    )
    for ts, order in enumerate((lost, crashed, flat, working), 1):
        journal.submit(order, ts)
    journal.lost("A-1", "TransportError: timed out")
    journal.lost("A-3", "UnknownOutcome: HTTP 503")
    journal.sent("A-4")
    journal.record(report("A-4", S.ACCEPTED, "V4"))
    journal.record(execution("A-4", "t1", "0.2", "90"))
    journal.record(execution("A-4", "t2", "0.1", "93"))
    journal.record(execution("A-4", "t1", "0.2", "90"))  # the same execution again
    journal.record(report("A-4", S.PARTIALLY_FILLED, "V4"))
    journal.record(report("ELSEWHERE", S.ACCEPTED))  # not a send of this venue
    copy = tmp_path / "after-crash.jsonl"
    shutil.copy(path, copy)  # the process dies here: no final checkpoint
    journal.close()

    back = OrderJournal.load(copy)
    assert [(o.client_order_id, o.status) for o in back.unresolved()] == [
        ("A-1", UNRESOLVED),
        ("A-2", "sending"),  # the answer never came: it may or may not have left
        ("A-3", UNRESOLVED),
    ]
    # the request comes back as it was sent, for read-only queries
    assert [o.request() for o in back.unresolved()] == [lost, crashed, flat]
    entry = back.get("A-4")
    assert entry is not None and entry.status == OPEN
    assert entry.state is S.PARTIALLY_FILLED and entry.venue_order_id == "V4"
    assert entry.filled == D("0.3") and entry.notional == D("0.2") * 90 + D("0.1") * 93
    assert entry.trade_ids == {"t1", "t2"} and "ELSEWHERE" not in back


def test_a_torn_last_line_is_dropped_and_an_untrusted_record_needs_an_offline_repair(tmp_path):
    path = tmp_path / "orders.jsonl"
    journal = OrderJournal.open(path)
    journal.submit(request("B-1"), 1)
    journal.submit(request("B-2"), 2)
    journal.close()
    with path.open("a", encoding="utf-8") as out:
        out.write('{"seq":99,"kind":"submit","cid":"B-3","instr')  # died mid-write
    torn = OrderJournal.load(path)
    assert torn.dropped == 1 and [o.client_order_id for o in torn.orders()] == ["B-1", "B-2"]

    lines = path.read_text(encoding="utf-8").split("\n")[:-1]  # without the torn line
    record = json.loads(lines[1])
    del record["cid"]  # a record whose order cannot be identified
    lines[1] = json.dumps(record)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    with pytest.raises(JournalError, match=r"orders\.jsonl:2:.*client order id.*repair_journal"):
        OrderJournal.load(path)

    quarantine = repair_journal(path)
    assert quarantine is not None
    assert quarantine.read_text(encoding="utf-8").splitlines() == lines[1:2]
    repaired = OrderJournal.load(path)
    assert [o.client_order_id for o in repaired.orders()] == ["B-2"]
    assert repair_journal(path) is None  # nothing left to quarantine


@pytest.mark.parametrize(
    "line",
    [
        '{"seq":2,"kind":"sent","cid":"NEVER-SUBMITTED"}',
        '{"seq":2,"kind":"fill","cid":"C-1","trade_id":"","quantity":"1","price":"9"}',
        '{"seq":1,"kind":"sent","cid":"C-1"}',  # sequence goes backwards
        '{"seq":2,"kind":"order","cid":"C-1","state":"submitted"}',
        '{"seq":2,"kind":"header","version":2}',
        '{"seq":2,"kind":"release","instrument":"HYPERLIQUID:ETH","reason":"x"}',  # not held
        '{"seq":2,"kind":"retired","ranges":{"VQ":[[3,2]]},"ids":[]}',
        '{"seq":2,"kind":"retired","ranges":{"VQ":[[1,4],[3,9]]},"ids":[]}',  # overlapping
        '{"seq":2,"kind":"sent","cid":"C-1","venue_order_id":77}',  # an id is text
        '{"seq":2,"kind":"amended","cid":"C-1"}',  # a kind this reader does not know
        "not json",
    ],
)
def test_records_that_cannot_be_trusted_stop_the_load(tmp_path, line):
    path = tmp_path / "orders.jsonl"
    submit = '{"seq":1,"kind":"submit","cid":"C-1","instrument":"HYPERLIQUID:BTC","side":"buy",'
    submit += '"quantity":"1","order_type":"limit","price":"9","tif":"gtc","reduce_only":false,'
    submit += '"ts":1}'
    path.write_text(submit + "\n" + line + "\n", encoding="utf-8")
    with pytest.raises(JournalError, match=":2:"):
        OrderJournal.load(path)
    path.write_text(submit + "\n", encoding="utf-8")
    assert [o.client_order_id for o in OrderJournal.load(path).unresolved()] == ["C-1"]


def test_a_venue_order_id_only_the_placement_reply_named_survives_a_crash(tmp_path):
    path = tmp_path / "orders.jsonl"
    journal = OrderJournal.open(path)
    for ts, cid in enumerate(("R-1", "R-2", "R-3"), 1):
        journal.submit(request(cid), ts)
    journal.sent("R-1")  # the broker took it ...
    journal.sent("R-1", "77")  # ... and its reply named the venue's order: no stream report yet
    journal.sent("R-2", "88")  # the reply was handled before the send was marked taken
    journal.sent("R-2")
    journal.sent("R-3")
    journal.record(report("R-3", S.CANCELED, "99"))
    journal.sent("R-3", "99-other")  # a finished order keeps the id the venue reported
    crashed = tmp_path / "crashed.jsonl"
    shutil.copy(path, crashed)  # the process dies here: no final checkpoint
    journal.close()

    for back in (OrderJournal.load(crashed), OrderJournal.load(path)):  # log and checkpoint
        named = [(o.client_order_id, o.status, o.venue_order_id) for o in back.orders()]
        assert named == [("R-1", OPEN, "77"), ("R-2", OPEN, "88"), ("R-3", DONE, "99")]


def test_one_process_holds_a_journal_and_it_must_not_change_under_it(tmp_path):
    pytest.importorskip("fcntl")
    path = tmp_path / "orders.jsonl"
    stale = OrderJournal.load(path)  # a node built before another one ran
    holder = OrderJournal.open(path)
    with pytest.raises(JournalError, match="in use by another process"):
        OrderJournal.open(path)
    with pytest.raises(JournalError, match="in use"):
        resolve_journal_order(path, "D-1", "rejected", "checked")
    holder.submit(request("D-1"), 1)
    assert [o.client_order_id for o in OrderJournal.load(path).orders()] == ["D-1"]  # read-only
    holder.close()
    with pytest.raises(JournalError, match="changed after it was read"):
        stale.start()
    assert stale.closed
    again = OrderJournal.open(path)  # the lock was released
    again.close()


def test_checkpoints_keep_unresolved_and_open_orders_and_bound_the_rest(tmp_path):
    path = tmp_path / "orders.jsonl"
    journal = OrderJournal.open(path, keep_finished=3, checkpoint_every=8)
    journal.submit(request("E-0"), 0)
    journal.lost("E-0", "timed out")
    journal.submit(request("E-1"), 1)
    journal.sent("E-1")
    longest = 0
    finished = [f"E-{n}" for n in range(2, 42)]
    for n, cid in enumerate(finished, 2):
        journal.submit(request(cid), n)
        journal.sent(cid)
        journal.record(report(cid, S.CANCELED))
        longest = max(longest, len(path.read_text(encoding="utf-8").splitlines()))
    assert len(journal) == 2 + 3
    assert longest <= 2 + len(journal) + 1 + 8  # header, retired ids, orders, submit, tail
    journal.close()
    back = OrderJournal.load(path)
    assert all(back.is_retired(cid) for cid in finished[:-3])
    assert not any(back.is_retired(cid) for cid in finished[-3:])
    assert [(o.client_order_id, o.status) for o in back.orders()] == [
        ("E-0", UNRESOLVED),
        ("E-1", OPEN),
        *((cid, DONE) for cid in finished[-3:]),
    ]


def test_the_write_ahead_record_refuses_a_second_send_and_an_untrusted_request(tmp_path):
    journal = OrderJournal.open(tmp_path / "orders.jsonl")
    journal.submit(request("F-1"), 1)
    with pytest.raises(JournalError, match="never sent twice"):
        journal.submit(request("F-1"), 2)
    zero = OrderRequest("F-2", HL, Side.BUY, D(0), "limit", D(90), "gtc")
    with pytest.raises(JournalError, match="cannot be journaled"):
        journal.submit(zero, 3)
    journal.close()
    with pytest.raises(JournalError, match="closed"):
        journal.submit(request("F-3"), 4)
    assert [o.client_order_id for o in OrderJournal.load(tmp_path / "orders.jsonl").orders()] == [
        "F-1"
    ]


def test_an_operator_closes_an_unresolved_send_offline(tmp_path):
    path = tmp_path / "orders.jsonl"
    journal = OrderJournal.open(path)
    journal.submit(request("G-1"), 1)
    journal.lost("G-1", "timed out")
    journal.submit(request("G-2"), 2)
    journal.sent("G-2")
    journal.record(report("G-2", S.FILLED))
    journal.close()
    for cid, state, note, problem in (
        ("NOPE", "rejected", "checked", "not an unresolved or open order"),
        ("G-2", "canceled", "checked", "not an unresolved or open order"),  # finished
        ("G-1", "filled", "checked", "resolve as one of"),
        ("G-1", "rejected", "  ", "what the broker's records show"),
    ):
        with pytest.raises(JournalError, match=problem):
            resolve_journal_order(path, cid, state, note)
    entry = resolve_journal_order(path, "G-1", "rejected", "not in the broker's order history")
    assert entry.state is S.REJECTED and entry.status == DONE
    back = OrderJournal.load(path)
    assert back.unresolved() == []
    closed = back.get("G-1")
    assert closed is not None and closed.reason == "operator: not in the broker's order history"


def test_a_hold_outlives_a_crash_and_checkpoints_until_it_is_resolved(tmp_path):
    path = tmp_path / "orders.jsonl"
    held = JournalHold(HL, "execution report without a trade id", "H-1", 5)
    journal = OrderJournal.open(path, checkpoint_every=3)
    journal.hold(HL, held.reason, "H-1", 5)
    crashed = tmp_path / "crashed.jsonl"
    shutil.copy(path, crashed)  # what a crash right after the hold leaves on disk
    for n in range(2, 9):  # several checkpoints rewrite the file meanwhile
        journal.submit(request(f"H-{n}"), n)
    journal.release("HYPERLIQUID:ETH", "never held: nothing to write")
    journal.close()
    assert OrderJournal.load(crashed).holds() == {HL: held}
    assert OrderJournal.load(path).holds() == {HL: held}

    for instrument, note, problem in (
        ("HYPERLIQUID:ETH", "checked", "not on hold"),
        (HL, "   ", "what the broker's records show"),
    ):
        with pytest.raises(JournalError, match=problem):
            resolve_journal_hold(path, instrument, note)
    assert resolve_journal_hold(path, HL, "broker statement: flat since H-1") == held
    assert OrderJournal.load(path).holds() == {}
    with pytest.raises(JournalError, match="not on hold"):
        resolve_journal_hold(path, HL, "again")

    journal = OrderJournal.open(path)  # a release by broker snapshots is durable as well
    journal.hold(HL, "the venue reported an order whose send it refused", "H-9", 9)
    journal.release(HL, "two broker snapshots agree with the ledger")
    shutil.copy(path, crashed)
    journal.close()
    assert OrderJournal.load(crashed).holds() == {} and OrderJournal.load(path).holds() == {}


def test_a_trimmed_client_order_id_is_never_journaled_again(tmp_path):
    path = tmp_path / "orders.jsonl"
    journal = OrderJournal.open(path, keep_finished=2)
    ids = [f"VQX-{n:08d}" for n in range(1, 7)]
    journal.submit(request(ids[0]), 0)
    journal.sent(ids[0])  # a low counter that keeps working while later ids finish
    for n, cid in enumerate([*ids[1:], "MY-A", "MY-B", "MY-C"], 1):
        journal.submit(request(cid), n)
        journal.sent(cid)
        journal.record(report(cid, S.CANCELED))
    crashed = tmp_path / "crashed.jsonl"
    shutil.copy(path, crashed)  # the raw log, no checkpoint since the start

    for back in (journal, OrderJournal.load(crashed, keep_finished=2)):
        assert back.id_marks == {"VQX": 6}
        assert [o.client_order_id for o in back.orders()] == [ids[0], "MY-B", "MY-C"]
        assert back.is_retired(ids[3]) and back.is_retired("MY-A")
        assert not back.is_retired(ids[0]) and not back.is_retired("VQX-00000007")
    for cid in (ids[1], ids[5], "MY-A", "MY-C", ids[0]):
        with pytest.raises(JournalError, match="never sent twice"):
            journal.submit(request(cid), 99)
    journal.close()

    again = OrderJournal.open(path)  # the checkpoint keeps the retired ids, not the orders
    assert again.id_marks == {"VQX": 6} and again.get(ids[0]).status == OPEN
    with pytest.raises(JournalError, match="never sent twice"):
        again.submit(request(ids[4]), 100)
    with pytest.raises(JournalError, match="never sent twice"):
        again.submit(request("MY-A"), 101)
    again.submit(request("VQX-00000007"), 102)
    assert again.id_marks == {"VQX": 7}  # kept ids count as well
    again.close()
    assert len(path.read_text(encoding="utf-8").splitlines()) == 1 + 1 + 4  # header, retired


def test_the_journal_sits_next_to_the_kill_switch_state_file(tmp_path):
    state = tmp_path / "vietquant-killswitch-maker.json"
    assert journal_path(state, "hyperliquid") == (
        tmp_path / "vietquant-killswitch-maker.orders.hyperliquid.jsonl"
    )
    assert journal_path(state, "a/b c").name == "vietquant-killswitch-maker.orders.a_b_c.jsonl"
    # two brokers of one provider in one node: the venue codes tell their journals apart
    assert journal_path(state, "hyperliquid", {"HYPERLIQUID", "HL2"}).name == (
        "vietquant-killswitch-maker.orders.hyperliquid.HL2+HYPERLIQUID.jsonl"
    )
