"""The chat bot: config, text, monitor, sessions on a scripted feed, the command core, and the
Telegram transport against a loopback fake of the Bot API.  All offline."""

from __future__ import annotations

import asyncio
import json
import math
import os
import re
import subprocess
import sys
import time
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from fake_telegram import TOKEN, FakeTelegram

from vietquant.adapters.base import ProviderInfo
from vietquant.bot.config import BotConfig, BotConfigError
from vietquant.bot.core import Bot, BotLockError, lock_state_dir
from vietquant.bot.monitor import SessionMonitor, quantiles, welch
from vietquant.bot.sessions import ABTest, SessionError, SessionManager
from vietquant.bot.telegram import TelegramApi, TelegramError, TelegramTransport, redact
from vietquant.bot.text import esc, pre, split, t, table
from vietquant.core.domain import Side
from vietquant.markets.crypto import perpetual_for
from vietquant.runtime.events import FillEvent, OrderEvent, OrderState, QuoteTick

D = Decimal
HL, BN = "HYPERLIQUID:BTC", "BINANCE_USDM:BTCUSDT"
ROOT = Path(__file__).resolve().parents[1]


# -- config ---------------------------------------------------------------------------------------


def node_config(**overrides: Any) -> dict[str, Any]:
    config = {
        "mode": "paper",
        "account": {"currency": "USD", "initial_cash": "20000"},
        "feeds": [{"provider": "fake", "symbols": ["BTC"], "channels": ["quotes"]}],
        "venue": {"type": "paper"},
        "strategies": [
            {
                "id": "xv-btc",
                "name": "cross_venue_maker",
                "instruments": [HL, BN],
                "params": {
                    "instrument": HL,
                    "reference": BN,
                    "half_spread_bps": "2",
                    "quote_size": "0.01",
                    "max_position": "0.05",
                    "requote_ticks": 1,
                    "warmup_s": 0,
                    "basis_halflife_s": 3600,
                },
            }
        ],
        "risk": {"max_position_by_instrument": {HL: "0.1"}},
    }
    config.update(overrides)
    return config


def bot_config(tmp_path: Path, **overrides: Any) -> BotConfig:
    (tmp_path / "node.json").write_text(json.dumps(node_config()))
    data: dict[str, Any] = {
        "users": {"42": "admin", "7": "viewer", "8": "trader"},
        "state_dir": str(tmp_path / "state"),
        "lang": "en",
        "sessions": {
            "t": {
                "config": "node.json",
                "tunable": {"half_spread_bps": [1, 10], "xv-btc.max_position": [0.01, 0.1]},
            }
        },
        "reports": {"every_min": 0},
    }
    data.update(overrides)
    return BotConfig.from_dict(data, base_dir=tmp_path)


def test_example_config_loads_and_resolves_its_session() -> None:
    config = BotConfig.load(ROOT / "examples/bot/telegram.json")
    spec = config.sessions["xv"]
    assert spec.mode == "paper"
    assert spec.instruments == [
        "HYPERLIQUID:BTC",
        "BINANCE_USDM:BTCUSDT",
        "HYPERLIQUID:ETH",
        "BINANCE_USDM:ETHUSDT",
    ]
    assert spec.tunable["half_spread_bps"] == (D(1), D(10))
    assert config.alert_chats == (123456789,)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"users": {"42": "boss"}}, "role must be one of"),
        ({"users": {}}, "users is empty"),
        ({"surprise": 1}, "surprise"),
        ({"lang": "fr"}, "lang must be one of"),
        ({"timezone": "Mars/Olympus_Mons"}, "timezone"),
        ({"timezone": "../../etc/passwd"}, "timezone"),
        ({"alerts": {"fills": "loud"}}, "alerts.fills"),
        ({"telegram": {"token_env": "not a name"}}, "token_env"),
        ({"sessions": {"t": {"config": "node.json", "tunable": {"x": [5, 1]}}}}, "tunable.x"),
        ({"sessions": {"bad name": {"config": "node.json"}}}, "session name"),
        # 20 letters, but "a:resume:" + name is 69 bytes of button data, over the 64 bytes
        # Telegram allows
        (
            {"sessions": {"日経平均先物マーケットメイク戦略テスト用": {"config": "node.json"}}},
            "48 bytes",
        ),
        ({"sessions": {"t": {"config": "missing.json"}}}, "cannot read"),
    ],
)
def test_config_rejects_mistakes(tmp_path: Path, change: dict, message: str) -> None:
    with pytest.raises(BotConfigError, match=message):
        bot_config(tmp_path, **change)


def test_config_takes_a_short_name_in_any_alphabet(tmp_path: Path) -> None:
    names = ["phiên-1", "日経平均先物マーケット戦略"]  # 8 and 39 bytes
    config = bot_config(tmp_path, sessions={name: {"config": "node.json"} for name in names})
    assert list(config.sessions) == names


def test_config_refuses_backtest_sessions(tmp_path: Path) -> None:
    (tmp_path / "bt.json").write_text(json.dumps({"mode": "backtest"}))
    with pytest.raises(BotConfigError, match="backtest"):
        bot_config(tmp_path, sessions={"b": {"config": "bt.json"}})


def test_setup_mode_accepts_no_users(tmp_path: Path) -> None:
    (tmp_path / "node.json").write_text(json.dumps(node_config()))
    config = BotConfig.from_dict({"users": {}}, base_dir=tmp_path, setup=True)
    assert config.users == {}


# -- text -----------------------------------------------------------------------------------------


def test_split_keeps_pre_blocks_balanced_and_pieces_short() -> None:
    rows = [[f"row{i}", i * 1.5] for i in range(600)]
    text = "<b>head</b>\n" + pre(table(rows, ["name", "value"])) + "\ntail"
    pieces = split(text, limit=1000)
    assert len(pieces) > 5
    for piece in pieces:
        assert len(piece) <= 1000
        assert piece.count("<pre>") == piece.count("</pre>")
    joined = "".join(p.replace("<pre>", "").replace("</pre>", "") for p in pieces)
    assert joined.replace("\n", "") == text.replace("<pre>", "").replace("</pre>", "").replace(
        "\n", ""
    )


def _balanced(piece: str) -> bool:
    """Every tag of ``piece`` is whole and closed in order (what Telegram's HTML parser needs)."""
    if re.search(r"<[^>]*$", piece):
        return False
    stack: list[str] = []
    for closing, name in re.findall(r"<(/?)([a-z]+)[^>]*>", piece):
        if not closing:
            stack.append(name)
        elif not stack or stack.pop() != name:
            return False
    return not stack


def test_split_never_cuts_a_tag_of_a_long_line() -> None:
    """A research job's output is one <pre> block; a line longer than a message is cut hard,
    and the cut must not fall inside the closing </pre> wherever the line ends."""
    for length in range(3900, 8000):
        text = t("en", "job_done", job=1, what="ask", seconds=3) + "\n" + pre(esc("x" * length))
        for piece in split(text):
            assert len(piece) <= 4000 and _balanced(piece), (length, piece[-12:])


def test_table_right_aligns_numbers() -> None:
    out = table([["a", "1.5"], ["bbb", "−22.25"]], ["k", "v"]).splitlines()
    assert out[2].endswith("   1.5") and out[3].endswith("−22.25")


# -- monitor --------------------------------------------------------------------------------------


class FakeRuntime:
    def __init__(self) -> None:
        self.mids: dict[str, Decimal] = {}
        self.now = 1_000 * 10**9
        self.subs: list[tuple[Any, Any]] = []
        self.bus = SimpleNamespace(subscribe=lambda types, fn, priority=0: self.subs.append(fn))
        self.cache = SimpleNamespace(mid=lambda i: self.mids.get(i))
        self.clock = self
        self.accounting = SimpleNamespace(
            equity=D(1000), realized_pnl=D(0), unrealized_pnl=D(0), positions=lambda: []
        )
        self.risk = SimpleNamespace(killed=False, kill_reason="")

    @property
    def now_ns(self) -> int:
        return self.now


def fill(rt: FakeRuntime, side: Side, price: str, ts: int, qty: str = "1") -> FillEvent:
    return FillEvent(
        ts_event=ts,
        ts_init=ts,
        client_order_id=f"c{ts}",
        instrument=HL,
        side=side,
        price=D(price),
        quantity=D(qty),
        fee=D("0.01"),
        liquidity="maker",
    )


def test_markouts_measure_the_mid_at_each_horizon_even_with_interleaved_fills() -> None:
    rt = FakeRuntime()
    mon = SessionMonitor(rt)  # type: ignore[arg-type]
    s = 10**9
    t0 = rt.now
    rt.mids[HL] = D(101)
    mon._on_fill(fill(rt, Side.BUY, "100", t0))  # bought 1 bp... mid 101 = +100 bps capture
    rt.mids[HL] = D(102)
    mon._on_fill(fill(rt, Side.SELL, "103", t0 + s // 2))  # sold above mid: +97.1 bps capture
    rt.mids[HL] = D(100)
    mon.tick(t0 + s)  # first fill's 1 s markout: mid 100 vs bought 100 = 0
    rt.mids[HL] = D(99)
    mon.tick(t0 + s + s // 2)  # second fill's 1 s markout: sold 103, mid 99 = +388 bps
    row = mon.fill_table()[0]
    assert row["fills"] == 2 and row["maker_share"] == 1.0
    assert row["capture_bps"] == pytest.approx((100 + (103 - 102) / 103 * 1e4) / 2)
    assert row["markout_1s"] == pytest.approx((0 + (103 - 99) / 103 * 1e4) / 2)
    assert row["markout_1s_n"] == 2 and row["markout_10s_n"] == 0
    mon.tick(t0 + 11 * s)
    assert mon.fill_table()[0]["markout_10s_n"] == 2


def test_latency_counts_feed_delay_and_order_acks() -> None:
    rt = FakeRuntime()
    mon = SessionMonitor(rt)  # type: ignore[arg-type]
    t = rt.now
    for i in range(10):
        mon._on_market(
            QuoteTick(
                ts_event=t + i * 10**6,
                ts_init=t + i * 10**6 + (i + 1) * 10**6,
                instrument=HL,
                bid=D(1),
                bid_size=D(1),
                ask=D(2),
                ask_size=D(1),
            )
        )
    order = {
        "client_order_id": "a",
        "instrument": HL,
        "side": Side.BUY,
        "quantity": D(1),
        "order_type": "limit",
    }
    mon._on_order(OrderEvent(ts_event=t, ts_init=t, state=OrderState.SUBMITTED, **order))
    mon._on_order(
        OrderEvent(ts_event=t, ts_init=t + 250 * 10**6, state=OrderState.ACCEPTED, **order)
    )
    lat = mon.latency()
    assert lat["feeds"]["HYPERLIQUID"]["p50"] == pytest.approx(5.0)
    assert lat["feeds"]["HYPERLIQUID"]["max"] == pytest.approx(10.0)
    assert lat["ack"]["p50"] == pytest.approx(250.0)


def test_alerts_fire_once_per_cooldown() -> None:
    from vietquant.bot.config import AlertConfig

    rt = FakeRuntime()
    mon = SessionMonitor(rt)  # type: ignore[arg-type]
    cfg = AlertConfig(drawdown_usd=50, cooldown_s=60, silence_s=None)
    mon.tick()
    rt.accounting.equity = D(940)
    assert [a.kind for a in mon.alerts(cfg)] == ["drawdown"]
    assert mon.alerts(cfg) == []
    rt.now += 61 * 10**9
    assert [a.kind for a in mon.alerts(cfg)] == ["drawdown"]
    rt.risk.killed, rt.risk.kill_reason = True, "boom"
    kinds = [(a.kind, a.urgent) for a in mon.alerts(cfg)]
    assert ("kill", True) in kinds
    assert all(a.kind != "kill" for a in mon.alerts(cfg))


def test_lead_waits_for_enough_samples_then_finds_the_lag() -> None:
    rt = FakeRuntime()
    mon = SessionMonitor(rt, pairs=[(HL, BN)])  # type: ignore[arg-type]
    import random

    rng = random.Random(3)
    ref = [100.0]
    for _ in range(400):
        ref.append(ref[-1] * (1 + rng.gauss(0, 1e-4)))
    for i in range(len(ref)):
        rt.mids[BN] = D(str(ref[i]))
        rt.mids[HL] = D(str(ref[max(0, i - 2)]))  # follows two steps (500 ms) later
        mon.tick(rt.now + i)
        if i == 100:
            assert mon.lead()[f"{HL} vs {BN}"] == []
    rows = dict(mon.lead()[f"{HL} vs {BN}"])
    assert max(rows, key=rows.get) == 500
    assert rows[500] > 0.95


def test_quantiles_and_welch() -> None:
    assert quantiles([3, 1, 2, 4], (0.5, 1.0)) == [2, 4]
    assert all(math.isnan(x) for x in quantiles([]))
    diff, se, t = welch([1.0, 2.0, 3.0], [0.0, 1.0, 2.0])
    assert diff == pytest.approx(1.0) and t == pytest.approx(1.0 / se)


def test_ab_schedule_is_balanced_in_pairs_and_summary_compares_arms() -> None:
    test = ABTest("s", ("x",), "p", (D(1), D(2)), {}, 60, 5, 6, seed=11)
    assert len(test.schedule) == 6
    for i in range(0, 6, 2):
        assert sorted(test.schedule[i : i + 2]) == [0, 1]
    for arm, pnl in [(0, 1.0), (1, 3.0), (0, 2.0), (1, 4.0)]:
        test.results.append({"arm": arm, "pnl": pnl, "fills": 2, "turnover": 1000.0})
    out = test.summary()
    assert out["A"]["mean_pnl"] == 1.5 and out["B"]["mean_pnl"] == 3.5
    assert out["diff"] == pytest.approx(-2.0)
    assert out["A"]["bps"] == pytest.approx(3.0 / 2000 * 1e4)


# -- sessions on a scripted feed ------------------------------------------------------------------


class WavyFeed:
    """Binance BTC still at 50 000; Hyperliquid BTC swinging ±15 bps around it, so a maker
    quoting ±2 bps off Binance gets filled on both sides."""

    info = ProviderInfo(
        name="fake",
        title="fake",
        markets=("crypto.perp",),
        data=True,
        streaming=True,
        trading=False,
        paper_trading=False,
        requires_key=False,
        free_tier="",
        terms_url="",
        docs_url="",
    )

    async def stream(self, symbols, channels):
        i = 0
        while True:
            now = time.time_ns()
            yield QuoteTick(
                ts_event=now - 2_000_000,
                ts_init=now,
                instrument=BN,
                bid=D("49999.9"),
                bid_size=D(5),
                ask=D("50000.1"),
                ask_size=D(5),
            )
            swing = D(75) if (i // 5) % 2 else D(-75)
            yield QuoteTick(
                ts_event=now - 5_000_000,
                ts_init=now,
                instrument=HL,
                bid=D(50000) + swing - D("0.5"),
                bid_size=D(5),
                ask=D(50000) + swing + D("0.5"),
                ask_size=D(5),
            )
            i += 1
            await asyncio.sleep(0.01)

    async def close(self) -> None:
        return None


def manager(config: BotConfig, **kwargs: Any) -> SessionManager:
    rules = perpetual_for("0.1", "0.001", maker_bps="1.5")
    return SessionManager(
        config,
        rules_factory=lambda instruments: {i: rules for i in instruments},
        provider_factory=lambda name, **options: WavyFeed(),
        **kwargs,
    )


async def wait_until(predicate, timeout: float = 10.0) -> None:  # noqa: ASYNC109
    deadline = time.monotonic() + timeout
    while not predicate():
        if time.monotonic() > deadline:
            raise AssertionError("condition never held")
        await asyncio.sleep(0.02)


def test_session_lifecycle_controls_and_ab(tmp_path: Path) -> None:
    config = bot_config(tmp_path)
    events: list[str] = []

    async def scenario() -> None:
        sessions = manager(config, notify=lambda kind, s, f: events.append(kind))
        session = await sessions.start("t", minutes=5, by="42")
        assert session.node.config["run"]["duration_s"] == 300
        with pytest.raises(SessionError) as busy:
            await sessions.start("t")
        assert busy.value.key == "already_running"
        await wait_until(lambda: session.monitor.pnl()["fills"] >= 2)

        # parameters: bounded by the bot config, refreshed position limits
        with pytest.raises(SessionError) as out:
            sessions.set_param("t", "half_spread_bps", D(20))
        assert out.value.key == "set_bounds"
        with pytest.raises(SessionError) as hidden:
            sessions.set_param("t", "quote_size", D("0.02"))
        assert hidden.value.key == "set_not_tunable"
        assert sessions.set_param("t", "half_spread_bps", D(3)) == [("xv-btc", D(2), D(3))]
        sessions.set_param("t", "max_position", D("0.02"), target="xv-btc")
        assert session.monitor.limits[HL] == D("0.02")

        # pause = kill switch; resume re-arms
        sessions.pause("t", by="42")
        assert session.node.runtime.risk.killed and session.paused
        await asyncio.sleep(0.1)
        assert session.node.runtime.oms.open_orders() == []
        sessions.resume("t", by="telegram:42")
        assert not session.node.runtime.risk.killed

        # A/B: alternates the parameter, then restores it
        test = sessions.start_ab(
            "t", "half_spread_bps", D(2), D(4), block_min=0.01, blocks=2, washout_s=0.1
        )
        strategy = session.tunable_strategies()[0]
        assert strategy.params()["half_spread_bps"] == test.values[test.schedule[0]]
        with pytest.raises(SessionError):
            sessions.set_param("t", "half_spread_bps", D(5))
        await wait_until(lambda: session.ab is None, timeout=15)
        assert session.last_ab is test and len(test.results) == 2
        assert strategy.params()["half_spread_bps"] == D(3)
        assert "ab_finished" in events

        sessions.stop("t", reason="test")
        await session.task
        assert session.state == "finished" and session.summary["fills"] >= 2
        assert session.recordings and any(session.recordings[0].iterdir())
        assert "ended" in events
        await sessions.shutdown()

    asyncio.run(scenario())


def test_live_sessions_need_all_three_gates(tmp_path: Path) -> None:
    (tmp_path / "live.json").write_text(json.dumps(node_config(mode="live")))
    data = {"users": {"1": "admin"}, "sessions": {"l": {"config": "live.json"}}}
    on = {"VIETQUANT_ALLOW_MAINNET": "1"}
    for allow_cli, allow_cfg, env, expected in [
        (True, True, on, True),
        (False, True, on, False),
        (True, False, on, False),
        (True, True, {}, False),
    ]:
        config = BotConfig.from_dict({**data, "allow_live": allow_cfg}, base_dir=tmp_path)
        sessions = SessionManager(config, allow_live=allow_cli, environ=env)
        assert sessions.live_allowed() is expected

    async def refused() -> None:
        config = BotConfig.from_dict(data, base_dir=tmp_path)
        with pytest.raises(SessionError) as err:
            await SessionManager(config, environ=on).start("l")
        assert err.value.key == "live_refused"

    asyncio.run(refused())


# -- the command core -----------------------------------------------------------------------------


class Memory:
    """In-memory transport."""

    name = "memory"

    def __init__(self) -> None:
        self.out: list[dict[str, Any]] = []
        self._ids = 0

    def _done(self, value: Any) -> asyncio.Future[Any]:
        future = asyncio.get_running_loop().create_future()
        future.set_result(value)
        return future

    def send(self, chat, text, *, buttons=None, silent=False, urgent=False):
        self._ids += 1
        self.out.append({"op": "send", "chat": chat, "text": text, "buttons": buttons})
        return self._done({"message_id": self._ids})

    def edit(self, chat, message_id, text, *, buttons=None):
        self.out.append(
            {"op": "edit", "chat": chat, "id": message_id, "text": text, "buttons": buttons}
        )
        return self._done(True)

    def answer(self, callback_id, text="", *, alert=False):
        self.out.append({"op": "answer", "text": text})

    def send_file(self, chat, name, data, *, caption="", photo=False, silent=False):
        self.out.append({"op": "file", "chat": chat, "name": name, "size": len(data)})
        return self._done({"message_id": 0})

    def set_commands(self, commands):
        self.out.append({"op": "commands", "n": len(commands)})
        return self._done(True)

    def texts(self) -> list[str]:
        return [o["text"] for o in self.out if o["op"] in ("send", "edit")]

    def last(self) -> str:
        return self.texts()[-1]

    def nonce(self) -> str:
        sent = [
            o
            for o in self.out
            if o["op"] == "send" and o["buttons"] and o["buttons"][0][0][1].startswith("y:")
        ]
        return sent[-1]["buttons"][0][0][1]


def message(text: str, user: int = 42, chat: int | None = None, age_s: float = 0) -> dict:
    chat_id = user if chat is None else chat
    return {
        "message": {
            "message_id": 1,
            "from": {"id": user},
            "chat": {"id": chat_id, "type": "private" if chat_id == user else "group"},
            "date": int(time.time() - age_s),
            "text": text,
        }
    }


def press(data: str, user: int = 42) -> dict:
    return {
        "callback_query": {
            "id": "cb",
            "from": {"id": user},
            "message": {"message_id": 9, "chat": {"id": user, "type": "private"}},
            "data": data,
        }
    }


async def say(bot: Bot, update: dict, settle: float = 0.05) -> None:
    bot.on_updates([update])
    await asyncio.sleep(settle)


def test_core_guards_who_may_do_what(tmp_path: Path) -> None:
    config = bot_config(tmp_path, commands_per_minute=5, group_chats=[-100])

    async def scenario() -> None:
        memory = Memory()
        bot = Bot(config, memory, sessions=manager(config))
        await say(bot, message("/ping", user=99))  # a stranger: silence
        assert memory.out == []
        await say(bot, message("/ping", user=42, chat=-5))  # an unlisted group: silence
        assert memory.out == []
        await say(bot, message("/whoami", user=42, chat=-100))  # a listed group answers
        assert "42" in memory.last()
        await say(bot, message("/run t", user=7))
        assert "needs" in memory.last() and "viewer" in memory.last()
        await say(bot, message("/run t", user=8, age_s=600))
        assert "600 s before this machine's clock" in memory.last()
        await say(bot, message("/nope"))
        for _ in range(5):  # /whoami above was user 42's first of five a minute
            await say(bot, message("/ping"))
        assert "Too many commands" in memory.last()
        assert "pong" in memory.texts()[-2]
        audit = (config.state_dir / "audit.jsonl").read_text().splitlines()
        outcomes = [json.loads(row)["outcome"] for row in audit]
        assert {"ignored", "denied", "stale"} <= set(outcomes)
        assert bot.stats.strangers == 2 and bot.stats.denied == 1
        await bot.stop()

    asyncio.run(scenario())


def test_core_runs_a_session_and_confirms_risky_commands(tmp_path: Path) -> None:
    config = bot_config(tmp_path)

    async def scenario() -> None:
        memory = Memory()
        bot = Bot(config, memory, sessions=manager(config))
        await say(bot, message("/run t 2"), settle=0.5)
        assert "t" in bot.sessions.sessions and bot.sessions.get("t").running
        await wait_until(lambda: bot.sessions.get("t").monitor.pnl()["fills"] >= 1)
        for command in ("/status", "/pnl", "/pos", "/orders", "/fills", "/markouts", "/latency"):
            await say(bot, message(command))
            assert "error" not in memory.last().lower(), (command, memory.last())
        await say(bot, message("/params"))
        assert "half_spread_bps" in memory.last()

        # /set asks first; someone else's press and a "no" change nothing
        await say(bot, message("/set half_spread_bps 4"))
        nonce = memory.nonce()
        await say(bot, press(nonce, user=8))
        strategy = bot.sessions.get("t").tunable_strategies()[0]
        assert strategy.params()["half_spread_bps"] == D(2)
        await say(bot, press("n:" + nonce.split(":", 1)[1]))
        assert strategy.params()["half_spread_bps"] == D(2)
        await say(bot, press(nonce))  # already used
        assert strategy.params()["half_spread_bps"] == D(2)
        await say(bot, message("/set half_spread_bps 4"))
        await say(bot, press(memory.nonce()), settle=0.2)
        assert strategy.params()["half_spread_bps"] == D(4)
        await say(bot, message("/set half_spread_bps 40"))
        assert "half_spread_bps" in memory.last() and "10" in memory.last()
        assert strategy.params()["half_spread_bps"] == D(4)

        # pause acts at once; resume needs a confirmation
        await say(bot, message("/pause"))
        assert bot.sessions.get("t").node.runtime.risk.killed
        await say(bot, message("/resume"))
        await say(bot, press(memory.nonce()), settle=0.2)
        assert not bot.sessions.get("t").node.runtime.risk.killed

        await say(bot, message("/chart"), settle=1.0)
        await say(bot, message("/stop t"))
        await wait_until(lambda: not bot.sessions.get("t").running)
        await asyncio.sleep(0.1)
        assert any("ended" in t or "finished" in t for t in memory.texts())
        await bot.stop()

    asyncio.run(scenario())


def test_setup_mode_only_tells_ids(tmp_path: Path) -> None:
    (tmp_path / "node.json").write_text(json.dumps(node_config()))
    config = BotConfig.from_dict(
        {"users": {}, "state_dir": str(tmp_path / "s"), "lang": "en"}, base_dir=tmp_path, setup=True
    )

    async def scenario() -> None:
        memory = Memory()
        bot = Bot(config, memory, setup=True)
        task = asyncio.create_task(bot.run())
        await asyncio.sleep(0.05)
        assert memory.out == []  # no greeting to placeholder chats, no menu, no loops
        await say(bot, message("/whoami", user=555))
        assert "555" in memory.last()
        n = len(memory.out)
        await say(bot, message("/status", user=555))
        assert len(memory.out) == n
        await bot.stop()
        await task

    asyncio.run(scenario())


# -- the Telegram transport -----------------------------------------------------------------------


def test_api_refuses_plain_http_off_loopback_and_hides_the_token() -> None:
    with pytest.raises(ValueError):
        TelegramApi(TOKEN, api_base="http://example.com")
    assert TOKEN not in redact(f"https://api.telegram.org/bot{TOKEN}/getMe failed", TOKEN)
    with FakeTelegram(token="999:other") as fake:
        api = TelegramApi(TOKEN, api_base=fake.base)
        with pytest.raises(TelegramError) as err:
            api.call("getMe", {})
        assert err.value.code == 404 and TOKEN not in str(err.value)
        api.close()


def test_transport_polls_sends_retries_and_paces_one_chat() -> None:
    async def scenario(fake: FakeTelegram) -> None:
        got: list[dict] = []
        transport = TelegramTransport(
            TOKEN, api_base=fake.base, poll_timeout_s=1, drop_pending=True
        )
        me = await transport.start(got.extend)
        assert me["username"] == "vq_test_bot"
        assert fake.sent("deleteWebhook") == [{"drop_pending_updates": True}]
        fake.type("/ping")
        await wait_until(lambda: got, timeout=5)
        assert got[0]["message"]["text"] == "/ping"

        fake.fail_next["sendMessage"] = (429, "Too Many Requests: retry after 1", 1)
        start = time.monotonic()
        result = await transport.send(42, "<b>hi</b>")
        assert result["message_id"] and time.monotonic() - start >= 0.9
        assert transport.stats()["retried"] == 1

        start = time.monotonic()
        await asyncio.gather(*(transport.send(43, f"m{i}") for i in range(5)))
        # burst of 3, then one a second
        assert time.monotonic() - start >= 1.8
        texts = [p["text"] for p in fake.sent() if p["chat_id"] == 43]
        assert texts == [f"m{i}" for i in range(5)]

        # a chat the bot cannot reach fails its own message and nothing else
        fake.fail_next["sendMessage"] = (400, "Bad Request: chat not found", None)
        with pytest.raises(TelegramError, match="chat not found"):
            await transport.send(123456789, "hello")
        assert (await asyncio.wait_for(transport.send(42, "still here"), 5))["message_id"]

        fake.fail_next["editMessageText"] = (400, "Bad Request: message is not modified", None)
        assert await transport.edit(42, 5, "same") is None
        await transport.close()

    with FakeTelegram() as fake:
        asyncio.run(scenario(fake))


def test_the_bot_process_stops_on_sigint_and_sigterm(tmp_path: Path) -> None:
    import os
    import signal
    import subprocess
    import sys

    (tmp_path / "node.json").write_text(json.dumps(node_config()))
    with FakeTelegram() as fake:
        (tmp_path / "bot.json").write_text(
            json.dumps(
                {
                    "telegram": {"api_base": fake.base, "poll_timeout_s": 1},
                    "users": {"42": "admin"},
                    "state_dir": str(tmp_path / "state"),
                    "sessions": {"t": {"config": "node.json"}},
                }
            )
        )
        env = {**os.environ, "VQ_TELEGRAM_TOKEN": TOKEN}
        for sig in (signal.SIGINT, signal.SIGTERM):
            proc = subprocess.Popen(
                [sys.executable, "-m", "vietquant", "bot", "telegram", str(tmp_path / "bot.json")],
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
            )
            try:
                fake.wait_text("Bot đã bật", timeout=30)  # the greeting: the bot is up
                fake.calls.clear()
                proc.send_signal(sig)
                assert proc.wait(timeout=15) == 0
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait()


def test_the_bot_command_refuses_a_state_dir_in_use_with_one_line(tmp_path: Path) -> None:
    (tmp_path / "node.json").write_text(json.dumps(node_config()))
    held = lock_state_dir(tmp_path / "state")
    try:
        with FakeTelegram() as fake:
            (tmp_path / "bot.json").write_text(
                json.dumps(
                    {
                        "telegram": {"api_base": fake.base, "poll_timeout_s": 1},
                        "users": {"42": "admin"},
                        "state_dir": str(tmp_path / "state"),
                        "sessions": {"t": {"config": "node.json"}},
                    }
                )
            )
            second = subprocess.run(
                [sys.executable, "-m", "vietquant", "bot", "telegram", str(tmp_path / "bot.json")],
                env={**os.environ, "VQ_TELEGRAM_TOKEN": TOKEN},
                capture_output=True,
                text=True,
                timeout=60,
            )
    finally:
        held.close()
    assert second.returncode == 2
    assert "Traceback" not in second.stderr
    refusal = second.stderr.strip().splitlines()[-1]
    assert str(tmp_path / "state") in refusal and f"pid {os.getpid()} on" in refusal


def test_jobs_run_children_without_the_token_and_keep_few_folders(tmp_path: Path) -> None:
    import os

    from vietquant.bot.research import Jobs

    python = tmp_path / "python"  # stands in for the interpreter: echoes its argv and the token
    python.write_text('#!/bin/sh\necho "$@" "${VQ_TELEGRAM_TOKEN:-hidden}"\n')
    python.chmod(0o755)

    async def scenario() -> None:
        done: list[Any] = []
        jobs = Jobs(
            tmp_path / "jobs",
            hide_env=("VQ_TELEGRAM_TOKEN",),
            python=str(python),
            on_done=done.append,
            keep_dirs=2,
        )
        os.environ["VQ_TELEGRAM_TOKEN"] = "secret"
        try:
            for i in range(3):
                job = jobs.submit(f"j{i}", ["ask", str(i)], chat=1, user=1)
                await job.task
        finally:
            del os.environ["VQ_TELEGRAM_TOKEN"]
        assert [j.state for j in done] == ["done"] * 3, done[0].stderr
        assert done[-1].stdout.strip() == "-m vietquant.bot._child 0 ask 2 hidden"
        assert len(list((tmp_path / "jobs").iterdir())) == 2

    asyncio.run(scenario())


def test_a_restarted_bot_does_not_get_the_last_batch_again() -> None:
    async def scenario(fake: FakeTelegram) -> None:
        got: list[dict] = []
        transport = TelegramTransport(TOKEN, api_base=fake.base, poll_timeout_s=1)
        await transport.start(got.extend)
        await asyncio.sleep(0.3)  # the first long poll is waiting at the server
        # the poll after /ping fails, so only the stop can tell Telegram /ping was handled
        fake.fail_next["getUpdates"] = (502, "Bad Gateway", None)
        fake.type("/ping")
        await wait_until(lambda: got, timeout=5)
        await transport.close()

        again: list[dict] = []
        restarted = TelegramTransport(TOKEN, api_base=fake.base, poll_timeout_s=1)
        await restarted.start(again.extend)
        fake.type("/status")
        await wait_until(lambda: again, timeout=5)
        await asyncio.sleep(0.3)
        assert [u["message"]["text"] for u in again] == ["/status"]
        await restarted.close()

    with FakeTelegram() as fake:
        asyncio.run(scenario(fake))


def test_prune_recordings_drops_the_oldest_and_spares_running_ones(tmp_path: Path) -> None:
    from vietquant.bot.sessions import prune_recordings

    root = tmp_path / "recordings"
    runs = []
    for session, stamp in [
        ("a", "20261201T000000Z"),
        ("b", "20261202T000000Z"),
        ("a", "20261203T000000Z"),
        ("b", "20261204T000000Z"),
    ]:
        run = root / session / stamp / "2026-12-01"
        run.mkdir(parents=True)
        (run / "quote__X.jsonl.gz").write_bytes(b"x" * 1000)
        runs.append(run.parent)
    removed = prune_recordings(root, 2500, keep={runs[0]})  # the oldest is still running
    assert removed == [runs[1], runs[2]]
    assert sorted(p for p in runs if p.exists()) == [runs[0], runs[3]]
    assert prune_recordings(root, 1e9) == []


def test_a_restarted_bot_resumes_its_sessions_but_not_held_ones(tmp_path: Path) -> None:
    config = bot_config(tmp_path)

    async def scenario() -> None:
        first = manager(config)
        session = await first.start("t", minutes=30)
        await first.shutdown()  # what SIGTERM does: the session stops, the entry stays
        assert session.state == "finished"

        second = manager(config)
        resumed = await second.resume_saved()
        assert [r.name for r in resumed] == ["t"] and resumed[0].error is None
        assert 29 < resumed[0].minutes <= 30
        second.pause("t", by="42")
        await second.shutdown()

        third = manager(config)
        assert third.held("t") == "paused"
        assert await third.resume_saved() == []  # paused stays paused
        assert third.held("t") == "paused"  # and is remembered, not forgotten
        with pytest.raises(SessionError) as refused:
            await third.start("t", minutes=5, by="42")
        assert "kill switch is armed" in refused.value.fields["error"]
        session = await third.start("t", minutes=5, by="42", rearm_by="telegram:42")
        assert third.held("t") is None
        third.stop("t", reason="/stop by 42")
        await session.task
        fourth = manager(config)
        assert fourth.held("t") == "stopped"
        assert await fourth.resume_saved() == []  # stopped from the chat: stays stopped

        session = await fourth.start("t", minutes=5)  # /run
        fourth.stop("t", reason="test")  # not a chat stop (a duration, an error)
        await session.task
        assert fourth.held("t") is None and await manager(config).resume_saved() == []

    asyncio.run(scenario())


def test_a_second_bot_on_the_same_state_dir_is_refused_until_the_first_stops(
    tmp_path: Path,
) -> None:
    config = bot_config(tmp_path)

    async def scenario() -> None:
        memory = Memory()
        first = Bot(config, memory, sessions=manager(config))
        running = asyncio.create_task(first.run())
        await wait_until(lambda: any(o["op"] == "commands" for o in memory.out))
        second = Bot(config, Memory(), sessions=manager(config))
        with pytest.raises(BotLockError) as refused:
            await asyncio.wait_for(second.run(), 5)
        assert str(config.state_dir) in str(refused.value)
        assert f"pid {os.getpid()} on" in str(refused.value)
        await first.stop()
        await running
        third = Bot(config, Memory(), sessions=manager(config))  # released by the stop
        running = asyncio.create_task(third.run())
        await asyncio.sleep(0.2)
        assert not running.done()
        await third.stop()
        await running

    asyncio.run(scenario())


def test_the_state_dir_lock_dies_with_its_process(tmp_path: Path) -> None:
    """A bot killed with SIGKILL (or ``docker kill``) leaves no lock behind."""
    script = (
        "import sys, time\nfrom pathlib import Path\n"
        "from vietquant.bot.core import lock_state_dir\n"
        "held = lock_state_dir(Path(sys.argv[1]))\nprint('locked', flush=True)\ntime.sleep(60)\n"
    )
    child = subprocess.Popen(
        [sys.executable, "-c", script, str(tmp_path)], stdout=subprocess.PIPE, text=True
    )
    try:
        assert child.stdout is not None and child.stdout.readline().strip() == "locked"
        with pytest.raises(BotLockError, match=f"pid {child.pid} on"):
            lock_state_dir(tmp_path)
        child.kill()
        child.wait(10)
        lock_state_dir(tmp_path).close()
    finally:
        child.kill()
        child.wait(10)


def _run_button(memory: Memory) -> str:
    return next(
        data
        for out in reversed(memory.out)
        for row in out.get("buttons") or []
        for _, data in row
        if data.startswith("a:run:")
    )


def test_a_run_button_pressed_while_the_bot_was_down_is_stale(tmp_path: Path) -> None:
    """Telegram keeps a press made while the bot is down and does not date it: the button of a
    screen drawn by the previous process must not start the session in the new one."""
    config = bot_config(tmp_path)

    async def scenario() -> None:
        before = Memory()
        old = Bot(config, before, sessions=manager(config))
        await say(old, message("/status t"))
        old_button = _run_button(before)
        await old.stop()

        memory = Memory()
        bot = Bot(config, memory, sessions=manager(config))  # the restarted bot
        await say(bot, press(old_button), settle=0.3)
        assert bot.sessions.get("t").state != "running"
        assert "before the bot restarted" in memory.last()
        audit = (config.state_dir / "audit.jsonl").read_text().splitlines()
        assert json.loads(audit[-1])["outcome"] == "stale"
        await say(bot, message("/status t"))  # a screen of this process works
        await say(bot, press(_run_button(memory)), settle=0.5)
        await wait_until(lambda: bot.sessions.get("t").running)
        await bot.stop()

    asyncio.run(scenario())


def test_with_a_fast_clock_risk_cutting_commands_act_and_the_others_name_the_clock(
    tmp_path: Path,
) -> None:
    """The machine's clock 180 s ahead of Telegram's makes every message look 180 s old."""
    config = bot_config(tmp_path)

    async def scenario() -> None:
        memory = Memory()
        bot = Bot(config, memory, sessions=manager(config), clock=lambda: time.time() + 180)
        session = await bot.sessions.start("t", minutes=5, by="42")
        await say(bot, message("/pause t"), settle=0.2)
        assert session.node.runtime.risk.killed
        await say(bot, message("/resume t"))
        assert "180 s before this machine's clock" in memory.last()
        assert session.node.runtime.risk.killed
        await say(bot, message("/stop t"))
        await wait_until(lambda: not session.running)
        await bot.stop()

    asyncio.run(scenario())


def test_health_reads_the_heartbeat(tmp_path: Path) -> None:
    from vietquant.bot.core import health

    config = bot_config(tmp_path)
    config.state_dir.mkdir(parents=True)
    now = 1_000_000.0
    assert "no heartbeat" in health(config, now=now)
    beat = config.state_dir / "heartbeat.json"
    beat.write_text(
        json.dumps({"time": now - 5, "transport": {"started": now - 600, "last_poll": now - 20}})
    )
    assert health(config, now=now) is None
    assert "old" in health(config, now=now + 120)
    beat.write_text(
        json.dumps({"time": now, "transport": {"started": now - 600, "last_poll": now - 400}})
    )
    assert "no answer from Telegram" in health(config, now=now)


def test_a_held_back_close_becomes_an_alert_in_both_languages_and_can_be_turned_off() -> None:
    from vietquant.bot.config import AlertConfig
    from vietquant.runtime.events import LogEvent

    rt = FakeRuntime()
    mon = SessionMonitor(rt)  # type: ignore[arg-type]
    cfg = AlertConfig(silence_s=None, idle_min=None)
    data = {"exit_waits": "blocked", "symbol": "HOSE:AAA", "executor": "position-1",
            "reason": "close it with a limit order in the next auction"}  # fmt: skip
    for state in ("waiting", "gone", "blocked"):
        mon._on_log(LogEvent(ts_event=0, ts_init=0, level="warning", message="m", source="ex",
                             data={**data, "exit_waits": state}))  # fmt: skip
    alerts = mon.alerts(cfg)
    assert [(a.key, a.urgent) for a in alerts] == [
        ("exit_waiting", False),
        ("exit_gone", False),
        ("exit_blocked", True),
    ]
    assert mon.alerts(cfg) == []  # one alert per moment
    blocked = alerts[2].fields
    assert t("en", "alert_exit_blocked", **blocked) == (
        "close of HOSE:AAA CANNOT be sent (position-1): close it with a limit order in the next "
        "auction"
    )
    assert t("vi", "alert_exit_blocked", **blocked).startswith(
        "KHÔNG gửi được lệnh đóng vị thế HOSE:AAA"
    )
    mon._on_log(LogEvent(ts_event=0, ts_init=0, level="error", message="m", source="ex", data=data))
    assert mon.alerts(AlertConfig(silence_s=None, idle_min=None, exits=False)) == []


def _exit_alerts_sent(tmp_path: Path, lang: str, exits: bool) -> list[tuple[int, str]]:
    """What reaches the fake Telegram of a session whose close waits and then goes (the alert
    loop's alerts), and that ends with a close the stopping node gave up (its end).  The
    trader's chat (8) muted the normal alerts; the admin's (42) did not."""
    from vietquant.runtime.events import LogEvent

    def log(state: str) -> LogEvent:
        data = {"exit_waits": state, "symbol": "HOSE:AAA", "executor": "position-1",
                "reason": "since 09:00 <auction>"}  # fmt: skip
        return LogEvent(ts_event=0, ts_init=0, level="warning", message="m", source="ex", data=data)

    tmp_path.mkdir()
    alerts = {"exits": exits, "silence_s": None, "idle_min": None}
    config = bot_config(tmp_path, lang=lang, alerts=alerts)

    async def scenario(fake: FakeTelegram) -> None:
        transport = TelegramTransport(TOKEN, api_base=fake.base, poll_timeout_s=1)
        await transport.start(lambda updates: None)
        bot = Bot(config, transport, sessions=manager(config))
        bot._muted.add(8)
        monitor = SessionMonitor(FakeRuntime())  # type: ignore[arg-type]
        session = SimpleNamespace(
            name="vn", monitor=monitor, summary={}, state="finished", recordings=[]
        )
        monitor._on_log(log("waiting"))
        monitor._on_log(log("gone"))
        for alert in monitor.alerts(config.alerts):  # what the alert loop does every second
            bot._send_alert(session.name, alert)
        monitor._on_log(log("blocked"))  # logged as the session stops
        bot._on_session_event("ended", session, {})
        ended = 1 + (4 if exits else 0)  # the end to chat 42; the alerts as above
        await wait_until(lambda: len(fake.sent()) == ended)
        await bot.stop()

    with FakeTelegram() as fake:
        asyncio.run(scenario(fake))
    return sorted((p["chat_id"], p["text"]) for p in fake.sent() if "HOSE:AAA" in p["text"])


def test_held_back_close_alerts_reach_telegram_and_a_blocked_one_passes_a_mute(
    tmp_path: Path,
) -> None:
    reason = "(position-1): since 09:00 &lt;auction&gt;"
    assert _exit_alerts_sent(tmp_path / "en", "en", exits=True) == [
        (8, f"⛔ <b>vn</b> · close of HOSE:AAA CANNOT be sent {reason}"),
        (42, f"⚠️ <b>vn</b> · close of HOSE:AAA sent {reason}"),
        (42, f"⚠️ <b>vn</b> · close of HOSE:AAA waits {reason}"),
        (42, f"⛔ <b>vn</b> · close of HOSE:AAA CANNOT be sent {reason}"),
    ]
    assert _exit_alerts_sent(tmp_path / "vi", "vi", exits=True) == [
        (8, f"⛔ <b>vn</b> · KHÔNG gửi được lệnh đóng vị thế HOSE:AAA {reason}"),
        (42, f"⚠️ <b>vn</b> · lệnh đóng vị thế HOSE:AAA đang chờ {reason}"),
        (42, f"⚠️ <b>vn</b> · lệnh đóng vị thế HOSE:AAA đã được gửi {reason}"),
        (42, f"⛔ <b>vn</b> · KHÔNG gửi được lệnh đóng vị thế HOSE:AAA {reason}"),
    ]
    assert _exit_alerts_sent(tmp_path / "off", "en", exits=False) == []
