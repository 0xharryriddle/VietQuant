"""Bot operations: held sessions across restarts, urgent alert delivery, the watchdog, disk and
feed watching, start retries, saved parameters, run summaries, research job limits.  All offline."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
import threading
import time
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
from fake_telegram import TOKEN, FakeTelegram
from test_bot import (
    BN,
    HL,
    FakeRuntime,
    Memory,
    bot_config,
    manager,
    message,
    node_config,
    say,
    wait_until,
)

from vietquant.bot import core
from vietquant.bot.config import AlertConfig, BotConfig, tunable_warnings
from vietquant.bot.core import Bot, health
from vietquant.bot.monitor import Alert, SessionMonitor
from vietquant.bot.rulescache import load_rules, save_rules
from vietquant.bot.sessions import SessionError, prune_recordings
from vietquant.bot.telegram import (
    TelegramError,
    TelegramTransport,
    _Job,
    _Outbox,
    _Sender,
    _Watchdog,
)
from vietquant.core.domain import Side
from vietquant.markets.crypto import perpetual_for
from vietquant.runtime.events import FillEvent, LogEvent, OrderEvent, OrderState, QuoteTick

D = Decimal
S = 10**9


def quote(rt: FakeRuntime, instrument: str, *, delay_ms: float = 5.0, at: int | None = None):
    ts = rt.now if at is None else at
    return QuoteTick(
        ts_event=ts - int(delay_ms * 1e6),
        ts_init=ts,
        instrument=instrument,
        bid=D(1),
        bid_size=D(1),
        ask=D(2),
        ask_size=D(1),
    )


# -- sender: urgent alerts survive outages ------------------------------------------------------


class FlakyApi:
    """Fails the first ``failures`` calls like a network outage, then answers."""

    def __init__(self, failures: int, error: TelegramError | None = None) -> None:
        self.failures = failures
        self.error = error or TelegramError(0, "URLError: unreachable")
        self.calls: list[dict[str, Any]] = []

    def call(self, method: str, params=None, *, files=None, timeout: float = 15.0):
        self.calls.append(dict(params or {}))
        if len(self.calls) <= self.failures:
            raise self.error
        return {"message_id": len(self.calls)}


def settle(predicate, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while not predicate():
        assert time.monotonic() < deadline, "condition never held"
        time.sleep(0.01)


def sender_for(api: Any, **kwargs: Any) -> _Sender:
    sender = _Sender(api, retry_scale=0.001, burst=1000, **kwargs)
    sender.start()
    return sender


def test_an_urgent_message_outlives_the_retries_that_drop_an_ordinary_one(tmp_path: Path) -> None:
    api = FlakyApi(failures=12)
    outbox = _Outbox(tmp_path / "outbox.jsonl")
    sender = sender_for(api, outbox=outbox)
    plain = _Job(5, 0, "sendMessage", {"text": "plain"}, 1)
    urgent = _Job(0, 0, "sendMessage", {"text": "kill switch"}, 1, urgent=True)
    sender.submit(urgent)
    assert [i["params"]["text"] for i in outbox.items()] == ["kill switch"]  # kept on disk
    settle(lambda: sender.sent == 1)
    assert api.calls.count({"text": "kill switch"}) == 13  # retried past the 5 an ordinary job gets
    assert outbox.items() == []
    sender.submit(plain)
    settle(lambda: sender.sent == 2)
    sender.stop(0)

    flaky = FlakyApi(failures=99)
    second = sender_for(flaky)
    dropped = _Job(5, 0, "sendMessage", {"text": "plain"}, 1)
    second.submit(dropped)
    settle(lambda: second.failed == 1)
    assert len(flaky.calls) == 5  # an ordinary message is still given up after 5 tries
    second.stop(0)


def test_an_urgent_message_is_dropped_after_its_deadline(tmp_path: Path) -> None:
    api = FlakyApi(failures=10**6)
    outbox = _Outbox(tmp_path / "outbox.jsonl")
    sender = sender_for(api, outbox=outbox, urgent_deadline_s=0.05)
    sender.submit(_Job(0, 0, "sendMessage", {"text": "x"}, 1, urgent=True))
    settle(lambda: sender.failed == 1)
    assert outbox.items() == []
    sender.stop(0)


def test_the_outbox_is_replayed_at_start_and_a_late_notice_follows(tmp_path: Path) -> None:
    path = tmp_path / "outbox.jsonl"
    old = {"id": "a1", "chat": 42, "params": {"chat_id": 42, "text": "⛔ KILL xv"}}
    path.write_text(json.dumps({**old, "created": time.time() - 600}) + "\n")

    async def scenario(fake: FakeTelegram) -> None:
        transport = TelegramTransport(
            TOKEN,
            api_base=fake.base,
            poll_timeout_s=1,
            outbox=path,
            late_notice=lambda chat, n, longest: f"late: {n} for {chat}, {longest / 60:.0f} min",
        )
        await transport.start(lambda updates: None)
        fake.wait_text("KILL xv")
        # the alert was queued 600 s before the start; a slow host adds to that, so the
        # longest delay is at least 10 minutes rather than exactly 10
        notice = fake.wait_text("late: 1 for 42, ")["text"]
        assert int(notice.removeprefix("late: 1 for 42, ").removesuffix(" min")) >= 10
        await asyncio.sleep(0.1)
        assert _Outbox(path).items() == []  # delivered, so not replayed again
        await transport.close()

    with FakeTelegram() as fake:
        asyncio.run(scenario(fake))


def test_a_retry_after_429_never_overwrites_a_newer_edit() -> None:
    class Api:
        def __init__(self) -> None:
            self.sent: list[str] = []

        def call(self, method, params=None, *, files=None, timeout=15.0):
            if not self.sent and not getattr(self, "refused", False):
                self.refused = True
                raise TelegramError(429, "Too Many Requests", retry_after=0.3)
            self.sent.append(params["text"])
            return True

    api = Api()
    sender = sender_for(api)
    key = ("edit", 1, 5)
    sender.submit(_Job(7, 0, "editMessageText", {"text": "OLD"}, 1, key=key))
    settle(lambda: getattr(api, "refused", False))
    results: list[Any] = []
    sender.submit(
        _Job(
            7,
            0,
            "editMessageText",
            {"text": "NEW"},
            1,
            lambda r, e: results.append((r, e)),
            key=key,
        )
    )
    settle(lambda: api.sent)
    time.sleep(0.5)
    assert api.sent == ["NEW"]  # the older frame was not sent again over the newer one
    sender.stop(0)


# -- watchdog -----------------------------------------------------------------------------------


def test_the_watchdog_alerts_while_the_loop_is_stuck_and_again_when_it_is_back() -> None:
    events: list[tuple[str, float, str]] = []
    dog = _Watchdog(
        threading.get_ident(),
        0.15,
        lambda age, where: events.append(("stall", age, where)),
        lambda away: events.append(("back", away, "")),
        poll_s=0.02,
    )
    dog.start()
    try:
        for _ in range(5):  # a healthy loop beats often enough
            time.sleep(0.05)
            dog.beat()
        assert events == []
        time.sleep(0.5)  # the "loop" is stuck right here, in sleep
        assert [e[0] for e in events] == ["stall"] and "test_bot_ops.py" in events[0][2]
        time.sleep(0.2)
        assert len(events) == 1  # one alert per stall, not one per poll
        dog.beat()
        settle(lambda: len(events) == 2)
        assert events[1][0] == "back" and events[1][1] >= 0.5
    finally:
        dog.stop()


def test_the_bot_feeds_the_watchdog_and_gets_its_texts_from_the_config(tmp_path: Path) -> None:
    config = bot_config(tmp_path)

    class Transport(Memory):
        beats = 0
        dog: Any = None

        def beat(self) -> None:
            self.beats += 1

        def start_watchdog(self, stall_s, chats, stalled_text, recovered_text) -> None:
            self.dog = (stall_s, list(chats), stalled_text(31, "x.py:3 in f"), recovered_text(40))

    async def scenario() -> None:
        transport = Transport()
        bot = Bot(config, transport, sessions=manager(config))
        task = asyncio.create_task(bot.run())
        await asyncio.sleep(1.3)
        assert transport.beats >= 1
        stall_s, chats, stalled, recovered = transport.dog
        assert (stall_s, chats) == (30.0, [42, 8])
        assert "31" in stalled and "x.py:3 in f" in stalled and "40" in recovered
        await bot.stop()
        await task

    asyncio.run(scenario())


# -- the bot: alerts, shutdown, disk ------------------------------------------------------------


class Slow(Memory):
    """A transport whose sends never finish (Telegram is down)."""

    def __init__(self) -> None:
        super().__init__()
        self.sent: list[tuple[int, str, bool]] = []

    def send(self, chat, text, *, buttons=None, silent=False, urgent=False):
        self.sent.append((chat, text, urgent))
        return asyncio.get_running_loop().create_future()


class FakeSession:
    def __init__(self, name: str, alerts: list[Alert]) -> None:
        self.name = name
        self.monitor = SimpleMonitor(alerts)
        self.running = True


class SimpleMonitor:
    def __init__(self, alerts: list[Alert]) -> None:
        self._alerts = alerts

    def alerts(self, cfg):
        out, self._alerts = self._alerts, []
        return out

    def take_fills(self):
        return []


def test_alerts_do_not_wait_for_a_delivery_and_a_bot_wide_alert_goes_out_once(tmp_path) -> None:
    config = bot_config(tmp_path)

    async def scenario() -> None:
        transport = Slow()
        sessions = manager(config)
        bot = Bot(config, transport, sessions=sessions)
        venue_down = Alert(
            "silence:venue:HYPERLIQUID:1",
            "silence_venue",
            {"venue": "HL", "value": "30 s"},
            dedupe_s=600,
        )
        a = FakeSession("a", [venue_down, Alert("kill", "kill", {"reason": "boom"}, urgent=True)])
        b = FakeSession("b", [venue_down, Alert("drawdown", "drawdown", {"value": "9"})])
        sessions.active = lambda: [a, b]  # type: ignore[method-assign]
        task = asyncio.create_task(bot._alert_loop())
        await asyncio.sleep(1.4)
        task.cancel()
        del sessions.active  # the real one, for the shutdown below
        texts = [text for _, text, _ in transport.sent]
        assert sum("HL" in t for t in texts) == 2  # one alert, to the two alert chats
        assert any("KILL SWITCH: boom" in t and "<b>a</b>" in t for t in texts)
        # the second session's alert went out although the first delivery never finished
        assert any("drawdown" in t and "<b>b</b>" in t for t in texts)
        assert all(urgent for _, text, urgent in transport.sent if "KILL" in text)
        await bot.stop()

    asyncio.run(scenario())


def test_one_loop_alert_per_bot_and_a_low_disk_alert_that_repeats_then_recovers(
    tmp_path, monkeypatch
) -> None:
    config = bot_config(tmp_path, alerts={"loop_lag_ms": 100, "min_free_gb": 3})

    async def scenario() -> None:
        memory = Memory()
        sessions = manager(config)
        bot = Bot(config, memory, sessions=sessions)
        sessions._lag_peak_ms = 400.0
        bot._loop_alert(config.alerts)
        sessions._lag_peak_ms = 500.0
        bot._loop_alert(config.alerts)  # inside the cooldown
        loop_texts = [t for t in memory.texts() if "event loop" in t]
        assert len(loop_texts) == 2 and "400" in loop_texts[0]  # one per alert chat

        free = {"gb": 0.5}
        monkeypatch.setattr(core, "_free_gb", lambda path: free["gb"])
        bot._check_disk()
        bot._check_disk()
        low = [t for t in memory.texts() if "0.5 GB" in t]
        assert len(low) == 2  # once, to both chats
        free["gb"] = 9.0
        bot._check_disk()
        assert any("9.0 GB free again" in t for t in memory.texts())
        n = len(memory.texts())
        bot._check_disk()
        assert len(memory.texts()) == n
        await bot.stop()

    asyncio.run(scenario())


def test_shutdown_stops_the_sessions_first_and_never_waits_for_telegram(tmp_path) -> None:
    config = bot_config(tmp_path)

    async def scenario() -> None:
        transport = Slow()
        order: list[str] = []
        sessions = manager(config)
        real_shutdown = sessions.shutdown

        async def shutdown() -> None:
            order.append(f"sessions({len(transport.sent)} sent)")
            await real_shutdown()
            order.append("sessions done")

        sessions.shutdown = shutdown  # type: ignore[method-assign]
        bot = Bot(config, transport, sessions=sessions)
        await sessions.start("t", minutes=5)
        started = time.monotonic()
        await asyncio.wait_for(bot.stop(), 15)
        assert time.monotonic() - started < 12  # the unfinished send held nothing up
        assert order == ["sessions(0 sent)", "sessions done"]
        assert any("shut down" in text and urgent for _, text, urgent in transport.sent)

    asyncio.run(scenario())


# -- held sessions, start failures --------------------------------------------------------------


def autostart_config(tmp_path: Path) -> BotConfig:
    bot_config(tmp_path)  # writes node.json
    raw = {
        "users": {"42": "admin"},
        "state_dir": str(tmp_path / "state"),
        "lang": "en",
        "sessions": {
            "t": {
                "config": "node.json",
                "autostart": True,
                "tunable": {"half_spread_bps": [1, 10]},
            }
        },
        "reports": {"every_min": 0},
    }
    return BotConfig.from_dict(raw, base_dir=tmp_path)


def test_a_paused_session_with_autostart_stays_down_after_a_restart_until_run(tmp_path) -> None:
    config = autostart_config(tmp_path)

    async def boot() -> tuple[Bot, Memory, asyncio.Task[Any]]:
        memory = Memory()
        bot = Bot(config, memory, sessions=manager(config))
        task = asyncio.create_task(bot.run())
        return bot, memory, task

    async def scenario() -> None:
        bot, memory, task = await boot()
        await wait_until(lambda: bot.sessions.get("t").running)
        await say(bot, message("/pause t"))
        assert bot.sessions.get("t").paused
        await bot.stop()
        await task

        bot, memory, task = await boot()  # the Docker VM restarted
        await asyncio.sleep(0.5)
        session = bot.sessions.get("t")
        assert not session.running and bot.sessions.held("t") == "paused"
        assert any("Held" in t and "t" in t for t in memory.texts())
        await say(bot, message("/status t"))
        assert "held paused" in memory.last()
        await say(bot, message("/run t 5"), settle=0.5)
        assert bot.sessions.get("t").running and bot.sessions.held("t") is None
        await say(bot, message("/stop t"))
        await wait_until(lambda: not bot.sessions.get("t").running)
        await bot.stop()
        await task

        bot, memory, task = await boot()  # stopped from the chat: also stays down
        await asyncio.sleep(0.4)
        assert not bot.sessions.get("t").running and bot.sessions.held("t") == "stopped"
        await bot.stop()
        await task

    asyncio.run(scenario())


def test_a_kill_switch_armed_in_the_state_dir_blocks_restarts_but_not_run(tmp_path) -> None:
    config = bot_config(tmp_path)

    async def scenario() -> None:
        first = manager(config)
        session = await first.start("t", minutes=30)
        await asyncio.sleep(0.5)  # the node is up
        first.pause("t", by="42")
        state = json.loads((config.state_dir / "killswitch" / "t.json").read_text())
        assert state["armed"] is True  # the config's own directory is never needed
        await first.shutdown()
        assert session.state == "finished"

        second = manager(config)
        with pytest.raises(SessionError) as refused:
            await second.start("t", by="restart")
        assert "kill switch is armed" in refused.value.fields["error"]
        with pytest.raises(SessionError) as unnamed:  # a person, but nobody named the re-arm
            await second.start("t", minutes=1, by="42")
        assert "kill switch is armed" in unnamed.value.fields["error"]
        # /run by someone with the re-arm permission: audited, then re-armed
        await second.start("t", minutes=1, by="42", rearm_by="telegram:42")
        audit = (config.state_dir / "killswitch" / "t.audit.jsonl").read_text()
        assert '"action": "rearm"' in audit and '"by": "telegram:42"' in audit
        await second.shutdown()

    asyncio.run(scenario())


def test_live_kill_of_the_config_stops_a_running_session_and_a_rearm_clears_it(
    tmp_path, monkeypatch
) -> None:
    import argparse

    import test_runtime_reconcile as fakes

    from vietquant.bot.sessions import SessionManager
    from vietquant.cli.live import add_live_parser, run_live
    from vietquant.runtime.node import TradingNode

    def live(*argv: str) -> int:
        parser = argparse.ArgumentParser(prog="vietquant")
        add_live_parser(parser.add_subparsers(dest="command", required=True))
        return run_live(parser.parse_args(["live", *argv]))

    (tmp_path / "grid.json").write_text(json.dumps(fakes.node_config(name="grid")))
    config = BotConfig.from_dict(
        {
            "users": {"42": "admin"},
            "state_dir": str(tmp_path / "state"),
            "lang": "en",
            "sessions": {"t": {"config": "grid.json", "rules": "config"}},
            "reports": {"every_min": 0},
        },
        base_dir=tmp_path,
    )
    request = tmp_path / "vietquant-kill-grid"  # what `live kill grid.json` creates

    def sessions() -> SessionManager:
        feed = fakes.FakeFeed([fakes.quote(), 30.0])
        return SessionManager(
            config,
            node_factory=lambda cfg, **kw: TradingNode(cfg, **{**kw, "rules": {"*": fakes.RULES}}),
            provider_factory=fakes.factory(feed, **{"fake-broker": fakes.FakeBroker()}),
        )

    async def scenario() -> None:
        first = sessions()
        session = await first.start("t", minutes=5, by="42")
        await wait_until(lambda: session.node.runtime._started)
        assert live("kill", str(tmp_path / "grid.json"), "--reason", "emergency") == 0
        await wait_until(lambda: session.node.runtime.risk.killed)
        assert "emergency" in session.node.runtime.risk.kill_reason
        first.stop("t")
        await session.task
        assert first.kill_armed("t") is not None  # /run asks for the re-arm permission
        with pytest.raises(SessionError) as refused:
            await first.start("t", minutes=1, by="42")
        assert "kill switch is armed" in refused.value.fields["error"]
        real_unlink = Path.unlink

        def unlink(path: Path, missing_ok: bool = False) -> None:  # a read-only config folder
            if path == request:
                raise PermissionError(13, "Permission denied", str(path))
            real_unlink(path, missing_ok=missing_ok)

        with monkeypatch.context() as patched:
            patched.setattr(Path, "unlink", unlink)
            with pytest.raises(SessionError) as failed:
                await first.start("t", minutes=1, by="42", rearm_by="telegram:42")
        assert "PermissionError" in failed.value.fields["error"]
        state = json.loads((config.state_dir / "killswitch" / "t.json").read_text())
        assert state["armed"] is True and request.exists()  # the failed re-arm cleared nothing
        await first.shutdown()

        second = sessions()
        again = await second.start("t", minutes=1, by="42", rearm_by="telegram:42")
        assert not request.exists()  # the audited re-arm of /run removed the request too
        await wait_until(lambda: again.node.runtime._started)
        assert live("kill", str(tmp_path / "grid.json")) == 0
        await wait_until(lambda: again.node.runtime.risk.killed)
        second.resume("t", by="telegram:42")  # /resume while it runs
        assert not request.exists()
        await asyncio.sleep(0.1)  # several polls of the request files
        assert not again.node.runtime.risk.killed
        await second.shutdown()

    asyncio.run(scenario())
    audit = (config.state_dir / "killswitch" / "t.audit.jsonl").read_text()
    assert str(request) in audit  # each removal of the request file is audited


def test_a_session_that_fails_to_start_is_reported_and_retried(tmp_path, monkeypatch) -> None:
    config = autostart_config(tmp_path)
    monkeypatch.setattr(core, "_RETRY_FIRST_S", 0.05)
    rules = perpetual_for("0.1", "0.001", maker_bps="1.5")
    attempts: list[int] = []

    def rules_factory(instruments):
        attempts.append(1)
        if len(attempts) < 3:
            raise OSError("Temporary failure in name resolution")
        return {i: rules for i in instruments}

    async def scenario() -> None:
        memory = Memory()
        sessions = manager(config)
        sessions._rules_factory = rules_factory
        bot = Bot(config, memory, sessions=sessions)
        task = asyncio.create_task(bot.run())
        await wait_until(lambda: sessions.get("t").running, timeout=10)
        texts = memory.texts()
        assert any("did not start" in t and "name resolution" in t for t in texts)
        assert any("Not started yet" in t for t in texts)  # the online message names it
        assert any("started after 3 tries" in t for t in texts)
        assert len(attempts) == 3
        await bot.stop()
        await task

    asyncio.run(scenario())


def test_provider_rules_fall_back_to_the_last_ones_read(tmp_path) -> None:
    config = bot_config(tmp_path)

    async def scenario() -> None:
        first = manager(config)
        session = await first.start("t", minutes=1)
        assert not session.rules_cached and (config.state_dir / "rules.json").exists()
        await first.shutdown()

        def offline(instruments):
            raise OSError("Temporary failure in name resolution")

        second = manager(config)
        second._rules_factory = offline
        session = await second.start("t", minutes=1)
        assert session.rules_cached and session.running
        rules = session.rules[HL]
        assert (rules.ticks.steps, rules.lot_size) == (
            perpetual_for("0.1", "0.001").ticks.steps,
            D("0.001"),
        )
        assert rules.fees.maker_bps == D("1.5")
        await second.shutdown()

        (config.state_dir / "rules.json").unlink()
        third = manager(config)
        third._rules_factory = offline
        with pytest.raises(SessionError) as err:
            await third.start("t", minutes=1)
        assert err.value.key == "start_failed"

    asyncio.run(scenario())


def test_rules_cache_round_trips_and_demands_every_instrument(tmp_path) -> None:
    path = tmp_path / "rules.json"
    rules = perpetual_for("0.5", "0.01", symbol="btc", maker_bps="1")
    save_rules(path, {"HL:BTC": rules})
    back = load_rules(path, ["HL:BTC"])
    assert back is not None
    got = back["HL:BTC"]
    assert (got.id, got.ticks, got.lot_size, got.fees, got.margin, got.notes) == (
        rules.id,
        rules.ticks,
        rules.lot_size,
        rules.fees,
        rules.margin,
        rules.notes,
    )
    assert load_rules(path, ["HL:BTC", "HL:ETH"]) is None
    assert load_rules(tmp_path / "missing.json", ["HL:BTC"]) is None


# -- /set values, A/B tests, summaries across restarts ------------------------------------------


def test_set_values_come_back_after_a_restart_if_still_allowed(tmp_path) -> None:
    config = bot_config(tmp_path)

    async def scenario() -> None:
        first = manager(config)
        await first.start("t", minutes=30)
        first.set_param("t", "half_spread_bps", D(3))
        first.set_param("t", "max_position", D("0.02"), target="xv-btc")
        await first.shutdown()

        second = manager(config)
        (resumed,) = await second.resume_saved()
        assert resumed.params == {"xv-btc.half_spread_bps": "3", "xv-btc.max_position": "0.02"}
        strategy = second.get("t").tunable_strategies()[0]
        assert strategy.params()["half_spread_bps"] == D(3)
        assert second.get("t").monitor.limits[HL] == D("0.02")
        await second.shutdown()

        # the owner narrowed the bounds meanwhile: 3 is no longer allowed and is reported
        narrow = bot_config(
            tmp_path,
            sessions={
                "t": {
                    "config": "node.json",
                    "tunable": {"half_spread_bps": [1, 2], "xv-btc.max_position": [0.01, 0.1]},
                }
            },
        )
        third = manager(narrow)
        (resumed,) = await third.resume_saved()
        assert resumed.reset == ["xv-btc.half_spread_bps = 3"]
        assert resumed.params == {"xv-btc.max_position": "0.02"}
        assert third.get("t").tunable_strategies()[0].params()["half_spread_bps"] == D(2)
        await third.shutdown()

    asyncio.run(scenario())


def test_the_restarted_message_says_what_was_reset_and_what_was_cut(tmp_path) -> None:
    config = bot_config(tmp_path)

    async def scenario() -> None:
        first = manager(config)
        await first.start("t", minutes=30)
        first.set_param("t", "half_spread_bps", D(3))
        first.start_ab("t", "half_spread_bps", D(2), D(4), block_min=1, blocks=4, washout_s=1)
        await first.shutdown()

        memory = Memory()
        bot = Bot(config, memory, sessions=manager(config))
        task = asyncio.create_task(bot.run())
        await wait_until(lambda: bot.sessions.get("t").running)
        await asyncio.sleep(0.2)
        text = "\n".join(memory.texts())
        assert "Started again after the bot restarted: t" in text
        assert "Paper accounts start from scratch" in text
        assert "xv-btc.half_spread_bps = 3" in text
        assert "A/B test of half_spread_bps was cut short at block 1/4" in text
        await bot.stop()
        await task

    asyncio.run(scenario())


def test_every_session_ends_in_runs_jsonl_and_running_ones_add_a_line_each_hour(
    tmp_path, monkeypatch
) -> None:
    from vietquant.bot import sessions as module

    monkeypatch.setattr(module, "_SUMMARY_EVERY_S", 0.3)
    config = bot_config(tmp_path)

    async def scenario() -> None:
        sessions = manager(config)
        await sessions.start("t", minutes=5)
        path = config.state_dir / "runs.jsonl"
        await wait_until(lambda: path.exists() and "hour" in path.read_text(), timeout=10)
        sessions.stop("t", reason="test")
        await sessions.get("t").task
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        assert [r["event"] for r in rows][-1] == "end" and "hour" in {r["event"] for r in rows}
        end = rows[-1]
        assert end["session"] == "t" and end["mode"] == "paper" and end["state"] == "finished"
        assert {"net", "fees", "fills", "turnover", "started", "killed"} <= set(end)
        await sessions.shutdown()

    asyncio.run(scenario())


# -- recordings on disk -------------------------------------------------------------------------


def make_run(root: Path, session: str, stamp: str, days: dict[str, int]) -> Path:
    run = root / session / stamp
    for day, size in days.items():
        folder = run / day / "run-000000-aaaa"
        folder.mkdir(parents=True)
        (folder / "quote__X.jsonl.gz").write_bytes(b"x" * size)
    return run


def test_pruning_takes_closed_day_folders_of_running_sessions_but_never_today(tmp_path) -> None:
    root = tmp_path / "recordings"
    old = make_run(root, "a", "20261201T000000Z", {"2026-12-01": 1000})
    live = make_run(
        root, "b", "20261202T000000Z", {"2026-12-02": 1000, "2026-12-03": 1000, "2026-12-04": 1000}
    )
    removed = prune_recordings(root, 2500, keep={live}, today="2026-12-04")
    assert removed == [old, live / "2026-12-02"]  # idle runs first, then the oldest closed day
    assert sorted(p.name for p in live.iterdir()) == ["2026-12-03", "2026-12-04"]
    removed = prune_recordings(root, 0, keep={live}, today="2026-12-04")
    assert removed == [live / "2026-12-03"]  # today's folder is still being written
    assert (live / "2026-12-04").exists()


def test_audit_and_study_find_the_newest_recording_on_disk_after_a_restart(tmp_path) -> None:
    config = bot_config(tmp_path)
    root = config.state_dir / "recordings" / "t"
    make_run(config.state_dir / "recordings", "t", "20261201T000000Z", {"2026-12-01": 10})
    newest = make_run(config.state_dir / "recordings", "t", "20261203T000000Z", {"2026-12-03": 10})
    make_run(config.state_dir / "recordings", "other", "20261209T000000Z", {"2026-12-09": 10})

    async def scenario() -> None:
        sessions = manager(config)
        bot = Bot(config, Memory(), sessions=sessions)
        assert sessions.last_recording("t") == newest
        assert bot._last_recording("t")[1] == newest
        running = await sessions.start("t", minutes=1)
        assert running.record_dir.parent == root
        assert sessions.last_recording("t") == newest  # the folder being written is skipped
        await sessions.shutdown()
        assert sessions.last_recording("t") == running.record_dir
        (tmp_path / "fresh").mkdir()
        empty = bot_config(tmp_path / "fresh")
        with pytest.raises(SessionError) as err:
            Bot(empty, Memory(), sessions=manager(empty))._last_recording("t")
        assert err.value.key == "no_recording"
        await bot.stop()

    asyncio.run(scenario())


# -- the health check and heartbeat -------------------------------------------------------------


def test_health_fails_when_a_running_session_gets_no_market_data(tmp_path) -> None:
    config = bot_config(tmp_path)
    now = time.time()

    def beat(feeds: Any) -> None:
        (config.state_dir).mkdir(parents=True, exist_ok=True)
        (config.state_dir / "heartbeat.json").write_text(
            json.dumps(
                {
                    "time": now,
                    "feeds": feeds,
                    "transport": {"started": now, "last_poll": now},
                }
            )
        )

    beat({"t": 20.0})
    assert health(config, now=now) is None
    beat({"t": 1200.0})
    assert "session t: no market data for 1200 s" in health(config, now=now)
    assert health(config, now=now, max_silence_s=3600) is None
    beat(None)  # a heartbeat from an older bot
    assert health(config, now=now) is None


def test_the_heartbeat_carries_each_sessions_feed_silence(tmp_path) -> None:
    config = bot_config(tmp_path)

    async def scenario() -> None:
        sessions = manager(config)
        bot = Bot(config, Memory(), sessions=sessions)
        await sessions.start("t", minutes=1)
        silence = bot._feed_silence()
        assert set(silence) == {"t"} and silence["t"] >= 0
        await sessions.shutdown()
        await bot.stop()

    asyncio.run(scenario())


# -- the monitor: now, silence, clock, idle -----------------------------------------------------


def monitor(rt: FakeRuntime, **kwargs: Any) -> SessionMonitor:
    return SessionMonitor(rt, wall=lambda: rt.now, **kwargs)  # type: ignore[arg-type]


def test_rates_and_delays_are_measured_to_now_so_a_dead_feed_reads_dead() -> None:
    rt = FakeRuntime()
    mon = monitor(rt, instruments=[HL])
    for _ in range(50):
        rt.now += S // 5
        mon._on_market(quote(rt, HL, delay_ms=7))
    assert mon.rate()[0] == pytest.approx(5.0, abs=1.5)
    assert mon.latency()["feeds"]["HYPERLIQUID"]["p50"] == pytest.approx(7.0)
    rt.now += 3600 * S  # an hour of nothing
    assert mon.rate()[0] == 0.0
    feed = mon.latency()["feeds"]["HYPERLIQUID"]
    assert feed["n"] == 0 and feed["p50"] != feed["p50"]  # no sample in the window: nan
    assert feed["age_s"] == pytest.approx(3600, abs=2)
    assert mon.max_silence_s() == pytest.approx(3600, abs=2)


def test_silence_is_one_alert_per_venue_outage_with_escalation_and_a_recovery() -> None:
    rt = FakeRuntime()
    mon = monitor(rt, instruments=[HL, "HYPERLIQUID:ETH", BN])  # BN never sends anything
    cfg = AlertConfig(silence_s=30, cooldown_s=1, idle_min=None, drawdown_usd=None)
    mon._on_market(quote(rt, HL))
    mon._on_market(quote(rt, "HYPERLIQUID:ETH"))
    assert mon.alerts(cfg) == []
    rt.now += 31 * S  # the feeds were silent for 31 s; Binance since the start
    first = mon.alerts(cfg)
    assert sorted((a.key, a.fields.get("venue")) for a in first) == [
        ("silence_venue", "BINANCE_USDM"),
        ("silence_venue", "HYPERLIQUID"),
    ]
    assert all(a.dedupe_s > 0 and not a.urgent for a in first)
    assert mon.alerts(cfg) == []  # the cooldown does not matter: one alert per outage level
    rt.now += 280 * S  # 5 min
    assert [a.kind.rsplit(":", 1)[1] for a in mon.alerts(cfg)] == ["2", "2"]
    rt.now += 1500 * S  # 30 min: escalates and is urgent
    escalated = mon.alerts(cfg)
    assert len(escalated) == 2 and all(a.urgent for a in escalated)
    mon._on_market(quote(rt, HL))
    mon._on_market(quote(rt, "HYPERLIQUID:ETH"))
    back = mon.alerts(cfg)
    assert [(a.key, a.fields["name"]) for a in back] == [("silence_back", "HYPERLIQUID")]
    assert back[0].fields["value"] == "30 min"
    assert [a.kind for a in mon.alerts(cfg)] == []  # still silent, already reported at 30 min


def test_a_silent_instrument_of_a_talking_venue_is_its_own_alert() -> None:
    rt = FakeRuntime()
    mon = monitor(rt, instruments=[HL, "HYPERLIQUID:ETH"])
    cfg = AlertConfig(silence_s=30, idle_min=None)
    rt.now += 40 * S
    mon._on_market(quote(rt, HL))
    (alert,) = mon.alerts(cfg)
    assert alert.key == "silence" and alert.fields["instrument"] == "HYPERLIQUID:ETH"
    assert alert.dedupe_s == 0


def test_a_slow_local_clock_is_reported_from_the_receive_delay_quantile() -> None:
    rt = FakeRuntime()
    mon = monitor(rt)
    cfg = AlertConfig(silence_s=None, idle_min=None, feed_delay_ms=None)
    for i in range(200):  # the host clock is 140 ms slow: delays of -60 .. -90 ms
        rt.now += S // 100
        mon._on_market(quote(rt, BN, delay_ms=-60 - (i % 30)))
        mon._on_market(quote(rt, HL, delay_ms=15))
    behind = mon.clock_behind()
    assert set(behind) == {"BINANCE_USDM"} and 85 <= behind["BINANCE_USDM"] <= 90
    (alert,) = mon.alerts(cfg)
    assert (
        alert.key == "clock"
        and alert.dedupe_s == 86_400
        and alert.fields["venue"] == "BINANCE_USDM"
    )
    assert mon.alerts(cfg) == []
    rt.now += 3 * 3600 * S
    for _ in range(100):  # still slow later in the day: no second alert
        mon._on_market(quote(rt, BN, delay_ms=-60))
    assert mon.alerts(cfg) == []
    assert mon.latency()["clock_behind_ms"]["BINANCE_USDM"] > 20
    rt.now += 24 * 3600 * S  # the next day, still slow: once more
    for _ in range(100):
        mon._on_market(quote(rt, BN, delay_ms=-60))
    assert [a.key for a in mon.alerts(cfg)] == ["clock"]


def test_ordinary_receive_delays_never_raise_the_clock_alert() -> None:
    rt = FakeRuntime()
    mon = monitor(rt)
    for i in range(300):
        rt.now += S // 100
        mon._on_market(quote(rt, BN, delay_ms=-5 + (i % 40)))  # jitter around a small offset
    assert mon.clock_behind() == {}


def test_a_session_that_stops_ordering_and_filling_raises_the_idle_alert() -> None:
    rt = FakeRuntime()
    mon = monitor(rt, instruments=[HL])
    cfg = AlertConfig(silence_s=30, idle_min=10, cooldown_s=60)
    order = {
        "client_order_id": "a",
        "instrument": HL,
        "side": Side.BUY,
        "quantity": D(1),
        "order_type": "limit",
    }

    def feed(seconds: int) -> None:
        for _ in range(seconds):
            rt.now += S
            mon._on_market(quote(rt, HL))

    feed(500)
    assert mon.alerts(cfg) == []
    mon._on_order(OrderEvent(ts_event=rt.now, ts_init=rt.now, state=OrderState.SUBMITTED, **order))
    feed(550)  # 9 min 10 s since the order
    assert mon.alerts(cfg) == []
    feed(60)
    (alert,) = mon.alerts(cfg)
    assert alert.key == "idle" and int(alert.fields["value"]) == 10
    feed(300)
    assert mon.alerts(cfg) == []  # no repeat inside the idle window
    assert mon.last_fill_age_s() is None
    rt.risk.killed = True
    feed(900)
    assert mon.alerts(cfg) == [Alert("kill", "kill", {"reason": ""}, urgent=True)]  # not "idle"


def test_idle_is_not_reported_while_a_feed_is_dead() -> None:
    rt = FakeRuntime()
    mon = monitor(rt, instruments=[HL])
    cfg = AlertConfig(silence_s=30, idle_min=10)
    rt.now += 1200 * S
    assert [a.key for a in mon.alerts(cfg)] == ["silence_venue"]  # the feed, not the strategy


def test_fills_set_the_last_fill_age() -> None:
    rt = FakeRuntime()
    mon = monitor(rt)
    f = FillEvent(
        ts_event=rt.now,
        ts_init=rt.now,
        client_order_id="c",
        instrument=HL,
        side=Side.BUY,
        price=D(100),
        quantity=D(1),
        fee=D(0),
        liquidity="maker",
    )
    mon._on_fill(f)
    rt.now += 90 * S
    assert mon.last_fill_age_s() == pytest.approx(90)


def test_a_handler_error_kill_carries_the_error_text_of_the_failing_handler() -> None:
    rt = FakeRuntime()
    mon = monitor(rt)
    mon._on_log(
        LogEvent(
            ts_event=rt.now,
            ts_init=rt.now,
            level="error",
            source="runtime",
            message="handler failed on trade: OSError: [Errno 28] No space left on device",
            data={},
        )
    )
    rt.risk.killed, rt.risk.kill_reason = True, "handler error: OSError"
    (alert,) = mon.alerts(AlertConfig(silence_s=None, idle_min=None))
    assert "No space left on device" in alert.fields["reason"]


# -- status screen ------------------------------------------------------------------------------


def test_status_shows_data_age_last_fill_and_a_slow_clock(tmp_path) -> None:
    from vietquant.bot import views

    config = bot_config(tmp_path)

    async def scenario() -> None:
        sessions = manager(config)
        session = await sessions.start("t", minutes=1)
        monitor = session.monitor
        ui = views.UI("en", silence_s=30)
        await wait_until(lambda: monitor.latency()["feeds"].get("BINANCE_USDM", {}).get("n", 0) > 5)
        text = views.status_view(session, ui)
        assert "last fill" in text and "Binance" in text and "⏰" not in text
        assert "⚠️" not in text
        monitor.last_fill_ns = 0
        assert "no fill yet" in views.status_view(session, ui)
        monitor._last_seen["BINANCE_USDM:BTCUSDT"] = time.time_ns() - 400 * S
        monitor._last_seen["HYPERLIQUID:BTC"] = time.time_ns() - 400 * S
        old = views.status_view(session, ui)
        assert "⚠️" in old and "data 7 min ago" in old
        await sessions.shutdown()

    asyncio.run(scenario())


# -- check: tunable bounds against risk limits --------------------------------------------------


def checked_node(**risk: Any) -> dict[str, Any]:
    return node_config(risk=risk)


def test_tunable_bounds_above_the_risk_caps_are_warned_about() -> None:
    tunable = {
        "xv-btc.max_position": (D("0.01"), D("0.147")),
        "xv-btc.quote_size": (D("0.001"), D("0.05")),
        "half_spread_bps": (D(1), D(10)),
    }
    node = checked_node(max_position_by_instrument={HL: "0.00735"}, max_order_notional="75")
    found = tunable_warnings(node, tunable)
    assert len(found) == 1 and "xv-btc.max_position" in found[0] and "0.00735" in found[0]
    both = tunable_warnings(node, tunable, {HL: D("50000")})
    assert len(both) == 2 and "xv-btc.quote_size" in both[1] and "2500 USD" in both[1]
    assert tunable_warnings(node, tunable, {HL: D("1000")})[1:] == []  # 50 USD is under 75
    other = {"eth.max_position": (D(1), D(100))}
    assert tunable_warnings(node, other) == []  # not this strategy's parameter
    ok = checked_node(max_position_by_instrument={HL: "1"})
    assert tunable_warnings(ok, tunable) == []


def test_bot_check_prints_the_warnings_and_the_session_carries_them(tmp_path, capsys) -> None:
    from vietquant.cli.main import main

    (tmp_path / "node.json").write_text(
        json.dumps(node_config(risk={"max_position_by_instrument": {HL: "0.02"}}))
    )
    bot = {
        "users": {"42": "admin"},
        "state_dir": str(tmp_path / "state"),
        "sessions": {"t": {"config": "node.json", "tunable": {"xv-btc.max_position": [0.01, 0.1]}}},
    }
    (tmp_path / "bot.json").write_text(json.dumps(bot))
    assert main(["bot", "check", str(tmp_path / "bot.json")]) == 0
    out = capsys.readouterr().out
    assert "session t: warning: tunable xv-btc.max_position may be set up to 0.1" in out
    config = BotConfig.load(tmp_path / "bot.json")
    assert len(config.sessions["t"].warnings) == 1


class FakeVenues:
    """Loopback stand-in for the keyless REST hosts of Hyperliquid (``POST /info``) and Binance
    USD-M (``GET /fapi/v1/...``), answering with the venues' documented payload shapes."""

    def __init__(self, hl_mid: str, bn_mid: str) -> None:
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

        hl_bid, hl_ask = D(hl_mid) - 1, D(hl_mid) + 1
        bn_bid, bn_ask = D(bn_mid) - 1, D(bn_mid) + 1
        self.requests: list[str] = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def _send(self, payload: Any) -> None:
                raw = json.dumps(payload).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def do_POST(self) -> None:
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                outer.requests.append(f"hyperliquid {body['type']}")
                universe = [{"name": "BTC", "szDecimals": 5, "maxLeverage": 40}]
                if body["type"] == "meta":
                    self._send({"universe": universe})
                elif body["type"] == "l2Book":
                    level = lambda px: {"px": str(px), "sz": "1.5", "n": 3}  # noqa: E731
                    self._send(
                        {
                            "coin": "BTC",
                            "time": 1_796_703_152_851,
                            "levels": [[level(hl_bid)], [level(hl_ask)]],
                        }
                    )
                elif body["type"] == "metaAndAssetCtxs":
                    ctx = {
                        "funding": "0.0000125",
                        "markPx": hl_mid,
                        "oraclePx": hl_mid,
                        "openInterest": "100",
                    }
                    self._send([{"universe": universe}, [ctx]])
                else:
                    self.send_error(400)

            def do_GET(self) -> None:
                outer.requests.append(f"binance {self.path.split('?')[0]}")
                if self.path.startswith("/fapi/v1/ticker/bookTicker"):
                    self._send(
                        {
                            "symbol": "BTCUSDT",
                            "bidPrice": str(bn_bid),
                            "bidQty": "2",
                            "askPrice": str(bn_ask),
                            "askQty": "3",
                            "time": 1_796_703_152_851,
                        }
                    )
                elif self.path.startswith("/fapi/v1/premiumIndex"):
                    self._send(
                        {
                            "symbol": "BTCUSDT",
                            "markPrice": bn_mid,
                            "indexPrice": bn_mid,
                            "lastFundingRate": "0.0001",
                            "nextFundingTime": 1_796_716_800_000,
                            "time": 1_796_703_152_851,
                        }
                    )
                else:
                    self.send_error(404)

            def log_message(self, *args: Any) -> None:
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server.server_address[1]}"

    def __enter__(self) -> FakeVenues:
        self.thread.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        self.server.shutdown()
        self.server.server_close()


@pytest.mark.parametrize(
    ("hl_mid", "notional_warned"), [("50000", True), ("1000", False)], ids=["rich", "cheap"]
)
def test_bot_check_online_sizes_the_notional_warning_with_the_fetched_mids(
    tmp_path, capsys, hl_mid, notional_warned
) -> None:
    from vietquant.cli.bot import _check, _mids

    (tmp_path / "node.json").write_text(json.dumps(node_config(risk={"max_order_notional": "75"})))
    # 75 USD cap: a quote_size of 0.05 BTC stays under it only at a mid of 1500 or less
    tunable = {"xv-btc.quote_size": [0.001, 0.05]}
    bot = {
        "users": {"42": "admin"},
        "state_dir": str(tmp_path / "state"),
        "sessions": {"t": {"config": "node.json", "tunable": tunable}},
    }
    with FakeTelegram() as telegram, FakeVenues(hl_mid, "60010") as venues:
        bot["telegram"] = {"api_base": telegram.base}
        (tmp_path / "bot.json").write_text(json.dumps(bot))
        config = BotConfig.load(tmp_path / "bot.json")
        urls = {"hyperliquid": venues.url, "binance": venues.url}
        assert _mids(config.sessions["t"], urls) == {HL: D(hl_mid), BN: D("60010")}
        capsys.readouterr()
        assert _check(config, TOKEN, True, rest_urls=urls) == 0
        assert {"hyperliquid l2Book", "binance /fapi/v1/ticker/bookTicker"} <= set(venues.requests)
    out = capsys.readouterr().out
    warnings = [line for line in out.splitlines() if "xv-btc.quote_size" in line]
    if notional_warned:
        assert len(warnings) == 1
        assert f"about 2500 USD at {HL} {hl_mid}" in warnings[0]
    else:
        assert warnings == []
    assert "bot: @" in out  # the Telegram getMe of --online still ran


# -- research jobs: limits ----------------------------------------------------------------------


@pytest.mark.parametrize("how", ["timeout", "cancel"])
def test_a_stopped_research_job_takes_its_whole_process_group_with_it(tmp_path, how) -> None:
    from vietquant.bot.research import Jobs

    pid_file = tmp_path / "grandchild.pid"
    python = tmp_path / "python"  # a "job" that starts a grandchild and waits for it
    python.write_text(f"#!/bin/sh\nsleep 300 &\necho $! > {pid_file}\nwait\n")
    python.chmod(0o755)

    async def scenario() -> None:
        done: list[Any] = []
        timeout = 1.5 if how == "timeout" else 300.0
        jobs = Jobs(tmp_path / "jobs", timeout_s=timeout, python=str(python), on_done=done.append)
        job = jobs.submit("slow", ["x"], chat=1, user=1)
        await wait_until(lambda: pid_file.exists() and pid_file.read_text().strip())
        pid = int(pid_file.read_text())
        if how == "cancel":
            assert jobs.cancel(job.id)
        await job.task
        assert done[0].state == ("timeout" if how == "timeout" else "cancelled")
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                return
            await asyncio.sleep(0.05)
        raise AssertionError("the grandchild survived")

    asyncio.run(scenario())


def test_the_child_wrapper_lowers_priority_and_caps_memory_then_runs_vietquant(tmp_path) -> None:
    root = Path(__file__).resolve().parents[1]
    env = {**os.environ, "PYTHONPATH": str(root / "src")}
    code = (
        "import os, resource; from vietquant.bot import _child; _child.apply_limits(900);"
        "print(os.nice(0), resource.getrlimit(resource.RLIMIT_AS)[0])"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, env=env, check=True
    ).stdout.split()
    assert int(out[0]) >= 10
    if sys.platform == "linux":
        assert int(out[1]) == 900 * 1024 * 1024
    run = subprocess.run(
        [sys.executable, "-m", "vietquant.bot._child", "0", "bot", "check", "--help"],
        capture_output=True,
        text=True,
        env=env,
    )
    assert run.returncode == 0 and "usage: vietquant bot check" in run.stdout


def test_the_child_wrapper_reports_limits_the_platform_refuses_then_runs(
    monkeypatch, capsys
) -> None:
    import resource

    from vietquant.bot import _child

    def refuse_nice(increment: int) -> int:
        raise PermissionError(1, "Operation not permitted")

    def refuse_limit(kind: int, limits: tuple[int, int]) -> None:
        raise ValueError("current limit exceeds maximum limit")  # what macOS raises

    ran: list[list[str]] = []
    monkeypatch.setattr(sys, "argv", list(sys.argv))  # main() replaces it
    monkeypatch.setattr(os, "nice", refuse_nice)
    monkeypatch.setattr(resource, "setrlimit", refuse_limit)
    monkeypatch.setattr(_child.runpy, "run_module", lambda *a, **k: ran.append(list(sys.argv)))
    _child.main(["768", "bot", "check", "--help"])
    lines = capsys.readouterr().out.splitlines()
    assert lines == [
        "note: priority not lowered (PermissionError: [Errno 1] Operation not permitted)",
        "note: memory limit of 768 MB not applied (ValueError: current limit exceeds maximum "
        "limit); only the container's own limit, if any, bounds this job",
    ]
    assert ran == [["vietquant", "bot", "check", "--help"]]  # the job still runs
    assert _child.apply_limits(0) == ["priority not lowered (PermissionError: [Errno 1] "
                                      "Operation not permitted)"]  # fmt: skip


# -- the node syncs its recording while it runs; config keys ---------------------------------


def test_a_running_session_keeps_its_recording_readable_without_a_clean_close(tmp_path) -> None:
    import gzip

    config = bot_config(tmp_path)

    async def scenario() -> None:
        sessions = manager(config)
        session = await sessions.start("t", minutes=5)
        recorder = session.node._recorder
        recorder._sync_every_s = 0.1  # the node's supervisor ticks it; shrink the 5 s interval
        recorder._next_sync = 0.0
        await asyncio.sleep(1.0)
        files = sorted(session.record_dir.rglob("*.jsonl.gz"))
        assert files and all(f.parent.name.startswith("run-") for f in files)
        for file in files:  # complete gzip members with trailers, though the node still runs
            lines = gzip.decompress(file.read_bytes()).splitlines()
            assert lines and all(line.startswith(b"{") and line.endswith(b"}") for line in lines)
        await sessions.shutdown()

    asyncio.run(scenario())


def test_new_config_keys_are_parsed_and_bad_ones_refused(tmp_path) -> None:
    config = bot_config(
        tmp_path,
        alerts={"idle_min": 5, "stall_s": None, "min_free_gb": 0.5},
        research={"max_memory_mb": None, "timeout_s": 60},
    )
    assert (config.alerts.idle_min, config.alerts.stall_s, config.alerts.min_free_gb) == (
        5.0,
        None,
        0.5,
    )
    assert config.research_max_memory_mb is None
    default = bot_config(tmp_path)
    assert (default.alerts.idle_min, default.alerts.stall_s, default.alerts.min_free_gb) == (
        30.0,
        30.0,
        2.0,
    )
    assert default.research_max_memory_mb == 768.0
    from vietquant.bot.config import BotConfigError

    with pytest.raises(BotConfigError, match="research.max_memory_mb"):
        bot_config(tmp_path, research={"max_memory_mb": 1})
    with pytest.raises(BotConfigError, match="alerts.min_free_gb"):
        bot_config(tmp_path, alerts={"min_free_gb": -1})


def test_bot_health_cli_takes_a_silence_limit(tmp_path, capsys) -> None:
    from vietquant.cli.main import main

    config = bot_config(tmp_path)
    (tmp_path / "bot.json").write_text(
        json.dumps({"users": {"42": "admin"}, "state_dir": str(config.state_dir)})
    )
    now = time.time()
    config.state_dir.mkdir(parents=True, exist_ok=True)
    (config.state_dir / "heartbeat.json").write_text(
        json.dumps(
            {
                "time": now,
                "feeds": {"t": 900.0},
                "transport": {"started": now, "last_poll": now},
            }
        )
    )
    assert main(["bot", "health", str(tmp_path / "bot.json")]) == 1
    assert "no market data for 900 s" in capsys.readouterr().out
    assert main(["bot", "health", str(tmp_path / "bot.json"), "--max-silence", "1000"]) == 0


def test_run_by_hand_starts_from_the_config_and_clears_the_saved_set_values(tmp_path) -> None:
    config = bot_config(tmp_path)

    async def scenario() -> None:
        first = manager(config)
        await first.start("t", minutes=30)
        first.set_param("t", "half_spread_bps", D(3))
        await asyncio.sleep(0.5)  # the node is up
        first.pause("t", by="42")
        await first.shutdown()
        saved = json.loads((config.state_dir / "sessions.json").read_text())["t"]
        assert saved["held"] == "paused" and saved["params"] == {"xv-btc.half_spread_bps": "3"}

        second = manager(config)
        session = await second.start("t", minutes=30, by="42", rearm_by="telegram:42")
        strategy = session.tunable_strategies()[0]
        assert strategy.params()["half_spread_bps"] == D(2)  # the config's value, not 3
        assert "params" not in json.loads((config.state_dir / "sessions.json").read_text())["t"]
        await second.shutdown()

        third = manager(config)
        (resumed,) = await third.resume_saved()
        assert resumed.params == {} and resumed.reset == []
        await third.shutdown()

    asyncio.run(scenario())
