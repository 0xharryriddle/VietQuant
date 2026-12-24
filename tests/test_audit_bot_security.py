"""Regression tests for the bot security audit: per-strategy limits, live flatten, setup mode,
commands for other bots, the research queue, the audit log, absurd numbers, and buttons."""

from __future__ import annotations

import asyncio
import dataclasses
import json
import time
from decimal import Decimal as D
from pathlib import Path

import pytest
from test_bot import Memory, bot_config, manager, message, node_config, press, say, wait_until

from vietquant.bot.config import BotConfig, BotConfigError
from vietquant.bot.core import Bot, Context, _AuditLog, _decimal, _Usage
from vietquant.bot.research import Job
from vietquant.bot.text import Raw, split, t


def run(coro) -> None:
    asyncio.run(coro)


def test_a_strategy_limit_holds_when_the_command_names_no_strategy(tmp_path: Path) -> None:
    config = bot_config(
        tmp_path,
        sessions={
            "t": {
                "config": "node.json",
                "tunable": {"max_position": [0.01, 4.9], "xv-btc.max_position": [0.01, 0.1]},
            }
        },
    )

    async def scenario() -> None:
        memory = Memory()
        bot = Bot(config, memory, sessions=manager(config))
        await say(bot, message("/run t 2"), settle=0.5)
        await say(bot, message("/set max_position 4.9"))
        assert "0.1" in memory.last() and not any(
            o["buttons"] and o["buttons"][0][0][1].startswith("y:") for o in memory.out
        )
        strategy = bot.sessions.get("t").tunable_strategies()[0]
        assert strategy.params()["max_position"] == D("0.05")
        await bot.stop()

    run(scenario())


def test_a_trader_may_not_flatten_a_live_session(tmp_path: Path) -> None:
    config = bot_config(tmp_path)

    async def scenario() -> None:
        memory = Memory()
        bot = Bot(config, memory, sessions=manager(config))
        await say(bot, message("/run t 2"), settle=0.5)
        session = bot.sessions.get("t")
        live = {**session.spec.config, "mode": "live"}
        session.spec = dataclasses.replace(session.spec, config=live)
        await say(bot, message("/flatten t", user=8))
        assert "admin" in memory.last()
        assert not any(o["buttons"] for o in memory.out if o["chat"] == 8)
        await bot.stop()

    run(scenario())


def test_setup_mode_runs_no_command_even_for_configured_users(tmp_path: Path) -> None:
    (tmp_path / "node.json").write_text(json.dumps(node_config()))
    config = bot_config(tmp_path)

    async def scenario() -> None:
        memory = Memory()
        bot = Bot(config, memory, sessions=manager(config), setup=True)
        await say(bot, message("/run t"), settle=0.3)
        await say(bot, message("/ping"))
        assert memory.out == []
        await say(bot, press("a:run:t"), settle=0.3)
        assert bot.sessions.get("t").state != "running"
        await say(bot, message("/whoami"))
        assert "42" in memory.last()
        await bot.stop()

    run(scenario())


def test_commands_addressed_to_another_bot_are_ignored(tmp_path: Path) -> None:
    config = bot_config(tmp_path, group_chats=[-100])

    async def scenario() -> None:
        memory = Memory()
        memory.me = {"username": "VQ_bot"}
        bot = Bot(config, memory, sessions=manager(config))
        await say(bot, message("/ping@other_bot", chat=-100))
        assert memory.out == []
        await say(bot, message("/ping@vq_BOT", chat=-100))
        assert "pong" in memory.last()
        await bot.stop()

    run(scenario())


def test_the_research_queue_has_a_cap_per_user_and_in_total(tmp_path: Path) -> None:
    config = bot_config(tmp_path)

    async def scenario() -> None:
        memory = Memory()
        bot = Bot(config, memory, sessions=manager(config))
        for i in (1, 2):
            bot.jobs.jobs[i] = Job(i, "x", [], chat=7, user=7, workdir=tmp_path)
        ctx = Context(bot, 7, "viewer", 7, "ask", ["q"], "q", int(time.time()))
        bot._job(ctx, "ask", ["ask", "q"])
        await asyncio.sleep(0.05)
        assert "queue is full" in memory.last() and len(bot.jobs.jobs) == 2
        for i in range(3, 21):
            bot.jobs.jobs[i] = Job(i, "x", [], chat=8, user=1000 + i, workdir=tmp_path)
        ctx = Context(bot, 42, "admin", 42, "ask", ["q"], "q", int(time.time()))
        bot._job(ctx, "ask", ["ask", "q"])
        await asyncio.sleep(0.05)
        assert "queue is full" in memory.last() and len(bot.jobs.jobs) == 20
        await bot.stop()

    run(scenario())


def test_the_audit_log_rotates_while_it_runs(tmp_path: Path) -> None:
    path = tmp_path / "audit.jsonl"
    log = _AuditLog(path, max_bytes=1000)
    for _ in range(50):
        log.write("x" * 99 + "\n")
    log.close()
    assert path.stat().st_size <= 1100
    assert path.with_name("audit.jsonl.1").stat().st_size <= 1100
    assert len(list(tmp_path.iterdir())) == 2


@pytest.mark.parametrize("text", ["1e-999999", "1e40", "-1E19"])
def test_numbers_with_absurd_exponents_are_refused(text: str) -> None:
    with pytest.raises(_Usage):
        _decimal(text)


def test_ordinary_numbers_still_parse() -> None:
    assert _decimal("0,5") == D("0.5")
    assert _decimal("0E-999999") == 0
    assert _decimal("1e-8") == D("1e-8")


@pytest.mark.parametrize("bound", ["NaN", "Infinity", "-inf"])
def test_tunable_bounds_must_be_finite(tmp_path: Path, bound: str) -> None:
    with pytest.raises(BotConfigError, match="finite"):
        bot_config(tmp_path, sessions={"t": {"config": "node.json", "tunable": {"x": [0, bound]}}})


def test_a_relative_config_path_resolves_to_an_absolute_session_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "node.json").write_text(json.dumps(node_config()))
    (tmp_path / "bot.json").write_text(
        json.dumps(
            {
                "users": {"42": "admin"},
                "state_dir": "state",
                "sessions": {"t": {"config": "node.json"}},
            }
        )
    )
    monkeypatch.chdir(tmp_path)
    config = BotConfig.load("bot.json")
    assert config.sessions["t"].path.is_absolute()


# -- buttons --------------------------------------------------------------------------------------


def test_screen_buttons_edit_in_place_and_keep_the_keyboard(tmp_path: Path) -> None:
    config = bot_config(tmp_path)

    async def scenario() -> None:
        memory = Memory()
        bot = Bot(config, memory, sessions=manager(config))
        await say(bot, message("/run t 2"), settle=0.5)
        await wait_until(lambda: bot.sessions.get("t").monitor.pnl()["fills"] >= 1)
        for code in ("pnl", "pos", "lat", "mk", "ord", "fil", "par", "lead", "st"):
            n = len(memory.out)
            await say(bot, press(f"v:{code}:t", user=7))
            ops = [o["op"] for o in memory.out[n:]]
            assert sorted(ops) == ["answer", "edit"], (code, ops)
            edit = memory.out[n + ops.index("edit")]
            assert edit["id"] == 9 and edit["buttons"], code
        # a viewer's keyboard has no control buttons
        datas = [b[1] for row in edit["buttons"] for b in row]
        assert not any(d.startswith("a:") for d in datas)
        await bot.stop()

    run(scenario())


def test_action_buttons_go_through_roles_and_confirmation(tmp_path: Path) -> None:
    config = bot_config(tmp_path)

    async def scenario() -> None:
        memory = Memory()
        bot = Bot(config, memory, sessions=manager(config))
        boot = bot.boot  # the buttons this bot process draws carry it
        await say(bot, press(f"a:run:t:{boot}", user=7), settle=0.3)  # a viewer may not start it
        assert bot.sessions.get("t").state != "running"
        assert "viewer" in memory.last()
        await say(bot, press(f"a:run:t:{boot}", user=42), settle=0.3)  # paper: starts at once
        await wait_until(lambda: bot.sessions.get("t").running)
        await say(bot, press(f"a:pause:t:{boot}", user=8), settle=0.2)
        assert bot.sessions.get("t").node.runtime.risk.killed
        await say(bot, press(f"a:resume:t:{boot}", user=8), settle=0.2)  # asks first
        assert bot.sessions.get("t").node.runtime.risk.killed
        await say(bot, press(memory.nonce(), user=8), settle=0.2)
        assert not bot.sessions.get("t").node.runtime.risk.killed
        await say(bot, press("a:flatten:t", user=42))  # not a button action
        await say(bot, press("v:st:nope", user=42))  # unknown session
        audit = (config.state_dir / "audit.jsonl").read_text()
        assert "flatten" not in audit
        await bot.stop()

    run(scenario())


def test_buttons_pressed_in_an_unlisted_chat_do_nothing(tmp_path: Path) -> None:
    config = bot_config(tmp_path)

    async def scenario() -> None:
        memory = Memory()
        bot = Bot(config, memory, sessions=manager(config))
        update = press("a:run:t")
        update["callback_query"]["message"]["chat"] = {"id": -5, "type": "group"}
        await say(bot, update, settle=0.3)
        assert bot.sessions.get("t").state != "running"
        assert [o["op"] for o in memory.out] == ["answer"]
        assert bot.stats.strangers == 1
        await bot.stop()

    run(scenario())


# -- text -----------------------------------------------------------------------------------------


def test_raw_fields_are_not_escaped_but_plain_ones_are() -> None:
    text = t("en", "confirm", what=Raw("<b>/set</b>"), ttl=30)
    assert "<b>/set</b>" in text
    text = t("en", "confirm", what="<b>", ttl=30)
    assert "&lt;b&gt;" in text


def test_split_balances_blockquotes_and_never_cuts_an_entity() -> None:
    body = "<blockquote expandable>" + "a &amp; b " * 900 + "</blockquote>"
    parts = split(body, limit=1000)
    assert len(parts) > 1
    for part in parts:
        assert len(part) <= 1000
        assert part.count("<blockquote expandable>") == part.count("</blockquote>")
        assert "&am\n" not in part and not part.rstrip().endswith(("&", "&a", "&am", "&amp"))
