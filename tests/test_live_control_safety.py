"""Who may undo a stop, and what research jobs may see: the bot's re-arm permission (apart from
the trading roles, audited before it acts), the allowlisted environment of research jobs, lost
audit lines, the bot's emergency signal, and the CLI reset that writes its audit line first.
Local fakes only: no broker, no network, no credentials."""

from __future__ import annotations

import argparse
import asyncio
import dataclasses
import json
from pathlib import Path
from typing import Any

import pytest
from test_bot import Memory, bot_config, manager, message, press, say, wait_until

from vietquant.bot.config import BotConfigError
from vietquant.bot.core import Bot
from vietquant.bot.research import Jobs, child_env
from vietquant.runtime.killswitch import Code, KillState, audit_path, read_state, write_state

# -- research jobs ------------------------------------------------------------------------------


def test_research_jobs_get_no_broker_key_chat_token_or_mainnet_switch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    environ = {
        "PATH": "/usr/bin:/bin",
        "HOME": "/home/q",
        "LC_ALL": "C.UTF-8",
        "VIETQUANT_PROFILE": "default",
        "VIETQUANT_ALLOW_MAINNET": "1",
        "VIETQUANT_LLM_BASE_URL": "https://private.invalid",
        "VIETQUANT_ACCESS": "session-value",
        "VIETQUANT_LLM_API_KEY": "llm-secret",
        "VIETQUANT_SERVER_TOKENS": "a:b",
        "HYPERLIQUID_MAINNET_PRIVATE_KEY": "0xkey",
        "X_PRIVATE_KEY": "abc",
        "SSI_CONSUMER_SECRET": "s",
        "VQ_TELEGRAM_TOKEN": "chat-secret",
        "HTTPS_PROXY": "http://user:pw@proxy",
        "DATA_VENDOR_KEY": "vendor",
    }
    env = child_env(environ, allow=["DATA_VENDOR_KEY"], hide=["VQ_TELEGRAM_TOKEN"])
    assert env == {
        "PATH": "/usr/bin:/bin",
        "HOME": "/home/q",
        "LC_ALL": "C.UTF-8",
        "VIETQUANT_PROFILE": "default",
        "DATA_VENDOR_KEY": "vendor",  # named in research.env: the operator's decision
    }
    listed = child_env(
        environ, allow=["VQ_TELEGRAM_TOKEN", "VIETQUANT_ALLOW_MAINNET"], hide=["VQ_TELEGRAM_TOKEN"]
    )
    assert "VIETQUANT_ALLOW_MAINNET" not in listed
    assert "VQ_TELEGRAM_TOKEN" not in listed  # the chat token never goes, even when listed

    python = tmp_path / "python"  # stands in for the interpreter: prints what it can see
    python.write_text('#!/bin/sh\necho "${X_PRIVATE_KEY:-absent} ${VIETQUANT_ALLOW_MAINNET:-no}"\n')
    python.chmod(0o755)

    async def scenario() -> None:
        done: list[Any] = []
        jobs = Jobs(tmp_path / "jobs", python=str(python), on_done=done.append)
        job = jobs.submit("leak?", ["ask", "x"], chat=1, user=1)
        await job.task
        assert done[0].state == "done", done[0].stderr
        assert done[0].stdout.strip() == "absent no"

    monkeypatch.setenv("X_PRIVATE_KEY", "abc")
    monkeypatch.setenv("VIETQUANT_ALLOW_MAINNET", "1")
    asyncio.run(scenario())


@pytest.mark.parametrize(
    ("change", "problem"),
    [
        ({"rearm_users": ["99"]}, "not listed in users"),
        ({"rearm_users": "42"}, "must list"),
        ({"research": {"env": ["VQ_TELEGRAM_TOKEN"]}}, "chat token"),
        ({"research": {"env": ["VIETQUANT_ALLOW_MAINNET"]}}, "MAINNET"),
        ({"research": {"env": ["NOT-A-NAME"]}}, "environment variable names"),
    ],
)
def test_the_rearm_and_research_env_settings_are_checked(tmp_path, change, problem) -> None:
    with pytest.raises(BotConfigError, match=problem):
        bot_config(tmp_path, **change)


# -- the re-arm permission -------------------------------------------------------------------------


def relabel(bot: Bot, mode: str) -> None:
    """Label session ``t`` with ``mode`` (only the permission checks read it while it runs)."""
    session = bot.sessions.get("t")
    config = {**session.spec.config, "mode": mode}
    session.spec = dataclasses.replace(session.spec, config=config)


def test_rearm_is_a_permission_of_its_own_and_is_audited_first(tmp_path: Path) -> None:
    config = bot_config(tmp_path, rearm_users=["7"])  # 7 is a viewer: re-arms, never trades
    audit = config.state_dir / "killswitch" / "t.audit.jsonl"

    async def scenario() -> None:
        memory = Memory()
        bot = Bot(config, memory, sessions=manager(config))
        await say(bot, message("/run t 2"), settle=0.5)
        await wait_until(lambda: bot.sessions.get("t").running)
        relabel(bot, "testnet")
        node = bot.sessions.get("t").node
        await say(bot, message("/pause", user=8))  # cutting risk: anyone who trades
        assert node.runtime.risk.killed

        for user in (8, 42):  # a trader, and an admin left out of rearm_users
            await say(bot, message("/resume", user=user))
            assert "re-arm permission" in memory.last(), user
            assert node.runtime.risk.killed
        assert '"rearm"' not in audit.read_text()

        await say(bot, message("/resume", user=7))  # the risk officer: asks, then acts
        await say(bot, press(memory.nonce(), user=7), settle=0.2)
        assert not node.runtime.risk.killed
        rearm = [json.loads(x) for x in audit.read_text().splitlines()][-1]
        assert (rearm["action"], rearm["by"]) == ("rearm", "telegram:7")

        for command in ("/run t", "/set half_spread_bps 3", "/pause"):  # nothing else
            await say(bot, message(command, user=7))
            assert "viewer" in memory.last(), command
        await bot.stop()

    asyncio.run(scenario())


def test_run_of_a_session_whose_switch_is_armed_is_a_rearm(tmp_path: Path) -> None:
    config = bot_config(tmp_path)

    async def scenario() -> None:
        memory = Memory()
        bot = Bot(config, memory, sessions=manager(config))
        await say(bot, message("/run t 2"), settle=0.5)
        await wait_until(lambda: bot.sessions.get("t").running)
        await say(bot, message("/pause", user=8))
        await say(bot, message("/stop t", user=8))
        await wait_until(lambda: not bot.sessions.get("t").running)
        assert bot.sessions.kill_armed("t") is not None  # paused, then stopped: still armed

        relabel(bot, "testnet")  # a trader may not re-arm a testnet session by starting it again
        await say(bot, message("/run t", user=8), settle=0.3)
        assert "re-arm permission" in memory.last() and not bot.sessions.get("t").running
        assert bot.sessions.kill_armed("t") is not None

        relabel(bot, "paper")  # a trader may re-arm a paper session: audited first
        await say(bot, message("/run t 2", user=8), settle=0.5)
        await wait_until(lambda: bot.sessions.get("t").running)
        assert bot.sessions.kill_armed("t") is None
        lines = (config.state_dir / "killswitch" / "t.audit.jsonl").read_text().splitlines()
        rearm = json.loads(lines[-1])
        assert (rearm["action"], rearm["by"], rearm["reason"]) == ("rearm", "telegram:8", "/run")
        await bot.stop()

    asyncio.run(scenario())


def test_a_lost_audit_line_is_counted_and_alerted(tmp_path: Path) -> None:
    config = bot_config(tmp_path)

    async def scenario() -> None:
        memory = Memory()
        bot = Bot(config, memory, sessions=manager(config))
        bot._audit._file.close()  # the disk went away under the log
        await say(bot, message("/ping"))
        await say(bot, message("/ping"))
        assert bot.stats.audit_errors == 2
        alerts = [t for t in memory.texts() if "audit.jsonl could not be written" in t]
        assert len(alerts) == len(config.alert_chats)  # once, not once per lost line
        await bot.stop()

    asyncio.run(scenario())


def test_sigusr1_pauses_every_running_session_and_holds_it(tmp_path: Path) -> None:
    config = bot_config(tmp_path)

    async def scenario() -> None:
        memory = Memory()
        bot = Bot(config, memory, sessions=manager(config))
        await say(bot, message("/run t 2"), settle=0.5)
        await wait_until(lambda: bot.sessions.get("t").running)
        bot.on_signal_kill()
        session = bot.sessions.get("t")
        assert session.running and session.node.runtime.risk.killed  # stopped trading, not dead
        assert bot.sessions.held("t") == "paused"
        assert session.node.runtime.kill_code == Code.MANUAL
        await bot.stop()

    asyncio.run(scenario())


# -- the CLI reset -----------------------------------------------------------------------------


def cli(argv: list[str]) -> int:
    from vietquant.cli.live import add_live_parser, run_live

    parser = argparse.ArgumentParser(prog="vietquant")
    add_live_parser(parser.add_subparsers(dest="command", required=True))
    return run_live(parser.parse_args(argv))


def test_cli_reset_writes_its_audit_line_before_it_clears_anything(tmp_path, capsys) -> None:
    path = tmp_path / "node.json"
    path.write_text(json.dumps({"name": "grid", "mode": "testnet"}))
    state_file = tmp_path / "vietquant-killswitch-grid.json"
    write_state(state_file, KillState(True, Code.DAILY_LOSS, "loss limit", 1))
    assert cli(["live", "kill", str(path), "--status"]) == 3
    assert "ARMED [daily_loss] loss limit" in capsys.readouterr().out

    blocked = audit_path(state_file, None)
    blocked.mkdir()  # the audit line cannot be written
    assert cli(["live", "kill", str(path), "--reset", "--reason", "checked"]) == 1
    assert "the switch stays armed" in capsys.readouterr().err
    assert read_state(state_file).armed

    blocked.rmdir()
    assert cli(["live", "kill", str(path), "--reset", "--reason", "checked"]) == 0
    assert not read_state(state_file).armed
    entry = json.loads(blocked.read_text())
    assert entry["by"].startswith("cli") and entry["reason"] == "checked"
    assert entry["code"] == Code.DAILY_LOSS


def test_cli_reset_clears_no_state_file_while_a_request_file_stays(
    tmp_path, capsys, monkeypatch
) -> None:
    path = tmp_path / "node.json"
    path.write_text(json.dumps({"name": "grid", "mode": "testnet"}))
    state_file = tmp_path / "vietquant-killswitch-grid.json"
    write_state(state_file, KillState(True, Code.MANUAL, "operator", 1))
    shared_request = tmp_path / "vietquant-kill"  # the directory-wide file of an earlier version
    shared_request.write_text("old script")
    real_unlink = Path.unlink

    def unlink(target: Path, missing_ok: bool = False) -> None:
        if target == shared_request:
            raise PermissionError(13, "Permission denied", str(target))
        real_unlink(target, missing_ok=missing_ok)

    with monkeypatch.context() as patched:
        patched.setattr(Path, "unlink", unlink)
        assert cli(["live", "kill", str(path), "--reset", "--reason", "checked"]) == 1
    assert "the switch stays armed" in capsys.readouterr().err
    assert read_state(state_file).armed and shared_request.exists()

    assert cli(["live", "kill", str(path), "--reset", "--reason", "checked"]) == 0
    out = capsys.readouterr().out
    assert f"files of an earlier version cleared: {shared_request}" in out
    assert not read_state(state_file).armed and not shared_request.exists()
