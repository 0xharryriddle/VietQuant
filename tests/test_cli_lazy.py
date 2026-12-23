"""The CLI imports a command's module only when that command is selected."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys

import pytest

from vietquant.cli import parser as cli_parser


def _choices(parser: argparse.ArgumentParser) -> dict[str, argparse.ArgumentParser]:
    action = next(a for a in parser._actions if isinstance(a, argparse._SubParsersAction))
    return action.choices


def _helps(parser: argparse.ArgumentParser) -> dict[str, str | None]:
    action = next(a for a in parser._actions if isinstance(a, argparse._SubParsersAction))
    return {a.dest: a.help for a in action._choices_actions}


@pytest.fixture(scope="module")
def full() -> argparse.ArgumentParser:
    return cli_parser.build_parser()


def test_table_names_and_help_match_the_fully_built_parser(full: argparse.ArgumentParser) -> None:
    helps = _helps(full)
    assert set(cli_parser._COMMANDS) <= set(_choices(full))
    for name, entry in cli_parser._COMMANDS.items():
        assert helps[name] == entry.help, name


def test_help_lists_the_main_commands_first(full: argparse.ArgumentParser) -> None:
    names = list(_helps(full))
    assert names[:3] == ["lab", "live", "data"]
    assert names.index("trapbench") < names.index("doctor") < names.index("store-init")


def test_video_help_describes_an_editing_kit_not_an_encoded_video(
    full: argparse.ArgumentParser,
) -> None:
    assert "editing kit" in (_helps(full)["video"] or "")
    assert "mp4" not in full.format_help()


def test_help_listing_is_identical_without_importing_any_command(
    full: argparse.ArgumentParser,
) -> None:
    assert cli_parser.build_parser([]).format_help() == full.format_help()


@pytest.mark.parametrize("name", list(cli_parser._COMMANDS))
def test_a_selected_command_is_defined_exactly_as_in_the_full_parser(
    full: argparse.ArgumentParser, name: str
) -> None:
    lazy = _choices(cli_parser.build_parser([name]))
    assert lazy[name].format_help() == _choices(full)[name].format_help()


def test_feed_gets_both_its_recorder_and_its_signal_subcommands(
    full: argparse.ArgumentParser,
) -> None:
    lazy = _choices(cli_parser.build_parser(["feed"]))["feed"]
    sub = next(a for a in lazy._actions if isinstance(a, argparse._SubParsersAction))
    assert {"record", "tail", "init", "publish", "verify"} <= set(sub.choices)


def test_the_selected_command_is_the_first_argument_that_is_not_an_option() -> None:
    assert cli_parser.selected_command(["--version"]) is None
    assert cli_parser.selected_command(["mcp", "--study", "x"]) == "mcp"
    assert cli_parser.selected_command(["-h", "card"]) == "card"


def test_an_unknown_command_is_still_rejected() -> None:
    with pytest.raises(SystemExit) as raised:
        cli_parser.build_parser(["nope"]).parse_args(["nope"])
    assert raised.value.code == 2


def _imported(code: str) -> set[str]:
    out = subprocess.run(
        [sys.executable, "-c", f"import sys, json\n{code}\nprint(json.dumps(sorted(sys.modules)))"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return set(json.loads(out))


def _command_modules() -> set[str]:
    return {f"vietquant.cli.{e.module}" for e in cli_parser._COMMANDS.values()}


def test_building_the_help_listing_imports_no_command_module() -> None:
    loaded = _imported("from vietquant.cli.parser import build_parser; build_parser([])")
    assert not loaded & _command_modules()
    assert "vietquant.mcp.server" not in loaded


@pytest.mark.parametrize("command", ["doctor", "card"])
def test_selecting_one_command_leaves_the_others_unimported(command: str) -> None:
    loaded = _imported(
        f"from vietquant.cli.parser import build_parser; build_parser([{command!r}])"
    )
    assert not loaded & (_command_modules() - {f"vietquant.cli.{command}"})


def test_mcp_options_are_declared_without_importing_the_server() -> None:
    loaded = _imported(
        "from vietquant.cli.parser import build_parser\n"
        "p = build_parser(['mcp'])\n"
        "p.parse_args(['mcp', '--study', 's', '--read-only'])"
    )
    assert "vietquant.cli.mcp" in loaded
    assert "vietquant.mcp.server" not in loaded
    assert "vietquant.mcp.tools" not in loaded


def test_mcp_options_are_the_ones_the_server_module_runs_with() -> None:
    from vietquant.mcp import server

    assert server.add_arguments.__module__ == "vietquant.mcp._args"
    args = cli_parser.build_parser(["mcp"]).parse_args(["mcp", "--study", "s", "--max-runs", "3"])
    assert (args.study, args.max_runs, args.read_only) == ("s", 3, False)
