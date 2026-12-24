"""The printed outputs of the quick documentation pages are what their commands print.

A reader follows a page line by line.  For each page in ``PAGES`` this test does the same, in a
fresh directory that holds a copy of ``examples/``:

* a block whose paragraph asks to save it (``Save this as `cfg.json`:``), or a code or config
  block whose paragraph names one new file of its kind (``The node config, `ticks.json`, ...``),
  is written to that file;
* ``bash`` blocks and the ``$`` lines of ``console`` blocks run in one shell session (``cd`` and
  ``export`` carry over, and ``examples/`` resolves in every directory the page moves to), with
  ``vietquant`` and ``python`` resolving to this interpreter; lines that install software or
  open a browser are left out;
* ``python`` blocks run one after another in one interpreter; the value of a final expression is
  printed, as in a notebook.  A block whose paragraph names one script that exists already
  (```examples/orders/hose_bracket.py` builds ...``) quotes it: its lines must be in the script;
* a ``text``, ``json``, ``console`` (without ``$``) or unlabelled block right after a run is what
  that run printed (standard output and standard error together) or wrote to a file it redirected
  to.  A block further down is checked when its paragraph names a file the page has made, when it
  is JSON and the run printed JSON, or when it follows ``<!-- file: PATH -->``.

The comparison is exact once runs of whitespace are collapsed and blank lines dropped, except:

* ``...`` or ``…`` on a line of its own stands for any number of lines, and inside a line for any
  text: the page's own way of shortening long output;
* a JSON block, or a ``"key": value`` excerpt, is compared with the JSON the run printed or wrote:
  an object must list every key unless it holds ``…``, a list every item unless it holds ``…``,
  and a number must equal the real value rounded to the digits shown;
* a line of names separated by commas, under a paragraph naming a JSON file, lists its keys;
* numbers shown with all the digits of a float are compared at 12 significant digits: the last
  ones depend on the Python version and the platform's math library;
* masks: the run's directory (``/tmp/`` in a page is a directory of the run) and a recorder's
  ``run-<HHMMSS>-<id>`` folder, today's date and time, durations and speeds (``12,345 steps/s``)
  and the ``+g<commit>`` suffix of a version.

Pages that cannot be checked this way are in ``NOT_COVERED`` with the reason.
"""

from __future__ import annotations

import difflib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from functools import cache
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]

# Pages whose every block runs offline in a few seconds, on the core install or with the packages
# that ``NEEDS`` lists.
PAGES: tuple[str, ...] = (
    "docs/tutorials/01-first-backtest.md",
    "docs/tutorials/02-your-own-data.md",
    "docs/tutorials/04-feature-research.md",
    "docs/tutorials/09-vietnamese-market.md",
    "docs/tutorials/21-stops-and-brackets.md",
    "docs/tutorials/25-tick-level-backtesting.md",
    "docs/tutorials/29-quant-mathematics.md",
    "docs/analytics.md",
    "docs/synth.md",
    "docs/quant-math.md",
    "docs/market-making-and-execution.md",
    "docs/hedge-fund.md",
    "docs/hft-calibration.md",
)

NEEDS: dict[str, str] = {
    "docs/tutorials/01-first-backtest.md": "pandas",
    "docs/tutorials/02-your-own-data.md": "pyarrow",
    "docs/tutorials/04-feature-research.md": "pandas",
    "docs/tutorials/09-vietnamese-market.md": "pandas",
}

# Pages with printed output that this test does not run, and why.
NOT_COVERED: dict[str, str] = {
    "docs/tutorials/03-write-a-strategy.md": "installs a plugin package with pip",
    "docs/tutorials/05-market-regimes.md": "one block takes about 5 s",
    "docs/tutorials/06-order-books-and-market-making.md": "line 149 starts a server until Ctrl+C",
    "docs/tutorials/07-r-workflow.md": "R code: needs R and the vietquant R package",
    "docs/tutorials/08-reinforcement-learning.md": "needs gymnasium and torch; slow training",
    "docs/tutorials/10-portfolio-optimization.md": "prints new experiment ids on every run",
    "docs/tutorials/11-ml-pipeline.md": "needs scikit-learn; prints new experiment ids",
    "docs/tutorials/12-paper-trading.md": "section 3 needs the network; blocks take over 3 s",
    "docs/tutorials/13-deep-hedging-and-derivatives.md": "blocks take about 4 s each",
    "docs/tutorials/14-offline-rl-and-ope.md": "training blocks take more than 3 s",
    "docs/tutorials/15-validating-rl-strategies.md": "training blocks take more than 3 s",
    "docs/tutorials/16-multi-agent-markets.md": "simulations take more than 3 s",
    "docs/tutorials/17-rl-execution-and-deployment.md": "training blocks take more than 3 s",
    "docs/tutorials/18-research-methods.md": "blocks take over 3 s; deep offline RL needs torch",
    "docs/tutorials/19-studio-reports.md": "chart counts need matplotlib; blocks take over 3 s",
    "docs/tutorials/20-verifiable-research.md": "Trap Bench and the study runs take 4 to 7 s each",
    "docs/tutorials/22-parameter-search-and-walk-forward.md": "searches take more than 3 s",
    "docs/tutorials/23-labels-and-meta-labeling.md": "needs scikit-learn",
    "docs/tutorials/24-portfolio-risk-measures.md": "blocks take more than 3 s",
    "docs/tutorials/26-factor-mining-with-expressions.md": "mining runs take more than 3 s",
    "docs/tutorials/27-world-macro-data.md": "network; test_tutorial_macro.py checks the rest",
    "docs/tutorials/28-ai-agents-data-and-charts.md": "checked by tests/test_tutorial_agents.py",
    "docs/tutorials/30-global-hedge-fund.md": "checked by tests/test_tutorial_hedge_fund.py",
}

# --- reading a page ----------------------------------------------------------------------------

FENCE = re.compile(
    r"^(?P<indent>[ \t]*)```(?P<lang>[\w-]*)[^\n]*\n(?P<body>.*?)^[ \t]*```[ \t]*$", re.S | re.M
)
FILE_COMMENT = re.compile(r"<!--\s*file:\s*(\S+)\s*-->\s*$")
SHELL_LANGS = {"bash", "sh", "shell", "console"}
PYTHON_LANGS = {"python", "py"}
OUTPUT_LANGS = {"text", "", "json", "console", "csv", "jsonl"}
SAVED_AS = {
    "json": (".json",),
    "python": (".py",),
    "py": (".py",),
    "toml": (".toml",),
    "csv": (".csv",),
    "text": (".csv", ".txt"),
    "": (".csv", ".txt"),
    "yaml": (".yaml", ".yml"),
}
FILE_NAME = re.compile(r"`([\w./-]+\.\w+)`")
# an instruction to save a block: a sentence that starts with the verb, or "and" / "then" before it
SAVE = re.compile(
    r"(?:^|[.!?:;(]\s+|\b(?:and|then)\s+)(?:Save|Create|Write|Copy|Put|save|create|write|copy|put)\b"
)
SAVE_NAME = re.compile(r"\b[Ss]ave\b[^`.]*`([\w./-]+\.\w+)`")
CODE_LANGS = {"json", "python", "py", "toml", "yaml"}


@dataclass(frozen=True)
class Block:
    line: int  # of the opening fence, from 1
    lang: str
    body: str
    para: str  # the paragraph above the block
    adjacent: bool  # nothing but blank lines since the previous block


def page_blocks(text: str) -> list[Block]:
    blocks = []
    end = 0
    for m in FENCE.finditer(text):
        indent = len(m["indent"])
        body = "".join(line[indent:] if not line[:indent].strip() else line
                       for line in m["body"].splitlines(keepends=True))  # fmt: skip
        gap = text[end : m.start()]
        para = gap.strip().split("\n\n")[-1]
        line = text.count("\n", 0, m.start()) + 1
        blocks.append(Block(line, m["lang"], body, para, end > 0 and not gap.strip()))
        end = m.end()
    return blocks


def saved_name(block: Block, cwd: Path) -> str | None:
    """The file a block is to be saved as, or None.

    The paragraph asks to save it, or it introduces the one new file of the block's language
    (``The node config, `ticks.json`, replays ...``) that does not exist yet.
    """
    extensions = SAVED_AS.get(block.lang)
    if extensions is None or FILE_COMMENT.search(block.para):
        return None
    named = [n for n in FILE_NAME.findall(block.para) if n.endswith(extensions)]
    if SAVE.search(block.para):
        names = [n for n in SAVE_NAME.findall(block.para) if n.endswith(extensions)] or named
        return names[-1] if names else None
    if block.lang in CODE_LANGS and len(set(named)) == 1 and not (cwd / named[0]).exists():
        return named[0]
    return None


def excerpt_of(block: Block, cwd: Path) -> Path | None:
    """The existing script a Python block quotes: its paragraph names one ``.py`` file that is
    there already (```examples/orders/hose_bracket.py` builds ...``) and most of the block's
    lines are in it (a block that only mentions the script, and runs, is not a quote)."""
    named = {n for n in FILE_NAME.findall(block.para) if n.endswith(".py")}
    if len(named) != 1 or not (path := cwd / named.pop()).is_file():
        return None
    script = {ln.strip() for ln in path.read_text(encoding="utf-8").splitlines()}
    lines = [ln.strip() for ln in block.body.splitlines() if ln.strip() and not _is_elision(ln)]
    return path if 2 * sum(ln in script for ln in lines) > len(lines) else None


def excerpt_mismatch_in(excerpt: str, path: Path) -> str | None:
    """None when every line of ``excerpt`` but ``...`` appears in ``path``, in order."""
    lines = [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines()]
    at = 0
    for line in excerpt.splitlines():
        if not line.strip() or _is_elision(line):
            continue
        try:
            at = lines.index(line.strip(), at) + 1
        except ValueError:
            return f"{line.strip()!r} is not in {path.name} (or not in this order)"
    return None


def console_commands(body: str) -> list[tuple[str, str]]:
    """``(command, printed output)`` for each ``$`` line of a console block."""
    found = []
    for chunk in re.split(r"^\$ ", body, flags=re.M)[1:]:
        lines = chunk.split("\n")
        k = 1
        while k < len(lines) and lines[k - 1].endswith("\\"):
            k += 1
        found.append(("\n".join(lines[:k]), "\n".join(lines[k:])))
    return found


# --- running a page ----------------------------------------------------------------------------

DRIVER = r"""
import ast, contextlib, io, json, os, sys, traceback, types
module = types.ModuleType("__main__")
sys.modules["__main__"] = module
real_stdout = sys.stdout
def run(code):
    tree = ast.parse(code)
    last = tree.body.pop() if tree.body and isinstance(tree.body[-1], ast.Expr) else None
    exec(compile(tree, "<doc>", "exec"), module.__dict__)
    if last is not None:
        value = eval(compile(ast.Expression(last.value), "<doc>", "eval"), module.__dict__)
        if value is not None:
            print(repr(value))
for line in sys.stdin:
    request = json.loads(line)
    os.chdir(request["cwd"])
    os.environ.clear()
    os.environ.update(request["env"])
    buffer, error = io.StringIO(), None
    with contextlib.redirect_stdout(buffer), contextlib.redirect_stderr(buffer):
        try:
            for code in request["before"]:
                run(code)
            buffer.seek(0)
            buffer.truncate()
            run(request["code"])
        except BaseException:
            error = traceback.format_exc()
    real_stdout.write(json.dumps({"out": buffer.getvalue(), "error": error}) + "\n")
    real_stdout.flush()
"""

REDIRECT = re.compile(r"(?<![\d&>])>>?\s*([^\s|;&<>()]+)|\btee\s+(?:-a\s+)?([^\s|;&<>()]+)")
# setup a reader does once, outside the page's session
SETUP = re.compile(
    r"^[ \t]*(?:pip3? install|uv (?:pip|sync|add)|git clone|open|xdg-open)\b.*$", re.M
)
TMP = re.compile(r"(?<![\w./~-])/tmp(?=/|\s|$|[\"'])", re.M)
# variables bash sets for itself, not exported by the page
SHELL_OWN = {"_", "PWD", "OLDPWD", "SHLVL"}


@dataclass
class Run:
    line: int
    output: str
    failed: str | None  # "exit 2", a traceback's last line, or None
    files: list[Path]
    seconds: float


class Session:
    """A reader's terminal: one shell directory and one Python interpreter."""

    def __init__(self, root: Path, timeout: float) -> None:
        self.root, self.timeout = root, timeout
        self.cwd = root / "page"
        self.tmp = root / "tmp"
        for d in (self.cwd, self.tmp, root / "home", root / "bin"):
            d.mkdir(parents=True, exist_ok=True)
        shutil.copytree(ROOT / "examples", self.cwd / "examples",
                        ignore=shutil.ignore_patterns("__pycache__"))  # fmt: skip
        python = f'"{sys.executable}"'
        for name, target in (
            ("vietquant", f"{python} -m vietquant"),
            ("python", python),
            ("python3", python),
        ):
            shim = root / "bin" / name
            shim.write_text(f'#!/bin/sh\nexec {target} "$@"\n')
            shim.chmod(0o755)
        own = ("VIETQUANT_", "PYTEST_", "PYTHONWARNINGS", "COV_")
        self.env = {k: v for k, v in os.environ.items() if not k.startswith(own)}
        self.env.update(
            PATH=f"{root / 'bin'}{os.pathsep}{os.environ.get('PATH', '')}",
            HOME=str(root / "home"),
            TMPDIR=str(self.tmp),
            COLUMNS="80",
            LINES="24",
            PYTHONIOENCODING="utf-8",
            PYTHONDONTWRITEBYTECODE="1",
        )
        self.python: subprocess.Popen[str] | None = None
        self.scripts: list[str] = []

    def paths(self, text: str) -> str:
        return TMP.sub(str(self.tmp), text)

    def shell(self, line: int, script: str) -> Run:
        script = self.paths(SETUP.sub("", script))
        state = f"'{self.root}'"
        started = time.perf_counter()
        try:
            done = subprocess.run(
                ["bash", "-c", f"trap 'pwd > {state}/cwd; env -0 > {state}/env' EXIT\n{script}"],
                cwd=self.cwd, env=self.env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, timeout=self.timeout, encoding="utf-8", errors="replace",
            )  # fmt: skip
            output, failed = done.stdout, (f"exit {done.returncode}" if done.returncode else None)
        except subprocess.TimeoutExpired as exc:
            output, failed = str(exc.stdout or ""), f"timed out after {self.timeout:.0f} s"
        cwd_file, env_file = self.root / "cwd", self.root / "env"
        before = self.cwd
        if env_file.is_file():
            pairs = (item.partition("=") for item in env_file.read_text("utf-8").split("\0"))
            self.env = {k: v for k, _, v in pairs if k and k not in SHELL_OWN}
            env_file.unlink()
        if cwd_file.is_file():
            self.cwd = Path(cwd_file.read_text(encoding="utf-8").strip())
            cwd_file.unlink()
            if not (self.cwd / "examples").exists() and self.cwd.is_relative_to(self.root):
                (self.cwd / "examples").symlink_to(self.root / "page" / "examples")
        files = []
        for a, b in REDIRECT.findall(script):
            name = a or b
            for base in (self.cwd, before):
                if name != "/dev/null" and (base / name).is_file():
                    files.append(base / name)
                    break
        for name in re.findall(r"^python3? ([\w./-]+\.py)\b", script, flags=re.M):
            if (self.cwd / name).is_file():
                self.scripts.append((self.cwd / name).read_text(encoding="utf-8"))
        return Run(line, output, failed, files, time.perf_counter() - started)

    def run_python(self, line: int, code: str) -> Run:
        if self.python is None:
            self.python = subprocess.Popen(
                [sys.executable, "-c", DRIVER], cwd=self.cwd, env=self.env, text=True,
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, encoding="utf-8",
            )  # fmt: skip
        started = time.perf_counter()
        answer = self._ask(code, [])
        if answer["error"] and "NameError" in answer["error"] and self.scripts:
            # a block that continues a script the page ran: run the script in the session first
            answer = self._ask(code, self.scripts)
            self.scripts = []
        error = answer["error"]
        output = answer["out"] + (error or "")
        failed = error.strip().splitlines()[-1] if error else None
        return Run(line, output, failed, [], time.perf_counter() - started)

    def _ask(self, code: str, before: list[str]) -> dict[str, Any]:
        assert self.python is not None and self.python.stdin and self.python.stdout
        request = {
            "cwd": str(self.cwd),
            "env": self.env,
            "code": self.paths(code),
            "before": before,
        }
        self.python.stdin.write(json.dumps(request) + "\n")
        self.python.stdin.flush()
        reply = self.python.stdout.readline()
        if not reply:
            self.python = None
            return {"out": "", "error": "the Python session ended\n"}
        return json.loads(reply)

    def close(self) -> None:
        if self.python is not None:
            self.python.kill()
            self.python.wait()


# --- comparing ---------------------------------------------------------------------------------

ELLIPSIS = re.compile(r"\s*(?:…|\.\.\.)\s*")
DATE = r"\d{4}-\d\d-\d\d"
DATETIME = DATE + r"[T ]\d\d:\d\d(?::\d\d(?:\.\d+)?)?(?:Z|[+-]\d\d:?\d\d)?"
DURATION = re.compile(
    r"\b\d[\d,]*(?:\.\d+)?\s?(?:(?:steps|events|bars|rows|orders)/s|ms|µs|us|s(?!\.\w)|sec|secs|seconds)\b"
)
VERSION_SUFFIX = re.compile(r"(\b\d+\.\d+\.\d+)\+g[0-9a-f]{7,40}(?:\.dirty)?")
RUN_FOLDER = re.compile(r"\brun-\d{6}-[0-9a-f]{4}\b")  # a recorder's folder: time and random id
FULL_FLOAT = re.compile(r"(?<![\w.])\d+\.\d{10,}(?:e[+-]?\d+)?(?![\w.])")


def _norm(line: str) -> str:
    return FULL_FLOAT.sub(lambda m: f"{float(m[0]):.12g}", " ".join(line.split()))


def _is_elision(line: str) -> bool:
    return line.strip() in {"…", "...", "[...]", "[…]"}


@cache
def _today() -> tuple[str, ...]:
    return tuple({date.today().isoformat(), datetime.now(UTC).date().isoformat()})


def mask(text: str, session: Session) -> str:
    """The run's directory, today's date and time, durations and commit suffixes masked."""
    for root in {str(session.root), os.path.realpath(session.root)}:
        text = text.replace(f"{root}/tmp/", "/tmp/").replace(f"{root}/tmp", "/tmp")
        text = text.replace(f"{root}/page/", "").replace(f"{root}/page", ".")
    for day in _today():
        text = re.sub(re.escape(day) + DATETIME[len(DATE) :], "<NOW>", text)
        text = text.replace(day, "<TODAY>")
    text = RUN_FOLDER.sub("run-<RUN>", VERSION_SUFFIX.sub(r"\1", text))
    return DURATION.sub("<DURATION>", text)


def line_pattern(line: str) -> re.Pattern[str]:
    """A printed line as a regular expression: dates may be today's, ``…`` is any text."""
    line = RUN_FOLDER.sub("run-<RUN>", DURATION.sub("<DURATION>", _norm(line)))
    out = []
    for i, part in enumerate(re.split(rf"((?:\s*(?:…|\.\.\.)\s*)|{DATETIME}|{DATE})", line)):
        if i % 2 == 0:
            out.append(re.escape(part))
        elif ELLIPSIS.fullmatch(part):
            out.append(".*?")
        else:
            today = "<NOW>" if len(part) > 10 else "<TODAY>"
            out.append(f"(?:{re.escape(part)}|{today})")
    return re.compile("".join(out))


def text_mismatch(expected: str, actual: str) -> str | None:
    """None when ``actual`` matches the printed lines, else the first line that does not."""
    want = [ln for ln in expected.splitlines() if ln.strip()]
    got = [_norm(ln) for ln in actual.splitlines() if ln.strip()]
    patterns = [None if _is_elision(ln) else line_pattern(ln) for ln in want]
    deepest = [0]

    @cache
    def fits(i: int, j: int) -> bool:
        deepest[0] = max(deepest[0], i)
        if i == len(patterns):
            return j == len(got)
        pattern = patterns[i]
        if pattern is None:
            return any(fits(i + 1, k) for k in range(j, len(got) + 1))
        return j < len(got) and bool(pattern.fullmatch(got[j])) and fits(i + 1, j + 1)

    if fits(0, 0):
        return None
    i = min(deepest[0], len(want) - 1) if want else 0
    if i >= len(want) or not want:
        return f"printed nothing, real output has {len(got)} lines: {got[:1]}"
    near = difflib.get_close_matches(_norm(want[i]), got, 1, 0.3)
    real = near[0] if near else (got[:1] or ["(nothing)"])[0]
    return f"line {want[i].strip()!r}\n      real {real!r}"


# JSON with "…" (or "...") where the page leaves things out; numbers keep their printed digits


@dataclass(frozen=True)
class Num:
    text: str

    def fits(self, value: Any) -> bool:
        if isinstance(value, bool) or not isinstance(value, int | float):
            return False
        mantissa, _, exponent = self.text.lower().partition("e")
        if "." not in mantissa and not exponent:
            return value == int(mantissa)
        unit = 10.0 ** (int(exponent or 0) - len(mantissa.partition(".")[2]))
        return abs(value - float(self.text)) <= 0.5 * unit * (1 + 1e-9) + 1e-15


class Gap:
    """``…`` in a JSON excerpt."""


GAP = Gap()


@dataclass
class Obj:
    items: dict[str, Any] = field(default_factory=dict)
    open: bool = False  # holds "…": may have other keys


JSON_TOKEN = re.compile(
    r'\s*(?:(?P<s>"(?:[^"\\]|\\.)*")|(?P<n>-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)'
    r"|(?P<w>true|false|null|NaN|-?Infinity)|(?P<e>…|\.\.\.)|(?P<p>[{}\[\]:,]))"
)


class _Excerpt:
    def __init__(self, text: str) -> None:
        self.tokens: list[tuple[str, str]] = []
        pos = 0
        text = text.strip()
        while pos < len(text):
            m = JSON_TOKEN.match(text, pos)
            if m is None:
                raise ValueError(f"not JSON at {text[pos : pos + 20]!r}")
            kind = m.lastgroup or ""
            self.tokens.append((kind, m[kind]))
            pos = m.end()
            while pos < len(text) and text[pos].isspace():
                pos += 1
        self.i = 0

    def peek(self) -> tuple[str, str]:
        return self.tokens[self.i] if self.i < len(self.tokens) else ("", "")

    def take(self, value: str | None = None) -> tuple[str, str]:
        token = self.peek()
        if value is not None and token[1] != value:
            raise ValueError(f"expected {value!r}, got {token[1]!r}")
        self.i += 1
        return token

    def value(self) -> Any:
        kind, text = self.take()
        if kind == "s":
            return json.loads(text)
        if kind == "n":
            return Num(text)
        if kind == "w":
            return {"true": True, "false": False, "null": None}.get(text, Num(text))
        if kind == "e":
            return GAP
        if text == "{":
            obj = Obj()
            self.members(obj, "}")
            self.take("}")
            return obj
        if text == "[":
            items: list[Any] = []
            while self.peek()[1] != "]":
                items.append(self.value())
                if self.peek()[1] == ",":
                    self.take()
            self.take("]")
            return items
        raise ValueError(f"unexpected {text!r}")

    def members(self, obj: Obj, end: str) -> None:
        while self.peek()[1] not in (end, ""):
            if self.peek()[0] == "e":
                self.take()
                obj.open = True
            else:
                key = json.loads(self.take()[1])
                self.take(":")
                obj.items[key] = self.value()
            if self.peek()[1] == ",":
                self.take()


def parse_excerpt(text: str) -> tuple[str, list[Any]]:
    """``("members", [Obj])`` for ``"key": value, …``, else ``("values", [value, ...])``."""
    excerpt = _Excerpt(text)
    if excerpt.tokens[:1] and excerpt.tokens[0][0] == "s" and excerpt.tokens[1:2] == [("p", ":")]:
        obj = Obj(open=True)
        excerpt.members(obj, "")
        return "members", [obj]
    values = []
    while excerpt.peek()[0]:
        values.append(excerpt.value())
        if excerpt.peek()[1] == ",":
            excerpt.take()
    if not values or not all(isinstance(v, Obj | list) for v in values):
        raise ValueError("not a JSON object or list")
    return "values", values


def json_mismatch(pattern: Any, value: Any, path: str = "") -> str | None:
    where = path or "top level"
    if isinstance(pattern, Num):
        return None if pattern.fits(value) else f"{where}: {pattern.text} printed, real {value!r}"
    if isinstance(pattern, Obj):
        if not isinstance(value, dict):
            return f"{where}: an object printed, real {value!r:.80}"
        if not pattern.open and set(pattern.items) != set(value):
            return f"{where}: keys {sorted(pattern.items)} printed, real {sorted(value)}"
        for key, item in pattern.items.items():
            if key not in value:
                return f"{where}: {key!r} printed, real keys {sorted(value)}"
            problem = json_mismatch(item, value[key], f"{path}.{key}" if path else key)
            if problem:
                return problem
        return None
    if isinstance(pattern, list):
        if not isinstance(value, list):
            return f"{where}: a list printed, real {value!r:.80}"
        return _list_mismatch(pattern, value, where)
    if isinstance(pattern, str):
        if isinstance(value, str) and line_pattern(pattern).fullmatch(_norm(value)):
            return None
        return f"{where}: {pattern!r} printed, real {value!r:.200}"
    if isinstance(value, bool) is not isinstance(pattern, bool) or value != pattern:
        return f"{where}: {json.dumps(pattern)} printed, real {value!r:.80}"
    return None


def _list_mismatch(pattern: list[Any], value: list[Any], where: str) -> str | None:
    @cache
    def fits(i: int, j: int) -> bool:
        if i == len(pattern):
            return j == len(value)
        if pattern[i] is GAP:
            return any(fits(i + 1, k) for k in range(j, len(value) + 1))
        return j < len(value) and json_mismatch(pattern[i], value[j]) is None and fits(i + 1, j + 1)

    if fits(0, 0):
        return None
    if GAP not in pattern and len(pattern) == len(value):
        for k, (p, v) in enumerate(zip(pattern, value, strict=True)):
            problem = json_mismatch(p, v, f"{where}[{k}]")
            if problem:
                return problem
    return f"{where}: list of {len(pattern)} printed, real {len(value)} items: {value!r:.200}"


def _walk(value: Any) -> Iterator[dict[str, Any]]:
    if isinstance(value, dict):
        yield value
        for item in value.values():
            yield from _walk(item)
    elif isinstance(value, list):
        for item in value:
            yield from _walk(item)


def json_documents(text: str) -> list[Any]:
    """The JSON a run printed or wrote: the whole text, or one document per line."""
    try:
        return [json.loads(text)]
    except ValueError:
        pass
    found = []
    for line in text.splitlines():
        if line.strip()[:1] in ("{", "["):
            try:
                found.append(json.loads(line))
            except ValueError:
                pass
    return found


def excerpt_mismatch(kind: str, patterns: list[Any], documents: list[Any]) -> str | None:
    if kind == "members":
        best = None
        for doc in documents:
            for obj in _walk(doc):
                if not set(patterns[0].items) & set(obj):
                    continue
                problem = json_mismatch(patterns[0], obj)
                if problem is None:
                    return None
                best = best or problem
        return best or f"no object with the keys {sorted(patterns[0].items)}"
    if len(patterns) == 1:
        problems = [json_mismatch(patterns[0], doc) for doc in documents]
        return None if None in problems else (problems[0] if problems else "no JSON printed")
    if len(patterns) != len(documents):
        return f"{len(patterns)} JSON documents printed, real {len(documents)}"
    for pattern, doc in zip(patterns, documents, strict=True):
        problem = json_mismatch(pattern, doc)
        if problem:
            return problem
    return None


KEY_LIST = re.compile(r"\w+(?:, \w+)+")


def output_mismatch(expected: str, sources: list[str]) -> str | None:
    """Compare a printed block with what a run printed or wrote (any one source may match)."""
    stripped = expected.strip()
    if KEY_LIST.fullmatch(stripped):
        for text in sources:
            for doc in json_documents(text)[:1]:
                if isinstance(doc, dict) and ", ".join(doc) == stripped:
                    return None
    excerpt = None
    if stripped[:1] in ("{", "[", '"'):
        try:
            excerpt = parse_excerpt(stripped)
        except (ValueError, IndexError):
            excerpt = None
    if excerpt is not None:
        documents = [doc for text in sources for doc in json_documents(text)]
        if documents:
            return excerpt_mismatch(*excerpt, documents)
    problems = [text_mismatch(expected, text) for text in sources]
    return None if None in problems else problems[0]


# --- one page ----------------------------------------------------------------------------------


@dataclass
class Check:
    line: int  # of the printed block
    run_line: int
    problem: str | None
    compared: bool = True


@dataclass
class PageRun:
    runs: list[Run] = field(default_factory=list)
    checks: list[Check] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)
    actual: dict[int, str] = field(default_factory=dict)  # printed block line -> masked output


def run_page(page: Path, root: Path, timeout: float = 120.0) -> PageRun:
    """Follow ``page`` in ``root``; every printed block that differs is a problem."""
    session = Session(root, timeout)
    result = PageRun()
    last: Run | None = None
    try:
        blocks = page_blocks(page.read_text(encoding="utf-8"))
        for n, block in enumerate(blocks):
            comment = FILE_COMMENT.search(block.para)
            name = saved_name(block, session.cwd)
            if name:
                target = session.cwd / name
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(block.body, encoding="utf-8")
                continue
            if block.lang in SHELL_LANGS and (
                block.lang != "console" or block.body.startswith("$")
            ):
                if block.lang == "console":
                    for command, printed in console_commands(block.body):
                        run = session.shell(block.line, command)
                        result.runs.append(run)
                        result.actual[block.line] = result.actual.get(block.line, "") + mask(
                            run.output, session
                        )
                        _check(result, block.line, run, printed, [run.output], session)
                    last = None
                    continue
                last = session.shell(block.line, block.body)
                result.runs.append(last)
            elif block.lang in PYTHON_LANGS and (source := excerpt_of(block, session.cwd)):
                problem = excerpt_mismatch_in(block.body, source)
                result.checks.append(Check(block.line, block.line, problem))
                if problem:
                    result.problems.append(f"line {block.line}: {problem}")
            elif block.lang in PYTHON_LANGS:
                last = session.run_python(block.line, block.body)
                result.runs.append(last)
            elif block.lang in OUTPUT_LANGS:
                named = [session.cwd / f for f in FILE_NAME.findall(block.para)]
                if comment:
                    named = [session.cwd / comment[1]]
                if comment and not named[0].is_file():
                    result.problems.append(f"line {block.line}: {comment[1]} does not exist")
                    continue
                named = [p for p in named if p.is_file()]
                if comment or (last is None and named):
                    sources = [p.read_text(encoding="utf-8", errors="replace") for p in named]
                    _check(result, block.line, None, block.body, sources, session)
                    continue
                if last is None:
                    continue
                files = [
                    p.read_text(encoding="utf-8", errors="replace") for p in [*last.files, *named]
                ]
                if block.adjacent and blocks[n - 1].line == last.line:
                    sources = [last.output, *files]
                elif named or (_is_excerpt(block.body) and _json_printed(last)):
                    sources = files + ([last.output] if not named else [])
                else:
                    result.checks.append(Check(block.line, last.line, None, compared=False))
                    continue
                result.actual[block.line] = mask(last.output, session)
                _check(result, block.line, last, block.body, sources, session)
        for run in result.runs:
            if run.failed and not any(c.run_line == run.line and c.compared for c in result.checks):
                result.problems.append(f"{page.name}:{run.line}: the block failed ({run.failed})")
    finally:
        session.close()
    return result


def _is_excerpt(text: str) -> bool:
    try:
        parse_excerpt(text)
    except (ValueError, IndexError):
        return False
    return True


def _json_printed(run: Run) -> bool:
    return any(
        json_documents(p.read_text(encoding="utf-8", errors="replace")) for p in run.files
    ) or bool(json_documents(run.output))


def _check(
    result: PageRun, line: int, run: Run | None, printed: str, sources: list[str], session: Session
) -> None:
    if not printed.strip():
        if run is not None:
            result.checks.append(Check(line, run.line, None))
        return
    problem = output_mismatch(printed, [mask(s, session) for s in sources])
    result.checks.append(Check(line, run.line if run else line, problem))
    if problem:
        result.problems.append(f"line {line}: {problem}")


# --- the tests ---------------------------------------------------------------------------------


@pytest.mark.parametrize("page", PAGES)
def test_the_page_prints_what_it_shows(page: str, tmp_path: Path) -> None:
    if page in NEEDS:
        pytest.importorskip(NEEDS[page])
    run = run_page(ROOT / page, tmp_path)
    assert not run.problems, f"{page}:\n" + "\n".join(run.problems)
    assert any(c.compared for c in run.checks), f"{page}: no printed block was compared"


def test_every_tutorial_is_covered_or_has_a_reason() -> None:
    tutorials = {str(p.relative_to(ROOT)) for p in (ROOT / "docs" / "tutorials").glob("*.md")}
    listed = set(PAGES) | set(NOT_COVERED)
    assert tutorials <= listed, sorted(tutorials - listed)
    assert not set(PAGES) & set(NOT_COVERED)
    assert all((ROOT / page).is_file() for page in listed)
