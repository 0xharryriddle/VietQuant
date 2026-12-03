"""Run MCP tools in-process and record the conversation (private; see ``trajectories``).

Tool results are normalised so equal seeds give byte-identical records: wall-clock stamps,
code versions, hashes, absolute paths and nanosecond times are dropped; floats keep six
significant digits; lists longer than :data:`MAX_ITEMS` keep their head and a marker
``"… N more"``; strings are cut at :data:`MAX_TEXT` characters with ``"…"``.
"""

from __future__ import annotations

import json
import math
import re
import tempfile
from pathlib import Path
from typing import Any

MAX_ITEMS = 8
MAX_TEXT = 280
_DROP = {
    "created_at",
    "code_version",
    "config_hash",
    "data_fingerprint",
    "result_sha256",
    "start_ns",
    "end_ns",
    "resources",
    "elapsed",
    "elapsed_s",
    "duration_s",
    "timed_out",
    "fingerprint",
}
_NUM = re.compile(r"[-−]?\d[\d.,]*%?")


def prune(value: Any) -> Any:
    """Deterministic, compact copy of a tool payload (see the module docstring)."""
    if isinstance(value, dict):
        return {str(k): prune(v) for k, v in value.items() if k not in _DROP}
    if isinstance(value, list | tuple):
        head = [prune(v) for v in value[:MAX_ITEMS]]
        if len(value) > MAX_ITEMS:
            head.append(f"… {len(value) - MAX_ITEMS} more")
        return head
    if isinstance(value, float):
        if not math.isfinite(value):
            return None
        return float(f"{value:.6g}")
    if isinstance(value, str):
        if value.startswith("/") or re.match(r"^[A-Za-z]:\\", value):
            return "<path>"
        return value if len(value) <= MAX_TEXT else value[: MAX_TEXT - 1] + "…"
    return value


class Recorder:
    """A research session in a temporary study plus the messages of one conversation."""

    def __init__(self, *, max_trials: int = 40) -> None:
        from vietquant.mcp.tools import ResearchSession
        from vietquant.research.study import Study

        self._dir = tempfile.TemporaryDirectory(prefix="vq-traj-")
        study = Study.open("agent", path=Path(self._dir.name) / "study.db")
        self.session = ResearchSession(study, max_trials=max_trials)
        self.messages: list[dict[str, Any]] = []
        self.used: list[str] = []
        self.outputs: list[Any] = []
        self._calls = 0

    def close(self) -> None:
        self._dir.cleanup()

    def say(self, role: str, content: str) -> None:
        self.messages.append({"role": role, "content": content})

    def call(self, name: str, args: dict[str, Any], note: str = "") -> Any:
        """Assistant calls ``name``; the tool runs and its pruned result is recorded."""
        from vietquant.mcp.registry import ToolOutput
        from vietquant.mcp.tools import ToolError

        self._calls += 1
        call_id = f"call_{self._calls}"
        self.messages.append(
            {
                "role": "assistant",
                "content": note,
                "tool_calls": [
                    {
                        "id": call_id,
                        "type": "function",
                        "function": {
                            "name": name,
                            "arguments": json.dumps(args, ensure_ascii=False, sort_keys=True),
                        },
                    }
                ],
            }
        )
        if name not in self.used:
            self.used.append(name)
        try:
            out = self.session.tools[name].handler(args)
            payload = prune(out.payload if isinstance(out, ToolOutput) else out)
        except ToolError as exc:
            payload = {"error": str(exc)}
        self.outputs.append(payload)
        self.messages.append(
            {
                "role": "tool",
                "tool_call_id": call_id,
                "name": name,
                "content": json.dumps(payload, ensure_ascii=False, sort_keys=True),
            }
        )
        return payload

    def schemas(self, extra: tuple[str, ...] = ()) -> list[dict[str, Any]]:
        """OpenAI function schemas of the tools used (plus ``extra`` offered but unused)."""
        out = []
        for name in [*self.used, *[n for n in extra if n not in self.used]]:
            tool = self.session.tools[name]
            out.append(
                {
                    "type": "function",
                    "function": {
                        "name": tool.name,
                        "description": tool.description,
                        "parameters": tool.input_schema,
                    },
                }
            )
        return out


def tool_numbers(outputs: list[Any]) -> list[float]:
    """Every number found in tool outputs (values and numbers inside strings)."""
    found: list[float] = []

    def walk(v: Any) -> None:
        if isinstance(v, bool) or v is None:
            return
        if isinstance(v, int | float):
            found.append(float(v))
        elif isinstance(v, str):
            for token in re.findall(r"-?\d+(?:\.\d+)?", v):
                found.append(float(token))
        elif isinstance(v, dict):
            for k, x in v.items():
                walk(k)
                walk(x)
        elif isinstance(v, list):
            for x in v:
                walk(x)

    walk(outputs)
    return found


def untraced_numbers(text: str, lang: str, outputs: list[Any]) -> list[str]:
    """Number tokens of ``text`` that no tool output value explains.

    A token is explained by a value ``x`` when it equals ``x``, ``100·x`` (a percentage) or
    ``|x|``/``|100·x|`` rounded to the token's decimals.  Small counting words in prose (1-9)
    and the ``T+n`` notation are exempt.
    """
    values = tool_numbers(outputs)
    text = re.sub(r"`[^`]*`|\{[^{}]*\}", " ", text)
    group, dec = (".", ",") if lang == "vi" else (",", ".")
    bad = []
    for raw in _NUM.findall(text):
        token = raw.rstrip(".,%")
        if not token:
            continue
        clean = token.replace("−", "-").replace(group, "").replace(dec, ".")
        try:
            number = float(clean)
        except ValueError:
            bad.append(raw)
            continue
        if number.is_integer() and 0 <= abs(number) < 10:
            continue
        places = len(clean.split(".")[1]) if "." in clean else 0
        ok = False
        for x in values:
            for cand in (x, 100 * x):
                if round(abs(cand), places) == round(abs(number), places):
                    ok = True
                    break
            if ok:
                break
        if not ok:
            bad.append(raw)
    return bad
