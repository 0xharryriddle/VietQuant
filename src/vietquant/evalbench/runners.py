"""Runners: produce one response per item.

* ``answers``: read ``{"id", "response"}`` rows from a JSONL file (any assistant, any harness);
* ``openai``: ask an OpenAI-compatible ``/chat/completions`` endpoint over the standard library,
  concurrency-limited, with a resumable cache file;
* baselines: ``oracle`` (the answer key formatted as a response, scores 1.0), ``blank`` (no
  answer, scores 0) and ``first-option`` (letter A on multiple-choice items, nothing otherwise).

Credentials come from the environment only (``VIETQUANT_LLM_API_KEY``); the key is placed in the
``Authorization`` header and appears in no error message, cache row or result file.  The endpoint
is ``VIETQUANT_LLM_BASE_URL`` (up to, not including, ``/chat/completions``) or ``--base-url``.

Cache rows are keyed by a hash of the model, sampling settings and the item's prompt and marked with
the server they came from, so changing any of them never reuses an old answer.  A request that still
fails after its retries is reported in ``errors`` and not cached, so the next run with the same
cache file retries only those items.  So is a prompt that the server refuses (HTTP 400, 413, 422),
such as one longer than the model's context; it is not retried within a run.  A refusal of the key,
the address or the model (HTTP 401, 403, 404, 405) stops the run at once, keeping what was cached,
and so does a server that refuses the five shortest prompts (:class:`Refusals`).

Honest limits: the OpenAI request and response shapes follow the public format; they are tested
with a fake transport and were run against a local ``mlx_lm`` server, not against a hosted API.
Sampling at temperature 0 is still not bit-for-bit repeatable on most hosted models.
"""

from __future__ import annotations

import hashlib
import heapq
import http.client
import json
import os
import re
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, NamedTuple, TextIO, TypeVar

from vietquant.core.jsonio import _json_lines, _refusal_reason
from vietquant.evalbench.tasks import FINAL_PREFIX, BenchError, Item, format_answer

__all__ = [
    "BASELINES",
    "RUNNERS",
    "OpenAIConfig",
    "RunOutput",
    "Transport",
    "TransportError",
    "run_answers",
    "run_baseline",
    "run_openai",
]

BASELINES = ("oracle", "blank", "first-option")
RUNNERS = ("answers", "openai", *BASELINES)
#: Statuses that refuse every request of a run: a wrong key, address or model ...
_REFUSES_ALL = frozenset({401, 403, 404, 405})
#: ... and those that may refuse one of them: a prompt longer than the model's context.
_REFUSES_ONE = frozenset({400, 413, 422})
#: A server that refuses so many of the shortest prompts refuses every prompt.
_SHORTEST = 5
#: The last word of a text read backwards, with digits set apart before it: ``1 23`` may be the
#: start of ``1 234``.  Chinese writes no spaces, so a word there starts after a Chinese character.
_LAST_WORD = re.compile(
    r"[^\s\u3000-\u9fff\uff00-\uffef]*"
    r"(?:(?<=\d)(?:[ \u00a0\u202f]\d{3})*[ \u00a0\u202f]\d{1,3}(?![\w.,]))?"
)

T = TypeVar("T")
Transport = Callable[[str, dict[str, str], bytes], bytes]


class TransportError(RuntimeError):
    """A failed request.  ``status`` is the HTTP status when there was one."""

    def __init__(self, message: str, *, status: int | None = None, retryable: bool = True):
        super().__init__(message)
        self.status = status
        self.retryable = retryable


class Refusals:
    """Tells a refused prompt (longer than the model's context) from a server that refuses every
    prompt (an unknown setting), which refuses the shortest ones too.  Those are moved to the front
    of ``todo``, so the outcome depends neither on timing nor on the order of the items.
    ``resumed``: the server has answered a prompt of this run before."""

    def __init__(
        self,
        todo: list[T],
        ident: Callable[[T], str],
        length: Callable[[T], int],
        *,
        resumed: bool,
    ) -> None:
        shortest = [] if resumed else heapq.nsmallest(_SHORTEST, todo, key=length)
        self._awaited = set(map(ident, shortest))
        self._refusal: str | None = None
        todo.sort(key=lambda entry: ident(entry) not in self._awaited)

    def answered(self, ident: str) -> None:
        """The server answered a request for an item."""
        if ident in self._awaited:
            self._awaited.clear()

    def failed(self, ident: str, status: int | None, why: str) -> str | None:
        """A request for an item failed for good because of ``why``; what the run must stop for,
        if it must."""
        if status in _REFUSES_ALL:
            return why
        if ident in self._awaited:
            self._awaited.remove(ident)
            if status in _REFUSES_ONE:
                self._refusal = why
            if not self._awaited:
                return self._refusal
        return None


def model_name(model: str) -> str:
    """``model`` as reports show it: a path (``/…``, ``~/…``, ``./…``) by the name of its
    directory.  Another relative path looks like the ``owner/name`` of a model hub and stays."""
    is_path = Path(model).is_absolute() or model.startswith(("~", "."))
    return Path(model).name or model if is_path else model


@dataclass(frozen=True)
class RunOutput:
    """Responses by item id, items that failed (id to message), and usage counters.  ``cut_off``:
    the items whose reply stopped at ``max_tokens``; their responses are :func:`whole_words`."""

    responses: dict[str, str]
    errors: dict[str, str] = field(default_factory=dict)
    usage: dict[str, int] = field(default_factory=lambda: {"calls": 0, "tokens": 0})
    run: dict[str, Any] = field(default_factory=dict)  # settings that enter the config hash
    cut_off: frozenset[str] = frozenset()


# ---------------------------------------------------------------------- answers file


def run_answers(
    items: Sequence[Item], path: Path | str, *, ignore_unknown: bool = False
) -> RunOutput:
    """Responses from a JSONL file of ``{"id": ..., "response": ...}`` rows.  One with
    ``"finish_reason": "length"`` stopped at the token limit."""
    path = Path(path)
    known = {item.id for item in items}
    responses: dict[str, str] = {}
    cut_off: set[str] = set()
    unknown: list[str] = []
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise BenchError(f"{path}: cannot read ({exc.strerror or 'error'})") from None
    for number, line in _json_lines(text):
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            raise BenchError(f"{path}:{number}: invalid JSON line") from None
        if not isinstance(row, dict):
            raise BenchError(f"{path}:{number}: each line must be a JSON object")
        ident, response = row.get("id"), row.get("response")
        if not isinstance(ident, str) or not ident:
            raise BenchError(f"{path}:{number}: id must be a non-empty string")
        if not isinstance(response, str):
            raise BenchError(f"{path}:{number}: response must be text")
        if ident not in known:
            unknown.append(ident)
            continue
        if row.get("finish_reason") == "length":
            cut_off.add(ident)
            response = whole_words(response)
        if ident in responses and responses[ident] != response:
            raise BenchError(f"{path}:{number}: id {ident} appears twice with different responses")
        responses[ident] = response
    if unknown and not ignore_unknown:
        shown = ", ".join(unknown[:3]) + (", ..." if len(unknown) > 3 else "")
        raise BenchError(
            f"{path}: {len(unknown)} id(s) are not among the selected items ({shown}); check "
            "--lang/--category, or pass --ignore-unknown"
        )
    run = {"responses_sha256": _file_sha(path)}
    return RunOutput(responses, run=run, cut_off=frozenset(cut_off))


def _file_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ---------------------------------------------------------------------- baselines


def run_baseline(name: str, items: Iterable[Item]) -> RunOutput:
    """``oracle``, ``blank`` or ``first-option`` responses for ``items``."""
    if name not in BASELINES:
        raise BenchError(f"baseline must be one of {', '.join(BASELINES)}, got {name!r}")
    responses: dict[str, str] = {}
    for item in items:
        if name == "oracle":
            responses[item.id] = format_answer(item.answer, item.lang)
        elif name == "first-option" and item.answer.type == "choice":
            responses[item.id] = f"{FINAL_PREFIX[item.lang]} A"
        else:
            responses[item.id] = ""
    return RunOutput(responses, run={"baseline": name})


# ---------------------------------------------------------------------- OpenAI-compatible


@dataclass(frozen=True)
class OpenAIConfig:
    """Endpoint and sampling settings; ``api_key`` never appears in ``repr``."""

    base_url: str
    model: str
    api_key: str = field(default="", repr=False)
    temperature: float = 0.0
    max_tokens: int = 1024
    timeout: float = 120.0
    retries: int = 2
    backoff: float = 1.0

    def __post_init__(self) -> None:
        if not self.base_url.lower().startswith(("http://", "https://")):
            raise BenchError("base URL must start with http:// or https://")
        if not self.model.strip():
            raise BenchError("model must not be empty")
        if not 0 <= self.temperature <= 2:
            raise BenchError("temperature must be between 0 and 2")
        if self.max_tokens < 16:
            raise BenchError("max_tokens must be at least 16")
        if self.retries < 0 or self.backoff < 0 or self.timeout <= 0:
            raise BenchError("retries and backoff must be >= 0 and timeout > 0")

    @classmethod
    def from_env(cls, model: str, *, base_url: str | None = None, **kwargs: Any) -> OpenAIConfig:
        """Endpoint from ``base_url`` or ``VIETQUANT_LLM_BASE_URL``, key from
        ``VIETQUANT_LLM_API_KEY`` (may be empty for a local server)."""
        url = (base_url or os.environ.get("VIETQUANT_LLM_BASE_URL", "")).strip()
        if not url:
            raise BenchError("set VIETQUANT_LLM_BASE_URL or pass --base-url")
        key = os.environ.get("VIETQUANT_LLM_API_KEY", "").strip()
        return cls(base_url=url, model=model, api_key=key, **kwargs)

    def run_settings(self) -> dict[str, Any]:
        """What the answers depend on (and so enters the cache key and the config hash)."""
        return {"temperature": self.temperature, "max_tokens": self.max_tokens}


def urllib_transport(timeout: float) -> Transport:
    def send(url: str, headers: dict[str, str], body: bytes) -> bytes:
        request = urllib.request.Request(url, data=body, headers=headers, method="POST")
        # urllib copies request headers to the target of a redirect, even on another host; an
        # unredirected header stays with the host the user configured
        auth = request.headers.pop("Authorization", None)
        if auth is not None:
            request.add_unredirected_header("Authorization", auth)
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return response.read()
        except urllib.error.HTTPError as exc:
            raise TransportError(
                f"endpoint answered HTTP {exc.code}{_refusal_reason(exc, auth)}",
                status=exc.code,
                retryable=exc.code not in _REFUSES_ALL | _REFUSES_ONE,
            ) from None
        except (OSError, ValueError, http.client.HTTPException) as exc:
            # a ValueError ("Invalid header value b'Bearer ...'") quotes the key: the type only
            raise TransportError(f"request failed ({type(exc).__name__})") from None

    return send


def _cache_key(settings: Mapping[str, Any], model: str, item: Item) -> str:
    body = json.dumps(
        [model, dict(settings), item.id, item.system, item.prompt],
        sort_keys=True,
        ensure_ascii=False,
    )
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


def _server(url: str) -> str:
    """The mark of a server in its cache rows, which do not name its address."""
    return hashlib.sha256(url.encode("utf-8")).hexdigest()[:16]


def _load_cache(path: Path, url: str) -> dict[str, dict[str, Any]]:
    """The rows of a cache file by key, without those of another server than ``url``.  Rows of
    earlier versions do not say where they are from and count for any."""
    if not path.exists():
        return {}
    servers = (None, _server(url))
    rows: dict[str, dict[str, Any]] = {}
    for number, line in _json_lines(path.read_text(encoding="utf-8", errors="replace")):
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            if '{"key"'.startswith(line[:6]):  # cut short by a crash; that item runs again
                continue
            raise BenchError(f"{path}:{number}: cache row is not valid JSON") from None
        if isinstance(row, dict) and isinstance(row.get("key"), str):
            if row.get("server") in servers:
                rows[row["key"]] = row
    return rows


def _open_cache(path: Path) -> TextIO:
    """The cache file, open for more rows.  A row that a crash cut short keeps its own line."""
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = path.open("a", encoding="utf-8")
    if handle.tell():
        with path.open("rb") as written:
            written.seek(-1, os.SEEK_END)
            if written.read() != b"\n":
                handle.write("\n")
    return handle


def _request_body(config: OpenAIConfig, item: Item) -> bytes:
    return json.dumps(
        {
            "model": config.model,
            "temperature": config.temperature,
            "max_tokens": config.max_tokens,
            "messages": item.messages(),
        },
        ensure_ascii=False,
    ).encode("utf-8")


class Reply(NamedTuple):
    """A chat completion: its text, the tokens the call used, and whether the text stopped at
    ``max_tokens`` (``finish_reason`` ``length``)."""

    text: str
    tokens: int
    cut_off: bool = False


def whole_words(text: str) -> str:
    """A reply that stopped at the token limit, without its last word or number, which may be half
    of one: ``12`` of ``12.5``, ``\\frac{1}{2`` of ``\\frac{1}{25}``.  A word that ends with a
    closing mark is whole: ``12.5%``, ``(5/2)``."""
    if text.endswith(tuple('%)]}*"!?:;')) and not text.endswith("{,}"):
        return text
    word = _LAST_WORD.match(text[::-1])
    assert word is not None
    return text[: len(text) - word.end()]


def _parse_reply(raw: bytes) -> Reply:
    try:
        data = json.loads(raw)
        choice = data["choices"][0]
        content = choice["message"]["content"]
        cut_off = choice.get("finish_reason") == "length"
        if isinstance(content, list):  # content parts
            content = "".join(part.get("text", "") for part in content if isinstance(part, dict))
        if content is None and cut_off:  # its reasoning took all the tokens
            content = ""
        if not isinstance(content, str):
            raise TypeError
        usage = data.get("usage") or {}
        tokens = usage.get("total_tokens")
        if tokens is None:
            tokens = int(usage.get("prompt_tokens", 0)) + int(usage.get("completion_tokens", 0))
        return Reply(content, int(tokens), cut_off)
    except (ValueError, KeyError, IndexError, TypeError, AttributeError):
        raise TransportError(
            "endpoint reply is not a chat completion with message content", retryable=False
        ) from None


def run_openai(
    items: Sequence[Item],
    config: OpenAIConfig,
    *,
    cache: Path | str | None = None,
    concurrency: int = 4,
    transport: Transport | None = None,
    sleep: Callable[[float], None] = time.sleep,
    on_progress: Callable[[int, int], None] | None = None,
) -> RunOutput:
    """Ask the endpoint for every item; cached answers are reused, failures are reported."""
    if isinstance(concurrency, bool) or not 1 <= concurrency <= 64:
        raise BenchError("concurrency must be a whole number from 1 to 64")
    send = transport or urllib_transport(config.timeout)
    settings = config.run_settings()
    url = f"{config.base_url.rstrip('/')}/chat/completions"
    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    if config.api_key:
        headers["Authorization"] = f"Bearer {config.api_key}"

    cache_path = Path(cache) if cache is not None else None
    cached = _load_cache(cache_path, url) if cache_path else {}
    responses: dict[str, str] = {}
    cut_off: set[str] = set()
    errors: dict[str, str] = {}
    usage = {"calls": 0, "tokens": 0}
    lock = threading.Lock()
    abort = threading.Event()
    fatal: list[str] = []
    done = 0

    def keep(item: Item, text: str, cut: bool) -> None:
        responses[item.id] = whole_words(text) if cut else text
        if cut:
            cut_off.add(item.id)

    pending: list[Item] = []
    for item in items:
        row = cached.get(_cache_key(settings, config.model, item))
        if row is not None and isinstance(row.get("response"), str):
            keep(item, row["response"], bool(row.get("cut_off")))
        else:
            pending.append(item)
    done = len(responses)
    if on_progress:
        on_progress(done, len(items))
    refusals = Refusals(
        pending,
        lambda item: item.id,
        lambda item: len(item.system) + len(item.prompt),
        resumed=bool(responses),
    )
    handle = _open_cache(cache_path) if cache_path is not None and pending else None

    def work(item: Item) -> None:
        nonlocal done
        if abort.is_set():
            return
        body = _request_body(config, item)
        attempt = 0
        while True:
            with lock:
                usage["calls"] += 1
            try:
                reply = _parse_reply(send(url, headers, body))
                break
            except TransportError as exc:
                if not exc.retryable or attempt >= config.retries:
                    why = f"{exc} after {attempt + 1} attempt(s)" if exc.retryable else str(exc)
                    with lock:
                        errors[item.id] = why
                        if stop := refusals.failed(item.id, exc.status, why):
                            fatal.append(stop)
                            abort.set()
                        else:
                            done += 1
                    return
                attempt += 1
                sleep(config.backoff * 2 ** (attempt - 1))
        with lock:
            refusals.answered(item.id)
            keep(item, reply.text, reply.cut_off)
            usage["tokens"] += reply.tokens
            if handle is not None:
                row = {
                    "key": _cache_key(settings, config.model, item),
                    "id": item.id,
                    "response": reply.text,
                    "tokens": reply.tokens,
                    "cut_off": reply.cut_off,
                    "server": _server(url),
                }
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                handle.flush()
            done += 1
            progress = done
        if on_progress:
            on_progress(progress, len(items))

    try:
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            list(pool.map(work, pending))
    finally:
        if handle is not None:
            handle.close()
    if fatal:
        raise BenchError(
            f"{fatal[0]}; stopped after {len(responses)} of {len(items)} items "
            f"({'cached in ' + str(cache_path) if cache_path else 'no cache file was given'})"
        )
    return RunOutput(responses, errors, usage, settings, frozenset(cut_off))
