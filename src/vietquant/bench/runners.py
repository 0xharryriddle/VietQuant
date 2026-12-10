"""Runners: produce one response per item.

* ``answers``: read ``{"id", "response"}`` rows from a JSONL file (any assistant, any harness);
* ``openai``: ask an OpenAI-compatible ``/chat/completions`` endpoint over the standard library,
  concurrency-limited, with a resumable cache file;
* baselines: ``oracle`` (the answer key formatted as a response, scores 1.0), ``blank`` (no
  answer, scores 0) and ``first-option`` (letter A on multiple-choice items, nothing otherwise).

Credentials come from the environment only (``VIETQUANT_LLM_API_KEY``); the key is placed in the
``Authorization`` header and appears in no error message, cache row or result file.  The endpoint
is ``VIETQUANT_LLM_BASE_URL`` (up to, not including, ``/chat/completions``) or ``--base-url``.

Cache rows are keyed by a hash of the model, sampling settings and the item's prompt, so changing
any of them never reuses an old answer.  A request that still fails after its retries is reported
in ``errors`` and not cached, so the next run with the same cache file retries only those items.
A non-retryable answer (HTTP 400, 401, 403, 404) stops the run at once, keeping what was cached.

Honest limits: the OpenAI request and response shapes follow the public format and are tested with
a fake transport only; nothing here was run against a live endpoint.  Sampling at temperature 0 is
still not bit-for-bit repeatable on most hosted models.
"""

from __future__ import annotations

import hashlib
import json
import os
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from vietquant.bench.tasks import FINAL_PREFIX, BenchError, Item, format_answer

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
_NON_RETRYABLE = frozenset({400, 401, 403, 404, 405, 422})

Transport = Callable[[str, dict[str, str], bytes], bytes]


class TransportError(RuntimeError):
    """A failed request.  ``status`` is the HTTP status when there was one."""

    def __init__(self, message: str, *, status: int | None = None, retryable: bool = True):
        super().__init__(message)
        self.status = status
        self.retryable = retryable


@dataclass(frozen=True)
class RunOutput:
    """Responses by item id, items that failed (id to message), and usage counters."""

    responses: dict[str, str]
    errors: dict[str, str] = field(default_factory=dict)
    usage: dict[str, int] = field(default_factory=lambda: {"calls": 0, "tokens": 0})
    run: dict[str, Any] = field(default_factory=dict)  # settings that enter the config hash


# ---------------------------------------------------------------------- answers file


def run_answers(
    items: Sequence[Item], path: Path | str, *, ignore_unknown: bool = False
) -> RunOutput:
    """Responses from a JSONL file of ``{"id": ..., "response": ...}`` rows."""
    path = Path(path)
    known = {item.id for item in items}
    responses: dict[str, str] = {}
    unknown: list[str] = []
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise BenchError(f"{path}: cannot read ({exc.strerror or 'error'})") from None
    for number, line in enumerate(lines, 1):
        if not line.strip():
            continue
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
        if ident in responses and responses[ident] != response:
            raise BenchError(f"{path}:{number}: id {ident} appears twice with different responses")
        responses[ident] = response
    if unknown and not ignore_unknown:
        shown = ", ".join(unknown[:3]) + (", ..." if len(unknown) > 3 else "")
        raise BenchError(
            f"{path}: {len(unknown)} id(s) are not among the selected items ({shown}); check "
            "--lang/--category, or pass --ignore-unknown"
        )
    return RunOutput(responses, run={"responses_sha256": _file_sha(path)})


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
        request = urllib.request.Request(url, data=body, headers=headers, method="POST")  # noqa: S310
        # urllib copies request headers to the target of a redirect, even on another host; an
        # unredirected header stays with the host the user configured
        auth = request.headers.pop("Authorization", None)
        if auth is not None:
            request.add_unredirected_header("Authorization", auth)
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310
                return response.read()
        except urllib.error.HTTPError as exc:
            raise TransportError(
                f"endpoint answered HTTP {exc.code}",
                status=exc.code,
                retryable=exc.code not in _NON_RETRYABLE,
            ) from None
        except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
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


def _load_cache(path: Path) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    rows: dict[str, dict[str, Any]] = {}
    lines = path.read_text(encoding="utf-8").splitlines()
    for number, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            if number == len(lines):  # a write cut short by a crash; that item runs again
                break
            raise BenchError(f"{path}:{number}: cache row is not valid JSON") from None
        if isinstance(row, dict) and isinstance(row.get("key"), str):
            rows[row["key"]] = row
    return rows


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


def _parse_reply(raw: bytes) -> tuple[str, int]:
    try:
        data = json.loads(raw)
        content = data["choices"][0]["message"]["content"]
        if isinstance(content, list):  # content parts
            content = "".join(part.get("text", "") for part in content if isinstance(part, dict))
        if not isinstance(content, str):
            raise TypeError
        usage = data.get("usage") or {}
        tokens = usage.get("total_tokens")
        if tokens is None:
            tokens = int(usage.get("prompt_tokens", 0)) + int(usage.get("completion_tokens", 0))
        return content, int(tokens)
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
    cached = _load_cache(cache_path) if cache_path else {}
    responses: dict[str, str] = {}
    errors: dict[str, str] = {}
    usage = {"calls": 0, "tokens": 0}
    lock = threading.Lock()
    abort = threading.Event()
    fatal: list[str] = []
    done = 0
    pending: list[Item] = []
    for item in items:
        row = cached.get(_cache_key(settings, config.model, item))
        if row is not None and isinstance(row.get("response"), str):
            responses[item.id] = row["response"]
        else:
            pending.append(item)
    done = len(responses)
    if on_progress:
        on_progress(done, len(items))

    handle = None
    if cache_path is not None and pending:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        handle = cache_path.open("a", encoding="utf-8")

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
                text, tokens = _parse_reply(send(url, headers, body))
                break
            except TransportError as exc:
                if not exc.retryable:
                    with lock:
                        errors[item.id] = str(exc)
                        if exc.status in _NON_RETRYABLE:  # the same request fails for every item
                            fatal.append(str(exc))
                            abort.set()
                        else:
                            done += 1
                    return
                if attempt >= config.retries:
                    with lock:
                        errors[item.id] = f"{exc} after {attempt + 1} attempt(s)"
                        done += 1
                    return
                attempt += 1
                sleep(config.backoff * 2 ** (attempt - 1))
        with lock:
            responses[item.id] = text
            usage["tokens"] += tokens
            if handle is not None:
                row = {
                    "key": _cache_key(settings, config.model, item),
                    "id": item.id,
                    "response": text,
                    "tokens": tokens,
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
    return RunOutput(responses, errors, usage, settings)
