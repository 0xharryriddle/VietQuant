"""Generation and grading: ask an OpenAI-compatible endpoint, then score the answers.

:func:`generate` samples ``n`` responses per item (one request with ``n`` when the server honours
it, otherwise repeated requests with seeds ``seed + i``), keeps a per-sample cache and retries
like :mod:`vietquant.evalbench.runners`.  ``reasoning`` / ``reasoning_content`` fields of a reply
are recorded next to the answer and are never graded; ``<think>`` blocks inside the answer are cut
before grading (:func:`vietquant.evals.core.final_text`).

:func:`evaluate` grades responses (from :func:`generate` or :func:`responses_from_file`) with
:func:`vietquant.evals.core.score`, sends items whose target uses the ``judge`` scorer to
:func:`vietquant.evals.judge.grade_many`, and returns a ``vietquant.evals.result/1`` document.
The API key is read from ``VIETQUANT_LLM_API_KEY`` only.
"""

from __future__ import annotations

import hashlib
import json
import threading
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import UTC, datetime
from importlib import import_module
from pathlib import Path
from typing import Any

from vietquant.evalbench.runners import (
    _NON_RETRYABLE,
    OpenAIConfig,
    Transport,
    TransportError,
    _load_cache,
    urllib_transport,
)
from vietquant.evals import report
from vietquant.evals.core import (
    EvalError,
    EvalItem,
    Score,
    score,
    scorer_for,
    strip_reasoning,
)

__all__ = [
    "GenConfig",
    "Generation",
    "RunOptions",
    "evaluate",
    "generate",
    "items_sha256",
    "responses_from_file",
    "run_benchmark",
]


@dataclass(frozen=True)
class GenConfig(OpenAIConfig):
    """Endpoint and sampling settings: :class:`OpenAIConfig` plus ``top_p`` and an optional
    ``reasoning_effort`` that is passed through to the server unchanged."""

    top_p: float | None = None
    reasoning_effort: str | None = None

    def __post_init__(self) -> None:
        OpenAIConfig.__post_init__(self)
        if self.top_p is not None and not 0 < self.top_p <= 1:
            raise EvalError("top_p must be in (0, 1]")

    def run_settings(self) -> dict[str, Any]:
        return {
            "temperature": self.temperature,
            "top_p": self.top_p,
            "max_tokens": self.max_tokens,
            "reasoning": self.reasoning_effort,
        }


@dataclass(frozen=True)
class Generation:
    """Responses by item id (index order, failed samples left out), the reasoning and token count
    of each, items that failed (id to message), call and token usage, and the settings used."""

    responses: dict[str, list[str]]
    reasoning: dict[str, list[str]] = field(default_factory=dict)
    tokens: dict[str, list[int]] = field(default_factory=dict)
    errors: dict[str, str] = field(default_factory=dict)
    usage: dict[str, int] = field(default_factory=lambda: {"calls": 0, "tokens": 0})
    settings: dict[str, Any] = field(default_factory=dict)


class _Rejected(Exception):
    """The server refused a request that asked for ``n`` samples."""


class _Stop(Exception):
    """A fatal, non-retryable failure; the whole run is aborted."""


@dataclass(frozen=True)
class _Reply:
    samples: list[tuple[str, str]]  # (content, reasoning)
    tokens: int  # completion tokens of the whole reply
    total: int


def _text(value: Any) -> str:
    if isinstance(value, list):  # content parts
        return "".join(p.get("text", "") for p in value if isinstance(p, dict))
    return value if isinstance(value, str) else ""


def _parse_reply(raw: bytes) -> _Reply:
    try:
        data = json.loads(raw)
        choices = data["choices"]
        if not isinstance(choices, list) or not choices:
            raise TypeError
        samples = []
        for choice in choices:
            message = choice["message"]
            reasoning = message.get("reasoning_content") or message.get("reasoning")
            samples.append((_text(message.get("content")), _text(reasoning)))
        usage = data.get("usage") or {}
        prompt = int(usage.get("prompt_tokens") or 0)
        completion = usage.get("completion_tokens")
        total = usage.get("total_tokens")
        if total is None:
            total = prompt + int(completion or 0)
        if completion is None:
            completion = max(int(total) - prompt, 0)
        return _Reply(samples, int(completion), int(total))
    except (ValueError, KeyError, IndexError, TypeError, AttributeError):
        raise TransportError(
            "endpoint reply is not a chat completion with message content", retryable=False
        ) from None


def _prompt_hash(item: EvalItem) -> str:
    text = json.dumps([dict(m) for m in item.messages], sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _cache_key(settings: Mapping[str, Any], model: str, item: EvalItem, index: int) -> str:
    body = json.dumps(
        [model, dict(settings), item.id, _prompt_hash(item), index],
        sort_keys=True,
        ensure_ascii=False,
    )
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


def generate(
    items: Sequence[EvalItem],
    config: GenConfig,
    *,
    n: int = 1,
    seed: int | None = None,
    cache: Path | str | None = None,
    concurrency: int = 4,
    transport: Transport | None = None,
    sleep: Callable[[float], None] = time.sleep,
    on_progress: Callable[[int, int], None] | None = None,
) -> Generation:
    """Sample ``n`` responses for every item.

    With ``n > 1`` the first request asks for ``n`` choices.  A server that answers with fewer
    choices (or rejects ``n``) is remembered as not supporting it: the remaining samples are
    requested one at a time with seeds ``seed + i`` (``i`` is the sample index; no seed is sent
    when ``seed`` is None).  Samples are cached per index, so a rerun with the same cache file
    only asks for what is missing.  A request that fails for good marks its item in ``errors``;
    an HTTP 400/401/403/404/405/422 aborts the run with :class:`EvalError`.
    """
    if isinstance(n, bool) or not 1 <= n <= 256:
        raise EvalError("n must be a whole number from 1 to 256")
    if isinstance(concurrency, bool) or not 1 <= concurrency <= 64:
        raise EvalError("concurrency must be a whole number from 1 to 64")
    if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)):
        raise EvalError("seed must be a whole number")
    ids = [i.id for i in items]
    if len(set(ids)) != len(ids):
        raise EvalError("item ids are not unique")
    send = transport or urllib_transport(config.timeout)
    settings = {**config.run_settings(), "seed": seed}
    url = f"{config.base_url.rstrip('/')}/chat/completions"
    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    if config.api_key:
        headers["Authorization"] = f"Bearer {config.api_key}"

    cache_path = Path(cache) if cache is not None else None
    cached = _load_cache(cache_path) if cache_path else {}
    slots: dict[str, dict[int, tuple[str, str, int]]] = {}
    errors: dict[str, str] = {}
    usage = {"calls": 0, "tokens": 0}
    lock = threading.Lock()
    abort = threading.Event()
    fatal: list[str] = []
    server_n: list[bool | None] = [None]  # None: not known yet
    done = 0
    pending: list[EvalItem] = []
    for item in items:
        have: dict[int, tuple[str, str, int]] = {}
        for i in range(n):
            row = cached.get(_cache_key(settings, config.model, item, i))
            if row is not None and isinstance(row.get("response"), str):
                have[i] = (
                    row["response"],
                    str(row.get("reasoning") or ""),
                    int(row.get("tokens") or 0),
                )
        slots[item.id] = have
        if len(have) == n:
            done += 1
        else:
            pending.append(item)
    if on_progress:
        on_progress(done, len(items))

    handle = None
    if cache_path is not None and pending:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        handle = cache_path.open("a", encoding="utf-8")

    def body_for(item: EvalItem, count: int, sample_seed: int | None) -> bytes:
        body: dict[str, Any] = {
            "model": config.model,
            "temperature": config.temperature,
            "max_tokens": config.max_tokens,
            "messages": [dict(m) for m in item.messages],
        }
        if config.top_p is not None:
            body["top_p"] = config.top_p
        if config.reasoning_effort:
            body["reasoning_effort"] = config.reasoning_effort
        if sample_seed is not None:
            body["seed"] = sample_seed
        if count > 1:
            body["n"] = count
        return json.dumps(body, ensure_ascii=False).encode("utf-8")

    def call(body: bytes, *, probing: bool = False) -> _Reply:
        attempt = 0
        while True:
            if abort.is_set():
                raise _Stop
            with lock:
                usage["calls"] += 1
            try:
                reply = _parse_reply(send(url, headers, body))
            except TransportError as exc:
                if probing and exc.status in (400, 422):
                    raise _Rejected from None
                if not exc.retryable:
                    if exc.status in _NON_RETRYABLE:  # the same request fails for every item
                        with lock:
                            fatal.append(str(exc))
                        abort.set()
                        raise _Stop from None
                    raise
                if attempt >= config.retries:
                    raise TransportError(f"{exc} after {attempt + 1} attempt(s)") from None
                attempt += 1
                sleep(config.backoff * 2 ** (attempt - 1))
                continue
            with lock:
                usage["tokens"] += reply.total
            return reply

    def store(item: EvalItem, index: int, text: str, reasoning: str, tokens: int) -> None:
        with lock:
            slots[item.id][index] = (text, reasoning, tokens)
            if handle is not None:
                row = {
                    "key": _cache_key(settings, config.model, item, index),
                    "id": item.id,
                    "index": index,
                    "response": text,
                    "reasoning": reasoning,
                    "tokens": tokens,
                }
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                handle.flush()

    def work(item: EvalItem) -> None:
        nonlocal done
        if abort.is_set():
            return
        try:
            missing = [i for i in range(n) if i not in slots[item.id]]
            if len(missing) > 1 and server_n[0] is not False:
                try:
                    reply = call(body_for(item, len(missing), seed), probing=True)
                except _Rejected:
                    server_n[0] = False
                else:
                    got = reply.samples[: len(missing)]
                    server_n[0] = len(got) == len(missing)
                    each = reply.tokens // max(len(reply.samples), 1)
                    for index, (text, reasoning) in zip(missing, got, strict=False):
                        store(item, index, text, reasoning, each)
                    missing = missing[len(got) :]
            for index in missing:
                sample_seed = None if seed is None else seed + index
                reply = call(body_for(item, 1, sample_seed))
                text, reasoning = reply.samples[0]
                store(item, index, text, reasoning, reply.tokens)
        except TransportError as exc:
            with lock:
                errors[item.id] = str(exc)
        except _Stop:
            return
        with lock:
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
        have = sum(1 for s in slots.values() if len(s) == n)
        raise EvalError(
            f"{fatal[0]}; stopped after {have} of {len(items)} items "
            f"({'cached in ' + str(cache_path) if cache_path else 'no cache file was given'})"
        )
    responses: dict[str, list[str]] = {}
    reasoning: dict[str, list[str]] = {}
    tokens: dict[str, list[int]] = {}
    for item in items:
        got = [slots[item.id][i] for i in sorted(slots[item.id])]
        if got:
            responses[item.id] = [g[0] for g in got]
            reasoning[item.id] = [g[1] for g in got]
            tokens[item.id] = [g[2] for g in got]
    return Generation(responses, reasoning, tokens, errors, usage, {**settings, "n": n})


# ---------------------------------------------------------------------- responses file


def responses_from_file(path: Path | str) -> dict[str, list[str]]:
    """Responses from JSONL rows ``{"id", "response"}`` or ``{"id", "responses": [...]}``."""
    path = Path(path)
    out: dict[str, list[str]] = {}
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            raise EvalError(f"{path}:{number}: not valid JSON") from None
        if not isinstance(row, dict) or not isinstance(row.get("id"), str):
            raise EvalError(f"{path}:{number}: expected an object with a string id")
        if "responses" in row:
            texts = row["responses"]
            if not isinstance(texts, list) or not all(isinstance(t, str) for t in texts):
                raise EvalError(f"{path}:{number}: responses must be a list of strings")
        elif isinstance(row.get("response"), str):
            texts = [row["response"]]
        else:
            raise EvalError(f"{path}:{number}: expected a response or responses field")
        if row["id"] in out:
            raise EvalError(f"{path}:{number}: duplicate id {row['id']}")
        out[row["id"]] = list(texts)
    if not out:
        raise EvalError(f"{path}: no responses")
    return out


# ---------------------------------------------------------------------- grading


def items_sha256(items: Iterable[EvalItem]) -> str:
    """Fingerprint of what a model is asked and graded against: ids, prompts and targets."""
    digest = hashlib.sha256()
    for item in items:
        row = [item.id, [dict(m) for m in item.messages], item.target.to_dict()]
        digest.update(json.dumps(row, sort_keys=True, ensure_ascii=False).encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def _config_hash(sha: str, model: str, runner: str, settings: Mapping[str, Any], judge: Any) -> str:
    body = {
        "items_sha256": sha,
        "model": model,
        "runner": runner,
        "settings": dict(settings),
        "judge": _judge_settings(judge),
    }
    text = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _judge_settings(judge: Any) -> dict[str, Any] | None:
    if judge is None:
        return None
    return import_module("vietquant.evals.judge").judge_settings(judge)


def _register_scorers() -> None:
    """Import the modules that register the ``judge`` and ``graph_f1`` scorers."""
    for name in ("judge", "graph"):
        try:
            import_module(f"vietquant.evals.{name}")
        except ModuleNotFoundError as exc:
            if exc.name != f"vietquant.evals.{name}":
                raise


def _spec_of(benchmark: str, spec: Any) -> dict[str, Any]:
    if spec is not None:
        return spec if isinstance(spec, dict) else spec.to_dict()
    try:
        return import_module("vietquant.evals.registry").get(benchmark).to_dict()
    except (ImportError, KeyError, EvalError):
        return {"id": benchmark}


def _sample(text: str, graded: Score, tokens: int, reasoning: str) -> dict[str, Any]:
    row: dict[str, Any] = {
        "response": text,
        "score": float(graded.value),
        "read": graded.read,
        "label": graded.label,
        "tokens": tokens,
    }
    if reasoning:
        row["reasoning"] = reasoning
    if graded.detail:
        row["detail"] = graded.detail
    return row


def evaluate(
    source: str | Sequence[EvalItem],
    responses: Mapping[str, Sequence[str]],
    *,
    spec: Any = None,
    judge: Any = None,
    model: str,
    label: str | None = None,
    runner: str = "responses",
    settings: Mapping[str, Any] | None = None,
    split: str | None = None,
    limit: int | None = None,
    sample: int | None = None,
    sample_seed: int = 0,
    offline: bool = False,
    reasoning: Mapping[str, Sequence[str]] | None = None,
    tokens: Mapping[str, Sequence[int]] | None = None,
    usage: Mapping[str, int] | None = None,
    errors: Mapping[str, str] | None = None,
    date: str | None = None,
    ignore_unknown: bool = False,
) -> dict[str, Any]:
    """Grade ``responses`` (id to sampled texts) and build the result document.

    ``source`` is a benchmark id (loaded with :func:`vietquant.evals.fetch.load_items`) or the
    items themselves.  Items with fewer than ``n`` responses are padded with empty samples that
    score 0, so a failed request lowers the mean; ``missing`` counts items without any response.
    Items whose target uses the ``judge`` scorer are graded by ``judge`` (a judge config of
    :mod:`vietquant.evals.judge`).
    """
    if isinstance(source, str):
        spec_obj = spec
        if spec_obj is None:
            spec_obj = import_module("vietquant.evals.registry").get(source)
        fetch = import_module("vietquant.evals.fetch")
        items = fetch.load_items(
            source,
            split=split,
            limit=limit,
            sample=sample,
            sample_seed=sample_seed,
            offline=offline,
        )
        spec_doc = _spec_of(source, spec_obj)
    else:
        items = list(source)
        if not items:
            raise EvalError("no items to evaluate")
        spec_doc = _spec_of(items[0].benchmark, spec)
    if not items:
        raise EvalError("no items to evaluate")
    benchmark = items[0].benchmark
    if any(i.benchmark != benchmark for i in items):
        raise EvalError("items come from more than one benchmark")
    known = {i.id for i in items}
    extra = sorted(set(responses) - known)
    if extra and not ignore_unknown:
        raise EvalError(
            f"{len(extra)} response id(s) match no item (first: {extra[0]}); "
            "wrong benchmark or split? pass --ignore-unknown to skip them"
        )
    n = max([len(v) for v in responses.values()] + [int((settings or {}).get("n") or 1), 1])
    reasoning = reasoning or {}
    tokens = tokens or {}

    _register_scorers()
    scores: dict[str, list[Score]] = {}
    judged = [i for i in items if i.target.scorer == "judge" and responses.get(i.id)]
    judge_errors: list[str] = []
    judge_usage = {"calls": 0, "tokens": 0}
    if judged:
        scorer_for("judge")
        if judge is None:
            raise EvalError(
                f"{benchmark} is graded by an LLM judge; set --judge-model (and --judge-base-url)"
            )
        grade_many = import_module("vietquant.evals.judge").grade_many
        for item in judged:
            scores[item.id] = []
        for k in range(n):
            round_items = [i for i in judged if k < len(responses[i.id])]
            if not round_items:
                break
            out = grade_many(
                round_items,
                {i.id: strip_reasoning(responses[i.id][k]) for i in round_items},
                judge,
            )
            for key in judge_usage:
                judge_usage[key] += int(out.usage.get(key, 0))
            for item in round_items:
                got = out.scores.get(item.id)
                if got is None:
                    judge_errors.append(item.id)
                    got = Score(0.0, None, detail=f"judge failed: {out.errors.get(item.id, '')}")
                scores[item.id].append(got)
    for item in items:
        if item.id not in scores:
            scores[item.id] = [score(item.target, t) for t in responses.get(item.id, ())]

    samples: dict[str, list[dict[str, Any]]] = {}
    missing = 0
    for item in items:
        texts = list(responses.get(item.id, ()))
        if not texts:
            missing += 1
        toks = list(tokens.get(item.id, ()))
        reas = list(reasoning.get(item.id, ()))
        rows = [
            _sample(
                t,
                scores[item.id][k],
                toks[k] if k < len(toks) else 0,
                reas[k] if k < len(reas) else "",
            )
            for k, t in enumerate(texts)
        ]
        rows += [_sample("", Score(0.0, None), 0, "") for _ in range(n - len(rows))]
        samples[item.id] = rows
    sha = items_sha256(items)
    used = {k: int(v) for k, v in (usage or {}).items()}
    run_settings = {"temperature": None, "top_p": None, "max_tokens": None, "seed": None}
    run_settings.update(settings or {})
    run_settings["n"] = n
    result: dict[str, Any] = {
        "schema": report.RESULT_SCHEMA,
        "benchmark": benchmark,
        "spec": spec_doc,
        "split": split or items[0].split,
        "items_sha256": sha,
        "model": model,
        "label": label or model,
        "runner": runner,
        "settings": run_settings,
        "date": date or datetime.now(UTC).date().isoformat(),
        "config_hash": _config_hash(sha, label or model, runner, run_settings, judge),
        "samples": samples,
        "metrics": report.compute_metrics(items, samples),
        "n_items": len(items),
        "missing": missing,
        "errors": sorted({*(errors or ()), *judge_errors}),
        "usage": used,
    }
    if judge is not None:
        result["judge"] = _judge_settings(judge)
        result["usage"]["judge_calls"] = judge_usage["calls"]
        result["usage"]["judge_tokens"] = judge_usage["tokens"]
    groups = {i.id: i.group for i in items if i.group != i.id}
    if groups:
        result["groups"] = groups
    return result


# ---------------------------------------------------------------------- run one benchmark


@dataclass(frozen=True)
class RunOptions:
    """How :func:`run_benchmark` samples and where the items come from."""

    n: int = 1
    seed: int | None = None
    split: str | None = None
    limit: int | None = None
    sample: int | None = None
    sample_seed: int = 0
    cache: Path | str | None = None
    concurrency: int = 4
    offline: bool = False
    date: str | None = None
    judge: Any = None


def run_benchmark(
    benchmark_id: str,
    config: GenConfig,
    options: RunOptions | None = None,
    *,
    label: str | None = None,
    transport: Transport | None = None,
    sleep: Callable[[float], None] = time.sleep,
    on_progress: Callable[[int, int], None] | None = None,
) -> dict[str, Any]:
    """Load the benchmark, sample from the endpoint, grade, and return the result document."""
    opts = options or RunOptions()
    registry = import_module("vietquant.evals.registry")
    spec = registry.get(benchmark_id)
    if spec.tier == "adapter":
        raise EvalError(
            f"{benchmark_id} needs an outside environment; use 'vietquant evals export' to get "
            "its tasks and 'vietquant evals import' to bring the results back"
        )
    fetch = import_module("vietquant.evals.fetch")
    items = fetch.load_items(
        benchmark_id,
        split=opts.split,
        limit=opts.limit,
        sample=opts.sample,
        sample_seed=opts.sample_seed,
        offline=opts.offline,
    )
    gen = generate(
        items,
        config,
        n=opts.n,
        seed=opts.seed,
        cache=opts.cache,
        concurrency=opts.concurrency,
        transport=transport,
        sleep=sleep,
        on_progress=on_progress,
    )
    return evaluate(
        items,
        gen.responses,
        spec=spec,
        judge=opts.judge,
        model=config.model,
        label=label,
        runner="openai",
        settings=gen.settings,
        split=opts.split or spec.eval_split,
        reasoning=gen.reasoning,
        tokens=gen.tokens,
        usage=gen.usage,
        errors=gen.errors,
        date=opts.date,
    )
