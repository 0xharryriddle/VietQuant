"""LLM-as-judge grading for free-form answers (scorer ``judge``), standard library only.

Items whose target names the scorer ``judge`` cannot be graded by a pure function: the runner
sends them to :func:`grade_many`, which asks a judge model (any OpenAI-compatible endpoint, over
the transport of :mod:`vietquant.evalbench.runners`) and parses a verdict.  Called as a plain
scorer, ``judge`` raises :class:`~vietquant.evals.core.EvalError` saying that an endpoint is needed.

What the judge reads comes from ``Target.meta``:

* ``judge_kind``: ``"finsearchcomp"``, ``"vals"`` or ``"generic"`` (default).
* ``reference``: the reference answer text; ``rubric``: free text (generic) or a list of
  ``{"operator": "correctness" | "contradiction", "criteria": ...}`` (vals).
* finsearchcomp also takes ``judge_system``, ``judge_template`` (placeholders ``{prompt}``,
  ``{response_reference}``, ``{ground_truth}``, ``{response}``) and ``ground_truth``: the grading
  prompts FinSearchComp publishes with each item, used verbatim.

The ``vals`` prompt is VietQuant's own reading of the published Finance Agent rubric (the Vals
judge prompt is not public): a response is correct when every ``correctness`` criterion is met
and no ``contradiction`` criterion is triggered.  Scores from it are not Vals leaderboard scores.

Each item is asked ``n`` times (``JudgeConfig.n``) and the verdict is the mode of the votes (a
tie goes to the lower, stricter value).  The judge model, ``n`` and temperature are returned in
:attr:`JudgeOutput.judge` so a result records who graded it.  Replies are parsed leniently (JSON
anywhere in the text, then ``score`` / ``correct`` fields, then a final ``correct``/``incorrect``
word); a reply that yields no verdict, or a verdict ``null``, leaves the item ungraded and
reports it in ``errors`` rather than guessing.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from vietquant.evalbench.runners import (
    OpenAIConfig,
    Transport,
    TransportError,
    _load_cache,
    _parse_reply,
    urllib_transport,
)
from vietquant.evalbench.tasks import BenchError
from vietquant.evals.core import (
    EvalError,
    EvalItem,
    Score,
    Target,
    register_scorer,
    strip_reasoning,
)

__all__ = [
    "JudgeConfig",
    "JudgeOutput",
    "build_prompt",
    "grade_many",
    "judge_settings",
    "parse_verdict",
]

_FATAL = frozenset({400, 401, 403, 404, 405, 422})

GENERIC_SYSTEM = (
    "You are a strict grader. You receive a question, a reference answer, optionally a grading "
    "rubric, and a candidate response. Decide whether the response is correct: it must give the "
    "same final answer as the reference (equivalent numbers, units and wording count as the "
    "same), satisfy every rubric point, and contain nothing that contradicts the reference. Do "
    "not answer the question yourself and do not reward effort, length or confidence. An empty "
    "or evasive response is incorrect.\n"
    'Reply with one JSON object and nothing after it: {"correct": true | false, "reason": '
    '"<one or two sentences>"}.'
)

VALS_SYSTEM = (
    "You are a strict grader of answers to financial research questions. You receive a "
    "question, a reference answer, a numbered list of criteria and a candidate response. Each "
    "criterion has an operator:\n"
    "- correctness: the response must contain this information (equivalent numbers, units and "
    "wording count). Set met to true only if it does.\n"
    "- contradiction: the response must not contradict this statement. Set met to true only if "
    "the response contradicts it.\n"
    "Do not answer the question yourself. Judge each criterion separately from the response "
    "alone.\n"
    'Reply with one JSON object and nothing after it: {"criteria": [{"id": 1, "met": true | '
    'false}, ...], "correct": true | false, "reason": "<one or two sentences>"}, where correct '
    "is true only if every correctness criterion is met and no contradiction criterion is met."
)

_REGISTERED_ERROR = (
    "the 'judge' scorer needs a judge endpoint (--judge-model and VIETQUANT_JUDGE_BASE_URL or "
    "--judge-base-url); the runner grades these items through "
    "vietquant.evals.judge.grade_many instead of scoring them in process"
)


@register_scorer("judge")
def _needs_endpoint(target: Target, response: str) -> Score:
    raise EvalError(_REGISTERED_ERROR)


# ---------------------------------------------------------------------- configuration


@dataclass(frozen=True)
class JudgeConfig:
    """The judge endpoint (an :class:`~vietquant.evalbench.runners.OpenAIConfig`, temperature 0 by
    default) and the number of votes ``n`` per item."""

    endpoint: OpenAIConfig
    n: int = 1

    def __post_init__(self) -> None:
        if isinstance(self.n, bool) or not isinstance(self.n, int) or not 1 <= self.n <= 9:
            raise EvalError("judge votes n must be a whole number from 1 to 9")

    @property
    def model(self) -> str:
        return self.endpoint.model

    @classmethod
    def from_env(
        cls, model: str, *, base_url: str | None = None, n: int = 1, **kwargs: Any
    ) -> JudgeConfig:
        """Endpoint from ``base_url`` or ``VIETQUANT_JUDGE_BASE_URL`` (then
        ``VIETQUANT_LLM_BASE_URL``); key from ``VIETQUANT_JUDGE_API_KEY`` (then
        ``VIETQUANT_LLM_API_KEY``, may be empty for a local server)."""
        url = (
            base_url
            or os.environ.get("VIETQUANT_JUDGE_BASE_URL")
            or os.environ.get("VIETQUANT_LLM_BASE_URL")
            or ""
        ).strip()
        if not url:
            raise EvalError("set VIETQUANT_JUDGE_BASE_URL or pass a judge base URL")
        key = (
            os.environ.get("VIETQUANT_JUDGE_API_KEY")
            or os.environ.get("VIETQUANT_LLM_API_KEY")
            or ""
        ).strip()
        try:
            return cls(OpenAIConfig(base_url=url, model=model, api_key=key, **kwargs), n=n)
        except BenchError as exc:
            raise EvalError(str(exc)) from None


def judge_settings(config: JudgeConfig) -> dict[str, Any]:
    """What a verdict depends on (cache key and result record): model, votes, sampling."""
    return {
        "model": config.model,
        "n": config.n,
        "temperature": config.endpoint.temperature,
        "max_tokens": config.endpoint.max_tokens,
    }


@dataclass(frozen=True)
class JudgeOutput:
    """Scores by item id, items left ungraded (id to message), usage, and the judge settings."""

    scores: dict[str, Score]
    errors: dict[str, str] = field(default_factory=dict)
    usage: dict[str, int] = field(default_factory=lambda: {"calls": 0, "tokens": 0})
    judge: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------- prompts


def _text(value: Any) -> str:
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)


def _question(item: EvalItem) -> str:
    for message in reversed(item.messages):
        if message.get("role") == "user":
            return message.get("content", "")
    return ""


def _fill(template: str, values: Mapping[str, str]) -> str:
    out = template
    for key, value in values.items():
        out = out.replace("{" + key + "}", value)
    return out


def _criteria(meta: Mapping[str, Any]) -> list[tuple[str, str]]:
    rubric = meta.get("rubric")
    if isinstance(rubric, str):
        try:
            rubric = json.loads(rubric)
        except ValueError:
            return []
    out = []
    if isinstance(rubric, list):
        for entry in rubric:
            if isinstance(entry, Mapping):
                op = str(entry.get("operator", "correctness")).lower()
                out.append(
                    (
                        op if op in {"correctness", "contradiction"} else "correctness",
                        _text(entry.get("criteria", "")),
                    )
                )
    return out


def build_prompt(item: EvalItem, response: str) -> tuple[str, str]:
    """``(system, user)`` messages asking the judge to grade ``response`` for ``item``."""
    meta = item.target.meta
    kind = str(meta.get("judge_kind", "generic"))
    question = _question(item)
    reference = _text(meta.get("reference", item.target.value))
    answer = strip_reasoning(response)
    if kind == "finsearchcomp":
        system, template = meta.get("judge_system"), meta.get("judge_template")
        if not isinstance(system, str) or not isinstance(template, str):
            raise EvalError(f"{item.id}: finsearchcomp item lacks judge_system/judge_template")
        user = _fill(
            template,
            {
                "prompt": question,
                "response_reference": reference,
                "ground_truth": _text(meta.get("ground_truth", "")),
                "response": answer,
            },
        )
        return system, user
    if kind == "vals":
        criteria = _criteria(meta)
        if not criteria:
            raise EvalError(f"{item.id}: vals item has no rubric criteria")
        lines = [f"{i}. [{op}] {text}" for i, (op, text) in enumerate(criteria, 1)]
        user = (
            f"Question:\n{question}\n\nReference answer:\n{reference}\n\nCriteria:\n"
            + "\n".join(lines)
            + f"\n\nCandidate response:\n{answer}"
        )
        return VALS_SYSTEM, user
    if kind != "generic":
        raise EvalError(f"{item.id}: unknown judge_kind {kind!r}")
    parts = [f"Question:\n{question}", f"Reference answer:\n{reference}"]
    rubric = meta.get("rubric")
    if rubric:
        parts.append(f"Rubric:\n{_text(rubric)}")
    parts.append(f"Candidate response:\n{answer}")
    return GENERIC_SYSTEM, "\n\n".join(parts)


# ---------------------------------------------------------------------- verdict parsing

_KEYS = ("correct", "answer_score", "score", "verdict", "is_correct", "passed")
_FALLBACK = re.compile(
    r"""["']?(correct|answer_score|score|verdict)["']?\s*[:=]\s*["']?(true|false|null|[01](?:\.\d+)?)""",
    re.IGNORECASE,
)
_LAST_WORD = re.compile(r"^\W*(correct|incorrect|pass|fail)\W*$", re.IGNORECASE)


def _objects(text: str) -> list[Any]:
    """Every JSON object embedded in ``text``, in order (balanced-brace scan)."""
    found: list[Any] = []
    decoder = json.JSONDecoder()
    index = text.find("{")
    while index != -1:
        try:
            value, end = decoder.raw_decode(text, index)
        except ValueError:
            index = text.find("{", index + 1)
            continue
        if isinstance(value, dict):
            found.append(value)
        index = text.find("{", end if end > index else index + 1)
    return found


def _as_vote(value: Any) -> float | None | bool:
    """1.0/0.0 for a verdict value, ``None`` for null/"null", ``False`` when unrecognised."""
    if value is None:
        return None
    if isinstance(value, bool):
        return 1.0 if value else 0.0
    if isinstance(value, (int, float)):
        return float(value) if 0 <= value <= 1 else False
    if isinstance(value, str):
        word = value.strip().lower()
        if word in {"null", "none", "n/a", ""}:
            return None
        if word in {"true", "correct", "yes", "pass", "1", "1.0"}:
            return 1.0
        if word in {"false", "incorrect", "no", "fail", "0", "0.0"}:
            return 0.0
    return False


def _vals_vote(obj: Mapping[str, Any], expected: Sequence[str]) -> float | None:
    """Verdict from per-criterion flags, checked against the operators; ``None`` if unusable."""
    flags = obj.get("criteria")
    if not isinstance(flags, list) or len(flags) != len(expected):
        return None
    met: list[bool] = []
    for entry in flags:
        raw = entry.get("met") if isinstance(entry, Mapping) else entry
        vote = _as_vote(raw)
        if vote is False or vote is None:
            return None
        met.append(vote == 1.0)
    ok = all(m for m, op in zip(met, expected, strict=True) if op == "correctness") and not any(
        m for m, op in zip(met, expected, strict=True) if op == "contradiction"
    )
    return 1.0 if ok else 0.0


def parse_verdict(text: str, operators: Sequence[str] | None = None) -> tuple[float | None, str]:
    """``(value, reason)`` from a judge reply; ``value`` is 1.0, 0.0 or ``None`` (abstained or
    unreadable).  ``operators`` are the criterion operators of a vals prompt: when the reply
    lists per-criterion flags they decide the verdict, else the ``correct`` field does."""
    body = strip_reasoning(text)
    for obj in reversed(_objects(body)):
        reason = obj.get("reason") or obj.get("scoring_basis") or obj.get("explanation") or ""
        if operators:
            value = _vals_vote(obj, operators)
            if value is not None:
                return value, str(reason)
        for key in _KEYS:
            if key in obj:
                vote = _as_vote(obj[key])
                if vote is False:
                    continue
                return vote, str(reason)  # type: ignore[return-value]
    matches = _FALLBACK.findall(body)
    if matches:
        vote = _as_vote(matches[-1][1])
        if vote is not False:
            return vote, ""  # type: ignore[return-value]
    lines = [line for line in body.splitlines() if line.strip()]
    if lines:
        word = _LAST_WORD.match(lines[-1])
        if word:
            return (1.0 if word.group(1).lower() in {"correct", "pass"} else 0.0), ""
    return None, ""


def _mode(votes: Sequence[float]) -> float:
    counts = Counter(votes)
    top = max(counts.values())
    return min(v for v, c in counts.items() if c == top)  # a tie goes to the stricter value


# ---------------------------------------------------------------------- grading


def _cache_key(settings: Mapping[str, Any], system: str, user: str, vote: int) -> str:
    body = json.dumps([dict(settings), system, user, vote], sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


def grade_many(
    items: Sequence[EvalItem],
    responses: Mapping[str, str],
    config: JudgeConfig,
    transport: Transport | None = None,
    cache: Path | str | None = None,
    *,
    concurrency: int = 4,
    sleep: Callable[[float], None] = time.sleep,
) -> JudgeOutput:
    """Grade ``responses`` (item id to response) of the ``judge`` items among ``items``.

    Items without a response are skipped; an empty response scores 0 without a call.  Verdicts
    are cached per prompt, judge model and vote in the JSONL ``cache`` file, and failed calls
    are not cached.  An HTTP 400/401/403/404 stops the run with :class:`EvalError`.
    """
    if isinstance(concurrency, bool) or not 1 <= concurrency <= 64:
        raise EvalError("concurrency must be a whole number from 1 to 64")
    endpoint = config.endpoint
    send = transport or urllib_transport(endpoint.timeout)
    settings = judge_settings(config)
    url = f"{endpoint.base_url.rstrip('/')}/chat/completions"
    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    if endpoint.api_key:
        headers["Authorization"] = f"Bearer {endpoint.api_key}"

    scores: dict[str, Score] = {}
    errors: dict[str, str] = {}
    usage = {"calls": 0, "tokens": 0}
    lock = threading.Lock()
    abort = threading.Event()
    fatal: list[str] = []
    cache_path = Path(cache) if cache is not None else None
    try:
        cached = _load_cache(cache_path) if cache_path else {}
    except BenchError as exc:
        raise EvalError(str(exc)) from None
    handle = None
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        handle = cache_path.open("a", encoding="utf-8")

    todo: list[tuple[EvalItem, str, str, Sequence[str] | None]] = []
    for item in items:
        if item.target.scorer != "judge" or item.id not in responses:
            continue
        response = responses[item.id]
        if not strip_reasoning(response):
            scores[item.id] = Score(0.0, "incorrect", detail="empty response")
            continue
        system, user = build_prompt(item, response)
        ops = (
            [op for op, _ in _criteria(item.target.meta)]
            if item.target.meta.get("judge_kind") == "vals"
            else None
        )
        todo.append((item, system, user, ops))

    def ask(system: str, user: str, vote: int) -> str:
        key = _cache_key(settings, system, user, vote)
        row = cached.get(key)
        if row is not None and isinstance(row.get("response"), str):
            return row["response"]
        body = json.dumps(
            {
                "model": endpoint.model,
                "temperature": endpoint.temperature,
                "max_tokens": endpoint.max_tokens,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
            },
            ensure_ascii=False,
        ).encode("utf-8")
        attempt = 0
        while True:
            with lock:
                usage["calls"] += 1
            try:
                text, tokens = _parse_reply(send(url, headers, body))
                break
            except TransportError as exc:
                if not exc.retryable or attempt >= endpoint.retries:
                    if exc.status in _FATAL:
                        with lock:
                            fatal.append(str(exc))
                        abort.set()
                    raise
                attempt += 1
                sleep(endpoint.backoff * 2 ** (attempt - 1))
        with lock:
            usage["tokens"] += tokens
            if handle is not None:
                handle.write(
                    json.dumps({"key": key, "response": text, "tokens": tokens}, ensure_ascii=False)
                    + "\n"
                )
                handle.flush()
        return text

    def work(entry: tuple[EvalItem, str, str, Sequence[str] | None]) -> None:
        item, system, user, ops = entry
        if abort.is_set():
            return
        votes: list[float] = []
        reasons: list[str] = []
        try:
            for vote in range(config.n):
                value, reason = parse_verdict(ask(system, user, vote), ops)
                if value is None:
                    with lock:
                        errors[item.id] = "judge reply holds no verdict (abstained or unreadable)"
                    return
                votes.append(value)
                reasons.append(reason)
        except TransportError as exc:
            with lock:
                errors[item.id] = f"{exc}"
            return
        final = _mode(votes)
        picked = next(r for v, r in zip(votes, reasons, strict=True) if v == final)
        detail = f"judge {config.model}: votes {','.join(f'{v:g}' for v in votes)}"
        if picked:
            detail += f"; {picked}"
        with lock:
            scores[item.id] = Score(
                final, "correct" if final == 1.0 else "incorrect", detail=detail
            )

    try:
        with ThreadPoolExecutor(max_workers=concurrency) as pool:
            list(pool.map(work, todo))
    finally:
        if handle is not None:
            handle.close()
    if fatal:
        raise EvalError(f"judge endpoint refused the request ({fatal[0]}); graded {len(scores)}")
    return JudgeOutput(scores, errors, usage, settings)
