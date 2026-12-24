"""Optional language-model planner: an OpenAI-compatible ``/chat/completions`` call over ``urllib``.

The model is asked for a small JSON proposal (``intent``, ``params``, ``data``).  It is never
trusted: the proposal is validated strictly (known intent, known parameter names, types and
ranges), and the hypothesis, rejection rule and tool steps are then rebuilt by the same engine
that serves the rule-based planner, so a model cannot weaken the rejection rule or add a tool
that the schema does not allow.  Advice questions are refused locally and never reach the model.

Configuration comes from the environment only: ``VIETQUANT_LLM_BASE_URL`` (for example
``https://api.openai.com/v1``), ``VIETQUANT_LLM_API_KEY`` and ``VIETQUANT_LLM_MODEL``.  The key
is sent as a bearer token and never logged, stored or put in an error message.  Token usage is
recorded into the card's cost.  Tests pass a ``transport`` instead of touching the network.
"""

from __future__ import annotations

import http.client
import json
import os
import re
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping
from datetime import date
from typing import Any

from vietquant.ask.intents import (
    ALIASES,
    INTENTS,
    MAX_BAND_HORIZON,
    MAX_FACTOR_HORIZON,
    VOLATILITY_ALIAS,
    detect_lang,
    parse_question,
)
from vietquant.ask.plan import AskError, ResearchPlan, _check_market, finish_plan
from vietquant.ask.venue import TOPICS
from vietquant.card import Meter
from vietquant.core.jsonio import _refusal_reason

__all__ = ["Transport", "llm_settings", "plan_with_llm", "validate_proposal"]

Transport = Callable[[str, dict[str, str], bytes, float], bytes]
MAX_RESPONSE_BYTES = 1_000_000
TIMEOUT_S = 60.0
ENV = ("VIETQUANT_LLM_BASE_URL", "VIETQUANT_LLM_API_KEY", "VIETQUANT_LLM_MODEL")

_INT = (int,)
_METRICS = ("sharpe", "volatility", "max_drawdown", "total_return")
_EFFECTS = ("day_of_week", "month", "turn_of_month", "half_year", "quarter_end")
_CALENDAR = {"day_of_week": (0, 4), "month": (1, 12)}  # the values of the effects that have one
_ALIAS = tuple(ALIASES)
# a strategy's own parameters; "fast": 1 is the price itself
_OWN: dict[str, tuple[str, Any]] = {
    "fast": ("int", (1, 400)), "slow": ("int", (3, 400)), "lookback": ("int", (2, 400)),
    "skip": ("int", (0, 100)), "window": ("int", (2, 400)), "top": ("int", (1, 8)),
    "entry": ("float", (0.1, 5.0)), "target_vol": ("float", (0.01, 1.0)),
}  # fmt: skip
_STRAT: dict[str, tuple[str, Any]] = {"alias": ("choice", _ALIAS), **_OWN}
_FEES: dict[str, tuple[str, Any]] = {
    "cost_bps": ("float", (0.0, 500.0)),
    "sell_tax_bps": ("float", (0.0, 200.0)),
}
_SIDES: dict[str, tuple[str, Any]] = {
    "treat": ("choice", _ALIAS), "treat_params": ("own", None),
    "base": ("choice", _ALIAS), "base_params": ("own", None),
    "metric": ("choice", _METRICS), **_FEES,
}  # fmt: skip
# intent -> allowed parameter names with a (kind, bound) check each
PARAMS: dict[str, dict[str, tuple[str, Any]]] = {
    "trend": _STRAT,
    "momentum": _STRAT,
    "reversal": _STRAT,
    "lookahead": _STRAT,
    "cost": {**_STRAT, **_FEES},
    "compare": _SIDES,
    "portfolio": {
        **_SIDES,
        "rebalance": ("bool", None),
        "treat_every": ("int", (1, 252)),
        "base_every": ("int", (1, 252)),
    },  # fmt: skip
    "seasonality": {
        "effect": ("choice", _EFFECTS),
        "value": ("int", (0, 12)),
        "named": ("bool", None),
        "side": ("choice", ("higher", "lower")),
        "against": ("int", (0, 12)),
    },  # fmt: skip
    "regime": {
        "subject": ("choice", ("market", "trend", "momentum")),
        "better": ("choice", ("low", "high")),
        **_STRAT,
    },
    "autocorr": {"transform": ("choice", ("level", "abs", "square")), "lag": ("int", (1, 20))},
    "volatility": {
        "mode": ("choice", tuple(VOLATILITY_ALIAS)),
        "window": _OWN["window"],
        "target_vol": _OWN["target_vol"],
    },
    "factor": {
        "expressions": ("exprs", None),
        "presets": ("presets", None),
        "window": _OWN["window"],
        "horizon": ("int", (1, MAX_FACTOR_HORIZON)),
        "negative": ("bool", None),
    },
    "market_rules": {"market": ("market", None), "topics": ("topics", None), "on": ("date", None)},
    "price_band": {
        "side": ("choice", ("up", "down")),
        "horizon": ("int", (1, MAX_BAND_HORIZON)),
        "reversal": ("bool", None),
    },
    "sizing": {},
    "portfolio_risk": {},
    "advice": {},
}
_DATA_KEYS = ("days", "market", "symbols")


def llm_settings(env: Mapping[str, str] | None = None) -> tuple[str, str, str]:
    """``(base_url, api_key, model)`` from the environment; names the missing variable."""
    env = os.environ if env is None else env
    missing = [name for name in ENV if not env.get(name)]
    if missing:
        raise AskError(f"--llm needs environment variable(s) {', '.join(missing)}")
    base = env[ENV[0]].rstrip("/")
    if not re.match(r"^https?://", base):
        raise AskError(f"{ENV[0]} must start with http:// or https://")
    return base, env[ENV[1]], env[ENV[2]]


def _urllib_transport(url: str, headers: dict[str, str], body: bytes, timeout: float) -> bytes:
    request = urllib.request.Request(url, data=body, headers=headers, method="POST")
    # urllib copies request headers to the target of a redirect, even on another host; an
    # unredirected header stays with the host the user configured
    auth = request.headers.pop("Authorization", None)
    if auth is not None:
        request.add_unredirected_header("Authorization", auth)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            reply: bytes = response.read(MAX_RESPONSE_BYTES + 1)
            if response.length and len(reply) <= MAX_RESPONSE_BYTES:  # read(n) takes it as whole
                raise http.client.IncompleteRead(reply, response.length)
            return reply
    except urllib.error.HTTPError as exc:
        why = _refusal_reason(exc, auth)
        raise AskError(f"language-model service answered HTTP {exc.code}{why}") from None
    except (OSError, ValueError, http.client.HTTPException) as exc:
        # a ValueError ("Invalid header value b'Bearer ...'") quotes the key: the type only
        reason = getattr(exc, "reason", exc)
        raise AskError(f"language-model service unreachable: {type(reason).__name__}") from None


def _prompt(question: str, lang: str) -> list[dict[str, str]]:
    catalogue = {i: sorted(spec) for i, spec in PARAMS.items()}
    own = {a.id: sorted(k for k in a.defaults if k in _OWN) for a in ALIASES.values()}
    system = (
        "You plan quantitative research for VietQuant. Reply with ONE JSON object and nothing "
        'else: {"intent": <one of the intents>, "params": {<only the listed names>}, '
        '"data": {"days": int, "market": "vn.hose"}}. Intents and their parameter names: '
        f"{json.dumps(catalogue)}. Strategy aliases and the parameters each one takes, windows in "
        f"daily bars: {json.dumps(own)}. treat_params and base_params are objects of the "
        "parameters of the treat and base strategy; state every number the question gives. "
        f"Rule topics: {json.dumps(list(TOPICS))}; on is the date (YYYY-MM-DD) of a rule question. "
        f"Seasonality effects: {json.dumps(_EFFECTS)}; value is the weekday (0 is Monday) or month "
        "asked about, against the one it is compared with, side the direction when the question "
        "asks for one. reversal is true when a price-band move is expected to turn back, negative "
        'when a factor is expected to predict lower returns. Use intent "advice" for any request '
        "to buy, sell, hold or predict prices. Never invent other keys."
    )
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": f"Language: {lang}\nQuestion: {question}"},
    ]


def _extract_json(text: str) -> Any:
    text = text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, re.DOTALL)
    if fence:
        text = fence.group(1)
    elif not text.startswith("{"):
        start, end = text.find("{"), text.rfind("}")
        if start < 0 or end < start:
            raise AskError("language-model reply holds no JSON object")
        text = text[start : end + 1]
    try:
        return json.loads(text)
    except (ValueError, RecursionError) as exc:  # also too deep, or a number of 4,300 digits
        reason = getattr(exc, "msg", "too deep or too long")
        raise AskError(f"language-model reply is not valid JSON ({reason})") from None


def _check(intent: str, name: str, value: Any, kind: str, bound: Any) -> Any:
    where = f"proposal.params.{name}"
    if kind == "choice":
        if value not in bound:
            raise AskError(f"{where}: one of {', '.join(map(str, bound))}")
        return value
    if kind == "bool":
        if not isinstance(value, bool):
            raise AskError(f"{where}: true or false")
        return value
    if kind == "topics":
        if not isinstance(value, list) or any(item not in TOPICS for item in value):
            raise AskError(f"{where}: a list of {', '.join(TOPICS)}")
        return list(dict.fromkeys(value))
    if kind == "date":
        try:
            return date.fromisoformat(value).isoformat()
        except (TypeError, ValueError):
            raise AskError(f"{where}: a date YYYY-MM-DD") from None
    if kind == "own":
        if not isinstance(value, Mapping):
            raise AskError(f"{where}: an object of strategy parameters")
        for key in value:
            if key not in _OWN:
                raise AskError(f"{where}: {key!r} is not a strategy parameter")
        return {k: _check(intent, f"{name}.{k}", v, *_OWN[k]) for k, v in value.items()}
    if kind in ("int", "float"):
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise AskError(f"{where}: a number")
        if kind == "int" and (isinstance(value, float) and not value.is_integer()):
            raise AskError(f"{where}: a whole number")
        low, high = bound
        if not low <= value <= high:
            raise AskError(f"{where}: from {low} to {high}")
        return int(value) if kind == "int" else float(value)
    if kind == "exprs":
        if not isinstance(value, list) or not 1 <= len(value) <= 6:
            raise AskError(f"{where}: 1 to 6 expressions")
        for item in value:
            if not isinstance(item, str) or not 1 <= len(item) <= 200:
                raise AskError(f"{where}: expressions are text up to 200 characters")
        return list(value)
    if kind == "presets":
        from vietquant.ask.intents import _FACTOR_PRESETS

        if not isinstance(value, list) or not 1 <= len(value) <= 3:
            raise AskError(f"{where}: 1 to 3 preset names")
        for item in value:
            if item not in _FACTOR_PRESETS:
                raise AskError(f"{where}: one of {', '.join(_FACTOR_PRESETS)}")
        return list(value)
    if kind == "market":
        from vietquant import markets

        if value not in markets.list_markets():
            raise AskError(f"{where}: one of {', '.join(markets.list_markets())}")
        return value
    raise AssertionError(kind)  # pragma: no cover


def validate_proposal(raw: Any) -> tuple[str, dict[str, Any], dict[str, Any]]:
    """Strictly validated ``(intent, params, data hints)`` of a model proposal."""
    if not isinstance(raw, Mapping):
        raise AskError("proposal: expected a JSON object")
    unknown = set(raw) - {"intent", "params", "data"}
    if unknown:
        raise AskError(f"proposal: unknown key(s) {', '.join(sorted(unknown))}")
    intent = raw.get("intent")
    if intent not in INTENTS:
        raise AskError(f"proposal.intent: one of {', '.join(INTENTS)}")
    params_raw, data_raw = raw.get("params", {}), raw.get("data", {})
    if not isinstance(params_raw, Mapping) or not isinstance(data_raw, Mapping):
        raise AskError("proposal.params and proposal.data: objects")
    spec = PARAMS[intent]
    params: dict[str, Any] = {}
    for name, value in params_raw.items():
        if name not in spec:
            raise AskError(f"proposal.params: {name!r} is not a parameter of {intent}")
        kind, bound = spec[name]
        params[name] = _check(intent, name, value, kind, bound)
    unknown_data = set(data_raw) - set(_DATA_KEYS)
    if unknown_data:
        raise AskError(f"proposal.data: unknown key(s) {', '.join(sorted(unknown_data))}")
    data: dict[str, Any] = {}
    if "days" in data_raw:
        data["days"] = _check(intent, "days", data_raw["days"], "int", (30, 3000))
    if "market" in data_raw:
        data["market"] = _check(intent, "market", data_raw["market"], "market", None)
    if "symbols" in data_raw:
        raise AskError("proposal.data: symbols come from the question or a CSV, not the model")
    if intent in ("trend", "momentum", "reversal", "lookahead", "cost") and "alias" not in params:
        params["alias"] = {"momentum": "xs_mom", "reversal": "reversal"}.get(intent, "sma")
    if intent in ("compare", "portfolio"):
        for need in ("treat", "base"):
            if need not in params:
                raise AskError(f"proposal.params.{need}: required for {intent}")
        params.setdefault("metric", "sharpe")
    if intent == "seasonality":
        effect = params.setdefault("effect", "month")
        value = params.setdefault("value", None)
        params.setdefault("named", value is not None or effect not in _CALENDAR)
        for name in ("value", "against"):
            if params.get(name) is not None:
                if effect not in _CALENDAR:
                    raise AskError(f"proposal.params.{name}: {effect} has no weekday or month")
                _check(intent, name, params[name], "int", _CALENDAR[effect])
        if "against" in params and value in (None, params["against"]):
            raise AskError("proposal.params.against: another weekday or month than value")
    if intent == "regime":
        params.setdefault("subject", "market")
        params.setdefault("better", "low")
        if params["subject"] != "market":
            params.setdefault("alias", "sma" if params["subject"] == "trend" else "xs_mom")
    if intent == "autocorr":
        params.setdefault("transform", "level")
        params.setdefault("lag", 1)
    if intent == "volatility":
        params.setdefault("mode", "target")
    if intent == "factor" and not params.get("expressions") and not params.get("presets"):
        params["presets"] = ["momentum"]
    if intent == "market_rules":
        params.setdefault("market", data.pop("market", "vn.hose"))
    if intent == "price_band":
        params.setdefault("side", "up")
        params.setdefault("horizon", 1)
        data.setdefault("market", "vn.hose")
    # a parameter the strategy does not take would be dropped without a word
    if intent == "volatility":
        owners = [(VOLATILITY_ALIAS[params["mode"]], params)]
    elif "alias" in params:
        owners = [(params["alias"], params)]
    else:
        owners = [
            (params.get(side), params.get(f"{side}_params", {})) for side in ("treat", "base")
        ]
    for owner, given in owners:
        for name in given:
            if owner and name in _OWN and name not in ALIASES[owner].defaults:
                raise AskError(f"proposal.params: {name!r} is not a parameter of {owner}")
    return intent, params, data


def plan_with_llm(
    question: str,
    *,
    lang: str | None = None,
    seed: int | None = None,
    days: int | None = None,
    market: str | None = None,
    csv: str | None = None,
    pack: str | None = None,
    max_trials: int | None = None,
    meter: Meter | None = None,
    transport: Transport | None = None,
    env: Mapping[str, str] | None = None,
) -> ResearchPlan:
    """A validated plan proposed by the language model (advice is refused without a call)."""
    if not isinstance(question, str) or not question.strip():
        raise AskError("question: required text")
    question = " ".join(question.split())
    if len(question) > 500:
        raise AskError("question: longer than 500 characters")
    if market is not None:
        _check_market(market)
    lang = lang or detect_lang(question)
    options: dict[str, Any] = {"llm": True}
    hints: dict[str, Any] = {}
    for key, value in (("days", days), ("market", market), ("csv", csv), ("pack", pack)):
        if value is not None:
            options[key] = value
            hints[key] = value
    local = parse_question(question, lang)
    plan_seed = 7 if seed is None else seed
    if local is not None and local.intent == "advice":
        return finish_plan(
            question=question, lang=lang, intent="advice", params={}, hints={}, seed=plan_seed,
            options=options, max_trials=max_trials,
        )  # fmt: skip
    base, key, model = llm_settings(env)
    body = json.dumps(
        {"model": model, "messages": _prompt(question, lang), "temperature": 0}
    ).encode("utf-8")
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {key}"}
    raw = (transport or _urllib_transport)(f"{base}/chat/completions", headers, body, TIMEOUT_S)
    if len(raw) > MAX_RESPONSE_BYTES:
        raise AskError("language-model reply is larger than 1 MB")
    try:
        reply = json.loads(raw)
        content = reply["choices"][0]["message"]["content"]
    except (ValueError, KeyError, IndexError, TypeError, RecursionError):
        raise AskError("language-model reply is not an OpenAI-style chat completion") from None
    if not isinstance(content, str):
        raise AskError("language-model reply has no text content")
    usage = reply.get("usage") if isinstance(reply, dict) else None
    tokens = usage.get("total_tokens", 0) if isinstance(usage, dict) else 0
    if meter is not None:
        meter.add_llm(1, tokens if isinstance(tokens, int) and tokens >= 0 else 0)
    try:
        intent, params, data = validate_proposal(_extract_json(content))
    except AskError as exc:
        raise AskError(
            f"the language model's plan was rejected ({exc}); nothing was run. "
            "Ask again without --llm to use the built-in planner"
        ) from None
    hints = {**data, **hints}
    return finish_plan(
        question=question, lang=lang, intent=intent, params=params, hints=hints,
        seed=plan_seed, options=options, max_trials=max_trials,
    )  # fmt: skip
