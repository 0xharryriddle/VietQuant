"""Optional language-model polish for Studio threads (OpenAI-compatible chat API, stdlib only).

The model may only rephrase: it receives the draft posts and the formatted facts, and its reply
goes through the same :func:`~vietquant.studio.textcheck.finalize_thread` gates as the template
draft.  If the call fails or the reply invents a number, breaks the length limit or uses advisory
wording, :func:`polish` falls back to the finalized template draft and says why.

Honest limits: the request and response shapes follow the public OpenAI ``/chat/completions``
format; tests use a fake transport.  The calls were run against a local ``mlx_lm`` server with two
small models, neither of which returned a usable rewrite, and not against a hosted API.  The API key
is only placed in the ``Authorization`` header and never appears in errors, notes or ``repr``.
Draft text and fact values are sent to the configured server, so use a provider you trust with
that content.  The model cannot be forced to obey the prompt, which is why the checks exist.
"""

from __future__ import annotations

import http.client
import json
import os
import re
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field

from vietquant.core.jsonio import _refusal_reason
from vietquant.studio.facts import FactSheet
from vietquant.studio.textcheck import ContentError, finalize_thread

Transport = Callable[[str, dict[str, str], bytes], bytes]
POST_BUDGET = 270


class LLMError(RuntimeError):
    """The language-model call failed or returned an unusable reply."""


@dataclass(frozen=True)
class LLMConfig:
    """Endpoint settings; ``base_url`` ends before ``/chat/completions``."""

    base_url: str
    api_key: str = field(repr=False)
    model: str
    timeout: float = 60

    @classmethod
    def from_env(cls) -> LLMConfig | None:
        """Read ``VIETQUANT_LLM_BASE_URL``, ``_API_KEY`` and ``_MODEL``.

        ``None`` unless base URL and model are set; the key may be empty for local servers.
        """
        base_url = os.environ.get("VIETQUANT_LLM_BASE_URL", "").strip()
        model = os.environ.get("VIETQUANT_LLM_MODEL", "").strip()
        if not base_url or not model:
            return None
        return cls(base_url, os.environ.get("VIETQUANT_LLM_API_KEY", "").strip(), model)


def _urllib_transport(timeout: float) -> Transport:
    def send(url: str, headers: dict[str, str], body: bytes) -> bytes:
        if not url.lower().startswith(("http://", "https://")):
            raise LLMError("LLM base_url must start with http:// or https://")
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
            why = _refusal_reason(exc, auth)
            raise LLMError(f"LLM endpoint answered HTTP {exc.code}{why}") from None
        except (OSError, ValueError, http.client.HTTPException) as exc:
            # a ValueError ("Invalid header value b'Bearer ...'") quotes the key: the type only
            raise LLMError(f"LLM request failed ({type(exc).__name__})") from None

    return send


_SYSTEM = (
    "You edit social-media posts for a quantitative market-statistics account. Style: neutral, "
    "quantitative, plain. Never give investment advice: no buy/sell/hold wording, no price "
    "targets, no promises. Use ONLY the numbers listed under 'facts', copied verbatim in the "
    "listed format; never compute, round, convert or add numbers. Keep exactly the same number "
    f"of posts, each at most {POST_BUDGET} characters. Keep the requested language. Do not add "
    "hashtags, emoji, thread counters or a disclaimer. Reply with JSON only: "
    '{"posts": ["...", "..."]}'
)


def _messages(posts: list[str], sheet: FactSheet, lang: str) -> list[dict[str, str]]:
    label_attr = "label_vi" if lang == "vi" else "label_en"
    facts = [
        {
            "key": fact.key,
            "label": getattr(fact, label_attr) or fact.key,
            "formatted": sheet.fmt(fact.key, lang),
        }
        for fact in sheet.facts.values()
    ]
    payload = {
        "language": "Vietnamese" if lang == "vi" else "English",
        "as_of": sheet.as_of.isoformat(),
        "post_count": len(posts),
        "facts": facts,
        "posts": posts,
    }
    return [
        {"role": "system", "content": _SYSTEM},
        {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
    ]


_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


def rewrite_thread(
    posts: list[str],
    sheet: FactSheet,
    lang: str,
    config: LLMConfig,
    *,
    transport: Transport | None = None,
) -> list[str]:
    """Ask the model to rephrase ``posts``; returns unfinalized posts (same count).

    Raises :class:`LLMError` on transport failure or an unusable reply.  ``transport(url,
    headers, body) -> bytes`` replaces the urllib call (tests).
    """
    body = json.dumps(
        {
            "model": config.model,
            "temperature": 0.2,
            "messages": _messages(posts, sheet, lang),
        },
        ensure_ascii=False,
    ).encode("utf-8")
    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    if config.api_key:
        headers["Authorization"] = f"Bearer {config.api_key}"
    url = f"{config.base_url.rstrip('/')}/chat/completions"
    send = transport or _urllib_transport(config.timeout)
    raw = send(url, headers, body)
    try:
        content = json.loads(raw)["choices"][0]["message"]["content"]
        reply = json.loads(_FENCE.sub("", content.strip()))
        rewritten = reply["posts"]
    except (ValueError, KeyError, IndexError, TypeError, AttributeError, RecursionError):
        raise LLMError("LLM reply is not the expected JSON {'posts': [...]}") from None
    if not isinstance(rewritten, list) or not all(
        isinstance(p, str) and p.strip() for p in rewritten
    ):
        raise LLMError("LLM 'posts' must be a list of non-empty strings")
    if len(rewritten) != len(posts):
        raise LLMError(f"LLM returned {len(rewritten)} posts, expected {len(posts)}")
    return [p.strip() for p in rewritten]


def polish(
    draft_posts: list[str],
    sheet: FactSheet,
    lang: str,
    config: LLMConfig,
    *,
    transport: Transport | None = None,
) -> tuple[list[str], list[str]]:
    """Finalized posts and notes; the LLM version only if it passes every check.

    The template draft is finalized first (a bad draft raises ``ContentError``).  Any LLM failure
    or rejected rewrite returns that draft with a note saying why; notes are empty on success.
    """
    baseline = finalize_thread(draft_posts, lang, sheet)
    try:
        rewritten = rewrite_thread(draft_posts, sheet, lang, config, transport=transport)
        return finalize_thread(rewritten, lang, sheet), []
    except ContentError as exc:
        return baseline, ["LLM rewrite rejected, kept template draft: " + "; ".join(exc.issues)]
    except Exception as exc:
        return baseline, [f"LLM rewrite unavailable, kept template draft: {exc}"]
