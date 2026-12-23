"""Task identity: which problem a record poses, apart from its seed, wording and language.

A bank problem is the pair *(family, inputs)*: ``family`` is the generator name and ``inputs``
the values the generator drew.  :func:`input_digest` hashes the family and the inputs in a
canonical form (sorted keys, NFC text, floats rounded to 12 significant digits), so it is equal
for every phrasing and language of a problem and on every supported Python version.  Two records
pose the *same problem* exactly when their keys are equal; they share a *family* when they are
the same kind of problem, possibly on other inputs.

The held-out partition :data:`HELDOUT_POLICY` reserves a fixed share of every generator's input
space for evaluation (:func:`is_heldout`, a hash bucket of the digest).  Training generation
(:func:`vietquant.training.tasks.generate_many`) never emits a reserved problem and the held-out
benchmarks (Evalbench ``v2`` quant items, ``vietquant-bank-heldout-v2``) draw only reserved ones,
so the two are disjoint by construction, whatever the recipe seed.  They still share families: a
model tuned on the bank has seen every family of those benchmarks on other inputs.

Honest limits: identity is structural, not semantic.  Two generators that pose the same question
under different names, a hand-written item that restates a bank problem, or a paraphrase from
outside the bank are not matched by the digest; the bank families of hand-written items are
declared by hand (``bank_families`` in their metadata).
"""

from __future__ import annotations

import hashlib
import json
import math
import unicodedata
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

__all__ = [
    "HELDOUT_POLICY",
    "HELDOUT_SHARE",
    "SCHEME",
    "ProblemKey",
    "bank_families",
    "canonical_inputs",
    "input_digest",
    "is_heldout",
    "keys_of",
    "problem_key",
]

#: Version of the canonical form hashed by :func:`input_digest`.
SCHEME = "vietquant.task-identity/1"
#: Name of the held-out partition; part of the bucket hash, so a new policy is a new partition.
HELDOUT_POLICY = "inputs-v1"
#: Share of every generator's input space reserved for evaluation.
HELDOUT_SHARE = 0.25
_DIGITS = 12


@dataclass(frozen=True, order=True)
class ProblemKey:
    """The identity of one bank problem: its family (generator) and the digest of its inputs."""

    family: str
    digest: str


def canonical_inputs(value: Any) -> Any:
    """``value`` in the canonical form :func:`input_digest` hashes.

    Mappings get string keys, sequences become lists, text is NFC, floats keep 12 significant
    digits (so a last-bit difference between interpreters does not change the digest) and any
    other object is replaced by its text form."""
    if value is None or isinstance(value, bool | int):
        return value
    if isinstance(value, float):
        return float(f"{value:.{_DIGITS}g}") if math.isfinite(value) else repr(value)
    if isinstance(value, str):
        return unicodedata.normalize("NFC", value)
    if isinstance(value, Mapping):
        return {str(k): canonical_inputs(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [canonical_inputs(v) for v in value]
    return str(value)


def input_digest(family: str, inputs: Any) -> str:
    """32 hex digits of the SHA-256 of the scheme, ``family`` and the canonical ``inputs``."""
    body = json.dumps(
        [SCHEME, family, canonical_inputs(inputs)],
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    return hashlib.sha256(body.encode("utf-8")).hexdigest()[:32]


def is_heldout(digest: str) -> bool:
    """True when the problem with ``digest`` lies in the evaluation share of the partition."""
    raw = hashlib.sha256(f"{HELDOUT_POLICY}\x00{digest}".encode()).digest()
    return int.from_bytes(raw[:8], "big") / 2**64 < HELDOUT_SHARE


def problem_key(meta: Mapping[str, Any], *, task: str | None = None) -> ProblemKey | None:
    """The key of the bank problem a record poses, from its metadata, or None.

    Read in order: ``input_digest`` (with ``family``, ``generator`` or ``task`` for the family),
    the generator's ``inputs``, or an explicit ``generator`` plus its problem ``seed`` (the
    problem is regenerated, which is how items written before digests existed are keyed).  A
    record without any of these (a hand-written item) has no bank identity."""
    family = meta.get("family") or meta.get("generator") or meta.get("task") or task
    digest = meta.get("input_digest")
    if isinstance(digest, str) and digest and family:
        return ProblemKey(str(family), digest)
    if family and "inputs" in meta:
        return ProblemKey(str(family), input_digest(str(family), meta["inputs"]))
    generator = meta.get("generator")
    seed = meta.get("seed")
    if generator and isinstance(seed, int) and not isinstance(seed, bool):
        from vietquant.training.tasks import generate

        example = generate(str(generator), seed=seed, lang="en")
        return ProblemKey(example.task, example.meta["input_digest"])
    return None


def bank_families(meta: Mapping[str, Any], key: ProblemKey | None) -> tuple[str, ...]:
    """The training-bank families a record belongs to: its declared ``bank_families``, else the
    family of its key, else none."""
    declared = meta.get("bank_families")
    if isinstance(declared, Sequence) and not isinstance(declared, str):
        return tuple(str(f) for f in declared)
    return (key.family,) if key is not None else ()


def keys_of(records: Iterable[Any]) -> set[ProblemKey]:
    """Keys of records that carry ``task`` and ``meta`` (examples, pairs via their meta)."""
    out = set()
    for record in records:
        key = problem_key(getattr(record, "meta", {}) or {}, task=getattr(record, "task", None))
        if key is not None:
            out.add(key)
    return out
