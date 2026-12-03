"""Pre-training corpus pipeline: build, ingest, clean, filter, deduplicate and shard documents.

Stages, each usable on its own and all deterministic (equal inputs give equal outputs, byte for
byte):

1. **Build** (:func:`builtin_documents`): documents VietQuant can make itself, all licensed
   ``Apache-2.0``: the bilingual glossary, venue rulebooks rendered from the
   :mod:`vietquant.markets` registry, method notes taken from module docstrings, and
   commentary paragraphs about *seeded synthetic* series.  The commentary states only numbers
   computed from its own facts, says it is simulated data, and ends with the standard
   disclaimer; its ``meta["synthetic"]`` is true.
2. **Ingest** (:func:`ingest`): your own Markdown, text, HTML and JSONL files.  A licence is
   required and recorded; nothing is fetched from the network.
3. **Clean** (:func:`normalize`, :func:`scrub_pii`), **filter** (:func:`quality`,
   :class:`QualityPolicy`) and **deduplicate** (:func:`dedup_exact`, :func:`dedup_near`), tied
   together by :func:`prepare`.
4. **Shard** (:func:`write_shards`): JSON Lines files plus a manifest with SHA-256 digests.

Honest limits.  :func:`detect_lang` is a stopword and diacritic heuristic: it needs at least a
sentence, calls Vietnamese written without diacritics ``"other"`` and cannot tell Vietnamese from
Vietnamese-flavoured mixed text.  :func:`scrub_pii` is pattern based: it removes the listed
formats (and card numbers only when the Luhn check passes) but cannot find names, addresses or
free-text identifiers, so it lowers and does not remove the need to review private data.  A 9 or
12 digit identity number is recognised only next to an ID keyword (``CMND``, ``CCCD``, ...) or,
for 12 digits, in the citizen-card structure (province code 001-096).  Near-duplicate detection
is MinHash over word 5-shingles with LSH banding: it finds reordered or lightly edited copies
at the Jaccard threshold you set, not paraphrases, and its signature step is pure Python, so it
suits corpora of up to some millions of documents, not web scale.  Token counts in reports are
the estimate ``chars / 4``, not a tokenizer's count.  The built-in synthetic commentary is
templated: it teaches phrasing and number handling, not market knowledge.
"""

from __future__ import annotations

import hashlib
import importlib
import inspect
import json
import math
import random
import re
import statistics
import unicodedata
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass, replace
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

from vietquant.studio.facts import format_value
from vietquant.studio.textcheck import DISCLAIMER
from vietquant.training.decontam import tokens
from vietquant.training.glossary import glossary_documents
from vietquant.training.records import Document, TrainingDataError, content_id, require_langs

__all__ = [
    "BUILTIN_KINDS",
    "METHOD_MODULES",
    "PII_TOKENS",
    "QualityPolicy",
    "builtin_documents",
    "dedup_exact",
    "dedup_near",
    "detect_lang",
    "ingest",
    "normalize",
    "prepare",
    "quality",
    "scrub_pii",
    "write_shards",
]

LICENSE = "Apache-2.0"
BUILTIN_KINDS = ("glossary", "rulebook", "method_note", "commentary")
#: Public modules whose docstrings become method notes (a fixed list: the corpus is reproducible).
METHOD_MODULES = (
    "vietquant.stats.acf",
    "vietquant.stats.adf",
    "vietquant.stats.bootstrap",
    "vietquant.stats.cointegration",
    "vietquant.stats.conformal",
    "vietquant.stats.copulas",
    "vietquant.stats.evt",
    "vietquant.stats.hmm",
    "vietquant.stats.jumps",
    "vietquant.stats.kalman",
    "vietquant.stats.meanreversion",
    "vietquant.stats.overfitting",
    "vietquant.stats.realized",
    "vietquant.stats.volatility",
    "vietquant.derivatives.pricing",
    "vietquant.derivatives.sabr",
    "vietquant.derivatives.heston",
    "vietquant.backtest.margin",
    "vietquant.optimal",
    "vietquant.fund",
    "vietquant.features.vn_flow",
    "vietquant.data.fol",
    "vietquant.data.vas",
    "vietquant.data.vn_disclosure",
    "vietquant.markets.base",
    "vietquant.markets.rulebook",
    "vietquant.markets.vn",
    "vietquant.markets.vn_cw",
    "vietquant.markets.vn_status",
)
#: Year whose weekday closures the rulebook documents list unless the caller passes another.
DEFAULT_YEAR = 2026

# --- normalisation --------------------------------------------------------------------------

_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]")
_INVISIBLE = re.compile("[\u200b\u200c\u200d\u2060\ufeff\u00ad]")
_SPACES = re.compile(r"[^\S\n]+")
_BLANKS = re.compile(r"\n{3,}")
_QUOTES = str.maketrans(
    {"\u2018": "'", "\u2019": "'", "\u201a": "'", "\u201c": '"', "\u201d": '"', "\u201e": '"'}
)


def normalize(text: str, *, unify_quotes: bool = False) -> str:
    """NFC text with ``\\n`` line ends, no control or zero-width characters, single spaces.

    Tabs and non-breaking spaces become spaces, trailing spaces go, runs of blank lines shrink to
    one blank line and the result is stripped.  ``unify_quotes`` maps curly quotes to ASCII."""
    text = unicodedata.normalize("NFC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _INVISIBLE.sub("", text)
    text = _CONTROL.sub("", text.replace("\t", " "))
    if unify_quotes:
        text = text.translate(_QUOTES)
    text = _SPACES.sub(" ", text)
    text = "\n".join(line.strip(" ") for line in text.split("\n"))
    return _BLANKS.sub("\n\n", text).strip()


# --- language detection -----------------------------------------------------------------------

_VI_STOP = frozenset(
    "và của là có không được trong cho một các những với này để khi đã như theo từ ra người "
    "cũng nhưng nếu thì sẽ về tại hay rất còn bị mà".split()
)
_EN_STOP = frozenset(
    "the of and to in is that for it as with was on are by this be at from or an have not "
    "which has but their its can".split()
)
# Marks rare outside Vietnamese: hook above, dot below, horn, breve.
_VI_MARKS = frozenset("\u0309\u0323\u031b\u0306")
_ANY_MARKS = frozenset("\u0300\u0301\u0303\u0302") | _VI_MARKS


def detect_lang(text: str) -> str:
    """``"vi"``, ``"en"`` or ``"other"`` by diacritics and stopwords (see the module limits).

    Needs at least 3 words and 10 letters, else ``"other"``.  Vietnamese is called when letters
    that are rare outside Vietnamese (đ, ơ, ư, ă, hook-above and dot-below vowels, stacked
    marks) reach 4% of letters, or marked letters reach 10% together with Vietnamese stopwords.
    English needs 12% English stopwords and almost no marked letters."""
    text = unicodedata.normalize("NFC", text)
    words = [w.casefold() for w in re.findall(r"\w+", text)]
    letters = sum(1 for c in text if c.isalpha())
    if len(words) < 3 or letters < 10:
        return "other"
    vi_marked = any_marked = 0
    for ch in text:
        if not ch.isalpha():
            continue
        if ch in "đĐ":
            vi_marked += 1
            any_marked += 1
            continue
        marks = [m for m in unicodedata.normalize("NFD", ch)[1:] if m in _ANY_MARKS]
        if marks:
            any_marked += 1
            if len(marks) > 1 or any(m in _VI_MARKS for m in marks):
                vi_marked += 1
    vi_stop = sum(w in _VI_STOP for w in words) / len(words)
    en_stop = sum(w in _EN_STOP for w in words) / len(words)
    if vi_marked / letters >= 0.04 or (any_marked / letters >= 0.10 and vi_stop >= 0.05):
        return "vi"
    if en_stop >= 0.12 and any_marked / letters < 0.02:
        return "en"
    return "other"


# --- PII ------------------------------------------------------------------------------------

PII_TOKENS = {
    "email": "<EMAIL>",
    "phone": "<PHONE>",
    "national_id": "<ID>",
    "card": "<CARD>",
    "ipv4": "<IP>",
}
_EMAIL = re.compile(r"(?<![\w.+-])[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_CARD = re.compile(r"(?<![\d-])\d(?:[ -]?\d){12,18}(?![\d-])")
_IPV4 = re.compile(
    r"(?<![\d.])(?:(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)\.){3}(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)"
    r"(?![\d]|\.\d)"
)
_ID_CONTEXT = re.compile(
    r"(?P<lead>\b(?:cmnd|cmt|cccd|chứng minh(?: nhân dân| thư)?|căn cước(?: công dân)?|"
    r"id(?: number| no\.?)?|national id|citizen id)\b\D{0,20}?)(?<!\d)(?P<num>\d{12}|\d{9})(?!\d)",
    re.IGNORECASE,
)
_CCCD = re.compile(r"(?<![\d.,])0(?:0[1-9]|[1-8]\d|9[0-6])\d{9}(?![\d.,])")
_PHONE = re.compile(
    r"(?<![\w+.,/-])(?:\+84|0084|0)[ .-]?"
    r"(?:(?:[35789]\d)(?:[ .-]?\d){7}|2\d(?:[ .-]?\d){8})(?![\d]|[.,]\d)"
)


def _luhn(digits: str) -> bool:
    total = 0
    for i, ch in enumerate(reversed(digits)):
        d = int(ch)
        if i % 2:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def scrub_pii(text: str) -> tuple[str, dict[str, int]]:
    """Replace emails, IPv4 addresses, Luhn-valid card numbers, VN phone numbers and VN identity
    numbers by tokens (:data:`PII_TOKENS`); returns the text and the count per kind.

    Prices, dates, amounts with separators and other numbers are left alone.  Version strings
    with four dotted numbers (``1.2.3.4``) look like IPv4 addresses and are replaced."""
    counts = dict.fromkeys(PII_TOKENS, 0)

    def sub(kind: str, pattern: re.Pattern[str], source: str) -> str:
        def repl(match: re.Match[str]) -> str:
            counts[kind] += 1
            return PII_TOKENS[kind]

        return pattern.sub(repl, source)

    text = sub("email", _EMAIL, text)

    def card(match: re.Match[str]) -> str:
        digits = re.sub(r"\D", "", match.group())
        if 13 <= len(digits) <= 19 and _luhn(digits):
            counts["card"] += 1
            return PII_TOKENS["card"]
        return match.group()

    text = _CARD.sub(card, text)
    text = sub("ipv4", _IPV4, text)

    def ident(match: re.Match[str]) -> str:
        counts["national_id"] += 1
        return match.group("lead") + PII_TOKENS["national_id"]

    text = _ID_CONTEXT.sub(ident, text)
    text = sub("national_id", _CCCD, text)
    text = sub("phone", _PHONE, text)
    return text, counts


# --- quality ----------------------------------------------------------------------------------

_WORD = re.compile(r"\w+", re.UNICODE)
_BULLET = re.compile(r"^(?:[-*•·▪‣]|\d+[.)])\s")


def quality(text: str) -> dict[str, float]:
    """Cheap signals of ``text``: chars, words, mean_word_length, alpha_ratio and digit_ratio
    (over non-space characters), line_dup_ratio (share of non-empty lines repeating an earlier
    line), top_ngram_rep (share of word trigrams taken by the most frequent trigram) and
    bullet_ratio (share of lines that are list items)."""
    words = _WORD.findall(text)
    nonspace = [c for c in text if not c.isspace()]
    lines = [ln.strip() for ln in text.split("\n") if ln.strip()]
    lowered = [w.casefold() for w in words]
    trigrams = Counter(zip(lowered, lowered[1:], lowered[2:], strict=False))
    total_grams = sum(trigrams.values())
    return {
        "chars": len(text),
        "words": len(words),
        "mean_word_length": round(sum(map(len, words)) / len(words), 4) if words else 0.0,
        "alpha_ratio": round(sum(c.isalpha() for c in nonspace) / len(nonspace), 4)
        if nonspace
        else 0.0,
        "digit_ratio": round(sum(c.isdigit() for c in nonspace) / len(nonspace), 4)
        if nonspace
        else 0.0,
        "line_dup_ratio": round(1 - len(set(lines)) / len(lines), 4) if lines else 0.0,
        "top_ngram_rep": round(max(trigrams.values()) / total_grams, 4) if total_grams else 0.0,
        "bullet_ratio": round(sum(bool(_BULLET.match(ln)) for ln in lines) / len(lines), 4)
        if lines
        else 0.0,
    }


@dataclass(frozen=True)
class QualityPolicy:
    """Thresholds a document must meet (all inclusive limits), applied to :func:`quality`.

    * ``min_chars`` / ``max_chars``, ``min_words``: size limits (defaults 100, 2,000,000, 20).
    * ``min_mean_word_length`` / ``max_mean_word_length``: 2.0 and 12.0; Vietnamese syllables
      average about 3.7 letters and English words about 4.7; a mean above 12 means URLs or
      encoded blobs.
    * ``min_alpha_ratio`` 0.5: share of letters among non-space characters; tables of numbers
      and markup fail.  ``max_digit_ratio`` 0.4.
    * ``max_line_dup_ratio`` 0.3: repeated lines are boilerplate (menus, footers, "subscribe").
    * ``max_top_ngram_rep`` 0.15: one trigram filling this share of all trigrams means looping
      or spam text.
    * ``max_bullet_ratio`` 0.9: documents that are almost only list items.
    * ``langs`` ("vi", "en"): allowed values of ``Document.lang``.
    """

    min_chars: int = 100
    max_chars: int = 2_000_000
    min_words: int = 20
    min_mean_word_length: float = 2.0
    max_mean_word_length: float = 12.0
    min_alpha_ratio: float = 0.5
    max_digit_ratio: float = 0.4
    max_line_dup_ratio: float = 0.3
    max_top_ngram_rep: float = 0.15
    max_bullet_ratio: float = 0.9
    langs: tuple[str, ...] = ("vi", "en")

    def __post_init__(self) -> None:
        if not 0 <= self.min_chars <= self.max_chars:
            raise TrainingDataError("policy: need 0 <= min_chars <= max_chars")
        for name in (
            "min_alpha_ratio",
            "max_digit_ratio",
            "max_line_dup_ratio",
            "max_top_ngram_rep",
            "max_bullet_ratio",
        ):
            if not 0.0 <= getattr(self, name) <= 1.0:
                raise TrainingDataError(f"policy.{name} must be in [0, 1]")
        if not self.langs:
            raise TrainingDataError("policy.langs must not be empty")

    def passes(self, signals: dict[str, float]) -> tuple[bool, list[str]]:
        """``(ok, reasons)``: the names of every failed limit, in a fixed order."""
        checks = (
            ("too_short", signals["chars"] < self.min_chars),
            ("too_long", signals["chars"] > self.max_chars),
            ("too_few_words", signals["words"] < self.min_words),
            ("word_length_low", signals["mean_word_length"] < self.min_mean_word_length),
            ("word_length_high", signals["mean_word_length"] > self.max_mean_word_length),
            ("low_alpha", signals["alpha_ratio"] < self.min_alpha_ratio),
            ("high_digit", signals["digit_ratio"] > self.max_digit_ratio),
            ("repeated_lines", signals["line_dup_ratio"] > self.max_line_dup_ratio),
            ("repeated_ngrams", signals["top_ngram_rep"] > self.max_top_ngram_rep),
            ("bullet_list", signals["bullet_ratio"] > self.max_bullet_ratio),
        )
        reasons = [name for name, failed in checks if failed]
        return not reasons, reasons


# --- deduplication ----------------------------------------------------------------------------

_MERSENNE = (1 << 61) - 1


def _exact_key(text: str) -> str:
    return hashlib.sha256(normalize(text).encode("utf-8")).hexdigest()


def dedup_exact(docs: Sequence[Document]) -> tuple[list[Document], list[tuple[str, str]]]:
    """Keep the first document of each normalised text.

    Returns ``(kept, [(dropped_id, kept_id)])``."""
    seen: dict[str, str] = {}
    kept: list[Document] = []
    dropped: list[tuple[str, str]] = []
    for doc in docs:
        key = _exact_key(doc.text)
        if key in seen:
            dropped.append((doc.id, seen[key]))
        else:
            seen[key] = doc.id
            kept.append(doc)
    return kept, dropped


def _band_shape(num_perm: int, threshold: float) -> tuple[int, int]:
    """``(bands, rows)`` with ``bands * rows <= num_perm`` whose LSH threshold
    ``(1/bands) ** (1/rows)`` is closest to ``threshold``."""
    best = (1, num_perm)
    best_gap = math.inf
    for rows in range(1, num_perm + 1):
        bands = num_perm // rows
        gap = abs((1 / bands) ** (1 / rows) - threshold)
        if gap < best_gap - 1e-12:
            best, best_gap = (bands, rows), gap
    return best


def _shingle_hashes(text: str, size: int = 5) -> set[int]:
    words = tokens(text)
    if not words:
        return set()
    grams = (
        [" ".join(words)]
        if len(words) < size
        else [" ".join(words[i : i + size]) for i in range(len(words) - size + 1)]
    )
    return {
        int.from_bytes(hashlib.blake2b(g.encode("utf-8"), digest_size=8).digest(), "big")
        for g in grams
    }


def dedup_near(
    docs: Sequence[Document],
    *,
    threshold: float = 0.8,
    num_perm: int = 128,
    seed: int = 0,
) -> tuple[list[Document], list[tuple[str, str]]]:
    """Drop documents whose estimated Jaccard similarity to an earlier kept one is at least
    ``threshold``; returns ``(kept, [(dropped_id, kept_id)])`` and keeps the first in input order.

    Similarity is over word 5-shingles (case-folded).  Signatures use ``num_perm`` seeded random
    affine permutations of 64-bit shingle hashes modulo 2^61 - 1; LSH banding (band and row counts
    chosen so the S-curve midpoint is nearest ``threshold``) proposes candidates and the signature
    agreement verifies them.  The estimate has a standard error of about
    ``sqrt(J (1 - J) / num_perm)``, so pairs near the threshold may fall on either side.
    Two documents without any word are duplicates of each other."""
    if not 0.0 < threshold <= 1.0:
        raise TrainingDataError(f"threshold must be in (0, 1], got {threshold!r}")
    if num_perm < 8:
        raise TrainingDataError("num_perm must be at least 8")
    rng = random.Random(seed)
    coeffs = [(rng.randrange(1, _MERSENNE), rng.randrange(0, _MERSENNE)) for _ in range(num_perm)]
    bands, rows = _band_shape(num_perm, threshold)
    buckets: dict[tuple[int, tuple[int, ...]], list[int]] = {}
    signatures: list[tuple[int, ...]] = []
    kept: list[Document] = []
    dropped: list[tuple[str, str]] = []
    for doc in docs:
        hashes = _shingle_hashes(doc.text)
        sig = (
            tuple(min((a * h + b) % _MERSENNE for h in hashes) for a, b in coeffs)
            if hashes
            else (_MERSENNE,) * num_perm
        )
        keys = [(band, sig[band * rows : (band + 1) * rows]) for band in range(bands)]
        duplicate_of = None
        for key in keys:
            for index in buckets.get(key, ()):
                other = signatures[index]
                if sum(x == y for x, y in zip(sig, other, strict=True)) / num_perm >= threshold:
                    duplicate_of = kept[index].id
                    break
            if duplicate_of is not None:
                break
        if duplicate_of is not None:
            dropped.append((doc.id, duplicate_of))
            continue
        for key in keys:
            buckets.setdefault(key, []).append(len(kept))
        signatures.append(sig)
        kept.append(doc)
    return kept, dropped


# --- prepare ----------------------------------------------------------------------------------

_DEDUP_MODES = ("near", "exact", "none")


def prepare(
    docs: Iterable[Document],
    *,
    policy: QualityPolicy = QualityPolicy(),  # noqa: B008 - frozen dataclass
    dedup: str = "near",
    scrub: bool = True,
    dedup_threshold: float = 0.8,
) -> tuple[list[Document], dict[str, Any]]:
    """Normalise, scrub PII, filter by language and quality, then deduplicate.

    ``Document.lang`` is trusted (``ingest`` detects it); documents whose language is not in
    ``policy.langs`` are dropped.  Each dropped document is counted once, under its first reason
    (``language``, a :meth:`QualityPolicy.passes` reason, ``duplicate_exact`` or
    ``duplicate_near``).  Returns ``(kept, report)``; the report holds ``docs_in``, ``docs_out``,
    ``dropped`` (reason -> count), ``languages`` and ``kinds`` of the kept documents, ``chars``,
    ``tokens_estimate`` (``chars // 4``, an estimate) and the PII counts found."""
    if dedup not in _DEDUP_MODES:
        raise TrainingDataError(f"dedup must be one of {', '.join(_DEDUP_MODES)}, got {dedup!r}")
    dropped: Counter[str] = Counter()
    pii = dict.fromkeys(PII_TOKENS, 0)
    candidates: list[Document] = []
    total = 0
    for doc in docs:
        total += 1
        text = normalize(doc.text)
        counts: dict[str, int] = {}
        if scrub:
            text, counts = scrub_pii(text)
            for kind, n in counts.items():
                pii[kind] += n
        if doc.lang not in policy.langs:
            dropped["language"] += 1
            continue
        ok, reasons = policy.passes(quality(text))
        if not ok:
            dropped[reasons[0]] += 1
            continue
        meta = dict(doc.meta)
        found = {k: n for k, n in counts.items() if n}
        if found:
            meta["pii_scrubbed"] = found
        candidates.append(replace(doc, text=text, meta=meta))
    kept = candidates
    if dedup in ("exact", "near"):
        kept, gone = dedup_exact(kept)
        dropped["duplicate_exact"] += len(gone)
    if dedup == "near":
        kept, gone = dedup_near(kept, threshold=dedup_threshold)
        dropped["duplicate_near"] += len(gone)
    chars = sum(len(d.text) for d in kept)
    report = {
        "docs_in": total,
        "docs_out": len(kept),
        "dropped": {k: v for k, v in sorted(dropped.items()) if v},
        "languages": dict(sorted(Counter(d.lang for d in kept).items())),
        "kinds": dict(sorted(Counter(d.kind for d in kept).items())),
        "chars": chars,
        "tokens_estimate": chars // 4,
        "pii": pii,
        "dedup": dedup,
        "policy": asdict(policy),
    }
    return kept, report


# --- shards -----------------------------------------------------------------------------------


def write_shards(
    docs: Iterable[Document],
    out_dir: str | Path,
    *,
    shard_chars: int = 50_000_000,
    prefix: str = "corpus",
) -> dict[str, Any]:
    """Write ``<prefix>-00000.jsonl``, ... into ``out_dir`` and return the manifest.

    One ``Document.to_dict()`` per line (UTF-8, sorted keys, ``\\n`` terminated).  A new shard
    starts when adding a document would pass ``shard_chars`` of text (a single larger document
    gets a shard of its own).  The manifest is ``{"files": [{"path", "sha256", "docs", "chars"}],
    "totals": {"files", "docs", "chars"}}`` with ``path`` relative to ``out_dir``; equal inputs give
    byte-identical shards and manifests."""
    if shard_chars < 1:
        raise TrainingDataError("shard_chars must be positive")
    if not prefix or "/" in prefix or "\\" in prefix:
        raise TrainingDataError("prefix must be a nonempty file-name prefix")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    files: list[dict[str, Any]] = []
    lines: list[bytes] = []
    shard_docs = shard_text = 0

    def flush() -> None:
        nonlocal lines, shard_docs, shard_text
        if not lines:
            return
        name = f"{prefix}-{len(files):05d}.jsonl"
        blob = b"".join(lines)
        (out / name).write_bytes(blob)
        files.append(
            {
                "path": name,
                "sha256": hashlib.sha256(blob).hexdigest(),
                "docs": shard_docs,
                "chars": shard_text,
            }
        )
        lines, shard_docs, shard_text = [], 0, 0

    for doc in docs:
        size = len(doc.text)
        if lines and shard_text + size > shard_chars:
            flush()
        row = json.dumps(doc.to_dict(), sort_keys=True, ensure_ascii=False)
        lines.append(row.encode("utf-8") + b"\n")
        shard_docs += 1
        shard_text += size
    flush()
    return {
        "files": files,
        "totals": {
            "files": len(files),
            "docs": sum(f["docs"] for f in files),
            "chars": sum(f["chars"] for f in files),
        },
    }


# --- ingestion --------------------------------------------------------------------------------

_SUFFIX_KIND = {
    ".md": "md",
    ".markdown": "md",
    ".txt": "txt",
    ".text": "txt",
    ".html": "html",
    ".htm": "html",
    ".jsonl": "jsonl",
}
_INGEST_KINDS = ("md", "txt", "html", "jsonl")
_FRONT_MATTER = re.compile(r"\A(?:---|\+\+\+)[ \t]*\n.*?\n(?:---|\+\+\+)[ \t]*(?:\n|\Z)", re.DOTALL)
_FENCE = re.compile(r"^\s*(```+|~~~+)")
_COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)
_IMAGE = re.compile(r"!\[([^\]]*)\]\([^)]*\)")
_LINK = re.compile(r"\[([^\]]+)\]\([^)]*\)")
_REF_DEF = re.compile(r"^\s{0,3}\[[^\]]+\]:\s+\S+.*$")


def _markdown_text(raw: str, keep_code: bool) -> str:
    text = _FRONT_MATTER.sub("", raw.lstrip("\ufeff").replace("\r\n", "\n"), count=1)
    text = _COMMENT.sub("", text)
    out: list[str] = []
    fence: str | None = None
    for line in text.split("\n"):
        marker = _FENCE.match(line)
        if fence is None and marker:
            fence = marker.group(1)[0]
            continue
        if fence is not None:
            if marker and marker.group(1)[0] == fence:
                fence = None
            elif keep_code:
                out.append(line)
            continue
        if _REF_DEF.match(line):
            continue
        out.append(_LINK.sub(r"\1", _IMAGE.sub(r"\1", line)))
    return "\n".join(out)


_SKIP_TAGS = frozenset(
    {"script", "style", "nav", "noscript", "template", "svg", "iframe", "footer", "aside"}
)
_BLOCK_TAGS = frozenset(
    {"p", "div", "br", "li", "ul", "ol", "tr", "table", "section", "article", "main", "header",
     "blockquote", "pre", "hr", "dd", "dt", "dl", "figure", "figcaption", "body", "title"}
)  # fmt: skip
_VOID_TAGS = frozenset({"br", "hr", "img", "input", "meta", "link", "area", "base", "col", "wbr"})


class _TextExtractor(HTMLParser):
    def __init__(self, keep_code: bool) -> None:
        super().__init__(convert_charrefs=True)
        self.keep_code = keep_code
        self.parts: list[str] = []
        self._skip: list[str] = []
        self._in_head = False
        self._in_title = False
        self._pre = 0

    @property
    def _hidden(self) -> bool:
        if self._skip:
            return True
        if self._in_head and not self._in_title:
            return True
        return bool(self._pre and not self.keep_code)

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in _VOID_TAGS:
            if tag in _BLOCK_TAGS and not self._hidden:
                self.parts.append("\n")
            return
        if tag == "head":
            self._in_head = True
        elif tag == "title":
            self._in_title = True
        if tag in _SKIP_TAGS:
            self._skip.append(tag)
        if tag == "pre":
            self._pre += 1
        if self._hidden:
            return
        if tag in _BLOCK_TAGS or (len(tag) == 2 and tag[0] == "h" and tag[1] in "123456"):
            self.parts.append("\n")
            if tag[0] == "h" and len(tag) == 2:
                self.parts.append("#" * int(tag[1]) + " ")

    def handle_endtag(self, tag: str) -> None:
        if tag in _VOID_TAGS:
            return
        if tag == "head":
            self._in_head = False
        elif tag == "title":
            self._in_title = False
        if tag in _SKIP_TAGS and tag in self._skip:
            while self._skip.pop() != tag:
                pass
        if tag == "pre" and self._pre:
            self._pre -= 1
        if not self._hidden and (tag in _BLOCK_TAGS or (len(tag) == 2 and tag[0] == "h")):
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if not self._hidden:
            self.parts.append(data if self._pre else re.sub(r"\s+", " ", data))


def _html_text(raw: str, keep_code: bool) -> str:
    parser = _TextExtractor(keep_code)
    parser.feed(raw)
    parser.close()
    text = "".join(parser.parts)
    return "\n".join(ln.strip() for ln in text.split("\n"))


def _read_utf8(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise TrainingDataError(f"{path}: not valid UTF-8 ({exc.reason})") from exc


def _collect(paths: Iterable[str | Path], kinds: tuple[str, ...]) -> list[tuple[Path, str, str]]:
    """``(file, kind, label)`` in input order, directories expanded in sorted order."""
    found: list[tuple[Path, str, str]] = []
    for raw in paths:
        path = Path(raw)
        if path.is_dir():
            files = sorted(
                (p for p in path.rglob("*") if p.is_file()),
                key=lambda p: p.relative_to(path).as_posix(),
            )
            for file in files:
                rel = file.relative_to(path)
                if any(part.startswith(".") for part in rel.parts):
                    continue
                kind = _SUFFIX_KIND.get(file.suffix.lower())
                if kind in kinds:
                    found.append((file, kind, f"{path.name}/{rel.as_posix()}"))
        elif path.is_file():
            kind = _SUFFIX_KIND.get(path.suffix.lower())
            if kind is None or kind not in kinds:
                raise TrainingDataError(
                    f"paths: {path} has no supported kind (expected one of {', '.join(kinds)})"
                )
            found.append((path, kind, path.name))
        else:
            raise TrainingDataError(f"paths: {path} does not exist")
    return found


def ingest(
    paths: str | Path | Iterable[str | Path],
    *,
    license: str,  # noqa: A002 - mirrors Document.license
    source: str | None = None,
    kinds: Sequence[str] = _INGEST_KINDS,
    keep_code: bool = False,
    lang: str | None = None,
) -> list[Document]:
    """Read Markdown, text, HTML and JSONL files into normalised :class:`Document` records.

    ``license`` is required (an SPDX id or ``"proprietary"``) and stored on every document;
    ``source`` defaults to the file's label (``<dir>/<relative path>``, or the file name).
    Directories are walked in sorted order, hidden files skipped, and only files whose suffix
    maps to one of ``kinds`` are read; an explicitly named file of another kind is an error.
    Markdown loses front matter, comments, link targets and (unless ``keep_code``) fenced code;
    HTML loses ``script``, ``style``, ``nav``, ``noscript``, ``template``, ``svg``, ``iframe``,
    ``footer``, ``aside``, the head (except the title) and (unless ``keep_code``) ``pre`` blocks;
    a JSONL line needs a ``text`` string and may carry ``lang``.  ``lang`` forces the language,
    else :func:`detect_lang` decides (``"other"`` documents are dropped later by
    :func:`prepare`).  Files with no text yield no document.  Nothing is fetched or executed."""
    if not isinstance(license, str) or not license.strip():
        raise TrainingDataError("license is required: pass an SPDX id or 'proprietary'")
    bad = [k for k in kinds if k not in _INGEST_KINDS]
    if bad or not kinds:
        raise TrainingDataError(f"kinds must be a nonempty subset of {_INGEST_KINDS}, got {bad}")
    if lang is not None and lang not in ("vi", "en"):
        raise TrainingDataError(f"lang must be 'vi', 'en' or None, got {lang!r}")
    if isinstance(paths, str | Path):
        paths = [paths]
    docs: list[Document] = []
    for file, kind, label in _collect(paths, tuple(kinds)):
        raw = _read_utf8(file)
        if kind == "jsonl":
            units = _jsonl_units(raw, label)
        elif kind == "md":
            units = [(label, _markdown_text(raw, keep_code), None)]
        elif kind == "html":
            units = [(label, _html_text(raw, keep_code), None)]
        else:
            units = [(label, raw, None)]
        for unit_label, text, unit_lang in units:
            text = normalize(text)
            if not text:
                continue
            doc_lang = lang or unit_lang or detect_lang(text)
            docs.append(
                Document(
                    id=content_id("doc", "ingest", unit_label, text),
                    text=text,
                    lang=doc_lang,
                    kind=kind,
                    source=source or unit_label,
                    license=license.strip(),
                    meta={"path": unit_label, "format": kind},
                )
            )
    return docs


def _jsonl_units(raw: str, label: str) -> list[tuple[str, str, str | None]]:
    units: list[tuple[str, str, str | None]] = []
    for number, line in enumerate(raw.split("\n"), 1):
        if not line.strip():
            continue
        where = f"{label}:{number}"
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            raise TrainingDataError(f"{where}: invalid JSON ({exc.msg})") from exc
        if not isinstance(obj, dict) or not isinstance(obj.get("text"), str):
            raise TrainingDataError(f"{where}: field 'text' must be a string")
        line_lang = obj.get("lang")
        if line_lang is not None and line_lang not in ("vi", "en"):
            raise TrainingDataError(f"{where}: field 'lang' must be 'vi' or 'en'")
        units.append((where, obj["text"], line_lang))
    return units


# --- built-in documents -----------------------------------------------------------------------

_WEEKDAYS = {
    "en": ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"),
    "vi": ("thứ Hai", "thứ Ba", "thứ Tư", "thứ Năm", "thứ Sáu", "thứ Bảy", "Chủ nhật"),
}
_PHASES = {
    "en": {
        "pre_open": "pre-open",
        "opening_auction": "opening auction",
        "continuous": "continuous trading",
        "break": "break",
        "closing_auction": "closing auction",
        "post_close": "post-close",
        "closed": "closed",
    },
    "vi": {
        "pre_open": "trước giờ mở cửa",
        "opening_auction": "khớp lệnh định kỳ mở cửa",
        "continuous": "khớp lệnh liên tục",
        "break": "nghỉ giữa phiên",
        "closing_auction": "khớp lệnh định kỳ đóng cửa",
        "post_close": "giao dịch sau giờ",
        "closed": "đóng cửa",
    },
}


def _num(value: Decimal, lang: str) -> str:
    """``value`` exactly as the registry has it, with the language's separators."""
    norm = value.normalize()
    exponent = norm.as_tuple().exponent
    decimals = max(0, -exponent) if isinstance(exponent, int) else 0
    return format_value(float(value), "number", lang, decimals=decimals)


def _percent(fraction: Decimal, lang: str) -> str:
    return _num(fraction * 100, lang) + "%"


def _yes_no(flag: bool, lang: str) -> str:
    return ("có" if flag else "không") if lang == "vi" else ("yes" if flag else "no")


def _clock(value: Any) -> str:
    return value.strftime("%H:%M")


def _weekday_closures(rules: Any, year: int) -> list[date]:
    calendar = rules.calendar
    day = date(year, 1, 1)
    out: list[date] = []
    while day.year == year:
        if day.weekday() in calendar.weekmask and not calendar.is_trading_day(day):
            out.append(day)
        day += timedelta(days=1)
    return out


def _worked_examples(rules: Any, lang: str) -> list[str]:
    """Registry-derived examples at fixed reference prices (tick and band arithmetic)."""
    vi = lang == "vi"
    out: list[str] = []
    ticks = rules.ticks
    probes = [b if b > 0 else Decimal(1) for b, _ in ticks.steps]
    shown = "; ".join(f"{_num(p, lang)} -> {_num(ticks.tick(p), lang)}" for p in probes)
    out.append(
        f"Ví dụ bước giá của {rules.id} (giá -> bước giá): {shown}."
        if vi
        else f"Tick examples for {rules.id} (price -> tick): {shown}."
    )
    if rules.band is not None:
        ref = Decimal(1800) if rules.multiplier != 1 else Decimal(20000)
        floor, ceiling = rules.limits(ref)  # type: ignore[misc]
        out.append(
            f"Ví dụ biên độ của {rules.id}: giá tham chiếu {_num(ref, lang)} có giá sàn "
            f"{_num(floor, lang)} và giá trần {_num(ceiling, lang)}."
            if vi
            else f"Band example for {rules.id}: reference price {_num(ref, lang)} gives a floor "
            f"of {_num(floor, lang)} and a ceiling of {_num(ceiling, lang)}."
        )
    return out


def _rulebook_text(rules: Any, lang: str, year: int) -> str:
    vi = lang == "vi"
    cal = rules.calendar
    lines: list[str] = []
    if vi:
        lines.append(f"Quy tắc giao dịch của {rules.name} (mã thị trường {rules.id}), lấy từ "
                     "sổ đăng ký thị trường của VietQuant.")  # fmt: skip
        lines.append(f"Tiền tệ: {rules.currency}. Múi giờ: {cal.tz}.")
    else:
        lines.append(f"Trading rules of {rules.name} (market id {rules.id}), read from the "
                     "VietQuant market registry.")  # fmt: skip
        lines.append(f"Currency: {rules.currency}. Time zone: {cal.tz}.")
    days = ", ".join(_WEEKDAYS[lang][d] for d in sorted(cal.weekmask))
    lines.append(f"{'Các ngày giao dịch trong tuần' if vi else 'Trading weekdays'}: {days}.")
    if cal.regular:
        head = "Các phiên trong ngày" if vi else "Sessions"
        lines.append(f"{head}:")
        for s in cal.regular:
            end = "24:00" if _clock(s.end) == "23:59" and s.end.second == 59 else _clock(s.end)
            lines.append(f"- {_PHASES[lang][s.phase.value]}: {_clock(s.start)}-{end}")
    else:
        lines.append("Giao dịch liên tục cả ngày." if vi else "Trades around the clock.")
    ladder = "; ".join(
        (f"từ {_num(b, lang)}: {_num(t, lang)}" if vi else f"from {_num(b, lang)}: {_num(t, lang)}")
        for b, t in rules.ticks.steps
    )
    lines.append(f"{'Bước giá' if vi else 'Tick size'}: {ladder}.")
    lines.append(f"{'Lô giao dịch' if vi else 'Lot size'}: {_num(rules.lot_size, lang)}. "
                 f"{'Cho phép lô lẻ' if vi else 'Odd lots allowed'}: "
                 f"{_yes_no(rules.odd_lot_allowed, lang)}.")  # fmt: skip
    if rules.band is None:
        lines.append("Biên độ giá: không có." if vi else "Daily price band: none.")
    else:
        band = _percent(rules.band.pct, lang)
        text = (
            f"Biên độ giá: ±{band} quanh giá tham chiếu"
            if vi
            else f"Daily price band: ±{band} around the reference price"
        )  # noqa: E501
        if rules.wide_band is not None and rules.wide_band.pct != rules.band.pct:
            wide = _percent(rules.wide_band.pct, lang)
            text += f"; ngày niêm yết đầu tiên ±{wide}" if vi else f"; first listing day ±{wide}"
            if rules.wide_band_after_days is not None:
                n = rules.wide_band_after_days
                text += (
                    f" và ngày giao dịch lại sau {n} phiên tạm ngừng trở lên"
                    if vi
                    else f" and the first day back after {n} or more missed trading days"
                )
        lines.append(text + ".")
    lines.append(
        f"{'Thanh toán' if vi else 'Settlement'}: T+{rules.settlement_days}. "
        f"{'Bán được cổ phiếu chưa thanh toán' if vi else 'Unsettled shares may be sold'}: "
        f"{_yes_no(rules.sell_unsettled, lang)}. "
        f"{'Cho phép bán khống' if vi else 'Short selling allowed'}: "
        f"{_yes_no(rules.allow_short, lang)}."
    )
    fees = rules.fees
    lines.append(
        (
            f"Phí mặc định: hoa hồng {_num(fees.commission_bps, lang)} điểm cơ bản, thuế bán "
            f"{_num(fees.sell_tax_bps, lang)} điểm cơ bản, phí mỗi hợp đồng "
            f"{_num(fees.per_contract, lang)} {rules.currency}."
        )
        if vi
        else (
            f"Default fees: commission {_num(fees.commission_bps, lang)} bps, sell tax "
            f"{_num(fees.sell_tax_bps, lang)} bps, per-contract fee "
            f"{_num(fees.per_contract, lang)} {rules.currency}."
        )
    )
    if rules.order_types:
        lines.append(
            (
                "Loại lệnh ngoài lệnh thị trường và giới hạn"
                if vi
                else "Order types beyond market and limit"
            )
            + f": {', '.join(rules.order_types)}."
        )
    if rules.max_order_quantity is not None:
        lines.append(
            f"{'Khối lượng tối đa mỗi lệnh' if vi else 'Maximum order quantity'}: "
            f"{_num(rules.max_order_quantity, lang)}."
        )
    if rules.multiplier != 1:
        lines.append(
            f"{'Hệ số nhân' if vi else 'Contract multiplier'}: {_num(rules.multiplier, lang)}."
        )
    if rules.margin is not None:
        lines.append(
            f"{'Ký quỹ ban đầu' if vi else 'Initial margin'}: {_percent(rules.margin, lang)}."
        )
    lines.extend(_worked_examples(rules, lang))
    closures = _weekday_closures(rules, year)
    if closures:
        listed = ", ".join(format_value(d, "date", lang) for d in closures)
        lines.append(
            f"Ngày nghỉ rơi vào các ngày trong tuần của năm {year} ({len(closures)} ngày): "
            f"{listed}."
            if vi
            else f"Weekday closures in {year} ({len(closures)} days): {listed}."
        )
    else:
        lines.append(
            f"Không có ngày nghỉ nào trong tuần của năm {year}."
            if vi
            else f"No weekday closures in {year}."
        )
    if rules.notes and not vi:
        lines.append("Registry notes:")
        lines.extend(f"- {note}" for note in rules.notes)
    return "\n".join(lines)


def _rulebook_documents(langs: tuple[str, ...], year: int) -> list[Document]:
    from vietquant.markets import get_market, list_markets

    docs = []
    for market_id in list_markets():
        rules = get_market(market_id)
        for lang in langs:
            docs.append(
                Document(
                    id=content_id("doc", "rulebook", market_id, lang, year),
                    text=normalize(_rulebook_text(rules, lang, year)),
                    lang=lang,
                    kind="rulebook",
                    source=f"vietquant.markets:{market_id}",
                    license=LICENSE,
                    meta={"market": market_id, "year": year, "synthetic": False},
                )
            )
    return docs


_ROLE = re.compile(r":[a-z]+:`~?([^`]+)`")
_DOCTEST = re.compile(r"^\s*(>>>|\.\.\.)\s?")


def _clean_docstring(doc: str) -> str:
    lines: list[str] = []
    skipping = False
    for line in inspect.cleandoc(doc).split("\n"):
        if _DOCTEST.match(line):
            skipping = True
            continue
        if skipping:
            if line.strip():
                continue
            skipping = False
        lines.append(line)
    text = "\n".join(lines)
    text = _ROLE.sub(
        lambda m: m.group(1).rsplit(".", 1)[-1] if "~" in m.group(0) else m.group(1), text
    )
    text = text.replace("``", "`").replace("**", "")
    return text


def _method_note_documents() -> list[Document]:
    docs = []
    for name in METHOD_MODULES:
        try:
            module = importlib.import_module(name)
        except ImportError as exc:
            raise TrainingDataError(f"method module {name!r} cannot be imported: {exc}") from exc
        if not module.__doc__:
            raise TrainingDataError(f"method module {name!r} has no docstring")
        text = normalize(f"VietQuant method note: {name}\n\n{_clean_docstring(module.__doc__)}")
        docs.append(
            Document(
                id=content_id("doc", "method_note", name),
                text=text,
                lang="en",
                kind="method_note",
                source=f"vietquant:{name}",
                license=LICENSE,
                meta={"module": name, "synthetic": False},
            )
        )
    return docs


_COMMENTARY_SYMBOLS = ("SYNA", "SYNB", "SYNC")
_COMMENTARY_PERIODS = (20, 60, 120)
_COMMENTARY_START = datetime(2025, 1, 2, tzinfo=UTC)


def commentary_facts(seed: int, periods: int) -> dict[str, Any]:
    """Statistics of a seeded synthetic universe: the only source of numbers in the commentary."""
    from vietquant.data.bars import synthetic_universe

    _, bars = synthetic_universe(
        _COMMENTARY_SYMBOLS, start=_COMMENTARY_START, periods=periods, seed=seed
    )
    closes: dict[str, list[float]] = {s: [] for s in _COMMENTARY_SYMBOLS}
    for bar in bars:
        closes[bar.symbol].append(float(bar.close))
    per_symbol: dict[str, dict[str, float]] = {}
    returns: dict[str, list[float]] = {}
    for sym, series in closes.items():
        rets = [b / a - 1 for a, b in zip(series, series[1:], strict=False)]
        logs = [math.log(b / a) for a, b in zip(series, series[1:], strict=False)]
        returns[sym] = rets
        peak, mdd = series[0], 0.0
        for price in series:
            peak = max(peak, price)
            mdd = min(mdd, price / peak - 1)
        per_symbol[sym] = {
            "first": series[0],
            "last": series[-1],
            "ret": series[-1] / series[0] - 1,
            "vol": statistics.stdev(logs) * math.sqrt(252),
            "mdd": mdd,
            "best": max(rets),
            "worst": min(rets),
        }
    pairs = [
        statistics.correlation(returns[a], returns[b])
        for i, a in enumerate(_COMMENTARY_SYMBOLS)
        for b in _COMMENTARY_SYMBOLS[i + 1 :]
    ]
    ranked = sorted(per_symbol, key=lambda s: (per_symbol[s]["ret"], s))
    return {
        "seed": seed,
        "periods": periods,
        "symbols": per_symbol,
        "top": ranked[-1],
        "bottom": ranked[0],
        "mean_corr": sum(pairs) / len(pairs),
    }


def _commentary_text(facts: dict[str, Any], lang: str) -> str:
    def pct(v: float, signed: bool = False) -> str:
        return format_value(v, "pct", lang, decimals=2, signed=signed)

    def number(v: float) -> str:
        return format_value(v, "number", lang, decimals=2)

    vi = lang == "vi"
    periods, seed = facts["periods"], facts["seed"]
    lines = [
        (
            f"Đây là dữ liệu mô phỏng (không phải thị trường thật): ba mã tổng hợp sinh bằng "
            f"seed {seed}, dài {periods} phiên."
        )
        if vi
        else (
            f"This is simulated data (not a real market): three synthetic symbols generated "
            f"with seed {seed} over {periods} sessions."
        )
    ]
    for sym, s in facts["symbols"].items():
        if vi:
            lines.append(
                f"Mã {sym}: giá đóng cửa đi từ {number(s['first'])} đến {number(s['last'])} "
                f"({pct(s['ret'], True)}); biến động thực hiện quy năm {pct(s['vol'])}; mức sụt "
                f"giảm sâu nhất {pct(s['mdd'])}; biến động một ngày lớn nhất là "
                f"{pct(s['best'], True)} và {pct(s['worst'], True)}."
            )
        else:
            lines.append(
                f"{sym}: the close moved from {number(s['first'])} to {number(s['last'])} "
                f"({pct(s['ret'], True)}); annualised realised volatility was {pct(s['vol'])}; "
                f"the deepest drawdown was {pct(s['mdd'])}; the largest one-day moves were "
                f"{pct(s['best'], True)} and {pct(s['worst'], True)}."
            )
    top, bottom = facts["top"], facts["bottom"]
    corr = format_value(facts["mean_corr"], "number", lang, decimals=2)
    top_ret = pct(facts["symbols"][top]["ret"], True)
    bottom_ret = pct(facts["symbols"][bottom]["ret"], True)
    if vi:
        lines.append(
            f"Trong rổ này, {top} có lợi suất cao nhất ({top_ret}) và {bottom} thấp nhất "
            f"({bottom_ret}); tương quan trung bình theo cặp của lợi suất ngày là {corr}."
        )
        lines.append("Mọi con số trên được tính từ chuỗi mô phỏng và chỉ mô tả mẫu này.")
    else:
        lines.append(
            f"Across the basket, {top} had the highest return ({top_ret}) and {bottom} the "
            f"lowest ({bottom_ret}); the average pairwise correlation of daily returns was "
            f"{corr}."
        )
        lines.append("Every figure above is computed from the simulated series and describes "
                     "this sample only.")  # fmt: skip
    lines.append(DISCLAIMER[lang])
    return "\n".join(lines)


def _commentary_documents(langs: tuple[str, ...], seed: int) -> list[Document]:
    docs = []
    for k, periods in enumerate(_COMMENTARY_PERIODS):
        facts = commentary_facts(seed + k, periods)
        for lang in langs:
            docs.append(
                Document(
                    id=content_id("doc", "commentary", seed + k, periods, lang),
                    text=_commentary_text(facts, lang),
                    lang=lang,
                    kind="commentary",
                    source="vietquant.training.corpus:synthetic-commentary",
                    license=LICENSE,
                    meta={"synthetic": True, "seed": seed + k, "periods": periods},
                )
            )
    return docs


def builtin_documents(
    *,
    langs: Sequence[str] = ("vi", "en"),
    seed: int = 0,
    kinds: Sequence[str] | None = None,
    year: int = DEFAULT_YEAR,
) -> list[Document]:
    """Documents VietQuant builds itself, in :data:`BUILTIN_KINDS` order (``kinds`` filters).

    ``glossary``: one per term and language.  ``rulebook``: one per registered market and
    language, with ``year``'s weekday closures.  ``method_note``: module docstrings (English
    only, so none for a Vietnamese-only ``langs``).  ``commentary``: three templated paragraphs
    per language about seeded synthetic series (seeds ``seed``, ``seed + 1``, ``seed + 2``).
    All are licensed ``Apache-2.0``; the synthetic ones carry ``meta["synthetic"] = True``."""
    wanted = require_langs(tuple(langs))
    chosen = BUILTIN_KINDS if kinds is None else tuple(kinds)
    unknown = [k for k in chosen if k not in BUILTIN_KINDS]
    if unknown or not chosen:
        raise TrainingDataError(
            f"kinds must be a nonempty subset of {BUILTIN_KINDS}, got {unknown}"
        )
    if isinstance(year, bool) or not isinstance(year, int) or not 1583 <= year <= 9999:
        raise TrainingDataError(f"year must be an integer in [1583, 9999], got {year!r}")
    docs: list[Document] = []
    if "glossary" in chosen:
        docs.extend(glossary_documents(wanted))
    if "rulebook" in chosen:
        docs.extend(_rulebook_documents(wanted, year))
    if "method_note" in chosen and "en" in wanted:
        docs.extend(_method_note_documents())
    if "commentary" in chosen:
        docs.extend(_commentary_documents(wanted, seed))
    return docs
