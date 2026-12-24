"""Publishable bundles: copy-ready text, chart images and a hash manifest, with re-verification.

A bundle directory holds ``facts.json``, ``thread.<lang>.txt``, ``article.<lang>.md``,
``charts/<name>.png``, optional TikTok carousels (``carousel/<lang>/NN-<name>.jpg``,
``carousel/<lang>/slides.json`` with each slide's visible text, ``caption.<lang>.txt`` = title,
blank line, description), extra files and ``manifest.json`` with the SHA-256 of every file.
:func:`verify_bundle` re-hashes everything and re-runs the number and compliance gates on the
stored text against the stored facts, so a hand-edited post or swapped image is caught before it
is published.

Honest limits: hashes detect accidental or casual edits, not a determined forger who also
rewrites the manifest (there is no signature).  The number check of an article skips its
"Method and data" block, which copies notes and hashes from the fact sheet.  A passing
verification means the text is consistent with its facts and free of advisory phrases, not that
it is correct or lawful to publish.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath

from vietquant.experiments.registry import code_version
from vietquant.studio.carousel import (
    MAX_SLIDES,
    Carousel,
    check_caption,
    check_carousel,
    check_image,
    check_name,
    check_slide_text,
)
from vietquant.studio.facts import FactSheet
from vietquant.studio.textcheck import (
    DISCLAIMER,
    X_LIMIT,
    ContentError,
    check_numbers,
    compliance_issues,
    synthetic_label_issue,
    x_length,
)
from vietquant.studio.writer import METHOD_MARKER, Draft

MANIFEST = "manifest.json"
_SEPARATOR = "-----"
_HEADER = re.compile(r"^\[(\d+)/(\d+)\] (\d+)/280$")
_RESERVED = {MANIFEST, "facts.json"}


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _safe_relpath(name: str) -> str:
    path = PurePosixPath(name)
    if not name or path.is_absolute() or ".." in path.parts or "\\" in name:
        raise ValueError(f"unsafe bundle path {name!r}")
    return path.as_posix()


def _thread_text(posts: list[str]) -> str:
    blocks = []
    for i, post in enumerate(posts, 1):
        if any(line.strip() == _SEPARATOR for line in post.splitlines()):
            raise ValueError(f"post {i} contains the separator line {_SEPARATOR!r}")
        blocks.append(f"[{i}/{len(posts)}] {x_length(post)}/{X_LIMIT}\n{post}")
    return f"\n{_SEPARATOR}\n".join(blocks) + "\n"


def _parse_thread(text: str) -> list[tuple[str | None, str]]:
    """``(header, post)`` pairs; header is None when a block has no valid header line."""
    parsed: list[tuple[str | None, str]] = []
    for block in re.split(rf"^{_SEPARATOR}$", text, flags=re.MULTILINE):
        block = block.strip("\n")
        if not block.strip():
            continue
        first, _, rest = block.partition("\n")
        if _HEADER.match(first):
            parsed.append((first, rest.strip("\n")))
        else:
            parsed.append((None, block))
    return parsed


def write_bundle(
    out_dir: str | Path,
    sheet: FactSheet,
    draft: Draft,
    *,
    charts: Mapping[str, bytes] = {},
    files: Mapping[str, bytes | str] = {},
    carousels: Mapping[str, Carousel] = {},
) -> Path:
    """Write the bundle into ``out_dir`` (created) and return it.

    ``charts`` maps a name to PNG bytes (``charts/<name>.png``); ``files`` maps relative paths to
    extra content.  Raises ``ValueError`` for unsafe or colliding paths.
    """
    root = Path(out_dir)
    payload: dict[str, bytes] = {
        "facts.json": (json.dumps(sheet.to_json(), ensure_ascii=False, indent=2) + "\n").encode(
            "utf-8"
        )
    }

    def put(relpath: str, data: bytes) -> None:
        relpath = _safe_relpath(relpath)
        if relpath in _RESERVED or relpath in payload:
            raise ValueError(f"bundle path {relpath!r} is reserved or duplicated")
        payload[relpath] = data

    for lang, posts in draft.threads.items():
        put(f"thread.{lang}.txt", _thread_text(posts).encode("utf-8"))
    for lang, article in draft.articles.items():
        put(f"article.{lang}.md", article.encode("utf-8"))
    for name, data in charts.items():
        stem = name[:-4] if name.endswith(".png") else name
        if "/" in stem or "\\" in stem:
            raise ValueError(f"chart name {name!r} must not contain a path separator")
        put(f"charts/{stem}.png", bytes(data))
    for lang, car in carousels.items():
        if lang != car.lang:
            raise ValueError(f"carousel key {lang!r} differs from its lang {car.lang!r}")
        if issues := check_carousel(car, sheet):
            raise ContentError([f"carousel {lang}: {p}" for p in issues])
        index = []
        for i, slide in enumerate(car.slides, 1):
            file = f"{i:02d}-{slide.name}.jpg"
            put(f"carousel/{lang}/{file}", bytes(slide.image))
            index.append({"file": file, "name": slide.name, "text": slide.text})
        put(
            f"carousel/{lang}/slides.json",
            (json.dumps(index, ensure_ascii=False, indent=2) + "\n").encode("utf-8"),
        )
        put(f"caption.{lang}.txt", f"{car.title}\n\n{car.description}\n".encode())
    for relpath, content in files.items():
        put(relpath, content.encode("utf-8") if isinstance(content, str) else bytes(content))

    root.mkdir(parents=True, exist_ok=True)
    for relpath, data in payload.items():
        target = root / relpath
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    manifest = {
        "kind": sheet.kind,
        "as_of": sheet.as_of.isoformat(),
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "sheet_sha256": sheet.sha256(),
        "data_sha256": sheet.provenance.get("data_sha256"),
        "code_version": code_version(),  # version plus +g<sha>[.dirty] in a git checkout
        "files": {relpath: _sha256(payload[relpath]) for relpath in sorted(payload)},
    }
    (root / MANIFEST).write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return root


def verify_bundle(directory: str | Path) -> list[str]:
    """Problems found in a bundle (``[]`` = OK).

    Checks: manifest present, every listed file exists and matches its hash, no unlisted files,
    ``facts.json`` matches ``sheet_sha256``; then for each thread and article the length, the
    numbers against the facts, the compliance lint and the disclaimer.
    """
    root = Path(directory)
    manifest_path = root / MANIFEST
    if not manifest_path.is_file():
        return [f"{MANIFEST} is missing"]
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        listed: dict[str, str] = dict(manifest["files"])
    except (ValueError, KeyError, TypeError):
        return [f"{MANIFEST} is not a valid manifest"]

    problems: list[str] = []
    for relpath, expected in listed.items():
        try:
            safe = _safe_relpath(relpath)
        except ValueError:
            problems.append(f"manifest lists unsafe path {relpath!r}")
            continue
        path = root / safe
        if not path.is_file():
            problems.append(f"missing file: {safe}")
        elif _sha256(path.read_bytes()) != expected:
            problems.append(f"hash mismatch: {safe}")
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        relpath = path.relative_to(root).as_posix()
        if relpath != MANIFEST and relpath not in listed:
            problems.append(f"unlisted file: {relpath}")

    facts_path = root / "facts.json"
    if not facts_path.is_file():
        return [*problems, "facts.json is missing; text cannot be checked"]
    try:
        sheet = FactSheet.from_json(json.loads(facts_path.read_text(encoding="utf-8")))
    except (ValueError, KeyError, TypeError):
        return [*problems, "facts.json is not a valid fact sheet"]
    if sheet.sha256() != manifest.get("sheet_sha256"):
        problems.append("facts.json does not match manifest sheet_sha256")

    for path in sorted(root.glob("thread.*.txt")):
        problems.extend(_check_thread(path, path.name.split(".")[1], sheet))
    for path in sorted(root.glob("article.*.md")):
        problems.extend(_check_article(path, path.name.split(".")[1], sheet))
    problems.extend(_check_carousels(root, sheet))
    return problems


def _check_carousels(root: Path, sheet: FactSheet) -> list[str]:
    problems: list[str] = []
    langs = {p.parent.name for p in root.glob("carousel/*/slides.json")}
    langs |= {p.name.split(".")[1] for p in root.glob("caption.*.txt")}
    langs |= {p.name for p in root.glob("carousel/*") if p.is_dir()}
    for lang in sorted(langs):
        if lang not in DISCLAIMER:
            problems.append(f"carousel/{lang}: unsupported language")
            continue
        problems.extend(_check_carousel_lang(root, lang, sheet))
    return problems


def _check_carousel_lang(root: Path, lang: str, sheet: FactSheet) -> list[str]:
    folder = root / "carousel" / lang
    index = folder / "slides.json"
    caption = root / f"caption.{lang}.txt"
    problems: list[str] = []
    try:
        entries = json.loads(index.read_text(encoding="utf-8"))
        entries = [(str(e["file"]), str(e["name"]), str(e["text"])) for e in entries]
    except (OSError, ValueError, KeyError, TypeError):
        problems.append(f"carousel/{lang}/slides.json is missing or invalid")
        entries = []
    if index.is_file() and not 1 <= len(entries) <= MAX_SLIDES:
        problems.append(f"carousel/{lang}: slide count {len(entries)} not in 1..{MAX_SLIDES}")
    listed: set[str] = set()
    for file, name, text in entries:
        label = f"carousel/{lang}/{file}"
        if "/" in file or "\\" in file or not file.endswith(".jpg"):
            problems.append(f"{label}: unsafe slide file name")
            continue
        listed.add(file)
        if (issue := check_name(name)) is not None:
            problems.append(f"{label}: {issue}")
        path = folder / file
        if not path.is_file():
            problems.append(f"{label}: slide file is missing")
        else:
            problems.extend(check_image(label, path.read_bytes()))
        problems.extend(check_slide_text(label, text, lang, sheet))
    for path in sorted(folder.glob("*.jpg")):
        if path.name not in listed:
            problems.append(f"carousel/{lang}/{path.name}: not listed in slides.json")
    if not caption.is_file():
        problems.append(f"{caption.name} is missing")
        return problems
    title, sep, description = caption.read_text(encoding="utf-8").partition("\n\n")
    if not sep:
        problems.append(f"{caption.name}: expected title, blank line, description")
    problems.extend(
        f"{caption.name}: {p}" for p in check_caption(title, description.rstrip("\n"), lang, sheet)
    )
    return problems


def _check_text(name: str, text: str, lang: str, sheet: FactSheet, numbers: str) -> list[str]:
    allowed = sheet.allowed_numbers(lang)
    found = [*check_numbers(numbers, allowed), *compliance_issues(text, lang)]
    return [f"{name}: {issue}" for issue in found]


def _check_thread(path: Path, lang: str, sheet: FactSheet) -> list[str]:
    if lang not in DISCLAIMER:
        return [f"{path.name}: unsupported language {lang!r}"]
    posts = _parse_thread(path.read_text(encoding="utf-8"))
    if not posts:
        return [f"{path.name}: no posts"]
    problems: list[str] = []
    for i, (header, post) in enumerate(posts, 1):
        name = f"{path.name} post {i}"
        length = x_length(post)
        if header is None:
            problems.append(f"{name}: missing '[i/n] length/280' header")
        elif int(_HEADER.match(header).group(3)) != length:  # type: ignore[union-attr]
            problems.append(f"{name}: header length differs from actual {length}")
        if length > X_LIMIT:
            problems.append(f"{name}: {length} > {X_LIMIT} weighted characters")
        problems.extend(_check_text(name, post, lang, sheet, post))
    if DISCLAIMER[lang] not in posts[-1][1]:
        problems.append(f"{path.name}: last post lacks the disclaimer")
    if (label := synthetic_label_issue(posts[0][1], lang, sheet)) is not None:
        problems.append(f"{path.name} post 1: {label}")
    return problems


def _check_article(path: Path, lang: str, sheet: FactSheet) -> list[str]:
    if lang not in DISCLAIMER:
        return [f"{path.name}: unsupported language {lang!r}"]
    text = path.read_text(encoding="utf-8")
    body = text.split(METHOD_MARKER, 1)[0]
    problems = _check_text(path.name, text, lang, sheet, body)
    if DISCLAIMER[lang] not in text:
        problems.append(f"{path.name}: lacks the disclaimer")
    return problems
