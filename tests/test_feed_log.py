"""Signal feed log: hash chain, tamper detection, close rules, refusals, head signature."""

from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import pytest
from feed_support import T0, add_signal, new_feed
from products_support import make_card

from vietquant.feed import (
    FeedError,
    close_signal,
    feed_state,
    publish_signal,
    read_entries,
    sign_head,
    verify_feed,
    verify_signature,
)
from vietquant.feed.log import GENESIS, canonical


def _lines(path: Path) -> list[str]:
    return path.read_text(encoding="utf-8").splitlines()


def _write(path: Path, lines: list[str]) -> None:
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _two_signals(tmp_path: Path) -> Path:
    path = new_feed(tmp_path)
    add_signal(path, "s1", "AAA", 1.0, 5, T0)
    add_signal(path, "s2", "BBB", -0.5, 3, "2026-01-06T09:00:00+07:00")
    close_signal(path, signal_id="s1", price=106.0, at="2026-01-08T15:00:00+07:00")
    return path


def test_chain_links_and_verifies(tmp_path: Path) -> None:
    path = _two_signals(tmp_path)
    entries = read_entries(path)
    assert [e["type"] for e in entries] == ["init", "signal", "signal", "close"]
    assert entries[0]["prev_sha256"] == GENESIS
    for prev, cur in zip(entries, entries[1:], strict=False):
        assert cur["prev_sha256"] == prev["sha256"]
    assert all(line == canonical(json.loads(line)) for line in _lines(path))
    result = verify_feed(path)
    assert result.ok and result.entries == 4 and result.signals == 2 and result.closed == 1
    assert result.open_signals == ("s2",) and result.head == entries[-1]["sha256"]
    state = feed_state(path)
    assert (
        state["signals"]["s1"]["close"]["price"] == 106.0
        and state["signals"]["s2"]["close"] is None
    )
    entry = entries[1]
    assert entry["card_id"] == make_card().id and entry["card_verdict"] == "inconclusive"


def test_editing_any_field_is_detected_on_that_line(tmp_path: Path) -> None:
    path = _two_signals(tmp_path)
    lines = _lines(path)
    edited = lines.copy()
    edited[1] = edited[1].replace('"exposure":1.0', '"exposure":0.2')
    _write(path, edited)
    result = verify_feed(path)
    assert not result.ok
    assert result.problems == ("line 2: sha256 does not match the entry content (entry edited)",)


def test_edit_with_recomputed_hash_breaks_the_next_link(tmp_path: Path) -> None:
    path = _two_signals(tmp_path)
    lines = _lines(path)
    entry = json.loads(lines[1])
    entry["exposure"] = 0.2
    entry.pop("sha256")
    import hashlib

    entry["sha256"] = hashlib.sha256(canonical(entry).encode()).hexdigest()
    lines[1] = canonical(entry)
    _write(path, lines)
    problems = verify_feed(path).problems
    assert problems == ("line 3: prev_sha256 does not match the previous entry (chain broken)",)


def test_removed_reordered_truncated_and_reformatted_logs_fail(tmp_path: Path) -> None:
    path = _two_signals(tmp_path)
    lines = _lines(path)
    _write(path, lines[:1] + lines[2:])
    assert any("seq" in p or "chain broken" in p for p in verify_feed(path).problems)
    _write(path, [lines[0], lines[2], lines[1], lines[3]])
    assert not verify_feed(path).ok
    path.write_text("\n".join(lines) + "\n" + lines[3][:20], encoding="utf-8")
    assert any("not valid JSON" in p or "newline" in p for p in verify_feed(path).problems)
    pretty = [json.dumps(json.loads(line), indent=0).replace("\n", " ") for line in lines]
    _write(path, pretty)
    assert any("canonical form" in p for p in verify_feed(path).problems)
    _write(path, [])
    assert not verify_feed(path).ok


def test_appending_to_a_tampered_log_is_refused(tmp_path: Path) -> None:
    path = _two_signals(tmp_path)
    lines = _lines(path)
    lines[1] = lines[1].replace("Momentum", "Reversal")
    _write(path, lines)
    with pytest.raises(FeedError, match="refusing to append"):
        add_signal(path, "s3", "AAA", 0.3, 2, "2026-02-01T09:00:00+07:00")
    assert len(_lines(path)) == 4


def test_close_rules(tmp_path: Path) -> None:
    path = new_feed(tmp_path)
    add_signal(path, "s1", "AAA", 1.0, 5, T0)
    with pytest.raises(FeedError, match="not in the feed"):
        close_signal(path, signal_id="nope", price=100, at="2026-01-08T09:00:00+07:00")
    with pytest.raises(FeedError, match="not after the signal"):
        close_signal(path, signal_id="s1", price=100, at=T0)
    with pytest.raises(FeedError, match="not after the signal"):
        close_signal(path, signal_id="s1", price=100, at="2026-01-05T08:59:59+07:00")
    with pytest.raises(FeedError, match="positive"):
        close_signal(path, signal_id="s1", price=0, at="2026-01-08T09:00:00+07:00")
    close_signal(path, signal_id="s1", price=101, at="2026-01-05T09:00:01+07:00")
    with pytest.raises(FeedError, match="already closed"):
        close_signal(path, signal_id="s1", price=101, at="2026-01-09T09:00:00+07:00")
    assert verify_feed(path).ok and verify_feed(path).open_signals == ()


def test_verify_rejects_a_forged_close_of_an_unknown_or_closed_signal(tmp_path: Path) -> None:
    import hashlib

    path = _two_signals(tmp_path)
    lines = _lines(path)
    last = json.loads(lines[-1])
    forged = {k: v for k, v in last.items() if k != "sha256"}
    forged.update(seq=4, prev_sha256=last["sha256"], at="2026-01-20T09:00:00+07:00")
    forged["sha256"] = hashlib.sha256(canonical(forged).encode()).hexdigest()
    _write(path, [*lines, canonical(forged)])
    assert any("not an open signal" in p for p in verify_feed(path).problems)


def test_publish_rules_and_refusals(tmp_path: Path) -> None:
    path = new_feed(tmp_path)
    add_signal(path, "s1", "AAA", 1.0, 5, T0)
    bad = [
        ({"sid": "s1"}, "already exists"),
        ({"sid": "s 2"}, "signal_id"),
        ({"instrument": "A A"}, "instrument"),
        ({"exposure": 1.5}, "exposure"),
        ({"exposure": float("nan")}, "exposure"),
        ({"exposure": True}, "exposure"),
        ({"horizon": 0}, "horizon_days"),
        ({"at": "2026-01-05T08:00:00+07:00"}, "before the last entry"),
        ({"at": "2026-01-07T09:00:00"}, "UTC offset"),
        ({"at": "yesterday"}, "ISO 8601"),
        ({"rationale": "You should buy this stock now"}, "advisory"),
        ({"rationale": "Nên mua ngay vì sắp tăng"}, "advisory"),
        ({"rationale": "Guaranteed profit"}, "advisory"),
        ({"rationale": "  "}, "rationale"),
        ({"card": replace(make_card(), claim="edited after sealing")}, "hash check"),
        ({"card": make_card(verdict="refused")}, "refused"),
    ]
    for override, message in bad:
        kw = {
            "sid": "s9", "instrument": "BBB", "exposure": 0.5, "horizon": 3,
            "at": "2026-01-07T09:00:00+07:00", "rationale": "Mean reversion in the spread.",
            "card": make_card(),
        }  # fmt: skip
        kw.update(override)
        with pytest.raises(FeedError, match=message):
            publish_signal(
                path, signal_id=kw["sid"], instrument=kw["instrument"], exposure=kw["exposure"],
                horizon_days=kw["horizon"], rationale=kw["rationale"], card=kw["card"], at=kw["at"],
            )  # fmt: skip
    assert len(_lines(path)) == 2


def test_feed_description_is_checked_and_init_never_overwrites(tmp_path: Path) -> None:
    from vietquant.feed import init_feed

    with pytest.raises(FeedError, match="advisory"):
        init_feed(tmp_path / "a.jsonl", name="a", description="Strong buy picks", at=T0)
    path = new_feed(tmp_path)
    with pytest.raises(FeedError, match="never overwritten"):
        init_feed(path, name="demo", at=T0)
    with pytest.raises(FeedError, match="name"):
        init_feed(tmp_path / "b.jsonl", name="bad name", at=T0)
    assert (
        json.loads(_lines(path)[0])["disclaimer"] == "Historical statistics, not investment advice."
    )


def test_injected_clock_stamps_entries(tmp_path: Path) -> None:
    path = new_feed(tmp_path)
    ticks = iter(
        [datetime(2026, 1, 5, 2, 0, 0, 999, tzinfo=UTC), datetime(2026, 1, 6, 2, 0, tzinfo=UTC)]
    )
    publish_signal(
        path, signal_id="c1", instrument="AAA", exposure=0.3, horizon_days=2,
        rationale="Trend filter positive.", card=make_card(), clock=lambda: next(ticks),
    )  # fmt: skip
    close_signal(path, signal_id="c1", price=101.5, clock=lambda: next(ticks))
    entries = read_entries(path)
    assert entries[1]["at"] == "2026-01-05T02:00:00+00:00"
    assert entries[2]["at"] == "2026-01-06T02:00:00+00:00"
    assert verify_feed(path).ok


def test_expect_head_must_be_in_the_chain(tmp_path: Path) -> None:
    path = new_feed(tmp_path)
    first = read_entries(path)[0]["sha256"]
    add_signal(path, "s1", "AAA", 1.0, 5, T0)
    grown = verify_feed(path, expect_head=first)
    assert grown.ok and "grew" in grown.notes[0]
    wrong = verify_feed(path, expect_head="f" * 64)
    assert not wrong.ok and "not in the chain" in wrong.problems[0]
    with pytest.raises(FeedError, match="64-character"):
        verify_feed(path, expect_head="abc")
    head = verify_feed(path).head
    assert "equals" in verify_feed(path, expect_head=head).notes[0]


def test_missing_log_names_the_path(tmp_path: Path) -> None:
    with pytest.raises(FeedError, match="cannot read"):
        verify_feed(tmp_path / "none.jsonl")
    with pytest.raises(FeedError, match="feed init"):
        add_signal(tmp_path / "none.jsonl", "s", "AAA", 1, 1, T0)


# ------------------------------------------------------------------ signature (needs ssh-keygen)

needs_ssh = pytest.mark.skipif(
    shutil.which("ssh-keygen") is None, reason="ssh-keygen not installed"
)


def _keys(tmp_path: Path) -> tuple[Path, Path]:
    key = tmp_path / "id_ed25519"
    subprocess.run(
        ["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-C", "feed@test", "-f", str(key)],
        check=True, capture_output=True,
    )  # fmt: skip
    allowed = tmp_path / "allowed_signers"
    pub = key.with_suffix(".pub").read_text().split()
    allowed.write_text(f"publisher {pub[0]} {pub[1]}\n", encoding="utf-8")
    return key, allowed


@needs_ssh
def test_signature_verifies_survives_growth_and_detects_tampering(tmp_path: Path) -> None:
    key, allowed = _keys(tmp_path)
    path = _two_signals(tmp_path)
    sig = sign_head(path, key)
    assert sig.name == "feed.jsonl.head.json"
    status, detail = verify_signature(path, allowed, "publisher")
    assert status == "valid" and "publisher" in detail
    assert verify_signature(path, allowed, "someone-else")[0] == "invalid"
    add_signal(path, "s3", "AAA", 0.3, 2, "2026-02-01T09:00:00+07:00")
    assert verify_signature(path, allowed, "publisher")[0] == "valid"
    record = json.loads(sig.read_text())
    record["head_sha256"] = "0" * 64
    sig.write_text(json.dumps(record), encoding="utf-8")
    assert verify_signature(path, allowed, "publisher")[0] == "invalid"
    other_key = tmp_path / "other"
    subprocess.run(
        ["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-f", str(other_key)], check=True
    )
    sign_head(path, other_key)
    assert verify_signature(path, allowed, "publisher")[0] == "invalid"


@needs_ssh
def test_signed_head_no_longer_matches_a_rewritten_log(tmp_path: Path) -> None:
    key, allowed = _keys(tmp_path)
    path = _two_signals(tmp_path)
    sign_head(path, key)
    lines = _lines(path)
    lines[1] = lines[1].replace("Momentum", "Reversal")
    _write(path, lines)
    # the signature covers the head hash; the chain check is what exposes the edit
    assert not verify_feed(path).ok
    with pytest.raises(FeedError, match="refusing to sign"):
        sign_head(path, key)


def test_signature_is_skipped_cleanly_without_ssh_keygen(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = _two_signals(tmp_path)
    assert verify_signature(path, tmp_path / "a", "p") == ("skipped", "no signature file")
    Path(f"{path}.head.json").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(shutil, "which", lambda name: None)
    status, detail = verify_signature(path, tmp_path / "a", "p")
    assert status == "skipped" and "not installed" in detail
    with pytest.raises(FeedError, match="ssh-keygen was not found"):
        sign_head(path, tmp_path / "k")
