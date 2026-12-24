"""``vietquant hft study``: tapes in, table and Research Card out."""

from __future__ import annotations

import argparse
import json
import random
from decimal import Decimal
from pathlib import Path

import pytest

from vietquant.card import load_card, verify_card
from vietquant.cli import hft_study
from vietquant.cli.hft_study import (
    add_study_parser,
    parse_horizons,
    parse_signals,
    run_study,
    tape_fingerprint,
)
from vietquant.core.domain import Side
from vietquant.hft import fees
from vietquant.hft.alpha import planted_events
from vietquant.hft.data import save_csv
from vietquant.runtime import events as rt
from vietquant.runtime.recorder import JsonlSink

FAST = ["--duration-s", "300", "--horizons", "100ms,1s", "--signal", "queue_imbalance,ofi,hawkes"]


def _parse(*argv: str) -> argparse.Namespace:
    root = argparse.ArgumentParser(prog="vietquant hft")
    add_study_parser(root.add_subparsers(dest="hft_command", required=True))
    return root.parse_args(["study", *argv])


def _run(*argv: str) -> int:
    return run_study(_parse(*argv))


@pytest.fixture(scope="module")
def planted_csv(tmp_path_factory: pytest.TempPathFactory) -> Path:
    asset, events = planted_events(seed=7, duration_s=300, strength=0.4)
    path = tmp_path_factory.mktemp("tape") / "planted.csv"
    save_csv(events, path, asset)
    return path


def test_horizons_and_signals_are_parsed_with_clear_errors() -> None:
    assert parse_horizons("100ms, 1s,2.5s,30000") == [100, 1000, 2500, 30000]
    for bad in ("", "0s", "-1s", "1.5ms", "abc"):
        with pytest.raises(ValueError):
            parse_horizons(bad)
    assert parse_signals(None)[0] == "ofi" and len(parse_signals(["all"])) == 7
    assert parse_signals(["ofi,queue_imbalance", "ofi"]) == ("ofi", "queue_imbalance")
    with pytest.raises(ValueError, match="unknown signal 'obi'"):
        parse_signals(["obi"])


def test_a_planted_tape_is_supported_and_writes_a_verifiable_card(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    card_path, json_path = tmp_path / "card.json", tmp_path / "study.json"
    code = _run(
        "--synthetic", "planted", "--seed", "7", *FAST,
        "--taker-fee-bps", "2", "--card", str(card_path), "--json", str(json_path),
    )  # fmt: skip
    out = capsys.readouterr().out
    assert code == 0
    assert "verdict: supported" in out and "look-ahead audit: pass" in out
    assert "queue_imbalance" in out and "markout of tape trades (taker view)" in out
    card = load_card(card_path)
    assert verify_card(card) == []
    assert card.kind == "study" and card.verdict == "supported" and card.lang == "en"
    ev = card.evidence
    assert ev["lookahead_audit"] == "pass" and ev["trials"] == {"n": 6, "budget": 6}
    assert "Bonferroni" in ev["rejection_rule"] and "0.05 / 6" in ev["rejection_rule"]
    assert card.provenance["data"]["source"] == "synthetic(planted, seed=7)"
    assert card.provenance["command"].startswith("vietquant hft study --synthetic planted")
    assert "queue_imbalance" in card.claim and len(card.claim) <= 600
    cells = {(c["signal"], c["horizon_ms"]): c for c in ev["cells"]}
    assert cells[("queue_imbalance", 1000)]["p"] < 0.05 / 6 and len(cells) == 6
    assert {m.key for m in card.headline} == {"best_ic", "best_t", "best_p", "best_net"}
    assert any("synthetic" in text for text in card.limits)
    assert [s["url"] for s in card.sources][0].endswith("jjfinec/nbt003")
    payload = json.loads(json_path.read_text())
    assert payload["study"]["verdict"] == "supported" and payload["audit"] == []
    assert payload["card_id"] == card.id and payload["fill_markouts"] is None


def test_a_tape_with_no_predictor_is_rejected(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    card_path = tmp_path / "null.json"
    assert _run("--synthetic", "null", "--seed", "1", *FAST, "--card", str(card_path)) == 0
    assert "verdict: not_supported" in capsys.readouterr().out
    card = load_card(card_path)
    assert card.verdict == "not_supported" and verify_card(card) == []
    assert "no signal passed" in card.claim
    assert any("taker fee" in text for text in card.limits)  # none given: the card says so


def test_the_same_command_gives_the_same_card(tmp_path: Path) -> None:
    ids = []
    for name in ("a.json", "b.json"):
        assert (
            _run("--synthetic", "null", "--seed", "3", *FAST, "--card", str(tmp_path / name)) == 0
        )
        card = load_card(tmp_path / name)
        ids.append((card.result_sha256, card.provenance["data"]["fingerprint"]))
    assert ids[0] == ids[1]


def test_a_csv_tape_gives_the_same_answer_as_the_tape_it_was_saved_from(
    planted_csv: Path, tmp_path: Path
) -> None:
    from_csv, from_gen = tmp_path / "csv.json", tmp_path / "gen.json"
    args = ["--horizons", "100ms,1s", "--signal", "queue_imbalance,ofi,hawkes"]
    assert _run(str(planted_csv), "--tick-size", "0.01", *args, "--card", str(from_csv)) == 0
    assert (
        _run("--synthetic", "planted", "--seed", "7", "--duration-s", "300", *args,
             "--card", str(from_gen)) == 0
    )  # fmt: skip
    a, b = load_card(from_csv), load_card(from_gen)
    assert a.provenance["data"]["fingerprint"] == b.provenance["data"]["fingerprint"]
    assert a.evidence["cells"] == b.evidence["cells"] and a.verdict == b.verdict == "supported"
    assert a.provenance["data"]["source"] == "csv:planted.csv"


def test_a_recorder_directory_is_read_with_its_instrument(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    rng = random.Random(4)
    inst, other = "BINANCE_USDM:BTCUSDT", "HYPERLIQUID:BTC"
    sink = JsonlSink(tmp_path / "rec")
    bid = Decimal("20000.0")
    for k in range(1, 401):  # 40 s of 100 ms quotes with a trade now and then
        ts = k * 100_000_000
        bid += Decimal("0.1") * rng.choice((-1, 0, 0, 1))
        for name, shift in ((inst, 0), (other, 5)):
            sink.write(
                rt.QuoteTick(
                    ts_event=ts - 2_000_000,
                    ts_init=ts,
                    instrument=name,
                    bid=bid + shift,
                    bid_size=Decimal(rng.randint(1, 9)),
                    ask=bid + shift + Decimal("0.2"),
                    ask_size=Decimal(rng.randint(1, 9)),
                )  # fmt: skip
            )
        if k % 3 == 0:
            sink.write(
                rt.TradeTick(
                    ts_event=ts - 1_000_000,
                    ts_init=ts + 1,
                    instrument=inst,
                    price=bid + Decimal("0.2"),
                    size=Decimal(1),
                    aggressor=Side.BUY,
                )  # fmt: skip
            )
    sink.close()
    code = _run(
        str(tmp_path / "rec"), "--instrument", inst, "--tick-size", "0.1", "--lot-size", "1",
        "--signal", "queue_imbalance", "--horizons", "100ms", "--folds", "3", "--fit-s", "5",
        "--no-audit",
    )  # fmt: skip
    out = capsys.readouterr().out
    assert code == 0 and out.startswith("tape jsonl:rec: ")
    assert "queue_imbalance" in out and "verdict:" in out and "look-ahead audit" not in out


def test_a_lake_needs_an_instrument_and_is_read_through_the_lake_loader(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    lake_root = tmp_path / "lake"
    lake_root.mkdir()
    assert _run(str(lake_root), "--tick-size", "0.1") == 2
    assert "--instrument" in capsys.readouterr().err
    seen: dict[str, object] = {}
    asset, tape = planted_events(seed=7, duration_s=60, strength=0.4)

    def fake_load_lake(lake: object, instrument: str, asset_: object, **_: object) -> list:
        seen.update(root=getattr(lake, "root", None), instrument=instrument, asset=asset_)
        return tape

    monkeypatch.setattr("vietquant.hft.data.load_lake", fake_load_lake)
    code = _run(
        str(lake_root), "--instrument", "BINANCE_USDM:BTCUSDT", "--tick-size", "0.01",
        "--signal", "queue_imbalance", "--horizons", "100ms", "--folds", "3", "--no-audit",
    )  # fmt: skip
    assert code == 0 and seen["root"] == lake_root and seen["instrument"] == "BINANCE_USDM:BTCUSDT"
    assert seen["asset"].tick_size == Decimal("0.01")
    assert "tape lake:BINANCE_USDM:BTCUSDT" in capsys.readouterr().out


def test_the_taker_fee_comes_from_the_flag_or_the_venue_schedule(
    planted_csv: Path, tmp_path: Path
) -> None:
    base = ["--synthetic", "null", "--duration-s", "120", "--signal", "queue_imbalance"]
    base += ["--horizons", "100ms", "--folds", "3", "--no-audit"]
    ns = _parse(*base, "--venue", "binance-usdm")
    expected = float(fees.fee_tier("binance-usdm").taker_bps)
    bps, where = hft_study._taker_fee(ns)
    assert bps == expected and "fees" in where
    assert (
        hft_study._taker_fee(_parse(*base, "--venue", "binance-usdm", "--taker-fee-bps", "1.5"))[0]
        == 1.5
    )
    assert hft_study._taker_fee(_parse(*base))[0] == 0.0
    card_path = tmp_path / "fee.json"
    assert _run(*base, "--venue", "binance-usdm", "--card", str(card_path)) == 0
    card = load_card(card_path)
    metrics = {m.key: m for m in card.metrics}
    assert metrics["taker_fee"].value == expected
    assert not any("No taker fee" in text for text in card.limits)


def test_fills_are_scored_by_markout(
    planted_csv: Path, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    inst = "BINANCE_USDM:BTCUSDT"
    sink = JsonlSink(tmp_path / "fills")
    for k in range(40):
        sink.write(
            rt.FillEvent(
                ts_event=(20 + k) * 1_000_000_000,
                ts_init=(20 + k) * 1_000_000_000 + 5,
                client_order_id=f"c{k}",
                instrument=inst,
                side=Side.BUY if k % 2 else Side.SELL,
                price=Decimal("100.00"),
                quantity=Decimal(1 + k % 3),
                fee=Decimal("0.002"),
                liquidity="maker" if k % 4 else "taker",
            )  # fmt: skip
        )
    sink.close()
    out_json = tmp_path / "out.json"
    code = _run(
        str(planted_csv), "--tick-size", "0.01", "--instrument", inst, "--signal", "ofi",
        "--horizons", "100ms,1s", "--folds", "3", "--no-audit", "--fills", str(tmp_path / "fills"),
        "--json", str(out_json),
    )  # fmt: skip
    out = capsys.readouterr().out
    assert code == 0 and "markout of recorded fills: 40 executions" in out
    assert "liquidity:maker" in out and "liquidity:taker" in out
    payload = json.loads(out_json.read_text())
    groups = {g["label"]: g for g in payload["fill_markouts"]["by_liquidity"]}
    assert groups["maker"]["n_total"] == 30 and groups["taker"]["n_total"] == 10
    maker_sizes = [1 + k % 3 for k in range(40) if k % 4]
    assert groups["maker"]["fee_bps"] == pytest.approx(
        sum(0.002 / (100 * q) * 1e4 for q in maker_sizes) / len(maker_sizes)
    )


def test_fills_of_a_vn30_future_are_priced_with_its_contract_multiplier(
    planted_csv: Path, tmp_path: Path
) -> None:
    """39,000 VND on one contract at 1,300 points (130,000,000 VND) is 3 bp."""
    inst = "HNXDS:VN30F1M"
    sink = JsonlSink(tmp_path / "fills")
    sink.write(
        rt.FillEvent(
            ts_event=20_000_000_000,
            ts_init=20_000_000_000,
            client_order_id="c",
            instrument=inst,
            side=Side.BUY,
            price=Decimal("1300.0"),
            quantity=Decimal(1),
            fee=Decimal(39_000),
            liquidity="taker",
        )
    )
    sink.close()
    out = tmp_path / "out.json"
    code = _run(
        str(planted_csv), "--tick-size", "0.01", "--signal", "ofi", "--horizons", "100ms",
        "--folds", "3", "--no-audit", "--fills", str(tmp_path / "fills"), "--json", str(out),
    )  # fmt: skip
    assert code == 0
    (group,) = json.loads(out.read_text())["fill_markouts"]["by_liquidity"]
    assert group["fee_bps"] == pytest.approx(3.0)


def test_bad_input_exits_2_with_a_short_message(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    cases = [
        (["--synthetic", "null", "--signal", "obi"], "unknown signal"),
        (["--synthetic", "null", "--horizons", "0s"], "horizon"),
        ([], "TAPE"),
        ([str(tmp_path / "missing.csv"), "--tick-size", "0.01"], "does not exist"),
        (["--synthetic", "null", "--duration-s", "20", "--horizons", "150ms"], "multiple"),
        (["--synthetic", "null", "--venue", "ftx"], "unknown venue"),
    ]
    empty = tmp_path / "empty.csv"
    empty.write_text("kind,exch_ts,local_ts,side,price,qty,order_id\n")
    cases.append(([str(empty), "--tick-size", "0.01"], "no events"))
    no_tick = tmp_path / "t.csv"
    no_tick.write_text(empty.read_text())
    cases.append(([str(no_tick)], "--tick-size"))
    for argv, message in cases:
        assert _run(*argv) == 2, argv
        assert message in capsys.readouterr().err, argv


def test_the_fingerprint_depends_on_every_event_field() -> None:
    _, tape = planted_events(seed=1, duration_s=5)
    base = tape_fingerprint(tape)
    assert base == tape_fingerprint(list(tape))
    assert base != tape_fingerprint([*tape[:-1], tape[-1]._replace(qty=tape[-1].qty + 1)])
    assert base != tape_fingerprint(tape[:-1])


def test_building_the_parser_does_not_import_the_hft_engine() -> None:
    import subprocess
    import sys

    code = (
        "import argparse, sys\n"
        "from vietquant.cli.hft_study import add_study_parser\n"
        "p = argparse.ArgumentParser()\n"
        "add_study_parser(p.add_subparsers())\n"
        "sys.exit(any(m.startswith('vietquant.hft') for m in sys.modules))\n"
    )
    assert subprocess.run([sys.executable, "-c", code], check=False).returncode == 0


def test_the_parser_lists_every_signal() -> None:
    from vietquant.hft.alpha import REF_SIGNALS, SIGNALS

    assert hft_study._SIGNAL_NAMES == SIGNALS
    assert hft_study._REF_SIGNAL_NAMES == REF_SIGNALS
