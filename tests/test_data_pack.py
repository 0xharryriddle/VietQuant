"""Data packs: build, verify, tamper detection, export policy and loading as MarketData."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import pytest

from vietquant.cli.main import main
from vietquant.data.io import read_bars
from vietquant.data.pack import (
    PackError,
    build_pack,
    export_pack,
    export_refusals,
    load_pack,
    pack_provenance,
    pack_sha256,
    read_pack,
    verify_pack,
    write_pack,
)
from vietquant.studio.panel import demo_dataset

EXAMPLES = Path(__file__).resolve().parents[1] / "examples" / "data"


def example_pack(tmp_path: Path, *, redistribution: str = "allowed") -> tuple[Path, Path]:
    """The repo's synthetic example bars as a pack inside ``tmp_path/data``."""
    root = tmp_path / "data"
    root.mkdir(parents=True)
    shutil.copy(EXAMPLES / "bars_clean.csv", root / "bars_clean.csv")
    pack = build_pack(
        "examples-clean",
        [root / "bars_clean.csv"],
        licence="Synthetic data generated for VietQuant; no third-party rights",
        redistribution=redistribution,
    )
    return write_pack(pack, root), root


def test_build_describes_the_file(tmp_path: Path) -> None:
    manifest, _ = example_pack(tmp_path)
    pack = read_pack(manifest)
    (f,) = pack.files
    assert f.path == "bars_clean.csv" and f.role == "bars" and f.format == "csv"
    assert f.rows == 30 and f.symbols == ("AAA", "BBB")
    assert f.period == ("2024-01-02T21:00:00+00:00", "2024-01-22T21:00:00+00:00")
    assert f.columns[:2] == ("symbol", "timestamp")
    assert len(f.sha256) == 64 and f.bytes == (EXAMPLES / "bars_clean.csv").stat().st_size
    assert f.redistribution == "allowed" and "Synthetic" in f.licence
    assert any("bar-close" in n for n in pack.point_in_time)


def test_build_is_byte_identical_and_hash_ignores_volatile_fields(tmp_path: Path) -> None:
    a, _ = example_pack(tmp_path / "a")
    b, _ = example_pack(tmp_path / "b")  # other machine, other paths, same bytes
    pa, pb = read_pack(a), read_pack(b)
    assert pa.sha256 == pb.sha256 == pack_sha256(a)
    assert pa.created_from != pb.created_from  # local paths differ, hash does not cover them
    again = tmp_path / "again"
    write_pack(pa, again)
    assert (again / "pack.json").read_bytes() == a.read_bytes()
    assert json.loads(a.read_text())["pack_sha256"] == pa.sha256


def test_hash_covers_licence_and_content(tmp_path: Path) -> None:
    a, root = example_pack(tmp_path / "a")
    other = build_pack(
        "examples-clean", [root / "bars_clean.csv"], licence="Synthetic", redistribution="allowed"
    )
    assert other.sha256 != read_pack(a).sha256
    renamed = build_pack(
        "other-name",
        [root / "bars_clean.csv"],
        licence="Synthetic data generated for VietQuant; no third-party rights",
        redistribution="allowed",
    )
    assert renamed.sha256 != read_pack(a).sha256


def test_verify_detects_tampering_and_missing_files(tmp_path: Path) -> None:
    manifest, root = example_pack(tmp_path)
    assert verify_pack(manifest).ok
    data = root / "bars_clean.csv"
    original = data.read_bytes()
    data.write_bytes(original.replace(b"49.61", b"49.62", 1))
    report = verify_pack(manifest)
    assert not report.ok and report.checks[0].status == "mismatch"
    assert "differs from the pack's" in report.describe()[0]
    data.write_bytes(original)
    assert verify_pack(manifest).ok
    data.unlink()
    missing = verify_pack(manifest)
    assert not missing.ok and missing.checks[0].status == "missing"
    assert verify_pack(manifest, allow_missing=True).ok


def test_verify_uses_an_explicit_root(tmp_path: Path) -> None:
    manifest, root = example_pack(tmp_path)
    elsewhere = tmp_path / "copy"
    shutil.copytree(root, elsewhere)
    (elsewhere / "pack.json").unlink()
    assert verify_pack(manifest, root=elsewhere).ok


def test_edited_manifest_is_rejected(tmp_path: Path) -> None:
    manifest, _ = example_pack(tmp_path)
    doc = json.loads(manifest.read_text())
    doc["files"][0]["rows"] = 31
    manifest.write_text(json.dumps(doc))
    with pytest.raises(PackError, match="pack_sha256 does not match"):
        read_pack(manifest)
    doc["files"][0]["rows"] = 30
    doc["files"][0]["redistribution"] = "everything"
    manifest.write_text(json.dumps(doc))
    with pytest.raises(PackError, match="redistribution"):
        read_pack(manifest)


@pytest.mark.parametrize("bad", ["../secret.csv", "/etc/passwd", "a\\b.csv", "a/../b.csv"])
def test_manifest_paths_cannot_escape_the_root(tmp_path: Path, bad: str) -> None:
    manifest, _ = example_pack(tmp_path)
    doc = json.loads(manifest.read_text())
    doc["files"][0]["path"] = bad
    manifest.write_text(json.dumps(doc))
    with pytest.raises(PackError, match="path"):
        read_pack(manifest)


def test_export_refuses_files_that_are_not_allowed(tmp_path: Path) -> None:
    manifest, root = example_pack(tmp_path, redistribution="check terms")
    dest = tmp_path / "out"
    with pytest.raises(PackError, match=r"export refused.*bars_clean\.csv.*check terms"):
        export_pack(manifest, dest)
    assert not dest.exists()
    not_allowed = build_pack(
        "x", [root / "bars_clean.csv"], licence="vendor", redistribution="not allowed"
    )
    write_pack(not_allowed, tmp_path / "m2")
    with pytest.raises(PackError, match="not allowed"):
        export_pack(tmp_path / "m2" / "pack.json", dest, root=root)


def test_export_copies_allowed_files_and_the_copy_verifies(tmp_path: Path) -> None:
    manifest, _ = example_pack(tmp_path)
    dest = tmp_path / "out"
    assert export_pack(manifest, dest) == ["bars_clean.csv"]
    assert (dest / "bars_clean.csv").read_bytes() == (EXAMPLES / "bars_clean.csv").read_bytes()
    assert verify_pack(dest / "pack.json").ok
    assert pack_sha256(dest / "pack.json") == pack_sha256(manifest)
    with pytest.raises(PackError, match="never overwrites"):
        export_pack(manifest, dest)


def test_export_skip_restricted_keeps_the_manifest_whole(tmp_path: Path) -> None:
    root = tmp_path / "data"
    root.mkdir()
    shutil.copy(EXAMPLES / "bars_clean.csv", root / "open.csv")
    shutil.copy(EXAMPLES / "bars_clean.csv", root / "vendor.csv")
    (root / "vendor.csv").write_text(
        (root / "vendor.csv").read_text().replace("AAA", "ZZZ"), encoding="utf-8"
    )
    pack = build_pack(
        "mixed",
        [root],
        licence="synthetic",
        redistribution="allowed",
        overrides={"vendor.csv": {"redistribution": "not allowed", "licence": "vendor terms"}},
    )
    manifest = write_pack(pack, root)
    dest = tmp_path / "out"
    with pytest.raises(PackError, match=r"vendor\.csv \(not allowed; licence: vendor terms\)"):
        export_pack(manifest, dest)
    assert export_pack(manifest, dest, skip_restricted=True) == ["open.csv"]
    assert not (dest / "vendor.csv").exists()
    report = verify_pack(dest / "pack.json")
    assert not report.ok
    assert any("not redistributable" in line for line in report.describe())
    assert verify_pack(dest / "pack.json", allow_missing=True).ok


def test_load_pack_round_trip(tmp_path: Path) -> None:
    manifest, root = example_pack(tmp_path)
    original = read_bars(root / "bars_clean.csv")
    loaded = load_pack(manifest)
    assert loaded.symbols == original.symbols and loaded.timeline == original.timeline
    for symbol in original.symbols:
        for field in ("open", "high", "low", "close", "volume"):
            assert loaded.series(symbol, field) == original.series(symbol, field)
    assert pack_provenance(manifest) == {
        "pack": read_pack(manifest).sha256,
        "pack_name": "examples-clean",
    }


def test_load_pack_refuses_data_that_no_longer_matches(tmp_path: Path) -> None:
    manifest, root = example_pack(tmp_path)
    (root / "bars_clean.csv").write_text(
        (root / "bars_clean.csv").read_text().replace("49.61", "49.62", 1), encoding="utf-8"
    )
    with pytest.raises(PackError, match="does not verify.*bars_clean.csv"):
        load_pack(manifest)


def test_panel_directory_pack_loads_stocks_and_indices(tmp_path: Path) -> None:
    dataset = demo_dataset(seed=3, symbols=4, days=30)
    panel_dir = dataset.save(tmp_path / "panel")
    pack = build_pack(
        "vn-demo",
        [panel_dir],
        licence="Synthetic VN-like data generated by VietQuant",
        redistribution="allowed",
    )
    assert {f.path: f.role for f in pack.files} == {"panel.csv": "panel", "indices.csv": "indices"}
    assert {f.rows for f in pack.files if f.role == "panel"} == {len(dataset.panel)}
    manifest = write_pack(pack, panel_dir)
    data = load_pack(manifest)
    assert set(dataset.symbols()) <= set(data.symbols)
    assert "VNINDEX" in data.symbols
    last = data.rows(dataset.symbols()[0])[-1]
    assert last.ts_ns % 86_400_000_000_000 == 8 * 3_600_000_000_000  # 15:00 Vietnam time
    # the saved manifest.json holds a fetch time, so it is not part of the pack
    assert "manifest.json" not in {f.path for f in pack.files}


def test_catalog_source_supplies_licence_and_guards_redistribution(tmp_path: Path) -> None:
    root = tmp_path / "d"
    root.mkdir()
    shutil.copy(EXAMPLES / "bars_clean.csv", root / "b.csv")
    pack = build_pack("p", [root / "b.csv"], source="macro:bls")
    (f,) = pack.files
    assert f.redistribution == "allowed" and f.source == "macro:bls"
    assert "bls.gov" in f.licence
    vendor = build_pack("p", [root / "b.csv"], source="adapter:ssi")
    assert vendor.files[0].redistribution == "check terms"
    with pytest.raises(PackError, match="catalog says 'check terms'"):
        build_pack("p", [root / "b.csv"], source="adapter:ssi", redistribution="allowed")
    asserted = build_pack(
        "p",
        [root / "b.csv"],
        source="adapter:ssi",
        redistribution="allowed",
        licence="Written permission from SSI dated 2026-01-01",
    )
    assert asserted.files[0].redistribution == "allowed"
    with pytest.raises(PackError, match="no catalog entry"):
        build_pack("p", [root / "b.csv"], source="nope")


def test_build_rejects_bad_inputs(tmp_path: Path) -> None:
    root = tmp_path / "d"
    root.mkdir()
    (root / "notes.txt").write_text("x")
    with pytest.raises(PackError, match="only .csv"):
        build_pack("p", [root / "notes.txt"])
    with pytest.raises(PackError, match="no such file"):
        build_pack("p", [root / "missing.csv"])
    with pytest.raises(PackError, match="no .csv or .parquet"):
        build_pack("p", [root])
    (root / "bad.csv").write_text("symbol,timestamp\nA,not-a-time\n")
    with pytest.raises(PackError, match=r"bad\.csv: line 2, column 'timestamp'"):
        build_pack("p", [root / "bad.csv"])
    (root / "mixed.csv").write_text(
        "symbol,timestamp\nA,2024-01-01T00:00:00+00:00\nA,2024-01-02T00:00:00\n"
    )
    with pytest.raises(PackError, match="mixes timestamps"):
        build_pack("p", [root / "mixed.csv"])
    with pytest.raises(PackError, match="redistribution"):
        build_pack("p", [EXAMPLES / "bars_clean.csv"], redistribution="yes")
    with pytest.raises(PackError, match="not a packed file"):
        build_pack(
            "p",
            [EXAMPLES / "bars_clean.csv"],
            overrides={"other.csv": {"redistribution": "allowed"}},
        )
    with pytest.raises(PackError, match="outside the pack root"):
        build_pack("p", [EXAMPLES / "bars_clean.csv"], root=root)


def test_table_files_are_described_but_not_loadable(tmp_path: Path) -> None:
    root = tmp_path / "d"
    root.mkdir()
    (root / "macro.csv").write_text("date,value\n2024-01-01,1\n2024-02-01,2\n")
    pack = build_pack("m", [root / "macro.csv"])
    (f,) = pack.files
    assert f.role == "table" and f.rows == 2 and f.period == ("2024-01-01", "2024-02-01")
    manifest = write_pack(pack, root)
    with pytest.raises(PackError, match="role 'table' is not bars"):
        load_pack(manifest)


def test_cli_pack_round_trip(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    root = tmp_path / "d"
    root.mkdir()
    shutil.copy(EXAMPLES / "bars_clean.csv", root / "bars_clean.csv")
    manifest = tmp_path / "out" / "pack.json"
    code = main(
        [
            "data", "pack", "build", "demo", str(root / "bars_clean.csv"),
            "--root", str(root), "--out", str(manifest),
            "--licence", "synthetic", "--redistribution", "allowed",
        ]
    )  # fmt: skip
    out = capsys.readouterr().out
    assert code == 0 and "pack_sha256" in out
    doc = json.loads(manifest.read_text())
    assert doc["created_from"][0]["command"].startswith("vietquant data pack build demo ")

    assert main(["data", "pack", "verify", str(manifest), "--root", str(root)]) == 0
    assert "ok: 1 file(s)" in capsys.readouterr().out
    assert main(["data", "pack", "show", str(manifest)]) == 0
    assert "bars_clean.csv" in capsys.readouterr().out
    assert main(["data", "pack", "show", str(manifest), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["pack_sha256"] == doc["pack_sha256"]

    (root / "bars_clean.csv").write_text("tampered\n")
    assert main(["data", "pack", "verify", str(manifest), "--root", str(root)]) == 1
    assert "differs from the pack's" in capsys.readouterr().err
    assert main(["data", "pack", "verify", str(manifest), "--root", str(root), "--json"]) == 1
    assert json.loads(capsys.readouterr().out)["files"][0]["status"] == "mismatch"


def test_cli_export_refusal_and_errors(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    manifest, root = example_pack(tmp_path, redistribution="check terms")
    code = main(["data", "pack", "export", str(manifest), "--out", str(tmp_path / "o")])
    assert code == 2
    assert "export refused" in capsys.readouterr().err
    assert main(["data", "pack", "build", "x", str(tmp_path / "nope.csv")]) == 2
    assert "no such file" in capsys.readouterr().err
    assert main(["data", "pack", "show", str(tmp_path / "missing.json")]) == 2
    code = main(
        [
            "data", "pack", "build", "x", str(root / "bars_clean.csv"),
            "--out", str(tmp_path / "p.json"), "--file-redistribution", "bad",
        ]
    )  # fmt: skip
    assert code == 2 and "PATH=VALUE" in capsys.readouterr().err


def _small_bars():
    from datetime import UTC, datetime
    from decimal import Decimal

    from vietquant.core.domain import Bar, to_ns
    from vietquant.data.bars import MarketData

    return MarketData.from_bars(
        Bar(
            "AAA",
            to_ns(datetime(2024, 1, 2 + i, 8, tzinfo=UTC)),
            Decimal("10"),
            Decimal("11"),
            Decimal("9"),
            Decimal("10.5"),
            Decimal(100),
        )
        for i in range(5)
    )


def test_parquet_bars_pack_needs_the_data_extra_or_works(tmp_path: Path) -> None:
    pytest.importorskip("pyarrow")
    from vietquant.data.io import write_bars

    root = tmp_path / "d"
    root.mkdir()
    write_bars(_small_bars(), root / "b.parquet")
    pack = build_pack("pq", [root / "b.parquet"], licence="synthetic", redistribution="allowed")
    (f,) = pack.files
    assert f.format == "parquet" and f.role == "bars" and f.rows == 5 and f.symbols == ("AAA",)
    assert f.period == ("2024-01-02T08:00:00+00:00", "2024-01-06T08:00:00+00:00")
    assert len(load_pack(write_pack(pack, root)).timeline) == 5


def test_parquet_without_pyarrow_fails_with_the_extra_named(tmp_path: Path) -> None:
    try:
        import pyarrow  # noqa: F401
    except ModuleNotFoundError:
        pass
    else:
        pytest.skip("pyarrow is installed")
    (tmp_path / "b.parquet").write_bytes(b"PAR1")
    with pytest.raises(ModuleNotFoundError, match="vietquant\\[data\\]"):
        build_pack("pq", [tmp_path / "b.parquet"])


# --------------------------------------------------------------------------- rights


def _vendor_and_features(tmp_path: Path) -> Path:
    """A vendor bar file and a feature table computed from it (both synthetic)."""
    root = tmp_path / "d"
    root.mkdir()
    shutil.copy(EXAMPLES / "bars_clean.csv", root / "vendor.csv")
    (root / "features.csv").write_text("date,value\n2024-01-02,1\n2024-01-03,2\n")
    return root


def _features_from_vendor() -> dict[str, list[str]]:
    return {"features.csv": ["vendor.csv"]}


def _legacy(manifest: Path, **changes: str) -> Path:
    """Rewrite ``manifest`` as an old builder would have: schema ``vietquant.pack/1``, no
    ``basis`` or ``derived_from``, ``changes`` applied to every file, hashed by the documented
    rule (SHA-256 of the sorted, compact UTF-8 JSON without ``created_from`` and the hash)."""
    doc = json.loads(manifest.read_text())
    for f in doc["files"]:
        del f["basis"], f["derived_from"]
        f.update(changes)
    body = {k: doc[k] for k in ("name", "description", "files", "point_in_time")}
    body["schema"] = "vietquant.pack/1"
    text = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    manifest.write_text(json.dumps({**body, "created_from": [], "pack_sha256": digest}))
    return manifest


def test_per_file_override_cannot_launder_a_vendors_terms(tmp_path: Path) -> None:
    # 09 D-09: a per-file "allowed" over a vendor feed the catalog does not clear
    root = tmp_path / "d"
    root.mkdir()
    shutil.copy(EXAMPLES / "bars_clean.csv", root / "bars.csv")
    loose = {"bars.csv": {"redistribution": "allowed"}}
    with pytest.raises(PackError, match=r"bars\.csv: the catalog says 'check terms'.*licence"):
        build_pack("p", [root / "bars.csv"], source="adapter:ssi", overrides=loose)
    letter = "Written permission from the vendor, ref 42"
    granted = {"bars.csv": {"redistribution": "allowed", "licence": letter}}
    (f,) = build_pack("p", [root / "bars.csv"], source="adapter:ssi", overrides=granted).files
    assert (f.redistribution, f.basis, f.source, f.licence) == (
        "allowed",
        "asserted",
        "adapter:ssi",
        letter,
    )
    stricter = {"bars.csv": {"redistribution": "not allowed"}}  # tightening needs no proof
    (g,) = build_pack("p", [root / "bars.csv"], source="macro:bls", overrides=stricter).files
    assert (g.redistribution, g.basis) == ("not allowed", "asserted")


def test_allowed_needs_licence_text_and_the_manifest_records_the_basis(tmp_path: Path) -> None:
    root = tmp_path / "d"
    root.mkdir()
    shutil.copy(EXAMPLES / "bars_clean.csv", root / "b.csv")
    with pytest.raises(PackError, match="nothing records its terms.*pass --licence"):
        build_pack("p", [root / "b.csv"], redistribution="allowed")
    (plain,) = build_pack("p", [root / "b.csv"]).files
    assert (plain.redistribution, plain.basis) == ("check terms", "default")
    manifest = write_pack(build_pack("p", [root / "b.csv"], source="macro:bls"), root)
    doc = json.loads(manifest.read_text())
    assert doc["schema"] == "vietquant.pack/2"
    assert (doc["files"][0]["basis"], doc["files"][0]["derived_from"]) == ("catalog", [])
    doc["files"][0]["basis"] = "asserted"  # relabelling who decided is an edit
    manifest.write_text(json.dumps(doc))
    with pytest.raises(PackError, match="pack_sha256 does not match"):
        read_pack(manifest)
    doc["schema"] = "vietquant.pack/9"
    manifest.write_text(json.dumps(doc))
    with pytest.raises(PackError, match="schema must be one of"):
        read_pack(manifest)


def test_derived_output_inherits_the_strictest_terms_of_its_inputs(tmp_path: Path) -> None:
    root = _vendor_and_features(tmp_path)
    pack = build_pack(
        "p",
        [root],
        licence="Synthetic features; the vendor bars are under the vendor's terms",
        redistribution="allowed",
        overrides={"vendor.csv": {"redistribution": "not allowed"}},
        derived_from={"features.csv": ["vendor.csv"]},
    )
    features = {f.path: f for f in pack.files}["features.csv"]
    assert (features.redistribution, features.basis) == ("not allowed", "derived")
    assert features.derived_from == ("vendor.csv",)
    manifest = write_pack(pack, root)
    with pytest.raises(PackError, match=r"features\.csv \(not allowed, derived from vendor\.csv"):
        export_pack(manifest, tmp_path / "out")
    assert not (tmp_path / "out").exists()
    restricted = {"redistribution": "not allowed"}
    bare = {"vendor.csv": restricted, "features.csv": {"redistribution": "allowed"}}
    with pytest.raises(PackError, match=r"features\.csv: derived from vendor\.csv"):
        build_pack(
            "p", [root], source="macro:bls", overrides=bare, derived_from=_features_from_vendor()
        )
    clause = "Vendor licence s.4: aggregates derived from the data may be shared"
    stated = {**bare, "features.csv": {"redistribution": "allowed", "licence": clause}}
    cleared = build_pack(
        "p", [root], source="macro:bls", overrides=stated, derived_from=_features_from_vendor()
    )
    f = {f.path: f for f in cleared.files}["features.csv"]
    assert (f.redistribution, f.basis, f.licence) == ("allowed", "asserted", clause)
    with pytest.raises(PackError, match="not a packed file"):
        build_pack("p", [root], derived_from={"features.csv": ["missing.csv"]})


def test_export_dry_run_reviews_and_writes_nothing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root = _vendor_and_features(tmp_path)
    pack = build_pack(
        "mixed",
        [root],
        licence="synthetic",
        redistribution="allowed",
        overrides={"vendor.csv": {"redistribution": "check terms"}},
    )
    manifest = write_pack(pack, root)
    dest = tmp_path / "out"
    assert export_refusals(read_pack(manifest)) == {"vendor.csv": "check terms; licence: synthetic"}
    assert export_pack(manifest, dest, skip_restricted=True, dry_run=True) == ["features.csv"]
    with pytest.raises(PackError, match="export refused"):
        export_pack(manifest, dest, dry_run=True)
    code = main(
        ["data", "pack", "export", str(manifest), "--out", str(dest), "--skip-restricted",
         "--dry-run"]
    )  # fmt: skip
    out = capsys.readouterr().out
    assert code == 0 and "leave out vendor.csv: check terms" in out
    assert "copy features.csv" in out and "nothing was written" in out
    assert not dest.exists()


def test_legacy_manifests_verify_unchanged_but_unknown_rights_stay_home(tmp_path: Path) -> None:
    root = tmp_path / "d"
    root.mkdir()
    shutil.copy(EXAMPLES / "bars_clean.csv", root / "b.csv")
    synthetic = build_pack("p", [root / "b.csv"], licence="Synthetic", redistribution="allowed")
    old = _legacy(write_pack(synthetic, tmp_path / "m1"))
    assert read_pack(old).schema == "vietquant.pack/1"
    assert pack_sha256(old) == json.loads(old.read_text())["pack_sha256"]
    assert verify_pack(old, root=root).ok
    assert export_pack(old, tmp_path / "o1", root=root) == ["b.csv"]
    assert json.loads((tmp_path / "o1" / "pack.json").read_text())["schema"] == "vietquant.pack/1"
    # what an old builder wrote for a per-file "allowed" over SSI (09 D-09)
    vendor = _legacy(
        write_pack(build_pack("p", [root / "b.csv"], source="adapter:ssi"), tmp_path / "m2"),
        redistribution="allowed",
    )
    assert verify_pack(vendor, root=root).ok
    with pytest.raises(PackError, match="adapter:ssi.*rebuild the pack"):
        export_pack(vendor, tmp_path / "o2", root=root)
    unlabelled = _legacy(
        write_pack(build_pack("p", [root / "b.csv"]), tmp_path / "m3"), redistribution="allowed"
    )
    with pytest.raises(PackError, match="without a licence text"):
        export_pack(unlabelled, tmp_path / "o3", root=root)


def test_cli_file_licence_and_derived_from(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root = _vendor_and_features(tmp_path)
    out = tmp_path / "p.json"
    build = ["data", "pack", "build", "x", str(root), "--root", str(root), "--out", str(out)]
    vendor = [*build, "--source", "adapter:ssi", "--file-redistribution", "vendor.csv=allowed"]
    assert main(vendor) == 2
    assert "licence text" in capsys.readouterr().err
    letter = "Permission letter, clause a=b"
    code = main(
        [*vendor, "--file-licence", f"vendor.csv={letter}", "--derived-from",
         "features.csv=vendor.csv"]
    )  # fmt: skip
    assert code == 0
    doc = json.loads(out.read_text())
    files = {f["path"]: f for f in doc["files"]}
    assert (files["vendor.csv"]["licence"], files["vendor.csv"]["basis"]) == (letter, "asserted")
    assert files["features.csv"]["derived_from"] == ["vendor.csv"]
    assert files["features.csv"]["redistribution"] == "check terms"  # its own evidence is stricter
    assert "--derived-from" in doc["created_from"][0]["command"]


def test_lake_pack_takes_its_terms_from_the_provider_in_its_rows(tmp_path: Path) -> None:
    pytest.importorskip("pyarrow")
    pytest.importorskip("duckdb")
    from vietquant.lake import Lake

    Lake(tmp_path / "lake").write_bars(_small_bars(), "HOSE", "1d", source="ssi")
    (f,) = build_pack("lk", [tmp_path / "lake"]).files
    assert (f.source, f.redistribution, f.basis) == ("adapter:ssi", "check terms", "catalog")
    assert f.licence.startswith("adapter:ssi: ")
    with pytest.raises(PackError, match="lake rows come from ssi, not macro:bls"):
        build_pack("lk", [tmp_path / "lake"], source="macro:bls")
    with pytest.raises(PackError, match="lake rows come from ssi.*pass --licence"):
        build_pack("lk", [tmp_path / "lake"], redistribution="allowed")
    manifest = write_pack(build_pack("lk", [tmp_path / "lake"]), tmp_path / "lake")
    with pytest.raises(PackError, match="export refused"):
        export_pack(manifest, tmp_path / "out")


def test_lake_pack_describes_partitions_and_is_not_loadable(tmp_path: Path) -> None:
    pytest.importorskip("pyarrow")
    pytest.importorskip("duckdb")
    from vietquant.lake import Lake

    Lake(tmp_path / "lake").write_bars(_small_bars(), "HOSE", "1d")
    pack = build_pack("lk", [tmp_path / "lake"], licence="synthetic")
    (f,) = pack.files
    assert f.role == "lake" and f.rows == 5 and f.symbols == ("AAA",)
    assert f.partition == {
        "dataset": "bars",
        "interval": "1d",
        "venue": "HOSE",
        "symbol": "AAA",
        "bucket": "2024",
    }
    manifest = write_pack(pack, tmp_path / "lake")
    assert verify_pack(manifest).ok
    with pytest.raises(PackError, match="vietquant.lake.Lake"):
        load_pack(manifest)
