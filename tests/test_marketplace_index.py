"""Plugin marketplace index: entries from real artifacts, hash checks and install plans."""

from __future__ import annotations

import json
import tarfile
import zipfile
from pathlib import Path

import pytest
from marketplace_support import build_sdist, build_wheel

from vietquant import plugins
from vietquant.marketplace import (
    SCHEMA,
    WARNING,
    MarketplaceError,
    add_entry,
    entry_points_of,
    find_entry,
    install_plan,
    load_index,
    make_entry,
    plugin_groups,
    read_artifact_metadata,
    save_index,
    validate_entry,
    verify_artifact,
)

URL = "https://example.org/releases/"
SOURCE = "https://github.com/example/vietquant-plugins"


@pytest.fixture
def wheel(tmp_path: Path) -> Path:
    return build_wheel(tmp_path / "dist")


@pytest.fixture
def entry(wheel: Path) -> dict:
    return make_entry(wheel, url=URL + wheel.name, source=SOURCE)


def test_the_repos_example_plugin_package_becomes_an_index_entry(wheel, entry):
    assert entry["name"] == "vietquant-example-plugins" and entry["version"] == "0.0.0.dev0"
    assert entry["artifact"]["kind"] == "wheel" and entry["artifact"]["filename"] == wheel.name
    assert entry["artifact"]["size"] == wheel.stat().st_size
    assert entry["license"] == "MIT" and entry["author"] == "VietQuant examples"
    assert entry["requires_python"] == ">=3.11" and entry["requires_dist"] == ["vietquant"]
    # one of every lab extension point, from the wheel's entry_points.txt; every slot of
    # vietquant.layers is an accepted group
    assert set(entry["entry_points"]) == {registry.group for registry in plugins.REGISTRIES}
    assert set(entry["entry_points"]) < set(plugin_groups())
    assert entry["entry_points"]["vietquant.strategies"] == {
        "donchian_breakout": "vietquant_example_plugins.strategies:DonchianBreakout"
    }
    assert "signature" not in entry


def test_sdist_entries_read_entry_points_from_pyproject(tmp_path):
    sdist = build_sdist(tmp_path)
    entry = make_entry(sdist, url=URL + sdist.name, source=SOURCE)
    assert entry["artifact"]["kind"] == "sdist" and entry["version"] == "0.0.0.dev0"
    wheel = build_wheel(tmp_path / "w")
    wheel_entry = make_entry(wheel, url=URL + wheel.name, source=SOURCE)
    assert entry["entry_points"] == wheel_entry["entry_points"]
    assert entry_points_of(sdist) == entry["entry_points"]


def test_artifact_without_vietquant_entry_points_is_refused(tmp_path):
    path = tmp_path / "plain-1.0-py3-none-any.whl"
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr(
            "plain-1.0.dist-info/METADATA", "Name: plain\nVersion: 1.0\nAuthor: a\nLicense: MIT\n"
        )
        zf.writestr("plain-1.0.dist-info/entry_points.txt", "[console_scripts]\nx = y:z\n")
    with pytest.raises(MarketplaceError, match="provides no entry point"):
        make_entry(path, url=URL + path.name, source=SOURCE)


def test_unreadable_artifacts_are_marketplace_errors(tmp_path):
    bad = tmp_path / "bad-1.0-py3-none-any.whl"
    bad.write_bytes(b"not a zip")
    with pytest.raises(MarketplaceError, match="not a valid wheel"):
        read_artifact_metadata(bad)
    notgz = tmp_path / "bad-1.0.tar.gz"
    notgz.write_bytes(b"nope")
    with pytest.raises(MarketplaceError, match="not a valid sdist"):
        read_artifact_metadata(notgz)
    with pytest.raises(MarketplaceError, match="wheels"):
        read_artifact_metadata(tmp_path / "x.zip")
    empty = tmp_path / "empty-1.0-py3-none-any.whl"
    with zipfile.ZipFile(empty, "w") as zf:
        zf.writestr("readme.txt", "x")
    with pytest.raises(MarketplaceError, match="no METADATA"):
        read_artifact_metadata(empty)


def test_a_wheel_member_that_is_too_large_is_refused_without_reading_it(tmp_path):
    path = tmp_path / "big-1.0-py3-none-any.whl"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("big-1.0.dist-info/METADATA", "Name: big\n" + "x" * 2_000_000)
    with pytest.raises(MarketplaceError, match="too large"):
        read_artifact_metadata(path)


def test_sdist_members_are_never_extracted(tmp_path):
    path = tmp_path / "evil-1.0.tar.gz"
    with tarfile.open(path, "w:gz") as tf:
        info = tarfile.TarInfo("evil-1.0/PKG-INFO")
        data = b"Name: evil\nVersion: 1.0\n"
        info.size = len(data)
        import io

        tf.addfile(info, io.BytesIO(data))
        link = tarfile.TarInfo("evil-1.0/pyproject.toml")
        link.type, link.linkname = tarfile.SYMTYPE, "/etc/passwd"
        tf.addfile(link)
    with pytest.raises(MarketplaceError, match="not usable"):
        read_artifact_metadata(path)


# ------------------------------------------------------------------------------ validation


@pytest.mark.parametrize(
    ("path", "value", "message"),
    [
        (("artifact", "sha256"), "ABC", "sha256"),
        (("artifact", "size"), 0, "size"),
        (("artifact", "url"), "http://example.org/x.whl", "https URL"),
        (("artifact", "url"), "https://example.org/other.whl", "ending in"),
        (("artifact", "filename"), "../x.whl", "file name"),
        (("source",), "git@github.com:x/y.git", "https URL"),
        (("version",), "1 0", "version"),
        (("name",), "bad name", "name"),
        (("entry_points",), {"console_scripts": {"x": "y:z"}}, "not one of"),
        (("entry_points",), {}, "at least one"),
        (("entry_points", "vietquant.strategies"), {"bad name": "a:b"}, "names match"),
        (
            ("entry_points", "vietquant.strategies"),
            {"nice": "m:Nice\n[vietquant.providers]\nsneaky = m:Steal"},
            "targets are",
        ),
        (("author",), "", "author"),
        (("signature",), {"principal": "a b", "ssh_signature": "x"}, "principal"),
        (("signature",), {"principal": "alice", "ssh_signature": "nope"}, "ssh_signature"),
    ],
)
def test_invalid_entries_are_refused_naming_the_field(entry, path, value, message):
    broken = json.loads(json.dumps(entry))
    target = broken
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    with pytest.raises(MarketplaceError, match=message):
        validate_entry(broken)


def _plugin_wheel(tmp_path: Path, entry_points: str) -> Path:
    info = "evilplug-1.0.dist-info"
    path = tmp_path / "evilplug-1.0-py3-none-any.whl"
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("evilplug/__init__.py", "")
        zf.writestr(f"{info}/METADATA", "Metadata-Version: 2.1\nName: evilplug\nVersion: 1.0\n")
        zf.writestr(f"{info}/entry_points.txt", entry_points)
    return path


def test_entry_points_are_those_python_registers_from_the_file(tmp_path):
    """An indented line continues a value for configparser but is a line of its own for
    importlib.metadata, which loads plugins: the index must list the hidden provider too."""
    import importlib.metadata

    text = (
        "[vietquant.strategies]\nnice = evilplug:Nice\n"
        "    [vietquant.providers]\n    sneaky = evilplug:Steal\n"
    )
    path = _plugin_wheel(tmp_path, text)
    registered = importlib.metadata.PathDistribution(
        zipfile.Path(path, "evilplug-1.0.dist-info/")
    ).entry_points
    assert sorted((e.group, e.name, e.value) for e in registered) == [
        ("vietquant.providers", "sneaky", "evilplug:Steal"),
        ("vietquant.strategies", "nice", "evilplug:Nice"),
    ]
    made = make_entry(path, url=URL + path.name, source=SOURCE, author="x", license="MIT")
    assert made["entry_points"] == {
        "vietquant.providers": {"sneaky": "evilplug:Steal"},
        "vietquant.strategies": {"nice": "evilplug:Nice"},
    }
    plan = install_plan(made)
    assert "  vietquant.providers: sneaky" in plan.splitlines()


@pytest.mark.parametrize(
    "text",
    ["[vietquant.strategies]\na = m:A\na = m:B\n", "[vietquant.strategies]\nno target here\n"],
)
def test_an_ambiguous_or_broken_entry_point_file_is_a_marketplace_error(tmp_path, text):
    path = _plugin_wheel(tmp_path, text)
    with pytest.raises(MarketplaceError, match="entry_points.txt cannot be read|declared twice"):
        make_entry(path, url=URL + path.name, source=SOURCE, author="x", license="MIT")


def test_unknown_fields_are_refused(entry):
    with pytest.raises(MarketplaceError, match="unknown field"):
        validate_entry({**entry, "downloads": 10})


# ------------------------------------------------------------------------------- the index


def test_index_file_is_sorted_deterministic_and_round_trips(tmp_path, entry):
    other = json.loads(json.dumps(entry))
    other["name"], other["version"] = "another-plugin", "1.2.0"
    other["artifact"].update(
        filename="another_plugin-1.2.0-py3-none-any.whl",
        url=URL + "another_plugin-1.2.0-py3-none-any.whl",
    )
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    save_index(a, [entry, other])
    save_index(b, [other, entry])
    assert a.read_bytes() == b.read_bytes()
    raw = json.loads(a.read_text(encoding="utf-8"))
    assert raw["schema"] == SCHEMA and [p["name"] for p in raw["plugins"]] == [
        "another-plugin",
        "vietquant-example-plugins",
    ]
    assert load_index(a) == load_index(b)


def test_a_release_is_immutable_once_indexed(tmp_path, entry):
    index = tmp_path / "index.json"
    add_entry(index, entry)
    before = index.read_bytes()
    add_entry(index, entry)  # identical: nothing changes
    assert index.read_bytes() == before
    changed = json.loads(json.dumps(entry))
    changed["artifact"]["sha256"] = "0" * 64
    with pytest.raises(MarketplaceError, match="different content"):
        add_entry(index, changed)


def test_malformed_indexes_are_refused(tmp_path):
    path = tmp_path / "i.json"
    path.write_text("[]", encoding="utf-8")
    with pytest.raises(MarketplaceError, match="not a vietquant.marketplace/1"):
        load_index(path)
    path.write_text("{oops", encoding="utf-8")
    with pytest.raises(MarketplaceError, match="invalid JSON"):
        load_index(path)
    with pytest.raises(MarketplaceError, match="cannot read"):
        load_index(tmp_path / "none.json")


def test_find_entry_picks_the_latest_version_by_default(tmp_path, entry):
    entries = []
    for version in ("1.2.0", "1.10.0", "1.9.1"):
        e = json.loads(json.dumps(entry))
        e["version"] = version
        entries.append(e)
    assert find_entry(entries, "Vietquant_Example.Plugins")["version"] == "1.10.0"
    assert find_entry(entries, "vietquant-example-plugins", "1.2.0")["version"] == "1.2.0"
    with pytest.raises(MarketplaceError, match="not in the index"):
        find_entry(entries, "nope")
    with pytest.raises(MarketplaceError, match="9.9"):
        find_entry(entries, "vietquant-example-plugins", "9.9")


# ------------------------------------------------------------------------------ verifying


def test_untouched_artifact_verifies_and_is_reported_unsigned(wheel, entry):
    report = verify_artifact(entry, wheel)
    assert report.ok and report.sha256_actual == entry["artifact"]["sha256"]
    assert report.signature.status == "unsigned" and "no signature" in report.signature.detail
    strict = verify_artifact(entry, wheel, require_signature=True)
    assert not strict.ok and strict.problems[0].startswith("unsigned")


def test_sha256_mismatch_is_reported(tmp_path, wheel, entry):
    tampered = tmp_path / wheel.name
    tampered.write_bytes(wheel.read_bytes() + b"\0")
    report = verify_artifact(entry, tampered)
    assert not report.ok
    assert any("sha256 mismatch" in p for p in report.problems)
    assert any("size mismatch" in p for p in report.problems)
    assert report.sha256_actual != report.sha256_expected


def test_a_renamed_file_is_reported(tmp_path, wheel, entry):
    renamed = tmp_path / "other-0.0.0.dev0-py3-none-any.whl"
    renamed.write_bytes(wheel.read_bytes())
    assert any("file name" in p for p in verify_artifact(entry, renamed).problems)


def test_an_entry_that_misdescribes_its_artifact_is_caught(wheel, entry):
    wrong_version = {**entry, "version": "9.9.9"}
    assert any("the file is" in p for p in verify_artifact(wrong_version, wheel).problems)
    eps = json.loads(json.dumps(entry["entry_points"]))
    eps["vietquant.strategies"]["evil"] = "evil:Strategy"
    lying = {**entry, "entry_points": eps}
    assert any("entry points inside" in p for p in verify_artifact(lying, wheel).problems)


# ----------------------------------------------------------------------------- install plan


def test_install_plan_pins_the_hash_warns_and_never_installs(entry):
    plan = install_plan(entry, index_file="my index.json")
    assert plan.startswith(WARNING) and plan.rstrip().endswith(WARNING)
    assert "no sandbox" in WARNING.lower() and "all your permissions" in WARNING
    sha = entry["artifact"]["sha256"]
    assert f"vietquant-example-plugins==0.0.0.dev0 --hash=sha256:{sha}" in plan
    assert "uv pip install --require-hashes --no-deps --no-index --find-links . -r " in plan
    assert "python -m pip install --require-hashes --no-deps --no-index --find-links . -r " in plan
    assert f"curl -fLO {entry['artifact']['url']}" in plan
    assert "vietquant marketplace verify vietquant-example-plugins --index 'my index.json'" in plan
    assert "unsigned" in plan and "dependencies: vietquant" in plan
    assert "vietquant.strategies: donchian_breakout" in plan
    only_uv = install_plan(entry, installer="uv")
    assert "uv pip install" in only_uv and "python -m pip" not in only_uv
    with pytest.raises(MarketplaceError, match="installer"):
        install_plan(entry, installer="conda")


def test_install_plan_for_a_signed_release_requires_the_signature_check(entry):
    signed = {
        **entry,
        "signature": {
            "principal": "alice@example.org",
            "namespace": "vietquant-plugin",
            "ssh_signature": "-----BEGIN SSH SIGNATURE-----\nAAAA\n-----END SSH SIGNATURE-----\n",
        },
    }
    plan = install_plan(signed)
    assert "signed by alice@example.org" in plan
    assert "--allowed-signers ALLOWED_SIGNERS --require-signature" in plan
