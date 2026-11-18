"""Installed simulation, expiry, Unicode, profile and episode refusal."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

root = Path(sys.argv[1])
cli = Path(sys.executable).with_name("vietquant")
common = ["--kind", "series", "--namespace", "synthetic", "--name", "CPI", "--version", "v1"]

expiry_scenario = json.loads((root / "examples/synthetic_expiry.json").read_text())
expiry_report = json.loads(
    subprocess.run(
        [str(cli), "simulate", str(root / "examples/synthetic_expiry.json")],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
)
expiry_tool = subprocess.run(
    [str(cli), "tool"],
    input=json.dumps({"method": "simulate", "params": expiry_scenario}),
    capture_output=True,
    text=True,
    check=True,
)
expiry_scenario["events"][2] = {
    **expiry_scenario["events"][1],
    "id": "too-late",
    "at": "2025-01-06T10:02:00Z",
    "quantity": "1",
}
expiry_bad = Path("expiry-bad.json")
expiry_bad.write_text(json.dumps(expiry_scenario))
expiry_denied = subprocess.run(
    [str(cli), "simulate", str(expiry_bad)], capture_output=True, text=True
)
if (
    [event["type"] for event in expiry_report["events"]] != ["submit", "fill", "expire", "submit"]
    or expiry_report["orders"][0]["status"] != "expired"
    or expiry_report["orders"][1]["status"] != "open"
    or expiry_report["cash"] != "799"
    or expiry_report["accounting"]["economic_pnl_after_fees"] != "9"
    or json.loads(expiry_tool.stdout) != {"ok": True, "result": expiry_report}
    or expiry_denied.returncode != 2
    or expiry_denied.stdout
):
    raise SystemExit("wheel hypothetical expiry lifecycle failed")
print("Wheel hypothetical expiry lifecycle: OK")
unicode_scenario = json.loads((root / "examples/synthetic_scenario.json").read_text())
unicode_scenario["instrument"] = "bad\ud800"
unicode_path = Path("unicode-scenario.json")
unicode_path.write_text(json.dumps(unicode_scenario))
invalid_unicode = subprocess.run(
    [str(cli), "simulate", str(unicode_path)], capture_output=True, text=True
)
invalid_unicode_tool = subprocess.run(
    [str(cli), "tool"],
    input=json.dumps({"method": "simulate", "params": unicode_scenario}),
    capture_output=True,
    text=True,
)
if (
    invalid_unicode.returncode != 2
    or invalid_unicode.stdout
    or "Traceback" in invalid_unicode.stderr
    or invalid_unicode_tool.returncode != 2
    or json.loads(invalid_unicode_tool.stdout)["ok"] is not False
):
    raise SystemExit("wheel simulate or tool accepted unpaired surrogate")
unicode_scenario["instrument"] = "Thị trường 📈"
unicode_path.write_text(json.dumps(unicode_scenario))
valid_unicode = subprocess.run(
    [str(cli), "simulate", str(unicode_path)], capture_output=True, text=True, check=True
)
if json.loads(valid_unicode.stdout)["instrument"] != unicode_scenario["instrument"]:
    raise SystemExit("wheel Unicode positive control failed")
profile_scenario = json.loads(
    (root / "examples/synthetic_scenario.json").read_text(encoding="utf-8")
)
profile_scenario["profile"] = {
    "name": "synthetic-increments",
    "version": "1",
    "coverage_start": "2025-01-06T00:00:00Z",
    "coverage_end": "2025-01-07T00:00:00Z",
    "sessions": None,
    "tick_size": "0.05",
    "lot_size": "0.5",
}
profile_path = Path("profile-smoke.json")
profile_path.write_text(json.dumps(profile_scenario), encoding="utf-8")
valid_profile = json.loads(
    subprocess.run(
        [str(cli), "simulate", str(profile_path)], capture_output=True, text=True, check=True
    ).stdout
)
if valid_profile["profile"]["tick_size"] != "0.05" or valid_profile["cash"] != "799":
    raise SystemExit("wheel declared profile positive control failed")
profile_scenario["events"][1]["price"] = "100.01"
profile_path.write_text(json.dumps(profile_scenario), encoding="utf-8")
invalid_profile = subprocess.run(
    [str(cli), "simulate", str(profile_path)], capture_output=True, text=True
)
if invalid_profile.returncode != 2 or invalid_profile.stdout:
    raise SystemExit("wheel declared profile did not refuse an off-tick fill")
episode = json.loads((root / "examples/synthetic_episode.json").read_text())
episode["profile"] = json.loads((root / "examples/synthetic_profile.json").read_text())
episode["profile"]["tick_size"] = "3"
episode_path = Path("profile-episode.json")
episode_path.write_text(json.dumps(episode), encoding="utf-8")
episode_refused = subprocess.run(
    [str(cli), "episode", str(episode_path)], capture_output=True, text=True
)
if episode_refused.returncode != 2 or episode_refused.stdout:
    raise SystemExit("wheel episode did not refuse an off-tick fill")
