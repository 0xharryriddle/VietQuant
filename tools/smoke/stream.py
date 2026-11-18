"""Installed stream chunk continuation and journal."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

root = Path(sys.argv[1])
cli = Path(sys.executable).with_name("vietquant")
common = ["--kind", "series", "--namespace", "synthetic", "--name", "CPI", "--version", "v1"]

stream = json.loads((root / "examples/synthetic_stream.json").read_text())
one_shot = json.loads(
    subprocess.run(
        [str(cli), "stream-replay", str(root / "examples/synthetic_stream.json")],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
)
chunk_path = Path("stream-chunk.json")
chunk_path.write_text(json.dumps({"source": stream["source"], "events": stream["events"][:2]}))
left = json.loads(
    subprocess.run(
        [str(cli), "stream-chunk", str(chunk_path)], capture_output=True, text=True, check=True
    ).stdout
)
request = {
    "source": stream["source"],
    "events": stream["events"][2:],
    "checkpoint": left["checkpoint"],
}
chunk_path.write_text(json.dumps(request))
right = json.loads(
    subprocess.run(
        [str(cli), "stream-chunk", str(chunk_path)], capture_output=True, text=True, check=True
    ).stdout
)
chunk_tool = subprocess.run(
    [str(cli), "tool"],
    input=json.dumps({"method": "stream_chunk", "params": request}),
    capture_output=True,
    text=True,
    check=True,
)
bad_chunk = {**request, "events": [stream["events"][-1]], "checkpoint": right["checkpoint"]}
chunk_path.write_text(json.dumps(bad_chunk))
chunk_denied = subprocess.run(
    [str(cli), "stream-chunk", str(chunk_path)], capture_output=True, text=True
)
if (
    left["events"] + right["events"] != one_shot["events"]
    or right["synchronized"] != one_shot["synchronized"]
    or json.loads(chunk_tool.stdout) != {"ok": True, "result": right}
    or chunk_denied.returncode != 2
    or chunk_denied.stdout
):
    raise SystemExit("wheel stream chunk continuation or duplicate refusal failed")
print("Wheel stream chunk continuation: OK")
journal_db = Path("stream-journal.sqlite")
journal_path = Path("journal-input.json")
journal_path.write_text(json.dumps({"source": stream["source"], "events": stream["events"][:2]}))
denied = subprocess.run(
    [str(cli), "stream-journal-init", str(journal_db)], capture_output=True, text=True
)
if denied.returncode != 2 or denied.stdout or journal_db.exists():
    raise SystemExit("wheel journal creation allowed without retention intent")
subprocess.run(
    [str(cli), "stream-journal-init", str(journal_db), "--retain-local"],
    capture_output=True,
    text=True,
    check=True,
)
command = [
    str(cli),
    "stream-journal-append",
    str(journal_db),
    "first",
    str(journal_path),
    "--retain-local",
]
first = json.loads(subprocess.run(command, capture_output=True, text=True, check=True).stdout)
retry = json.loads(subprocess.run(command, capture_output=True, text=True, check=True).stdout)
journal_path.write_text(json.dumps({"source": stream["source"], "events": stream["events"][2:]}))
conflict = subprocess.run(command, capture_output=True, text=True)
second = json.loads(
    subprocess.run(
        [
            str(cli),
            "stream-journal-append",
            str(journal_db),
            "second",
            str(journal_path),
            "--retain-local",
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
)
readback = json.loads(
    subprocess.run(
        [str(cli), "stream-journal-get", str(journal_db), "first"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
)
state = json.loads(
    subprocess.run(
        [str(cli), "stream-journal-show", str(journal_db)],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
)
if (
    not first["created"]
    or retry != {"created": False, "result": first["result"]}
    or conflict.returncode != 2
    or conflict.stdout
    or not second["created"]
    or first["result"]["events"] + second["result"]["events"] != one_shot["events"]
    or readback != first["result"]
    or state["chunk_count"] != 2
    or state["checkpoint"] != second["result"]["checkpoint"]
):
    raise SystemExit("wheel stream journal commit, refusal, retry or replay failed")
print("Wheel stream journal: OK")
