# Data packs

A data pack is a reproducible, shareable *description* of a dataset, identified by content hash. One `pack.json` lists the files that make the dataset (SHA-256, rows, columns, period, symbols), the licence each file was obtained under, whether that licence lets the file be redistributed, and how the values are dated. The data itself is not in the pack.

Why: two researchers who hold the same files can check that they do, and a [Research Card](research-cards.md) records the pack hash (`provenance.pack`), so a reader knows exactly which data the number came from, without VietQuant ever redistributing licensed data.

```bash
vietquant data pack build demo-vn bars/ --out pack.json --licence "Synthetic" --redistribution allowed
vietquant data pack show pack.json
vietquant data pack verify pack.json --root /path/to/my/copy     # exit 1 on mismatch
vietquant data pack export pack.json --out share/                # only files marked allowed
```

## Building

`build NAME INPUT...` accepts:

| Input | Becomes |
|---|---|
| a `.csv`, `.parquet` or `.pq` file | one file; role `bars` when it has `symbol`, `ts`/`timestamp`, `open`, `high`, `low`, `close`, else `table` |
| a studio panel directory (`panel.csv`, `indices.csv`) | roles `panel` and `indices`; the directory's `manifest.json` is left out because it holds a fetch time |
| a lake directory (`kind=bars/...`) | one `lake` file per Parquet file, with its partition (dataset, interval, venue, symbol, bucket) |
| any other directory | every CSV and Parquet file below it, sorted |

CSV needs only the standard library. Parquet and lake files need `pip install "vietquant[data] @ git+https://github.com/0xharryriddle/VietQuant.git@v0.3.2"` and fail with that message when it is missing.

Paths in the pack are relative to `--root` (default: the common parent of the inputs) and use `/`. `rows`, `columns`, `period` (first and last timestamp as written, compared as instants) and `symbols` are measured from the file. Timestamps that are not ISO-8601, or that mix values with and without an offset, make the build fail naming the line.

### Licence per file

| Option | Effect |
|---|---|
| (none) | `redistribution` is `check terms`, `licence` is `unspecified` |
| `--source NAME` | licence text, terms URL and redistribution verdict come from the [catalog](data-catalog.md) entry (`macro:bls`, `adapter:ssi`) and the entry's point-in-time note is added to the pack |
| `--licence TEXT` | licence text for every file |
| `--redistribution allowed|not allowed|check terms` | default for every file. If it differs from the catalog's verdict for `--source`, you must also pass `--licence` with the terms that justify it |
| `--file-redistribution PATH=VALUE` | override one file (repeatable) |
| `--note TEXT` | add a point-in-time note (repeatable) |

VietQuant cannot verify a licence: these values are what the builder asserted. The default is conservative on purpose.

## The hash

`pack_sha256` is the SHA-256 of the canonical JSON (sorted keys, compact, UTF-8) of the manifest *minus volatile fields*: `created_from` (the command and the local input paths of the machine that built it) and the hash itself are left out. The schema, name, description, every per-file record and the point-in-time notes are covered. Nothing in the manifest depends on the clock, so building the same files with the same options gives the same hash on any machine, and rewriting a manifest gives byte-identical output.

`read_pack` recomputes the hash and rejects a manifest that was edited by hand. Manifest paths must be normalised relative paths inside the pack root (`..`, absolute and backslash paths are rejected).

Lake packs hash the physical Parquet files, whose names are random. Compaction or a rewrite changes them and therefore the pack hash even when the logical rows are equal; use `Lake.content_hash` when you need a hash of the rows.

## Verify

`verify` re-hashes the local copy (`--root`, default the manifest's directory) and reports each file as `ok`, `mismatch` or `missing`. It exits 1 unless every file is `ok`; `--allow-missing` accepts absent files (an exported pack that left out restricted files). Files in the directory that the pack does not list are ignored and never loaded.

## Export

`export` copies the files whose `redistribution` is `allowed`, plus `pack.json`, into a new directory. If any file is not `allowed` the export **refuses** and names the files and their licences; share `pack.json` alone, or pass `--skip-restricted` to copy only the allowed ones. The exported manifest still lists the restricted files, so a receiver can fetch them from the original source and `verify` them. Every copied file is re-hashed while it is copied, and existing files are never overwritten.

## Loading as MarketData

```python
from vietquant.data.pack import load_pack, pack_sha256, pack_provenance

data = load_pack("pack.json")                 # verifies every file hash first
card_provenance = {"pack": pack_sha256("pack.json")}   # or pack_provenance(...)
```

`load_pack` returns `MarketData` for `bars`, `panel` and `indices` files and raises `PackError` for a mismatching or missing file. Studio panel rows have a trading date and no time: each becomes a bar closing at 15:00 Vietnam time (08:00 UTC) that day, and each index series joins as a symbol named after the index (`VNINDEX`), with open, high and low taken from the close when the index table has none. `table` files are described and hashed but cannot be loaded as bars; lake files are read with `vietquant.lake.Lake`.

[`vietquant news event-study --pack pack.json`](news-events.md) loads a pack and writes `provenance.pack` into the card.

## Honest limits

A pack proves that two copies are byte-identical; it does not prove the data is correct, complete or lawfully obtained. A matching hash says nothing about survivorship or adjustment choices inside the files. Licence and redistribution fields are assertions.
