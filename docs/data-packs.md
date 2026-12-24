# Data packs

A data pack is a reproducible, shareable *description* of a dataset, identified by content hash. One `pack.json` lists the files that make the dataset (SHA-256, rows, columns, period, symbols), the licence each file was obtained under, whether that licence lets the file be redistributed and on what basis, and how the values are dated. The data itself is not in the pack.

Why: two researchers who hold the same files can check that they do, and a [Research Card](research-cards.md) records the pack hash (`provenance.pack`), so a reader knows exactly which data the number came from, without VietQuant ever redistributing licensed data.

```bash
vietquant data pack build demo-vn bars/ --out pack.json --licence "Synthetic" --redistribution allowed
vietquant data pack show pack.json
vietquant data pack verify pack.json --root /path/to/my/copy     # exit 1 on mismatch
vietquant data pack export pack.json --out share/ --dry-run      # what would be copied, and why not
vietquant data pack export pack.json --out share/                # only files that may be redistributed
```

## Building

`build NAME INPUT...` accepts:

| Input | Becomes |
|---|---|
| a `.csv`, `.parquet` or `.pq` file | one file; role `bars` when it has `symbol`, `ts`/`timestamp`, `open`, `high`, `low`, `close`, else `table` |
| a studio panel directory (`panel.csv`, `indices.csv`) | roles `panel` and `indices`; the directory's `manifest.json` is left out because it holds a fetch time |
| a lake directory (`kind=bars/...`) | one `lake` file per Parquet file, with its partition (dataset, interval, venue, symbol, bucket) |
| any other directory | every CSV and Parquet file below it, sorted |

CSV needs only the standard library. Parquet and lake files need `pip install "vietquant[data] @ git+https://github.com/0xharryriddle/VietQuant.git@v0.4.0"` and fail with that message when it is missing.

Paths in the pack are relative to `--root` (default: the common parent of the inputs) and use `/`. `rows`, `columns`, `period` (first and last timestamp as written, compared as instants) and `symbols` are measured from the file. Timestamps that are not ISO-8601, or that mix values with and without an offset, make the build fail naming the line.

### Licence per file

Every file carries `licence` (text), `redistribution` (`allowed`, `not allowed` or `check terms`), `source` (the [catalog](data-catalog.md) key or keys the data came from, when known) and `basis`, which says where the verdict comes from:

| `basis` | Meaning |
|---|---|
| `default` | Nothing records the terms: `check terms`. |
| `catalog` | The verdict of the catalog entry in `source`. Only entries whose official terms a maintainer read are `allowed`; vendors such as `adapter:ssi` are `check terms`. |
| `asserted` | The builder stated the verdict, with the licence text in `licence`. |
| `derived` | The file was computed from the files in `derived_from` and took the strictest of their verdicts. |

| Option | Effect |
|---|---|
| (none) | `redistribution` is `check terms`, `licence` is `unspecified`, basis `default` |
| `--source NAME` | licence text, terms URL and redistribution verdict come from the catalog entry (`macro:bls`, `adapter:ssi`); the entry's point-in-time note is added to the pack |
| `--licence TEXT` | licence text for every file |
| `--redistribution allowed|not allowed|check terms` | verdict for every file |
| `--file-redistribution PATH=VALUE` | verdict for one file (repeatable) |
| `--file-licence PATH=TEXT` | licence text for one file (repeatable): the basis of its verdict |
| `--derived-from PATH=INPUT` | `PATH` was computed from the packed file `INPUT` (repeat for several inputs) |
| `--note TEXT` | add a point-in-time note (repeatable) |

A verdict *looser* than the evidence (the catalog's verdict, the default `check terms`, or what a derived file's inputs allow) needs licence text that you supply: `--licence`, or `--file-licence` for that file. Without it the build fails and names the file. This holds for a single file too, so `--source adapter:ssi --file-redistribution bars.csv=allowed` is refused until you add the terms that allow it, for example `--file-licence "bars.csv=Written permission from SSI, ref. 42"`. A stricter verdict needs no text.

A derived file, such as a feature table computed from vendor bars, takes the strictest verdict of its inputs, so `--redistribution allowed` for the whole pack does not make it shareable while its input is not. Only its own `--file-redistribution` with licence text (a clause of the vendor's licence that allows derived output, say) lifts that, and the file's basis is then `asserted`.

A lake file takes its `source` from the providers recorded in its rows (the `source` column written by `vietquant lake ingest`): rows from `ssi` become `adapter:ssi` with the catalog's `check terms`. Rows from a provider the catalog does not list stay `check terms`. A `--source` that contradicts the rows fails the build.

VietQuant cannot verify a licence: these values are what the builder asserted, and the basis records who asserted them. The default is conservative on purpose.

## The hash

`pack_sha256` is the SHA-256 of the canonical JSON (sorted keys, compact, UTF-8) of the manifest *minus volatile fields*: `created_from` (the command and the local input paths of the machine that built it) and the hash itself are left out. The schema, name, description, every per-file record (including `basis` and `derived_from`) and the point-in-time notes are covered. Nothing in the manifest depends on the clock, so building the same files with the same options gives the same hash on any machine, and rewriting a manifest gives byte-identical output.

`read_pack` recomputes the hash and rejects a manifest that was edited by hand. Manifest paths must be normalised relative paths inside the pack root (`..`, absolute and backslash paths are rejected).

### Schema versions

New packs are written as `vietquant.pack/2`, which adds `basis` and `derived_from` to every file. Manifests written as `vietquant.pack/1` are still read, hashed, verified and loaded exactly as before, and keep their hash; their files have no basis. Because a `vietquant.pack/1` manifest cannot tell a catalog verdict from a per-file override, `export` refuses any of its files marked `allowed` over a catalog source that the catalog does not list as `allowed` (rebuild the pack with `--licence` to export it). Older VietQuant versions refuse to read a `vietquant.pack/2` manifest with a schema error. The same files built with this version get a different `pack_sha256` than they did under `vietquant.pack/1`, because the hashed record now includes the basis.

Lake packs hash the physical Parquet files, whose names are random. Compaction or a rewrite changes them and therefore the pack hash even when the logical rows are equal; use `Lake.content_hash` when you need a hash of the rows.

## Verify

`verify` re-hashes the local copy (`--root`, default the manifest's directory) and reports each file as `ok`, `mismatch` or `missing`. It exits 1 unless every file is `ok`; `--allow-missing` accepts absent files (an exported pack that left out restricted files). Files in the directory that the pack does not list are ignored and never loaded.

## Export

`export` copies the files that may be redistributed, plus `pack.json`, into a new directory. A file may be copied when its `redistribution` is `allowed` and it carries licence text (not the `unspecified` placeholder). If any other file is in the pack, the export **refuses** and names each file with the reason (its verdict and licence, the inputs it was derived from, or the missing licence text); share `pack.json` alone, or pass `--skip-restricted` to copy only the files that may be copied. The exported manifest still lists the restricted files, so a receiver can fetch them from the original source and `verify` them. Every copied file is re-hashed while it is copied, and existing files are never overwritten.

`--dry-run` is the release review: it prints `leave out PATH: reason` for every file that would stay behind and `copy PATH` for the rest, makes every check the real export makes (refusal, missing sources, existing targets) and writes nothing. In Python, `export_pack(..., dry_run=True)` returns the paths that would be copied and `export_refusals(read_pack(path))` maps every refused path to its reason.

The same rule guards [publishing](publishing.md): `vietquant publish hf-dataset` and `hf-model` read every `pack.json` in the folder and stop, before any plan, on a described file that `export` would refuse or whose bytes no longer match, and on lake partitions that no pack describes.

## Loading as MarketData

```python
from vietquant.data.pack import load_pack, pack_sha256, pack_provenance

data = load_pack("pack.json")                 # verifies every file hash first
card_provenance = {"pack": pack_sha256("pack.json")}   # or pack_provenance(...)
```

`load_pack` returns `MarketData` for `bars`, `panel` and `indices` files and raises `PackError` for a mismatching or missing file. Studio panel rows have a trading date and no time: each becomes a bar closing at 15:00 Vietnam time (08:00 UTC) that day, and each index series joins as a symbol named after the index (`VNINDEX`), with open, high and low taken from the close when the index table has none. `table` files are described and hashed but cannot be loaded as bars; lake files are read with `vietquant.lake.Lake`.

[`vietquant news event-study --pack pack.json`](news-events.md) loads a pack and writes `provenance.pack` into the card.

## Honest limits

A pack proves that two copies are byte-identical; it does not prove the data is correct, complete or lawfully obtained. A matching hash says nothing about survivorship or adjustment choices inside the files. Licence and redistribution fields are assertions: the basis records whether a verdict came from the catalog or from the builder, not whether the builder was right. `derived_from` is what the builder declared; VietQuant does not trace which files a computation read. Nothing here is legal advice; check the vendor's terms and, when in doubt, share `pack.json` alone.
