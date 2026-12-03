# Data catalog

`vietquant data catalog` lists every data source VietQuant can read, with what a researcher needs to know before trusting a number: how to authenticate, the terms it is offered under, whether it may be redistributed, how its values are dated and what VietQuant has actually verified.

```bash
vietquant data catalog                      # the table
vietquant data catalog --json               # deterministic JSON, schema vietquant.catalog/1
vietquant data catalog --kind filings       # one kind
vietquant data catalog --source macro:bls   # one entry, every field
```

The catalog is derived, not hand-written. It walks the adapter registry (`vietquant.adapters`), the macro and filings providers (`vietquant.macro`), the studio Vietnam loaders (`vietquant.studio.sources`) and the file formats the readers accept. A provider added to a registry appears in the catalog without editing it, and a test fails when a registered provider has no entry.

## Fields

| Field | Meaning |
|---|---|
| `key`, `name`, `registry` | `registry:name`; the registry is `adapter`, `macro`, `studio`, `file` or `news`. Names are unique within a registry (`fred` exists as an adapter and as a macro provider), so `--source fred` shows both. |
| `kind` | `prices`, `fundamentals`, `macro`, `reference`, `flows`, `news`, `filings` or `files` (a file format you supply). |
| `markets` | Market ids (`vn.hose`, `us.equity`, ...) for adapters, ISO3 or aggregate area codes for macro providers. |
| `auth`, `auth_env` | `none`, `env:NAME` (a key is required), or `optional env:NAME`. Credentials are read from environment variables only and never written anywhere. |
| `licence`, `terms_url` | What the provider's own registry record says, and where to read the terms. The terms page is the authority; the summary may be out of date. |
| `redistribution` | `allowed`, `not allowed` or `check terms`. See below. |
| `redistribution_basis`, `redistribution_url`, `terms_read` | What was read, where, and on which date, whenever the verdict is not `check terms`. |
| `latency` | How fresh the data is (streaming, on request, per the publisher's release calendar). |
| `point_in_time`, `point_in_time_note` | How VietQuant dates a value: see below. |
| `verification`, `verification_detail` | `live-checked` or `fixture-tested`, with the registry record's own text. |
| `notes` | Free tier limits, quirks and known gaps taken from the provider record. |

### Redistribution

The value is `check terms` unless a maintainer read the official terms page and it clearly says otherwise. `allowed` never means "without attribution" or "for every series": read the page. `not allowed` is reserved for terms that clearly forbid it; no source carries it today, because a missing licence is not a prohibition, and it is not permission either.

These pages were read on 2026-12-03 and give an `allowed` verdict:

| Source | Page | What it says |
|---|---|---|
| `macro:sec` | <https://www.sec.gov/about/privacy-information> | Information on sec.gov is public information and may be copied or further distributed without the SEC's permission; cite the SEC. |
| `macro:bls` | <https://www.bls.gov/opub/copyright-information.htm> | Everything BLS publishes is in the public domain, except photographs and illustrations; cite BLS. |
| `macro:treasury` | <https://fiscaldata.treasury.gov/api-documentation/> | Offered free, without restriction, and available to copy, adapt, redistribute or otherwise use, commercially or not. |
| `macro:abs` | <https://www.abs.gov.au/website-privacy-copyright-and-disclaimer> | Material is Creative Commons Attribution 4.0, except the logo, trade-marked material, unit-record data and third-party content. |

Every other source stays at `check terms`. Some pages were read but do not settle the question for the data VietQuant fetches (World Bank site terms point to a separate dataset page; the OECD data section depends on the dataset), and some could not be read as static text (Cboe, ECB, Eurostat, INSEE, the Federal Reserve disclaimer, BEA). Vietnamese brokers and vendors (SSI, DNSE, vnstock) are commercial and licensed: assume no redistribution until their terms say otherwise. Several registry records quote terms that VietQuant did not re-read (`macro` providers' `licence` text); those are shown as the record's claim, not as a verdict.

### Point-in-time dating

| Value | Meaning |
|---|---|
| `vintage` | The provider supplies publication instants or archived vintages, so values can be read as known on a past date. |
| `release` | The value carries the instant it became public (a filing's acceptance time, a `available_at` column). |
| `captured` | No publication instant: the store dates the value when VietQuant captured it. History before the first capture is **not** point-in-time. |
| `as-of` | The value carries its own market timestamp (a bar close, a trading day). |

### Verification

`live-checked` means the provider's registry record states a check against the real service; the record's text (with its date) is in `verification_detail`. `fixture-tested` means parsing and limits are tested against synthetic replies only. A record that reports a *failed* live check (Stooq's proof-of-work page) is shown as `fixture-tested`. Neither status says anything about the quality of the provider's data.

## Python

```python
from vietquant.data import catalog

entries = catalog.build_catalog()
bls = catalog.find_entries(entries, source="macro:bls")[0]
print(bls.redistribution, bls.point_in_time)
print(catalog.catalog_json(entries))
```

Related: [data packs](data-packs.md) use the catalog's licence and redistribution values; [providers](providers.md) and [macro](macro.md) document the adapters themselves.
