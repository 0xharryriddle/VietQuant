# Signal feed: a pre-registered, tamper-evident track record

A track record is only worth what you can check. The signal feed publishes **statistical exposures** before the prices they are judged on, in a log nobody can edit afterwards without the edit showing, and turns the log plus a price file into a [Research Card](research-cards.md) of kind `feed`.

A signal here is a target exposure to one instrument, between −1 (full short) and 1 (full long), with a horizon and a statistical rationale tied to a card. It is not a recommendation to trade. The feed carries the disclaimer in its first entry, the track card carries it in its limits, and rationale text is refused when it contains advisory or promise wording (`should buy`, `strong sell`, `guaranteed`, `nên mua`, `giá mục tiêu`, ... in either language).

```text
init ──▶ signal ──▶ signal ──▶ close ──▶ signal ──▶ …        each arrow: prev_sha256
```

## The log

An append-only JSONL file. Each line is one entry in canonical JSON (sorted keys, no spaces):

| Field | Meaning |
|---|---|
| `seq` | 0, 1, 2, ... without gaps |
| `type` | `init`, `signal` or `close` |
| `at` | ISO 8601 time **with a UTC offset** (`2026-12-03T09:30:00+07:00`), given explicitly or from the clock; never decreases along the log |
| `prev_sha256` | `sha256` of the previous entry (64 zeros for the first) |
| `sha256` | SHA-256 of the canonical JSON of the entry without this field |

`init` adds `schema`, `name`, `lang`, `description`, `disclaimer`. `signal` adds `signal_id`, `instrument`, `exposure`, `horizon_days`, `rationale`, and the reasoning card: `card_id`, `card_sha256`, `card_verdict` (the card is loaded, its hashes verified, and a `refused` card is not accepted). `close` adds `signal_id` and `price`.

Entries are never edited. A signal ends only with a later `close` entry.

```console
$ vietquant feed init feed.jsonl --name vq-weekly --lang en \
    --description "Weekly statistical exposures on synthetic data" --at 2019-01-02T08:00:00+07:00
created feed.jsonl
head ff45aa89c81fcfb7f40a68c6a50aeadd7ab8d882a17a79fb073dfdfd3e9e5831
$ vietquant feed publish feed.jsonl --id w01-aaa --instrument AAA --exposure 0.5 --horizon-days 10 \
    --rationale "Ten-day momentum z-score above its trailing median." \
    --card card.json --at 2019-01-07T09:00:00+07:00
published w01-aaa at 2019-01-07T09:00:00+07:00
head 1b2dc338582346583d62a47f4ccd302d2bb889a6095da1bf6408d7667896a9f1
$ vietquant feed publish feed.jsonl --id w01-bbb --instrument BBB --exposure -0.3 --horizon-days 10 \
    --rationale "Ten-day momentum z-score below its trailing median." \
    --card card.json --at 2019-01-07T09:05:00+07:00
published w01-bbb at 2019-01-07T09:05:00+07:00
head 5086af43da7be001bdc5802a38623c0b7070aab499eb36644ca8aad31f993788
$ vietquant feed close feed.jsonl --id w01-bbb --price 100 --at 2019-01-14T16:00:00+07:00
closed w01-bbb at 2019-01-14T16:00:00+07:00
head 92421f0b7b58d57cc69fac2d3f9266156c2a90c7387de6d2b6252e6dc67b8fd3
$ vietquant feed publish feed.jsonl --id w01-bad --instrument CCC --exposure 1 --horizon-days 5 \
    --rationale "You should buy CCC now" --card card.json --at 2019-01-15T09:00:00+07:00
vietquant: error: rationale: advisory or promise wording refused (forbidden phrase (en): 'should buy')
$ vietquant feed show feed.jsonl
vq-weekly (en) · 4 entries · head 92421f0b7b58d57c…
Historical statistics, not investment advice.
w01-aaa        AAA        exposure +0.50 10d  2019-01-07T09:00:00+07:00  open  card backtest-4d5c7d2e954f
w01-bbb        BBB        exposure -0.30 10d  2019-01-07T09:05:00+07:00  closed 2019-01-14T16:00:00+07:00 at 100  card backtest-4d5c7d2e954f
```

`--at` is optional: without it the entry takes the current UTC time (in Python, pass `clock=` to `publish_signal`, `close_signal`, `init_feed` for tests). Appending verifies the whole log first and takes an exclusive lock, so a tampered file refuses new entries.

## Verify

```console
$ vietquant feed verify feed.jsonl
chain: ok · 4 entries · 2 signals · 1 closed · 1 open
head 92421f0b7b58d57cc69fac2d3f9266156c2a90c7387de6d2b6252e6dc67b8fd3
```

`verify` exits 0 when everything holds and 1 otherwise. It checks that every line is canonical JSON with the fields of its type; `seq` is consecutive; every `prev_sha256` equals the previous `sha256`; every `sha256` matches the content; only the first entry is `init`; times never go backwards; signal ids are unique, exposures lie in [−1, 1], horizons are integers of at least 1, rationales pass the lint; every `close` refers to a signal that is open and happens **strictly after** it.

Edit one character of an entry and it fails on that line:

```console
$ sed -i '' 's/"exposure":0.5/"exposure":0.9/' tampered.jsonl
$ vietquant feed verify tampered.jsonl
chain: FAILED · 4 entries · 2 signals · 1 closed · 1 open
head 92421f0b7b58d57cc69fac2d3f9266156c2a90c7387de6d2b6252e6dc67b8fd3
problem: line 2: sha256 does not match the entry content (entry edited)
```

Re-computing that entry's hash hides the edit on line 2 but breaks the link on line 3 (`prev_sha256 does not match the previous entry`), and so on to the end. Removing, reordering or truncating entries fails the same way.

### Anchoring the head

A valid chain proves nothing was changed after the head was recorded. It does **not** prove when the entries were written: someone who controls the file can rebuild the whole chain. The fix is outside the file. Publish the head hash somewhere you cannot rewrite (a post, an email to yourself and a friend, a Git tag, a signature) every time you add entries. A reader then runs

```bash
vietquant feed verify feed.jsonl --expect-head <hash you published on that day>
```

which passes only if that hash is an entry of the chain (the log may have grown since; the output says so).

### Detached signature (optional)

If OpenSSH's `ssh-keygen` is installed, sign the head and let readers check it with your public key:

```console
$ ssh-keygen -q -t ed25519 -N "" -C vq-weekly -f feed_key
$ echo "vq-weekly $(cut -d' ' -f1,2 feed_key.pub)" > allowed_signers
$ vietquant feed sign feed.jsonl --key feed_key
wrote feed.jsonl.head.json
$ vietquant feed verify feed.jsonl --allowed-signers allowed_signers --principal vq-weekly
chain: ok · 4 entries · 2 signals · 1 closed · 1 open
head 92421f0b7b58d57cc69fac2d3f9266156c2a90c7387de6d2b6252e6dc67b8fd3
signature: valid (head 92421f0b7b58d57c… signed by vq-weekly)
```

The signature (`ssh-keygen -Y sign`, namespace `vietquant-feed`, made and checked by `vietquant.sshsig`, which the [marketplace](marketplace.md#signatures) uses too under its own namespace) covers a small message with the head hash and its sequence number; it is stored in `<log>.head.json`. Verification (`-Y verify`) needs the `allowed_signers` file, checks that the signed head is an entry of the chain at that position (the log may have grown), and exits 1 on a bad signature. Without `ssh-keygen` the signature check is reported as `skipped` and the chain check still runs; `feed sign` then exits 2 saying why. Use a key without a passphrase or load it in `ssh-agent`: the command never prompts.

## Track record

`vietquant feed track` computes what the signals realized from a price CSV and writes a card:

```console
$ vietquant lab synth --symbols AAA,BBB,CCC --periods 250 --seed 7 --out prices.csv
$ vietquant feed track feed.jsonl --prices prices.csv --out track.json
wrote track.json
card feed-4f5166452ea3
```

The CSV is wide (`date,AAA,BBB`) or long (`symbol,timestamp,close`; `vietquant lab synth` writes this one). The command refuses a log that fails verification, and names an instrument that has no prices.

**Rules** (fixed, so anyone can recompute the numbers):

- A signal published on date `D` is entered at the first close **after** `D`. It never trades on its own day. `D` is the later of the date as written in its timestamp and the UTC date of that instant: `2019-01-07T09:00:00+07:00` is 7 January, and so is `2019-01-06T23:00:00-08:00` (07:00 UTC on 7 January), because by then that day's close of an Asian exchange may already be printed.
- It is exited at the first close after `D + horizon_days`, or, if closed, after the date `D` of the `close` entry, taken the same way. A signal with no bar after its entry or exit date is *pending* and not counted. If entry and exit fall on the same bar the return is 0.
- Signal return is `exposure × (exit / entry − 1)`; a hit is a return above zero. No costs, slippage, financing or taxes.
- The equity curve compounds, bar by bar, the mean of `exposure × bar return` over the signals held that bar; drawdown and compounded return are measured on it.
- `t-statistic = mean / (sample sd / √n)` over signal returns.

**The card** (`kind: feed`, verdict `descriptive`) has the metrics `signals`, `evaluated`, `pending`, `hit_rate`, `mean_return`, `t_stat`, `max_drawdown`, `cum_return`, `period`; evidence `n_obs`, `lookahead_audit: pass`, `lockbox: not_used`, `chain_verified`, `chain_head_sha256`, `chain_entries` and findings; provenance with the CSV fingerprint, a config hash over the rules version, the chain head and the CSV, and the exact rerun command. The result hash is the same on every machine for the same log and prices. These are rules version 2 (`vietquant.feed.track/2`); version 1 used the date as written alone, so a timestamp with an offset west of the exchange (an evening post from the Americas on an Asian instrument) could enter or exit at a close printed before it was published. Logs are unchanged and verify as before; rerunning `feed track` on a log with such timestamps gives later entry or exit bars than a version 1 card. Findings raised: `small_sample` (fewer than 30 evaluated signals), `pending`, and `close_price_mismatch` (a recorded close price more than 1% from the CSV close).

```text
2 of 2 published signals evaluated over 2019-01-08/2019-01-18: hit rate 50.0%, mean return 0.37% per signal, t-statistic 0.30.
```

Two signals prove nothing, and the card says so (`small_sample`). Show the card with the log, the head hash and the CSV, so a reader can rerun `feed verify` and `feed track` and get the same `result_sha256`.

## Honest limits

- The chain is tamper-evident, not tamper-proof, and it says nothing about signals you never published. A track record from a feed you started after the fact is not pre-registered; the head you published outside the log is what dates it.
- The t-statistic assumes independent signals; signals on correlated instruments and overlapping horizons violate that. With few signals read it as weak evidence.
- Returns use closes of the CSV you supply, without costs. A track record is not a forecast.
- Publishing signals to the public may be regulated in your country. For Vietnam see [the playbooks](playbooks/newsletter.md#compliance-in-vietnam); this page is not legal advice.

## Python

```python
from vietquant.feed import (init_feed, publish_signal, close_signal, verify_feed,
                            feed_state, track_card, sign_head, verify_signature)
```

`FeedError` (a `ValueError`) names the field or the line. `verify_feed` returns a `Verification` with `ok`, `problems`, `head`, `entries`, `signals`, `open_signals`, `closed`, `notes`.
