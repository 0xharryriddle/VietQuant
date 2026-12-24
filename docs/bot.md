# Telegram bot

`vietquant bot telegram` runs a chat bot that operates VietQuant's trading sessions and research from Telegram. From a phone you start and stop paper (or testnet) sessions, read P&L, positions, open orders, fills, markouts, latency and lead-lag, pause a session with the kill switch, change bounded strategy parameters, run a live A/B test of one parameter, and start research jobs (`ask`, recipes, the session audit, an order-flow study of the recording) whose results come back as messages and files.

The bot is a process you run on your own machine or server. It talks to Telegram's Bot API with long polling over HTTPS (standard library only, no new dependency), so no port is opened and no webhook is needed. Paper sessions use live mainnet market data with simulated fills: their results are simulations, not live execution.

Only Telegram is built. The command core (`vietquant.bot.core.Bot`) talks to a small `Transport` protocol, so a Discord transport can be added later without changing the commands; it does not exist yet.

## Set up

1. In Telegram, ask [@BotFather](https://t.me/BotFather) for a new bot (`/newbot`) and copy the token it gives you. The token is a password for the bot: keep it in an environment variable or an env file outside the repository, never in a config.
2. Put it in an env file (mode 600, git-ignored):

    ```bash
    echo 'VQ_TELEGRAM_TOKEN=123456:ABC…' >> .env && chmod 600 .env
    ```

3. Learn your Telegram user id: start the bot in setup mode, send it `/whoami`, and stop it with `Ctrl-C`. In setup mode the bot answers only `/whoami` and `/start` with the sender's ids and does nothing else.

    ```bash
    vietquant bot telegram examples/bot/telegram.json --env-file .env --setup
    ```

4. Send `/start` to your bot once from every account that should get messages: Telegram lets a bot write only to users who started it (otherwise the Bot API answers `chat not found`). Copy [`examples/bot/telegram.json`](https://github.com/0xharryriddle/VietQuant/blob/main/examples/bot/telegram.json) and replace `123456789` in `users` with your id. Check it, then run the bot:

    ```bash
    vietquant bot check my-bot.json --env-file .env --online   # validates configs, calls getMe
    vietquant bot telegram my-bot.json --env-file .env
    ```

`bot check` without `--online` makes no network call. The example session `xv` is the cross-venue maker of [paper trading on live feeds](cross-venue.md#paper-trading-on-live-feeds): Hyperliquid BTC and ETH quoted from Binance USD-M, with the venues' own tick, lot and fee rules.

To keep the bot running after you log out, run it in [Docker](#docker) or under a supervisor (`systemd`, `launchd`). `SIGINT` and `SIGTERM` stop it cleanly: every running session cancels its orders and closes its recording first, then the shutdown notice is queued (never awaited), and the updates already handled are confirmed to Telegram so that a restarted bot does not run them again.

Sessions that were running when the bot stopped without being told to stop them (a `docker stop`, an image update, a crash, a reboot) start again when it comes back, for the minutes they had left and with the parameters set from the chat, and the alert chats are told so, including that paper accounts begin empty and which A/B test was cut short. A session that is **held** stays down: one paused (`/pause`, `/killall`, `/flatten`, or a kill switch that tripped by itself) or stopped from the chat (`/stop`) is neither resumed nor started by `autostart` after a restart, until someone runs it with `/run` (`/resume` ends a pause while the session runs). The online message lists held sessions. A session that ended by itself (its minutes ran out, a crash without a kill) is started again by `autostart` as before, and a live session is never started again on its own. A session whose kill-switch state file is missing (a `state_dir` that was not kept) while its broker reports positions or open orders is not started by a restart or `autostart` either: it is held paused until a person checks the account and runs it. See [Operating the bot](#operating-the-bot).

## Docker

The `bot` target of the repository's `Dockerfile` is an image for the bot alone, and `docker-compose.bot.yml` runs it:

1. Put the bot config in a directory of its own, for example `~/vq-bot/bot.json`. Set your user id in `users` and `"state_dir": "/data/bot"`. Name session configs by their path in the image (`/app/examples/live/paper_cross_venue_maker.json`) or put them next to `bot.json`. Make the files readable by the container (`chmod 644`).
2. Add the token and the directory to the `.env` file next to `docker-compose.bot.yml`, then start the bot:

    ```bash
    echo 'VQ_TELEGRAM_TOKEN=123456:ABC…' >> .env
    echo "VQ_BOT_CONFIG_DIR=$HOME/vq-bot" >> .env
    docker compose -f docker-compose.bot.yml up -d --build
    ```

3. `docker compose -f docker-compose.bot.yml logs -f` follows the log (`Ctrl-C` leaves the bot running); `docker compose -f docker-compose.bot.yml down` stops it and keeps the data volume.

Compose reads only `VQ_TELEGRAM_TOKEN` and `VQ_BOT_CONFIG_DIR` from `.env`; other secrets in that file do not reach the container. The token is an environment variable of the container, so anyone who may run `docker inspect` on this machine can read it. To avoid that, keep the token in a file (mode 600) and mount it as a secret instead: set `VQ_TELEGRAM_TOKEN_FILE` to the file's path inside the container (any `token_env` works the same way with `_FILE` appended). Compose cannot create a secret from an environment variable for a read-only container, so this needs a token file on the host, or Docker Swarm or Kubernetes secrets.

What the image and the compose file do:

- **Small image.** The bot needs only the `live` extra (`websockets`, `msgpack`) and the `vietquant-agents` distribution (no third-party dependencies; the `/ask`, `/recipes`, `/recipe` and `/study` jobs run its commands), so the image skips the data stack of the API server image: 273 MB against 997 MB, measured with `docker image ls` on 2026-12-15 (linux/arm64). Dependencies come from `uv.lock` in their own layer, so a code change rebuilds in seconds, and the bytecode is compiled at build time so imports stay fast on the read-only filesystem.
- **Locked down.** Non-root user (uid 10001), read-only root filesystem, `/tmp` in memory, all capabilities dropped, `no-new-privileges`, at most 256 processes and 1 GB of memory, and no open port: the bot only makes outbound HTTPS and WebSocket connections. The config directory is mounted read-only, so its files must be readable by uid 10001 (`chmod 644`; `bot.json` holds user ids, not secrets).
- **Emergency stop.** `SIGUSR1` pauses every running session, as `/killall`, and the bot keeps running: `docker compose -f docker-compose.bot.yml kill -s USR1 bot` (or `kill -USR1 <pid>`). A session's request file `state_dir/killswitch/<session>.kill` also pauses it: create it with any reason as its content. A `testnet` or `live` session also watches the request file `vietquant live kill CONFIG` creates next to its node config (`vietquant-kill-<name>`, or `vietquant-kill` for a config without a `name`) and the directory-wide `vietquant-kill` there, so `vietquant live kill CONFIG [--reason TEXT]` pauses it from a shell within the config's `killswitch.poll_s`. In the Docker setup the config directory is read-only inside the container: run that command on the host, against the directory that is mounted, or create the session's request file in `state_dir`.
- **Clean stops.** `init: true` reaps the research jobs' processes, and `stop_grace_period: 60s` leaves time to cancel orders and close recordings. The sessions stop first (at most 30 s), then the jobs (10 s), and the transport sends the queued messages for up to 5 s; Telegram being slow or down delays none of it. With one paper session running, `docker stop` took 2.4 s and the container exited with code 0 (2026-12-10, before the notice was moved behind the sessions).
- **Health.** `vietquant bot health /config/bot.json` is the image's health check: the bot writes `heartbeat.json` every 15 s, and the check fails when the heartbeat is older than 60 s (a stuck event loop), when a running session's market data has been silent for more than `--max-silence` (600 s by default: dead feeds with a live loop), or when no long poll has come back for two poll timeouts plus a minute (Telegram unreachable). A refused token ends the process with exit code 2, so `restart: unless-stopped` retries it and `docker ps` shows it. Docker marks the container unhealthy and does not restart it for that; the alerts below are what tell you.
- **DNS outages.** A resolver can fail for hours while open connections keep working (Docker Desktop's answered no lookup for 65 hours during a paper run on a laptop, 2026-12-11 to 2026-12-14); a feed that drops then cannot reconnect and alerts cannot reach Telegram. The bot remembers the last good address of every host it looked up, and while a lookup fails with a temporary resolver error it connects to that address and logs `DNS lookup of … failed`. TLS still checks the host name, so an address that has moved fails instead of reaching another server. A host that sleeps pauses the bot with it: unattended runs need a machine that stays awake.
- **Memory.** The image sets `MALLOC_ARENA_MAX=2`, so glibc does not keep one malloc arena per thread of the bot, and `MALLOC_MMAP_THRESHOLD_=65536`, so the buffers of the compressed recordings go back to the system instead of leaving holes in the heap. With it the heap of four sessions stayed at 34 MiB for two hours; without it, it grew to 73 MiB beside it on the same feeds.
- **Bounded disk.** Recordings (about 30 MB an hour for the example session on two venues) are deleted oldest first once they pass `recordings_max_gb` (20 GB by default), checked every 10 minutes: runs of sessions that are not running go first, then the closed UTC-day folders of running sessions (today's folder is never touched); free space under `state_dir` is checked every minute and `alerts.min_free_gb` (2 GB) raises an urgent alert, repeated hourly, with a message when it recovers; a recorder write that fails on a full disk trips the session's kill switch and the alert carries the error text (`No space left on device`). Only the newest 100 research job folders are kept, a user may have 2 research jobs queued or running and the queue holds at most 20; logs rotate at 5 × 10 MB; the audit log rotates whenever it passes 20 MB and keeps one old file.
- **Measured.** One paper session (Hyperliquid BTC and ETH quoted from Binance USD-M, about 1 000 to 1 700 market messages a second) used 52 to 56 MiB of memory and 18 to 30 % of one CPU core in the container (`docker stats`, Docker Desktop on an Apple M-series laptop, 2026-12-10). A session keeps its last 20,000 finished orders (twice `run.retain_orders`), so memory grows for the first hours and then levels off: 200,000 simulated orders of the same maker took a node from 49 MB to 107 MB, 99 MB of it reached after 25,000 orders. Four such sessions in one container levelled off at 404 MiB of process memory, or 481 MiB in `docker stats`, after eight hours and 366,000 orders (2026-12-24). The threshold above and smaller order records came after that; side by side for two hours they took 43 MiB off 271 MiB.

## Commands

Every user has a role. A **viewer** reads, a **trader** also runs, stops, pauses, tunes and tests sessions, and an **admin** may also start a live session (which needs the live gates below).

Re-arming a kill switch is a permission apart from the roles: the users in `rearm_users` (by default the admins) may re-arm any session, and a trader may also re-arm a paper session. `/resume`, and `/run` of a session whose switch is still armed (paused, or tripped by itself, then stopped), are re-arms. `rearm_users` grants nothing else: a viewer listed there (a risk officer) can re-arm a session but not start, tune or trade it. A re-arm appends who did it to `state_dir/killswitch/<session>.audit.jsonl` and syncs the file before it clears anything; if the line cannot be written, the session stays paused and the command fails.

| Command | Role | What it does |
|---|---|---|
| `/start`, `/help`, `/whoami`, `/ping` | viewer | Greeting and role, the command list, your user and chat ids, uptime with the event-loop lag and message counters |
| `/sessions` | viewer | Every configured session with its mode, state and P&L |
| `/status [session]` | viewer | One line per fact: state and uptime, net P&L (and per unit of turnover), fees, drawdown, fills and the age of the last one, message rate, feed delay per venue with the age of its data (⚠️ when it is older than `alerts.silence_s`), a warning when the machine's clock is behind a venue's, the kill switch, positions, the running A/B test. A held session says so |
| `/pnl`, `/pos`, `/orders`, `/fills [n]` | viewer | P&L breakdown, positions with the share of their limit used, open orders, recent fills |
| `/markouts` | viewer | Per instrument: the edge at the fill and the 1, 10 and 60 s markouts with their t-statistics |
| `/latency` | viewer | Feed delay per venue, order acknowledgement time and loop lag as p50/p90/p99/max, messages per second |
| `/lead` | viewer | Correlation of the reference venue's mid move with the traded venue's mid move 0 to 2 s later |
| `/params` | viewer | Every tunable parameter of every strategy, and the bounds the chat may set |
| `/chart` | viewer | The equity curve as a PNG |
| `/dash [session]`, `/dash off` | viewer | A status message that edits itself every `reports.dashboard_s` seconds for up to 6 hours, while the session runs |
| `/alerts on`, `/alerts off` | viewer | Mute or unmute alerts in this chat (the kill switch and errors always come through) |
| `/run session [minutes]` | trader | Start a session (and release it if it was held); a non-paper session asks for confirmation. A session whose kill switch is armed starts only for a user with the re-arm permission, and the re-arm is audited. A session started by hand begins with the config's parameters: it forgets the values saved from earlier `/set` commands (only a restart of the bot applies them again) |
| `/stop session` | trader | Stop: cancel orders, close feeds, save the recording. The session is held: a restart does not start it again |
| `/pause [session]`, `/killall` | trader | Trip the kill switch of one or every session: cancel the open orders (see *Pause is the kill switch* for what a broker's `cancel_all` reaches) and refuse new ones; positions stay. The session is held paused across restarts |
| `/resume [session]` | re-arm permission | Re-arm the kill switch (asks for confirmation, audited) and release the hold |
| `/flatten [session]` | trader | Pause, then, after the cancels, close every position with reduce-only IOC orders (asks for confirmation). Only on a broker that enforces reduce-only (`ProviderInfo.reduce_only`): elsewhere the session is paused and the reply says the positions were not closed. A session whose config flattens on every kill flattens once |
| `/set [session[:strategy]] param value` | trader | Change a parameter inside the bounds of the config (asks for confirmation) |
| `/ab [session] param A B [block minutes] [blocks] [key=value …]`, `/ab status`, `/ab stop` | trader | Live A/B test of two values of one parameter, read with always-valid statistics (asks for confirmation); options and reading: [A/B testing](#ab-testing) |
| `/price COIN` | viewer | Hyperliquid book, funding and open interest, Binance USD-M best bid and ask, mark and funding, and the mid difference in bps |
| `/ask question`, `/recipes`, `/recipe name` | viewer | Research jobs: a [Research Card](ask.md) for a question (sent as text and HTML), the recipe list, one recipe |
| `/audit [session]` | viewer | [Audit](live.md#replay-and-recording) the session's newest finished recording (also from before a restart) against the venue rules and the config's limits |
| `/study [session] [coin]` | viewer | [Order-flow study](crypto-alpha.md) of the newest finished recording, with the reference venue as `--ref` |
| `/jobs`, `/cancel n` | viewer, trader | Research jobs and their state; cancel one |

The session argument may be left out when only one session is configured, or only one is running.

## Screens and buttons

Every monitoring command answers with a screen and a keyboard under it: Refresh, P&L, Positions, Latency, Markouts, Chart, Orders, Fills and Parameters, plus Run, Pause, Resume and Stop for traders. A screen button edits the same message in place, so one message serves as a small app; the Chart button sends the P&L curve as a new photo. `/start` and `/sessions` list the sessions as buttons. Screens use short lines with icons instead of wide tables, keep tables narrow enough for a phone, and fold explanations of the numbers into a collapsed quote that opens on a tap. Clock times are in the config's `timezone`.

Output captured on 2026-12-10 from the bot run against a loopback stand-in for the Bot API (`tests/fake_telegram.py`), with the example session on live mainnet feeds and `"lang": "vi"` (the Telegram markup is shown as sent; buttons are not shown):

```text
/status
🟢 <b>xv</b> · paper · đang chạy · ⏱ 0m22s
⚪ <b>0.00 USD</b> ròng · - bps/doanh số
💸 phí 0.00 · 📉 sụt giảm 0.00 (tối đa 0.00)
🔁 0 lệnh khớp · doanh số 0 USD
📡 Độ trễ feed p50: Binance 28 ms · Hyperliquid 304 ms
⚡ 242 tin/giây (đỉnh 2 150)

/latency
⏱ <b>xv</b> · Độ trễ (ms)
<pre>               p50  p90  p99  max
─────────────  ───  ───  ───  ───
Binance         29   39   49  426
Hyperliquid    304  439  466  466
xác nhận lệnh  201  203  203    -
vòng lặp         1    -    3    3</pre>⚡ 292 tin/giây (đỉnh 2 150) · 11 550 sự kiện · vòng lặp 1 ms<blockquote expandable>…</blockquote>
```

Feed delay is receipt time minus the venue's stamp, so it includes the offset between the machine's clock and the venue's (see [a slow clock](#a-slow-host-clock)). The paper venue of the example config answers orders after 100 ms each way, which is the 200 ms acknowledgement.

## What the numbers mean

Jeff Yan describes the graphs he watched while running high-frequency trading in production in a thread on latency ([thread](https://threadreaderapp.com/thread/1649770610711580672.html), [other threads](https://threadreaderapp.com/user/chameleon_jeff)): the delay of the feed against the matching engine's timestamps, the round trip of orders and cancels, and the message rate drawn over both, so that a delay that rises with the message rate shows a system that is too slow while a delay that rises alone shows an overloaded exchange. He also recommends testing strategy changes live with A/B tests and knowing where the edge comes from. The bot's views follow that:

- **Feed delay** (`/latency`): `ts_init − ts_event` of every market event per venue, over the last 5 minutes (at most 4096 events per venue), with the age of the venue's newest data. It includes the clock offset between your machine and the venue, so compare it over time rather than read it as an absolute. The message rate is measured up to now, so a feed that died reads 0 and its data age grows.
- **Order acknowledgement**: time from `submitted` to the venue's first answer.
- **Loop lag**: how late the bot's 250 ms timer fires. A busy event loop delays everything else; one alert per bot (not per session) fires above `alerts.loop_lag_ms`, for the worst lag since the last check.
- **Edge at the fill and markouts** (`/markouts`): for each fill, the mid when the fill was heard minus the fill price (for a buy; the opposite for a sell) in bps, and the same at 1, 10 and 60 s later. Edge at the fill minus a markout is what the market took back: adverse selection. The t-statistic says whether a mean is distinguishable from zero.
- **Lead-lag** (`/lead`): from both mids sampled every 250 ms over the last 10 minutes, the correlation of the reference's move with the traded instrument's move 0 to 2 s later. The bot waits for a minute of samples and prints the level under which a correlation is noise (2/√n).
- **A/B test** (`/ab`): the parameter alternates between A and B in randomised pairs of adjacent blocks and the result is read with statistics that stay valid however often you look; see [A/B testing](#ab-testing).

## A/B testing

`/ab` follows Jeff Yan's case for live experiments next to simulation ([thread of 15 May 2023](https://threadreaderapp.com/thread/1658249121520832512.html), re-read 2026-12-11): "your result also includes your market impact", but "it's extremely easy to mess up the setup statistically and trick yourself". He asks for control and test groups kept as segregated as possible, for priors on the size of the effect, and for a meta-model fitted over a series of results. This section says how the bot designs the test, what it computes, what looking at the result early does to it, and how to read the screen.

### Design

- **Randomised pairs of adjacent blocks.** The two values of one parameter run in blocks of `block minutes`. Block `2k` and `2k+1` form pair `k`: one block of A and one of B, in an order drawn from the test's seed (shown when the test starts, so the schedule can be reproduced). The first quarter of each block (at most 30 s) is a washout and is not measured. With an odd number of blocks the last block has no partner and is left out of the analysis.
- **What each block keeps.** The equity change, fills, turnover, the value of the markouts that matured after `markout_s` = 10 s (the mid then, minus the fill price, times the quantity, signed by side) and the fees. The bot's washout is at least 15 s, longer than the markout horizon, so the markouts counted in a block come from fills made while its own value was set. The block also keeps the realised volatility of the traded mid (square root of the sum of squared 250 ms returns), which only CUPED uses.
- **Primary outcome: the paired difference** `d_k = y_A,k − y_B,k` of the two blocks of pair `k`. `y` is the block's equity change in USD (`outcome=pnl`, the default) or, with `outcome=markout`, the markout-adjusted P&L per notional, `(markout value − fees) / turnover × 10⁴` in bps. A pair in which a block has no turnover has no bps value: it is dropped, counted and shown on the screen. That conditions on trading, so an arm that fills less can look better per notional; the USD outcome sees the fill rate.
- **Why pairs.** If the order inside a pair is random, drift (a trend in volatility, inventory carried over from the block before) enters `d_k` with the sign of the order, so it averages out: `E[d_k]` is the effect of A over B. A fixed A-then-B order would put the whole drift into the estimate. Under the sharp null, with no effect on any block, `d_k` is also symmetric around zero whatever the shape of the blocks' P&L, which is what makes the sign test below valid.
- **Statistic.** `stat=mean` (default) tests the mean of `d`; `stat=median` tests its median with a sign test. Both report the median and the 10 % trimmed mean of `d` next to the main result, descriptively.
- **CUPED** (`cuped=on`): each pair's `d_k` is adjusted with the difference of the two blocks' *previous-block* realised volatility `z_k`, a covariate the treatment of this block cannot touch. The coefficient is fitted only on earlier pairs and is 0 until 5 pairs exist.
- **Stopping.** The test ends after its blocks, at `/ab stop`, or, with `auto=on`, after the first complete pair (at least 4) whose confidence sequence excludes 0, or, when `effect=` is given, lies inside `(−effect, +effect)`. The parameter returns to its earlier value whichever way it ends.

### Statistics

With `n` complete pairs, `d̄` and `s` the mean and sample sd of `d`:

```text
mixture likelihood ratio   Λ_n = (1 + n τ²)^(-1/2) · [ Q / (Q − τ² S² / (1 + n τ²)) ]^(n/2)
                           Q = Σ d_k²,   S = Σ d_k,   τ = 0.5 (prior sd of the effect, in sd units)
always-valid p-value       p_n = min( 1, min_{m ≤ n} 1 / Λ_m )
confidence sequence        d̄_n ± r_n,  r_n² = v (K − 1) / (1 − K / c),  v = (n−1) s² / n,
                           c = 1 + n τ²,  K = (√c / α)^(2/n)   (the whole line while K ≥ c)
minimum detectable effect  MDE = (z_(1−α/2) + z_(1−β)) · s / √n        (exact t version also shown)
pairs for effect δ         n = ((z_(1−α/2) + z_(1−β)) · s / δ)²        (fixed horizon, 80 % power)
CUPED                      d_k − θ_k z_k,  θ_k = Σ_(j<k) z_j d_j / Σ_(j<k) z_j²
```

- **Where `Λ_n` comes from.** It is the mixture likelihood ratio of Johari, Pekelis & Walsh (their Eq. 7, mixing distribution on the effect) with the variance integrated out under the right Haar prior, the Bayes factor of Grünwald, de Heide & Koolen ("Safe testing", Sec. 4.3, who note that Lai 1976 proposed the same construction with other priors on the effect). Because it is the likelihood ratio of the data with the scale divided out, it is a nonnegative martingale under the null for every sd, and Ville's inequality gives `P(sup_n Λ_n ≥ 1/α) ≤ α` for Gaussian `d`. `msprt_gaussian` is the known-variance mixture of Johari et al.; its confidence sequence is Howard, Ramdas, McAuliffe & Sekhon's two-sided normal-mixture boundary (their Eq. 14). The code checks the closed form of `Λ_n` against numerical integration over the scale and the effect (`tests/test_ab_sequential.py`).
- **Always-valid p-value** `p_n` is Johari et al.'s Theorem 1 for this test: reject at level `α` whenever you like, and the false-positive rate stays at most `α`. The **confidence sequence** is the running intersection of the sets of means the test has not rejected (their Proposition 1); it excludes 0 exactly when `p_n ≤ α`. It is the whole line for the first few pairs and narrows as pairs come in; with the default `τ` it is informative from about 7 pairs.
- **Sign test** (`stat=median`, and the sign `p` shown on every screen): each pair is a trial that succeeds when `d_k > 0`; under the sharp null the success probability is ½ by the randomisation. A Beta(1, 1) mixture of the Bernoulli likelihood ratio gives `Λ_n = B(1 + k, 1 + n − k) · 2ⁿ`, the same running-minimum p-value, and a confidence sequence for the median from order statistics. It needs no shape assumption and costs power: see the table.
- **MDE and forecast.** `MDE` is the smallest mean difference a fixed-horizon paired *t*-test with `n` pairs detects with 80 % power, from the observed sd of `d`; the screen shows it for the pairs so far and for the planned number of pairs. "To see δ" is `sequential_horizon`: the number of pairs at which the test above would stop if the mean and sd stayed at δ and the observed sd. `δ` is `effect=` when given, otherwise the mean seen so far (labelled "seen so far"; the mean of a few pairs is itself noisy, so read it as a scale and not as a promise). The time left is that many blocks times the block length.
- **Selection counts.** Every finished test is also a trial of a [Study](studies.md#live-ab-tests-from-the-bot), so choosing the best of many tests is deflated like any other search; the always-valid `p` of one test says nothing about the best of fifty.

Fixed-horizon planning on its own (`vietquant.stats.sequential`, run on 2026-12-11 with `uv run python -c …`):

```text
mde_paired(100, 1.0)                        0.2802   # (1.96 + 0.8416) / 10, the textbook value
mde_paired(12, 1.0) / (…, exact=True)       0.8087 / 0.8887
sample_size_paired(0.5, 1.0, exact=False)   32       # ceil((2.8016 / 0.5)²)
sample_size_paired(0.5, 1.0)                34       # exact t; power at 34 pairs: 0.8078
sample_size_paired(0.6, 1.0)                24
```

### What peeking does

A fixed-horizon *t*-test read after every pair and stopped the first time `|t|` passes its 5 % critical value rejects a true null far more often than 5 %; the mixture test does not. Simulated pair differences with standard deviation 1, 60 pairs per run, 4 000 runs, seed 2026 (2026-12-11, `uv run python script.py` with the script below):

```python
import math, random, statistics
from vietquant.stats.sequential import cuped_predictable, msprt_sign, msprt_t, t_quantile

N, RUNS, rng = 60, 4000, random.Random(2026)
crit = {n: t_quantile(0.975, n - 1) for n in range(2, N + 1)}

def stop_naive(x):  # the fixed-horizon t-test, read after every pair from the fifth
    s = q = 0.0
    for n, v in enumerate(x, 1):
        s += v
        q += v * v
        if n >= 5:
            m = s / n
            sd = math.sqrt((q - n * m * m) / (n - 1))
            if sd > 0 and abs(m / (sd / math.sqrt(n))) > crit[n]:
                return n

for effect in (0.0, 0.6):  # true mean difference in units of the difference's sd
    runs = [[rng.gauss(effect, 1.0) for _ in range(N)] for _ in range(RUNS)]
    for name, rule in (("naive t, peeking", stop_naive),
                       ("msprt_t", lambda x: msprt_t(x).rejected_at),
                       ("msprt_sign", lambda x: msprt_sign(x).rejected_at)):
        stops = [s for s in map(rule, runs) if s is not None]
        print(f"effect {effect}: {name:17s} rejects {len(stops) / RUNS:.3f}, "
              f"mean stop at pair {statistics.mean(stops):.1f}")

# CUPED with a coefficient fitted on earlier pairs only; z is a randomised covariate difference
hits, ratios = 0, []
for _ in range(RUNS):
    z = [rng.gauss(0, 1) for _ in range(N)]
    d = [1.2 * zi + rng.gauss(0, 0.6) for zi in z]  # no treatment effect; rho^2 = 0.8
    fit = cuped_predictable(d, z)
    ratios.append(fit.variance_ratio)
    hits += msprt_t(fit.adjusted).rejected_at is not None
print(f"CUPED, no effect: rejects {hits / RUNS:.3f}, variance ratio {statistics.mean(ratios):.2f}")
```

```text
effect 0.0: naive t, peeking  rejects 0.291, mean stop at pair 18.3
effect 0.0: msprt_t           rejects 0.023, mean stop at pair 27.6
effect 0.0: msprt_sign        rejects 0.022, mean stop at pair 19.5
effect 0.6: naive t, peeking  rejects 0.998, mean stop at pair 13.5
effect 0.6: msprt_t           rejects 0.954, mean stop at pair 27.7
effect 0.6: msprt_sign        rejects 0.784, mean stop at pair 30.3
CUPED, no effect: rejects 0.016, variance ratio 0.28
```

Read: with no effect, peeking at every pair from the fifth makes the ordinary test claim a difference in 29 % of tests; `msprt_t` and `msprt_sign` stay under 5 % (2.3 % and 2.2 %, conservative as a mixture test is). With a true effect of 0.6 sd, the peeking test and the mixture test both find it, but only the mixture test's answer is trustworthy. The price of validity: the mean stopping pair is 27.7 against 13.5 for the (invalid) peeking test, and the sign test finds the effect in 78 % of runs against 95 % for `msprt_t`. For comparison, a fixed-horizon test planned for 80 % power at 0.6 sd would have used 24 pairs and nothing else; it cannot stop earlier or later without losing its guarantee. CUPED with a coefficient learned from earlier pairs cut the variance of the differences to 28 % when 80 % of it came from the covariate (the ideal is 20 %), and kept the false-positive rate at 1.6 %.

### Reading the screen

Rendered on 2026-12-11 by `ab_view` from the script below (synthetic P&L: A is worth +9 USD a block over B, noise sd 6 USD, a drift of 0.5 USD a block; the Telegram markup is shown as sent, and the explanation under the numbers is folded):

```python
import random
from decimal import Decimal as D
from vietquant.bot.sessions import ABTest
from vietquant.bot.views import UI, ab_view

test = ABTest("xv", ("xv-btc",), "half_spread_bps", (D(2), D(4)), {}, 600, 30, 24, seed=7, target=2.0)
rng = random.Random(3)
for i, arm in enumerate(test.schedule):
    pnl = 0.5 * i + (9.0 if arm == 0 else 0.0) + rng.gauss(0, 6.0)  # A is worth +9 USD per block
    test.results.append({"arm": arm, "pnl": pnl, "fills": 12, "turnover": 3000.0})
    if len(test.results) in (12, 24):
        print(ab_view(test, UI("en")), "\n")
```

```text
🧪 <b>xv</b> · A/B half_spread_bps
block 24/24 × 10 min · washout 30 s
<pre>   value   n     USD    sd     bps
─  ─────  ──  ──────  ────  ──────
A      2  12  +14.75  3.93  +49.17
B      4  12   +4.28  5.58  +14.28</pre>A − B = <b>+10.47</b> USD per block (paired, mean)
12 pairs · always-valid p <b>0.023</b> · 95% sequence [+1.87, +19.07]
✅ Significant: A is better · may stop
Median: +8.84 · trimmed 10% +10.55 · sign p 0.038
MDE 6.35 (12 pairs)
To see 2.00 (target): ≈129 pairs (left 39.0 h)
<blockquote expandable>…</blockquote>
```

- The arm table is per block: the value, how many blocks, the mean P&L, its sd and the P&L per unit of turnover. It is descriptive; the test is on the line below it.
- `A − B = +10.47 USD per block (paired, mean)` is `d̄`. Positive means A earned more (for `outcome=markout`, A has the higher markout-adjusted bps).
- `always-valid p` and the `95% sequence` are valid at this very moment and at every earlier or later one, so you may open `/ab status` as often as you like. While the sequence still contains 0, the screen says `⏳ Not enough evidence yet`; when it excludes 0 it says `✅ Significant: A is better · may stop`. When `effect=` is set and the sequence lies inside `(−effect, +effect)`, it says `🛑 No difference as large as … : consider stopping`.
- `Median`, `trimmed` and `sign p` are the robust view. If the mean is significant but the median and the sign `p` are not, a few large blocks drive the result.
- `MDE 6.35 (12 pairs)` is what these pairs could have detected; a second figure appears while pairs remain in the plan. `To see 2.00 (target): ≈129 pairs (left 39.0 h)` is the forecast above.
- `CUPED: variance ×r` appears when CUPED is on (`r` is the variance of the adjusted differences over that of the raw ones); `⚠️ n pair(s) dropped` when a markout pair had no turnover; the last line says which study trial the finished test became.

### Options

`/ab [session] param A B [block minutes] [blocks]` still works as before: 10-minute blocks, 12 blocks, pnl outcome, mean statistic, no auto-stop. Add `key=value` words anywhere after the command; the bot accepts only these keys, each once, with bounded values, and answers with the usage line otherwise. The confirmation message repeats the design and, when `effect=` is given and the session already ran an A/B test with the same outcome, the number of pairs that effect needs at that test's sd.

| Key | Values | Meaning |
|---|---|---|
| `outcome` | `pnl` (default), `markout` | USD per block, or markout-adjusted bps per notional |
| `stat` | `mean` (default), `median` | Gaussian mixture test of the mean, or the distribution-free sign test |
| `alpha` | 0.001 … 0.2 (default 0.05) | Level of the always-valid p-value and the sequence |
| `effect` | positive number, in the outcome's unit | The smallest effect worth detecting: drives the forecast and the futility stop |
| `auto` | `on`, `off` (default) | End the test when the sequence excludes 0 (or, with `effect`, lies inside ±effect) |
| `cuped` | `on`, `off` (default) | Adjust each pair with the previous blocks' realised volatility |

### What is recorded

Each finished test, whether it ran out, stopped early or was stopped with `/ab stop`, is appended as one JSON line to `ab_tests.jsonl` in the bot's `state_dir` (design, seed, the per-pair differences, the final p-value, sequence, robust and power figures, and how it ended). With at least two complete pairs it is also recorded as a trial of the [Study](studies.md#live-ab-tests-from-the-bot) `bot-ab-<session>` in `state_dir/experiments.db`. That makes the ledger a table to fit "a meta-model to a series of results" on, as Yan suggests, and the study counts how many tests were run when someone reports the best one.

### Limits

- The mixture test assumes Gaussian differences. In simulation, heavy tails (Student *t* with 3 d.f.) made it conservative, and random order inside the pairs keeps skewed blocks symmetric under the sharp null (`tests/test_ab_sequential.py`); but autocorrelation between pairs, or an arm that changes the *shape* of P&L without changing its mean, is not covered by the guarantee. The sign test needs none of that and is less powerful.
- Pairs are adjacent in time in one market. Inventory carried across blocks and impact that outlasts a washout leak between arms; the washout and the random order reduce this and do not remove it. The two arms never run at the same time, so this is not the segregated design Yan prefers when it is available.
- One test's `p` is valid for that test. Running many tests and acting on the best one needs the study's deflation.
- CUPED's adjusted series has a data-dependent coefficient, so its guarantee is approximate (1.6 % false positives in the simulation above); the covariate is the previous block's volatility, which is only moderately predictive, and CUPED gains nothing when the volatility does not drive P&L.
- Minimum detectable effects and forecasts use the sd measured so far; with a handful of pairs the sd, and so these figures, are themselves uncertain.
- A paper session shows how the strategy behaves against simulated fills and live prices, not live execution; an A/B result in paper says nothing about fills on a venue.

### Sources

Pages read for this section (2026-12-11): Yan's thread above; Johari, Pekelis & Walsh, "Always valid inference: continuous monitoring of A/B tests" ([arXiv 1512.04922](https://arxiv.org/abs/1512.04922), Operations Research 70(3), 2022), the mSPRT, Theorem 1 and Proposition 1; Howard, Ramdas, McAuliffe & Sekhon, "Time-uniform, nonparametric, nonasymptotic confidence sequences" ([arXiv 1810.08240](https://arxiv.org/abs/1810.08240), Annals of Statistics 49(2), 2021), Eq. 14; Grünwald, de Heide & Koolen, "Safe testing" ([arXiv 1906.07801](https://arxiv.org/abs/1906.07801)), Sec. 4.3 (Lai 1976 is cited there and was not read); Deng, Xu, Kohavi & Walker, "Improving the sensitivity of online controlled experiments by utilizing pre-experiment data", WSDM 2013 ([PDF](https://exp-platform.com/Documents/2013-02-CUPED-ImprovingSensitivityOfControlledExperiments.pdf)), Eq. 3 to 5, and the condition that a covariate must not be affected by the treatment. The exact-*t* power and sample size are the standard noncentral *t* calculation, checked in the tests against a simulation and the normal formula.

## Operating the bot

What the bot does on its own, so that an unattended run tells you when something is wrong.

**Alerts** go to `alert_chats`; `/alerts off` mutes the ones marked normal in a chat. Urgent ones (kill switch, a close that cannot be sent, session crash, stalled loop, low disk, a venue silent for 30 minutes or more, a start that failed) ignore the mute.

| Alert | When | Notes |
|---|---|---|
| Kill switch | A session's kill switch trips | Urgent; the reason carries the error text when a handler failed (a full disk shows as `OSError: [Errno 28] No space left on device`) |
| Session ended | A session crashed or finished | Urgent when it crashed |
| Drawdown, rejects, position | `alerts.drawdown_usd`, `drawdown_pct`, `rejects_per_min`, `position_pct` | One per kind and session per `alerts.cooldown_s` |
| An executor's market close waits, goes after a wait, or cannot be sent (urgent) | `alerts.exits` (default `true`) | One per moment and executor, no cooldown; the text names the instrument and the reason |
| Feed delay | p90 of the last 200 delays of a venue (last 5 min) above `alerts.feed_delay_ms` | |
| Silence | A venue sends nothing for `alerts.silence_s`, counting from the start of the session for an instrument that never sent anything | One alert per venue and outage (not per instrument, not per session), again at 5 min, 30 min and 2 h (the last two urgent), and a "data is back after …" message. One instrument silent while its venue talks is its own alert |
| Idle | No order and no fill for `alerts.idle_min` while the feeds are fresh and the session is not killed | A strategy gated on a stale reference, stuck in a breaker, or a paper venue that never fills |
| Loop lag | The worst event-loop lag since the last check is above `alerts.loop_lag_ms` | One for the bot, not one per session |
| Stalled loop | The event loop did not run for `alerts.stall_s` | Sent by a watchdog **thread**, so it goes out while the loop is stuck; it names the line the loop is in (the full stack goes to the log) and a message follows when the loop runs again |
| Disk | Free space under `state_dir` below `alerts.min_free_gb` | Urgent, repeated hourly, with a recovery message |
| Clock | See [a slow host clock](#a-slow-host-clock) | Once a day |

**Delivery.** An ordinary message is tried 5 times. An urgent one is retried with a backoff of at most 60 s for up to 24 hours and is kept in `state_dir/outbox.jsonl` until Telegram has accepted it; a restarted bot sends what is still there. When delivery works again after an outage, one line says how many urgent alerts arrived late and the longest delay. The alert loop never waits for a delivery, so one slow chat does not hold back the others.

**Starting.** A session that fails to start at boot (a venue or the resolver was down) is reported with an urgent message, listed in the online message as not started, and tried again after 30 s, 60 s, … at most every 10 minutes (the message repeats every sixth failure) until it runs, someone holds or starts it, or the bot stops. A kill switch that is still armed is not retried: the session is held paused and the chat is told. With `rules: provider`, the venue rules read at the last successful start are kept in `state_dir/rules.json` and used when the venue cannot be reached, so a start during a DNS outage still works. Only 24/7 crypto rules are cached.

**Restarts.** `/set` values are saved with the running session and applied again after a restart of the bot (not after a `/run`, which starts from the config's parameters and drops the saved values) through the same bounds check as `/set`; a value outside today's bounds is reported and the config's value runs. An A/B test does not resume: the restart message names the one that was cut short. `bot check` and the bot's log warn when a tunable bound is above the session's risk limit: a `max_position` bound above `risk.max_position_by_instrument` or `risk.max_position`, and with `bot check --online` a `quote_size` bound whose notional at today's mid exceeds `risk.max_order_notional`, because a `/set` inside the bounds would then get every order refused.

**Research jobs** run at a lower priority, with an address-space limit (`research.max_memory_mb`) and in their own process group, so a study that loads a large tape cannot starve or out-of-memory the sessions and a timeout or `/cancel` kills the job with everything it started. A job that hits the limit fails with a `MemoryError` in its message: raise the limit or study a shorter recording. The limit is enforced on Linux (the Docker image); macOS refuses `RLIMIT_AS`, so there a job runs without it and its output opens with a `note: memory limit of … MB not applied` line, as it does for any limit the platform refuses.

### A slow host clock

Feed delay is `ts_init − ts_event`: the machine's receive time minus the venue's stamp. A message cannot arrive before it was sent, so a negative delay means the machine's clock is behind the venue's. When the 5th percentile of a venue's delays over the last 5 minutes (at least 50 samples) is below −20 ms, the bot alerts once a day that the clock is behind that venue by at least that much (the figure is minus the percentile) and `/status` shows the same line. Everything that compares local and venue time is off by that amount: feed delay, data age, markouts, and an order's acknowledgement time against the venue's. Sync the clock: macOS `sudo sntp -sS time.apple.com`; Linux `chronyc makestep` or `timedatectl set-ntp true`. A Docker container uses the host's clock, so fix the host (on Docker Desktop, also restart the VM if the clock drifted while the laptop slept). One host whose clock SNTP reported about 140 ms slow showed a median Binance receive delay of about −60 ms before this check existed (the owner's observation; the figures above are the check's, not a calibration).

## Safety

- **Who may talk to it.** Only user ids listed in `users` get an answer; a message from anyone else is ignored and logged. The bot answers in private chats, and in a group only if the group's id is in `group_chats` (a group lets everyone in it read the answers).
- **Confirmation.** `/run` of a non-paper session, `/resume`, `/flatten`, `/set` and `/ab` reply with Confirm and Cancel buttons. Only the user who asked can press them, within `confirm_s` (60 s), and each button works once. Commands that reduce risk (`/pause`, `/killall`, `/stop`) act at once.
- **Buttons are commands.** A control button under a screen (Run, Pause, Resume, Stop) runs the same command as typing it, with the same role check, rate limit, confirmation and audit row; a viewer's screens show no control buttons. A button press counts only from a listed user in a chat where that user may talk to the bot. Telegram does not date a press and keeps one made while the bot is down, so a Run or Resume button of a screen drawn before the bot started counts as an old command (below): the reply asks for Refresh, which redraws the buttons.
- **Other bots' commands.** In a group, `/command@other_bot` is ignored; only commands without a name or with this bot's name run.
- **Old commands.** A command that starts a session or adds risk (`/run`, `/resume`, `/set`, `/ab`) is refused when Telegram dated it more than `stale_command_s` (120 s) before the machine's clock, so messages queued while the bot was down do not run when it comes back; the reply says that either the bot was down or the machine's clock is fast. Commands that only cut risk (`/pause`, `/killall`, `/flatten`, `/stop`) always run, however old they look, so a fast clock cannot block the kill switch. `--drop-pending` discards queued messages at start.
- **One bot per state directory.** The bot holds an exclusive lock on `state_dir/bot.lock` (POSIX `flock`) while it runs. A second bot with the same `state_dir` stops before it starts any session, naming the directory and the process that holds it (pid and host), because both would resume the same sessions and each would get only some of the chat's commands. The operating system drops the lock when the process ends, however it ends (a crash or `docker kill` leaves no stale lock). On a system without `flock` (Windows) nothing is locked.
- **Bounds.** A chat can only change parameters named in the session's `tunable`, inside their `[min, max]`, and the strategy checks the value as its constructor would. A strategy's own `"strategy_id.param"` bounds hold also when the command names no strategy. Numbers with an exponent beyond ±18 are refused. A chat can never upload or edit a config: sessions are fixed in the config file.
- **Live trading** needs three things: `allow_live: true` in the bot config, `--allow-live` on the command line and `VIETQUANT_ALLOW_MAINNET=1` in the environment; then only an admin can `/run`, `/flatten`, `/set` or `/ab` a live session, after confirming. The node's own [live guard](live.md#live-mode-and-its-guard) (the config acknowledgement and risk limits) still applies, and `autostart` never starts a live session.
- **Pause is the kill switch.** `/pause` trips the node's kill switch, which refuses new orders and cancels the open ones: through the broker's `cancel_all` where it has one (on Hyperliquid every open order of the account, on Binance USD-M every symbol with open orders), else only the orders the session knows. Every session's switch is written to `state_dir/killswitch/<session>.json` and its request file is `state_dir/killswitch/<session>.kill` (unless its node config names its own `killswitch` files), so both work even when the config directory is read-only, and the state survives a restart of the bot or the container: `/resume` re-arms it while the session runs; a restart, retry or `autostart` refuses to start a session whose switch is armed (it is held paused and the chat is told), and `/run` by a user with the re-arm permission is the decision that clears it. Next to the state file are the session's audit file (`<session>.audit.jsonl`) and its daily-loss window and protection locks (`<session>.risk.json`), kept across restarts.
- **Records.** Every command, with its outcome (`ok`, `denied`, `stale`, `refused`, `confirmed`, `cancelled`, `ignored`, `error`), is appended to `state_dir/audit.jsonl`. A line that cannot be written is counted (`audit_errors`) and raises an urgent alert at most once an hour; the kill-switch audit of each session is separate and synced. Every session is recorded (`kinds: all`, gzip) under `state_dir/recordings/<session>/<start time>`. `state_dir/runs.jsonl` gets a summary line (net P&L, fees, fills, turnover, kill switch) when a session ends and every hour while it runs, so multi-day comparisons of paper sessions survive restarts.
- **Secrets.** The token is read from the environment, sent only to the Bot API host, and replaced by `***` in every error and log line. Research jobs run as `python -m vietquant …` subprocesses with an allowlisted environment: paths, locale, time zone, temporary folders, the Python and certificate setup, and a fixed list of local VietQuant paths and runtime settings. Broker keys and proxies are omitted by default. `VIETQUANT_ALLOW_MAINNET` and the chat token are never forwarded; list a variable a job needs (a data vendor's key, a proxy) in `research.env`. `api_base` must be `https://` unless it is a loopback address.
- **Rate limits.** Telegram allows about one message a second per chat, short bursts, 20 messages a minute in a group and about 30 a second overall ([Bot FAQ](https://core.telegram.org/bots/faq#my-bot-is-hitting-limits-how-do-i-avoid-this)). The sender paces each chat with a token bucket (burst 3), sends urgent messages first, retries after the `retry_after` of a 429 answer and on network errors (an ordinary message up to 5 tries, an urgent one for a day, see [Operating the bot](#operating-the-bot)), and merges successive edits of one dashboard into the latest (a retry never replaces a newer edit). Each user may send `commands_per_minute` (30) commands a minute.

A chat bot should never be the only way to stop a real trading system: keep `vietquant live kill` and the venue's own tools at hand. For a session, `vietquant live kill CONFIG` (with the config the session runs) pauses it like `/pause`, and a pending request also makes `/run` ask for the re-arm permission. The session keeps its state in `state_dir`, so `live kill CONFIG --status` shows only whether the request file is pending, and `--reset` removes the request but leaves the session paused: `/resume` (while it runs) or `/run` by a user with the re-arm permission re-arms it and removes the request file; the re-arm's line in the session's audit file names the request files it removed. The request files go first: when one cannot be removed, the re-arm fails and the session's state file stays armed.

## Config

```json
{
  "telegram": {"token_env": "VQ_TELEGRAM_TOKEN"},
  "users": {"123456789": "admin"},
  "lang": "vi",
  "timezone": "Asia/Ho_Chi_Minh",
  "state_dir": "~/.vietquant/bot",
  "sessions": {
    "xv": {
      "config": "../live/paper_cross_venue_maker.json",
      "rules": "provider",
      "tunable": {"half_spread_bps": [1, 10], "xv-btc.quote_size": [0.001, 0.05]},
      "max_minutes": 1440
    }
  },
  "reports": {"every_min": 60, "dashboard_s": 15},
  "alerts": {"drawdown_usd": 100, "feed_delay_ms": 2000, "fills": "off"}
}
```

| Key | Default | Meaning |
|---|---|---|
| `telegram.token_env` | `VQ_TELEGRAM_TOKEN` | Environment variable that holds the token |
| `telegram.api_base`, `telegram.poll_timeout_s` | `https://api.telegram.org`, 50 | Bot API server; long-poll timeout (1 to 100 s) |
| `users` | (required) | `{"user id": role}` with the role `viewer`, `trader` or `admin` |
| `rearm_users` | the admins | User ids (listed in `users`) that may re-arm any session's kill switch; a trader may also re-arm a paper session |
| `alert_chats` | traders and admins | Chats that get alerts, reports and session events |
| `group_chats` | none | Groups where listed users may use the bot |
| `lang` | `vi` | `vi` or `en` for messages, screens, buttons and the command menu |
| `timezone` | `Asia/Ho_Chi_Minh` (`vi`), `UTC` (`en`) | IANA time zone of the clock times in screens and fill digests |
| `state_dir` | `~/.vietquant/bot` | Audit log, muted chats, sessions to resume (and held ones, `/set` values), kill-switch files, saved venue rules, run summaries, alert outbox, heartbeat, recordings, job folders and the lock `bot.lock` (relative to the config) |
| `sessions.NAME.config` | (required) | A `paper`, `testnet` or `live` [node config](live.md#node-config-reference), relative to the bot config; `backtest` configs are refused. `NAME` is letters, digits, `_` and `-`, at most 24 characters and 48 bytes in UTF-8 (it goes into button data, which Telegram limits to 64 bytes) |
| `sessions.NAME.rules` | `provider` | `provider`: read each instrument's tick, lot and fees from the venue (`vietquant.adapters.rules.provider_rules`); `config`: use the node config's market profile |
| `sessions.NAME.tunable` | none | `{"param": [min, max]}` for every strategy of the session, or `{"strategy_id.param": [min, max]}` for one |
| `sessions.NAME.autostart`, `record`, `max_minutes` | false, true, none | Start with the bot (not live sessions); record the session; cap on a session's length |
| `reports.every_min`, `reports.dashboard_s` | 60, 15 | Periodic status to the alert chats (0 or null: off); dashboard refresh (at least 5 s) |
| `alerts.drawdown_usd`, `drawdown_pct` | off | Drawdown from the equity peak |
| `alerts.feed_delay_ms` | 2000 | p90 of the last 200 feed delays of a venue |
| `alerts.loop_lag_ms` | 250 | Event-loop lag |
| `alerts.rejects_per_min` | 20 | Order rejections in the last minute |
| `alerts.position_pct` | 90 | Position as a share of its limit |
| `alerts.silence_s` | 30 | A venue (or one instrument of a talking venue) silent this long: one alert per outage, again at 5 min, 30 min and 2 h, then a message when the data is back |
| `alerts.idle_min` | 30 | No order submitted and no fill for this many minutes while the session is not killed and its feeds are fresh (null: off) |
| `alerts.stall_s` | 30 | The event loop is stuck this long: the watchdog thread sends an urgent alert (null: off) |
| `alerts.min_free_gb` | 2 | Free disk space under `state_dir` below this raises an urgent alert (null: off) |
| `alerts.cooldown_s` | 300 | Shortest time between two alerts of one kind |
| `alerts.fills` | `off` | Fill digests every 10 s: `off`, `silent` (no sound) or `on` |
| `alerts.exits` | `true` | Alerts when an executor's market close waits, goes after a wait, or cannot be sent |
| `research.timeout_s`, `research.max_jobs` | 900, 1 | Research job time limit; jobs that run at once (the rest wait) |
| `research.max_memory_mb` | 768 | Address-space limit of a research job (`RLIMIT_AS`, enforced on Linux, not on macOS; null: none); a job also runs at a lower priority (`nice 10`) and in its own process group, killed whole on a timeout or `/cancel` |
| `research.env` | none | Names of further environment variables a research job may read; the chat token is refused |
| `confirm_s`, `stale_command_s`, `commands_per_minute` | 60, 120, 30 | See Safety |
| `allow_live` | false | One of the three live gates |
| `recordings_max_gb` | 20 | Delete the oldest recordings under `state_dir/recordings` beyond this size, every 10 minutes (null: keep all) |

Unknown keys are refused, so a typo fails at start rather than being ignored.

## Python

```python
from vietquant.bot.config import BotConfig
from vietquant.bot.core import Bot
from vietquant.bot.sessions import SessionManager
from vietquant.bot.telegram import TelegramTransport
```

- `BotConfig.load(path, setup=False)` validates a config file.
- `TelegramTransport(token, api_base=..., poll_timeout_s=50, drop_pending=False)`: the poller and sender threads; `send`, `edit`, `answer`, `send_file` and `set_commands` return futures on the event loop.
- `SessionManager(config, allow_live=False, notify=None, node_factory=None, rules_factory=None, provider_factory=None)` owns the sessions: `start` (`rearm_by` names who re-arms an armed switch), `stop`, `pause`, `resume` (`by` names who re-arms), `flatten`, `pause_all`, `kill_armed`, `set_param`, `params`, `held`, `resume_saved` (returns `Resumed` records: minutes left, `/set` values applied again or reset, the A/B test that was cut), `last_recording`, `prune_recordings`, `start_ab`, `stop_ab` (`start_ab` takes `outcome`, `statistic`, `alpha`, `effect`, `auto_stop` and `cuped`). Sessions run on the bot's event loop with `TradingNode.run_live`, so a command reads a session's state between two events without locks. The factories are injection points for tests; `node_factory` gets the arguments of `TradingNode`, including `request_files` (the other kill request files the session watches).
- `SessionMonitor(runtime, pairs=..., limits=..., instruments=...)` subscribes to a node's bus and keeps the statistics behind the views in bounded memory: `pnl()`, `positions()`, `fill_table()`, `latency()`, `lead()`, `alerts(cfg)`.
- `Bot(config, transport, sessions=..., setup=False)`; `await bot.run()` until `await bot.stop()`.
- `CrossVenueMaker.set_param(name, value)` and `params()` are what `/set` calls; another strategy becomes tunable from the chat by defining `TUNABLE`, `params()` and `set_param()`.

## Limits

- The commands were exercised against a loopback stand-in for the Bot API with live market feeds, inside the container too; against Telegram's servers only the connection, the greeting and `getMe` were checked.
- One process, one machine: sessions run in the bot's process, so stopping the bot stops them; they start again when it comes back, with fresh positions in paper mode (a paper account does not survive a restart; `runs.jsonl` keeps the summaries). Every session keeps its kill-switch state file in `state_dir`, and a second bot on the same `state_dir` is refused.
- The alert outbox, the watchdog and the retries were exercised against the loopback stand-in of the Bot API and scripted outages, not against a real Telegram outage.
- The A/B test measures one market's blocks one after another; inventory and market regimes carry over between blocks, and a few blocks give a wide confidence sequence ([limits](#ab-testing)).
- Markouts use the mid when the bot heard the fill; a paper fill is stamped by the paper venue, not by an exchange.
- Discord is not built.
