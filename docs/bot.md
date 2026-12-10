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

To keep the bot running after you log out, run it in [Docker](#docker) or under a supervisor (`systemd`, `launchd`). `SIGINT` and `SIGTERM` stop it cleanly: every running session cancels its orders and closes its recording first, and the updates already handled are confirmed to Telegram so that a restarted bot does not run them again.

Sessions that were running when the bot stopped without being told to stop them (a `docker stop`, an image update, a crash, a reboot) start again when it comes back, for the minutes they had left, and the alert chats are told so. A session stopped from the chat, finished or paused stays that way, and a live session is never started again on its own.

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

- **Small image.** The bot needs only the `live` extra (`websockets`, `msgpack`), so the image skips the data stack of the API server image: 270 MB against 1.01 GB, measured with `docker image ls` on 2026-12-10 (linux/arm64). Dependencies come from `uv.lock` in their own layer, so a code change rebuilds in seconds, and the bytecode is compiled at build time so imports stay fast on the read-only filesystem.
- **Locked down.** Non-root user (uid 10001), read-only root filesystem, `/tmp` in memory, all capabilities dropped, `no-new-privileges`, at most 256 processes and 1 GB of memory, and no open port: the bot only makes outbound HTTPS and WebSocket connections. The config directory is mounted read-only, so its files must be readable by uid 10001 (`chmod 644`; `bot.json` holds user ids, not secrets).
- **Clean stops.** `init: true` reaps the research jobs' processes, and `stop_grace_period: 60s` leaves time to cancel orders and close recordings (the bot needs at most 30 s for the sessions, 10 s for the jobs and 5 s to flush messages). With one paper session running, `docker stop` took 2.4 s and the container exited with code 0.
- **Health.** `vietquant bot health /config/bot.json` is the image's health check: the bot writes `heartbeat.json` every 15 s, and the check fails when the heartbeat is older than 60 s (a stuck event loop) or no long poll has come back for two poll timeouts plus a minute (Telegram unreachable). A refused token ends the process with exit code 2, so `restart: unless-stopped` retries it and `docker ps` shows it.
- **Bounded disk.** Recordings (about 30 MB an hour for the example session on two venues) are deleted oldest first once they pass `recordings_max_gb` (20 GB by default; running sessions are never touched); only the newest 100 research job folders are kept, a user may have 2 research jobs queued or running and the queue holds at most 20; logs rotate at 5 × 10 MB; the audit log rotates whenever it passes 20 MB and keeps one old file.
- **Measured.** One paper session (Hyperliquid BTC and ETH quoted from Binance USD-M, about 1 000 to 1 700 market messages a second) used 52 to 56 MiB of memory and 18 to 30 % of one CPU core in the container (`docker stats`, Docker Desktop on an Apple M-series laptop, 2026-12-10).

## Commands

Every user has a role. A **viewer** reads, a **trader** also runs, stops, pauses, tunes and tests sessions, and an **admin** may also start a live session (which needs the live gates below).

| Command | Role | What it does |
|---|---|---|
| `/start`, `/help`, `/whoami`, `/ping` | viewer | Greeting and role, the command list, your user and chat ids, uptime with the event-loop lag and message counters |
| `/sessions` | viewer | Every configured session with its mode, state and P&L |
| `/status [session]` | viewer | One line per fact: state and uptime, net P&L (and per unit of turnover), fees, drawdown, fills, message rate, feed delay per venue, the kill switch, positions, the running A/B test |
| `/pnl`, `/pos`, `/orders`, `/fills [n]` | viewer | P&L breakdown, positions with the share of their limit used, open orders, recent fills |
| `/markouts` | viewer | Per instrument: the edge at the fill and the 1, 10 and 60 s markouts with their t-statistics |
| `/latency` | viewer | Feed delay per venue, order acknowledgement time and loop lag as p50/p90/p99/max, messages per second |
| `/lead` | viewer | Correlation of the reference venue's mid move with the traded venue's mid move 0 to 2 s later |
| `/params` | viewer | Every tunable parameter of every strategy, and the bounds the chat may set |
| `/chart` | viewer | The equity curve as a PNG |
| `/dash [session]`, `/dash off` | viewer | A status message that edits itself every `reports.dashboard_s` seconds for up to 6 hours, while the session runs |
| `/alerts on`, `/alerts off` | viewer | Mute or unmute alerts in this chat (the kill switch and errors always come through) |
| `/run session [minutes]` | trader | Start a session; a non-paper session asks for confirmation |
| `/stop session` | trader | Stop: cancel orders, close feeds, save the recording |
| `/pause [session]`, `/killall` | trader | Trip the kill switch of one or every session: cancel every open order and refuse new ones; positions stay |
| `/resume [session]` | trader | Re-arm the kill switch (asks for confirmation) |
| `/flatten [session]` | trader | Pause, then close every position with reduce-only IOC orders (asks for confirmation) |
| `/set [session[:strategy]] param value` | trader | Change a parameter inside the bounds of the config (asks for confirmation) |
| `/ab [session] param A B [block minutes] [blocks]`, `/ab status`, `/ab stop` | trader | Live A/B test of two values of one parameter (asks for confirmation) |
| `/price COIN` | viewer | Hyperliquid book, funding and open interest, Binance USD-M best bid and ask, mark and funding, and the mid difference in bps |
| `/ask question`, `/recipes`, `/recipe name` | viewer | Research jobs: a [Research Card](ask.md) for a question (sent as text and HTML), the recipe list, one recipe |
| `/audit [session]` | viewer | [Audit](live.md#replay-and-recording) the session's last recording against the venue rules and the config's limits |
| `/study [session] [coin]` | viewer | [Order-flow study](crypto-alpha.md) of the last recording, with the reference venue as `--ref` |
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

Feed delay is receipt time minus the venue's stamp, so it includes the offset between the machine's clock and the venue's. The paper venue of the example config answers orders after 100 ms each way, which is the 200 ms acknowledgement.

## What the numbers mean

Jeff Yan describes the graphs he watched while running high-frequency trading in production in a thread on latency ([thread](https://threadreaderapp.com/thread/1649770610711580672.html), [other threads](https://threadreaderapp.com/user/chameleon_jeff)): the delay of the feed against the matching engine's timestamps, the round trip of orders and cancels, and the message rate drawn over both, so that a delay that rises with the message rate shows a system that is too slow while a delay that rises alone shows an overloaded exchange. He also recommends testing strategy changes live with A/B tests and knowing where the edge comes from. The bot's views follow that:

- **Feed delay** (`/latency`): `ts_init − ts_event` of every market event per venue, the last 4096 per venue. It includes the clock offset between your machine and the venue, so compare it over time rather than read it as an absolute.
- **Order acknowledgement**: time from `submitted` to the venue's first answer.
- **Loop lag**: how late the bot's 250 ms timer fires. A busy event loop delays everything else; an alert fires above `alerts.loop_lag_ms`.
- **Edge at the fill and markouts** (`/markouts`): for each fill, the mid when the fill was heard minus the fill price (for a buy; the opposite for a sell) in bps, and the same at 1, 10 and 60 s later. Edge at the fill minus a markout is what the market took back: adverse selection. The t-statistic says whether a mean is distinguishable from zero.
- **Lead-lag** (`/lead`): from both mids sampled every 250 ms over the last 10 minutes, the correlation of the reference's move with the traded instrument's move 0 to 2 s later. The bot waits for a minute of samples and prints the level under which a correlation is noise (2/√n).
- **A/B test** (`/ab`): the parameter alternates between A and B in blocks; each pair of blocks is in random order (a seeded shuffle), the first quarter of a block (at most 30 s) is a washout that is not measured, and each block's equity change, fills and turnover are kept. The result is the difference of the mean P&L per block with its standard error and Welch t. Inventory carried from one block into the next adds noise: read |t| < 2 as no difference yet. The parameter returns to its earlier value at the end.

## Safety

- **Who may talk to it.** Only user ids listed in `users` get an answer; a message from anyone else is ignored and logged. The bot answers in private chats, and in a group only if the group's id is in `group_chats` (a group lets everyone in it read the answers).
- **Confirmation.** `/run` of a non-paper session, `/resume`, `/flatten`, `/set` and `/ab` reply with Confirm and Cancel buttons. Only the user who asked can press them, within `confirm_s` (60 s), and each button works once. Commands that reduce risk (`/pause`, `/killall`, `/stop`) act at once.
- **Buttons are commands.** A control button under a screen (Run, Pause, Resume, Stop) runs the same command as typing it, with the same role check, rate limit, confirmation and audit row; a viewer's screens show no control buttons. A button press counts only from a listed user in a chat where that user may talk to the bot.
- **Other bots' commands.** In a group, `/command@other_bot` is ignored; only commands without a name or with this bot's name run.
- **Old commands.** A command that changes something and was sent more than `stale_command_s` (120 s) ago is refused, so messages queued while the bot was down do not run when it comes back. `--drop-pending` discards them at start.
- **Bounds.** A chat can only change parameters named in the session's `tunable`, inside their `[min, max]`, and the strategy checks the value as its constructor would. A strategy's own `"strategy_id.param"` bounds hold also when the command names no strategy. Numbers with an exponent beyond ±18 are refused. A chat can never upload or edit a config: sessions are fixed in the config file.
- **Live trading** needs three things: `allow_live: true` in the bot config, `--allow-live` on the command line and `VIETQUANT_ALLOW_MAINNET=1` in the environment; then only an admin can `/run`, `/flatten`, `/set` or `/ab` a live session, after confirming. The node's own [live guard](live.md#live-mode-and-its-guard) (the config acknowledgement and risk limits) still applies, and `autostart` never starts a live session.
- **Pause is the kill switch.** `/pause` trips the node's kill switch, which cancels every open order at the broker and refuses new ones. For a testnet or live node the switch is also written to the node's state file and survives a restart: `/resume` re-arms it while the session runs, and `vietquant live kill CONFIG --reset` after it stopped.
- **Records.** Every command, with its outcome (`ok`, `denied`, `stale`, `refused`, `confirmed`, `cancelled`, `ignored`, `error`), is appended to `state_dir/audit.jsonl`. Every session is recorded (`kinds: all`, gzip) under `state_dir/recordings/<session>/<start time>`.
- **Secrets.** The token is read from the environment, sent only to the Bot API host, and replaced by `***` in every error and log line. Research jobs run as `python -m vietquant …` subprocesses without the token variable in their environment. `api_base` must be `https://` unless it is a loopback address.
- **Rate limits.** Telegram allows about one message a second per chat, short bursts, 20 messages a minute in a group and about 30 a second overall ([Bot FAQ](https://core.telegram.org/bots/faq#my-bot-is-hitting-limits-how-do-i-avoid-this)). The sender paces each chat with a token bucket (burst 3), sends urgent messages first, retries after the `retry_after` of a 429 answer and on network errors (up to 5 tries), and merges successive edits of one dashboard into the latest. Each user may send `commands_per_minute` (30) commands a minute.

A chat bot should never be the only way to stop a real trading system: keep `vietquant live kill` and the venue's own tools at hand.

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
| `alert_chats` | traders and admins | Chats that get alerts, reports and session events |
| `group_chats` | none | Groups where listed users may use the bot |
| `lang` | `vi` | `vi` or `en` for messages, screens, buttons and the command menu |
| `timezone` | `Asia/Ho_Chi_Minh` (`vi`), `UTC` (`en`) | IANA time zone of the clock times in screens and fill digests |
| `state_dir` | `~/.vietquant/bot` | Audit log, muted chats, sessions to resume, heartbeat, recordings and job folders (relative to the config) |
| `sessions.NAME.config` | (required) | A `paper`, `testnet` or `live` [node config](live.md#node-config-reference), relative to the bot config; `backtest` configs are refused |
| `sessions.NAME.rules` | `provider` | `provider`: read each instrument's tick, lot and fees from the venue (`vietquant.adapters.rules.provider_rules`); `config`: use the node config's market profile |
| `sessions.NAME.tunable` | none | `{"param": [min, max]}` for every strategy of the session, or `{"strategy_id.param": [min, max]}` for one |
| `sessions.NAME.autostart`, `record`, `max_minutes` | false, true, none | Start with the bot (not live sessions); record the session; cap on a session's length |
| `reports.every_min`, `reports.dashboard_s` | 60, 15 | Periodic status to the alert chats (0 or null: off); dashboard refresh (at least 5 s) |
| `alerts.drawdown_usd`, `drawdown_pct` | off | Drawdown from the equity peak |
| `alerts.feed_delay_ms` | 2000 | p90 of the last 200 feed delays of a venue |
| `alerts.loop_lag_ms` | 250 | Event-loop lag |
| `alerts.rejects_per_min` | 20 | Order rejections in the last minute |
| `alerts.position_pct` | 90 | Position as a share of its limit |
| `alerts.silence_s` | 30 | No data for an instrument this long |
| `alerts.cooldown_s` | 300 | Shortest time between two alerts of one kind |
| `alerts.fills` | `off` | Fill digests every 10 s: `off`, `silent` (no sound) or `on` |
| `research.timeout_s`, `research.max_jobs` | 900, 1 | Research job time limit; jobs that run at once (the rest wait) |
| `confirm_s`, `stale_command_s`, `commands_per_minute` | 60, 120, 30 | See Safety |
| `allow_live` | false | One of the three live gates |
| `recordings_max_gb` | 20 | Delete the oldest recordings under `state_dir/recordings` beyond this size (null: keep all) |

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
- `SessionManager(config, allow_live=False, notify=None, node_factory=None, rules_factory=None, provider_factory=None)` owns the sessions: `start`, `stop`, `pause`, `resume`, `flatten`, `pause_all`, `set_param`, `params`, `start_ab`, `stop_ab`. Sessions run on the bot's event loop with `TradingNode.run_live`, so a command reads a session's state between two events without locks. The factories are injection points for tests.
- `SessionMonitor(runtime, pairs=..., limits=...)` subscribes to a node's bus and keeps the statistics behind the views in bounded memory: `pnl()`, `positions()`, `fill_table()`, `latency()`, `lead()`, `alerts(cfg)`.
- `Bot(config, transport, sessions=..., setup=False)`; `await bot.run()` until `await bot.stop()`.
- `CrossVenueMaker.set_param(name, value)` and `params()` are what `/set` calls; another strategy becomes tunable from the chat by defining `TUNABLE`, `params()` and `set_param()`.

## Limits

- The commands were exercised against a loopback stand-in for the Bot API with live market feeds, inside the container too; against Telegram's servers only the connection, the greeting and `getMe` were checked.
- One process, one machine: sessions run in the bot's process, so stopping the bot stops them; they start again when it comes back, with fresh positions in paper mode (a paper account does not survive a restart). Testnet and live nodes keep their kill-switch state file.
- The A/B test measures P&L per block in one market; inventory and market regimes carry over between blocks, and a few blocks give a wide standard error.
- Markouts use the mid when the bot heard the fill; a paper fill is stamped by the paper venue, not by an exchange.
- Discord is not built.
