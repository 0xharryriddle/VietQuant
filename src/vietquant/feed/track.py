"""Realized track record of a signal feed, computed from a price CSV, as a Research Card.

Rules (fixed, so anyone can recompute the numbers from the log and the prices):

* A signal published on calendar date ``D`` is entered at the first close **after** ``D``: it can
  never trade on information from its own day.  ``D`` is the later of the date as written in its
  timestamp and the UTC date of that instant, so an offset west of the exchange (an evening
  post from California on a Tokyo instrument) cannot enter at a close that was already printed.
* It is exited at the first close after ``D + horizon_days``, or, when a ``close`` entry exists,
  after the date of that entry (taken the same way).  A signal with no bar after its entry or
  exit date is *pending* and not counted.
* Signal return is ``exposure * (exit / entry - 1)``; a hit is a return above zero.  No costs,
  slippage, financing or taxes are deducted.
* The equity curve compounds, per bar, the mean of ``exposure * bar return`` over the signals
  held that bar (equal capital per held signal; flat bars add nothing).  Drawdown is measured on it.
* The t-statistic is ``mean / (sample sd / sqrt(n))`` of signal returns; it assumes the signals
  are independent, which overlapping or correlated signals are not.

Price CSV: header ``date`` (or ``timestamp``) plus one column per instrument (wide), or the date
column, ``instrument`` (or ``symbol``) and ``close`` (or ``price``) (long; ``vietquant lab synth``
writes this layout).  Dates are ISO ``YYYY-MM-DD`` (a time part is ignored), strictly ascending
per instrument.
"""

# ruff: noqa: E501  (the translation tables hold whole sentences)
from __future__ import annotations

import csv
import hashlib
import io
import json
import math
from bisect import bisect_right
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

from vietquant.card.meter import Meter
from vietquant.card.model import Metric, ResearchCard
from vietquant.feed.log import FeedError, feed_state
from vietquant.studio.facts import format_value
from vietquant.studio.textcheck import compliance_issues

__all__ = [
    "RULES_VERSION",
    "SignalResult",
    "TrackRecord",
    "compute_track",
    "load_prices",
    "track_card",
]

RULES_VERSION = "vietquant.feed.track/2"  # /2: the date of a timestamp is never before its UTC date
_PRICE_TOLERANCE = 0.01  # a recorded close price further than 1% from the CSV close is flagged


@dataclass(frozen=True)
class SignalResult:
    signal_id: str
    instrument: str
    exposure: float
    entry_date: date
    exit_date: date
    ret: float


@dataclass(frozen=True)
class TrackRecord:
    results: tuple[SignalResult, ...]
    pending: tuple[str, ...]
    signals: int
    hit_rate: float | None
    mean_return: float | None
    t_stat: float | None
    max_drawdown: float | None
    cum_return: float | None
    start: date | None
    end: date | None
    price_mismatches: tuple[str, ...]


def load_prices(path: Path | str) -> tuple[dict[str, list[tuple[date, float]]], str]:
    """Close prices per instrument and the SHA-256 of the file."""
    try:
        raw = Path(path).read_bytes()
    except OSError as exc:
        raise FeedError(f"{path}: cannot read the price CSV ({exc.strerror})") from None
    try:
        rows = list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))))
    except (UnicodeError, csv.Error) as exc:
        raise FeedError(f"{path}: not a readable CSV ({exc})") from None
    columns = list(rows[0]) if rows else []
    when = next((c for c in ("date", "timestamp") if c in columns), None)
    if when is None:
        raise FeedError(f"{path}: the CSV needs a 'date' (or 'timestamp') column and a row")
    series: dict[str, list[tuple[date, float]]] = {}
    long_name = next((c for c in ("instrument", "symbol") if c in columns), None)
    value_col = next((c for c in ("close", "price") if c in columns), None)
    if long_name and value_col:
        pairs = [(r[long_name], r[when], r[value_col]) for r in rows]
    else:
        names = [c for c in columns if c != when]
        if not names:
            raise FeedError(f"{path}: no instrument columns")
        pairs = [(c, r[when], r[c]) for r in rows for c in names if r[c] not in ("", None)]
    for name, day_text, value_text in pairs:
        try:
            day = date.fromisoformat(str(day_text)[:10])
            value = float(value_text)
        except (TypeError, ValueError):
            raise FeedError(
                f"{path}: bad date or price for {name}: {day_text!r}, {value_text!r}"
            ) from None
        if not math.isfinite(value) or value <= 0:
            raise FeedError(f"{path}: {name} {day}: price must be positive and finite")
        bars = series.setdefault(name, [])
        if bars and day <= bars[-1][0]:
            raise FeedError(f"{path}: {name}: date {day} is duplicated or not ascending")
        bars.append((day, value))
    return series, hashlib.sha256(raw).hexdigest()


def _rule_date(stamp: str) -> date:
    """The date ``D`` of a log timestamp: the later of the date as written and the UTC date."""
    moment = datetime.fromisoformat(stamp)
    return max(moment.date(), moment.astimezone(UTC).date())


def compute_track(
    signals: dict[str, dict[str, Any]], prices: dict[str, list[tuple[date, float]]]
) -> TrackRecord:
    """Track record of ``signals`` (``feed_state(...)['signals']``) on ``prices``."""
    results: list[SignalResult] = []
    pending: list[str] = []
    mismatches: list[str] = []
    contrib: dict[date, list[float]] = {}
    for sid, sig in signals.items():
        bars = prices.get(sig["instrument"])
        if bars is None:
            raise FeedError(
                f"prices: no column or rows for instrument {sig['instrument']!r} (signal {sid})"
            )
        days = [d for d, _ in bars]
        published = _rule_date(sig["at"])
        entry = bisect_right(days, published)
        close = sig["close"]
        out_ref = (
            _rule_date(close["at"]) if close else published + timedelta(days=sig["horizon_days"])
        )
        exit_ = bisect_right(days, out_ref)
        if entry >= len(bars) or exit_ >= len(bars):
            pending.append(sid)
            continue
        exit_ = max(exit_, entry)
        if close:
            written = datetime.fromisoformat(close["at"]).date()
            ref = min(bisect_right(days, written) - 1, len(bars) - 1)
            if ref >= 0 and abs(bars[ref][1] / close["price"] - 1) > _PRICE_TOLERANCE:
                mismatches.append(sid)
        ret = sig["exposure"] * (bars[exit_][1] / bars[entry][1] - 1)
        results.append(
            SignalResult(sid, sig["instrument"], sig["exposure"], days[entry], days[exit_], ret)
        )
        for k in range(entry + 1, exit_ + 1):
            contrib.setdefault(days[k], []).append(
                sig["exposure"] * (bars[k][1] / bars[k - 1][1] - 1)
            )
    n = len(results)
    rets = [r.ret for r in results]
    mean = sum(rets) / n if n else None
    t_stat = None
    if n >= 2:
        sd = math.sqrt(sum((x - mean) ** 2 for x in rets) / (n - 1))  # type: ignore[operand-type]
        t_stat = None if sd == 0 else mean / (sd / math.sqrt(n))  # type: ignore[operator]
    equity, peak, worst = 1.0, 1.0, 0.0
    for day in sorted(contrib):
        equity *= 1 + sum(contrib[day]) / len(contrib[day])
        peak = max(peak, equity)
        worst = min(worst, equity / peak - 1)
    return TrackRecord(
        results=tuple(results),
        pending=tuple(pending),
        signals=len(signals),
        hit_rate=sum(1 for x in rets if x > 0) / n if n else None,
        mean_return=mean,
        t_stat=t_stat,
        max_drawdown=worst if n else None,
        cum_return=equity - 1 if n else None,
        start=min(r.entry_date for r in results) if n else None,
        end=max(r.exit_date for r in results) if n else None,
        price_mismatches=tuple(mismatches),
    )


_T = {
    "en": {
        "title": "Signal feed track record: {name}",
        "question": "What did the pre-registered signals of feed {name} realize on the supplied prices?",
        "claim": "{n} of {total} published signals evaluated over {period}: hit rate {hit}, mean return {mean} per signal, t-statistic {t}.",
        "claim0": "None of the {total} published signals can be evaluated yet on the supplied prices.",
        "m_signals": "Signals published",
        "m_n": "Signals evaluated",
        "m_pending": "Signals pending",
        "m_hit": "Hit rate",
        "m_mean": "Mean return per signal",
        "m_t": "t-statistic of mean return",
        "m_dd": "Maximum drawdown",
        "m_cum": "Compounded return of the signal book",
        "m_period": "Period",
        "c_hit": "share of evaluated signals with a return above zero",
        "c_mean": "exposure times price change, before costs",
        "c_dd": "equal capital per held signal",
        "limits": [
            "Statistics of exposures published in advance, not investment advice.",
            "Signals can overlap and be correlated; the t-statistic assumes they are independent.",
            "Returns use the closes of the supplied CSV and deduct no costs, slippage or taxes.",
            "A valid hash chain shows entries were not edited after the head was shared; it cannot show that every signal ever made was published.",
        ],
        "f_mismatch": "Recorded close price differs from the CSV close for {ids}",
        "f_mismatch_fix": "check the price source or the recorded close price",
        "f_small": "Fewer than 30 evaluated signals",
        "f_small_fix": "read the t-statistic and hit rate as weak evidence",
        "f_pending": "Pending signals are not counted: {ids}",
        "f_pending_fix": "extend the price file to cover their horizon",
    },
    "vi": {
        "title": "Hồ sơ kết quả của luồng tín hiệu: {name}",
        "question": "Các tín hiệu đã đăng ký trước của luồng {name} cho kết quả thực hiện thế nào trên bộ giá đã cung cấp?",
        "claim": "{n} trên {total} tín hiệu đã đăng được đánh giá trong giai đoạn {period}: tỷ lệ đúng hướng {hit}, lợi suất trung bình {mean} mỗi tín hiệu, thống kê t {t}.",
        "claim0": "Chưa tín hiệu nào trong {total} tín hiệu đã đăng có thể được đánh giá trên bộ giá đã cung cấp.",
        "m_signals": "Số tín hiệu đã đăng",
        "m_n": "Số tín hiệu đã đánh giá",
        "m_pending": "Số tín hiệu đang chờ",
        "m_hit": "Tỷ lệ đúng hướng",
        "m_mean": "Lợi suất trung bình mỗi tín hiệu",
        "m_t": "Thống kê t của lợi suất trung bình",
        "m_dd": "Sụt giảm tối đa",
        "m_cum": "Lợi suất gộp của danh mục tín hiệu",
        "m_period": "Giai đoạn",
        "c_hit": "tỷ lệ tín hiệu đã đánh giá có lợi suất dương",
        "c_mean": "mức phơi nhiễm nhân biến động giá, chưa trừ chi phí",
        "c_dd": "vốn bằng nhau cho mỗi tín hiệu đang giữ",
        "limits": [
            "Thống kê về các mức phơi nhiễm đã đăng trước, không phải khuyến nghị đầu tư.",
            "Các tín hiệu có thể chồng lấn và tương quan; thống kê t giả định chúng độc lập.",
            "Lợi suất dùng giá đóng cửa trong tệp CSV đã cung cấp và không trừ chi phí, trượt giá hay thuế.",
            "Chuỗi băm hợp lệ cho thấy các mục không bị sửa sau khi mã đầu chuỗi được công bố; nó không chứng minh mọi tín hiệu từng tạo ra đều đã được đăng.",
        ],
        "f_mismatch": "Giá đóng ghi trong luồng khác giá đóng trong CSV ở {ids}",
        "f_mismatch_fix": "kiểm tra nguồn giá hoặc giá đóng đã ghi",
        "f_small": "Dưới 30 tín hiệu được đánh giá",
        "f_small_fix": "xem thống kê t và tỷ lệ đúng hướng là bằng chứng yếu",
        "f_pending": "Tín hiệu đang chờ không được tính: {ids}",
        "f_pending_fix": "mở rộng tệp giá để bao phủ kỳ hạn của chúng",
    },
}


def track_card(
    feed_path: Path | str, prices_path: Path | str, *, command: str | None = None
) -> ResearchCard:
    """Research Card (kind ``feed``) with the realized track record.  Deterministic."""
    with Meter() as meter:
        state = feed_state(feed_path)
        init = state["init"]
        lang = init["lang"]
        prices, csv_sha = load_prices(prices_path)
        rec = compute_track(state["signals"], prices)
    t = _T[lang]
    head = state["verification"].head
    n = len(rec.results)
    period = f"{rec.start.isoformat()}/{rec.end.isoformat()}" if rec.start and rec.end else ""

    def fmt(value: float | None, kind: str, dec: int = 2) -> str:
        return format_value(value, kind, lang, decimals=dec)

    if n:
        claim = t["claim"].format(
            n=format_value(n, "int", lang), total=format_value(rec.signals, "int", lang),
            period=period, hit=fmt(rec.hit_rate, "pct", 1), mean=fmt(rec.mean_return, "pct"),
            t=fmt(rec.t_stat, "number"),
        )  # fmt: skip
    else:
        claim = t["claim0"].format(total=format_value(rec.signals, "int", lang))
    issues = compliance_issues(claim + " " + " ".join(t["limits"]), lang)
    if issues:
        raise FeedError("; ".join(issues))
    metrics = [
        Metric("signals", t["m_signals"], rec.signals, "int", 0),
        Metric("evaluated", t["m_n"], n, "int", 0, headline=True),
        Metric("pending", t["m_pending"], len(rec.pending), "int", 0),
        Metric("hit_rate", t["m_hit"], rec.hit_rate, "pct", 1, t["c_hit"], headline=True),
        Metric("mean_return", t["m_mean"], rec.mean_return, "pct", 2, t["c_mean"], headline=True),
        Metric("t_stat", t["m_t"], rec.t_stat, "number", 2, headline=True),
        Metric("max_drawdown", t["m_dd"], rec.max_drawdown, "pct", 2, t["c_dd"]),
        Metric("cum_return", t["m_cum"], rec.cum_return, "pct", 2, t["c_dd"]),
        Metric("period", t["m_period"], period or None, "text"),
    ]
    findings: list[dict[str, str]] = []
    if rec.price_mismatches:
        findings.append(
            {
                "id": "close_price_mismatch",
                "severity": "medium",
                "title": t["f_mismatch"].format(ids=", ".join(rec.price_mismatches)),
                "fix": t["f_mismatch_fix"],
            }
        )
    if n < 30:
        findings.append(
            {
                "id": "small_sample",
                "severity": "medium",
                "title": t["f_small"],
                "fix": t["f_small_fix"],
            }
        )
    if rec.pending:
        findings.append(
            {
                "id": "pending",
                "severity": "low",
                "title": t["f_pending"].format(ids=", ".join(rec.pending)),
                "fix": t["f_pending_fix"],
            }
        )
    config_hash = hashlib.sha256(
        json.dumps([RULES_VERSION, head, csv_sha]).encode("utf-8")
    ).hexdigest()
    name = init["name"]
    card = ResearchCard(
        kind="feed",
        title=t["title"].format(name=name),
        question=t["question"].format(name=name),
        claim=claim,
        verdict="descriptive",
        lang=lang,
        metrics=tuple(metrics),
        evidence={
            "lookahead_audit": "pass",
            "lockbox": "not_used",
            "n_obs": n,
            "findings": findings,
            "chain_verified": True,
            "chain_head_sha256": head,
            "chain_entries": state["verification"].entries,
        },
        limits=tuple(t["limits"]),
        provenance={
            "data": {"source": Path(prices_path).name, "fingerprint": csv_sha, "period": period},
            "dataset": f"feed:{name}",
            "seed": None,
            "config_hash": config_hash,
            "command": command
            or f"vietquant feed track {feed_path} --prices {prices_path} --out card.json",
        },
        tags=("feed", "track-record"),
    )
    from dataclasses import replace

    from vietquant.experiments.registry import code_version

    card = replace(card, provenance={**card.provenance, "code_version": code_version()})
    return replace(card.sealed(), cost=meter.cost(trials=0))
