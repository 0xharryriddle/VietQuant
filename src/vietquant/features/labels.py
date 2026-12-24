"""Supervised-learning labels from price paths: fixed horizon, triple barrier, trend scanning.

Labels look *forward* by construction (that is what a label is); what must never happen is a
label at ``t`` depending on anything before ``t`` that the trade could not know, or leaking into
training rows that overlap it.  Every table here carries ``t1`` (the time the label is resolved,
duplicated as ``label_end``) so :func:`vietquant.ml.cv.sample_windows` and the purged splitters
remove overlapping training rows exactly, and :mod:`vietquant.ml.sampling` can weight
overlapping labels.

**Triple barrier** (López de Prado, *Advances in Financial Machine Learning*, ch. 3).  An event
at bar ``i`` with entry price ``p`` and volatility target ``h`` gets a take-profit barrier
``p (1 + pt h)`` (``p (1 - pt h)`` for a short), a stop barrier ``p (1 - sl h)`` and an optional
vertical barrier after a number of bars or trading sessions.  The label is the barrier touched
first.  Bar semantics follow the contract shared with the execution engines:

* The path is scanned from the bar **after** the event (the event is observed at the close of
  bar ``i``; ``entry="close"`` enters at that close, ``entry="next_open"`` at the next open).
* A barrier is touched when ``high >= upper`` / ``low <= lower``.  **Gap rule**: if the bar's
  open is already beyond a barrier the exit fills at the *open*, otherwise at the barrier.
* Both barriers inside one bar: ``intrabar="pessimistic"`` (default) takes the barrier that is
  adverse to the position (the lower one for a long or an unsided label, the upper one for a
  short); ``"ohlc"`` / ``"olhc"`` take the high / low first; ``"nearest"`` takes the extreme
  closer to the open.
* ``min_hold_bars`` / ``min_hold_sessions`` (T+n settlement): no exit before that many bars or
  sessions after the event, so a label never assumes a T+0 sale of unsettled shares.
* ``rules=MarketRules``: barrier prices are snapped to the venue tick ladder against the
  position (never more favourable than a real order), clipped to the day's price band (reference
  = previous session close of the series), and a bar locked at the floor (for exits that sell)
  or ceiling (for exits that buy) cannot fill, so the exit waits for the next bar.  Prices must
  be in the rules' currency units (VND), not thousands.

Limits: with only ``close`` supplied the path is checked at closes (exit at that close, as in
AFML); the label does not model queue position, slippage or fees; a vertical-barrier exit is
assumed fillable even on a locked bar; ``rules`` bands use the previous close in the series as
the reference, not the exchange's published reference (adjustments, first-day wide bands).
Stdlib only, float outputs.
"""

from __future__ import annotations

import math
from bisect import bisect_left, bisect_right
from collections.abc import Mapping, Sequence
from datetime import UTC, date, datetime, tzinfo
from decimal import Decimal
from typing import TYPE_CHECKING, Literal

from vietquant.core.domain import Side
from vietquant.stats._validate import finite_series
from vietquant.tables import Table

if TYPE_CHECKING:
    from vietquant.markets.base import MarketRules

_NAN = float("nan")
_INTRABAR = ("pessimistic", "ohlc", "olhc", "nearest")

TRIPLE_BARRIER_COLUMNS = (
    "ts",
    "t1",
    "label_end",
    "entry_price",
    "exit_price",
    "ret",
    "label",
    "touch",
    "bars_held",
    "target",
    "side",
    "gap",
    "both_touched",
    "band_clipped",
    "locked_bars",
)


def _per_bar(value: float | Sequence[float] | None, n: int, name: str) -> list[float]:
    if value is None:
        raise ValueError(f"{name} is required")
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a number or one value per bar, not a bool")
    if isinstance(value, int | float):
        return [float(value)] * n
    out = [float(v) if v is not None else _NAN for v in value]
    if len(out) != n:
        raise ValueError(f"{name} must be a scalar or have one value per bar ({n})")
    return out


def _stamps(ts: Sequence[datetime], n: int) -> list[datetime]:
    stamps = list(ts)
    if len(stamps) != n:
        raise ValueError("ts and close must have the same length")
    for t in stamps:
        if not isinstance(t, datetime) or t.tzinfo is None:
            raise ValueError("ts must hold timezone-aware datetimes")
    if any(b < a for a, b in zip(stamps, stamps[1:], strict=False)):
        raise ValueError("ts must be sorted")
    return stamps


def _event_indices(events: Sequence[int | datetime] | None, stamps: list[datetime]) -> list[int]:
    n = len(stamps)
    if events is None:
        return list(range(n))
    index = {t: i for i, t in reversed(list(enumerate(stamps)))}
    out: list[int] = []
    for e in events:
        if isinstance(e, datetime):
            if e not in index:
                raise ValueError(f"event time {e.isoformat()} is not a bar timestamp")
            out.append(index[e])
        else:
            if isinstance(e, bool) or not isinstance(e, int) or not 0 <= e < n:
                raise ValueError(f"event index {e!r} is out of range")
            out.append(e)
    return sorted(set(out))


def _positive_prices(values: Sequence[float], name: str, n: int) -> list[float]:
    out = finite_series(values, name)
    if len(out) != n:
        raise ValueError(f"{name} must have one value per bar ({n})")
    if any(v <= 0 for v in out):
        raise ValueError(f"{name} must be positive")
    return out


def fixed_horizon(
    close: Sequence[float],
    ts: Sequence[datetime],
    horizon: int,
    *,
    threshold: float | Sequence[float] | None = None,
    events: Sequence[int | datetime] | None = None,
) -> Table:
    """Sign of the ``horizon``-bar forward return (the plain ``fwd_ret_h`` label).

    ``label`` is ``+1`` / ``-1`` when the return exceeds ``+/-threshold`` (a scalar or one value
    per bar, for example a volatility target) and ``0`` inside the band; without ``threshold``
    it is ``sign(ret)``.  Rows exist for events (default every bar) whose horizon fits in the
    data.  ``t1`` = ``label_end`` = the bar ``horizon`` ahead.
    """
    if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon < 1:
        raise ValueError("horizon must be a positive integer")
    n = len(close)
    prices = _positive_prices(close, "close", n)
    stamps = _stamps(ts, n)
    thr = None if threshold is None else _per_bar(threshold, n, "threshold")
    rows = []
    for i in _event_indices(events, stamps):
        j = i + horizon
        if j >= n:
            continue
        ret = prices[j] / prices[i] - 1.0
        cut = 0.0 if thr is None else thr[i]
        if math.isnan(cut):
            continue
        label = 1 if ret > cut else -1 if ret < -cut else 0
        rows.append(
            {"ts": stamps[i], "t1": stamps[j], "label_end": stamps[j], "ret": ret, "label": label}
        )
    return Table.from_rows(rows, ("ts", "t1", "label_end", "ret", "label"), name="fixed_horizon")


def _sign(x: float) -> int:
    return (x > 0) - (x < 0)


def triple_barrier(
    close: Sequence[float],
    ts: Sequence[datetime],
    events: Sequence[int | datetime] | None = None,
    *,
    target: float | Sequence[float],
    pt_sl: tuple[float | None, float | None] = (1.0, 1.0),
    vertical_bars: int | None = None,
    vertical_sessions: int | None = None,
    min_ret: float = 0.0,
    side: float | Sequence[float] | None = None,
    open: Sequence[float] | None = None,
    high: Sequence[float] | None = None,
    low: Sequence[float] | None = None,
    rules: MarketRules | None = None,
    min_hold_bars: int = 0,
    min_hold_sessions: int = 0,
    intrabar: Literal["pessimistic", "ohlc", "olhc", "nearest"] = "pessimistic",
    entry: Literal["close", "next_open"] = "close",
    vertical_label: Literal["sign", "zero"] = "sign",
    incomplete: Literal["drop", "keep"] = "drop",
    symbol: str | None = None,
) -> Table:
    """Triple-barrier labels with the shared first-touch semantics (see the module docstring).

    ``close`` / ``ts`` are the bar series; ``events`` are bar indices or timestamps (default
    every bar).  ``target`` is the barrier width as a fraction of the entry price, a scalar or one
    value per bar (for example :func:`vietquant.features.events.daily_vol`); events whose target
    is not above ``min_ret`` (or is ``nan``) are skipped.  ``pt_sl = (pt, sl)`` multiplies the
    target for the take-profit and stop distances; ``0`` / ``None`` disables a barrier.

    ``side`` (``+1`` long, ``-1`` short; scalar or per bar; ``0``/``nan`` skips the event) turns
    on meta-labelling: ``ret`` is side-adjusted and ``label`` is ``1`` for a profit and ``0``
    otherwise.  Without ``side`` the barriers are symmetric around a long view: ``label`` is
    ``+1`` for the upper, ``-1`` for the lower barrier and, at the vertical barrier, ``sign(ret)``
    (or ``0`` with ``vertical_label="zero"``).

    ``vertical_bars`` / ``vertical_sessions`` set the time barrier (the earlier applies when both
    are given); sessions are trade dates of ``rules.calendar`` (the days of its daily bars) or,
    without rules, distinct dates of ``ts``.  An event whose vertical barrier or data lies beyond
    the end of the series without a touch is dropped (``incomplete="drop"``) or kept with
    ``touch="end"`` and the last close
    (``"keep"``).  ``open`` / ``high`` / ``low`` default to ``close`` (AFML's close-only scan).

    Returns a table with ``ts, t1, label_end, entry_price, exit_price, ret, label, touch
    ("tp", "sl", "vertical", "end"), bars_held, target, side, gap (exit at the open), both_touched
    (both barriers inside the bar), band_clipped, locked_bars`` and, when ``symbol`` is given,
    a leading ``symbol`` column.  ``ret`` is the exit-price return (side-adjusted with ``side``).
    """
    n = len(close)
    prices = _positive_prices(close, "close", n)
    stamps = _stamps(ts, n)
    opens = _positive_prices(open, "open", n) if open is not None else prices
    highs = _positive_prices(high, "high", n) if high is not None else prices
    lows = _positive_prices(low, "low", n) if low is not None else prices
    for i in range(n):
        if not lows[i] <= min(opens[i], prices[i]) <= max(opens[i], prices[i]) <= highs[i]:
            raise ValueError(f"inconsistent open/high/low/close at bar {i}")
    if intrabar not in _INTRABAR:
        raise ValueError(f"intrabar must be one of {_INTRABAR}")
    if entry not in ("close", "next_open"):
        raise ValueError("entry must be 'close' or 'next_open'")
    if vertical_label not in ("sign", "zero") or incomplete not in ("drop", "keep"):
        raise ValueError("vertical_label is 'sign'|'zero' and incomplete is 'drop'|'keep'")
    for name, value in (
        ("vertical_bars", vertical_bars),
        ("vertical_sessions", vertical_sessions),
    ):
        if value is not None and (
            isinstance(value, bool) or not isinstance(value, int) or value < 1
        ):
            raise ValueError(f"{name} must be a positive integer")
    for name, value in (("min_hold_bars", min_hold_bars), ("min_hold_sessions", min_hold_sessions)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"{name} must be a nonnegative integer")
    if vertical_bars is not None and vertical_bars < min_hold_bars:
        raise ValueError("vertical_bars is shorter than min_hold_bars")
    if vertical_sessions is not None and vertical_sessions < min_hold_sessions:
        raise ValueError("vertical_sessions is shorter than min_hold_sessions")
    pt, sl = (None if v in (None, 0, 0.0) else float(v) for v in pt_sl)
    for v in (pt, sl):
        if v is not None and not (math.isfinite(v) and v > 0):
            raise ValueError("pt_sl multipliers must be positive, 0 or None")
    if pt is None and sl is None and vertical_bars is None and vertical_sessions is None:
        raise ValueError("at least one barrier is needed")
    targets = _per_bar(target, n, "target")
    sides = None if side is None else _per_bar(side, n, "side")
    if sides is not None and any(not math.isnan(s) and s not in (-1.0, 0.0, 1.0) for s in sides):
        raise ValueError("side must be +1, -1 or 0")

    tz: tzinfo = rules.calendar.tz if rules is not None else UTC
    dates: list[date] = [t.astimezone(tz).date() for t in stamps]
    distinct = sorted(set(dates))

    def after_sessions(day: date, k: int) -> date | None:
        if rules is not None:
            for _ in range(k):
                day = rules.calendar.next_trade_date(day)
            return day
        pos = bisect_left(distinct, day) + k
        return distinct[pos] if pos < len(distinct) else None

    ladder = rules.ticks if rules is not None else None
    limits_cache: dict[date, tuple[float, float] | None] = {}
    day_ref: dict[date, float] = {}
    if rules is not None and rules.band is not None:
        for i in range(1, n):
            if dates[i] != dates[i - 1]:
                day_ref[dates[i]] = prices[i - 1]

    def day_limits(day: date) -> tuple[float, float] | None:
        if rules is None or rules.band is None or day not in day_ref:
            return None
        if day not in limits_cache:
            lim = rules.limits(Decimal(repr(day_ref[day])))
            limits_cache[day] = None if lim is None else (float(lim[0]), float(lim[1]))
        return limits_cache[day]

    rows: list[dict[str, object]] = []
    for i in _event_indices(events, stamps):
        tgt = targets[i]
        if math.isnan(tgt) or not tgt > min_ret or tgt <= 0:
            continue
        sgn = 1
        if sides is not None:
            s = sides[i]
            if math.isnan(s) or s == 0:
                continue
            sgn = int(s)
        start = i + 1
        if start >= n:
            continue
        entry_px = opens[start] if entry == "next_open" else prices[i]

        # barrier levels: upper / lower, adverse is lower for longs, upper for shorts
        up_mult, dn_mult = (pt, sl) if sgn > 0 else (sl, pt)
        upper = None if up_mult is None else entry_px * (1.0 + up_mult * tgt)
        lower = None if dn_mult is None else entry_px * (1.0 - dn_mult * tgt)
        if lower is not None and lower <= 0:
            lower = None  # a stop at or below zero can never trigger
        if ladder is not None:
            exit_side = Side.SELL if sgn > 0 else Side.BUY
            if upper is not None:
                upper = float(ladder.round(Decimal(repr(upper)), exit_side))
            if lower is not None:
                lower = float(ladder.round(Decimal(repr(lower)), exit_side))

        first_exit = i + max(1, min_hold_bars)
        if min_hold_sessions:
            day = after_sessions(dates[i], min_hold_sessions)
            first_exit = n if day is None else max(first_exit, bisect_left(dates, day))
        v_candidates = []
        if vertical_bars is not None:
            v_candidates.append(i + vertical_bars)
        if vertical_sessions is not None:
            vday = after_sessions(dates[i], vertical_sessions)
            if vday is None or vday > dates[-1]:
                v_candidates.append(n)
            else:
                v_candidates.append(bisect_right(dates, vday) - 1)
        vertical = min(v_candidates) if v_candidates else None
        if vertical is not None:
            vertical = max(vertical, first_exit) if vertical < n else vertical
        last_scan = n - 1 if vertical is None else min(vertical, n - 1)

        touch = None
        exit_px = _NAN
        j_exit = -1
        gap = both = clipped = False
        locked = 0
        for j in range(max(start, first_exit), last_scan + 1):
            o, h, lo = opens[j], highs[j], lows[j]
            up, dn = upper, lower
            lim = day_limits(dates[j]) if ladder is not None else None
            if lim is not None:
                floor, ceiling = lim
                if up is not None and up > ceiling:
                    up, clipped = ceiling, True
                if dn is not None and dn < floor:
                    dn, clipped = floor, True
                if (sgn > 0 and h <= floor) or (sgn < 0 and lo >= ceiling):
                    locked += 1
                    continue
            hit_u = up is not None and h >= up
            hit_d = dn is not None and lo <= dn
            if not (hit_u or hit_d):
                continue
            if hit_u and o >= up:  # type: ignore[operator]
                pick, gap = "u", True
            elif hit_d and o <= dn:  # type: ignore[operator]
                pick, gap = "d", True
            elif hit_u and hit_d:
                both = True
                if intrabar == "ohlc":
                    pick = "u"
                elif intrabar == "olhc":
                    pick = "d"
                elif intrabar == "nearest":
                    pick = "u" if h - o <= o - lo else "d"
                else:
                    pick = "d" if sgn > 0 else "u"
            else:
                pick = "u" if hit_u else "d"
            level = o if gap else (up if pick == "u" else dn)
            assert level is not None  # a picked barrier was hit, so it exists
            exit_px = level
            favourable = (pick == "u") == (sgn > 0)
            touch = "tp" if favourable else "sl"
            j_exit = j
            break
        if touch is None:
            if vertical is not None and vertical < n:
                touch, j_exit, exit_px = "vertical", vertical, prices[vertical]
            elif incomplete == "keep":
                touch, j_exit, exit_px = "end", n - 1, prices[n - 1]
            else:
                continue
        raw_ret = exit_px / entry_px - 1.0
        if sides is not None:
            ret = sgn * raw_ret
            label = (
                1
                if touch == "tp"
                or (touch in ("vertical", "end") and vertical_label == "sign" and ret > 0)
                else 0
            )
        else:
            ret = raw_ret
            if touch == "tp":
                label = 1
            elif touch == "sl":
                label = -1
            else:
                label = _sign(ret) if vertical_label == "sign" else 0
        rows.append(
            {
                "ts": stamps[i],
                "t1": stamps[j_exit],
                "label_end": stamps[j_exit],
                "entry_price": entry_px,
                "exit_price": exit_px,
                "ret": ret,
                "label": label,
                "touch": touch,
                "bars_held": j_exit - i,
                "target": tgt,
                "side": sgn if sides is not None else None,
                "gap": gap,
                "both_touched": both,
                "band_clipped": clipped,
                "locked_bars": locked,
            }
        )
    columns = TRIPLE_BARRIER_COLUMNS
    table = Table.from_rows(rows, columns, name="triple_barrier")
    if symbol is not None:
        data: dict[str, Sequence[object]] = {"symbol": [symbol] * len(rows)}
        data.update({c: table[c] for c in columns})
        return Table(data, name="triple_barrier")
    return table


def meta_labels(
    table: Table,
    primary_side: float | Sequence[float] | Mapping[datetime, float] | None = None,
) -> Table:
    """Meta-labels ``1`` when the primary model's side was right, else ``0``.

    ``table`` is a :func:`triple_barrier` result.  If it was built with ``side=`` (a ``side``
    column without ``None``), its ``ret`` is already side-adjusted and ``primary_side`` must be
    omitted.  If it was built without a side, pass the primary signal (scalar, a sequence with
    one value per table row, or a ``{ts: side}`` mapping); ``side * ret > 0`` is the label.  For
    a faithful label of a short, prefer ``triple_barrier(side=...)``: the symmetric barriers of
    an unsided run treat the lower barrier as the stop.  Rows whose side is ``0``/missing are
    dropped.  Output: ``ts, t1, label_end, side, ret, meta_label``.
    """
    n = len(table)
    sides_in = table["side"] if "side" in table else (None,) * n
    sided = n > 0 and all(s is not None for s in sides_in)
    if sided:
        if primary_side is not None:
            raise ValueError("the table already carries side; omit primary_side")
        sides = [float(s) for s in sides_in]  # type: ignore[arg-type]
        rets = [float(r) for r in table["ret"]]  # type: ignore[arg-type]
    else:
        if primary_side is None:
            raise ValueError("primary_side is required for a table built without side")
        if isinstance(primary_side, Mapping):
            sides = [float(primary_side.get(t, 0.0)) for t in table["ts"]]  # type: ignore[arg-type]
        elif isinstance(primary_side, bool):
            raise ValueError("primary_side must be a number, one per row or a mapping, not a bool")
        elif isinstance(primary_side, int | float):
            sides = [float(primary_side)] * n
        else:
            sides = [float(s) for s in primary_side]
            if len(sides) != n:
                raise ValueError("primary_side must have one value per table row")
        rets = [s * float(r) for s, r in zip(sides, table["ret"], strict=True)]  # type: ignore[arg-type]
    rows = []
    for k in range(n):
        if math.isnan(sides[k]) or sides[k] == 0:
            continue
        rows.append(
            {
                "ts": table["ts"][k],
                "t1": table["t1"][k],
                "label_end": table["label_end"][k],
                "side": int(sides[k]),
                "ret": rets[k],
                "meta_label": 1 if rets[k] > 0 else 0,
            }
        )
    return Table.from_rows(
        rows, ("ts", "t1", "label_end", "side", "ret", "meta_label"), name="meta_labels"
    )


def trend_scanning(
    close: Sequence[float],
    ts: Sequence[datetime],
    spans: Sequence[int],
    *,
    events: Sequence[int | datetime] | None = None,
) -> Table:
    """Trend-scanning labels (López de Prado, *Machine Learning for Asset Managers*, 2020).

    For each event ``i`` and each look-forward length ``L`` in ``spans`` the price on bars
    ``i..i+L-1`` is regressed on ``0..L-1``; the span with the largest ``|t|`` of the slope wins.
    ``label = sign(tvalue)``, ``t1`` = ``label_end`` = the last bar of the winning window, and
    ``ret`` the return over it.  Events whose shortest span does not fit are skipped; longer spans
    that do not fit are ignored.  A perfectly linear path has ``tvalue = +/-inf``.
    """
    n = len(close)
    prices = finite_series(close, "close")
    stamps = _stamps(ts, n)
    grid = sorted(set(spans))
    if not grid or any(isinstance(s, bool) or not isinstance(s, int) or s < 3 for s in grid):
        raise ValueError("spans must be integers >= 3")
    rows = []
    for i in _event_indices(events, stamps):
        best_t, best_l, best_slope = 0.0, 0, 0.0
        for length in grid:
            if i + length > n:
                break
            seg = prices[i : i + length]
            mx = (length - 1) / 2.0
            my = math.fsum(seg) / length
            sxx = math.fsum((k - mx) ** 2 for k in range(length))
            sxy = math.fsum((k - mx) * (v - my) for k, v in enumerate(seg))
            slope = sxy / sxx
            ssr = math.fsum((v - my - slope * (k - mx)) ** 2 for k, v in enumerate(seg))
            if ssr <= 1e-24 * max(1.0, my * my):
                t = math.copysign(math.inf, slope) if slope != 0 else 0.0
            else:
                t = slope / math.sqrt(ssr / (length - 2) / sxx)
            if best_l == 0 or abs(t) > abs(best_t):
                best_t, best_l, best_slope = t, length, slope
        if best_l == 0:
            continue
        j = i + best_l - 1
        rows.append(
            {
                "ts": stamps[i],
                "t1": stamps[j],
                "label_end": stamps[j],
                "tvalue": best_t,
                "slope": best_slope,
                "span": best_l,
                "ret": prices[j] / prices[i] - 1.0 if prices[i] != 0 else _NAN,
                "label": _sign(best_t),
            }
        )
    cols = ("ts", "t1", "label_end", "tvalue", "slope", "span", "ret", "label")
    return Table.from_rows(rows, cols, name="trend_scanning")
