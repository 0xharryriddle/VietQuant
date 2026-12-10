"""Numba kernel of :mod:`vietquant.fast.portfolio` (``engine="numba"``).

One compiled scalar loop per parameter set: the same model as the NumPy path in
:class:`vietquant.fast.portfolio._Sim` (fills, exposure cap, tradability masks, stops, trailing
and time stops, cash flows, trade records), written cell by cell instead of as array operations.
This module imports numba at the top, so it is only imported when the numba engine is asked for;
``portfolio`` turns a missing numba into an error that names it.
"""

from __future__ import annotations

import numpy as np
from numba import njit

# float state rows of one set: (rows, N)
HELD, EQTY, ENOT, XQTY, XNOT, FEE, DIRN, BEST, DSL, DTP, DTSL, DACT, DTIME, PEND = range(14)
N_ROWS = 14
# integer state rows
EBAR, PREASON = 0, 1
# float grids (all 3-D, size-1 axes broadcast)
G_FEES, G_SLIP, G_TAX, G_SIZE, G_W, G_PRICE, G_SL, G_TP, G_TSL, G_ACT, G_TM = range(11)
# boolean grids
B_BUY, B_SELL, B_LIN, B_LOUT, B_SIN, B_SOUT = range(6)
# flags
(
    F_BUY,
    F_SELL,
    F_LIN,
    F_LOUT,
    F_SIN,
    F_SOUT,
    F_SL,
    F_TP,
    F_TSL,
    F_ACT,
    F_TM,
    F_FLOWS,
    F_HL,
    F_PCT,
    F_ACC,
) = range(15)
N_FLAGS = 15
# modes, price modes, size kinds
M_SIGNALS, M_ORDERS, M_WEIGHTS = 0, 1, 2
P_OPEN, P_CLOSE, P_ARRAY = 0, 1, 2
K_AMOUNT, K_VALUE, K_PERCENT, K_TAMOUNT, K_TVALUE, K_TPERCENT = range(6)
R_SIGNAL, R_SL, R_TP, R_TSL, R_TIME, R_OPEN = range(6)
N_REC = 11

_OPTS = {"cache": True, "error_model": "numpy", "nogil": True}


@njit(**_OPTS)
def _g(a, s, t, j):
    return a[
        s if a.shape[0] > 1 else 0,
        t if a.shape[1] > 1 else 0,
        j if a.shape[2] > 1 else 0,
    ]


@njit(**_OPTS)
def _sgn(x):
    return 1.0 if x > 0 else (-1.0 if x < 0 else 0.0)


@njit(**_OPTS)
def _emit(st, ist, j, t, reason, rec, nrec):
    if nrec >= rec.shape[0]:
        bigger = np.empty((rec.shape[0] * 2, N_REC))
        bigger[:nrec] = rec[:nrec]
        rec = bigger
    e_qty, e_not = st[EQTY, j], st[ENOT, j]
    x_qty, x_not = st[XQTY, j], st[XNOT, j]
    direction = st[DIRN, j]
    pnl = direction * (x_not - e_not) - st[FEE, j]
    rec[nrec, 0] = j
    rec[nrec, 1] = direction
    rec[nrec, 2] = ist[EBAR, j]
    rec[nrec, 3] = t
    rec[nrec, 4] = e_qty
    rec[nrec, 5] = e_not / e_qty
    rec[nrec, 6] = x_not / x_qty
    rec[nrec, 7] = pnl
    rec[nrec, 8] = pnl / e_not
    rec[nrec, 9] = st[FEE, j]
    rec[nrec, 10] = reason
    for row in (EQTY, ENOT, XQTY, XNOT, FEE, DIRN):
        st[row, j] = 0.0
    ist[EBAR, j] = -1
    for row in (BEST, DSL, DTP, DTSL, DACT, DTIME):
        st[row, j] = np.nan
    return rec, nrec + 1


@njit(**_OPTS)
def _fill(
    t,
    s,
    delta,
    base,
    slipped,
    reasons,
    cap,
    mark,
    sample,
    st,
    ist,
    cash,
    min_cash,
    lev,
    gf,
    fl,
    high,
    low,
    rec,
    nrec,
):
    """Trade ``delta`` shares at ``base``; returns ``(cash, min_cash, traded, rec, nrec)``."""
    n = delta.shape[0]
    px = np.empty(n)
    for j in range(n):
        if delta[j] == 0:  # cells without an order may carry a NaN price
            px[j] = 0.0
            continue
        eff = _g(gf[G_SLIP], s, t, j) * slipped[j]
        p = base[j] * (1.0 + eff * _sgn(delta[j]))
        if fl[F_HL] and eff != 0:
            p = min(max(p, low[t, j]), high[t, j])
        px[j] = p
    if cap and lev > 0:
        inc_value = 0.0
        equity = cash
        gross = 0.0
        reduce = np.empty(n)
        for j in range(n):
            held = st[HELD, j]
            r = min(abs(delta[j]), abs(held)) if delta[j] * held < 0 else 0.0
            reduce[j] = r
            inc_value += (abs(delta[j]) - r) * px[j]
            equity += held * mark[j]
            gross += (abs(held) - r) * mark[j]
        room = lev * max(equity, 0.0) - gross
        scale = 1.0
        if inc_value > 0:
            scale = min(max(room / inc_value, 0.0), 1.0)
        for j in range(n):
            delta[j] = _sgn(delta[j]) * (reduce[j] + scale * (abs(delta[j]) - reduce[j]))
    sum_notional = 0.0
    sum_fee = 0.0
    traded_total = 0.0
    fee = np.zeros(n)
    for j in range(n):
        if delta[j] != 0:
            notional = delta[j] * px[j]
            traded = abs(notional)
            f = _g(gf[G_FEES], s, t, j) * traded
            if delta[j] < 0:
                f += _g(gf[G_TAX], s, t, j) * traded
            fee[j] = f
            sum_notional += notional
            sum_fee += f
            traded_total += traded
    cash -= sum_notional + sum_fee
    min_cash = min(min_cash, cash)
    for j in range(n):
        d = delta[j]
        if d == 0:
            continue
        hb = st[HELD, j]
        absd = abs(d)
        closed = min(absd, abs(hb)) if d * hb < 0 else 0.0
        opened = absd - closed
        close_share = closed / absd
        if closed > 0:
            st[XQTY, j] += closed
            st[XNOT, j] += closed * px[j]
            st[FEE, j] += fee[j] * close_share
            if abs(hb) - closed <= 1e-12 * abs(hb):
                rec, nrec = _emit(st, ist, j, t, reasons[j], rec, nrec)
        if opened > 0:
            if st[EQTY, j] == 0:
                ist[EBAR, j] = t
                st[DIRN, j] = _sgn(d)
                st[BEST, j] = px[j]
                if fl[F_SL]:
                    st[DSL, j] = _g(gf[G_SL], s, sample, j)
                if fl[F_TP]:
                    st[DTP, j] = _g(gf[G_TP], s, sample, j)
                if fl[F_TSL]:
                    st[DTSL, j] = _g(gf[G_TSL], s, sample, j)
                if fl[F_ACT]:
                    st[DACT, j] = _g(gf[G_ACT], s, sample, j)
                if fl[F_TM]:
                    st[DTIME, j] = _g(gf[G_TM], s, sample, j)
            st[EQTY, j] += opened
            st[ENOT, j] += opened * px[j]
            st[FEE, j] += fee[j] * (1.0 - close_share)
        held = hb + d
        if abs(held) <= 1e-12 * max(abs(hb), absd):
            held = 0.0
        st[HELD, j] = held
    return cash, min_cash, traded_total, rec, nrec


@njit(**_OPTS)
def _execute(
    t, s, base, mark, immediate, st, ist, cash, min_cash, lev, gf, gb, fl, high, low, rec, nrec
):
    n = base.shape[0]
    delta = np.zeros(n)
    blocked = np.zeros(n, dtype=np.bool_)
    any_go = False
    for j in range(n):
        p = st[PEND, j]
        if np.isnan(p):
            continue
        if np.isnan(base[j]):  # no price to fill at on this bar: the order stays pending
            blocked[j] = True
            continue
        d = p - st[HELD, j]
        if d > 0 and fl[F_BUY] and not _g(gb[B_BUY], s, t, j):
            blocked[j] = True
        elif d < 0 and fl[F_SELL] and not _g(gb[B_SELL], s, t, j):
            blocked[j] = True
        else:
            delta[j] = d
            if d != 0:
                any_go = True
    traded = 0.0
    if any_go:
        slipped = np.ones(n)
        sample = t if immediate else max(t - 1, 0)
        cash, min_cash, traded, rec, nrec = _fill(
            t,
            s,
            delta,
            base,
            slipped,
            ist[PREASON],
            True,
            mark,
            sample,
            st,
            ist,
            cash,
            min_cash,
            lev,
            gf,
            fl,
            high,
            low,
            rec,
            nrec,
        )
    for j in range(n):
        if not np.isnan(st[PEND, j]) and not blocked[j]:
            st[PEND, j] = np.nan
    return cash, min_cash, traded, rec, nrec


@njit(**_OPTS)
def _stops(t, s, st, ist, cash, min_cash, lev, gf, gb, fl, o, high, low, rec, nrec):
    n = o.shape[1]
    percent = fl[F_PCT] != 0
    fire_delta = np.zeros(n)
    price = o[t].copy()
    slipped = np.zeros(n)
    reasons = np.zeros(n, dtype=np.int64)
    any_fire = False
    for j in range(n):
        held = st[HELD, j]
        if held == 0 or ist[EBAR, j] >= t:
            continue
        side = _sgn(held)
        entry = st[ENOT, j] / st[EQTY, j] if st[EQTY, j] > 0 else 1.0
        best = st[BEST, j]
        sl_off = st[DSL, j] * entry if percent else st[DSL, j]
        tp_off = st[DTP, j] * entry if percent else st[DTP, j]
        sl_level = entry - side * sl_off
        tp_level = entry + side * tp_off
        active = True
        if not np.isnan(st[DACT, j]):
            act_level = entry + side * (st[DACT, j] * entry if percent else st[DACT, j])
            active = side * (best - act_level) >= 0
        tsl_off = st[DTSL, j] * best if percent else st[DTSL, j]
        tsl_level = best - side * tsl_off if active else np.nan
        u_sl = side * sl_level
        u_tsl = side * tsl_level
        trail_wins = (not np.isnan(u_tsl)) and (np.isnan(u_sl) or u_tsl > u_sl)
        if np.isnan(u_sl):
            stop_u = u_tsl
        elif np.isnan(u_tsl):
            stop_u = u_sl
        else:
            stop_u = max(u_sl, u_tsl)
        stop_level = side * stop_u
        adverse = low[t, j] if side > 0 else high[t, j]
        favourable = high[t, j] if side > 0 else low[t, j]
        stop_hit = side * (stop_level - adverse) >= 0
        tp_hit = side * (favourable - tp_level) >= 0
        stop_gap = side * (stop_level - o[t, j]) >= 0
        tp_gap = side * (o[t, j] - tp_level) >= 0
        use_tp = tp_hit and (tp_gap or not stop_hit)
        use_stop = stop_hit and not use_tp
        if not (use_tp or use_stop):
            continue
        if use_tp:
            fill_price = o[t, j] if tp_gap else tp_level
            reason = R_TP
        else:
            fill_price = o[t, j] if stop_gap else stop_level
            reason = R_TSL if trail_wins else R_SL
        ok = True
        if side > 0 and fl[F_SELL] and not _g(gb[B_SELL], s, t, j):
            ok = False
        if side < 0 and fl[F_BUY] and not _g(gb[B_BUY], s, t, j):
            ok = False
        if not ok:  # triggered but not fillable: exit at the next executable open
            st[PEND, j] = 0.0
            ist[PREASON, j] = reason
            continue
        fire_delta[j] = -held
        price[j] = fill_price
        slipped[j] = 0.0 if use_tp else 1.0
        reasons[j] = reason
        any_fire = True
    traded = 0.0
    if any_fire:
        cash, min_cash, traded, rec, nrec = _fill(
            t,
            s,
            fire_delta,
            price,
            slipped,
            reasons,
            False,
            price,
            t,
            st,
            ist,
            cash,
            min_cash,
            lev,
            gf,
            fl,
            high,
            low,
            rec,
            nrec,
        )
    return cash, min_cash, traded, rec, nrec


@njit(**_OPTS)
def _decide(t, s, mode, kind, accumulate, eq, base, st, gf, gb, fl, c, new, price_mode):
    n = c.shape[1]
    equity = max(eq, 0.0)
    for j in range(n):
        new[j] = np.nan
        held = st[HELD, j]
        if mode == M_WEIGHTS:
            new[j] = _g(gf[G_W], s, t, j) * eq / c[t, j]
        elif mode == M_ORDERS:
            sz = _g(gf[G_SIZE], s, t, j)
            ref = base[j]
            if kind == K_AMOUNT:
                new[j] = held + sz
            elif kind == K_VALUE:
                new[j] = held + sz / ref
            elif kind == K_PERCENT:
                new[j] = held + sz * equity / ref
            elif kind == K_TAMOUNT:
                new[j] = sz
            elif kind == K_TVALUE:
                new[j] = sz / ref
            else:
                new[j] = sz * equity / ref
            if price_mode == P_ARRAY and np.isnan(ref):  # array price: no price, no order
                new[j] = np.nan
        else:
            sz = _g(gf[G_SIZE], s, t, j)
            if kind == K_AMOUNT:
                q = sz
            elif kind == K_VALUE:
                q = sz / c[t, j]
            else:
                q = sz * equity / c[t, j]
            valid = np.isfinite(q) and q > 0
            lin = fl[F_LIN] != 0 and _g(gb[B_LIN], s, t, j)
            lout = fl[F_LOUT] != 0 and _g(gb[B_LOUT], s, t, j)
            sin = fl[F_SIN] != 0 and _g(gb[B_SIN], s, t, j)
            sout = fl[F_SOUT] != 0 and _g(gb[B_SOUT], s, t, j)
            # same-direction entry/exit ties cancel first, then a long and a short entry cancel
            lin1, lo = lin and not lout, lout and not lin
            sin1, so = sin and not sout, sout and not sin
            li = lin1 and not sin1
            si = sin1 and not lin1
            target = np.nan
            if lo and held > 0:
                target = 0.0
            if so and held < 0:
                target = 0.0
            additive = kind != K_TPERCENT
            if li and valid and (held <= 0 or accumulate):
                b = held if (additive and held > 0) else 0.0
                target = b + q
            if si and valid and (held >= 0 or accumulate):
                b = held if (additive and -held > 0) else 0.0
                target = b - q
            new[j] = target


@njit(**_OPTS)
def run_set(s, o, h, l, c, gf, gb, flows, fl, mode, price_mode, kind, lev, init, keep):  # noqa: E741
    t_len, n = c.shape
    st = np.zeros((N_ROWS, n))
    ist = np.zeros((2, n), dtype=np.int64)
    for j in range(n):
        for row in (BEST, DSL, DTP, DTSL, DACT, DTIME, PEND):
            st[row, j] = np.nan
        ist[EBAR, j] = -1
    cash = init
    min_cash = init
    equity = np.empty(t_len)
    turnover = np.zeros(t_len)
    kept = np.empty((t_len, n)) if keep else np.empty((1, 1))
    rec = np.empty((64, N_REC))
    nrec = 0
    prev_eq = init
    immediate = price_mode != P_OPEN
    has_ohlc = fl[F_SL] or fl[F_TP] or fl[F_TSL]
    flow_row = 0 if flows.shape[0] == 1 else s
    base = np.empty(n)
    new = np.empty(n)
    for t in range(t_len):
        traded = 0.0
        if not immediate:
            live = False
            for j in range(n):
                if not np.isnan(st[PEND, j]):
                    live = True
            if live:
                cash, min_cash, tr, rec, nrec = _execute(
                    t,
                    s,
                    o[t],
                    o[t],
                    False,
                    st,
                    ist,
                    cash,
                    min_cash,
                    lev,
                    gf,
                    gb,
                    fl,
                    h,
                    l,
                    rec,
                    nrec,
                )
                traded += tr
        if has_ohlc:
            anyheld = False
            for j in range(n):
                if st[HELD, j] != 0:
                    anyheld = True
            if anyheld:
                cash, min_cash, tr, rec, nrec = _stops(
                    t, s, st, ist, cash, min_cash, lev, gf, gb, fl, o, h, l, rec, nrec
                )
                traded += tr
        if fl[F_TSL]:
            for j in range(n):
                held = st[HELD, j]
                if held > 0:
                    st[BEST, j] = max(st[BEST, j], h[t, j])
                elif held < 0:
                    st[BEST, j] = min(st[BEST, j], l[t, j])
        marked = 0.0
        for j in range(n):
            marked += st[HELD, j] * c[t, j]
        eq = cash + marked
        if fl[F_FLOWS]:
            flow = flows[flow_row, t]
            cash += flow
            eq += flow
            min_cash = min(min_cash, cash)
        if fl[F_TM]:
            for j in range(n):
                if st[HELD, j] != 0 and (t - ist[EBAR, j] + 1 >= st[DTIME, j]):
                    st[PEND, j] = 0.0
                    ist[PREASON, j] = R_TIME
        for j in range(n):
            if price_mode == P_ARRAY:
                base[j] = _g(gf[G_PRICE], s, t, j)
            else:
                base[j] = c[t, j]
        if immediate or t < t_len - 1:
            _decide(t, s, mode, kind, fl[F_ACC] != 0, eq, base, st, gf, gb, fl, c, new, price_mode)
            for j in range(n):
                if not np.isnan(new[j]):
                    st[PEND, j] = new[j]
                    ist[PREASON, j] = R_SIGNAL
        if immediate:
            live = False
            for j in range(n):
                if not np.isnan(st[PEND, j]):
                    live = True
            if live:
                cash, min_cash, tr, rec, nrec = _execute(
                    t,
                    s,
                    base,
                    c[t],
                    True,
                    st,
                    ist,
                    cash,
                    min_cash,
                    lev,
                    gf,
                    gb,
                    fl,
                    h,
                    l,
                    rec,
                    nrec,
                )
                traded += tr
                marked = 0.0
                for j in range(n):
                    marked += st[HELD, j] * c[t, j]
                eq = cash + marked
        equity[t] = eq
        if traded != 0:
            turnover[t] = traded / prev_eq
        prev_eq = eq
        if keep:
            for j in range(n):
                kept[t, j] = st[HELD, j] * c[t, j] / eq
    for j in range(n):  # trades still open at the last bar, valued at the last close
        if st[HELD, j] != 0:
            remaining = abs(st[HELD, j])
            st[XNOT, j] += remaining * c[t_len - 1, j]
            st[XQTY, j] += remaining
            rec, nrec = _emit(st, ist, j, t_len - 1, R_OPEN, rec, nrec)
    return equity, turnover, kept, min_cash, rec[:nrec]
