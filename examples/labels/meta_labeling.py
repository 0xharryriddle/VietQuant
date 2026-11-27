"""Tutorial 23: CUSUM events -> triple-barrier labels -> meta-labelling -> weights -> CPCV.

Run from the repository root:  python examples/labels/meta_labeling.py
"""

import math
import random
from datetime import UTC, datetime, timedelta

from vietquant.features.events import cusum_events, daily_vol
from vietquant.features.labels import triple_barrier
from vietquant.markets import get_market
from vietquant.ml.cv import cpcv_evaluate
from vietquant.ml.sampling import sample_weights, windows_on_bars
from vietquant.tables import Table

# --- 1. synthetic HOSE stock: persistent drift regimes, prices in VND on the tick ladder ----------


def tick(price: float) -> int:
    return 10 if price < 10_000 else 50 if price < 50_000 else 100


def snap(price: float) -> float:
    return round(price / tick(price)) * tick(price)


def make_series(n: int = 1500, seed: int = 11):
    rng = random.Random(seed)
    drift, close = 0.0, 25_000.0
    o, h, lw, c, v, ts = [], [], [], [], [], []
    day = datetime(2019, 1, 2, 8, tzinfo=UTC)
    for _ in range(n):
        if rng.random() < 0.03:  # regimes last about 33 days
            drift = rng.choice([-0.0015, 0.0, 0.0, 0.0015])
        while day.weekday() >= 5:
            day += timedelta(days=1)
        ref = close
        ret = max(-0.065, min(0.065, drift + rng.gauss(0, 0.014)))
        new_close = snap(ref * math.exp(ret))
        op = snap(ref * math.exp(rng.gauss(0, 0.004)))
        hi = snap(max(op, new_close) * (1 + abs(rng.gauss(0, 0.005))))
        lo = snap(min(op, new_close) * (1 - abs(rng.gauss(0, 0.005))))
        lo_band, hi_band = ref * 0.93, ref * 1.07  # keep every price inside the HOSE band
        op, new_close = (min(max(x, lo_band), hi_band) for x in (op, new_close))
        hi, lo = min(max(hi, op, new_close), hi_band), max(min(lo, op, new_close), lo_band)
        o.append(snap(op))
        h.append(snap(hi))
        lw.append(snap(lo))
        c.append(new_close)
        v.append(int(1_000_000 * math.exp(rng.gauss(0, 0.4))))
        ts.append(day)
        close, day = new_close, day + timedelta(days=1)
    return ts, o, h, lw, c, v


def sma(x, n):
    out = [math.nan] * len(x)
    for i in range(n - 1, len(x)):
        out[i] = sum(x[i - n + 1 : i + 1]) / n
    return out


def run():
    ts, o, h, lw, c, v = make_series()
    n = len(c)
    print(f"bars {n}, {ts[0]:%Y-%m-%d} .. {ts[-1]:%Y-%m-%d}, close {c[0]:.0f} .. {c[-1]:.0f}")

    # --- 2. CUSUM events and the primary model (long when SMA10 > SMA30) -------------------------
    vol = daily_vol(c, ts, span=50)
    events = cusum_events(c, 0.03, log=True)
    fast, slow = sma(c, 10), sma(c, 30)
    events = [i for i in events if i >= 60 and fast[i] > slow[i] and vol[i] == vol[i]]
    print(f"CUSUM events with the primary long: {len(events)}")

    # --- 3. triple barrier under HOSE rules ---------------------------------------------------
    hose = get_market("vn.hose")
    labels = triple_barrier(
        c,
        ts,
        events,
        target=vol,
        pt_sl=(2, 1),
        vertical_bars=10,
        side=1,
        open=o,
        high=h,
        low=lw,
        rules=hose,
        min_hold_bars=2,
        min_ret=0.005,
        symbol="AAA",
    )
    print(f"labelled events: {len(labels)}")
    # the same events labelled three ways: what the venue rules change
    variants = {
        "close-only": {},
        "ohlc, no hold": {"open": o, "high": h, "low": lw},
        "ohlc + HOSE + T+2": {"open": o, "high": h, "low": lw, "rules": hose, "min_hold_bars": 2},
    }
    for name, extra in variants.items():
        alt = triple_barrier(
            c,
            ts,
            events,
            target=vol,
            pt_sl=(2, 1),
            vertical_bars=10,
            side=1,
            min_ret=0.005,
            **extra,
        )
        win = sum(alt["label"]) / len(alt)
        print(f"  {name:18} win rate {win:.3f}  mean ret {sum(alt['ret']) / len(alt):+.5f}")
    touches = {}
    for t in labels["touch"]:
        touches[t] = touches.get(t, 0) + 1
    print("touches:", touches, "| primary win rate:", round(sum(labels["label"]) / len(labels), 3))
    print(
        "band-clipped barriers:",
        sum(bool(x) for x in labels["band_clipped"]),
        "| gap exits:",
        sum(bool(x) for x in labels["gap"]),
        "| both barriers in one bar:",
        sum(bool(x) for x in labels["both_touched"]),
    )

    # --- 4. features known at the event bar, then the meta-model panel -----------------------
    idx = {t: i for i, t in enumerate(ts)}
    rows = [idx[t] for t in labels["ts"]]
    feat = {
        "ret5": [c[i] / c[i - 5] - 1 for i in rows],
        "ret20": [c[i] / c[i - 20] - 1 for i in rows],
        "vol": [vol[i] for i in rows],
        "gap_sma": [fast[i] / slow[i] - 1 for i in rows],
        "vol_ratio": [v[i] / (sum(v[i - 20 : i]) / 20) for i in rows],
    }
    panel = Table(
        {
            "ts": list(labels["ts"]),
            "t1": list(labels["t1"]),
            **feat,
            "label": list(labels["label"]),
            "ret": list(labels["ret"]),
        }
    )

    # --- 5. sample weights from label overlap ---------------------------------------------
    windows = windows_on_bars(ts, list(labels["ts"]), list(labels["t1"]))
    logret = [0.0] + [math.log(c[i] / c[i - 1]) for i in range(1, n)]
    weights = sample_weights(windows, logret, scheme="return")
    mean_w = sum(weights) / len(weights)
    print(f"weights: min {min(weights):.2f}  mean {mean_w:.2f}  max {max(weights):.2f}")
    return panel, weights


FEATURES = ["ret5", "ret20", "vol", "gap_sma", "vol_ratio"]


def meta_model(panel, weights, kind, use_weights=True, permute=None):
    """Return a ``fit_predict(train, test)`` giving P(primary trade wins) for each test row.

    ``permute`` (a list of row indices) shuffles the feature rows: a null with no information.
    """
    import numpy as np  # the [ml] extra
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    n = len(panel)
    x = np.array([[panel[f][i] for f in FEATURES] for i in range(n)])
    if permute is not None:
        x = x[permute]
    y, w = np.array(panel["label"]), np.array(weights)

    def fit_predict(train, test):
        train, test = list(train), list(test)
        if kind == "forest":
            model = RandomForestClassifier(200, min_samples_leaf=5, random_state=0)
            model.fit(x[train], y[train], sample_weight=w[train] if use_weights else None)
        else:
            model = make_pipeline(StandardScaler(), LogisticRegression(C=0.5))
            model.fit(
                x[train],
                y[train],
                logisticregression__sample_weight=w[train] if use_weights else None,
            )
        return list(model.predict_proba(x[test])[:, 1])

    return fit_predict


def cpcv(panel, fit_predict, threshold=0.4):
    """Mean return per trade the meta-model approves (P >= threshold), over the CPCV paths."""
    ret = panel["ret"]

    def metric(rows, probs):
        taken = [ret[i] for i, p in zip(rows, probs, strict=True) if p >= threshold]
        return sum(taken) / len(taken) if taken else 0.0

    return cpcv_evaluate(
        panel,
        fit_predict,
        metric,
        n_groups=6,
        n_test_groups=2,
        horizon=10,
        embargo=5,
        label_end="t1",
    )


if __name__ == "__main__":
    panel, weights = run()
    ret = panel["ret"]
    print("\nmean return per trade, every primary signal:", round(sum(ret) / len(ret), 5))
    for kind, use_weights in (("logistic", True), ("logistic", False), ("forest", True)):
        res = cpcv(panel, meta_model(panel, weights, kind, use_weights))
        name = f"{kind}{'' if use_weights else ' (no weights)'}"
        paths = [round(m, 4) for m in res.metrics]
        print(f"{name:22} paths {paths}  mean {res.mean:.5f}  std {res.std:.5f}")
    # a null with no information: shuffle which feature row goes with which label
    rng = random.Random(5)
    null = []
    for _ in range(20):
        perm = list(range(len(panel)))
        rng.shuffle(perm)
        null.append(cpcv(panel, meta_model(panel, weights, "logistic", permute=perm)).mean)
    null.sort()
    lo, mid, hi = null[0], null[10], null[-1]
    print(f"shuffled-feature null, 20 runs: min {lo:.5f}  median {mid:.5f}  max {hi:.5f}")
