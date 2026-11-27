"""Tutorial 24: min-variance, min-CVaR and HERC on synthetic VN30-like data, then whole lots.

Run from the repository root:  python examples/portfolio/vn30_risk_measures.py
"""

import math
import random
from decimal import Decimal

from vietquant.portfolio import Constraints, minimum_variance, sample_covariance
from vietquant.portfolio.discrete import discrete_allocation
from vietquant.portfolio.hierarchical import herc
from vietquant.portfolio.meanrisk import mean_risk
from vietquant.portfolio.riskmeasures import measure_value

SECTORS = {
    "bank": ["VCB", "BID", "CTG", "TCB", "MBB", "VPB"],
    "industry": ["HPG", "GVR", "GAS", "PLX"],
    "consumer_tech": ["VNM", "MWG", "FPT", "MSN"],
}
NAMES = [s for group in SECTORS.values() for s in group]
SECTOR_OF = {s: g for g, members in SECTORS.items() for s in members}
JUMPY = {"HPG", "GVR", "MSN", "PLX", "TCB"}
PRICES = {  # illustrative VND prices, not quotes
    "VCB": "92500", "BID": "47000", "CTG": "34500", "TCB": "24000", "MBB": "26000",
    "VPB": "19500", "HPG": "27300", "GVR": "33000", "GAS": "71000", "PLX": "38000",
    "VNM": "62000", "MWG": "58000", "FPT": "118000", "MSN": "74000",
}  # fmt: skip


def synth_returns(n: int = 750, seed: int = 21):
    """Market and sector factors, fat tails, jumps in five names, a crash in the last 120 days."""
    rng = random.Random(seed)
    beta = {s: 0.7 + 0.6 * rng.random() for s in NAMES}
    vol = {s: 0.010 + 0.012 * rng.random() for s in NAMES}
    sector_vol = {"bank": 0.008, "industry": 0.010, "consumer_tech": 0.006}
    rows = []
    for t in range(n):
        crash = t >= n - 120 and (t - (n - 120)) % 40 < 4  # a few clustered bad days
        mkt = rng.gauss(0, 0.009) * (3.0 if crash else 1.0)
        sec = {g: rng.gauss(0, sector_vol[g]) for g in SECTORS}
        row = []
        for s in NAMES:
            shock = rng.gauss(0, 1) / math.sqrt(
                rng.gammavariate(3, 1 / 3)
            )  # t with 6 dof, unit var
            r = 0.0003 + beta[s] * mkt + sec[SECTOR_OF[s]] + vol[s] * shock
            if s in JUMPY and rng.random() < 0.012:
                r -= 0.045  # idiosyncratic bad news: small variance, ugly left tail
            row.append(max(-0.07, min(0.07, r)))  # HOSE band
        rows.append(row)
    return rows


def stats(weights, rows):
    series = [sum(w * r for w, r in zip(weights, row, strict=True)) for row in rows]
    mean = sum(series) / len(series)
    sd = (sum((x - mean) ** 2 for x in series) / (len(series) - 1)) ** 0.5
    return (
        sd * math.sqrt(252),
        measure_value("cvar", series, level=0.95),
        measure_value("mdd", series),
    )


def run():
    rows = synth_returns()
    train, test = rows[:630], rows[630:]
    cov = sample_covariance(train)
    cuts = {
        "min_variance": minimum_variance(cov, Constraints(upper=0.2), NAMES),
        "min_cvar": mean_risk(train, "cvar", "min_risk", level=0.95,
                              constraints=Constraints(upper=0.2), names=NAMES),
        "herc": herc(train, measure="cvar", names=NAMES),
    }  # fmt: skip
    print(f"{'':14}{'n_held':>7}{'max_w':>7}   {'in-sample':^26}   {'out-of-sample':^26}")
    sub = f"{'vol':>8}{'cvar95':>9}{'mdd':>8}"
    print(f"{'':14}{'':>7}{'':>7}   {sub}   {sub}")
    for name, alloc in cuts.items():
        w = alloc.weights
        a, b = stats(w, train), stats(w, test)
        held = sum(x > 1e-4 for x in w)
        print(f"{name:14}{held:>7}{max(w):>7.3f}   {a[0]:>8.3f}{a[1]:>9.4f}{a[2]:>8.3f}   "
              f"{b[0]:>8.3f}{b[1]:>9.4f}{b[2]:>8.3f}")  # fmt: skip
    return rows, train, cov, cuts


def sectors_and_lots(train, cuts):
    # sector constraints: banks at most 30% in total, each name at most 15%
    caps = Constraints(
        upper=0.15, groups={"bank": SECTORS["bank"]}, group_bounds={"bank": (None, 0.30)}
    )
    capped = mean_risk(train, "cvar", "min_risk", level=0.95, constraints=caps, names=NAMES)
    for label, alloc in (
        ("min_cvar, upper=0.2", cuts["min_cvar"]),
        ("min_cvar + bank cap", capped),
    ):
        w = alloc.as_dict()
        by_sector = {g: sum(w[s] for s in m) for g, m in SECTORS.items()}
        print(
            label,
            {g: round(x, 3) for g, x in by_sector.items()},
            "cvar",
            round(alloc.info["risk"], 4),
        )

    # whole lots: 500 million VND, 100-share board lots
    fees = lambda symbol, notional: notional * Decimal("0.0015")  # noqa: E731 placeholder rate
    weights = {k: v for k, v in capped.as_dict().items() if v > 1e-6}
    for method in ("greedy", "exact"):
        res = discrete_allocation(weights, PRICES, "500000000", lots=100, method=method, fees=fees)
        print(
            method,
            "gap",
            round(res.tracking_gap, 4),
            "leftover",
            round(res.leftover),
            res.notes[0],
        )
    print("shares:", res.shares)
    cont = {k: round(v, 3) for k, v in weights.items()}
    real = {k: round(v, 3) for k, v in res.weights.items()}
    print("target", cont)
    print("actual", real)
    print("max abs weight error", round(max(abs(cont[k] - real.get(k, 0)) for k in cont), 4))
    assert res.spent + res.leftover == res.cash


if __name__ == "__main__":
    rows, train, cov, cuts = run()
    sectors_and_lots(train, cuts)
