from __future__ import annotations

import json
import math
from datetime import UTC, datetime, timedelta

import pytest

from vietquant.features import FactorReport, factor_report, spearman
from vietquant.features.panel import average_ranks
from vietquant.tables import Table

N_SYMBOLS = 10
N_DATES = 12
DATES = [datetime(2024, 1, 1, tzinfo=UTC) + timedelta(days=i) for i in range(N_DATES)]


def panel(factor_fn, return_fn, horizons=(1, 5)):
    cols = {"symbol": [], "ts": [], "alpha": []} | {f"fwd_ret_{h}": [] for h in horizons}
    for d, ts in enumerate(DATES):
        for s in range(N_SYMBOLS):
            cols["symbol"].append(f"S{s:02d}")
            cols["ts"].append(ts)
            cols["alpha"].append(factor_fn(d, s))
            for h in horizons:
                cols[f"fwd_ret_{h}"].append(return_fn(d, s, h))
    return Table(cols)


def test_spearman_known_values():
    assert spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert spearman([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)
    # monotone but non-linear is still perfect
    assert spearman([1, 2, 3, 4], [1, 8, 27, 1000]) == pytest.approx(1.0)
    # ties share rank: ranks (1, 2.5, 2.5, 4) vs (1, 2, 3, 4)
    assert average_ranks([1, 2, 2, 4]) == [1.0, 2.5, 2.5, 4.0]
    assert spearman([1, 2, 2, 4], [1, 2, 3, 4]) == pytest.approx(0.9486832980505138)
    assert spearman([1, 1, 1], [1, 2, 3]) is None
    with pytest.raises(ValueError):
        spearman([1, 2], [1])


def test_perfect_factor_has_unit_ic_and_monotone_quantiles():
    report = factor_report(
        panel(lambda d, s: s, lambda d, s, h: 0.001 * s * h), "alpha", horizons=(1, 5)
    )
    assert isinstance(report, FactorReport)
    assert len(report.ic) == N_DATES * 2
    assert all(v == pytest.approx(1.0) for v in report.ic["ic"])
    rows = {r["horizon"]: r for r in report.ic_summary.rows()}
    assert rows[1]["mean_ic"] == pytest.approx(1.0)
    assert rows[1]["hit_rate"] == 1.0 and rows[1]["n_dates"] == N_DATES
    assert rows[1]["std_ic"] == pytest.approx(0.0, abs=1e-12)
    q = [r for r in report.quantile_returns.rows() if r["horizon"] == 5]
    means = [r["mean_return"] for r in q]
    assert [r["quantile"] for r in q] == [1, 2, 3, 4, 5]
    assert means == sorted(means) and means[-1] > means[0]
    assert all(r["count"] == N_DATES * N_SYMBOLS // 5 for r in q)
    assert report.summary["long_short_return"]["5"] == pytest.approx(means[-1] - means[0])
    # a stable factor never rotates names between quantiles
    assert set(report.turnover["turnover"]) == {0.0}
    assert report.summary["mean_turnover"] == 0.0


def test_inverted_factor_has_negative_ic_and_spread():
    report = factor_report(
        panel(lambda d, s: -s, lambda d, s, h: 0.001 * s), "alpha", horizons=(1,)
    )
    assert all(v == pytest.approx(-1.0) for v in report.ic["ic"])
    assert report.summary["mean_ic"]["1"] == pytest.approx(-1.0)
    assert report.summary["long_short_return"]["1"] < 0
    assert report.ic_summary["hit_rate"] == (0.0,)


def test_alternating_ic_gives_zero_mean_and_stats():
    sign = lambda d: 1 if d % 2 == 0 else -1  # noqa: E731
    report = factor_report(
        panel(lambda d, s: s, lambda d, s, h: sign(d) * 0.001 * s), "alpha", horizons=(1,)
    )
    row = next(report.ic_summary.rows())
    assert row["mean_ic"] == pytest.approx(0.0, abs=1e-12)
    assert row["hit_rate"] == 0.5
    assert row["std_ic"] == pytest.approx(math.sqrt(N_DATES / (N_DATES - 1)))
    assert row["t_stat"] == pytest.approx(0.0, abs=1e-9)


def test_turnover_of_rotating_factor_is_full():
    # the factor order reverses every date, so top and bottom quantile swap completely
    report = factor_report(
        panel(lambda d, s: s if d % 2 == 0 else -s, lambda d, s, h: 0.0), "alpha", horizons=(1,)
    )
    by_q = {}
    for r in report.turnover.rows():
        by_q.setdefault(r["quantile"], []).append(r["turnover"])
    assert set(by_q[1]) == {1.0} and set(by_q[5]) == {1.0}
    assert len(by_q[1]) == N_DATES - 1
    assert report.summary["mean_turnover"] == pytest.approx(
        sum(r for v in by_q.values() for r in v) / sum(len(v) for v in by_q.values())
    )


def test_missing_values_and_thin_dates_are_skipped():
    base = panel(lambda d, s: s, lambda d, s, h: 0.01 * s, horizons=(1,))
    rows = list(base.rows())
    for row in rows:
        if row["ts"] == DATES[0] and row["symbol"] >= "S02":
            row["alpha"] = None  # only 2 usable names on the first date -> skipped
        if row["ts"] == DATES[1]:
            row["fwd_ret_1"] = None  # no labels on the second date
    table = Table.from_rows(rows, base.columns)
    report = factor_report(table, "alpha", horizons=(1,))
    assert DATES[0] not in report.ic["ts"] and DATES[1] not in report.ic["ts"]
    assert report.ic_summary["n_dates"] == (N_DATES - 2,)
    # turnover is skipped across the thin first date but resumes afterwards
    assert DATES[0] not in report.turnover["ts"]


def test_report_is_deterministic_and_to_dict_is_json_safe():
    table = panel(lambda d, s: (s * 7 + d) % 10, lambda d, s, h: ((s * 3 + d * h) % 7) * 0.01)
    a, b = (
        factor_report(table, "alpha", horizons=(1, 5)),
        factor_report(table, "alpha", horizons=(1, 5)),
    )
    assert a.to_dict() == b.to_dict()
    payload = json.loads(json.dumps(a.to_dict()))
    assert set(payload) == {
        "factor",
        "summary",
        "ic",
        "ic_summary",
        "quantile_returns",
        "turnover",
    }
    assert payload["ic"]["ts"][0].startswith("2024-01-01")
    assert payload["summary"]["horizons"] == [1, 5]


def test_default_horizon_21_requires_its_label():
    table = panel(lambda d, s: s, lambda d, s, h: 0.01 * s, horizons=(1, 5))
    with pytest.raises(ValueError, match="fwd_ret_21"):
        factor_report(table, "alpha")


@pytest.mark.parametrize(
    "kwargs",
    [
        {"factor": "nope"},
        {"factor": "alpha", "quantiles": 1},
        {"factor": "alpha", "quantiles": 2.5},
        {"factor": "alpha", "horizons": ()},
        {"factor": "alpha", "horizons": (0,)},
        {"factor": "alpha", "horizons": (1, 1)},
        {"factor": "alpha", "horizons": (7,)},
    ],
)
def test_bad_arguments_rejected(kwargs):
    table = panel(lambda d, s: s, lambda d, s, h: 0.01 * s, horizons=(1, 5))
    kwargs = {"horizons": (1,), **kwargs}
    with pytest.raises(ValueError):
        factor_report(table, **kwargs)


def test_missing_ts_column_rejected():
    with pytest.raises(ValueError, match="ts"):
        factor_report(
            Table({"symbol": ["a"], "alpha": [1.0], "fwd_ret_1": [0.1]}), "alpha", horizons=(1,)
        )
