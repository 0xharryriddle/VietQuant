"""The validation section of the regime study: walk-forward, random benchmark, holdout."""

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime
from typing import Any

from vietquant.core.spec import (
    LabConfigError,
)
from vietquant.data.bars import MarketData
from vietquant.regimes.classify import (
    RegimeSpec,
)
from vietquant.regimes.study.common import _equity, _fin, _fins, _ms, _perf, _Subject
from vietquant.tables import Table


def _validation_section(
    cfg: Mapping[str, Any],
    single: MarketData,
    symbol: str,
    spec: RegimeSpec,
    subject: _Subject,
    ts: list[datetime],
    seed: int,
    ppy: int,
) -> tuple[dict[str, Table], dict[str, Any], dict[str, Any]]:
    from vietquant.features.panel import PERCENTILE_RANK, FeatureSpec, compute_features
    from vietquant.research import validation as val
    from vietquant.stats import rolling_percentile_rank

    try:
        fspec = FeatureSpec.parse(cfg["indicator"])
        panel = compute_features(single, [fspec], horizons=(1,))
    except ValueError as exc:
        raise LabConfigError(f"validation.indicator: {exc}") from None
    if len(fspec.columns) != 1:
        raise LabConfigError("validation.indicator must be a single-output indicator")
    raw = _fins(panel[fspec.columns[0]])
    window = cfg["percentile_window"]
    score = (
        raw
        if fspec.function == PERCENTILE_RANK
        else rolling_percentile_rank(raw, window, min_periods=max(2, window // 2))
    )
    returns = [0.0 if x is None else x for x in subject.returns]
    n = len(returns)
    shift = spec.shift
    hy, md = cfg["hysteresis"], cfg["min_duration"]
    holdout_at = (
        n if cfg["holdout_start"] is None
        else next((i for i, t in enumerate(ts) if t >= cfg["holdout_start"]), n)
    )  # fmt: skip
    common = dict(hysteresis=hy, min_duration=md, shift=shift, periods_per_year=ppy)
    try:
        chosen = val.select_threshold(returns[:holdout_at], score[:holdout_at], qs=cfg["qs"],
                                      **common)  # fmt: skip
        wf = val.walk_forward_filter(
            returns, score, ts, first_is_end=cfg["first_is_end"], step=cfg["step"],
            holdout_start=cfg["holdout_start"], qs=cfg["qs"], **common,
        )  # fmt: skip
    except ValueError as exc:
        raise LabConfigError(f"validation: {exc}") from None
    index: dict[object, int] = {t: i for i, t in enumerate(ts)}
    oos_pos: list[bool] = []
    for row in wf.folds.rows():
        start, stop = index[row["oos_start"]], index[row["oos_end"]] + 1
        sign, q = row["sign"], row["q"]
        assert isinstance(sign, int) and isinstance(q, float)  # walk_forward_filter's folds
        mask = val.filter_mask(score[:stop], sign=sign, q=q, hysteresis=hy, min_duration=md)
        pos = ([False] * shift + mask)[:stop]
        oos_pos.extend(pos[start:stop])
    oos_returns = list(wf.oos_returns)
    base_oos = [returns[index[t]] for t in wf.oos_ts]
    first_oos = index[wf.oos_ts[0]]
    oos_raw = [returns[i] for i in range(first_oos, first_oos + len(oos_returns))]
    tables: dict[str, Table] = {
        "threshold_curve": chosen["curve"],
        "walk_forward_folds": wf.folds,
        "walk_forward_oos": Table(
            {"ts": wf.oos_ts, "filtered_return": oos_returns, "unfiltered_return": base_oos,
             "position": oos_pos},
            name="walk_forward_oos",
        ),
        "threshold_stability": Table.from_rows(
            [wf.threshold_stability],
            ["q_mean", "q_std", "q_range", "sign_agreement", "n_changes"],
            name="threshold_stability",
        ),
    }  # fmt: skip
    assert len(oos_raw) == len(oos_returns)
    base_perf = _perf([None, *base_oos], None, ppy)
    info: dict[str, Any] = {
        "indicator": cfg["indicator"],
        "strategy": subject.key,
        "curve": chosen["curve"].to_dict(),
        "chosen": {k: _fin(chosen[k]) if k not in ("sign", "curve") else chosen[k]
                   for k in ("sign", "q", "sharpe", "smoothed")},
        "stitched": {"t": [_ms(t) for t in wf.oos_ts],
                     "filtered": _equity(oos_returns), "unfiltered": _equity(base_oos)},
        "folds": wf.folds.to_dict(),
        "random": None,
        "holdout": None,
    }  # fmt: skip
    summary: dict[str, Any] = {
        "indicator": cfg["indicator"],
        "strategy": subject.key,
        "chosen": info["chosen"],
        "walk_forward": {
            "folds": len(wf.folds),
            "stitched_sharpe": _fin(wf.stitched_sharpe),
            "unfiltered_oos_sharpe": _fin(base_perf["sharpe"]),
            "stability": {k: _fin(v) for k, v in wf.threshold_stability.items()},
        },
        "look_ahead": False,
        "random": None,
        "holdout": None,
    }
    if cfg["random"] is not None:
        # the random masks replace the real one, so they apply to the unfiltered returns
        bench = val.random_filter_benchmark(
            base_oos, oos_pos, n=cfg["random"]["n"], seed=seed,
            preserve=cfg["random"]["preserve"], periods_per_year=ppy,
        )  # fmt: skip
        tables["random_benchmark"] = bench["random"]
        sharpes = list(bench["random"]["sharpe"])
        info["random"] = {
            "sharpes": _fins(sharpes),
            "real_sharpe": _fin(bench["real_sharpe"]),
            "percentile": _fin(bench["percentile"]),
            "p_value": _fin(bench["p_value"]),
            "real_exposure": _fin(bench["real_exposure"]),
            "preserve": cfg["random"]["preserve"],
            "n": cfg["random"]["n"],
        }
        summary["random"] = {k: v for k, v in info["random"].items() if k != "sharpes"}
        summary["random"]["basis"] = "walk_forward_oos"
    if cfg["holdout_start"] is not None:
        holdout = val.Holdout(returns, score, ts, start=cfg["holdout_start"])
        hp = dict(sign=chosen["sign"], q=chosen["q"], **common)
        cached = False
        try:
            res = holdout.evaluate(**hp)
        except val.HoldoutUsedError:
            res = holdout.result
            cached = True
            if res is None or any(res.get(key) != value for key, value in hp.items()):
                raise LabConfigError(
                    "validation.holdout_start: this holdout was already evaluated in this "
                    "process with a different filter; a holdout can be used once"
                ) from None
        seg = returns[holdout_at:]
        unfiltered = _perf([None, *seg], None, ppy)
        info["holdout"] = {
            **{k: _fin(v) if isinstance(v, float) else v for k, v in res.items()},
            "start": _ms(ts[holdout_at]) if holdout_at < n else None,
            "unfiltered_sharpe": _fin(unfiltered["sharpe"]),
            "already_evaluated": cached,
        }
        summary["holdout"] = info["holdout"]
        tables["holdout"] = Table.from_rows(
            [info["holdout"]], list(info["holdout"]), name="holdout"
        )
    return tables, summary, info
