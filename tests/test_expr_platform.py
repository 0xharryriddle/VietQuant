"""Processors (fit/transform separation), the verified disk cache, expression screens, the CLI."""

from __future__ import annotations

import argparse
import math
import statistics
from datetime import UTC, date, datetime
from decimal import Decimal

import pytest

from vietquant import layers
from vietquant.core.domain import Bar
from vietquant.data.bars import MarketData, synthetic_universe, write_bars_csv
from vietquant.data.screen import screen
from vietquant.data.universe import Listing, Universe
from vietquant.features import processors as processors_module
from vietquant.features.cache import CacheError, ExprCache
from vietquant.features.expr import compile_expr
from vietquant.features.processors import (
    CSRankNorm,
    CSZFillna,
    CSZScoreNorm,
    DropnaLabel,
    Fillna,
    MinMaxNorm,
    NotFittedError,
    Pipeline,
    ProcessInf,
    RobustZScoreNorm,
    ZScoreNorm,
)
from vietquant.plugins import PluginError
from vietquant.tables import Table

SYMS = ["AAA", "BBB", "CCC", "DDD", "EEE"]


@pytest.fixture(scope="module")
def data() -> MarketData:
    _, bars = synthetic_universe(SYMS, start=datetime(2024, 1, 2, tzinfo=UTC), periods=90, seed=5)
    return MarketData.from_bars(bars)


def panel(n_days=6, seed=0):
    import random

    rng = random.Random(seed)
    cols = {"symbol": [], "ts": [], "f1": [], "f2": [], "LABEL0": []}
    for d in range(n_days):
        for s in range(5):
            cols["symbol"].append(f"S{s}")
            cols["ts"].append(datetime(2024, 1, 1 + d, tzinfo=UTC))
            cols["f1"].append(rng.gauss(10, 3))
            cols["f2"].append(rng.gauss(-5, 0.5) * (1 + d))
            cols["LABEL0"].append(rng.gauss(0, 0.02))
    return Table(cols)


# ------------------------------------------------------------------ processors
def test_cs_zscore_and_rank_norm_per_timestamp():
    t = panel()
    z = CSZScoreNorm().transform(t)
    for d in range(6):
        vals = [z["f1"][i] for i in range(len(t)) if t["ts"][i] == t["ts"][d * 5]]
        assert statistics.fmean(vals) == pytest.approx(0, abs=1e-12)
        assert statistics.stdev(vals) == pytest.approx(1.0)
    assert z["LABEL0"] == t["LABEL0"]  # label columns are not features
    r = CSRankNorm(["f1"]).transform(t)
    first = [r["f1"][i] for i in range(5)]
    ranks = sorted(first)
    assert ranks == pytest.approx([((k + 1) / 5 - 0.5) * 3.46 for k in range(5)])


def test_robust_cs_zscore_clips():
    t = Table(
        {
            "symbol": list("ABCDE"),
            "ts": [datetime(2024, 1, 1, tzinfo=UTC)] * 5,
            "x": [1.0, 2, 3, 4, 1000.0],
        }
    )
    out = CSZScoreNorm(method="robust").transform(t)["x"]
    assert out[-1] == 3.0 and out[2] == 0.0


def test_stateful_processors_fit_on_train_only():
    train, test = panel(4, seed=1), panel(4, seed=2)
    for proc in (ZScoreNorm(), RobustZScoreNorm(clip_outlier=False), MinMaxNorm()):
        with pytest.raises(NotFittedError):
            proc.transform(test)
        proc.fit(train)
        a = proc.transform(test)
        # refitting on different data must not change a fitted processor's output unless fit() runs
        proc.transform(panel(4, seed=3))
        assert proc.transform(test) == a
        # a processor fitted on the test table gives different output: the leak fit() separates
        leaky = type(proc)(
            **({"clip_outlier": False} if isinstance(proc, RobustZScoreNorm) else {})
        )
        assert leaky.fit(test).transform(test) != a
    z = ZScoreNorm().fit(train)
    mean, std = statistics.fmean(train["f1"]), statistics.pstdev(train["f1"])
    assert z.transform(test)["f1"][0] == pytest.approx((test["f1"][0] - mean) / std)
    assert z.transform(train)["f1"] != train["f1"] and "LABEL0" in z.transform(train).columns


def test_robust_zscore_and_minmax_values():
    t = Table(
        {
            "symbol": ["A"] * 5,
            "ts": [datetime(2024, 1, d, tzinfo=UTC) for d in range(1, 6)],
            "x": [1.0, 2, 3, 4, 100],
        }
    )
    rz = RobustZScoreNorm().fit(t)
    med, mad = 3.0, 1.0
    assert rz.transform(t)["x"][0] == pytest.approx((1 - med) / ((mad + 1e-12) * 1.4826))
    assert rz.transform(t)["x"][4] == 3.0  # clipped
    mm = MinMaxNorm().fit(t)
    assert mm.transform(t)["x"] == pytest.approx([0, 1 / 99, 2 / 99, 3 / 99, 1])
    const = Table(
        {
            "symbol": ["A"] * 3,
            "ts": [datetime(2024, 1, d, tzinfo=UTC) for d in range(1, 4)],
            "x": [2.0] * 3,
        }
    )
    assert MinMaxNorm().fit(const).transform(const)["x"] == (2.0, 2.0, 2.0)
    assert ZScoreNorm().fit(const).transform(const)["x"] == (2.0, 2.0, 2.0)


def test_fillna_inf_and_dropna_label():
    nan = float("nan")
    t = Table(
        {
            "symbol": ["A", "B", "C", "A", "B", "C"],
            "ts": [datetime(2024, 1, 1, tzinfo=UTC)] * 3 + [datetime(2024, 1, 2, tzinfo=UTC)] * 3,
            "x": [1.0, math.inf, 3.0, None, nan, -math.inf],
            "LABEL0": [0.1, None, 0.3, 0.4, 0.5, nan],
        }
    )
    inf_out = ProcessInf().transform(t)["x"]
    assert inf_out[1] == 2.0 and inf_out[5] is None  # mean of the finite values of that day
    assert (
        Fillna(["x"]).transform(t)["x"][3] == 0.0 and Fillna(["x"], 9).transform(t)["x"][4] == 9.0
    )
    assert CSZFillna(["x"]).transform(t)["x"][3] is None  # no finite value that day except none
    kept = DropnaLabel().transform(t)
    assert list(kept["symbol"]) == ["A", "C", "A", "B"]
    with pytest.raises(ValueError, match="label"):
        DropnaLabel().transform(
            Table({"symbol": ["A"], "ts": [datetime(2024, 1, 1, tzinfo=UTC)], "x": [1.0]})
        )
    with pytest.raises(ValueError, match="missing column"):
        Fillna(["nope"]).transform(t)


def test_pipeline_fit_transform_and_infer_skips_train_only_steps():
    train, test = panel(5, seed=1), panel(3, seed=2)
    first_test_label = test["LABEL0"][0]
    cut = Table({c: list(test[c]) for c in test.columns} | {"LABEL0": [None] * len(test)})
    pipe = Pipeline([ProcessInf(), ZScoreNorm(), Fillna(), DropnaLabel()])
    pipe.fit(train)
    inferred = pipe.transform(cut, infer=True)
    assert len(inferred) == len(cut)  # rows without label survive inference
    assert len(pipe.transform(cut)) == 0  # ... and are dropped for training
    assert first_test_label is not None
    # state round trip keeps the fitted statistics
    clone = Pipeline.from_dict(pipe.to_dict())
    assert clone.transform(test, infer=True) == pipe.transform(test, infer=True)
    with pytest.raises(ValueError, match="unknown processor"):
        Pipeline.from_dict([{"type": "Nope", "state": {}}])
    with pytest.raises(ValueError):
        Pipeline([])


def test_default_alpha360_processors_run(data):
    from vietquant.features.alpha360 import alpha360, default_processors

    table = alpha360(data, window=4, label=True, engine="python")
    infer, learn = default_processors()
    train = table
    out = learn.fit_transform(infer.fit_transform(train))
    assert all(v is not None for v in out["LABEL0"])
    assert all(v is not None for v in out["CLOSE3"])


# ------------------------------------------------------------------ cache
def test_cache_hit_equals_recompute_bitwise_and_keys_on_inputs(tmp_path, data):
    cache = ExprCache(tmp_path / "c")
    text = "Mean($close, 5) / Std($close, 20) + CSRank($volume)"
    first = cache.evaluate(text, data, engine="python")
    again = cache.evaluate(text, data, engine="python")
    assert (cache.stats.misses, cache.stats.hits, cache.stats.writes) == (1, 1, 1)
    assert first == again == compile_expr(text).evaluate(data, engine="python")
    assert len(cache) == 1

    # different data, symbols, engine, vwap or expression -> different entries
    other = MarketData.from_bars(
        [
            Bar(b.symbol, b.ts_ns, b.open, b.high, b.low, b.close, b.volume + 1)
            for s in data.symbols
            for b in data.rows(s)
        ]
    )
    cache.evaluate(text, other, engine="python")
    cache.evaluate(text, data, ["AAA", "BBB"], engine="python")
    cache.evaluate("Mean($close, 5)", data, engine="python")
    assert len(cache) == 4 and cache.stats.hits == 1
    k1 = cache.key(text, data, engine="python")
    assert cache.key("Mean($close,5)", data) == cache.key("Mean( $close , 5.0 )", data)
    assert k1 != cache.key(text, data, engine="python", vwap="typical")


def test_strict_cache_cannot_substitute_a_different_close_for_the_same_symbol(tmp_path):
    cache = ExprCache(tmp_path, strict=True)
    for close, volume in ((12, 34), (123, 4), (12, 34)):
        bar = Bar("A", 1, Decimal(100), Decimal(200), Decimal(1), Decimal(close), Decimal(volume))
        data = MarketData.from_bars([bar])
        result = cache.evaluate("$close", data, engine="python")
        assert result["value"] == (close,)
        assert result == compile_expr("$close").evaluate(data, engine="python")
    assert (cache.stats.misses, cache.stats.hits) == (2, 1)


def test_explicit_fingerprint_does_not_reuse_a_legacy_cache_key(tmp_path, data, monkeypatch):
    from vietquant.features import cache as storage

    cache = ExprCache(tmp_path, strict=True)
    with monkeypatch.context() as legacy:
        legacy.setattr(storage, "_VERSION", 1)
        key = cache.key("$close", data, engine="python", fingerprint="precomputed")
        cache.path(key).write_bytes(b"VQEXPR1\n")
    result = cache.evaluate("$close", data, engine="python", fingerprint="precomputed")
    assert result == compile_expr("$close").evaluate(data, engine="python")
    assert cache.stats.misses == 1 and cache.stats.corrupt == 0


def test_cache_numpy_and_python_entries_are_separate(tmp_path, data):
    pytest.importorskip("numpy")
    cache = ExprCache(tmp_path / "c")
    a = cache.evaluate("Corr($close, $volume, 9)", data, engine="python")
    b = cache.evaluate("Corr($close, $volume, 9)", data, engine="numpy")
    assert len(cache) == 2
    for x, y in zip(a["value"], b["value"], strict=True):
        assert (x is None and y is None) or abs(x - y) < 1e-12


def test_cache_detects_corruption_and_recomputes(tmp_path, data):
    cache = ExprCache(tmp_path / "c")
    good = cache.evaluate("Mean($close, 3)", data, engine="python")
    (entry,) = list((tmp_path / "c").glob("*.vqx"))
    raw = bytearray(entry.read_bytes())
    raw[-5] ^= 0xFF  # flip payload bits
    entry.write_bytes(bytes(raw))
    again = cache.evaluate("Mean($close, 3)", data, engine="python")
    assert again == good and cache.stats.corrupt == 1 and cache.stats.writes == 2
    entry.write_bytes(b"garbage")
    strict = ExprCache(tmp_path / "c", strict=True)
    with pytest.raises(CacheError, match="verification"):
        strict.evaluate("Mean($close, 3)", data, engine="python")
    assert not entry.exists()  # the bad entry was discarded


def test_cache_eviction_and_clear(tmp_path, data):
    cache = ExprCache(tmp_path / "c", max_bytes=1)
    cache.evaluate("Mean($close, 3)", data, engine="python")
    cache.evaluate("Mean($close, 4)", data, engine="python")
    assert len(cache) == 1  # only the newest survives a 1-byte budget
    assert cache.clear() == 1 and len(cache) == 0
    with pytest.raises(ValueError):
        ExprCache(tmp_path, max_bytes=0)


def test_cache_default_directory_from_environment(tmp_path, monkeypatch, data):
    monkeypatch.setenv("VIETQUANT_CACHE_DIR", str(tmp_path / "env"))
    ExprCache().evaluate("$close", data, engine="python")
    assert list((tmp_path / "env").glob("*.vqx"))


# ------------------------------------------------------------------ screens
def test_liquidity_floor_and_top_n_screens(data):
    value = {s: [float(b.close * b.volume) for b in data.rows(s)] for s in SYMS}
    floor = sorted(v[40] for v in value.values())[2]
    res = screen(data, f"$close * $volume >= {floor!r}")
    stamp = data.series("AAA", "close")[0][40]
    assert set(res.members(stamp)) == {s for s in SYMS if value[s][40] >= floor}

    top2 = screen(data, "CSRankDesc($close * $volume) <= 2")
    for i in (10, 40, 80):
        ts = data.series("AAA", "close")[0][i]
        ranked = sorted(SYMS, key=lambda s: -value[s][i])[:2]
        assert set(top2.members(ts)) == set(ranked)
    assert set(top2.counts().values()) == {2}


def test_screen_is_point_in_time(data):
    text = "Mean($close * $volume, 20) > 0 & CSRankDesc(Mean($close * $volume, 10)) <= 3"
    full = screen(data, text)
    cut = data.timeline[50]
    part = screen(data.between(data.timeline[0], cut), text)
    for s in SYMS:
        n = len(part.member[part.symbols.index(s)])
        assert full.member[full.symbols.index(s)][:n] == part.member[part.symbols.index(s)]


def test_screen_lag_and_filter(data):
    now = screen(data, "$close > $open")
    lagged = screen(data, "$close > $open", lag=1)
    for s in SYMS:
        a, b = now.member[now.symbols.index(s)], lagged.member[lagged.symbols.index(s)]
        assert b[0] is False and b[1:] == a[:-1]
    table = compile_expr("$close").evaluate(data, engine="python")
    kept = now.filter(table)
    assert 0 < len(kept) < len(table)
    flags = {(r["symbol"], r["ts"]): r["member"] for r in now.to_table().rows()}
    assert all(flags[(r["symbol"], r["ts"])] for r in kept.rows())


def test_screen_with_point_in_time_universe(data):
    first = datetime.fromtimestamp(data.series("AAA", "close")[0][30] / 1e9, UTC).date()
    uni = Universe(
        [Listing(s, "vn.hose", date(2024, 1, 1)) for s in SYMS[:4]]
        + [Listing("EEE", "vn.hose", first)]
    )
    res = screen(data, "CSRankDesc($close) <= 1", universe=uni)
    before = data.series("AAA", "close")[0][10]
    after = data.series("AAA", "close")[0][60]
    assert "EEE" not in res.members(before)  # not yet listed: excluded and not ranked
    assert len(res.members(after)) == 1
    with pytest.raises(ValueError, match="unknown to the universe"):
        screen(data, "$close > 0", universe=Universe([Listing("AAA", "vn.hose", date(2024, 1, 1))]))
    with pytest.raises(ValueError, match="future"):
        from vietquant.features.expr import compile_label

        screen(data, compile_label("Ref($close, -1) > $close"))
    with pytest.raises(ValueError, match="lag"):
        screen(data, "$close > 0", lag=-1)


# ------------------------------------------------------------------ CLI
def _parser():
    from vietquant.cli.factor import add_factor_parser

    root = argparse.ArgumentParser()
    add_factor_parser(root.add_subparsers(dest="command", required=True))
    return root


def _csv(tmp_path, data):
    path = tmp_path / "bars.csv"
    with path.open("w", newline="") as fh:
        write_bars_csv([b for s in data.symbols for b in data.rows(s)], fh)
    return path


def test_cli_eval_and_mine(tmp_path, capsys, data):
    from vietquant.cli.factor import run_factor

    path = _csv(tmp_path, data)
    args = _parser().parse_args(
        ["factor", "eval", "Mean($close, 3)", "--data", str(path), "--symbols", "AAA",
         "--tail", "2", "--cache", str(tmp_path / "cache"), "--engine", "python"]
    )  # fmt: skip
    assert run_factor(args) == 0
    lines = capsys.readouterr().out.strip().splitlines()
    assert lines[0] == "symbol,ts,value" and len(lines) == 3 and lines[1].startswith("AAA,")
    assert list((tmp_path / "cache").glob("*.vqx"))

    bad = _parser().parse_args(["factor", "eval", "Ref($close, -1)", "--data", str(path)])
    assert run_factor(bad) == 2 and "future" in capsys.readouterr().err

    mine = _parser().parse_args(
        ["factor", "mine", "--data", str(path), "--study", "cli", "--store", str(tmp_path / "e.db"),
         "--rounds", "3", "--batch", "4", "--seed", "1", "--min-names", "3", "--top", "3",
         "--engine", "python", "--out", str(tmp_path / "lb.csv")]
    )  # fmt: skip
    assert run_factor(mine) == 0
    out = capsys.readouterr().out
    assert "candidates recorded" in out and "dsr=" in out
    assert (tmp_path / "lb.csv").read_text().startswith("rank,expr,hash")


def test_cli_outputs_refuse_to_replace_the_bars(tmp_path, capsys, data):
    from vietquant.cli.factor import run_factor

    path = _csv(tmp_path, data)
    before = path.read_bytes()
    for argv in (
        ["factor", "eval", "Mean($close, 3)", "--data", str(path), "--out", str(path)],
        ["factor", "mine", "--data", str(path), "--study", "s", "--store", str(tmp_path / "e.db"),
         "--html", str(path)],
    ):  # fmt: skip
        assert run_factor(_parser().parse_args(argv)) == 2
        assert f"{path} is an input of this command" in capsys.readouterr().err
    assert path.read_bytes() == before


@pytest.mark.parametrize("tail", ["0", "-2"])
def test_cli_eval_rejects_a_tail_below_one(tmp_path, capsys, data, tail):
    from vietquant.cli.factor import run_factor

    path = _csv(tmp_path, data)
    args = _parser().parse_args(
        ["factor", "eval", "Mean($close, 3)", "--data", str(path), "--tail", tail]
    )
    assert run_factor(args) == 2
    captured = capsys.readouterr()
    assert captured.out == "" and f"--tail must be at least 1, got {tail}" in captured.err


class Halve(processors_module.Processor):
    """Divides the selected columns by two."""

    def _apply(self, table, cols):
        return self._rebuild(
            table, {c: [None if v is None else v / 2 for v in table[c]] for c in cols}
        )

    @classmethod
    def from_state(cls, state):
        return cls(state["columns"])


def test_feature_processors_slot_lists_the_builtin_classes(monkeypatch):
    monkeypatch.setattr(layers, "_session", {})
    registry = layers.slot("feature_processors")
    assert registry is processors_module.processors
    assert registry.names() == sorted(
        [
            "CSRankNorm", "CSZFillna", "CSZScoreNorm", "DropnaLabel", "Fillna", "MinMaxNorm",
            "ProcessInf", "RobustZScoreNorm", "ZScoreNorm",
        ]
    )  # fmt: skip
    assert registry.get("CSZScoreNorm") is CSZScoreNorm


def test_plugged_processor_round_trips_through_pipeline_from_dict(monkeypatch):
    monkeypatch.setattr(layers, "_session", {})
    table = panel(3, seed=4)
    column = next(c for c in table.columns if c not in ("symbol", "ts", "LABEL0"))
    pipe = Pipeline([Halve([column]), Fillna()])
    spec = pipe.to_dict()
    assert spec[0]["type"] == "Halve"
    with pytest.raises(ValueError, match="unknown processor"):
        Pipeline.from_dict(spec)
    layers.plug("feature_processors", "Halve", Halve)
    try:
        clone = Pipeline.from_dict(spec)
        assert isinstance(clone.steps[0], Halve)
        assert clone.transform(table) == pipe.transform(table)
        halved = [None if v is None else v / 2 for v in table[column]]
        assert list(Pipeline.from_dict(spec[:1]).transform(table)[column]) == halved
    finally:
        layers.unplug("feature_processors", "Halve")
    with pytest.raises(ValueError, match="unknown processor"):
        Pipeline.from_dict(spec)


def test_switched_off_processor_is_refused_until_enabled(monkeypatch):
    monkeypatch.setattr(layers, "_session", {})
    spec = Pipeline([ZScoreNorm(), Fillna()]).fit(panel(4, seed=1)).to_dict()
    layers.disable("feature_processors", "ZScoreNorm")
    try:
        with pytest.raises(ValueError, match="switched off"):
            Pipeline.from_dict(spec)
    finally:
        layers.enable("feature_processors", "ZScoreNorm")
    assert len(Pipeline.from_dict(spec).steps) == 2


def test_feature_processors_slot_refuses_other_objects(monkeypatch):
    monkeypatch.setattr(layers, "_session", {})

    class NoState(processors_module.Processor):
        pass

    for value in (object, Halve(), processors_module.Processor, NoState, lambda state: None):
        with pytest.raises(PluginError, match="is not a vietquant.features.processors.Processor"):
            layers.plug("feature_processors", "Wrong", value)
    assert "Wrong" not in processors_module.processors
