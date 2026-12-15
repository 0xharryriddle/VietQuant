"""Deterministic tests of the plugin registries, lab integration and entry-point discovery."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap
from collections.abc import Iterator
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest

from vietquant import plugins
from vietquant.backtest.execution import BpsCommission, FixedBpsSlippage
from vietquant.backtest.strategy import Context, Strategy
from vietquant.data.bars import MarketData, synthetic_universe
from vietquant.lab import LabConfigError, run_backtest_config, run_book
from vietquant.market.flow import Quote
from vietquant.market.spec import book_spec

BACKTEST: dict[str, Any] = {
    "data": {"synthetic": {"symbols": ["AAA"], "periods": 40, "seed": 1}},
    "strategy": {"name": "sma_crossover", "params": {"fast": 5, "slow": 10}},
}
BOOK: dict[str, Any] = {"duration_s": 5, "seed": 3, "depth": 5}


@pytest.fixture(autouse=True)
def isolated_registries(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Give every test private registration/load caches; the real ones are restored after."""
    for registry in plugins.REGISTRIES:
        monkeypatch.setattr(registry, "_registered", {})
        monkeypatch.setattr(registry, "_loaded", {})
    yield


class HalfLong(Strategy):
    """Buy half the account on the first bar."""

    name = "half_long"

    def __init__(self, weight: float = 0.5) -> None:
        if not 0 < weight <= 1:
            raise ValueError("weight must be in (0, 1]")
        super().__init__(weight=weight)
        self._weight = weight

    def on_bar(self, ctx: Context) -> None:
        if not ctx.portfolio.positions:
            ctx.order_target_percent(ctx.symbols[0], self._weight)


class CountingCost:
    def __init__(self) -> None:
        self.fees = 0

    def fee(self, instrument: Any, side: Any, quantity: Decimal, price: Decimal) -> Decimal:
        self.fees += 1
        return Decimal("1")


class CountingSlippage:
    def __init__(self) -> None:
        self.calls = 0
        self._inner = FixedBpsSlippage(Decimal("5"))

    def adjust(self, instrument: Any, side: Any, quantity: Decimal, price: Decimal, bar: Any):
        self.calls += 1
        return self._inner.adjust(instrument, side, quantity, price, bar)


class CountingMaker:
    name = "counting"
    refresh_s = 0.5

    def __init__(self) -> None:
        self.quotes = 0

    def quote(self, now_s: float, inventory: float, mid: float) -> Quote:
        self.quotes += 1
        return Quote(bid=mid - 0.05, ask=mid + 0.05, bid_size=1.0, ask_size=1.0)


def feed(params: dict[str, Any]) -> MarketData:
    _, bars = synthetic_universe(
        list(params.get("symbols", ["ZZZ"])),
        start=datetime(2020, 1, 1, tzinfo=UTC),
        periods=int(params.get("periods", 40)),
        seed=int(params.get("seed", 1)),
    )
    return MarketData.from_bars(bars)


# ------------------------------------------------------------------ in-process, each kind


def test_registered_strategy_runs_through_lab_and_unregisters() -> None:
    plugins.register_strategy("half_long", HalfLong)
    assert "half_long" in plugins.strategies
    config = {**BACKTEST, "strategy": {"name": "half_long", "params": {"weight": 0.25}}}
    run = run_backtest_config(config)
    assert run.result.strategy_name == "half_long"
    assert run.result.fills
    plugins.strategies.unregister("half_long")
    assert "half_long" not in plugins.strategies
    with pytest.raises(LabConfigError, match="strategy.name must be one of"):
        run_backtest_config(config)


def test_strategy_constructor_errors_surface_as_lab_config_errors() -> None:
    plugins.register_strategy("half_long", HalfLong)
    for params in ({"weight": 7}, {"unknown": 1}):
        config = {**BACKTEST, "strategy": {"name": "half_long", "params": params}}
        with pytest.raises(LabConfigError, match="invalid strategy params"):
            run_backtest_config(config)


def test_registered_data_source_is_used_by_name() -> None:
    plugins.register_data_source("feed", feed)
    config = {
        **BACKTEST,
        "data": {"source": {"name": "feed", "params": {"symbols": ["ZZZ"], "periods": 35}}},
    }
    run = run_backtest_config(config)
    assert run.summary["performance"]["periods"] == 34
    assert "source:feed" in run.payload["subtitle"]


def test_data_source_must_return_market_data() -> None:
    plugins.register_data_source("bad_feed", lambda params: [1, 2, 3])
    config = {**BACKTEST, "data": {"source": {"name": "bad_feed"}}}
    with pytest.raises(LabConfigError, match="must return MarketData"):
        run_backtest_config(config)


def test_registered_cost_and_slippage_models_price_fills() -> None:
    cost, slippage = CountingCost(), CountingSlippage()
    plugins.register_strategy("half_long", HalfLong)
    plugins.register_cost_model("counting_cost", lambda params: cost)
    plugins.register_slippage_model("counting_slip", lambda params: slippage)
    config = {
        **BACKTEST,
        "strategy": {"name": "half_long"},
        "costs": {"model": "counting_cost"},
        "slippage": {"model": "counting_slip"},
    }
    run = run_backtest_config(config)
    assert cost.fees == len(run.result.fills) > 0
    assert slippage.calls >= len(run.result.fills)
    assert all(fill.fee == Decimal("1") for fill in run.result.fills)


def test_registered_cost_model_params_reach_the_factory() -> None:
    seen: list[dict[str, Any]] = []

    def factory(params: dict[str, Any]) -> BpsCommission:
        seen.append(dict(params))
        return BpsCommission(Decimal(str(params["bps"])))

    plugins.register_strategy("half_long", HalfLong)
    plugins.register_cost_model("custom_bps", factory)
    config = {
        **BACKTEST,
        "strategy": {"name": "half_long"},
        "costs": {"model": "custom_bps", "params": {"bps": "12"}},
    }
    run_backtest_config(config)
    assert seen == [{"bps": "12"}]


def test_registered_market_maker_quotes_in_the_book_simulation() -> None:
    maker = CountingMaker()
    plugins.register_market_maker("counting", lambda params, *, instrument, flow: maker)
    spec = book_spec({**BOOK, "agent": {"type": "counting", "params": {}}})
    simulation = run_book(spec)
    assert maker.quotes > 0
    assert simulation.snapshots
    plugins.market_makers.unregister("counting")
    with pytest.raises(LabConfigError, match="agent.type: unknown market maker"):
        book_spec({**BOOK, "agent": {"type": "counting"}})


def test_market_maker_factory_receives_instrument_and_flow() -> None:
    received: dict[str, Any] = {}

    def factory(params: dict[str, Any], *, instrument: Any, flow: Any) -> CountingMaker:
        received.update(params=params, symbol=instrument.symbol, flow=type(flow).__name__)
        return CountingMaker()

    plugins.register_market_maker("probe", factory)
    book_spec({**BOOK, "agent": {"type": "probe", "params": {"x": 1}}})
    assert received == {"params": {"x": 1}, "symbol": "SIM-PERP", "flow": "FlowParams"}


def test_market_maker_without_quote_interface_is_refused() -> None:
    plugins.register_market_maker("empty", lambda params, *, instrument, flow: object())
    with pytest.raises(LabConfigError, match="must provide name, a positive refresh_s and quote"):
        book_spec({**BOOK, "agent": {"type": "empty"}})


@pytest.mark.parametrize(
    ("register", "config", "expected"),
    [
        (
            lambda: plugins.register_data_source("picky", _raise("periods must be even")),
            {**BACKTEST, "data": {"source": {"name": "picky"}}},
            r"invalid data source 'picky': periods must be even",
        ),
        (
            lambda: plugins.register_cost_model("picky", _raise("fee table missing")),
            {**BACKTEST, "costs": {"model": "picky"}},
            r"invalid cost model 'picky': fee table missing",
        ),
        (
            lambda: plugins.register_slippage_model("picky", _raise("spread too wide")),
            {**BACKTEST, "slippage": {"model": "picky"}},
            r"invalid slippage model 'picky': spread too wide",
        ),
    ],
)
def test_factory_value_error_becomes_lab_config_error(register, config, expected) -> None:
    register()
    with pytest.raises(LabConfigError, match=expected):
        run_backtest_config(config)


def test_market_maker_factory_value_error_becomes_lab_config_error() -> None:
    plugins.register_market_maker("picky", _raise("inventory must be positive"))
    with pytest.raises(LabConfigError, match="invalid market maker 'picky': inventory must be"):
        book_spec({**BOOK, "agent": {"type": "picky"}})


def test_unknown_plugin_names_are_field_prefixed_config_errors() -> None:
    for field, config in (
        ("data.source.name", {**BACKTEST, "data": {"source": {"name": "nope"}}}),
        ("costs.model", {**BACKTEST, "costs": {"model": "nope"}}),
        ("slippage.model", {**BACKTEST, "slippage": {"model": "nope"}}),
    ):
        with pytest.raises(LabConfigError, match=f"{field}: unknown"):
            run_backtest_config(config)


def _raise(message: str):
    def factory(*args: Any, **kwargs: Any) -> Any:
        raise ValueError(message)

    return factory


# ------------------------------------------------------------------ registration rules


@pytest.mark.parametrize("name", ["", "Upper", "1abc", "has-dash", "has space", "a" * 49, "é"])
def test_invalid_names_are_rejected(name: str) -> None:
    with pytest.raises(plugins.PluginError, match="names must match"):
        plugins.register_strategy(name, HalfLong)
    with pytest.raises(plugins.PluginError, match="names must match"):
        plugins.register_data_source(name, feed)


def test_non_string_name_is_rejected() -> None:
    with pytest.raises(plugins.PluginError, match="names must match"):
        plugins.register_cost_model(7, lambda params: None)  # type: ignore[arg-type]


def test_valid_boundary_names_are_accepted() -> None:
    plugins.register_data_source("a", feed)
    plugins.register_data_source("a" + "0_" * 23 + "z", feed)


@pytest.mark.parametrize(
    ("register", "builtin"),
    [
        (lambda name: plugins.register_strategy(name, HalfLong), "sma_crossover"),
        (lambda name: plugins.register_slippage_model(name, lambda p: None), "fixed_bps"),
        (lambda name: plugins.register_slippage_model(name, lambda p: None), "none"),
        (lambda name: plugins.register_slippage_model(name, lambda p: None), "sqrt_impact"),
        (
            lambda name: plugins.register_market_maker(name, lambda p, **k: None),
            "avellaneda_stoikov",
        ),
    ],
)
def test_builtin_names_cannot_be_shadowed(register, builtin: str) -> None:
    with pytest.raises(plugins.PluginError, match="already defined"):
        register(builtin)


def test_duplicate_registration_is_rejected_and_first_stays() -> None:
    plugins.register_data_source("feed", feed)
    with pytest.raises(plugins.PluginError, match="already defined"):
        plugins.register_data_source("feed", lambda params: None)
    assert plugins.data_sources.get("feed") is feed


def test_non_strategy_is_rejected() -> None:
    class NotAStrategy:
        pass

    for value in (NotAStrategy, NotAStrategy(), HalfLong(), lambda: None, "half_long"):
        with pytest.raises(plugins.PluginError, match="not a Strategy subclass"):
            plugins.register_strategy("custom", value)  # type: ignore[arg-type]
    assert "custom" not in plugins.strategies


@pytest.mark.parametrize(
    "register",
    [
        plugins.register_data_source,
        plugins.register_cost_model,
        plugins.register_slippage_model,
        plugins.register_market_maker,
    ],
)
def test_non_callable_factory_is_rejected(register) -> None:
    with pytest.raises(plugins.PluginError, match="not a callable"):
        register("custom", 42)


def test_unregister_requires_an_in_process_registration() -> None:
    with pytest.raises(plugins.PluginError, match="not registered in-process"):
        plugins.strategies.unregister("sma_crossover")
    with pytest.raises(plugins.PluginError, match="not registered in-process"):
        plugins.data_sources.unregister("never_registered")


def test_describe_lists_registered_and_builtin_names() -> None:
    plugins.register_data_source("feed", feed)
    rows = {(row["kind"], row["name"]): row for row in plugins.describe_plugins()}
    assert rows["data source", "feed"]["source"] == "registered"
    assert rows["data source", "feed"]["status"] == "ok"
    assert rows["strategy", "sma_crossover"]["source"] == "builtin"
    assert rows["slippage model", "fixed_bps"]["target"] == "vietquant.backtest.spec"
    assert all(row["status"] == "ok" for row in rows.values())


# ------------------------------------------------------------------ entry-point discovery

PLUGIN_MODULE = textwrap.dedent(
    """
    from datetime import UTC, datetime
    from decimal import Decimal

    from vietquant.backtest.execution import BpsCommission, FixedBpsSlippage
    from vietquant.backtest.strategy import Strategy
    from vietquant.data.bars import MarketData, synthetic_universe

    class EpStrategy(Strategy):
        name = "ep_strategy"

        def on_bar(self, ctx):
            pass

    def ep_feed(params):
        _, bars = synthetic_universe(
            ["EPX"], start=datetime(2020, 1, 1, tzinfo=UTC), periods=33, seed=2
        )
        return MarketData.from_bars(bars)

    def ep_cost(params):
        return BpsCommission(Decimal("1"))

    def ep_slippage(params):
        return FixedBpsSlippage(Decimal("1"))

    not_callable = 5
    """
)

ENTRY_POINTS = textwrap.dedent(
    """
    [vietquant.strategies]
    ep_strategy = fake_vq_plugin:EpStrategy
    ep_wrong_type = fake_vq_plugin:ep_feed

    [vietquant.data_sources]
    ep_feed = fake_vq_plugin:ep_feed

    [vietquant.cost_models]
    ep_cost = fake_vq_plugin:ep_cost
    ep_not_callable = fake_vq_plugin:not_callable

    [vietquant.slippage_models]
    ep_slippage = fake_vq_plugin:ep_slippage
    """
)

BROKEN_ENTRY_POINTS = textwrap.dedent(
    """
    [vietquant.data_sources]
    ep_missing_attr = fake_vq_plugin:does_not_exist
    ep_missing_module = no_such_vq_plugin_module:factory
    """
)


def _write_distribution(root: Path, name: str, entry_points: str) -> None:
    info = root / f"{name.replace('-', '_')}-1.0.dist-info"
    info.mkdir()
    (info / "METADATA").write_text(
        f"Metadata-Version: 2.1\nName: {name}\nVersion: 1.0\n", encoding="utf-8"
    )
    (info / "entry_points.txt").write_text(entry_points, encoding="utf-8")


@pytest.fixture
def plugin_root(tmp_path: Path) -> Path:
    root = tmp_path / "site"
    root.mkdir()
    (root / "fake_vq_plugin.py").write_text(PLUGIN_MODULE, encoding="utf-8")
    _write_distribution(root, "fake-vq-plugin", ENTRY_POINTS)
    return root


@pytest.fixture
def installed_plugins(plugin_root: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.syspath_prepend(str(plugin_root))
    monkeypatch.delitem(sys.modules, "fake_vq_plugin", raising=False)
    yield plugin_root
    sys.modules.pop("fake_vq_plugin", None)


def test_entry_point_names_are_listed_without_importing_plugin_code(
    installed_plugins: Path,
) -> None:
    assert "ep_feed" in plugins.data_sources.names()
    assert "ep_strategy" in plugins.strategies
    assert "fake_vq_plugin" not in sys.modules


def test_entry_point_plugins_run_through_the_lab(installed_plugins: Path) -> None:
    config = {
        "data": {"source": {"name": "ep_feed"}},
        "strategy": {"name": "ep_strategy"},
        "costs": {"model": "ep_cost"},
        "slippage": {"model": "ep_slippage"},
    }
    run = run_backtest_config(config)
    assert run.summary["performance"]["periods"] == 32
    assert "fake_vq_plugin" in sys.modules


def test_describe_reports_entry_point_status(installed_plugins: Path) -> None:
    rows = {(row["kind"], row["name"]): row for row in plugins.describe_plugins()}
    good = rows["data source", "ep_feed"]
    assert good["status"] == "ok" and good["source"] == "fake-vq-plugin"
    assert good["target"] == "fake_vq_plugin:ep_feed"
    assert rows["strategy", "ep_strategy"]["status"] == "ok"
    wrong_type = rows["strategy", "ep_wrong_type"]
    assert wrong_type["status"] == "error" and "not a Strategy subclass" in wrong_type["error"]
    not_callable = rows["cost model", "ep_not_callable"]
    assert not_callable["status"] == "error" and "not a callable" in not_callable["error"]


def test_broken_entry_points_are_reported_not_raised(
    installed_plugins: Path, plugin_root: Path
) -> None:
    _write_distribution(plugin_root, "broken-vq-plugin", BROKEN_ENTRY_POINTS)
    rows = {(row["kind"], row["name"]): row for row in plugins.describe_plugins()}
    for name, exception in (
        ("ep_missing_attr", "AttributeError"),
        ("ep_missing_module", "ModuleNotFoundError"),
    ):
        row = rows["data source", name]
        assert row["status"] == "error" and row["source"] == "broken-vq-plugin"
        assert f"failed to load ({exception})" in row["error"]
    assert rows["data source", "ep_feed"]["status"] == "ok"


def test_broken_entry_point_in_a_config_is_a_lab_config_error(
    installed_plugins: Path, plugin_root: Path
) -> None:
    _write_distribution(plugin_root, "broken-vq-plugin", BROKEN_ENTRY_POINTS)
    config = {**BACKTEST, "data": {"source": {"name": "ep_missing_attr"}}}
    with pytest.raises(LabConfigError, match="data.source.name: .*failed to load"):
        run_backtest_config(config)


def test_in_process_registration_cannot_reuse_an_entry_point_name(installed_plugins: Path) -> None:
    with pytest.raises(plugins.PluginError, match="already provided by a plugin"):
        plugins.register_data_source("ep_feed", feed)


def test_same_name_in_two_distributions_is_an_error(
    installed_plugins: Path, plugin_root: Path
) -> None:
    _write_distribution(
        plugin_root,
        "rival-vq-plugin",
        "[vietquant.data_sources]\nep_feed = fake_vq_plugin:ep_cost\n",
    )
    with pytest.raises(plugins.PluginError, match="more than one distribution"):
        plugins.data_sources.names()


def test_entry_point_shadowing_a_builtin_is_reported_and_ignored(
    installed_plugins: Path, plugin_root: Path
) -> None:
    _write_distribution(
        plugin_root,
        "shadow-vq-plugin",
        "[vietquant.slippage_models]\nfixed_bps = fake_vq_plugin:ep_slippage\n",
    )
    rows = [row for row in plugins.describe_plugins() if row["source"] == "shadow-vq-plugin"]
    assert len(rows) == 1 and rows[0]["status"] == "error"
    assert "shadows a built-in" in rows[0]["error"]


# ------------------------------------------------------------------ CLI


def _plugins_cli(root: Path) -> subprocess.CompletedProcess[str]:
    env = {**os.environ, "PYTHONPATH": str(root)}
    return subprocess.run(
        [sys.executable, "-m", "vietquant", "plugins", "--json"],
        capture_output=True,
        text=True,
        env=env,
        timeout=60,
        check=False,
    )


def test_plugins_cli_lists_ok_plugins_and_exits_zero(plugin_root: Path, tmp_path: Path) -> None:
    clean = tmp_path / "clean"
    clean.mkdir()
    _write_distribution(clean, "fake-vq-plugin", "[vietquant.cost_models]\nep_cost = m:f\n")
    (clean / "m.py").write_text("def f(params):\n    return None\n", encoding="utf-8")
    result = _plugins_cli(clean)
    assert result.returncode == 0, result.stderr
    rows = json.loads(result.stdout)
    assert all(row["status"] == "ok" for row in rows)
    assert any(row["name"] == "ep_cost" and row["source"] == "fake-vq-plugin" for row in rows)


def test_plugins_cli_exits_one_when_a_plugin_is_broken(plugin_root: Path) -> None:
    _write_distribution(plugin_root, "broken-vq-plugin", BROKEN_ENTRY_POINTS)
    result = _plugins_cli(plugin_root)
    assert result.returncode == 1, result.stderr
    rows = json.loads(result.stdout)
    broken = {row["name"]: row for row in rows if row["status"] == "error"}
    assert {"ep_missing_attr", "ep_missing_module", "ep_wrong_type", "ep_not_callable"} <= set(
        broken
    )
    assert any(row["name"] == "ep_feed" and row["status"] == "ok" for row in rows)


def test_plugins_cli_table_marks_errors(plugin_root: Path) -> None:
    env = {**os.environ, "PYTHONPATH": str(plugin_root)}
    result = subprocess.run(
        [sys.executable, "-m", "vietquant", "plugins"],
        capture_output=True,
        text=True,
        env=env,
        timeout=60,
        check=False,
    )
    assert result.returncode == 1
    assert "ep_feed" in result.stdout and "[" in result.stdout
