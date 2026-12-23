"""Construction of a :class:`~vietquant.runtime.node.TradingNode`: the config is parsed and
validated, and the runtime, venue, strategies, risk, recording and brokers are built from it.
"""

from __future__ import annotations

import os
import secrets
from collections.abc import (
    Mapping,
)
from dataclasses import dataclass, replace
from datetime import UTC, datetime, tzinfo
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any

from vietquant.backtest.execution import (
    BarExecutionModel,
    FixedBpsSlippage,
    NoSlippage,
)
from vietquant.backtest.financing import Financing
from vietquant.backtest.margin import MarginPolicy
from vietquant.backtest.orders import BarPolicy
from vietquant.core.domain import (
    NS_PER_DAY,
    Instrument,
)
from vietquant.markets.base import (
    MarketRules,
)
from vietquant.markets.rulebook import Rulebook, latest_rules
from vietquant.runtime.clock import Clock, LiveClock, SimClock
from vietquant.runtime.events import (
    instrument_id,
    split_instrument,
)
from vietquant.runtime.kernel import Runtime
from vietquant.runtime.killswitch import (
    KillConfig,
)
from vietquant.runtime.nodeconfig import (
    _RETAIN_ORDERS,
    NodeConfigError,
    _bool,
    _dec,
    _int,
    _obj,
    _signed_int,
    _strings,
    _text,
    _time,
)
from vietquant.runtime.noderesult import NodeResult
from vietquant.runtime.notify import NotificationManager
from vietquant.runtime.orderjournal import JournalError, OrderJournal, journal_path
from vietquant.runtime.protections import ProtectionHook
from vietquant.runtime.reconcile import (
    ReconcileConfig,
)
from vietquant.runtime.recorder import EventSink, JsonlSink, Recorder
from vietquant.runtime.replay import bar_events
from vietquant.runtime.risk import RiskConfig
from vietquant.runtime.rules import RulesRegistry, rules_from_instrument
from vietquant.runtime.strategy import Strategy, make_strategy
from vietquant.runtime.venues import BrokerVenue, Venue
from vietquant.runtime.venues.multi import MultiBrokerVenue
from vietquant.runtime.venues.paper import PaperVenue
from vietquant.runtime.venues.sim import RulesCost, SimulatedVenue

if TYPE_CHECKING:
    import asyncio
    from collections.abc import Iterable

    from vietquant.runtime.bus import Subscription
    from vietquant.runtime.events import AccountEvent, Event
    from vietquant.runtime.killswitch import KillState

_VENUE_FAULT_KEYS = ("plo", "negotiated", "odd_lot", "reject_prob", "reject_seed")


@dataclass(eq=False)
class _BrokerSlot:
    """One broker of a node: its venue adapter, how to build it, and the venue codes it serves
    (``None``: every instrument)."""

    venue: BrokerVenue
    provider: str
    options: dict[str, Any]
    codes: frozenset[str] | None = None

    def serves(self, instrument: str) -> bool:
        return self.codes is None or split_instrument(instrument)[0] in self.codes


class NodeState:
    """What a node holds: set by :class:`~vietquant.runtime.node.TradingNode`, read by the classes
    it is made of (:class:`NodeBuild` and :class:`~vietquant.runtime.nodekill.NodeKill`).
    Declarations only."""

    base_dir: Path
    config: dict[str, Any]
    mode: str
    runtime: Runtime
    _accounts: dict[int, AccountEvent]
    _audit_path: Path | None
    _background: set[asyncio.Task[Any]]
    _dead_man_armed: set[str]
    _dead_man_s: float | None
    _extra_sinks: tuple[EventSink, ...]
    _injected: Iterable[Event] | None
    _kill_cfg: KillConfig
    _kill_save_failed: bool
    _legacy_paths: tuple[Path | None, Path | None]
    _loop: asyncio.AbstractEventLoop | None
    _queue: asyncio.Queue[Any] | None
    _recancel_due: float
    _recancel_gap: float
    _recancel_passes: int
    _recorder: Recorder | None
    _request_files: tuple[Path, ...]
    _risk_path: Path | None
    _run_cfg: dict[str, Any]
    _slots: list[_BrokerSlot]
    _state_path: Path | None
    _trigger_path: Path | None
    _unsaved_kill: KillState | None
    _wake: asyncio.Event | None

    if TYPE_CHECKING:  # methods of one part that another calls

        def _broker_failed(self, message: str) -> None: ...

        def _capture(self) -> None: ...

        def _handler_error(self, exc: Exception, sub: Subscription, event: Event) -> None: ...

        def _on_kill(self, reason: str, code: str) -> None: ...

        def _on_reconnect(self, *, unresolved: bool = False) -> None: ...

        def _parse_dead_man(self, value: Any, venue_type: str) -> float | None: ...

        def _publish_account(self) -> None: ...


class NodeBuild(NodeState):
    """Construction methods of :class:`~vietquant.runtime.node.TradingNode`."""

    # -- construction -----------------------------------------------------------------

    def _path(self, value: str) -> Path:
        path = Path(value)
        return path if path.is_absolute() else self.base_dir / path

    def _build(self, explicit_rules: Mapping[str, MarketRules | Rulebook] | None) -> None:
        cfg = self.config
        run = _obj(
            cfg.get("run", {}),
            "run",
            {
                "duration_s",
                "cancel_on_shutdown",
                "on_strategy_error",
                "max_events",
                "retain_orders",
                "dead_man_s",
                "conflate_quotes",
            },
        )
        self._run_cfg = run
        self._conflate_quotes = _bool(run.get("conflate_quotes", True), "run.conflate_quotes")
        self.events_conflated: dict[str, int] = {}
        self._recorders: list[Recorder] = []
        retain = run.get("retain_orders", None if self.mode == "backtest" else _RETAIN_ORDERS)
        self._retain = None if retain is None else _int(retain, "run.retain_orders", 1)
        self.result = NodeResult(self.mode, 0, retain=self._retain)
        account = _obj(
            cfg.get("account", {}),
            "account",
            {"currency", "initial_cash", "sync_from_broker", "oms"},
        )
        self._account_cfg = account
        self._oms_mode = self._parse_oms(account)
        replay = self._parse_replay(cfg.get("replay"))
        self._replay = replay
        if self.mode == "backtest" and self._injected is None and replay is None:
            raise NodeConfigError("mode 'backtest' needs a 'replay' section")
        venue_cfg = _obj(
            cfg.get("venue", {}),
            "venue",
            {
                "type",
                "latency_ns",
                "queue",
                "respect_top_size",
                "commission_bps",
                "sell_tax_bps",
                "max_leverage",
                "allow_short",
                "slippage_bps",
                "max_participation",
                "provider",
                "options",
                "brokers",
                "intrabar",
                "trail_update",
                "stop_latency_bars",
                "emulate_conditional",
                "trigger_source",
                "latency",
                "response_latency_ns",
                "queue_unit",
                "consume_liquidity",
                "stop_latency_ns",
                "match_clock",
                "clock_offset_ns",
                "fill_zero_volume",
                *_VENUE_FAULT_KEYS,
            },
        )
        default_type = {"backtest": "sim", "testnet": "broker"}.get(self.mode, "paper")
        vtype = venue_cfg.get("type", default_type)
        if vtype not in ("sim", "paper", "broker"):
            raise NodeConfigError("venue.type must be sim, paper or broker")
        if self.mode in ("testnet", "live") and vtype != "broker":
            raise NodeConfigError(f"mode '{self.mode}' needs venue.type 'broker'")
        if self.mode == "backtest" and vtype == "broker":
            raise NodeConfigError("a backtest cannot use venue.type 'broker'")
        self._venue_type = vtype
        self._dead_man_s = self._parse_dead_man(run.get("dead_man_s"), vtype)

        registry = RulesRegistry()
        currency = account.get("currency")
        named = self._named_markets(cfg)
        for key, rules in named.items():
            registry.add(key, rules)
        for key, rules in (explicit_rules or {}).items():
            registry.add(key, rules)
        derived = bool(replay and replay["instruments"]) and not named and not explicit_rules
        commission = _dec(venue_cfg.get("commission_bps", 0), "venue.commission_bps")
        sell_tax = _dec(venue_cfg.get("sell_tax_bps", 0), "venue.sell_tax_bps")
        allow_short = _bool(venue_cfg.get("allow_short", True), "venue.allow_short")
        ignored = sorted({"commission_bps", "sell_tax_bps"} & set(venue_cfg))
        if ignored and not derived:
            raise NodeConfigError(
                f"venue.{', venue.'.join(ignored)} only apply to rules derived from replay "
                "instruments; with market/markets or provider rules the fees come from the "
                "market profile"
            )
        self._instruments: list[str] = []
        if replay:
            for instrument, spec in replay["instruments"].items():
                self._instruments.append(instrument)
                if derived:
                    venue_name, _ = split_instrument(instrument)
                    registry.add(
                        instrument,
                        rules_from_instrument(
                            venue_name,
                            spec,
                            currency=currency or "USD",
                            commission_bps=commission,
                            sell_tax_bps=sell_tax,
                            allow_short=allow_short,
                        ),
                    )
        if currency is None:
            known = [latest_rules(r) for r in (*named.values(), *(explicit_rules or {}).values())]
            currency = known[0].currency if known else "USD"
        cash = _dec(account.get("initial_cash", "100000"), "account.initial_cash")

        risk_cfg = dict(cfg.get("risk", {}))
        risk_cfg.setdefault("check_sessions", self.mode != "backtest")
        try:
            risk = RiskConfig.from_dict(risk_cfg)
        except (ValueError, TypeError) as exc:
            raise NodeConfigError(str(exc)) from None
        if self.mode == "live":
            missing = self._live_missing(risk, venue_cfg)
            if missing:
                raise NodeConfigError(
                    "mode 'live' refuses to start; missing: " + "; ".join(missing)
                )
        self._kill_cfg = self._parse_killswitch()
        self._recon_cfg = self._parse_reconcile()

        clock: Clock = SimClock() if self.mode == "backtest" else LiveClock()
        venue = self._make_venue(venue_cfg, registry, derived)
        on_error = None if self.mode == "backtest" else self._handler_error
        financing, margin, account_tz = self._parse_account_rules(registry)
        self.runtime = Runtime(
            rules=registry,
            venue=venue,
            clock=clock,
            initial_cash=cash,
            currency=currency,
            risk=risk,
            # random per node instance: two nodes (or sessions) built in the same second on one
            # account must not hand out the same client order ids
            order_prefix="VQ" if self.mode == "backtest" else f"VQ{secrets.token_hex(4)}",
            strict=self.mode == "backtest",
            on_handler_error=on_error,
            protections=self._make_protections(named),
            notifier=self._make_notifier(),
            financing=financing,
            margin=margin,
            account_tz=account_tz,
            oms=self._oms_mode,
            killswitch=self._kill_cfg,
            reconcile=self._recon_cfg,
            retain_orders=self._retain,
        )
        self.runtime.on_kill = self._on_kill
        for slot in self._slots:
            slot.venue.gate = self.runtime.submit_blocked
        if self._slots:
            self.runtime.risk.native_reduce_only = self._native_reduce_only
            self.runtime.risk.venue_holds = self._venue_holds
            self.runtime.risk.holds_exits = self._holds_exits
            self.runtime.risk.venue_tifs = self._venue_tifs
            self.runtime.risk.venue_post_only = self._venue_post_only
            self.runtime.risk.venue_market_orders = self._venue_market_orders
            if self._account_cfg.get("sync_from_broker", True):
                self.runtime.expect_seed()  # the ledger starts from the brokers' positions
        if self._state_path is not None:  # read only: the venue locks the journal as it starts
            for slot in self._slots:
                same = sum(s.provider == slot.provider for s in self._slots) > 1
                try:
                    journal = OrderJournal.load(
                        journal_path(self._state_path, slot.provider, slot.codes if same else None)
                    )
                except JournalError as exc:
                    raise NodeConfigError(str(exc)) from None
                self.runtime.attach_journal(journal, slot.venue)
        self._capture()
        for spec in self._parse_strategies(cfg.get("strategies", [])):
            self.runtime.add_strategy(spec)
        rec = cfg.get("record")
        self._recorder: Recorder | None = None
        if rec is not None:
            rec = _obj(rec, "record", {"dir", "lake", "gzip", "kinds"})
            kinds = rec.get("kinds")
            if ("dir" in rec) == ("lake" in rec):
                raise NodeConfigError(
                    "record needs exactly one of 'dir' (JSONL) or 'lake' (Parquet)"
                )
            if "lake" in rec:
                if "gzip" in rec:
                    raise NodeConfigError("record.gzip applies to JSONL ('dir'), not to 'lake'")
                sink: EventSink = self._lake_sink(self._path(_text(rec["lake"], "record.lake")))
            else:
                sink = JsonlSink(
                    self._path(_text(rec["dir"], "record.dir")),
                    compress=_bool(rec.get("gzip", False), "record.gzip"),
                )
            try:
                from vietquant.runtime.events import EVENT_TYPES

                self._recorder = Recorder(sink, list(EVENT_TYPES) if kinds == "all" else kinds)
            except ValueError as exc:
                raise NodeConfigError(f"record.kinds: {exc}") from None
            self._recorder.attach(self.runtime.bus)
            self._recorders.append(self._recorder)
        for sink in self._extra_sinks:
            extra = Recorder(sink)
            extra.attach(self.runtime.bus)
            self._recorders.append(extra)
        if self.mode == "live":
            unset = self._live_unset(risk, self._kill_cfg)
            if unset:
                self.runtime.log(
                    "warning",
                    "live trading without these optional limits: "
                    + "; ".join(unset)
                    + ". The start does not require them; set them to bound a runaway strategy "
                    "or a refusing broker",
                    "node",
                )

    def _broker_info(self, instrument: str) -> Any:
        """``ProviderInfo`` of the broker that takes ``instrument``; ``None`` before that broker
        is bound or when no broker takes it."""
        for slot in self._slots:
            if slot.serves(instrument):
                broker = slot.venue.bound_broker
                return None if broker is None else broker.info
        return None

    def _native_reduce_only(self, instrument: str) -> bool:
        """Whether the broker that takes ``instrument`` enforces reduce-only orders itself
        (``ProviderInfo.reduce_only``)."""
        info = self._broker_info(instrument)
        return info is not None and bool(getattr(info, "reduce_only", False))

    def _venue_holds(self, instrument: str, kind: str) -> bool:
        """Whether the broker that takes ``instrument`` keeps a ``kind`` conditional order or
        contingency link itself (``ProviderInfo.conditional_orders``)."""
        info = self._broker_info(instrument)
        return info is not None and kind in getattr(info, "conditional_orders", ())

    def _venue_tifs(self, instrument: str) -> tuple[str, ...]:
        """The times in force the broker that takes ``instrument`` accepts
        (``ProviderInfo.time_in_force``; empty: every one)."""
        info = self._broker_info(instrument)
        return () if info is None else tuple(getattr(info, "time_in_force", ()))

    def _venue_post_only(self, instrument: str) -> bool:
        """Whether the venue of ``instrument`` works post-only orders: a broker only when its
        ``ProviderInfo.post_only`` says so."""
        if not any(slot.serves(instrument) for slot in self._slots):
            return True
        info = self._broker_info(instrument)
        return info is not None and bool(getattr(info, "post_only", False))

    def _venue_market_orders(self, instrument: str) -> bool:
        """Whether the broker that takes ``instrument`` has a market order on its venue (not
        one of ``ProviderInfo.limit_only``)."""
        info = self._broker_info(instrument)
        venue = split_instrument(instrument)[0]
        return info is None or venue not in getattr(info, "limit_only", ())

    def _holds_exits(self, instrument: str) -> bool:
        """Whether the venue of ``instrument`` keeps an exit it cannot fill yet (unsettled
        shares, a session that takes no market orders): a broker refuses it instead."""
        return not any(slot.serves(instrument) for slot in self._slots)

    @staticmethod
    def _live_unset(risk: RiskConfig, kill: KillConfig) -> list[str]:
        """The optional limits a live node runs without: order rate, open orders, price collar
        and rejects (risk refusals in a row, the venue's rejection rate)."""
        unset: list[str] = []
        if risk.max_orders_per_second is None:
            unset.append("risk.max_orders_per_second (order rate)")
        if risk.max_open_orders is None and risk.max_open_orders_per_instrument is None:
            unset.append("risk.max_open_orders or risk.max_open_orders_per_instrument")
        if risk.price_collar_bps is None:
            unset.append("risk.price_collar_bps (price collar)")
        if risk.max_consecutive_rejects is None:
            unset.append("risk.max_consecutive_rejects (risk refusals in a row)")
        if kill.reject_rate is None:
            unset.append("killswitch.reject_rate (venue rejections)")
        return unset

    def _live_missing(self, risk: RiskConfig, venue_cfg: Mapping[str, Any]) -> list[str]:
        """What ``mode: "live"`` still needs before it may start: the mainnet switch in the
        environment, an explicit position limit for every traded instrument, an order notional
        cap, a gross exposure cap and a daily loss limit that arms the kill switch."""
        missing: list[str] = []
        if os.environ.get("VIETQUANT_ALLOW_MAINNET") != "1":
            missing.append("environment variable VIETQUANT_ALLOW_MAINNET=1")
        per = risk.max_position_by_instrument or {}
        known = self._known_instruments()
        if not known and not per:
            missing.append("risk.max_position_by_instrument (one limit per traded instrument)")
        missing += [f"risk.max_position_by_instrument[{i!r}]" for i in known if i not in per]
        if risk.max_order_notional is None:
            missing.append("risk.max_order_notional")
        if risk.max_gross_exposure is None:
            missing.append("risk.max_gross_exposure")
        if risk.daily_loss_limit is None:
            missing.append("risk.daily_loss_limit")
        elif not risk.auto_kill_on_daily_loss:
            missing.append("risk.auto_kill_on_daily_loss must not be false")
        if self._parse_killswitch().stale_data_ms is None:
            missing.append("killswitch.stale_data_ms (the stale or lagging market-data trigger)")
        brokers = venue_cfg.get("brokers")
        for entry in brokers if isinstance(brokers, list) else [venue_cfg]:
            options = entry.get("options") if isinstance(entry, dict) else None
            if isinstance(options, dict) and options.get("network") == "mainnet":
                if not options.get("max_order_notional"):
                    missing.append(
                        f"venue options.max_order_notional for {entry.get('provider')!r} "
                        "(the broker's own cap, required on mainnet)"
                    )
        return missing

    def _parse_killswitch(self) -> KillConfig:
        try:
            return KillConfig.from_dict(self.config.get("killswitch"))
        except (ValueError, TypeError) as exc:
            raise NodeConfigError(str(exc)) from None

    def _parse_reconcile(self) -> ReconcileConfig | None:
        raw = self.config.get("reconcile")
        try:
            cfg = ReconcileConfig.from_dict(raw)
        except (ValueError, TypeError) as exc:
            raise NodeConfigError(str(exc)) from None
        if self._venue_type != "broker":
            if raw is not None and cfg.enabled:
                raise NodeConfigError(
                    "reconcile compares a broker's state with the OMS and needs "
                    'venue.type "broker" (or "enabled": false)'
                )
            return None
        if raw is None and self.mode == "paper":
            return None  # a paper node reconciles only when asked: existing brokers keep running
        return cfg if cfg.enabled else None

    @staticmethod
    def _broker_entries(
        cfg: Mapping[str, Any],
    ) -> list[tuple[str, dict[str, Any], list[str] | None]]:
        """``(provider, options, venue codes)`` of the venue's broker or ``brokers`` list."""
        brokers = cfg.get("brokers")
        if brokers is None:
            spec = _obj(
                {"provider": cfg.get("provider"), "options": cfg.get("options", {})},
                "venue",
                {"provider", "options"},
                {"provider"},
            )
            _text(spec["provider"], "venue.provider")
            if not isinstance(spec["options"], dict):
                raise NodeConfigError("venue.options must be an object")
            return [(spec["provider"], spec["options"], None)]
        if "provider" in cfg or "options" in cfg:
            raise NodeConfigError("venue: give either provider/options or brokers, not both")
        if not isinstance(brokers, list) or not brokers:
            raise NodeConfigError("venue.brokers must be a nonempty list")
        out: list[tuple[str, dict[str, Any], list[str] | None]] = []
        seen: set[str] = set()
        for i, entry in enumerate(brokers):
            path = f"venue.brokers[{i}]"
            spec = _obj(entry, path, {"provider", "options", "venues"}, {"provider", "venues"})
            options = spec.get("options", {})
            if not isinstance(options, dict):
                raise NodeConfigError(f"{path}.options must be an object")
            venues = _strings(spec["venues"], f"{path}.venues")
            clash = sorted(seen & set(venues))
            if clash:
                raise NodeConfigError(f"{path}.venues: {clash} already served by another broker")
            seen |= set(venues)
            out.append((_text(spec["provider"], f"{path}.provider"), options, venues))
        return out

    @staticmethod
    def _lake_sink(root: Path) -> EventSink:
        try:
            import pyarrow  # noqa: F401
        except ModuleNotFoundError:
            from vietquant.distribution import extra_install_command

            raise NodeConfigError(
                f"record.lake writes Parquet and needs pyarrow: {extra_install_command('data')}"
            ) from None
        from vietquant.lake import ParquetEventSink

        return ParquetEventSink(root)

    def _named_markets(self, cfg: Mapping[str, Any]) -> dict[str, Rulebook]:
        from vietquant.markets import get_rulebook

        out: dict[str, Rulebook] = {}
        try:
            if "market" in cfg:
                out["*"] = get_rulebook(_text(cfg["market"], "market"))
            markets = cfg.get("markets", {})
            if not isinstance(markets, dict):
                raise NodeConfigError("markets must map venue names to market ids")
            for venue, market_id in markets.items():
                out[_text(venue, "markets key")] = get_rulebook(
                    _text(market_id, f"markets.{venue}")
                )
        except ValueError as exc:
            if isinstance(exc, NodeConfigError):
                raise
            raise NodeConfigError(str(exc)) from None
        return out

    def _known_instruments(self) -> list[str]:
        """Instruments the config names: replay instruments and those of the strategies."""
        known = list(self._instruments)
        entries = self.config.get("strategies", [])
        for entry in entries if isinstance(entries, list) else []:
            names = entry.get("instruments") if isinstance(entry, dict) else None
            if isinstance(names, list):
                known += [n for n in names if isinstance(n, str) and n not in known]
        return known

    def _parse_account_rules(
        self, registry: RulesRegistry
    ) -> tuple[Financing | None, MarginPolicy | None, tzinfo | None]:
        """The ``financing`` and ``margin`` blocks (the lab's keys; ``financing.borrow`` /
        ``funding`` are keyed by instrument id or by bare symbol, a bare symbol meaning every
        known instrument with that symbol) and the account timezone (the single calendar timezone
        of the known instruments, else UTC, as in the bar engine)."""
        cfg = self.config
        if "financing" not in cfg and "margin" not in cfg:
            return None, None, None
        from vietquant.backtest.spec import _financing, _margin_policy
        from vietquant.core.spec import LabConfigError

        known = self._known_instruments()
        by_symbol: dict[str, list[str]] = {}
        for instrument in known:
            by_symbol.setdefault(split_instrument(instrument)[1], []).append(instrument)
        try:
            financing, settlement = _financing(cfg.get("financing"), [*known, *by_symbol])
            margin = _margin_policy(cfg.get("margin"))
        except LabConfigError as exc:
            raise NodeConfigError(str(exc)) from None
        if settlement is not None:
            raise NodeConfigError(
                "financing.cash_settlement is not a node option: T+n settlement follows the "
                "market rules' settlement_days"
            )
        if financing is not None:
            if financing.locate:
                raise NodeConfigError(
                    "financing.locate is not enforced by the node's risk engine; remove it"
                )

            def expand(table: Mapping[str, Any]) -> dict[str, Any]:
                out: dict[str, Any] = {}
                for key, value in table.items():
                    for instrument in by_symbol.get(key, [key]):
                        out[instrument] = value
                return out

            financing = replace(
                financing, borrow=expand(financing.borrow), funding=expand(financing.funding)
            )
        zones = set()
        for instrument in known:
            try:
                zones.add(latest_rules(registry(instrument)).calendar.tz)
            except (KeyError, ValueError):
                continue
        return financing, margin, (zones.pop() if len(zones) == 1 else UTC)

    def _make_protections(self, named: Mapping[str, Rulebook]) -> ProtectionHook | None:
        """``protections``: a list of ``{"method": ...}`` specs, or ``{"protections": [...],
        "bar_ns": n}``.  ``"N sessions"`` durations use the first named market's calendar."""
        spec = self.config.get("protections")
        if spec is None:
            return None
        env: dict[str, Any] = {}
        if isinstance(spec, Mapping):
            spec = _obj(spec, "protections", {"protections", "bar_ns"}, {"protections"})
            if "bar_ns" in spec:
                env["bar_ns"] = _int(spec["bar_ns"], "protections.bar_ns", 1)
            spec = spec["protections"]
        if not isinstance(spec, list) or not spec:
            raise NodeConfigError("protections must be a nonempty list of protection specs")
        if named:
            env["calendar"] = latest_rules(next(iter(named.values()))).calendar
        try:
            return ProtectionHook(spec, **env)
        except (ValueError, TypeError) as exc:
            raise NodeConfigError(f"protections: {exc}") from None

    def _make_notifier(self) -> NotificationManager | None:
        spec = self.config.get("notify")
        if not spec:
            return None
        try:
            return NotificationManager.from_config(spec)
        except (ValueError, TypeError) as exc:
            raise NodeConfigError(f"notify: {exc}") from None

    def _parse_oms(self, account: Mapping[str, Any]) -> str:
        """``account.oms`` (``netting`` default or ``hedging``), validated like the lab's."""
        if "oms" not in account:
            return "netting"
        from vietquant.backtest.spec import _oms
        from vietquant.core.spec import LabConfigError

        try:
            return _oms(account["oms"])
        except LabConfigError as exc:
            raise NodeConfigError(str(exc)) from None

    def _fault_options(self, cfg: Mapping[str, Any]) -> dict[str, Any]:
        """Venue keyword arguments for ``oms``, the extra order boards (``plo``, ``negotiated``,
        ``odd_lot``), ``reject_prob`` and ``reject_seed``, with the lab's names and parsing
        (the lab's ``execution.*`` keys sit under ``venue`` here).  Empty when none is set."""
        out: dict[str, Any] = {}
        if self._oms_mode != "netting":
            out["oms"] = self._oms_mode
        if not ({*_VENUE_FAULT_KEYS} & set(cfg)):
            return out
        from vietquant.backtest.spec import _boards
        from vietquant.core.spec import LabConfigError, _number
        from vietquant.core.spec import _int as lab_int

        try:
            if "reject_prob" in cfg:
                out["reject_prob"] = _number(cfg["reject_prob"], "venue.reject_prob", 0.0, 1.0)
            if "reject_seed" in cfg:
                out["reject_seed"] = lab_int(cfg["reject_seed"], "venue.reject_seed", 0, 2**63 - 1)
            boards = _boards(cfg)
        except LabConfigError as exc:
            raise NodeConfigError(str(exc).replace("execution.", "venue.")) from None
        if boards is not None:
            out["boards"] = boards
        return out

    def _make_venue(self, cfg: dict, registry: RulesRegistry, derived: bool) -> Venue:
        if self._venue_type == "broker":
            wrong = sorted(({*_VENUE_FAULT_KEYS} & set(cfg)) | ({"oms"} & set(self._account_cfg)))
            if wrong:
                raise NodeConfigError(
                    f"{', '.join(wrong)}: only simulated and paper venues model these; with a "
                    "broker venue the broker decides"
                )
            slots = []
            for provider, options, codes in self._broker_entries(cfg):
                if options.get("network") == "mainnet" and self.mode != "live":
                    raise NodeConfigError(
                        f"venue: network 'mainnet' is only allowed in mode 'live' (mode is "
                        f"{self.mode!r}); use the testnet"
                    )
                reconcile = self._on_reconnect
                broker_venue = BrokerVenue(
                    None,
                    name=provider,
                    on_failure=self._broker_failed,
                    on_reconnect=reconcile,
                    on_unresolved=partial(reconcile, unresolved=True),
                )
                slots.append(
                    _BrokerSlot(
                        broker_venue,
                        provider,
                        dict(options),
                        None if codes is None else frozenset(codes),
                    )
                )
            self._slots = slots
            if len(slots) == 1 and slots[0].codes is None:
                return slots[0].venue
            return MultiBrokerVenue(
                {code: slot.venue for slot in slots for code in slot.codes or ()}
            )
        latency = _int(cfg.get("latency_ns", 0), "venue.latency_ns")
        slippage_bps = cfg.get("slippage_bps")
        slippage = (
            NoSlippage()
            if slippage_bps is None
            else FixedBpsSlippage(_dec(slippage_bps, "venue.slippage_bps"))
        )
        participation = cfg.get("max_participation")
        model = BarExecutionModel(
            cost=RulesCost(registry),
            slippage=slippage,
            max_participation=None
            if participation is None
            else _dec(participation, "venue.max_participation", positive=True),
            fill_zero_volume=_bool(cfg.get("fill_zero_volume", False), "venue.fill_zero_volume"),
        )
        leverage = cfg.get("max_leverage", "1" if derived else None)
        cls = SimulatedVenue if self._venue_type == "sim" else PaperVenue
        try:
            return cls(
                registry,
                latency_ns=latency,
                queue=cfg.get("queue", "back"),
                respect_top_size=_bool(cfg.get("respect_top_size", True), "venue.respect_top_size"),
                bar_model=model,
                max_leverage=None
                if leverage is None
                else _dec(leverage, "venue.max_leverage", positive=True),
                allow_short=_bool(cfg.get("allow_short", True), "venue.allow_short"),
                emulate_conditional=_bool(
                    cfg.get("emulate_conditional", True), "venue.emulate_conditional"
                ),
                policy=BarPolicy(
                    cfg.get("intrabar", "pessimistic"),
                    cfg.get("trail_update", "completed"),
                    _int(cfg.get("stop_latency_bars", 0), "venue.stop_latency_bars"),
                ),
                trigger_source=cfg.get("trigger_source", "last"),
                latency=cfg.get("latency"),
                response_latency_ns=_int(
                    cfg.get("response_latency_ns", 0), "venue.response_latency_ns"
                ),
                queue_unit=None
                if cfg.get("queue_unit") is None
                else _dec(cfg["queue_unit"], "venue.queue_unit", positive=True),
                match_clock=cfg.get("match_clock", "exchange"),
                clock_offset_ns=_signed_int(cfg.get("clock_offset_ns", 0), "venue.clock_offset_ns"),
                consume_liquidity=_bool(
                    cfg.get("consume_liquidity", False), "venue.consume_liquidity"
                ),
                stop_latency_ns=_int(cfg.get("stop_latency_ns", 0), "venue.stop_latency_ns"),
                **self._fault_options(cfg),
                retain_orders=self._retain,
            )
        except ValueError as exc:
            raise NodeConfigError(f"venue: {exc}") from None

    def _parse_replay(self, value: Any) -> dict[str, Any] | None:
        if value is None:
            return None
        spec = _obj(value, "replay", {"synthetic", "csv", "files", "start", "end"})
        out: dict[str, Any] = {"instruments": {}, "sources": []}
        out["start"] = _time(spec["start"], "replay.start") if "start" in spec else None
        out["end"] = _time(spec["end"], "replay.end") if "end" in spec else None
        if "synthetic" in spec:
            syn = _obj(
                spec["synthetic"],
                "replay.synthetic",
                {
                    "symbols",
                    "periods",
                    "seed",
                    "start",
                    "interval",
                    "venue",
                    "period_ns",
                    "annual_drift",
                    "annual_vol",
                    "market_beta",
                    "n_sectors",
                },
                {"symbols", "periods", "seed", "start"},
            )
            venue = syn.get("venue", "SIM")
            symbols = _strings(syn["symbols"], "replay.synthetic.symbols")
            extra = {
                k: syn[k]
                for k in ("annual_drift", "annual_vol", "market_beta", "n_sectors")
                if k in syn
            }
            from vietquant.data.bars import synthetic_universe

            try:
                instruments, bars = synthetic_universe(
                    symbols,
                    start=datetime.fromisoformat(_text(syn["start"], "replay.synthetic.start")),
                    periods=_int(syn["periods"], "replay.synthetic.periods", 1),
                    seed=_int(syn["seed"], "replay.synthetic.seed"),
                    period_ns=_int(
                        syn.get("period_ns", NS_PER_DAY), "replay.synthetic.period_ns", 1
                    ),
                    **extra,
                )
            except ValueError as exc:
                raise NodeConfigError(f"replay.synthetic: {exc}") from None
            for symbol, instrument in instruments.items():
                out["instruments"][instrument_id(venue, symbol)] = instrument
            out["sources"].append(
                partial(bar_events, bars, venue=venue, interval=syn.get("interval", "1d"))
            )
        if "csv" in spec:
            csv_cfg = _obj(spec["csv"], "replay.csv", {"path", "venue", "interval"}, {"path"})
            from vietquant.data.bars import load_bars_csv

            path = self._path(_text(csv_cfg["path"], "replay.csv.path"))
            venue = csv_cfg.get("venue", "SIM")
            try:
                with path.open(newline="", encoding="utf-8") as handle:
                    bars = load_bars_csv(handle)
            except (OSError, ValueError) as exc:
                raise NodeConfigError(f"replay.csv: {exc}") from None
            for symbol in sorted({b.symbol for b in bars}):
                out["instruments"][instrument_id(venue, symbol)] = Instrument(symbol, venue=venue)
            out["sources"].append(
                partial(bar_events, bars, venue=venue, interval=csv_cfg.get("interval", "1d"))
            )
        if "files" in spec:
            for i, name in enumerate(_strings(spec["files"], "replay.files")):
                path = self._path(name)
                if not path.exists():
                    raise NodeConfigError(f"replay.files[{i}]: {path} does not exist")
                out["sources"].append(path)
        if not out["sources"]:
            raise NodeConfigError("replay needs one of synthetic, csv or files")
        return out

    def _parse_strategies(self, value: Any) -> list[Strategy]:
        if not isinstance(value, list):
            raise NodeConfigError("strategies must be a list")
        known = list(self._instruments)
        strategies: list[Strategy] = []
        for i, entry in enumerate(value):
            path = f"strategies[{i}]"
            spec = _obj(entry, path, {"name", "params", "instruments", "id"}, {"name"})
            name = _text(spec["name"], f"{path}.name")
            params = spec.get("params", {})
            if not isinstance(params, dict):
                raise NodeConfigError(f"{path}.params must be an object")
            instruments = (
                _strings(spec["instruments"], f"{path}.instruments")
                if "instruments" in spec
                else known
            )
            try:
                for instrument in instruments:
                    split_instrument(instrument)
                strategies.append(
                    make_strategy(name, params, strategy_id=spec.get("id"), instruments=instruments)
                )
            except (ValueError, TypeError) as exc:
                raise NodeConfigError(f"{path}: {exc}") from None
        return strategies


__all__ = ["NodeBuild"]
