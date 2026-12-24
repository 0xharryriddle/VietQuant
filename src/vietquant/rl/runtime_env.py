"""Train and trade through the same execution path: an RL environment on the event runtime.

``RuntimeTradingEnv`` drives a :class:`vietquant.runtime.kernel.Runtime` (clock, bus, cache, OMS,
:class:`~vietquant.runtime.risk.RiskEngine`, ledger and the
:class:`~vietquant.runtime.venues.sim.SimulatedVenue` with market rules, latency and fees) over
a replayed event stream, one *decision interval* per step.  ``PolicyStrategy`` is the same
agent as a runtime strategy: any trained policy plays in ``TradingNode`` backtest, paper or
live sessions through the identical observation builder, action decoder and order generator,
so what was trained is what trades.  With the same policy and the same replay both produce the
identical orders, fills and equity (``tests/test_rl_runtime_env.py`` proves it).

**Decision points.**  A *qualifying instant* is one whose events include market data of the
traded ``instrument`` of kind ``decision_on`` (``"bar"``, optionally one ``interval``,
``"trade"`` or ``"quote"``).  Every ``decision_every``-th qualifying instant is a decision
point.  At a decision point the environment (or strategy) samples the reference price (bar
close / last trade / quote mid) from the runtime *cache*, builds the observation, and the
policy's target position becomes at most one market order.  The order goes through the risk
engine and venue and can first execute against data of a *later* instant, so nothing trades on
prices it has not seen.  The first ``warmup`` points (default ``lookback``) only collect
history; the first observation returned by ``reset`` is the first actionable point.

**Observation** (from the cache and the ledger only): the last ``lookback`` log returns between
consecutive decision-point prices (oldest first, zero padded, clipped to ``+-return_clip``),
their standard deviation, and the signed position value as a fraction of equity (clipped to
``+-5``).  No look-ahead and no knowledge of the episode's end.

**Action.**  ``actions="discrete"``: an index into ``targets`` (default ``[-1, 0, 1]``);
``"continuous"``: one value in ``[-1, 1]``.  The target is a fraction of ``exposure * equity``;
the quantity is rounded toward zero to the lot size, shorts are dropped where the market
forbids them, orders pending at the venue count towards the position, and a rebalance smaller
than ``band * exposure * equity`` is not sent (unless the target is flat).

**Reward.**  Equity change over the decision interval (marks, fees and the costs the venue
charged are all inside the ledger) divided by the initial equity, times ``reward_scale``
(default 100: percent of initial equity).  ``terminated`` when the data is exhausted; the orders
of the last decision can no longer fill, as in the strategy.

**Info.**  ``step``, ``ts_ns``, ``price``, ``target_fraction``, ``position``, ``equity``,
``cash``, ``pnl_step`` (currency), ``fees_step``, ``fees_total``, ``orders`` and ``rejects``
(this step), ``fills`` (this step), ``kill_switch``, ``last_reject`` (reason text).

With no ``node``, ``synth`` or ``lake`` the default is ``synth={}``: a 250-bar GBM path of
``SIM:AAA`` (default instrument), fresh each episode, so ``make("vietquant/RuntimeTrading-v0")``
works without configuration.

**Event sources** (config): ``node`` is any :class:`TradingNode` config (``mode`` is forced to
``backtest``); its ``replay`` (``synthetic``, ``csv``, ``files`` = JSONL recordings), ``venue``,
``risk``, ``account`` and ``market`` sections are used as is.  Alternatively ``synth`` generates
a fresh price path per episode with :mod:`vietquant.synth` (``model`` ``gbm``/``merton``/
``heston``, ``params``, ``symbol``, ``venue``, ``periods``, ``start``, ``interval_ns``,
``interval``, ``s0``, ``seed``), or ``lake`` replays stored events (``root``, ``instruments``,
``kinds``, ``start``, ``end``).  With ``reseed`` (default) the synthetic universe / synth path
changes every episode (seed ``base + 10007 * reset_seed + episode``); the replay of recordings
and the lake is the same every episode.  ``synth`` and ``lake`` derive flat-fee rules for the
instrument from ``node.venue`` (``commission_bps``, ``sell_tax_bps``, ``allow_short``) unless the
node names a ``market``.

``baseline_policies(env)`` gives ``flat``, ``long``, ``momentum`` and ``reversal`` policies.
Deploy a trained agent (``agent.to_dict()`` saved as JSON) with ``PolicyStrategy``::

    {"strategies": [{"name": "rl_policy", "params": {"agent_file": "agent.json",
                     "instrument": "SIM:AAA", "lookback": 5, "targets": [-1, 0, 1]}}]}

The observation/action parameters of the strategy must equal the environment's.
``rl_policy`` is a built-in of the ``runtime_strategies`` slot (``vietquant.runtime.strategy``).
"""

from __future__ import annotations

import copy
import json
import math
import random
from collections import deque
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from decimal import ROUND_DOWN, Decimal
from pathlib import Path
from typing import Any, ClassVar

from vietquant.core.domain import NS_PER_DAY, Instrument, Side
from vietquant.rl.core import Action, Env, Info, Observation, StepResult, _note_read
from vietquant.rl.evaluate import reset_policy_state
from vietquant.rl.spaces import Box, Discrete
from vietquant.runtime.events import (
    BarEvent,
    Event,
    FillEvent,
    OrderEvent,
    OrderState,
    QuoteTick,
    TradeTick,
    instrument_id,
    split_instrument,
)
from vietquant.runtime.node import TradingNode
from vietquant.runtime.rules import rules_from_instrument
from vietquant.runtime.strategy import Strategy

_POSITION_CLIP = 5.0
_SEED_STRIDE = 10_007
_DECISION_KINDS = {"bar": BarEvent, "trade": TradeTick, "quote": QuoteTick}
_SPEC_KEYS = frozenset(
    {
        "instrument",
        "decision_on",
        "interval",
        "decision_every",
        "lookback",
        "return_clip",
        "actions",
        "targets",
        "exposure",
        "band",
        "warmup",
    }
)
_ENV_KEYS = frozenset(
    {"node", "synth", "lake", "reseed", "reward_scale", "seed", "strategy_id"} | _SPEC_KEYS
)
_SYNTH_KEYS = frozenset(
    {
        "model",
        "params",
        "symbol",
        "venue",
        "periods",
        "start",
        "interval_ns",
        "interval",
        "s0",
        "seed",
    }
)
_LAKE_KEYS = frozenset({"root", "instruments", "kinds", "start", "end"})
_SYNTH_DEFAULTS: dict[str, dict[str, float]] = {
    "gbm": {"mu": 0.07, "sigma": 0.2},
    "merton": {
        "mu": 0.07,
        "sigma": 0.2,
        "jump_intensity": 1.0,
        "jump_mean": -0.03,
        "jump_std": 0.06,
    },
    "heston": {"v0": 0.04, "kappa": 2.0, "theta": 0.04, "xi": 0.3, "rho": -0.7, "r": 0.0},
}


# ---------------------------------------------------------------------------- validation
def _number(name: str, value: object, low: float, high: float, *, open_low: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    number = float(value)
    if not math.isfinite(number) or (number <= low if open_low else number < low) or number > high:
        raise ValueError(f"{name} must be a number {'>' if open_low else '>='} {low} and <= {high}")
    return number


def _integer(name: str, value: object, low: int, high: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
        raise ValueError(f"{name} must be an integer in [{low}, {high}]")
    return value


def _keys(name: str, config: object, allowed: frozenset[str]) -> Mapping[str, Any]:
    if not isinstance(config, Mapping):
        raise ValueError(f"{name} must be a mapping")
    unknown = sorted(set(config) - allowed)
    if unknown:
        raise ValueError(f"{name}: unknown keys {unknown}; allowed: {sorted(allowed)}")
    return config


def _dec(value: float) -> Decimal:
    return Decimal(repr(float(value)))


# ---------------------------------------------------------------------------- shared core
@dataclass(frozen=True, slots=True)
class TradingSpec:
    """Observation, action and order parameters shared by the environment and the strategy."""

    instrument: str
    decision_on: str = "bar"
    interval: str | None = None
    decision_every: int = 1
    lookback: int = 5
    return_clip: float = 0.2
    actions: str = "discrete"
    targets: tuple[float, ...] = (-1.0, 0.0, 1.0)
    exposure: float = 1.0
    band: float = 0.05
    warmup: int | None = None

    @classmethod
    def parse(cls, params: Mapping[str, Any]) -> TradingSpec:
        _keys("parameters", params, _SPEC_KEYS)
        instrument = params.get("instrument")
        if not isinstance(instrument, str):
            raise ValueError("instrument must be a 'VENUE:SYMBOL' string")
        split_instrument(instrument)
        decision_on = params.get("decision_on", "bar")
        if decision_on not in _DECISION_KINDS:
            raise ValueError(f"decision_on must be one of {sorted(_DECISION_KINDS)}")
        interval = params.get("interval")
        if interval is not None and (not isinstance(interval, str) or decision_on != "bar"):
            raise ValueError("interval must be a string and needs decision_on='bar'")
        actions = params.get("actions", "discrete")
        if actions not in ("discrete", "continuous"):
            raise ValueError("actions must be 'discrete' or 'continuous'")
        raw = params.get("targets", (-1.0, 0.0, 1.0))
        if not isinstance(raw, Sequence) or isinstance(raw, str) or not raw:
            raise ValueError("targets must be a nonempty list of fractions in [-1, 1]")
        targets = tuple(sorted({_number("targets", t, -1.0, 1.0) for t in raw}))
        warmup = params.get("warmup")
        lookback = _integer("lookback", params.get("lookback", 5), 1, 500)
        return cls(
            instrument=instrument,
            decision_on=decision_on,
            interval=interval,
            decision_every=_integer("decision_every", params.get("decision_every", 1), 1, 10**6),
            lookback=lookback,
            return_clip=_number(
                "return_clip", params.get("return_clip", 0.2), 0.0, 1.0, open_low=True
            ),
            actions=actions,
            targets=targets,
            exposure=_number("exposure", params.get("exposure", 1.0), 0.0, 100.0, open_low=True),
            band=_number("band", params.get("band", 0.05), 0.0, 1.0),
            warmup=None if warmup is None else _integer("warmup", warmup, 0, 10**6),
        )

    @property
    def warmup_points(self) -> int:
        return self.lookback if self.warmup is None else self.warmup

    @property
    def observation_names(self) -> tuple[str, ...]:
        names = [f"ret_{i}" for i in range(self.lookback - 1, -1, -1)]
        return (*names, "vol", "position")

    @property
    def observation_space(self) -> Box:
        c, n = self.return_clip, self.lookback
        low = (*([-c] * n), 0.0, -_POSITION_CLIP)
        high = (*([c] * n), c, _POSITION_CLIP)
        return Box(low, high)


class DecisionCore:
    """Decision counting, price history, observations and orders; no runtime object inside.

    Both :class:`RuntimeTradingEnv` and :class:`PolicyStrategy` call it in the same order at
    every qualifying instant: :meth:`tick`, then :meth:`sample`, :meth:`observe`, :meth:`decode`
    and :meth:`order`.
    """

    def __init__(self, spec: TradingSpec) -> None:
        self.spec = spec
        self._seen = 0
        self._prices: deque[float] = deque(maxlen=spec.lookback + 1)
        self.points = 0

    def qualifies(self, event: Event) -> bool:
        spec = self.spec
        if not isinstance(event, _DECISION_KINDS[spec.decision_on]):
            return False
        if event.instrument != spec.instrument:  # type: ignore[attr-defined]
            return False
        if getattr(event, "off_book", False):  # an odd lot or a put-through trade
            return False
        return spec.interval is None or event.interval == spec.interval  # type: ignore[attr-defined]

    def tick(self) -> bool:
        """Count one qualifying instant; true when it is a decision point."""
        index = self._seen
        self._seen += 1
        return index % self.spec.decision_every == 0

    def price(self, cache: Any) -> Decimal | None:
        spec = self.spec
        if spec.decision_on == "bar":
            bar = cache.bar(spec.instrument, spec.interval)
            return None if bar is None else bar.close
        if spec.decision_on == "trade":
            trade = cache.trade(spec.instrument)
            return None if trade is None else trade.price
        return cache.mid(spec.instrument)

    def sample(self, cache: Any) -> bool:
        """Record the reference price of this decision point; false when there is none."""
        price = self.price(cache)
        if price is None or not price > 0:
            return False
        self._prices.append(float(price))
        self.points += 1
        return True

    @property
    def ready(self) -> bool:
        """True once ``warmup`` points of history exist (the policy may act)."""
        return self.points > self.spec.warmup_points

    def observe(self, accounting: Any) -> Observation:
        spec = self.spec
        prices = list(self._prices)
        rets = [math.log(b / a) for a, b in zip(prices, prices[1:], strict=False)]
        clip = spec.return_clip
        rets = [min(max(r, -clip), clip) for r in rets]
        window = [0.0] * (spec.lookback - len(rets)) + rets
        vol = statistics_pstdev(rets)
        equity = accounting.equity
        snapshot = accounting.position(spec.instrument)
        position = float(snapshot.market_value / equity) if equity > 0 else 0.0
        position = min(max(position, -_POSITION_CLIP), _POSITION_CLIP)
        return tuple(float(v) for v in (*window, min(vol, clip), position))

    def decode(self, action: Any) -> float:
        """Target fraction of ``exposure * equity`` for a policy output."""
        spec = self.spec
        if spec.actions == "discrete":
            if (
                isinstance(action, bool)
                or not isinstance(action, int)
                or not (0 <= action < len(spec.targets))
            ):
                raise ValueError(f"action must be an int in [0, {len(spec.targets) - 1}]")
            return spec.targets[action]
        value = action[0] if isinstance(action, Sequence) else action
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
        ):
            raise ValueError("continuous action must be one finite number in [-1, 1]")
        return min(max(float(value), -1.0), 1.0)

    def order(
        self, cache: Any, accounting: Any, rules: Any, fraction: float
    ) -> tuple[Side, Decimal] | None:
        """The market order that moves the position (including pending orders) to the target."""
        spec = self.spec
        price = self.price(cache)
        equity = accounting.equity
        if price is None or not price > 0 or not equity > 0:
            return None
        if fraction < 0 and not rules.allow_short:
            fraction = 0.0
        unit = price * rules.multiplier
        raw = _dec(fraction * spec.exposure) * equity / unit
        target = _round_quantity(raw, rules)
        position = accounting.quantity(spec.instrument)
        for order in cache.orders(spec.instrument, open_only=True):
            pending = order.quantity - order.filled
            position += pending if order.side is Side.BUY else -pending
        delta = target - position
        if delta == 0:
            return None
        if target != 0 and abs(delta) * unit < _dec(spec.band * spec.exposure) * equity:
            return None
        quantity = abs(delta)
        return (Side.BUY if delta > 0 else Side.SELL), quantity


def statistics_pstdev(values: Sequence[float]) -> float:
    if not values:
        return 0.0
    mean = sum(values) / len(values)
    return math.sqrt(sum((v - mean) ** 2 for v in values) / len(values))


def _round_quantity(raw: Decimal, rules: Any) -> Decimal:
    if rules.odd_lot_allowed:
        return raw.quantize(Decimal("1e-8"), rounding=ROUND_DOWN)
    return (raw // rules.lot_size) * rules.lot_size


# ---------------------------------------------------------------------------- event sources
def _batches(events: Iterable[Event]) -> Iterator[list[Event]]:
    """Group a time-ordered stream by ``ts_init`` exactly like ``Runtime.run`` does."""
    batch: list[Event] = []
    ts = None
    for event in events:
        if batch and event.ts_init != ts:
            yield batch
            batch = []
        batch.append(event)
        ts = event.ts_init
    if batch:
        yield batch


def _parse_time(value: object, name: str) -> datetime:
    if not isinstance(value, str):
        raise ValueError(f"{name} must be an ISO-8601 string with a UTC offset")
    try:
        moment = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        raise ValueError(f"{name} must be an ISO-8601 string with a UTC offset") from None
    if moment.tzinfo is None:
        raise ValueError(f"{name} must include a UTC offset")
    return moment


def _replay_files(replay: Mapping[str, Any]) -> list[Path]:
    """The files a node ``replay`` reads: ``csv.path`` and each of ``files``, a directory by
    its ``.jsonl``/``.jsonl.gz`` files as :func:`vietquant.runtime.replay.read_jsonl` does
    (relative paths from the working directory, the node's base)."""
    csv = replay.get("csv")
    names = [csv["path"]] if isinstance(csv, Mapping) else []
    out: list[Path] = []
    for name in [*names, *replay.get("files", [])]:
        path = Path(name)
        if path.is_dir():
            out.extend(sorted([*path.rglob("*.jsonl"), *path.rglob("*.jsonl.gz")]))
        else:
            out.append(path)
    return out


def _synth_events(spec: Mapping[str, Any], seed: int) -> tuple[list[Event], str, Instrument]:
    from vietquant.runtime.replay import bar_events
    from vietquant.synth import gbm_paths, heston_paths, merton_paths, to_market_data

    model = spec.get("model", "gbm")
    if model not in _SYNTH_DEFAULTS:
        raise ValueError(f"synth.model must be one of {sorted(_SYNTH_DEFAULTS)}")
    params = dict(_SYNTH_DEFAULTS[model])
    given = spec.get("params", {})
    if not isinstance(given, Mapping):
        raise ValueError("synth.params must be a mapping")
    unknown = sorted(set(given) - set(params))
    if unknown:
        raise ValueError(f"synth.params: unknown keys {unknown} for model {model!r}")
    params.update({k: _number(f"synth.params.{k}", v, -1e6, 1e6) for k, v in given.items()})
    symbol = spec.get("symbol", "AAA")
    venue = spec.get("venue", "SIM")
    periods = _integer("synth.periods", spec.get("periods", 250), 3, 10**6)
    interval_ns = _integer("synth.interval_ns", spec.get("interval_ns", NS_PER_DAY), 1, 2**62)
    s0 = _number("synth.s0", spec.get("s0", 100.0), 0.0, 1e9, open_low=True)
    start = _parse_time(spec.get("start", "2025-01-01T00:00:00+00:00"), "synth.start")
    rng = random.Random(seed)
    dt = interval_ns / (252.0 * NS_PER_DAY)
    if model == "gbm":
        path = gbm_paths(s0, params["mu"], params["sigma"], dt, periods - 1, 1, rng)[0]
    elif model == "merton":
        path = merton_paths(
            s0, params["mu"], params["sigma"], params["jump_intensity"], params["jump_mean"],
            params["jump_std"], dt, periods - 1, 1, rng,
        )[0]  # fmt: skip
    else:
        path = heston_paths(
            s0, params["v0"], params["kappa"], params["theta"], params["xi"], params["rho"],
            params["r"], dt, periods - 1, 1, rng,
        )[0][0]  # fmt: skip
    data = to_market_data(path, [symbol], start, interval_ns, rng=random.Random(seed + 1))
    events: list[Event] = list(bar_events(data, venue=venue, interval=spec.get("interval", "1d")))
    return events, instrument_id(venue, symbol), Instrument(symbol, venue=venue)


# ---------------------------------------------------------------------------- environment
class RuntimeTradingEnv(Env):
    """Single-instrument position taking through the real runtime; see the module doc."""

    id: ClassVar[str] = "vietquant/RuntimeTrading-v0"

    def __init__(
        self,
        *,
        node: Mapping[str, Any] | None = None,
        synth: Mapping[str, Any] | None = None,
        lake: Mapping[str, Any] | None = None,
        instrument: str | None = None,
        reseed: bool = True,
        reward_scale: float = 100.0,
        seed: int = 0,
        strategy_id: str = "rl_policy",
        **spec: Any,
    ) -> None:
        sources = [x is not None for x in (synth, lake)]
        if sum(sources) > 1:
            raise ValueError("give at most one of synth and lake")
        if node is not None and not isinstance(node, Mapping):
            raise ValueError("node must be a mapping (a TradingNode config)")
        self._node_cfg: dict[str, Any] = copy.deepcopy(dict(node or {}))
        if node is None and synth is None and lake is None:
            synth = {}  # default source: a fresh 250-bar gbm path of SIM:AAA per episode
        self._synth = None if synth is None else dict(_keys("synth", synth, _SYNTH_KEYS))
        self._lake = None if lake is None else dict(_keys("lake", lake, _LAKE_KEYS))
        if not isinstance(reseed, bool):
            raise ValueError("reseed must be a boolean")
        self.reseed = reseed
        self.reward_scale = _number("reward_scale", reward_scale, 0.0, 1e9, open_low=True)
        self.seed = _integer("seed", seed, 0, 2**62)
        if not isinstance(strategy_id, str) or not strategy_id:
            raise ValueError("strategy_id must be a nonempty string")
        self.strategy_id = strategy_id
        if instrument is None:
            instrument = self._default_instrument()
        self.spec = TradingSpec.parse({**spec, "instrument": instrument})
        self._seed = self.seed
        self._episode = 0
        self.observation_names = self.spec.observation_names
        self.observation_space = self.spec.observation_space
        if self.spec.actions == "discrete":
            self.action_space: Discrete | Box = Discrete(len(self.spec.targets))
            self.action_names = tuple(f"target_{t:g}" for t in self.spec.targets)
        else:
            self.action_space = Box((-1.0,), (1.0,))
            self.action_names = ("target",)
        self.node: TradingNode | None = None
        self.fills: list[FillEvent] = []
        self.equity_curve: list[tuple[int, Decimal]] = []
        self._core = DecisionCore(self.spec)
        self._done = True
        self._batches: Iterator[list[Event]] = iter(())
        self._first: list[Event] | None = None
        self._ts = 0
        self._rejects = 0
        self._last_reject = ""
        self._pending_fills: list[FillEvent] = []
        self._build(0)  # fail early on a bad configuration

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> RuntimeTradingEnv:
        """Build from a JSON-ready mapping; unknown keys and invalid values raise ``ValueError``."""
        _keys("config", config, _ENV_KEYS)
        return cls(**dict(config))

    # -- construction of one episode's node ---------------------------------------
    def _default_instrument(self) -> str:
        if self._synth is not None:
            return instrument_id(self._synth.get("venue", "SIM"), self._synth.get("symbol", "AAA"))
        if self._lake is not None:
            names = self._lake.get("instruments")
            if isinstance(names, list) and len(names) == 1:
                return names[0]
            raise ValueError("lake.instruments must list exactly one instrument, or set instrument")
        replay = self._node_cfg.get("replay") or {}
        syn = replay.get("synthetic") if isinstance(replay, Mapping) else None
        if isinstance(syn, Mapping) and syn.get("symbols"):
            return instrument_id(syn.get("venue", "SIM"), syn["symbols"][0])
        raise ValueError("instrument is required (VENUE:SYMBOL of the traded instrument)")

    def _build(self, episode_seed_offset: int) -> TradingNode:
        cfg = copy.deepcopy(self._node_cfg)
        cfg["mode"] = "backtest"
        cfg.setdefault("strategies", [])
        events: list[Event] | None = None
        rules = None
        offset = episode_seed_offset if self.reseed else 0
        if self._synth is not None:
            base = _integer("synth.seed", self._synth.get("seed", 0), 0, 2**62)
            events, _, inst = _synth_events(self._synth, base + offset)
            cfg.pop("replay", None)
            rules = self._derived_rules(cfg, [(instrument_id(inst.venue, inst.symbol), inst)])
        elif self._lake is not None:
            events, pairs = self._lake_events()
            cfg.pop("replay", None)
            rules = self._derived_rules(cfg, pairs)
        else:
            replay = cfg.get("replay")
            syn = replay.get("synthetic") if isinstance(replay, dict) else None
            if isinstance(syn, dict) and "seed" in syn:
                syn["seed"] = _integer("replay.synthetic.seed", syn["seed"], 0, 2**62) + offset
            if (
                isinstance(replay, dict)
                and "files" in replay
                and not (replay.get("synthetic") or replay.get("csv"))
            ):
                venue, symbol = split_instrument(self.spec.instrument)
                inst = Instrument(symbol, venue=venue)
                rules = self._derived_rules(cfg, [(self.spec.instrument, inst)])
        node = TradingNode(cfg, mode="backtest", rules=rules, events=events)
        try:
            node.runtime.rules(self.spec.instrument)
        except (KeyError, ValueError) as exc:
            raise ValueError(
                f"instrument {self.spec.instrument!r} has no usable rules: {exc}"
            ) from None
        if events is None:  # the node replays its config's files (validated by the node)
            _note_read(*_replay_files(cfg["replay"]))
        return node

    @staticmethod
    def _derived_rules(cfg: dict, pairs: Sequence[tuple[str, Instrument]]) -> dict | None:
        if "market" in cfg or "markets" in cfg:
            return None
        venue_cfg = cfg.get("venue", {})
        fees = {}
        for key in ("commission_bps", "sell_tax_bps"):
            fees[key] = Decimal(str(venue_cfg.pop(key, 0)))
        allow_short = venue_cfg.get("allow_short", True)
        cfg["venue"] = venue_cfg
        currency = cfg.get("account", {}).get("currency", "USD")
        return {
            ident: rules_from_instrument(
                inst.venue, inst, currency=currency, allow_short=allow_short, **fees
            )
            for ident, inst in pairs
        }

    def _lake_events(self) -> tuple[list[Event], list[tuple[str, Instrument]]]:
        from vietquant.lake import Lake

        spec = self._lake or {}
        names = spec.get("instruments")
        if not isinstance(names, list) or not names or not all(isinstance(n, str) for n in names):
            raise ValueError("lake.instruments must be a nonempty list of 'VENUE:SYMBOL'")
        pairs = []
        for name in names:
            venue, symbol = split_instrument(name)
            pairs.append((name, Instrument(symbol, venue=venue)))
        start, end = spec.get("start"), spec.get("end")
        lake = Lake(spec.get("root"))
        events = list(
            lake.events(
                instruments=names,
                kinds=spec.get("kinds"),
                start=None if start is None else _parse_time(start, "lake.start"),
                end=None if end is None else _parse_time(end, "lake.end"),
            )
        )
        _note_read(*lake.last_scan)  # the files this window's scan planned
        return events, pairs

    # -- stepping the runtime --------------------------------------------------------
    @property
    def runtime(self) -> Any:
        if self.node is None:
            raise RuntimeError("call reset() first")
        return self.node.runtime

    def _advance(self) -> bool:
        """Process batches up to and including the next decision point; false at the end."""
        rt = self.runtime
        core = self._core
        while True:
            if self._first is not None:
                batch, self._first = self._first, None
            else:
                batch = next(self._batches, None)  # type: ignore[assignment]
            if batch is None:
                rt.stop()
                self._done = True
                return False
            rt.process(batch)
            if any(core.qualifies(e) for e in batch) and core.tick():
                self._ts = batch[0].ts_init
                if core.sample(rt.cache):
                    return True
                # no usable price at a decision point: keep going, nothing to decide on

    def reset(
        self, seed: int | None = None, options: Mapping[str, Any] | None = None
    ) -> tuple[Observation, Info]:
        if seed is not None:
            self._seed, self._episode = seed, 0
        offset = self._seed * _SEED_STRIDE + self._episode
        self._episode += 1
        self.node = node = self._build(offset)
        rt = node.runtime
        self.fills = []
        self.equity_curve = []
        self._rejects = 0
        self._last_reject = ""
        self._pending_fills: list[FillEvent] = []
        rt.bus.subscribe(FillEvent, self._on_fill)
        rt.bus.subscribe(OrderEvent, self._on_order)
        self._core = DecisionCore(self.spec)
        self._batches = _batches(node._event_stream())
        self._first = next(self._batches, None)
        if self._first is None:
            raise ValueError("the replay holds no events")
        rt.start(self._first[0].ts_init)
        self._done = False
        self._step = 0
        self._fees_total = Decimal(0)
        while True:
            if not self._advance():
                raise ValueError(
                    f"the replay is too short: it ends before the first actionable decision "
                    f"point (warmup {self.spec.warmup_points}, lookback {self.spec.lookback})"
                )
            if self._core.ready:
                break
        self._equity = rt.accounting.equity
        self._initial = self._equity
        self.equity_curve.append((self._ts, self._equity))
        return self._core.observe(rt.accounting), self._info(0.0, 0, 0, Decimal(0), Decimal(0))

    def _on_fill(self, event: Event) -> None:
        self.fills.append(event)  # type: ignore[arg-type]
        self._pending_fills.append(event)  # type: ignore[arg-type]

    def _on_order(self, event: Event) -> None:
        if event.state is OrderState.REJECTED:  # type: ignore[attr-defined]
            self._rejects += 1
            self._last_reject = event.reason  # type: ignore[attr-defined]

    def _info(
        self, fraction: float, orders: int, rejects: int, pnl: Decimal, fees: Decimal
    ) -> Info:
        rt = self.runtime
        position = rt.accounting.position(self.spec.instrument)
        price = self._core.price(rt.cache)
        return {
            "step": self._step,
            "ts_ns": int(self._ts),
            "price": None if price is None else float(price),
            "target_fraction": float(fraction),
            "position": float(position.quantity),
            "equity": float(rt.accounting.equity),
            "cash": float(rt.accounting.cash),
            "pnl_step": float(pnl),
            "fees_step": float(fees),
            "fees_total": float(self._fees_total),
            "orders": orders,
            "rejects": rejects,
            "fills": len(self._pending_fills),
            "kill_switch": bool(rt.risk.killed),
            "last_reject": self._last_reject,
        }

    def step(self, action: Action) -> StepResult:
        if self._done:
            raise RuntimeError("episode is over; call reset()")
        rt = self.runtime
        core = self._core
        fraction = core.decode(action)
        order = core.order(rt.cache, rt.accounting, rt.rules(self.spec.instrument), fraction)
        rejects_before = self._rejects
        if order is not None:
            side, quantity = order
            rt.submit_order(
                self.strategy_id, self.spec.instrument, side, quantity, "market", None, "day",
                None, None,
            )  # fmt: skip
        self._pending_fills = []
        reached = self._advance()
        equity = rt.accounting.equity
        pnl = equity - self._equity
        self._equity = equity
        self._step += 1
        fees = sum((f.fee for f in self._pending_fills), Decimal(0))
        self._fees_total += fees
        if reached:
            self.equity_curve.append((self._ts, equity))
        reward = float(pnl / self._initial) * self.reward_scale if self._initial else 0.0
        info = self._info(
            fraction, 0 if order is None else 1, self._rejects - rejects_before, pnl, fees
        )
        return core.observe(rt.accounting), float(reward), not reached, False, info

    def close(self) -> None:
        if self.node is not None and not self._done:
            self.runtime.stop()
            self._done = True


# ---------------------------------------------------------------------------- baselines
def baseline_policies(env: RuntimeTradingEnv) -> dict[str, Callable[..., Any]]:
    """``flat``, ``long``, ``momentum`` (sign of the lookback return) and ``reversal`` policies
    for ``compare_policies``; targets are snapped to the environment's allowed targets."""
    spec = env.spec

    def act(fraction: float) -> Any:
        if spec.actions == "continuous":
            return (fraction,)
        return min(range(len(spec.targets)), key=lambda i: abs(spec.targets[i] - fraction))

    def flat(observation: Sequence[float], info: Mapping[str, Any] | None = None) -> Any:
        return act(0.0)

    def long(observation: Sequence[float], info: Mapping[str, Any] | None = None) -> Any:
        return act(1.0)

    def momentum(observation: Sequence[float], info: Mapping[str, Any] | None = None) -> Any:
        total = sum(observation[: spec.lookback])
        return act(1.0 if total > 0 else -1.0 if total < 0 else 0.0)

    def reversal(observation: Sequence[float], info: Mapping[str, Any] | None = None) -> Any:
        total = sum(observation[: spec.lookback])
        return act(-1.0 if total > 0 else 1.0 if total < 0 else 0.0)

    return {"flat": flat, "long": long, "momentum": momentum, "reversal": reversal}


# ---------------------------------------------------------------------------- strategy
class PolicyStrategy(Strategy):
    """Trade a trained policy in ``TradingNode`` backtest, paper or live sessions.

    Exactly one policy source: ``policy`` (a callable ``policy(observation, info) -> action``),
    ``agent`` (an :class:`~vietquant.rl.agents.Agent` or its ``to_dict()``) or ``agent_file`` (a
    JSON file written from ``agent.to_dict()``; also SB3 agents, which need the ``[drl]``
    extra).  The remaining parameters are those of :class:`RuntimeTradingEnv`
    (``instrument`` defaults to the first of the node's strategy ``instruments``) and must equal
    the ones the policy was trained with; the agent's spaces are checked against them.
    """

    name = "rl_policy"

    def __init__(
        self,
        strategy_id: str | None = None,
        instruments: Sequence[str] = (),
        *,
        agent_file: str | Path | None = None,
        agent: Any = None,
        policy: Callable[..., Any] | None = None,
        instrument: str | None = None,
        **params: Any,
    ) -> None:
        instrument = instrument or (instruments[0] if instruments else None)
        spec = TradingSpec.parse({**params, "instrument": instrument})
        super().__init__(strategy_id, tuple(dict.fromkeys([spec.instrument, *instruments])))
        given = [x is not None for x in (agent_file, agent, policy)]
        if sum(given) != 1:
            raise ValueError("give exactly one of agent_file, agent and policy")
        self.agent: Any = None
        if policy is not None:
            if not callable(policy):
                raise ValueError("policy must be callable")
            self._policy = policy
        else:
            self.agent = self._load(agent_file, agent)
            self._check_agent(spec)
            self._policy = self.agent.policy()
        reset_policy_state(self._policy)  # one session: a recurrent policy starts fresh
        self.spec = spec
        self._core = DecisionCore(spec)
        self._flag = False
        self.decisions = 0

    @staticmethod
    def _load(agent_file: str | Path | None, agent: Any) -> Any:
        from vietquant.rl.agents import Agent

        if agent_file is not None:
            try:
                data = json.loads(Path(agent_file).read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                raise ValueError(f"cannot read agent_file {str(agent_file)!r}: {exc}") from None
            return Agent.from_dict(data)
        if isinstance(agent, Mapping):
            return Agent.from_dict(agent)
        if isinstance(agent, Agent):
            return agent
        raise ValueError("agent must be an Agent or its to_dict() mapping")

    def _check_agent(self, spec: TradingSpec) -> None:
        agent = self.agent
        if agent.observation_space.shape != spec.observation_space.shape:
            raise ValueError(
                f"the agent expects {agent.observation_space.shape[0]} observation values; "
                f"lookback {spec.lookback} gives {spec.observation_space.shape[0]}"
            )
        space = agent.action_space
        if spec.actions == "discrete":
            if not (isinstance(space, Discrete) and space.n == len(spec.targets)):
                raise ValueError(f"the agent must act on Discrete({len(spec.targets)}) targets")
        elif not (isinstance(space, Box) and space.shape == (1,)):
            raise ValueError("a continuous policy needs a one-dimensional Box action space")

    # -- handlers: only flag that the decision instrument had data this instant -------
    def _mark(self, event: Event) -> None:
        if self._core.qualifies(event):
            self._flag = True

    def on_bar(self, event: BarEvent) -> None:
        self._mark(event)

    def on_trade(self, event: TradeTick) -> None:
        self._mark(event)

    def on_quote(self, event: QuoteTick) -> None:
        self._mark(event)

    def on_instant(self, ts_ns: int) -> None:
        if not self._flag:
            return
        self._flag = False
        core = self._core
        if not core.tick() or not core.sample(self.cache):
            return
        if not core.ready:
            return
        observation = core.observe(self.portfolio)
        action = self._policy(observation, {"action_mask": None})
        fraction = core.decode(action)
        instrument = self.spec.instrument
        order = core.order(self.cache, self.portfolio, self.rules(instrument), fraction)
        self.decisions += 1
        if order is not None:
            side, quantity = order
            self.submit(instrument, side, quantity, "market")


def register_policy_strategy() -> None:
    """Does nothing: ``"rl_policy"`` is a built-in of the ``runtime_strategies`` slot, which
    imports :class:`PolicyStrategy` the first time a config names it.  Kept for scripts that
    called it before building a node."""


__all__ = [
    "DecisionCore",
    "PolicyStrategy",
    "RuntimeTradingEnv",
    "TradingSpec",
    "baseline_policies",
    "register_policy_strategy",
]
