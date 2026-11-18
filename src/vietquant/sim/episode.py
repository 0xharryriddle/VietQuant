"""Offline quote-tape episodes using explicitly hypothetical fills.

No network, real broker, live execution or venue behavior is implied.
"""

from __future__ import annotations

from datetime import datetime
from decimal import Context, Decimal, DecimalException, Inexact, localcontext
from typing import Any

from vietquant.market.profile import (
    FillPriceError,
    MarketProfile,
    ProfileConstraintError,
    SimulationError,
    _decimal,
    _fields,
    _instant,
    _text,
)
from vietquant.sim.ledger import simulate_scenario


class QuoteTapeEnvironment:
    """Small offline episodic environment over explicitly hypothetical quotes.

    Each action buys/sells a fixed quantity at the current supplied quote adjusted
    by caller-declared adverse absolute slippage, or holds.
    The next quote marks the position; reward is the change in marked equity,
    including the fixed fee exactly once. This is not a Gymnasium adapter, and
    caller-provided quotes/fills do not prove executable market liquidity. A
    supplied profile constrains assumed fills, not observation or marking.
    """

    def __init__(self, config: object) -> None:
        data = _fields(
            config,
            {"initial_cash", "currency", "instrument", "quantity", "fee", "quotes"},
            optional=frozenset({"max_steps", "profile", "slippage"}),
        )
        self._cash_initial = _decimal(data["initial_cash"], "initial_cash")
        self._currency = _text(data["currency"], "currency")
        self._instrument = _text(data["instrument"], "instrument")
        self._quantity = _decimal(data["quantity"], "quantity", positive=True)
        self._fee = _decimal(data["fee"], "fee")
        self._slippage = _decimal(data.get("slippage", "0"), "slippage")
        self._profile = MarketProfile.from_dict(data["profile"]) if "profile" in data else None
        quotes = data["quotes"]
        if not isinstance(quotes, list) or not 2 <= len(quotes) <= 256:
            raise SimulationError("quotes must contain between 2 and 256 entries")
        if self._profile is not None and self._profile.sessions is not None:
            profile_work = (2 * (len(quotes) - 1) + 1) * len(self._profile.sessions)
            if profile_work > 1_000_000:
                raise SimulationError("episode profile replay work limit exceeded")
        self._quotes: list[dict[str, Any]] = []
        last_at: datetime | None = None
        for row in quotes:
            quote = _fields(row, {"at", "effective_at", "available_at", "ingested_at", "price"})
            at = _instant(quote["at"], "quote at")
            if last_at is not None and at <= last_at:
                raise SimulationError("quotes must have strictly increasing timestamps")
            clocks = {
                field: _instant(quote[field], field)
                for field in ("effective_at", "available_at", "ingested_at")
            }
            if any(clock > at for clock in clocks.values()):
                raise SimulationError("quote contains information unavailable at its timestamp")
            self._quotes.append(
                {"at": at, **clocks, "price": _decimal(quote["price"], "price", positive=True)}
            )
            last_at = at
        if "max_steps" in data:
            max_steps = data["max_steps"]
            if type(max_steps) is not int or max_steps < 1:
                raise SimulationError("max_steps must be a positive integer")
            self._max_steps: int | None = max_steps
        else:
            self._max_steps = None
        self.reset()

    def _observation(self) -> dict[str, str]:
        quote = self._quotes[self._index]
        return {
            "at": quote["at"].isoformat(),
            "price": str(quote["price"]),
            "cash": str(self._cash),
            "position": str(self._position),
        }

    def reset(self) -> tuple[dict[str, str], dict[str, str]]:
        """Reset to the first quote without exposing future quote values."""
        self._index = 0
        self._cash = self._cash_initial
        self._position = Decimal(0)
        self._events: list[dict[str, Any]] = []
        self._done = False
        return self._observation(), {"mode": "hypothetical_quotes"}

    def action_mask(self) -> tuple[bool, bool, bool]:
        """Return valid hold/buy/sell actions based only on the current state."""
        return True, self.action_status("buy")[0], self.action_status("sell")[0]

    def action_status(self, action: str) -> tuple[bool, str | None]:
        """Assess one hypothetical action without mutating state or rounding arithmetic."""
        if action not in {"buy", "sell"}:
            raise SimulationError("action status requires buy or sell")
        try:
            price = self.validate_current_fill(action)
        except FillPriceError:
            return False, "invalid_fill_price"
        except ProfileConstraintError:
            return False, "profile_constraint"
        if action == "sell" and self._position < self._quantity:
            return False, "invalid_or_unaffordable_action"
        try:
            with localcontext(Context(prec=64, traps=[Inexact])):
                notional = self._quantity * price
                allowed = (
                    self._cash >= notional + self._fee
                    if action == "buy"
                    else self._cash + notional >= self._fee
                )
        except DecimalException:
            return False, "arithmetic_exceeds_supported_precision"
        return (True, None) if allowed else (False, "invalid_or_unaffordable_action")

    def _snapshot_state(self) -> tuple[int, Decimal, Decimal, list[dict[str, Any]], bool]:
        """Capture core state for an adapter operation that may still fail."""
        return self._index, self._cash, self._position, self._events, self._done

    def _restore_state(
        self, snapshot: tuple[int, Decimal, Decimal, list[dict[str, Any]], bool]
    ) -> None:
        self._index, self._cash, self._position, self._events, self._done = snapshot

    def validate_current_fill(self, action: str) -> Decimal:
        """Return the adverse assumed fill price, refusing invalid price/profile."""
        if not isinstance(action, str) or action not in {"buy", "sell"}:
            raise SimulationError("fill action must be buy or sell")
        quote = self._quotes[self._index]
        try:
            with localcontext(Context(prec=64, traps=[Inexact])):
                if not self._slippage:
                    price = quote["price"]
                else:
                    price = (
                        quote["price"] + self._slippage
                        if action == "buy"
                        else quote["price"] - self._slippage
                    )
                    try:
                        price = _decimal(str(price), "assumed fill price", positive=True)
                    except SimulationError:
                        # Remove representation-only trailing zeros under the exact context.
                        price = _decimal(
                            str(price.normalize()), "assumed fill price", positive=True
                        )
        except (DecimalException, SimulationError):
            raise FillPriceError("slippage yields an unsupported assumed fill price") from None
        if self._profile is not None:
            try:
                self._profile.require_fill(quote["at"], self._quantity, price)
            except SimulationError as exc:
                raise ProfileConstraintError(str(exc)) from exc
        return price

    def profile_info(self) -> dict[str, Any] | None:
        """Return a detached normalized profile, or None when none was declared."""
        return self._profile.to_dict() if self._profile is not None else None

    def profile_warnings(self) -> list[str]:
        """Describe unavailable fill constraints without inferring venue rules."""
        profile = self._profile
        warnings = []
        if profile is None:
            warnings.append("no profile supplied; session and coverage not checked")
        else:
            warnings.append(
                "profile sessions are caller-declared and not verified against a real venue"
            )
        if profile is None or profile.lot_size is None:
            warnings.append("quantity increment not checked: no lot_size declared")
        if profile is None or profile.tick_size is None:
            warnings.append("fill price increment not checked: no tick_size declared")
        return warnings

    def step(self, action: str) -> tuple[dict[str, str], str, bool, bool, dict[str, str]]:
        """Apply one action, returning observation, Decimal reward and stop flags."""
        if self._done:
            raise SimulationError("episode is finished; reset before stepping")
        if not isinstance(action, str) or action not in ("hold", "buy", "sell"):
            raise SimulationError("action must be hold, buy, or sell")
        quote = self._quotes[self._index]
        next_quote = self._quotes[self._index + 1]
        proposed = list(self._events)
        fill_price = None
        if action != "hold":
            fill_price = self.validate_current_fill(action)
            identity = str(self._index)
            stamp = quote["at"].isoformat()
            proposed.extend(
                [
                    {
                        "id": f"submit-{identity}",
                        "type": "submit",
                        "at": stamp,
                        "sequence": 0,
                        "order_id": identity,
                        "side": action,
                        "quantity": str(self._quantity),
                    },
                    {
                        "id": f"fill-{identity}",
                        "type": "fill",
                        "at": stamp,
                        "sequence": 1,
                        "order_id": identity,
                        "quantity": str(self._quantity),
                        "price": str(fill_price),
                        "fee": str(self._fee),
                        **{
                            field: quote[field].isoformat()
                            for field in ("effective_at", "available_at", "ingested_at")
                        },
                    },
                ]
            )
            scenario = {
                "initial_cash": str(self._cash_initial),
                "currency": self._currency,
                "instrument": self._instrument,
                "events": proposed,
            }
            if self._profile is not None:
                scenario["profile"] = self._profile.to_dict()
            result = simulate_scenario(scenario)
            cash, position = Decimal(result["cash"]), Decimal(result["position"])
        else:
            cash, position = self._cash, self._position
        try:
            with localcontext(Context(prec=64, traps=[Inexact])):
                before = self._cash + self._position * quote["price"]
                after = cash + position * next_quote["price"]
                reward = after - before
                pnl = after - self._cash_initial
                slippage_cost = (
                    self._quantity * self._slippage if fill_price is not None else Decimal(0)
                )
        except DecimalException:
            raise SimulationError("episode arithmetic exceeds exact precision") from None
        next_index = self._index + 1
        terminated = next_index == len(self._quotes) - 1
        truncated = self._max_steps is not None and next_index >= self._max_steps
        info = {
            "marked_equity": str(after),
            "economic_pnl": str(pnl),
            "base_reward": str(reward),
            "shaping": "0",
            "fill_price": str(fill_price) if fill_price is not None else None,
            "slippage_cost": str(slippage_cost),
        }
        observation = {
            "at": next_quote["at"].isoformat(),
            "price": str(next_quote["price"]),
            "cash": str(cash),
            "position": str(position),
        }
        output = observation, str(reward), terminated, truncated, info
        self._events = proposed
        self._cash, self._position = cash, position
        self._index = next_index
        self._done = terminated or truncated
        return output


def replay_policy_tape(scenario: object) -> dict[str, Any]:
    """Run a caller-supplied fixed action sequence through QuoteTapeEnvironment."""
    data = _fields(
        scenario,
        {"initial_cash", "currency", "instrument", "quantity", "fee", "quotes", "actions"},
        optional=frozenset({"max_steps", "profile", "slippage"}),
    )
    actions = data["actions"]
    if not isinstance(actions, list) or not actions or len(actions) > 255:
        raise SimulationError("actions must contain between 1 and 255 entries")
    env = QuoteTapeEnvironment({key: value for key, value in data.items() if key != "actions"})
    first, _ = env.reset()
    trace = []
    for action in actions:
        observation, reward, terminated, truncated, info = env.step(action)
        trace.append(
            {
                "action": action,
                "observation": observation,
                "reward": reward,
                "terminated": terminated,
                "truncated": truncated,
                "info": info,
            }
        )
    if not (terminated or truncated):
        raise SimulationError("actions must reach termination or truncation")
    report = {
        "mode": "hypothetical_quote_episode",
        "initial_observation": first,
        "absolute_adverse_slippage": data.get("slippage", "0"),
        "steps": trace,
        "warnings": [
            "quotes and immediate fills are assumptions, not market or liquidity evidence",
            "no spread, market impact, corporate actions, settlement or live execution",
            "all quotes are validated up front; invalid future rows reject the episode",
            "not a Gymnasium adapter, training algorithm, performance claim or investment advice",
            "absolute adverse slippage is caller-declared, not observed execution or spread",
            "slippage cost is already included in fill prices and must not be subtracted again",
            "profile constraints, when supplied, apply to fills only; marks are not checked",
            *env.profile_warnings(),
        ],
    }
    profile = env.profile_info()
    if profile is not None:
        report["profile"] = profile
    return report
