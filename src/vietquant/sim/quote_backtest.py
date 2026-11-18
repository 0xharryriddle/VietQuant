"""Bounded historical strategy evaluation on caller-supplied quote tapes.

The calculation is an explicit hypothetical model, not live execution or
independent evidence of data provenance, market liquidity or profitability.
"""

from __future__ import annotations

from decimal import ROUND_HALF_EVEN, Context, Decimal, DecimalException, Inexact, localcontext
from typing import Any

from vietquant.market.profile import FillPriceError, ProfileConstraintError, SimulationError
from vietquant.sim.episode import QuoteTapeEnvironment


def _buy_and_hold(inputs: dict[str, Any]) -> dict[str, Any]:
    """Benchmark the same tape, cash and fees with an initial buy and final mark."""
    environment = QuoteTapeEnvironment(inputs)
    first, _ = environment.reset()
    try:
        fill_price = environment.validate_current_fill("buy")
    except FillPriceError as exc:
        return {"status": "unavailable", "reason": "invalid_fill_price", "detail": str(exc)}
    except ProfileConstraintError as exc:
        return {"status": "unavailable", "reason": "profile_constraint", "detail": str(exc)}
    with localcontext(Context(prec=64, traps=[Inexact])):
        required = Decimal(inputs["quantity"]) * fill_price + Decimal(inputs["fee"])
        slippage_cost = Decimal(inputs["quantity"]) * Decimal(inputs.get("slippage", "0"))
    if required > Decimal(first["cash"]):
        return {"status": "unavailable", "reason": "insufficient_cash_at_initial_quote"}
    action = "buy"
    while True:
        observation, _, terminated, truncated, info = environment.step(action)
        if terminated or truncated:
            break
        action = "hold"
    return {
        "status": "available",
        "initial_fill_at": first["at"],
        "initial_fill_price": str(fill_price),
        "initial_slippage_cost": str(slippage_cost),
        "initial_fee": str(inputs["fee"]),
        "final_cash": observation["cash"],
        "final_position": observation["position"],
        "final_mark": observation["price"],
        "final_equity": info["marked_equity"],
        "economic_pnl": info["economic_pnl"],
        "limitations": [
            "initial quote fill is hypothetical and may precede the strategy's first signal",
            "final position is marked, not sold; an exit fee is not included",
        ],
    }


def moving_average_backtest(scenario: object) -> dict[str, Any]:
    """Evaluate one fixed-size long/flat moving-average strategy, one tick delayed.

    The decision at quote i uses only quotes through i. If the decision changes
    the target, the assumed fill is at quote i+1, provided i+1 is not the final
    mark-only quote. No strategy decisions are made from subsequent quotes. This
    only assumes one quantity, a fixed fee and caller-declared absolute adverse
    slippage at the next quote, with no shorting, matching or settlement.
    """
    fields = {
        "initial_cash",
        "currency",
        "instrument",
        "quantity",
        "fee",
        "quotes",
        "fast_window",
        "slow_window",
    }
    if (
        not isinstance(scenario, dict)
        or not fields <= set(scenario)
        or set(scenario) - fields - {"profile", "slippage"}
    ):
        raise SimulationError("invalid moving-average scenario fields")
    fast, slow = scenario["fast_window"], scenario["slow_window"]
    if type(fast) is not int or type(slow) is not int or not 1 <= fast < slow <= 128:
        raise SimulationError("windows must satisfy 1 <= fast < slow <= 128")
    inputs = {
        key: value for key, value in scenario.items() if key not in {"fast_window", "slow_window"}
    }
    environment = QuoteTapeEnvironment(inputs)
    if len(scenario["quotes"]) < slow + 2:
        raise SimulationError("not enough quotes for a signal, delayed fill and final mark")
    current, _ = environment.reset()
    quantity = Decimal(scenario["quantity"])
    fee = Decimal(scenario["fee"])
    history: list[Decimal] = []
    pending: dict[str, str] | None = None
    steps: list[dict[str, Any]] = []
    peak = Decimal(scenario["initial_cash"])
    max_drawdown = Decimal(0)
    total_fees = Decimal(0)
    total_slippage = Decimal(0)
    try:
        while True:
            price = Decimal(current["price"])
            cash = Decimal(current["cash"])
            position = Decimal(current["position"])
            history.append(price)
            action = "hold"
            refusal = None
            profile_refusal = None
            fill_refusal = None
            if pending is not None:
                if pending["target"] == "long" and position == 0:
                    action = "buy"
                elif pending["target"] == "flat" and position > 0:
                    action = "sell"
            if action != "hold":
                try:
                    fill_price = environment.validate_current_fill(action)
                    with localcontext(Context(prec=64, traps=[Inexact])):
                        notional = quantity * fill_price
                        affordable = (
                            notional + fee <= cash if action == "buy" else cash + notional >= fee
                        )
                    if not affordable:
                        refusal = (
                            "insufficient_cash_at_assumed_fill"
                            if action == "buy"
                            else "insufficient_cash_for_assumed_fee"
                        )
                        action = "hold"
                except FillPriceError as exc:
                    action = "hold"
                    refusal = "invalid_fill_price"
                    fill_refusal = str(exc)
                except ProfileConstraintError as exc:
                    action = "hold"
                    refusal = "profile_constraint"
                    profile_refusal = str(exc)
            generated = None
            if len(history) >= slow:
                with localcontext(Context(prec=64, traps=[Inexact])):
                    fast_sum = sum(history[-fast:], Decimal(0))
                    slow_sum = sum(history[-slow:], Decimal(0))
                    target = "long" if fast_sum * slow > slow_sum * fast else "flat"
                with localcontext(Context(prec=34, rounding=ROUND_HALF_EVEN)):
                    fast_mean = fast_sum / fast
                    slow_mean = slow_sum / slow
                if not fast_mean.is_finite() or not slow_mean.is_finite():
                    raise SimulationError("moving-average calculation is not finite")
                generated = {
                    "decision_at": current["at"],
                    "fast_mean": str(fast_mean),
                    "slow_mean": str(slow_mean),
                    "target": target,
                }
            next_observation, reward, terminated, truncated, info = environment.step(action)
            with localcontext(Context(prec=64, traps=[Inexact])):
                if action != "hold":
                    total_fees += fee
                total_slippage += Decimal(info["slippage_cost"])
                after_fill = Decimal(next_observation["cash"]) + (
                    Decimal(next_observation["position"]) * price
                )
                peak = max(peak, after_fill)
                max_drawdown = max(max_drawdown, peak - after_fill)
                equity = Decimal(info["marked_equity"])
                peak = max(peak, equity)
                max_drawdown = max(max_drawdown, peak - equity)
            steps.append(
                {
                    "at": current["at"],
                    "quote": current["price"],
                    "applied_decision": pending,
                    "action": action,
                    "refusal": refusal,
                    **({"profile_refusal": profile_refusal} if profile_refusal else {}),
                    **({"fill_refusal": fill_refusal} if fill_refusal else {}),
                    "fill_price": info["fill_price"],
                    "slippage_cost": info["slippage_cost"],
                    "generated_decision": generated,
                    "reward": reward,
                    "mark_at": next_observation["at"],
                    "marked_equity": info["marked_equity"],
                }
            )
            if terminated or truncated:
                break
            pending = generated
            current = next_observation
        baseline = _buy_and_hold(inputs)
    except DecimalException:
        raise SimulationError("backtest arithmetic exceeds supported precision") from None
    return {
        "mode": "hypothetical_moving_average_backtest",
        "instrument": scenario["instrument"],
        "currency": scenario["currency"],
        "config": {
            "fast_window": fast,
            "slow_window": slow,
            "quantity": str(quantity),
            "fee_per_fill": str(fee),
            "absolute_adverse_slippage": str(scenario.get("slippage", "0")),
            "decision_to_fill_ticks": 1,
            "mean_precision": 34,
            "signal_comparison": "exact_sum_cross_multiplication",
        },
        "initial_cash": str(scenario["initial_cash"]),
        "final_cash": next_observation["cash"],
        "final_position": next_observation["position"],
        "final_mark": next_observation["price"],
        "final_equity": info["marked_equity"],
        "economic_pnl": info["economic_pnl"],
        "total_fees": str(total_fees),
        "total_slippage_cost": str(total_slippage),
        "max_drawdown_absolute": str(max_drawdown),
        "last_unexecuted_decision": generated,
        "baseline_buy_and_hold": baseline,
        "steps": steps,
        "warnings": [
            "prices, timestamps, source rights and correctness are caller assertions",
            "fills use the next supplied tape quote with slippage; omitted quotes are ignored",
            "assumed fills are not evidence of liquidity or executable prices",
            "signal uses exact sums; displayed 34-digit means can round to the same value",
            "slippage is caller-declared absolute adverse per unit; it is not an observed spread",
            "slippage cost is already included in fill prices and must not be subtracted again",
            "no spread, market impact, financing, taxes, settlement or corporate actions",
            "the final quote marks equity only; the last signal cannot be executed",
            "all input quotes are validated up front; a bad future row rejects the run",
            "no train/test separation or parameter selection correction is performed",
            "profile constraints, when supplied, apply to assumed fills only, not marks",
            *environment.profile_warnings(),
        ],
        **({"profile": environment.profile_info()} if environment.profile_info() else {}),
    }


def select_backtest(request: object) -> dict[str, Any]:
    """Select moving-average windows on a training tape, then evaluate one holdout.

    Each run starts with the same cash and no position. The supplied quote tape is
    split chronologically; neither gap nor test prices are used for selection.
    This models neither warm-started positions nor statistical independence.
    """
    required = {"scenario", "candidates", "test_size"}
    if (
        not isinstance(request, dict)
        or not required <= set(request)
        or set(request) - required - {"gap"}
    ):
        raise SimulationError("invalid backtest selection request")
    scenario, candidates = request["scenario"], request["candidates"]
    if not isinstance(scenario, dict):
        raise SimulationError("selection scenario must be an object")
    if not isinstance(candidates, list) or not 1 <= len(candidates) <= 32:
        raise SimulationError("candidates must contain between 1 and 32 window pairs")
    test_size, gap = request["test_size"], request.get("gap", 0)
    if type(test_size) is not int or test_size < 1 or type(gap) is not int or gap < 0:
        raise SimulationError("test_size must be positive and gap must be nonnegative")

    # Validate the complete tape, including the gap and final holdout, before
    # producing any result. Candidate windows override the template windows.
    inputs = {
        key: value for key, value in scenario.items() if key not in {"fast_window", "slow_window"}
    }
    QuoteTapeEnvironment(inputs)
    quotes = inputs["quotes"]
    train_end = len(quotes) - gap - test_size
    if train_end < 1:
        raise SimulationError("selection split leaves no training tape")
    train_quotes, test_quotes = quotes[:train_end], quotes[train_end + gap :]
    seen: set[tuple[int, int]] = set()
    for candidate in candidates:
        if not isinstance(candidate, dict) or set(candidate) != {"fast_window", "slow_window"}:
            raise SimulationError("each candidate must contain fast_window and slow_window")
        fast, slow = candidate["fast_window"], candidate["slow_window"]
        if type(fast) is not int or type(slow) is not int or not 1 <= fast < slow <= 128:
            raise SimulationError("windows must satisfy 1 <= fast < slow <= 128")
        if (fast, slow) in seen:
            raise SimulationError("duplicate window candidate")
        seen.add((fast, slow))
        if min(len(train_quotes), len(test_quotes)) < slow + 2:
            raise SimulationError("train and test tapes must support every candidate window")

    work = len(candidates) * (len(train_quotes) - 1) ** 2 + (len(test_quotes) - 1) ** 2
    if work > 1_000_000:
        raise SimulationError("selection replay work limit exceeded")
    profile = inputs.get("profile")
    sessions = profile.get("sessions") if isinstance(profile, dict) else None
    if isinstance(sessions, list):
        profile_work = (
            len(candidates) * (2 * (len(train_quotes) - 1) + 4) + (2 * (len(test_quotes) - 1) + 4)
        ) * len(sessions)
        if profile_work > 1_000_000:
            raise SimulationError("selection profile replay work limit exceeded")

    trials = []
    best_index = 0
    best_score: Decimal | None = None
    for index, candidate in enumerate(candidates):
        run = moving_average_backtest({**inputs, **candidate, "quotes": train_quotes})
        score = Decimal(run["economic_pnl"])
        trials.append(
            {
                "candidate": index,
                "windows": dict(candidate),
                "training_economic_pnl": run["economic_pnl"],
                "training_max_drawdown_absolute": run["max_drawdown_absolute"],
                "training_fill_count": sum(step["action"] != "hold" for step in run["steps"]),
                "training_refusal_count": sum(step["refusal"] is not None for step in run["steps"]),
            }
        )
        if best_score is None or score > best_score:
            best_index, best_score = index, score
    test_report = moving_average_backtest(
        {**inputs, **candidates[best_index], "quotes": test_quotes}
    )
    return {
        "mode": "hypothetical_train_selected_backtest",
        "selection": {
            "metric": "training_economic_pnl",
            "tie_break": "first_candidate",
            "selected_candidate": best_index,
            "selected_windows": dict(candidates[best_index]),
            "trials": trials,
        },
        "split": {
            "train_quotes": len(train_quotes),
            "gap_quotes": gap,
            "test_quotes": len(test_quotes),
            "train_first_at": train_quotes[0]["at"],
            "train_final_mark_at": train_quotes[-1]["at"],
            "test_first_at": test_quotes[0]["at"],
            "test_final_mark_at": test_quotes[-1]["at"],
        },
        "test": test_report,
        "warnings": [
            "candidate windows override any template fast_window and slow_window",
            "selection uses only training economic P&L; ties keep the first candidate",
            "training and test start from independent flat positions and the same initial cash",
            "the full input, including future and gap quotes, is validated before selection",
            "a gap and chronological split do not prove independence or prevent selection bias",
            "repeatedly inspecting the test invalidates its role as a final holdout",
            "results are hypothetical and do not establish liquidity or profitability",
        ],
    }


def walk_forward_backtest(request: object) -> dict[str, Any]:
    """Re-select windows on rolling training tapes and evaluate disjoint test tapes.

    Reserve a separate trailing holdout, never used to choose fold parameters.
    Runs restart flat, and later training windows may contain earlier test rows.
    """
    required = {"scenario", "candidates", "train_size", "test_size", "holdout_size"}
    optional = {"gap", "step_size"}
    if (
        not isinstance(request, dict)
        or not required <= set(request)
        or set(request) - required - optional
    ):
        raise SimulationError("invalid walk-forward request")
    scenario, candidates = request["scenario"], request["candidates"]
    if (
        not isinstance(scenario, dict)
        or not isinstance(candidates, list)
        or not 1 <= len(candidates) <= 32
    ):
        raise SimulationError("walk-forward requires a scenario and 1 to 32 candidates")
    train_size, test_size, holdout_size = (
        request["train_size"],
        request["test_size"],
        request["holdout_size"],
    )
    gap, step = request.get("gap", 0), request.get("step_size", test_size)
    if any(type(n) is not int for n in (train_size, test_size, holdout_size, gap, step)):
        raise SimulationError("walk-forward sizes must be integers")
    if min(train_size, test_size, holdout_size) < 1 or gap < 0 or step < test_size:
        raise SimulationError("walk-forward sizes invalid or test windows overlap")
    inputs = {
        key: value for key, value in scenario.items() if key not in {"fast_window", "slow_window"}
    }
    QuoteTapeEnvironment(inputs)
    quotes = inputs["quotes"]
    holdout_start = len(quotes) - holdout_size
    fold_length = train_size + gap + test_size
    starts = range(0, holdout_start - fold_length + 1, step)
    if not starts or holdout_start < train_size + gap:
        raise SimulationError("not enough quotes for a fold and separate holdout")
    for candidate in candidates:
        if not isinstance(candidate, dict) or set(candidate) != {"fast_window", "slow_window"}:
            raise SimulationError("each candidate must contain fast_window and slow_window")
        fast, slow = candidate["fast_window"], candidate["slow_window"]
        if type(fast) is not int or type(slow) is not int or not 1 <= fast < slow <= 128:
            raise SimulationError("windows must satisfy 1 <= fast < slow <= 128")
        if min(train_size, test_size, holdout_size) < slow + 2:
            raise SimulationError("each tape must support every candidate window")
    if len({(item["fast_window"], item["slow_window"]) for item in candidates}) != len(candidates):
        raise SimulationError("duplicate window candidate")
    work = (len(starts) + 1) * len(candidates) * (train_size - 1) ** 2
    work += len(starts) * (test_size - 1) ** 2 + (holdout_size - 1) ** 2
    if work > 1_000_000:
        raise SimulationError("walk-forward replay work limit exceeded")
    profile = inputs.get("profile")
    sessions = profile.get("sessions") if isinstance(profile, dict) else None
    if isinstance(sessions, list):
        profile_work = (
            (len(starts) + 1) * len(candidates) * (2 * (train_size - 1) + 4)
            + len(starts) * (2 * (test_size - 1) + 4)
            + 2 * (holdout_size - 1)
            + 4
        ) * len(sessions)
        if profile_work > 1_000_000:
            raise SimulationError("walk-forward profile replay work limit exceeded")

    def evaluate(tape: list[dict[str, Any]], size: int) -> dict[str, Any]:
        return select_backtest(
            {
                "scenario": {**inputs, "quotes": tape},
                "candidates": candidates,
                "gap": gap,
                "test_size": size,
            }
        )

    final_train_start = holdout_start - gap - train_size
    folds = [evaluate(quotes[start : start + fold_length], test_size) for start in starts]
    holdout = evaluate(quotes[final_train_start:], holdout_size)
    return {
        "mode": "hypothetical_walk_forward_backtest",
        "config": {
            "train_size": train_size,
            "test_size": test_size,
            "gap": gap,
            "step_size": step,
            "holdout_size": holdout_size,
        },
        "folds": folds,
        "final_holdout": holdout,
        "warnings": [
            "each run starts flat with the same initial cash; fold results are not compounded",
            "later training windows and final training may include earlier test observations",
            "all inputs, including gap and holdout prices, are validated before evaluation",
            "the caller can change this request or inspect the holdout repeatedly",
            "time gaps do not purge labels, prove independence or correct multiple testing",
            "results are hypothetical and do not establish liquidity or profitability",
        ],
    }


def cost_sensitivity(request: object) -> dict[str, Any]:
    """Compare explicit fee/slippage assumptions on the same hypothetical tape.

    Each case overrides both costs in the supplied scenario. The first case is
    the reference, not necessarily the cheapest. No model selection or
    statistical significance is inferred from these deterministic reruns.
    """
    if not isinstance(request, dict) or set(request) != {"scenario", "costs"}:
        raise SimulationError("sensitivity request must contain scenario and costs")
    scenario, costs = request["scenario"], request["costs"]
    if not isinstance(scenario, dict):
        raise SimulationError("sensitivity scenario must be an object")
    quotes = scenario.get("quotes")
    if not isinstance(quotes, list) or not 2 <= len(quotes) <= 256:
        raise SimulationError("quotes must contain between 2 and 256 entries")
    if not isinstance(costs, list) or not 1 <= len(costs) <= 16:
        raise SimulationError("costs must contain between 1 and 16 cases")
    if len(costs) * (len(quotes) - 1) ** 2 > 1_000_000:
        raise SimulationError("sensitivity replay work limit exceeded")
    profile = scenario.get("profile")
    sessions = profile.get("sessions") if isinstance(profile, dict) else None
    if isinstance(sessions, list):
        profile_work = len(costs) * (2 * (len(quotes) - 1) + 4) * len(sessions)
        if profile_work > 1_000_000:
            raise SimulationError("sensitivity profile replay work limit exceeded")
    seen: set[tuple[Decimal, Decimal]] = set()
    results = []
    reference: Decimal | None = None
    first_report: dict[str, Any] | None = None
    try:
        with localcontext(Context(prec=64, traps=[Inexact])):
            for index, cost in enumerate(costs):
                if not isinstance(cost, dict) or set(cost) != {"fee", "slippage"}:
                    raise SimulationError("each cost case must contain fee and slippage")
                run = moving_average_backtest({**scenario, **cost})
                if first_report is None:
                    first_report = run
                identity = (Decimal(cost["fee"]), Decimal(cost["slippage"]))
                if identity in seen:
                    raise SimulationError("duplicate numerical cost case")
                seen.add(identity)
                pnl = Decimal(run["economic_pnl"])
                if reference is None:
                    reference = pnl
                results.append(
                    {
                        "case": index,
                        "fee_per_fill": cost["fee"],
                        "absolute_adverse_slippage": cost["slippage"],
                        "economic_pnl": run["economic_pnl"],
                        "pnl_change_from_first": str(pnl - reference),
                        "final_equity": run["final_equity"],
                        "final_position": run["final_position"],
                        "max_drawdown_absolute": run["max_drawdown_absolute"],
                        "total_fees": run["total_fees"],
                        "total_slippage_cost": run["total_slippage_cost"],
                        "fill_count": sum(step["action"] != "hold" for step in run["steps"]),
                        "refusal_count": sum(step["refusal"] is not None for step in run["steps"]),
                        "baseline_buy_and_hold": run["baseline_buy_and_hold"],
                    }
                )
    except DecimalException:
        raise SimulationError("sensitivity arithmetic exceeds exact precision") from None
    assert first_report is not None
    return {
        "mode": "hypothetical_cost_sensitivity",
        "comparison": "fee_and_absolute_adverse_slippage",
        "instrument": scenario["instrument"],
        "currency": scenario["currency"],
        "initial_cash": first_report["initial_cash"],
        "first_quote_at": first_report["steps"][0]["at"],
        "final_mark_at": first_report["steps"][-1]["mark_at"],
        "strategy": {
            "fast_window": first_report["config"]["fast_window"],
            "slow_window": first_report["config"]["slow_window"],
            "quantity": first_report["config"]["quantity"],
            "decision_to_fill_ticks": first_report["config"]["decision_to_fill_ticks"],
        },
        **({"profile": first_report["profile"]} if "profile" in first_report else {}),
        "reference_case": 0,
        "cases": results,
        "warnings": [
            "each case overrides the scenario fee and slippage on the same caller-supplied tape",
            "fill prices and costs are assumptions; results are not liquidity or alpha evidence",
            "cost changes can change fills; differences are not causal attribution",
            "buy-and-hold enters at the first quote; the strategy starts later",
            "same-tape cases are not independent trials or correction for model selection",
            "spread, taxes, funding, market impact, financing and settlement are not modeled",
            *(
                warning
                for warning in first_report["warnings"]
                if "profile" in warning or "increment not checked" in warning
            ),
        ],
    }
