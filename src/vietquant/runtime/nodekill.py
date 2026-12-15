"""Kill switch, supervision, dead man's switch and reconciliation of a
:class:`~vietquant.runtime.node.TradingNode` with broker venues (see ``docs/live-crypto.md``).
"""

from __future__ import annotations

import asyncio
import time
from decimal import Decimal
from typing import Any

from vietquant import diagnostics as diag
from vietquant.runtime.events import (
    AccountEvent,
    OrderEvent,
    OrderState,
    PositionEvent,
)
from vietquant.runtime.kernel import COMPONENT
from vietquant.runtime.killswitch import (
    Code,
    KillState,
    KillStateError,
    read_request,
    read_state,
    write_state,
)
from vietquant.runtime.killswitch import reset as reset_killswitch_files
from vietquant.runtime.nodebuild import _BrokerSlot
from vietquant.runtime.nodeconfig import NodeConfigError
from vietquant.runtime.reconcile import (
    Outcome,
)

_STOP = object()
_DEAD_MAN_DEFAULT_S = 60.0
_DEAD_MAN_MIN_S = 10.0  # Hyperliquid needs 5 s of lead, Binance checks its countdown coarsely
_DEAD_MAN_BEATS = 3.0  # re-arms per countdown: two heartbeats may fail before it fires
_DEAD_MAN_MODES = ("live", "testnet")


class NodeKill:
    """Kill, supervise, dead man and reconcile methods of
    :class:`~vietquant.runtime.node.TradingNode`."""

    def _parse_dead_man(self, value: Any, venue_type: str) -> float | None:
        """``run.dead_man_s``: seconds after which the exchange cancels this node's resting
        orders unless the node keeps re-arming it.  Default 60 for a broker venue in modes
        ``live`` and ``testnet``, off elsewhere; ``0`` turns it off."""
        if value is None:
            return (
                _DEAD_MAN_DEFAULT_S
                if venue_type == "broker" and self.mode in _DEAD_MAN_MODES
                else None
            )
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise NodeConfigError("run.dead_man_s must be a number of seconds (0 turns it off)")
        if value == 0:
            return None
        if value < _DEAD_MAN_MIN_S:
            raise NodeConfigError(f"run.dead_man_s must be 0 or at least {_DEAD_MAN_MIN_S:g}")
        if venue_type != "broker":
            raise NodeConfigError("run.dead_man_s needs venue.type 'broker'")
        return float(value)

    def _broker_failed(self, message: str) -> None:
        self.runtime.kill_switch(message, Code.BROKER_FAILED)
        self.request_stop()

    def request_stop(self) -> None:
        """Ask ``run_live`` to shut down gracefully (event-loop thread only).  A request made
        while ``run_live`` is still starting (connecting its venue, before it reads events) is
        kept and honoured as soon as it does."""
        if self._queue is not None:
            self._queue.put_nowait(_STOP)
        else:
            self._stop_early = True

    # -- kill switch: operator interface ----------------------------------------------

    def kill(self, reason: str = "manual") -> None:
        """Arm the kill switch now (the API call): no strategy can send, every broker's
        ``cancel_all`` runs, positions are flattened if ``killswitch.flatten`` is on and the
        state file is written.  Safe to call from any thread."""
        loop = self._loop
        if loop is not None and loop.is_running():
            try:
                current: asyncio.AbstractEventLoop | None = asyncio.get_running_loop()
            except RuntimeError:
                current = None
            if current is not loop:
                loop.call_soon_threadsafe(self.runtime.kill_switch, reason, Code.MANUAL)
                return
        self.runtime.kill_switch(reason, Code.MANUAL)

    def reset_kill_switch(self) -> bool:
        """The explicit re-arm, a human decision: strategies may send again, the trigger file
        is removed and the state file records ``armed: false``.  Returns whether the switch was
        armed (in memory or on disk)."""
        rt = self.runtime
        was = rt.risk.killed
        rt.rearm()
        previous = reset_killswitch_files(self._state_path, self._trigger_path, rt.clock.now_ns)
        if was or previous is not None:
            rt.log("warning", "kill switch reset by the operator", "killswitch", {})
        return was or previous is not None

    def _check_kill_state(self) -> None:
        """Refuse to start while the state file says the switch is armed, or a kill request is
        waiting: re-arming is a decision, never a side effect of a restart."""
        reset_hint = "reset it with: vietquant live kill CONFIG --reset"
        if self._state_path is not None:
            try:
                state = read_state(self._state_path)
            except KillStateError as exc:
                raise NodeConfigError(
                    f"kill-switch state file {self._state_path} cannot be read ({exc}); check "
                    "the account, then delete it"
                ) from None
            if state is not None and state.armed:
                raise NodeConfigError(
                    f"kill switch is armed ({state.code}: {state.reason}; {self._state_path}); "
                    f"check the account, then {reset_hint}"
                )
        if self._trigger_path is not None and self._trigger_path.exists():
            raise NodeConfigError(f"kill request file {self._trigger_path} exists; {reset_hint}")

    def _on_kill(self, reason: str, code: str) -> None:
        """What a trip does besides blocking orders: write the state file, cancel at every
        broker (tasks start within this event-loop turn), flatten when configured."""
        rt = self.runtime
        if self._state_path is not None:
            state = KillState(True, code, reason, rt.clock.now_ns, {"mode": self.mode})
            try:
                write_state(self._state_path, state)
            except OSError as exc:
                rt.log(
                    "error",
                    f"cannot write the kill-switch state file {self._state_path}: "
                    f"{exc.strerror or type(exc).__name__}",
                    "killswitch",
                )
        tasks = self._cancel_everywhere()
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            if self._kill_cfg.flatten:
                rt.flatten()
            return
        if self._kill_cfg.flatten or any(s.venue.in_flight for s in self._slots):
            self._spawn(self._after_kill(tasks))

    def _on_sigusr1(self) -> None:
        self.runtime.kill_switch("SIGUSR1 received", Code.SIGNAL)

    def _spawn(self, coro: Any) -> asyncio.Task[Any]:
        task = asyncio.get_running_loop().create_task(self._guarded(coro))
        self._background.add(task)
        task.add_done_callback(self._background.discard)
        return task

    async def _guarded(self, coro: Any) -> Any:
        try:
            return await coro
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self.runtime.log(
                "error", f"background task failed: {type(exc).__name__}: {exc}", "node"
            )
            diag.record_error(COMPONENT, "background", exc)
            return None

    def _cancel_everywhere(self) -> list[asyncio.Task[Any]]:
        """``cancel_all`` on every broker that has it (one task each, started now and run
        concurrently), per-order cancels through the venue for the rest."""
        rt = self.runtime
        bound = [s for s in self._slots if s.venue.bound_broker is not None]
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            bound = []  # no event loop to run the broker calls on
        if not bound:
            rt.cancel_all()
            return []
        tasks: list[asyncio.Task[Any]] = []
        covered: list[_BrokerSlot] = []
        for slot in bound:
            if callable(getattr(slot.venue.bound_broker, "cancel_all", None)):
                tasks.append(self._spawn(self._broker_cancel_all(slot)))
                covered.append(slot)
        self.runtime.cancel_orders(lambda o: not any(s.serves(o.instrument) for s in covered))
        return tasks

    async def _broker_cancel_all(self, slot: _BrokerSlot) -> None:
        rt = self.runtime
        broker = slot.venue.bound_broker
        assert broker is not None
        started = time.perf_counter_ns()
        try:
            # no wait_for: it would run cancel_all in a second task, one loop turn later
            async with asyncio.timeout(self._kill_cfg.cancel_timeout_s):
                await broker.cancel_all()  # type: ignore[attr-defined]
        except Exception as exc:
            diag.record_error(COMPONENT, "cancel_all", exc)
            rt.log(
                "error",
                f"cancel_all at {slot.provider} failed: {type(exc).__name__}: {exc}",
                "killswitch",
                {"provider": slot.provider},
            )
            rt.cancel_orders(lambda o: slot.serves(o.instrument))
        else:
            diag.observe(COMPONENT, f"cancel_all:{slot.provider}", time.perf_counter_ns() - started)

    async def _after_kill(self, first: list[asyncio.Task[Any]]) -> None:
        """After the first ``cancel_all`` pass: wait (bounded) for the submits that were already
        inside a broker, which may have rested an order the first pass could not see, cancel
        again, and only then flatten when configured."""
        cfg = self._kill_cfg
        if first:
            await asyncio.gather(*first, return_exceptions=True)
        bound = [s for s in self._slots if s.venue.bound_broker is not None]
        settled = sum(await asyncio.gather(*(s.venue.settle(cfg.cancel_timeout_s) for s in bound)))
        if settled:
            self.runtime.log(
                "warning",
                f"kill switch: {settled} submit(s) were in flight; cancelling again",
                "killswitch",
            )
            await asyncio.gather(*self._cancel_everywhere(), return_exceptions=True)
        if cfg.flatten:
            await self._flatten()

    async def _flatten(self) -> None:
        """Reduce-only IOC market orders against every position, one piece at a time (a
        position bigger than one order's cap is cut, see :meth:`Runtime.flatten_plan`), after
        the cancels finished so no resting order can add to it.  The venue's own position figures
        are used when the broker answers, else the ledger's.  A rejected piece stops that
        instrument and is logged."""
        rt = self.runtime
        ledger = {p.instrument: p.quantity for p in rt.accounting.positions()}
        slots = [s for s in self._slots if s.venue.bound_broker is not None]
        held: dict[str, Decimal] = {} if slots else ledger
        caps: dict[str, Decimal] = {}
        for slot in slots:
            cap = getattr(slot.venue.bound_broker, "max_order_notional", None)
            try:
                reported = await asyncio.wait_for(
                    slot.venue.broker.positions(), self._kill_cfg.cancel_timeout_s
                )
            except Exception as exc:
                rt.log(
                    "error",
                    f"flatten: positions of {slot.provider} unavailable "
                    f"({type(exc).__name__}: {exc}); using the ledger",
                    "killswitch",
                )
                found = {i: q for i, q in ledger.items() if slot.serves(i)}
            else:
                found = {p.instrument: p.quantity for p in reported}
            held.update(found)
            if cap is not None:
                caps.update(dict.fromkeys(found, Decimal(str(cap))))
        sent: list[str] = []
        stopped: set[str] = set()
        for instrument, side, quantity in rt.flatten_plan(held, caps):
            if instrument in stopped:
                continue
            cid = rt.flatten_order(instrument, side, quantity)
            sent.append(cid)
            if not await self._wait_closed(cid, self._kill_cfg.cancel_timeout_s):
                stopped.add(instrument)
                order = rt.oms.get(cid)
                why = order.reason or f"no answer in {self._kill_cfg.cancel_timeout_s:g} s"
                rt.log(
                    "error",
                    f"flatten of {instrument} stopped at {quantity}: {why}",
                    "killswitch",
                    {"instrument": instrument, "client_order_id": cid},
                )
        rt.log(
            "warning",
            f"kill switch flatten: {len(sent)} reduce-only IOC orders sent",
            "killswitch",
            {"orders": ",".join(sent)},
        )

    async def _wait_closed(
        self,
        client_order_id: str,
        timeout: float,  # noqa: ASYNC109 - the deadline is part of the call contract
    ) -> bool:
        """Wait until the order is finished; false if it was rejected or did not finish."""
        order = self.runtime.oms.get(client_order_id)
        deadline = time.monotonic() + timeout
        while order.is_open:
            if time.monotonic() > deadline:
                return False
            await asyncio.sleep(0.005)
        return order.state is not OrderState.REJECTED

    # -- supervision: trigger file, monitors, reconciliation ----------------------------

    async def _supervise(self) -> None:
        rt = self.runtime
        wake = self._wake
        assert wake is not None
        if rt.reconciler is not None:
            rt.reconciler.start(rt.clock.now_ns)
        poll = self._kill_cfg.poll_s
        while True:
            try:
                await asyncio.wait_for(wake.wait(), poll)
            except TimeoutError:
                pass
            wake.clear()
            try:
                self._poll_trigger_file()
                rt.check_kill_triggers()
                self._maybe_reconcile()
                self._maybe_dead_man()
            except Exception as exc:
                rt.log("error", f"supervision failed: {type(exc).__name__}: {exc}", "node")
                diag.record_error(COMPONENT, "supervise", exc)
            if self._recorder is not None:
                try:
                    self._recorder.tick()  # bounded loss on a crash: finish gzip members, fsync
                except Exception as exc:
                    rt.log("error", f"recorder sync failed: {type(exc).__name__}: {exc}", "node")
                    diag.record_error(COMPONENT, "recorder_sync", exc)

    def _poll_trigger_file(self) -> None:
        path = self._trigger_path
        if path is None or self.runtime.risk.killed or not path.exists():
            return
        reason = read_request(path)
        text = f"trigger file {path.name}" + (f": {reason}" if reason else "")
        self.runtime.kill_switch(text, Code.FILE)

    def _on_reconnect(self) -> None:
        rec = self.runtime.reconciler
        if rec is not None and rec.config.on_reconnect:
            rec.request()
            if self._wake is not None:
                self._wake.set()

    # -- dead man's switch ------------------------------------------------------------

    async def _arm_dead_man(self, seconds: float | None) -> int:
        """Arm every broker's dead man's switch ``seconds`` ahead (``None`` clears it); returns
        how many brokers have one.  A broker that fails is raised after the others were tried."""
        rt = self.runtime
        armed = 0
        failures: list[str] = []
        for slot in self._slots:
            arm = getattr(slot.venue.bound_broker, "dead_man", None)
            if arm is None:
                continue
            instruments = sorted(
                {i for s in rt.strategies for i in s.instruments if slot.serves(i)}
            )
            try:
                await arm(seconds, instruments)
                armed += 1
            except Exception as exc:
                failures.append(f"{slot.provider}: {type(exc).__name__}: {exc}")
        if failures:
            raise RuntimeError("; ".join(failures))
        return armed

    async def _start_dead_man(self) -> None:
        """Arm the dead man's switch before the first order.  In mode ``live`` a failure stops
        the start (trading without the safety net is a decision for ``run.dead_man_s: 0``)."""
        seconds = self._dead_man_s
        if seconds is None or not self._slots:
            return
        rt = self.runtime
        try:
            armed = await self._arm_dead_man(seconds)
        except Exception as exc:
            if self.mode == "live":
                raise NodeConfigError(
                    f"the dead man's switch could not be armed ({exc}); fix it or set "
                    "run.dead_man_s to 0 to trade without one"
                ) from None
            rt.log("error", f"dead man's switch not armed: {exc}", "node")
            armed = 0
        if armed < len(self._slots):
            rt.log(
                "warning" if self.mode == "live" else "info",
                f"dead man's switch: {armed} of {len(self._slots)} broker(s) have one",
                "node",
            )
        self._dead_man_due = time.monotonic() + seconds / _DEAD_MAN_BEATS

    def _maybe_dead_man(self) -> None:
        """Re-arm the switch ``_DEAD_MAN_BEATS`` times per countdown.  It stays untouched once the
        kill switch is armed: the exchange then cancels whatever the kill's own cancels missed."""
        seconds = self._dead_man_s
        if seconds is None or self.runtime.risk.killed or not self._slots:
            return
        if time.monotonic() < self._dead_man_due:
            return
        if self._dead_man_task is not None and not self._dead_man_task.done():
            return
        self._dead_man_due = time.monotonic() + seconds / _DEAD_MAN_BEATS
        self._dead_man_task = self._spawn(self._beat(seconds))

    async def _beat(self, seconds: float) -> None:
        try:
            await self._arm_dead_man(seconds)
        except Exception as exc:
            diag.record_error(COMPONENT, "dead_man", exc)
            self.runtime.log("error", f"dead man's switch not re-armed: {exc}", "node")
            self._dead_man_due = time.monotonic() + seconds / (2 * _DEAD_MAN_BEATS)  # retry sooner

    async def _clear_dead_man(self) -> None:
        if self._dead_man_s is None or not self._slots:
            return
        try:
            await asyncio.wait_for(self._arm_dead_man(None), 10.0)
        except Exception as exc:
            self.runtime.log("warning", f"dead man's switch not cleared: {exc}", "node")

    def _maybe_reconcile(self) -> None:
        rt = self.runtime
        rec = rt.reconciler
        if rec is None or (self._reconcile_task is not None and not self._reconcile_task.done()):
            return
        if rec.due(rt.clock.now_ns):
            self._reconcile_task = self._spawn(self.reconcile_now())

    async def reconcile_now(self) -> list[Outcome]:
        """Compare every broker's open orders and positions with the OMS and the ledger now and
        apply the policy (see :mod:`vietquant.runtime.reconcile`).  Returns one outcome per
        broker whose snapshot could be read."""
        rt = self.runtime
        rec = rt.reconciler
        if rec is None:
            raise NodeConfigError("reconciliation needs a broker venue and reconcile.enabled")
        rec.begin()
        outcomes: list[Outcome] = []
        try:
            for index, slot in enumerate(self._slots):
                outcome = await self._reconcile_slot(index, slot)
                if outcome is not None:
                    outcomes.append(outcome)
        finally:
            rec.finish(rt.clock.now_ns)
        return outcomes

    async def _reconcile_slot(self, index: int, slot: _BrokerSlot) -> Outcome | None:
        rt = self.runtime
        rec = rt.reconciler
        broker = slot.venue.bound_broker
        if rec is None or broker is None:
            return None

        async def snapshot() -> tuple[list[OrderEvent] | None, list[PositionEvent], AccountEvent]:
            lister = getattr(broker, "open_orders", None)
            orders = list(await lister()) if callable(lister) else None
            return orders, list(await broker.positions()), await broker.account()

        started = time.perf_counter_ns()
        try:
            orders, positions, account = await asyncio.wait_for(snapshot(), rec.config.timeout_s)
        except Exception as exc:
            diag.record_error(COMPONENT, "reconcile_snapshot", exc)
            rt.log(
                "error",
                f"reconcile: snapshot from {slot.provider} failed: {type(exc).__name__}: {exc}",
                "reconcile",
                {"provider": slot.provider},
            )
            return None
        diag.observe(
            COMPONENT, f"reconcile_snapshot:{slot.provider}", time.perf_counter_ns() - started
        )
        self._accounts[index] = account
        self._publish_account()
        return rt.reconcile(
            slot.provider,
            orders,
            positions,
            scope=slot.serves,
            pending=slot.venue.unknown_outcome,
        )


__all__ = ["NodeKill"]
