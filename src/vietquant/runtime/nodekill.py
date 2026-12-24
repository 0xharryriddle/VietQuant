"""Kill switch, supervision, dead man's switch and reconciliation of a
:class:`~vietquant.runtime.node.TradingNode` with broker venues (see ``docs/live-crypto.md``).
"""

from __future__ import annotations

import asyncio
import time
from decimal import Decimal
from pathlib import Path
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
    append_audit,
    read_request,
    read_risk_state,
    read_state,
    write_risk_state,
    write_state,
)
from vietquant.runtime.killswitch import reset as reset_killswitch_files
from vietquant.runtime.nodebuild import NodeState, _BrokerSlot
from vietquant.runtime.nodeconfig import NodeConfigError
from vietquant.runtime.oms import ManagedOrder
from vietquant.runtime.reconcile import (
    Outcome,
)

_STOP = object()
_ZERO = Decimal(0)
_DEAD_MAN_DEFAULT_S = 60.0
_DEAD_MAN_MIN_S = 10.0  # Hyperliquid needs 5 s of lead, Binance checks its countdown coarsely
_DEAD_MAN_BEATS = 3.0  # re-arms per countdown: two heartbeats may fail before it fires
_DEAD_MAN_MODES = ("live", "testnet")
_RISK_SAVE_S = 5.0  # the risk state file is rewritten at most this often while it changes
_RECANCEL_MAX_S = 120.0  # the longest gap between two resends of a killed node's cancels


class NodeKill(NodeState):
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

    def kill(self, reason: str = "manual", *, flatten: bool = False) -> None:
        """Arm the kill switch now (the API call): no strategy can send, every broker's
        ``cancel_all`` runs, positions are flattened if ``killswitch.flatten`` is on (or
        ``flatten``) and the state file is written.  Safe to call from any thread.  ``flatten``
        on a node whose broker does not enforce reduce-only still halts but refuses the
        flatten with ``NodeConfigError`` (see :meth:`flatten_refusal`); an armed switch only
        flattens, after its cancels."""
        if flatten:
            refusal = self.flatten_refusal()
            if refusal is not None:
                self.kill(reason)
                raise NodeConfigError(refusal)
        loop = self._loop
        if loop is not None and loop.is_running():
            try:
                current: asyncio.AbstractEventLoop | None = asyncio.get_running_loop()
            except RuntimeError:
                current = None
            if current is not loop:
                loop.call_soon_threadsafe(self._kill_now, reason, flatten)
                return
        self._kill_now(reason, flatten)

    def _kill_now(self, reason: str, flatten: bool) -> None:
        rt = self.runtime
        if not flatten:
            rt.kill_switch(reason, Code.MANUAL)
            return
        if not rt.risk.killed:
            self._flatten_requested = True
            rt.kill_switch(reason, Code.MANUAL)
            return
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            rt.flatten()
            return
        if self._flatten_task is None or self._flatten_task.done():
            self._flatten_task = self._spawn(self._flatten())

    def flatten_refusal(self) -> str | None:
        """Why this node must not flatten (a bound broker that does not declare
        ``ProviderInfo.reduce_only``), ``None`` when it may.  A node without a broker flattens
        in its own simulated or paper venue."""
        for slot in self._slots:
            broker = slot.venue.bound_broker
            info = getattr(broker, "info", None)
            if broker is not None and not getattr(info, "reduce_only", False):
                name = getattr(info, "name", slot.provider)
                return (
                    f"provider {name!r} does not enforce reduce-only orders "
                    "(ProviderInfo.reduce_only): a flatten could open the opposite position; "
                    "close the positions at the broker"
                )
        return None

    def _needs_reduce_only(self) -> list[str]:
        """The configured actions that send risk-bypassing reduce-only orders through a broker:
        ``killswitch.flatten`` and margin liquidation."""
        needs = ["killswitch.flatten"] if self._kill_cfg.flatten else []
        ops = self.runtime.account_ops
        if ops is not None and ops.margin is not None:
            needs.append("margin liquidation")
        return needs

    @property
    def audit_file(self) -> Path | None:
        """Where kills and re-arms of this node are appended (``None``: no kill-switch files, so
        nothing about the switch outlives the process)."""
        return self._audit_path

    def reset_kill_switch(self, *, by: str = "operator", reason: str = "") -> bool:
        """The explicit re-arm, a human decision of ``by`` (who decided).  The audit line goes
        to disk first, then a kill the state file does not hold yet (its write failed), then
        every request file is removed (the trigger file, the node's other
        request files and the directory-wide files of an earlier version, see
        :func:`~vietquant.runtime.nodeconfig.legacy_killswitch_paths`), then the state files
        record ``armed: false``, and only then may strategies send again.  An ``OSError`` at any
        step propagates and the switch stays armed: in memory, and on disk in a state file or a
        request file left in place.  Returns whether the switch was armed (in memory or on
        disk)."""
        rt = self.runtime
        now = rt.clock.now_ns
        memory = None
        if rt.risk.killed:
            memory = KillState(True, rt.kill_code, rt.risk.kill_reason, now)
        legacy_state, legacy_trigger = self._legacy_paths
        cleared = reset_killswitch_files(
            self._state_path,
            self._trigger_path,
            now,
            by=by,
            reason=reason,
            memory=memory,
            audit=self._audit_path,
            more_states=(legacy_state,),
            more_requests=(legacy_trigger, *self._request_files),
        )
        if cleared is None:
            return False
        self._unsaved_kill = None
        self._kill_save_failed = False
        rt.rearm()
        rt.log(
            "warning",
            f"kill switch reset by {by}" + (f": {reason}" if reason else ""),
            "killswitch",
            {"by": by},
        )
        return True

    def _check_kill_state(self) -> None:
        """Refuse to start while the state file says the switch is armed, or a kill request is
        waiting: re-arming is a decision, never a side effect of a restart (or of an upgrade:
        the directory-wide files of an earlier version are read too)."""
        reset_hint = "reset it with: vietquant live kill CONFIG --reset"
        legacy_state, legacy_trigger = self._legacy_paths
        self._state_missing = False
        for path, own in ((self._state_path, True), (legacy_state, False)):
            if path is None:
                continue
            try:
                state = read_state(path)
            except KillStateError as exc:
                raise NodeConfigError(
                    f"kill-switch state file {path} cannot be read ({exc}); check "
                    "the account, then delete it"
                ) from None
            if own:
                self._state_missing = state is None
            if state is not None and state.armed:
                where = path if own else f"{path}, shared by the directory's nodes"
                raise NodeConfigError(
                    f"kill switch is armed ({state.code}: {state.reason}; {where}); "
                    f"check the account, then {reset_hint}"
                )
        for path in (self._trigger_path, legacy_trigger, *self._request_files):
            if path is not None and path.exists():
                raise NodeConfigError(f"kill request file {path} exists; {reset_hint}")

    def _record_start(self) -> None:
        """Leave a clear state file on the first start, so that a missing one later means a
        lost state (see ``unattended``).  A ``testnet`` or ``live`` node whose state file cannot
        be written does not start: its kill would not survive a restart.  A node killed while
        it started (its venue connecting) keeps the armed state its kill wrote."""
        path = self._state_path
        if path is None or not self._state_missing or self.runtime.risk.killed:
            return
        rt = self.runtime
        now = rt.clock.now_ns
        try:
            write_state(path, KillState(False, "", "", now, {"started_ns": str(now)}))
        except OSError as exc:
            text = f"cannot write the kill-switch state file {path}: {exc.strerror or exc}"
            if self.mode in ("testnet", "live"):
                raise NodeConfigError(f"{text}; a kill would not survive a restart") from None
            rt.log("warning", text, "killswitch")
            return
        self._state_missing = False

    def _on_kill(self, reason: str, code: str) -> None:
        """What a trip does besides blocking orders: write the state file, the audit line and
        the risk state, cancel at every broker (tasks start within this event-loop turn),
        flatten when configured or asked."""
        rt = self.runtime
        now = rt.clock.now_ns
        if self._state_path is not None:
            self._unsaved_kill = KillState(True, code, reason, now, {"mode": self.mode})
            self._kill_save_failed = False
            self._save_kill_state()
        if self._audit_path is not None:
            entry = {"action": "kill", "code": code, "reason": reason, "ts_ns": now}
            try:
                append_audit(self._audit_path, {**entry, "mode": self.mode})
            except OSError as exc:
                rt.log(
                    "error",
                    f"cannot append to the kill-switch audit {self._audit_path}: "
                    f"{exc.strerror or type(exc).__name__}",
                    "killswitch",
                )
        self._save_risk_state(force=True)
        flatten = self._kill_cfg.flatten or self._flatten_requested
        self._flatten_requested = False
        self._recancel_gap = self._kill_cfg.cancel_timeout_s
        self._recancel_due = time.monotonic() + self._recancel_gap
        self._recancel_passes = 0
        tasks = self._cancel_everywhere()
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            if flatten:
                rt.flatten()
            return
        if flatten or any(s.venue.in_flight for s in self._slots):
            task = self._spawn(self._after_kill(tasks, flatten))
            if flatten:
                self._flatten_task = task  # a flatten asked meanwhile is this one, not a second

    def _save_kill_state(self) -> bool:
        """Write the armed state of the last kill if it is not on disk yet; returns whether it
        is.  The first failure is logged as an error and the supervisor and the shutdown retry
        (until then a restart would start unarmed); a write that succeeds after a failure is
        logged too."""
        state = self._unsaved_kill
        path = self._state_path
        if state is None or path is None:
            return True
        rt = self.runtime
        try:
            write_state(path, state)
        except OSError as exc:
            if not self._kill_save_failed:
                self._kill_save_failed = True
                diag.record_error(COMPONENT, "kill_state", exc)
                rt.log(
                    "error",
                    f"cannot write the kill-switch state file {path}: "
                    f"{exc.strerror or type(exc).__name__}; retrying until it is written (a "
                    "restart before that would not know about the kill)",
                    "killswitch",
                )
            return False
        self._unsaved_kill = None
        if self._kill_save_failed:
            self._kill_save_failed = False
            rt.log("warning", f"kill-switch state file {path} written on retry", "killswitch")
        return True

    async def _persist_kill(self) -> None:
        """At shutdown: retry writing the armed state of a kill every ``killswitch.poll_s`` until
        it is on disk, so the process does not end with a kill that a restart would not see.
        Cancelling the task (a second interrupt) ends it without."""
        if self._save_kill_state():
            return
        self.runtime.log(
            "error",
            f"the shutdown waits until the kill-switch state file {self._state_path} can be "
            "written: a restart must not start unarmed (free the disk or fix its permissions; "
            "interrupt again to exit without it)",
            "killswitch",
        )
        while True:
            await asyncio.sleep(self._kill_cfg.poll_s)
            if self._save_kill_state():
                return

    # -- risk state across restarts ---------------------------------------------------

    def _risk_payload(self) -> dict[str, Any]:
        rt = self.runtime
        now = rt.clock.now_ns
        manager = getattr(rt.risk.protection, "manager", None)
        locks = [] if manager is None else [lock for lock in manager.locks if lock.until_ns > now]
        return {
            "daily": rt.risk.daily_state(),
            "locks": [
                {
                    "protection": lock.protection,
                    "symbol": lock.symbol,
                    "side": lock.side,
                    "start_ns": lock.start_ns,
                    "until_ns": lock.until_ns,
                    "reason": lock.reason,
                }
                for lock in locks
            ],
        }

    def _save_risk_state(self, *, force: bool = False) -> None:
        """Write the daily-loss window and the active protection locks next to the state file
        when they changed, at most every ``_RISK_SAVE_S`` unless ``force``.  A ``live`` node
        that cannot write it trips: a restart would otherwise grant a fresh loss budget."""
        path = self._risk_path
        if path is None:
            return
        payload = self._risk_payload()
        if payload == self._risk_saved or (not force and time.monotonic() < self._risk_due):
            return
        rt = self.runtime
        try:
            write_risk_state(path, {**payload, "ts_ns": rt.clock.now_ns})
        except OSError as exc:
            diag.record_error(COMPONENT, "risk_state", exc)
            text = f"cannot write the risk state file {path}: {exc.strerror or exc}"
            rt.log("error", text, "killswitch")
            if self.mode == "live" and not rt.risk.killed:
                why = f"risk state not saved ({exc.strerror or exc})"
                rt.kill_switch(why, Code.PROCESSING_ERROR)
            return
        self._risk_saved = payload
        self._risk_due = time.monotonic() + _RISK_SAVE_S

    def _restore_risk_state(self) -> None:
        """Continue the daily-loss window and the protection locks saved before a restart.  A
        file that cannot be read stops the start: a lost window is not a fresh one."""
        path = self._risk_path
        if path is None:
            return
        problem = f"risk state file {path} cannot be read"
        try:
            data = read_risk_state(path)
        except KillStateError as exc:
            raise NodeConfigError(f"{problem} ({exc}); check the account, then delete it") from None
        if data is None:
            return
        from vietquant.runtime.protections import Lock

        rt = self.runtime
        try:
            daily = data.get("daily")
            if daily:
                rt.risk.restore_daily(daily)
            locks = [
                Lock(
                    str(item["protection"]),
                    None if item.get("symbol") is None else str(item["symbol"]),
                    None if item.get("side") is None else str(item["side"]),
                    int(item["start_ns"]),
                    int(item["until_ns"]),
                    str(item.get("reason", "")),
                )
                for item in data.get("locks", [])
            ]
        except (KeyError, TypeError, ValueError) as exc:
            raise NodeConfigError(f"{problem} ({exc}); check the account, then delete it") from None
        manager = getattr(rt.risk.protection, "manager", None)
        if locks and manager is not None:
            manager.restore(locks)
        rt.log(
            "info",
            f"risk state restored: daily-loss window {daily['day'] if daily else '-'}, "
            f"{len(locks) if manager is not None else 0} protection lock(s)",
            "killswitch",
        )
        self._risk_saved = self._risk_payload()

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

    async def _after_kill(self, first: list[asyncio.Task[Any]], flatten: bool) -> None:
        """After the first ``cancel_all`` pass: wait (bounded) for the submits that were already
        inside a broker, which may have rested an order the first pass could not see, cancel
        again, and only then flatten when configured or asked."""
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
        if flatten:
            await self._flatten()

    async def _flatten(self) -> None:
        """Reduce-only IOC market orders against every position, one piece at a time (a
        position bigger than one order's cap is cut, see :meth:`Runtime.flatten_plan`), after
        the cancels finished so no resting order can add to it.  The venue's own position figures
        are used when the broker answers, else the ledger's.  A piece that is rejected, gets no
        answer within ``cancel_timeout_s`` or fills less than its quantity (an IOC order the venue
        cancelled) stops that instrument, logged as an error with the quantity still open.  No
        piece goes out once the switch was re-armed meanwhile.  Refused (logged, nothing sent)
        when a broker does not enforce reduce-only orders."""
        rt = self.runtime
        refusal = self.flatten_refusal()
        if refusal is not None:
            rt.log("error", f"flatten refused: {refusal}", "killswitch")
            return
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
        plan = rt.flatten_plan(held, caps)
        still: dict[str, Decimal] = {}  # instrument -> quantity the plan has not closed yet
        for instrument, _, quantity in plan:
            still[instrument] = still.get(instrument, _ZERO) + quantity
        timeout = self._kill_cfg.cancel_timeout_s
        sent: list[str] = []
        stopped: set[str] = set()
        for instrument, side, quantity in plan:
            if instrument in stopped:
                continue
            if not rt.risk.killed:  # re-armed while the cancels or a piece were awaited
                rt.log(
                    "warning",
                    "flatten stopped: the kill switch was re-armed before all its orders went out",
                    "killswitch",
                )
                break
            cid = rt.flatten_order(instrument, side, quantity)
            sent.append(cid)
            closed = await self._wait_closed(cid, timeout)
            order = rt.oms.get(cid)
            filled = max(order.filled, order.reported_filled)
            still[instrument] -= filled
            if closed and filled >= quantity:
                continue
            stopped.add(instrument)
            if order.state is OrderState.REJECTED:
                why = order.reason or "rejected"
            elif order.is_open:
                why = f"no answer in {timeout:g} s"
            else:
                why = f"the IOC order filled {filled} of {quantity}"
            rt.log(
                "error",
                f"flatten of {instrument} stopped: {why}; {still[instrument]} still open",
                "killswitch",
                {
                    "instrument": instrument,
                    "client_order_id": cid,
                    "open": str(still[instrument]),
                },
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
                # A reconnect can set wake in the same turn as shutdown. On Python 3.11
                # wait_for can swallow cancellation when its child has just finished.
                async with asyncio.timeout(poll):
                    await wake.wait()
            except TimeoutError:
                pass
            wake.clear()
            try:
                self._save_kill_state()
                self._poll_trigger_file()
                rt.check_kill_triggers()
                self._recancel_while_killed()
                self._maybe_reconcile()
                self._maybe_dead_man()
                self._save_risk_state()
            except Exception as exc:
                rt.log("error", f"supervision failed: {type(exc).__name__}: {exc}", "node")
                diag.record_error(COMPONENT, "supervise", exc)
            if self._recorder is not None:
                try:
                    self._recorder.tick()  # bounded loss on a crash: finish gzip members, fsync
                except Exception as exc:
                    rt.log("error", f"recorder sync failed: {type(exc).__name__}: {exc}", "node")
                    diag.record_error(COMPONENT, "recorder_sync", exc)

    def _recancel_while_killed(self) -> None:
        """While the kill switch is armed, send the cancels again for this node's orders still
        working at the venue, one request per order per pass: a cancel that failed during the
        kill (an HTTP error, a rate limit, no answer) is retried instead of left until a
        restart.  The first pass comes ``cancel_timeout_s`` after the kill, and each gap is
        twice the last, up to ``_RECANCEL_MAX_S`` (an order the venue no longer knows is asked
        about ever more rarely).  Passes 1, 2, 4, 8... are logged."""
        rt = self.runtime
        if not rt.risk.killed or time.monotonic() < self._recancel_due:
            return
        self._recancel_gap = min(2 * self._recancel_gap, _RECANCEL_MAX_S)
        self._recancel_due = time.monotonic() + self._recancel_gap
        sent = rt.recancel_working()
        if not sent:
            return
        self._recancel_passes += 1
        passes = self._recancel_passes
        if passes & (passes - 1) == 0:
            rt.log(
                "warning",
                f"kill switch: {sent} order(s) still open at the venue; cancelling again "
                f"(pass {passes}, the next in {self._recancel_gap:g} s)",
                "killswitch",
            )

    def _poll_trigger_file(self) -> None:
        if self.runtime.risk.killed:
            return
        for path in (self._trigger_path, self._legacy_paths[1], *self._request_files):
            if path is None or not path.exists():
                continue
            reason = read_request(path)
            text = f"trigger file {path.name}" + (f": {reason}" if reason else "")
            self.runtime.kill_switch(text, Code.FILE)
            return

    def _on_reconnect(self, *, unresolved: bool = False) -> None:
        rec = self.runtime.reconciler
        if rec is not None and (unresolved or rec.config.on_reconnect):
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
                if seconds is None:
                    self._dead_man_armed.discard(slot.provider)
                else:
                    self._dead_man_armed.add(slot.provider)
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
        """At the end of a stop: clear the dead man's switch, or say what may still work at
        the brokers.  While the kill switch is armed, or when ``run.cancel_on_shutdown`` left
        orders of this node open (a cancel failed or got no answer), the switch stays armed at
        each broker that armed one (its exchange cancels the resting orders when the countdown
        ends), and every order left open on a broker without one is logged as an ``error``
        that names it (client and venue order id, instrument, side, quantity remaining).
        Orders the node did not send (``external``, adopted by reconciliation) are not its to
        cancel and count for neither."""
        if not self._slots:
            return
        rt = self.runtime
        seconds = self._dead_man_s
        left: list[ManagedOrder] = []
        if rt.risk.killed or self._run_cfg.get("cancel_on_shutdown", True):
            left = [order for order in rt.oms.open_orders() if not order.external]
        if rt.risk.killed:
            why = "the kill switch is armed"
        elif left:
            why = f"{len(left)} order(s) still open"
        else:
            if seconds is not None and self._dead_man_armed:
                try:
                    await asyncio.wait_for(self._arm_dead_man(None), 10.0)
                except Exception as exc:
                    rt.log("warning", f"dead man's switch not cleared: {exc}", "node")
            return
        covered = [s for s in self._slots if s.provider in self._dead_man_armed]
        if seconds is not None and covered:
            rt.log(
                "warning",
                f"dead man's switch left armed ({why}) at "
                f"{', '.join(s.provider for s in covered)}: the exchange cancels the resting "
                f"orders within {seconds:g} s",
                "node",
            )
        uncovered = [o for o in left if not any(s.serves(o.instrument) for s in covered)]
        if uncovered:
            rt.log(
                "error",
                f"{len(uncovered)} order(s) of this node may still be working at the broker and "
                "no dead man's switch cancels them; check them at the broker: "
                + "; ".join(
                    f"{o.client_order_id} (venue id {o.venue_order_id or 'unknown'}) "
                    f"{o.instrument} {o.side.value} {o.remaining}"
                    for o in uncovered
                ),
                "node",
                {"client_order_ids": ",".join(o.client_order_id for o in uncovered)},
            )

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
        broker, in the order of the configuration.  A broker whose snapshot cannot be read (an
        error, no answer within ``reconcile.timeout_s``) is logged and gives an outcome with
        ``failed`` set, never a clean one; nothing is compared or applied for it.  A broker this
        pass did not read (that failure, a cancelled pass, an error before its holds were
        checked) proves nothing about its instrument holds: each starts its count of agreeing
        snapshots again (:meth:`BrokerVenue.confirm_hold`)."""
        rt = self.runtime
        rec = rt.reconciler
        if rec is None:
            raise NodeConfigError("reconciliation needs a broker venue and reconcile.enabled")
        rec.begin()
        outcomes: list[Outcome] = []
        try:
            for index, slot in enumerate(self._slots):
                outcomes.append(await self._reconcile_slot(index, slot))
        finally:
            rec.finish(rt.clock.now_ns)
            for index, slot in enumerate(self._slots):
                if index >= len(outcomes) or outcomes[index].failed:
                    for instrument in slot.venue.holds:
                        slot.venue.confirm_hold(instrument, False)
        return outcomes

    async def _reconcile_slot(self, index: int, slot: _BrokerSlot) -> Outcome:
        rt = self.runtime
        rec = rt.reconciler
        assert rec is not None
        broker = slot.venue.bound_broker
        if broker is None:
            return _unread(slot, "no broker is bound: the node has not started")

        async def snapshot() -> tuple[list[OrderEvent] | None, list[PositionEvent], AccountEvent]:
            orders = await slot.venue.open_orders_snapshot()
            return orders, list(await broker.positions()), await broker.account()

        started = time.perf_counter_ns()
        try:
            orders, positions, account = await asyncio.wait_for(snapshot(), rec.config.timeout_s)
        except Exception as exc:
            diag.record_error(COMPONENT, "reconcile_snapshot", exc)
            why = f"{type(exc).__name__}: {exc}" if str(exc) else type(exc).__name__
            outcome = _unread(slot, why)
            still = f"; still on hold: {', '.join(outcome.held)}" if outcome.held else ""
            rt.log(
                "error",
                f"reconcile: snapshot from {slot.provider} failed: {outcome.failed}{still}",
                "reconcile",
                {"provider": slot.provider},
            )
            return outcome
        diag.observe(
            COMPONENT, f"reconcile_snapshot:{slot.provider}", time.perf_counter_ns() - started
        )
        self._accounts[index] = account
        self._publish_account()
        if orders:
            slot.venue.confirm_open_orders(orders)
        return rt.reconcile(
            slot.provider,
            orders,
            positions,
            scope=slot.serves,
            pending=slot.venue.unknown_outcome,
        )


def _unread(slot: _BrokerSlot, why: str) -> Outcome:
    """The outcome of a broker whose snapshot could not be read: nothing was compared, so it is
    never clean; it lists the sends still unresolved and the instruments still on hold."""
    venue = slot.venue
    return Outcome(
        unresolved=tuple(sorted(venue.unknown_outcome)),
        held=tuple(sorted(i for i in venue.holds if slot.serves(i))),
        failed=why,
    )


__all__ = ["NodeKill"]
