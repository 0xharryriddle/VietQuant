//! PyO3 bindings of the HFT replay core (`hft.rs`).

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

use crate::hft::{self, Config, Core, ImpactCfg, Order, ProbFn, Queue};

type LogRow = hft::LogRow;
type Trade = (i64, i64, i64, i64);
type RunResult = (
    bool,
    i64,
    i64,
    Vec<i64>,
    Vec<i64>,
    Vec<LogRow>,
    Vec<Trade>,
    i64,
    i64,
);
type OrderRow = (Vec<i64>, Vec<f64>);

/// Native replay core of `vietquant.hft.HftBacktest` (see `hft.rs`).
#[pyclass(module = "vietquant_core")]
pub struct HftCore {
    core: Core,
}

fn queue_from(kind: u8, prob: u8, n: f64) -> PyResult<Queue> {
    Ok(match kind {
        0 => Queue::RiskAverse,
        1 => Queue::Front,
        2 => Queue::Strict,
        3 => Queue::Prob(match prob {
            0 => ProbFn::Power(n),
            1 => ProbFn::Power2(n),
            2 => ProbFn::Power3(n),
            3 => ProbFn::Log,
            4 => ProbFn::Log2,
            _ => {
                return Err(PyValueError::new_err(format!(
                    "unknown probability function {prob}"
                )))
            }
        }),
        _ => return Err(PyValueError::new_err(format!("unknown queue model {kind}"))),
    })
}

#[pymethods]
impl HftCore {
    /// `tape` rows are `(kind, exch_ts, local_ts, side, price, qty, order_id)`; only depth,
    /// snapshot, clear and trade kinds are supported.
    #[new]
    #[pyo3(signature = (tape, queue_kind, prob_fn, prob_n, partial, cap, entry_ns, resp_ns, record_interval=None, impact=None))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        tape: Vec<(i64, i64, i64, i64, i64, i64, i64)>,
        queue_kind: u8,
        prob_fn: u8,
        prob_n: f64,
        partial: bool,
        cap: bool,
        entry_ns: i64,
        resp_ns: i64,
        record_interval: Option<i64>,
        impact: Option<(bool, i64, f64, f64, bool)>,
    ) -> PyResult<Self> {
        let mut rows = Vec::with_capacity(tape.len());
        for (kind, xt, lt, side, price, qty, _) in tape {
            if !(1..=4).contains(&kind) {
                return Err(PyValueError::new_err(format!(
                    "event kind {kind} is not supported by the native HFT core"
                )));
            }
            rows.push((kind as u8, xt, lt, side, price, qty));
        }
        let cfg = Config {
            queue: queue_from(queue_kind, prob_fn, prob_n)?,
            partial,
            cap,
            entry_ns,
            resp_ns,
            record_interval,
            impact: impact.map(|(consume, recovery_ns, shift, decay, visible)| ImpactCfg {
                consume,
                recovery_ns,
                shift,
                decay,
                visible,
            }),
        };
        Ok(HftCore {
            core: Core::new(cfg, &rows),
        })
    }

    #[getter]
    fn moved(&self) -> (i64, i64) {
        (self.core.moved_x, self.core.moved_l)
    }

    /// Exchange time (ns) of the latest depth event the strategy has been given (its local
    /// time when it carries none); `None` before the first one.
    #[getter]
    fn feed_ts(&self) -> Option<i64> {
        (self.core.feed_ts >= 0).then_some(self.core.feed_ts)
    }

    /// Earliest feed timestamp, `-1` for an empty tape.
    fn first_ts(&self) -> i64 {
        let t = self.core.first_ts();
        if t == 1 << 62 {
            -1
        } else {
            t
        }
    }

    fn last_ts(&self) -> (i64, i64) {
        self.core.last_ts()
    }

    fn done(&self) -> bool {
        self.core.done()
    }

    fn counts(&self) -> (i64, i64, i64, i64) {
        (
            self.core.entry_count,
            self.core.resp_count,
            self.core.cancel_rejects,
            self.core.cancel_races_lost,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn send(
        &mut self,
        action: u8,
        now: i64,
        order_id: i64,
        side: i64,
        price: i64,
        qty: i64,
        tif: u8,
        otype: u8,
    ) -> Option<LogRow> {
        let o = Order::new(order_id, side, price, qty, tif, otype, now);
        self.core.send(action, now, o)
    }

    /// Run to `until`; returns `(hit, events, now, responses, exchange records, order log rows,
    /// local trades, cancel_rejects, cancel_races_lost)`.
    fn run(&mut self, until: i64, stop_feed: bool, stop_resp: i64, stop_any: bool) -> RunResult {
        let info = self.core.run(until, stop_feed, stop_resp, stop_any);
        let out = std::mem::take(&mut self.core.out);
        (
            info.hit,
            info.count,
            info.now,
            out.resps,
            out.xrecs,
            out.logs,
            out.trades,
            self.core.cancel_rejects,
            self.core.cancel_races_lost,
        )
    }

    fn record_until(&mut self, t: i64) -> Vec<i64> {
        self.core.record_until(t);
        std::mem::take(&mut self.core.out.xrecs)
    }

    /// `(best_bid, best_ask, n_bid_levels, n_ask_levels)` of the local or exchange book.
    fn depth_best(&self, local: bool) -> (i64, i64, usize, usize) {
        let d = if local {
            &self.core.l_depth
        } else {
            &self.core.x_depth
        };
        (d.best_bid, d.best_ask, d.bids.len(), d.asks.len())
    }

    fn depth_qty(&self, local: bool, side: i64, price: i64) -> i64 {
        let d = if local {
            &self.core.l_depth
        } else {
            &self.core.x_depth
        };
        d.qty_at(side, price)
    }

    fn depth_levels(&self, local: bool, side: i64, n: usize) -> Vec<(i64, i64)> {
        let d = if local {
            &self.core.l_depth
        } else {
            &self.core.x_depth
        };
        d.levels(side, n)
    }

    /// Resting exchange orders in resting order: `(ints, floats)` per order.
    fn x_orders(&self) -> Vec<OrderRow> {
        self.core
            .x_orders()
            .iter()
            .map(|o| {
                (
                    vec![
                        o.id,
                        o.side,
                        o.price,
                        o.qty,
                        o.leaves,
                        i64::from(o.tif),
                        i64::from(o.otype),
                        i64::from(o.status),
                        o.exec_qty,
                        o.traded_value,
                        o.last_price,
                        o.last_qty,
                        i64::from(o.last_maker),
                        o.local_ts,
                        o.exch_ts,
                        o.rest_ts,
                        o.first_fill_ts,
                        o.final_ts,
                        o.seq,
                        i64::from(o.reason),
                    ],
                    vec![o.front, o.cum_trade, o.front0],
                )
            })
            .collect()
    }
}
