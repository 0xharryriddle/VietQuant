//! PyO3 bindings of the quoting hot path (`quote.rs`).

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;

use crate::quote::{Config, Intent, QuoteCore};

type IntentRow = (u8, i8, u64, u64, i64, i64);
type EventRow = (i64, i64, i64, i64, i64, i64, i64);

fn value_err(msg: &'static str) -> PyErr {
    PyValueError::new_err(msg)
}

fn rows(out: &[Intent]) -> Vec<IntentRow> {
    out.iter()
        .map(|i| (i.kind, i.side, i.cid, i.old_cid, i.price, i.qty))
        .collect()
}

/// Native hot path of `vietquant.hft.hotpath` (see `quote.rs`).  Methods return the intents the
/// event produced as `(kind, side, cid, old_cid, price, qty)` tuples.
#[pyclass(module = "vietquant_core")]
pub struct NativeHotPath {
    core: QuoteCore,
    out: Vec<Intent>,
}

#[pymethods]
impl NativeHotPath {
    #[new]
    #[pyo3(signature = (micro_coefs, ofi_alpha, ofi_coef, flow_alpha, flow_coef, half_spread, skew, order_lots, max_inventory, min_requote_ns, max_orders_per_sec, min_price_change, first_cid, max_levels))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        micro_coefs: Vec<i64>,
        ofi_alpha: i64,
        ofi_coef: i64,
        flow_alpha: i64,
        flow_coef: i64,
        half_spread: i64,
        skew: i64,
        order_lots: i64,
        max_inventory: i64,
        min_requote_ns: i64,
        max_orders_per_sec: usize,
        min_price_change: i64,
        first_cid: u64,
        max_levels: usize,
    ) -> PyResult<Self> {
        let cfg = Config {
            micro_coefs,
            ofi_alpha,
            ofi_coef,
            flow_alpha,
            flow_coef,
            half_spread,
            skew,
            order_lots,
            max_inventory,
            min_requote_ns,
            max_orders_per_sec,
            min_price_change,
            first_cid,
            max_levels,
        };
        Ok(NativeHotPath {
            core: QuoteCore::new(cfg).map_err(value_err)?,
            out: Vec::with_capacity(16),
        })
    }

    fn on_depth(&mut self, now: i64, side: i64, price: i64, qty: i64) -> PyResult<Vec<IntentRow>> {
        self.out.clear();
        self.core
            .on_depth(now, side, price, qty, &mut self.out)
            .map_err(value_err)?;
        Ok(rows(&self.out))
    }

    #[pyo3(signature = (now, side=0))]
    fn on_clear(&mut self, now: i64, side: i64) -> PyResult<Vec<IntentRow>> {
        self.out.clear();
        self.core
            .on_clear(now, side, &mut self.out)
            .map_err(value_err)?;
        Ok(rows(&self.out))
    }

    fn on_trade(
        &mut self,
        now: i64,
        aggressor: i64,
        price: i64,
        qty: i64,
    ) -> PyResult<Vec<IntentRow>> {
        self.out.clear();
        self.core
            .on_trade(now, aggressor, price, qty, &mut self.out)
            .map_err(value_err)?;
        Ok(rows(&self.out))
    }

    fn on_fill(
        &mut self,
        now: i64,
        side: i64,
        cid: u64,
        price: i64,
        qty: i64,
    ) -> PyResult<Vec<IntentRow>> {
        self.out.clear();
        self.core
            .on_fill(now, side, cid, price, qty, &mut self.out)
            .map_err(value_err)?;
        Ok(rows(&self.out))
    }

    fn on_closed(&mut self, now: i64, cid: u64) -> Vec<IntentRow> {
        self.out.clear();
        self.core.on_closed(now, cid, &mut self.out);
        rows(&self.out)
    }

    fn on_timer(&mut self, now: i64) -> Vec<IntentRow> {
        self.out.clear();
        self.core.on_timer(now, &mut self.out);
        rows(&self.out)
    }

    /// Feed a batch of `(kind, exch_ts, local_ts, side, price, qty, order_id)` rows (`hft.Event`
    /// tuples) and return every intent they produced, in order.
    fn process(&mut self, events: Vec<EventRow>) -> PyResult<Vec<IntentRow>> {
        self.out.clear();
        for (kind, xt, lt, side, price, qty, oid) in events {
            self.core
                .on_event(&[kind, xt, lt, side, price, qty, oid], &mut self.out)
                .map_err(value_err)?;
        }
        Ok(rows(&self.out))
    }

    /// Like `process` for a packed tape: seven native-endian `int64` per event (`array('q')`
    /// bytes), which skips the per-event Python object handling.
    fn process_packed(&mut self, data: &Bound<'_, PyBytes>) -> PyResult<Vec<IntentRow>> {
        let bytes = data.as_bytes();
        if bytes.len() % 56 != 0 {
            return Err(PyValueError::new_err(
                "packed tape length must be a multiple of 56 bytes",
            ));
        }
        self.out.clear();
        for chunk in bytes.chunks_exact(56) {
            let mut ev = [0i64; 7];
            for (slot, raw) in ev.iter_mut().zip(chunk.chunks_exact(8)) {
                *slot = i64::from_ne_bytes(raw.try_into().expect("8-byte chunk"));
            }
            self.core.on_event(&ev, &mut self.out).map_err(value_err)?;
        }
        Ok(rows(&self.out))
    }

    #[getter]
    fn inventory(&self) -> i64 {
        self.core.inventory()
    }

    fn best_bid(&self) -> Option<(i64, i64)> {
        self.core.best_bid()
    }

    fn best_ask(&self) -> Option<(i64, i64)> {
        self.core.best_ask()
    }

    /// `(cid, price, qty)` of the live quote on `side` (`1` bid, `-1` ask).
    fn live(&self, side: i64) -> Option<(u64, i64, i64)> {
        self.core.live(side)
    }

    /// `(last OFI, OFI EWMA, trade-flow EWMA, fair price)`; the last three are fixed point
    /// with scale 1e6 and the fair price is `None` without a two-sided book.
    fn signals(&self) -> (i64, i128, i128, Option<i128>) {
        let (last, ofi, flow) = self.core.signals();
        (last, ofi, flow, self.core.fair())
    }

    /// `(events, places, cancels, replaces, throttled)`.
    fn stats(&self) -> (u64, u64, u64, u64, u64) {
        let s = self.core.stats();
        (s.events, s.places, s.cancels, s.replaces, s.throttled)
    }
}
