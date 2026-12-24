//! Optional native core for VietQuant.
//!
//! The pure-Rust core (`book`, `auction`) has no Python dependency; the PyO3 bindings below
//! are compiled only with the `python` feature (maturin enables it).

pub mod auction;
pub mod book;
pub mod hft;
pub mod quote;

/// Version of the Python-facing interface (classes, signatures, record layouts, code tables) and
/// of the results behind it. `vietquant._native.PROTOCOL` must equal it, or the Python package
/// refuses this build; raise both together whenever a binding changes or the core computes a
/// different result for the same input.
pub const PROTOCOL: u32 = 2;

#[cfg(feature = "python")]
mod hft_py;
#[cfg(feature = "python")]
mod quote_py;

#[cfg(feature = "python")]
mod py {
    use pyo3::exceptions::{PyTypeError, PyValueError};
    use pyo3::prelude::*;
    use pyo3::types::PyTuple;

    use crate::auction::{self, AuctionOrder, Params};
    use crate::book::{self, Book, Fill};

    type TradeRow = (i64, i64, i64, i64, bool);
    type FillRow = (i64, i64, i64, i64, i64);
    type LevelRow = (i64, i64, u32);

    fn value_err(msg: String) -> PyErr {
        PyValueError::new_err(msg)
    }

    /// Refuse a price or quantity above `book::MAX_UNITS` (the Python book refuses the same).
    fn check_units(price: Option<i64>, quantity: i64) -> PyResult<()> {
        if price.is_some_and(|p| p > book::MAX_UNITS) {
            return Err(PyValueError::new_err("price must be at most 2^40 ticks"));
        }
        if quantity > book::MAX_UNITS {
            return Err(PyValueError::new_err("quantity must be at most 2^40 lots"));
        }
        Ok(())
    }

    fn to_orders(rows: Vec<(i64, i64, Option<i64>)>) -> PyResult<Vec<AuctionOrder>> {
        rows.into_iter()
            .map(|(id, quantity, price)| {
                check_units(price, quantity)?;
                Ok(AuctionOrder {
                    id,
                    quantity,
                    price,
                })
            })
            .collect()
    }

    fn fill_rows(fills: &[Fill]) -> Vec<FillRow> {
        fills
            .iter()
            .map(|f| {
                (
                    f.maker_id,
                    f.price,
                    f.lots,
                    f.maker_filled,
                    f.maker_remaining,
                )
            })
            .collect()
    }

    /// Single-instrument L3 order book on integer ticks and lots (see `book.rs`).
    #[pyclass(module = "vietquant_core")]
    struct NativeBook {
        inner: Book,
        fills: Vec<Fill>,
    }

    #[pymethods]
    impl NativeBook {
        #[new]
        fn new() -> Self {
            NativeBook {
                inner: Book::new(),
                fills: Vec::new(),
            }
        }

        fn __len__(&self) -> usize {
            self.inner.len()
        }

        #[getter]
        fn phase(&self) -> u8 {
            self.inner.phase()
        }

        fn set_phase(&mut self, phase: u8) -> PyResult<()> {
            self.inner.set_phase(phase).map_err(value_err)
        }

        #[pyo3(signature = (floor=None, ceiling=None))]
        fn set_price_band(&mut self, floor: Option<i64>, ceiling: Option<i64>) -> PyResult<()> {
            self.inner.set_price_band(floor, ceiling).map_err(value_err)
        }

        fn is_crossed(&self) -> bool {
            self.inner.is_crossed()
        }

        fn best_bid(&self) -> Option<i64> {
            self.inner.best_bid()
        }

        fn best_ask(&self) -> Option<i64> {
            self.inner.best_ask()
        }

        /// `(buy, price, remaining, filled)` of a resting order, or `None`; price 0 marks an
        /// at-the-auction market order.
        fn order(&self, order_id: i64) -> Option<(bool, i64, i64, i64)> {
            self.inner
                .order(order_id)
                .map(|o| (o.buy, o.price, o.remaining, o.filled))
        }

        /// `(bids, asks)`, each a best-first list of `(price, quantity, orders)`.
        #[pyo3(signature = (levels=10))]
        fn depth(&self, levels: usize) -> PyResult<(Vec<LevelRow>, Vec<LevelRow>)> {
            if levels < 1 {
                return Err(PyValueError::new_err("levels must be at least 1"));
            }
            let conv = |side: Vec<book::DepthLevel>| -> Vec<LevelRow> {
                side.into_iter()
                    .map(|l| (l.price, l.quantity, l.orders))
                    .collect()
            };
            Ok((
                conv(self.inner.depth(true, levels)),
                conv(self.inner.depth(false, levels)),
            ))
        }

        /// Returns `(status, reason, fills, filled)`; fills are
        /// `(maker_id, price, lots, maker_filled, maker_remaining)`.
        #[pyo3(signature = (order_id, buy, price, quantity, tif=0, post_only=false))]
        fn submit(
            &mut self,
            order_id: i64,
            buy: bool,
            price: Option<i64>,
            quantity: i64,
            tif: u8,
            post_only: bool,
        ) -> PyResult<(u8, &'static str, Vec<FillRow>, i64)> {
            if tif > book::FOK {
                return Err(PyValueError::new_err("unknown time-in-force code"));
            }
            check_units(price, quantity)?;
            self.fills.clear();
            let out = self.inner.submit(
                order_id,
                buy,
                price,
                quantity,
                tif,
                post_only,
                &mut self.fills,
            );
            Ok((
                out.status,
                book::REASONS[out.reason as usize],
                fill_rows(&self.fills),
                out.filled,
            ))
        }

        fn cancel(&mut self, order_id: i64) -> bool {
            self.inner.cancel(order_id)
        }

        /// Returns `(accepted, reason)`.
        fn modify(&mut self, order_id: i64, quantity: i64) -> PyResult<(bool, &'static str)> {
            check_units(None, quantity)?;
            let (ok, reason) = self.inner.modify(order_id, quantity);
            Ok((ok, book::REASONS[reason as usize]))
        }

        /// Projected `(price, volume, imbalance)`; the book is unchanged.
        #[pyo3(signature = (reference, market_only_shift=false))]
        fn indicative(
            &self,
            reference: i64,
            market_only_shift: bool,
        ) -> PyResult<(Option<i64>, i64, i64)> {
            let r = self
                .inner
                .indicative(reference, market_only_shift)
                .map_err(value_err)?;
            Ok((r.price, r.volume, r.imbalance))
        }

        /// Run and apply the call auction; returns `(price, volume, fills, imbalance,
        /// reference)` with fills `(bid_id, ask_id, price, quantity)`.
        #[pyo3(signature = (reference, market_only_shift=false))]
        #[allow(clippy::type_complexity)]
        fn uncross(
            &mut self,
            reference: i64,
            market_only_shift: bool,
        ) -> PyResult<(Option<i64>, i64, Vec<(i64, i64, i64, i64)>, i64, i64)> {
            let r = self
                .inner
                .uncross(reference, market_only_shift)
                .map_err(value_err)?;
            let fills = r
                .fills
                .iter()
                .map(|f| (f.bid_id, f.ask_id, f.price, f.quantity))
                .collect();
            Ok((r.price, r.volume, fills, r.imbalance, r.reference))
        }

        /// Apply a list of op tuples and return `(trades, codes)`.
        ///
        /// Ops: `(0, id, buy, price|None, qty[, tif[, post_only]])` submit,
        /// `(1, id)` cancel, `(2, id, qty)` modify.  Trades are
        /// `(taker_id, maker_id, price, quantity, buy_aggressor)`; `codes[i]` is
        /// `reason_code * 8 + status` for op `i`.
        fn apply_batch(&mut self, ops: &Bound<'_, PyAny>) -> PyResult<(Vec<TradeRow>, Vec<u32>)> {
            let mut trades: Vec<TradeRow> = Vec::new();
            let mut codes: Vec<u32> = Vec::new();
            let hint = ops.len().unwrap_or(0);
            codes.reserve(hint);
            for item in ops.try_iter()? {
                let item = item?;
                let t = item
                    .downcast::<PyTuple>()
                    .map_err(|_| PyTypeError::new_err("op must be a tuple"))?;
                let n = t.len();
                let int = |i: usize| -> PyResult<i64> { t.get_item(i)?.extract::<i64>() };
                let bad = || PyValueError::new_err("malformed op tuple");
                let op = if n == 0 { return Err(bad()) } else { int(0)? };
                match op {
                    0 => {
                        if !(5..=7).contains(&n) {
                            return Err(bad());
                        }
                        let id = int(1)?;
                        let buy = int(2)? != 0;
                        let pv = t.get_item(3)?;
                        let price = if pv.is_none() {
                            None
                        } else {
                            Some(pv.extract::<i64>()?)
                        };
                        let qty = int(4)?;
                        let tif = if n > 5 { int(5)? } else { 0 };
                        if !(0..=i64::from(book::FOK)).contains(&tif) {
                            return Err(PyValueError::new_err("unknown time-in-force code"));
                        }
                        let post_only = n > 6 && int(6)? != 0;
                        check_units(price, qty)?;
                        self.fills.clear();
                        let out = self.inner.submit(
                            id,
                            buy,
                            price,
                            qty,
                            tif as u8,
                            post_only,
                            &mut self.fills,
                        );
                        for f in &self.fills {
                            trades.push((id, f.maker_id, f.price, f.lots, buy));
                        }
                        codes.push(u32::from(out.reason) * 8 + u32::from(out.status));
                    }
                    1 => {
                        if n != 2 {
                            return Err(bad());
                        }
                        let code = if self.inner.cancel(int(1)?) {
                            u32::from(book::CANCELLED)
                        } else {
                            u32::from(book::R_UNKNOWN) * 8 + u32::from(book::REJECTED)
                        };
                        codes.push(code);
                    }
                    2 => {
                        if n != 3 {
                            return Err(bad());
                        }
                        let (id, qty) = (int(1)?, int(2)?);
                        check_units(None, qty)?;
                        let (ok, reason) = self.inner.modify(id, qty);
                        let status = if ok { book::ACCEPTED } else { book::REJECTED };
                        codes.push(u32::from(reason) * 8 + u32::from(status));
                    }
                    _ => return Err(PyValueError::new_err("unknown op code")),
                }
            }
            Ok((trades, codes))
        }
    }

    /// Clear a call auction: `(price, volume, fills, imbalance, reference)`.
    ///
    /// `bids`/`asks` are `(id, quantity, price|None)` tuples in arrival order; fills are
    /// `(bid_id, ask_id, price, quantity)`.
    #[pyfunction]
    #[pyo3(signature = (bids, asks, reference, tick=None, floor=None, ceiling=None, market_only_shift=false))]
    #[allow(clippy::type_complexity)]
    fn uncross(
        bids: Vec<(i64, i64, Option<i64>)>,
        asks: Vec<(i64, i64, Option<i64>)>,
        reference: i64,
        tick: Option<i64>,
        floor: Option<i64>,
        ceiling: Option<i64>,
        market_only_shift: bool,
    ) -> PyResult<(Option<i64>, i64, Vec<(i64, i64, i64, i64)>, i64, i64)> {
        let params = Params {
            tick,
            floor,
            ceiling,
            market_only_shift,
        };
        let r = auction::uncross(&to_orders(bids)?, &to_orders(asks)?, reference, params)
            .map_err(value_err)?;
        let fills = r
            .fills
            .iter()
            .map(|f| (f.bid_id, f.ask_id, f.price, f.quantity))
            .collect();
        Ok((r.price, r.volume, fills, r.imbalance, r.reference))
    }

    /// Projected `(price, volume, imbalance)` without allocating fills.
    #[pyfunction]
    #[pyo3(signature = (bids, asks, reference, tick=None, floor=None, ceiling=None, market_only_shift=false))]
    fn indicative(
        bids: Vec<(i64, i64, Option<i64>)>,
        asks: Vec<(i64, i64, Option<i64>)>,
        reference: i64,
        tick: Option<i64>,
        floor: Option<i64>,
        ceiling: Option<i64>,
        market_only_shift: bool,
    ) -> PyResult<(Option<i64>, i64, i64)> {
        let params = Params {
            tick,
            floor,
            ceiling,
            market_only_shift,
        };
        let r = auction::indicative(&to_orders(bids)?, &to_orders(asks)?, reference, params)
            .map_err(value_err)?;
        Ok((r.price, r.volume, r.imbalance))
    }

    #[pymodule]
    fn vietquant_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
        m.add_class::<NativeBook>()?;
        m.add_class::<crate::hft_py::HftCore>()?;
        m.add_class::<crate::quote_py::NativeHotPath>()?;
        m.add_function(wrap_pyfunction!(uncross, m)?)?;
        m.add_function(wrap_pyfunction!(indicative, m)?)?;
        m.add("REASONS", PyTuple::new(m.py(), book::REASONS)?)?;
        m.add("VERSION", env!("CARGO_PKG_VERSION"))?;
        m.add("PROTOCOL", crate::PROTOCOL)?;
        Ok(())
    }
}
