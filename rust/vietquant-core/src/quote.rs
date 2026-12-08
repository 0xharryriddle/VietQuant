//! Sans-IO quoting hot path: L2 book, signals, GLFT-style quote decision and order throttling.
//!
//! Everything is integer arithmetic, so the pure-Python reference
//! (`vietquant.hft.hotpath.PyHotPath`) and this core give identical intents.
//!
//! * prices are ticks, sizes are lots, time is nanoseconds passed in by the caller;
//! * signals and quote offsets are fixed point with [`SCALE`] = 1e6 (a *parts-per-million*
//!   coefficient is a value divided by [`SCALE`]); every division floors (`div_euclid` by a
//!   positive divisor), as Python's `//`, and intermediates are `i128`;
//! * one event in, zero or more [`Intent`]s out, appended to a caller-owned vector, so a warm
//!   core allocates nothing per event.
//!
//! Model (see `docs/hot-path.md`): the book is L2 (absolute size per level, size 0 deletes);
//! best-level order-flow imbalance (Cont-Kukanov-Stoikov) is smoothed by an event-time EWMA;
//! the fair price is the micro-price `mid + spread * sum_k c_k I^k` (`I` the queue imbalance,
//! default `c = (1/2)` gives the size-weighted mid) plus the OFI and trade-flow terms; quotes are
//! `fair -/+ (half_spread +/- skew * inventory)` rounded away from the fair price and kept
//! passive; one live order per side is placed, replaced or cancelled under a minimum requote
//! interval, an order-rate cap and a minimum price change.

pub const SCALE: i128 = 1_000_000;
/// Largest accepted price, size and parameter magnitude (`2^40`; `2^50` for fixed-point values).
pub const MAX_PRICE: i64 = 1 << 40;
pub const MAX_QTY: i64 = 1 << 40;
pub const MAX_FIXED: i64 = 1 << 50;
const MAX_INVENTORY: i64 = 1 << 62;
const NEVER: i64 = i64::MIN / 2;

pub const PLACE: u8 = 1;
pub const CANCEL: u8 = 2;
pub const REPLACE: u8 = 3;

pub const BID: i64 = 1;
pub const ASK: i64 = -1;

// feed event kinds (vietquant.hft.events)
pub const DEPTH: i64 = 1;
pub const SNAPSHOT: i64 = 2;
pub const CLEAR: i64 = 3;
pub const TRADE: i64 = 4;

/// An order instruction.  `PLACE`: new order `cid`.  `CANCEL`: cancel live order `cid`.
/// `REPLACE`: cancel `old_cid` and place `cid` (same side) at `price` / `qty`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Intent {
    pub kind: u8,
    pub side: i8,
    pub cid: u64,
    pub old_cid: u64,
    pub price: i64,
    pub qty: i64,
}

#[derive(Clone, Debug)]
pub struct Config {
    /// Micro-price polynomial coefficients `c_1..c_n` in [`SCALE`] units (1 to 8).
    pub micro_coefs: Vec<i64>,
    /// OFI EWMA weight in `(0, SCALE]`.
    pub ofi_alpha: i64,
    /// Ticks per lot of smoothed OFI added to the fair price, [`SCALE`] units.
    pub ofi_coef: i64,
    /// Trade-flow EWMA weight in `(0, SCALE]`.
    pub flow_alpha: i64,
    /// Ticks per lot of smoothed signed trade flow added to the fair price, [`SCALE`] units.
    pub flow_coef: i64,
    /// Quote half-spread in ticks, [`SCALE`] units.
    pub half_spread: i64,
    /// Inventory skew in ticks per lot, [`SCALE`] units.
    pub skew: i64,
    /// Quote size in lots.
    pub order_lots: i64,
    /// Inventory bound in lots: a side that would pass it is not quoted.
    pub max_inventory: i64,
    /// Minimum time between two actions on the same side.
    pub min_requote_ns: i64,
    /// Placements and replacements allowed per second (cancels are never held back).
    pub max_orders_per_sec: usize,
    /// A live quote is replaced only when the target price moved by at least this many ticks.
    pub min_price_change: i64,
    /// First client id; ids count up by one per place or replace.
    pub first_cid: u64,
    /// Levels kept per side; the farthest level is dropped past this.
    pub max_levels: usize,
}

impl Config {
    pub fn validate(&self) -> Result<(), &'static str> {
        let fixed = |v: i64| v.unsigned_abs() <= MAX_FIXED as u64;
        if self.micro_coefs.is_empty() || self.micro_coefs.len() > 8 {
            return Err("micro_coefs must have 1 to 8 entries");
        }
        if !self.micro_coefs.iter().all(|&c| fixed(c))
            || !fixed(self.ofi_coef)
            || !fixed(self.flow_coef)
            || !fixed(self.skew)
        {
            return Err("fixed-point parameter out of range");
        }
        if !(1..=SCALE as i64).contains(&self.ofi_alpha)
            || !(1..=SCALE as i64).contains(&self.flow_alpha)
        {
            return Err("alpha must be in 1..=1_000_000");
        }
        if !(0..=MAX_FIXED).contains(&self.half_spread) {
            return Err("half_spread must be in 0..=2^50");
        }
        if !(1..=MAX_QTY).contains(&self.order_lots) {
            return Err("order_lots must be in 1..=2^40");
        }
        if !(0..=MAX_QTY).contains(&self.max_inventory) {
            return Err("max_inventory must be in 0..=2^40");
        }
        if self.min_requote_ns < 0 {
            return Err("min_requote_ns must not be negative");
        }
        if self.max_orders_per_sec < 1 || self.max_orders_per_sec > 1 << 20 {
            return Err("max_orders_per_sec must be in 1..=2^20");
        }
        if !(1..=MAX_PRICE).contains(&self.min_price_change) {
            return Err("min_price_change must be in 1..=2^40");
        }
        if self.max_levels < 2 || self.max_levels > 1 << 20 {
            return Err("max_levels must be in 2..=2^20");
        }
        if self.first_cid == 0 || self.first_cid > 1 << 62 {
            return Err("first_cid must be in 1..=2^62");
        }
        Ok(())
    }
}

/// One side of the book: parallel arrays sorted ascending by `key = sign * price`, best last.
struct Side {
    sign: i64,
    keys: Vec<i64>,
    qtys: Vec<i64>,
}

impl Side {
    fn new(sign: i64, cap: usize) -> Self {
        Side {
            sign,
            keys: Vec::with_capacity(cap + 1),
            qtys: Vec::with_capacity(cap + 1),
        }
    }

    fn set(&mut self, price: i64, qty: i64, max_levels: usize) {
        let key = self.sign * price;
        match self.keys.binary_search(&key) {
            Ok(i) => {
                if qty == 0 {
                    self.keys.remove(i);
                    self.qtys.remove(i);
                } else {
                    self.qtys[i] = qty;
                }
            }
            Err(i) => {
                if qty > 0 {
                    self.keys.insert(i, key);
                    self.qtys.insert(i, qty);
                    if self.keys.len() > max_levels {
                        self.keys.remove(0);
                        self.qtys.remove(0);
                    }
                }
            }
        }
    }

    fn best(&self) -> Option<(i64, i64)> {
        let n = self.keys.len();
        if n == 0 {
            None
        } else {
            Some((self.sign * self.keys[n - 1], self.qtys[n - 1]))
        }
    }

    fn clear(&mut self) {
        self.keys.clear();
        self.qtys.clear();
    }
}

#[derive(Clone, Copy)]
struct Live {
    cid: u64,
    price: i64,
    qty: i64,
}

type Top = (i64, i64, i64, i64); // best bid, its size, best ask, its size

/// Event counters, for diagnostics.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Stats {
    pub events: u64,
    pub places: u64,
    pub cancels: u64,
    pub replaces: u64,
    pub throttled: u64,
}

pub struct QuoteCore {
    cfg: Config,
    bids: Side,
    asks: Side,
    now: i64,
    top: Option<Top>,
    ofi_last: i64,
    ofi_ewma: i128,
    flow_ewma: i128,
    inventory: i64,
    live: [Option<Live>; 2], // [bid, ask]
    last_action: [i64; 2],
    ring: Vec<i64>,
    head: usize,
    next_cid: u64,
    dirty: bool,
    blocked: bool,
    stats: Stats,
}

fn floor_div(a: i128, b: i128) -> i128 {
    a.div_euclid(b)
}

fn ceil_div(a: i128, b: i128) -> i128 {
    -(-a).div_euclid(b)
}

fn check_side(side: i64) -> Result<(), &'static str> {
    if side == BID || side == ASK {
        Ok(())
    } else {
        Err("side must be 1 or -1")
    }
}

fn check_price(price: i64) -> Result<(), &'static str> {
    if (1..=MAX_PRICE).contains(&price) {
        Ok(())
    } else {
        Err("price must be in 1..=2^40")
    }
}

fn check_qty(qty: i64, min: i64) -> Result<(), &'static str> {
    if (min..=MAX_QTY).contains(&qty) {
        Ok(())
    } else if min == 0 {
        Err("qty must be in 0..=2^40")
    } else {
        Err("qty must be in 1..=2^40")
    }
}

impl QuoteCore {
    pub fn new(cfg: Config) -> Result<Self, &'static str> {
        cfg.validate()?;
        let levels = cfg.max_levels;
        Ok(QuoteCore {
            bids: Side::new(1, levels),
            asks: Side::new(-1, levels),
            now: i64::MIN,
            top: None,
            ofi_last: 0,
            ofi_ewma: 0,
            flow_ewma: 0,
            inventory: 0,
            live: [None, None],
            last_action: [NEVER, NEVER],
            ring: vec![NEVER; cfg.max_orders_per_sec],
            head: 0,
            next_cid: cfg.first_cid,
            dirty: false,
            blocked: false,
            stats: Stats::default(),
            cfg,
        })
    }

    pub fn config(&self) -> &Config {
        &self.cfg
    }

    pub fn inventory(&self) -> i64 {
        self.inventory
    }

    pub fn stats(&self) -> Stats {
        self.stats
    }

    pub fn best_bid(&self) -> Option<(i64, i64)> {
        self.bids.best()
    }

    pub fn best_ask(&self) -> Option<(i64, i64)> {
        self.asks.best()
    }

    /// `(price, qty)` of the live bid and ask quotes with their client ids.
    pub fn live(&self, side: i64) -> Option<(u64, i64, i64)> {
        self.live[Self::slot(side)].map(|l| (l.cid, l.price, l.qty))
    }

    /// `(last OFI, OFI EWMA, trade-flow EWMA)`, the EWMAs in [`SCALE`] units.
    pub fn signals(&self) -> (i64, i128, i128) {
        (self.ofi_last, self.ofi_ewma, self.flow_ewma)
    }

    /// Micro-price plus signal terms, in ticks * [`SCALE`]; `None` unless both sides are quoted.
    pub fn fair(&self) -> Option<i128> {
        let (bp, bq) = self.bids.best()?;
        let (ap, aq) = self.asks.best()?;
        Some(self.fair_fp(bp, bq, ap, aq))
    }

    fn slot(side: i64) -> usize {
        if side == BID {
            0
        } else {
            1
        }
    }

    fn advance(&mut self, now: i64) {
        if now > self.now {
            self.now = now;
        }
    }

    pub fn on_depth(
        &mut self,
        now: i64,
        side: i64,
        price: i64,
        qty: i64,
        out: &mut Vec<Intent>,
    ) -> Result<(), &'static str> {
        check_side(side)?;
        check_price(price)?;
        check_qty(qty, 0)?;
        self.advance(now);
        self.stats.events += 1;
        let max = self.cfg.max_levels;
        if side == BID {
            self.bids.set(price, qty, max);
        } else {
            self.asks.set(price, qty, max);
        }
        self.update_top();
        self.decide(false, out);
        Ok(())
    }

    /// Drop one side (`1` bids, `-1` asks) or both (`0`).
    pub fn on_clear(
        &mut self,
        now: i64,
        side: i64,
        out: &mut Vec<Intent>,
    ) -> Result<(), &'static str> {
        if side != 0 {
            check_side(side)?;
        }
        self.advance(now);
        self.stats.events += 1;
        if side >= 0 {
            self.bids.clear();
        }
        if side <= 0 {
            self.asks.clear();
        }
        self.update_top();
        self.decide(false, out);
        Ok(())
    }

    pub fn on_trade(
        &mut self,
        now: i64,
        aggressor: i64,
        price: i64,
        qty: i64,
        out: &mut Vec<Intent>,
    ) -> Result<(), &'static str> {
        check_side(aggressor)?;
        check_price(price)?;
        check_qty(qty, 1)?;
        self.advance(now);
        self.stats.events += 1;
        let x = i128::from(aggressor) * i128::from(qty) * SCALE;
        let alpha = i128::from(self.cfg.flow_alpha);
        self.flow_ewma += floor_div((x - self.flow_ewma) * alpha, SCALE);
        if self.cfg.flow_coef != 0 {
            self.dirty = true;
        }
        self.decide(false, out);
        Ok(())
    }

    /// Our order `cid` on `side` (`1` bought, `-1` sold) executed `qty` lots at `price`.
    pub fn on_fill(
        &mut self,
        now: i64,
        side: i64,
        cid: u64,
        price: i64,
        qty: i64,
        out: &mut Vec<Intent>,
    ) -> Result<(), &'static str> {
        check_side(side)?;
        check_price(price)?;
        check_qty(qty, 1)?;
        let inventory = self.inventory + side * qty;
        if inventory.abs() > MAX_INVENTORY {
            return Err("inventory out of range");
        }
        self.advance(now);
        self.stats.events += 1;
        self.inventory = inventory;
        let slot = Self::slot(side);
        if let Some(l) = &mut self.live[slot] {
            if l.cid == cid {
                l.qty -= qty;
                if l.qty <= 0 {
                    self.live[slot] = None;
                }
            }
        }
        self.dirty = true;
        self.decide(false, out);
        Ok(())
    }

    /// The venue closed order `cid` (cancel acknowledged, rejected or expired).
    pub fn on_closed(&mut self, now: i64, cid: u64, out: &mut Vec<Intent>) {
        self.advance(now);
        self.stats.events += 1;
        for live in &mut self.live {
            if live.is_some_and(|l| l.cid == cid) {
                *live = None;
            }
        }
        self.dirty = true;
        self.decide(false, out);
    }

    /// Re-evaluate at `now`: releases quotes the throttles held back.
    pub fn on_timer(&mut self, now: i64, out: &mut Vec<Intent>) {
        self.advance(now);
        self.stats.events += 1;
        self.decide(true, out);
    }

    /// One feed row `(kind, exch_ts, local_ts, side, price, qty, order_id)`; rows without a local
    /// timestamp (`local_ts < 0`) are not seen by the strategy side and are skipped.
    pub fn on_event(&mut self, ev: &[i64; 7], out: &mut Vec<Intent>) -> Result<(), &'static str> {
        let local = ev[2];
        if local < 0 {
            return Ok(());
        }
        match ev[0] {
            DEPTH | SNAPSHOT => self.on_depth(local, ev[3], ev[4], ev[5], out),
            CLEAR => self.on_clear(local, ev[3], out),
            TRADE => self.on_trade(local, ev[3], ev[4], ev[5], out),
            _ => Err("unsupported event kind"),
        }
    }

    fn update_top(&mut self) {
        let new = match (self.bids.best(), self.asks.best()) {
            (Some((bp, bq)), Some((ap, aq))) => Some((bp, bq, ap, aq)),
            _ => None,
        };
        if new != self.top {
            if let (Some((pb, pbq, pa, paq)), Some((nb, nbq, na, naq))) = (self.top, new) {
                let e = (if nb >= pb { nbq } else { 0 }) - (if nb <= pb { pbq } else { 0 })
                    + (if na >= pa { paq } else { 0 })
                    - (if na <= pa { naq } else { 0 });
                self.ofi_last = e;
                let alpha = i128::from(self.cfg.ofi_alpha);
                let x = i128::from(e) * SCALE;
                self.ofi_ewma += floor_div((x - self.ofi_ewma) * alpha, SCALE);
            }
            self.top = new;
            self.dirty = true;
        }
    }

    fn fair_fp(&self, bp: i64, bq: i64, ap: i64, aq: i64) -> i128 {
        let spread = i128::from(ap) - i128::from(bp);
        let total = i128::from(bq) + i128::from(aq);
        let imb = floor_div((i128::from(bq) - i128::from(aq)) * SCALE, total);
        let mut power = imb;
        let mut acc = 0i128;
        for &c in &self.cfg.micro_coefs {
            acc += floor_div(i128::from(c) * power, SCALE);
            power = floor_div(power * imb, SCALE);
        }
        let mid = (i128::from(bp) + i128::from(ap)) * (SCALE / 2);
        mid + spread * acc
            + floor_div(i128::from(self.cfg.ofi_coef) * self.ofi_ewma, SCALE)
            + floor_div(i128::from(self.cfg.flow_coef) * self.flow_ewma, SCALE)
    }

    /// Target `(price, qty)` per side, or `None` for no quote.
    fn targets(&self) -> [Option<(i64, i64)>; 2] {
        let (Some((bp, bq)), Some((ap, aq))) = (self.bids.best(), self.asks.best()) else {
            return [None, None];
        };
        if bp >= ap {
            return [None, None];
        }
        let fair = self.fair_fp(bp, bq, ap, aq);
        let inv = i128::from(self.inventory);
        let half = i128::from(self.cfg.half_spread);
        let skew = i128::from(self.cfg.skew) * inv;
        let mut bid = floor_div(fair - (half + skew), SCALE);
        let mut ask = ceil_div(fair + (half - skew), SCALE);
        bid = bid.min(i128::from(ap) - 1);
        ask = ask.max(i128::from(bp) + 1);
        if bid >= ask {
            ask = bid + 1;
        }
        let room = i128::from(self.cfg.max_inventory);
        let lots = i128::from(self.cfg.order_lots);
        let bid_qty = lots.min(room - inv);
        let ask_qty = lots.min(room + inv);
        let valid = |p: i128, q: i128| {
            if q > 0 && (1..=i128::from(MAX_PRICE)).contains(&p) {
                Some((p as i64, q as i64))
            } else {
                None
            }
        };
        [valid(bid, bid_qty), valid(ask, ask_qty)]
    }

    fn allowed(&self, slot: usize) -> bool {
        self.now.saturating_sub(self.last_action[slot]) >= self.cfg.min_requote_ns
            && self.now.saturating_sub(self.ring[self.head]) >= 1_000_000_000
    }

    fn record(&mut self, slot: usize) {
        self.last_action[slot] = self.now;
        self.ring[self.head] = self.now;
        self.head += 1;
        if self.head == self.ring.len() {
            self.head = 0;
        }
    }

    fn decide(&mut self, force: bool, out: &mut Vec<Intent>) {
        if !(force || self.dirty || self.blocked) {
            return;
        }
        self.dirty = false;
        self.blocked = false;
        let targets = self.targets();
        for (slot, target) in targets.into_iter().enumerate() {
            let side: i64 = if slot == 0 { BID } else { ASK };
            match (self.live[slot], target) {
                (None, None) => {}
                (Some(l), None) => {
                    out.push(Intent {
                        kind: CANCEL,
                        side: side as i8,
                        cid: l.cid,
                        old_cid: 0,
                        price: l.price,
                        qty: l.qty,
                    });
                    self.stats.cancels += 1;
                    self.live[slot] = None;
                    self.record(slot);
                }
                (None, Some((price, qty))) => {
                    if self.allowed(slot) {
                        let cid = self.take_cid();
                        out.push(Intent {
                            kind: PLACE,
                            side: side as i8,
                            cid,
                            old_cid: 0,
                            price,
                            qty,
                        });
                        self.stats.places += 1;
                        self.live[slot] = Some(Live { cid, price, qty });
                        self.record(slot);
                    } else {
                        self.hold();
                    }
                }
                (Some(l), Some((price, qty))) => {
                    let moved = (price - l.price).abs() >= self.cfg.min_price_change;
                    if moved || l.qty > qty {
                        if self.allowed(slot) {
                            let cid = self.take_cid();
                            out.push(Intent {
                                kind: REPLACE,
                                side: side as i8,
                                cid,
                                old_cid: l.cid,
                                price,
                                qty,
                            });
                            self.stats.replaces += 1;
                            self.live[slot] = Some(Live { cid, price, qty });
                            self.record(slot);
                        } else {
                            self.hold();
                        }
                    }
                }
            }
        }
    }

    fn hold(&mut self) {
        self.blocked = true;
        self.stats.throttled += 1;
    }

    fn take_cid(&mut self) -> u64 {
        let cid = self.next_cid;
        self.next_cid += 1;
        cid
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg() -> Config {
        Config {
            micro_coefs: vec![500_000],
            ofi_alpha: 500_000,
            ofi_coef: 0,
            flow_alpha: 500_000,
            flow_coef: 0,
            half_spread: 1_000_000,
            skew: 100_000,
            order_lots: 5,
            max_inventory: 10,
            min_requote_ns: 1_000,
            max_orders_per_sec: 4,
            min_price_change: 2,
            first_cid: 1,
            max_levels: 8,
        }
    }

    fn book(core: &mut QuoteCore, now: i64, out: &mut Vec<Intent>) {
        for (side, price, qty) in [(BID, 100, 10), (ASK, 104, 10)] {
            core.on_depth(now, side, price, qty, out).unwrap();
        }
    }

    #[test]
    fn weighted_mid_is_the_default_micro_price() {
        let mut core = QuoteCore::new(cfg()).unwrap();
        let mut out = Vec::new();
        core.on_depth(0, BID, 100, 30, &mut out).unwrap();
        core.on_depth(0, ASK, 104, 10, &mut out).unwrap();
        // (100 * 10 + 104 * 30) / 40 = 103
        assert_eq!(core.fair(), Some(103 * SCALE));
    }

    #[test]
    fn places_both_sides_then_throttles_and_replaces() {
        let mut core = QuoteCore::new(cfg()).unwrap();
        let mut out = Vec::new();
        book(&mut core, 0, &mut out);
        assert_eq!(out.len(), 2);
        assert_eq!(
            (out[0].kind, out[0].side, out[0].price, out[0].qty),
            (PLACE, 1, 101, 5)
        );
        assert_eq!(
            (out[1].kind, out[1].side, out[1].price, out[1].qty),
            (PLACE, -1, 103, 5)
        );
        // the bid improves by a tick: the target moves less than min_price_change, nothing
        out.clear();
        core.on_depth(10_000, BID, 101, 10, &mut out).unwrap();
        assert!(out.is_empty());
        // the market moves up by five ticks: both quotes are replaced
        core.on_depth(20_000, ASK, 109, 10, &mut out).unwrap();
        core.on_depth(20_000, ASK, 104, 0, &mut out).unwrap();
        core.on_depth(20_000, BID, 106, 10, &mut out).unwrap();
        assert!(!out.is_empty() && out.iter().all(|i| i.kind == REPLACE));
        assert_eq!(out[0].old_cid, 1);
        assert_eq!(core.stats().replaces as usize, out.len());
        let (cid, price, _) = core.live(BID).unwrap();
        assert!(cid > 2 && price >= 104);
    }

    #[test]
    fn requote_interval_holds_then_timer_releases() {
        let mut core = QuoteCore::new(cfg()).unwrap();
        let mut out = Vec::new();
        book(&mut core, 0, &mut out);
        out.clear();
        core.on_depth(100, ASK, 112, 10, &mut out).unwrap();
        core.on_depth(100, ASK, 104, 0, &mut out).unwrap();
        assert!(out.is_empty()); // 100 ns < 1 000 ns since the last action
        core.on_timer(500, &mut out);
        assert!(out.is_empty());
        core.on_timer(1_000, &mut out);
        assert_eq!(out.len(), 2);
        assert!(out.iter().all(|i| i.kind == REPLACE));
    }

    #[test]
    fn rate_cap_blocks_placements_but_not_cancels() {
        let mut c = cfg();
        c.min_requote_ns = 0;
        c.max_orders_per_sec = 2;
        let mut core = QuoteCore::new(c).unwrap();
        let mut out = Vec::new();
        book(&mut core, 0, &mut out);
        assert_eq!(out.len(), 2);
        out.clear();
        core.on_depth(1, ASK, 112, 10, &mut out).unwrap();
        core.on_depth(1, ASK, 104, 0, &mut out).unwrap();
        assert!(out.is_empty()); // two actions already inside the last second
        assert!(core.stats().throttled > 0);
        core.on_clear(2, 0, &mut out).unwrap(); // the book is gone: cancel both at once
        assert_eq!(out.iter().filter(|i| i.kind == CANCEL).count(), 2);
        out.clear();
        core.on_timer(1_000_000_001, &mut out);
        assert!(out.is_empty()); // no book, nothing to quote
    }

    #[test]
    fn inventory_bound_removes_a_side() {
        let mut c = cfg();
        c.min_requote_ns = 0;
        let mut core = QuoteCore::new(c).unwrap();
        let mut out = Vec::new();
        book(&mut core, 0, &mut out);
        out.clear();
        // the bid (cid 1, 5 lots) fills: long 5, a new bid of 5 is placed
        core.on_fill(1_000_000_000, BID, 1, 101, 5, &mut out)
            .unwrap();
        assert_eq!(core.inventory(), 5);
        assert_eq!(out.len(), 1);
        assert_eq!((out[0].kind, out[0].side, out[0].qty), (PLACE, 1, 5));
        // that one fills too: long 10 is the bound, no more bids
        out.clear();
        let cid = out_cid(&core);
        core.on_fill(1_000_000_001, BID, cid, 101, 5, &mut out)
            .unwrap();
        assert_eq!(core.inventory(), 10);
        assert!(core.live(BID).is_none());
        assert!(out.iter().all(|i| i.side != 1));
    }

    fn out_cid(core: &QuoteCore) -> u64 {
        core.live(BID).unwrap().0
    }

    #[test]
    fn ofi_follows_the_cont_kukanov_stoikov_rule() {
        let mut core = QuoteCore::new(cfg()).unwrap();
        let mut out = Vec::new();
        book(&mut core, 0, &mut out);
        // bid size 10 -> 14 at the same price: e = +4
        core.on_depth(1, BID, 100, 14, &mut out).unwrap();
        assert_eq!(core.signals().0, 4);
        // ask price improves 104 -> 103 with size 7: e = -7
        core.on_depth(2, ASK, 103, 7, &mut out).unwrap();
        assert_eq!(core.signals().0, -7);
        // the best bid (14) is pulled and 99 (size 3) becomes best: e = -14
        core.on_depth(3, BID, 99, 3, &mut out).unwrap();
        core.on_depth(3, BID, 100, 0, &mut out).unwrap();
        assert_eq!(core.signals().0, -14);
    }

    #[test]
    fn rejects_bad_input() {
        let mut core = QuoteCore::new(cfg()).unwrap();
        let mut out = Vec::new();
        assert!(core.on_depth(0, 2, 100, 1, &mut out).is_err());
        assert!(core.on_depth(0, BID, 0, 1, &mut out).is_err());
        assert!(core.on_depth(0, BID, 100, -1, &mut out).is_err());
        assert!(core.on_trade(0, BID, 100, 0, &mut out).is_err());
        assert!(core.on_event(&[8, 0, 0, 1, 1, 1, 0], &mut out).is_err());
        let mut bad = cfg();
        bad.max_orders_per_sec = 0;
        assert!(QuoteCore::new(bad).is_err());
    }

    #[test]
    fn level_cap_drops_the_farthest_level() {
        let mut c = cfg();
        c.max_levels = 3;
        let mut core = QuoteCore::new(c).unwrap();
        let mut out = Vec::new();
        for p in [100, 99, 98, 97] {
            core.on_depth(0, BID, p, 1, &mut out).unwrap();
        }
        assert_eq!(core.bids.keys, vec![98, 99, 100]);
    }
}
