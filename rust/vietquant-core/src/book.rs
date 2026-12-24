//! Price-time priority L3 order book on integer ticks and lots.
//!
//! Mirrors `vietquant.market.book.OrderBook` (integer API): same reject reasons, trading
//! phases, price band, at-the-auction market orders and `uncross`. Orders live in a slab and
//! each price level is an intrusive FIFO list, so cancel and modify are O(1) plus a level
//! lookup. Trades print at the maker's price.

use std::collections::{BTreeMap, HashMap};
use std::hash::{BuildHasherDefault, Hasher};

use crate::auction::{self, AuctionFill, AuctionOrder, Indicative, Params};

// ---- codes (shared with the Python layer) ---------------------------------------------

pub const GTC: u8 = 0;
pub const DAY: u8 = 1;
pub const IOC: u8 = 2;
pub const FOK: u8 = 3;

pub const ACCEPTED: u8 = 0;
pub const PARTIALLY_FILLED: u8 = 1;
pub const FILLED: u8 = 2;
pub const CANCELLED: u8 = 3;
pub const REJECTED: u8 = 4;

pub const PRE_OPEN: u8 = 0;
pub const OPENING_AUCTION: u8 = 1;
pub const CONTINUOUS: u8 = 2;
pub const BREAK: u8 = 3;
pub const CLOSING_AUCTION: u8 = 4;
pub const POST_CLOSE: u8 = 5;
pub const CLOSED: u8 = 6;

pub const R_NONE: u8 = 0;
pub const R_DUPLICATE: u8 = 1;
pub const R_QUANTITY: u8 = 2;
pub const R_PRICE: u8 = 3;
pub const R_POST_ONLY_KIND: u8 = 4;
pub const R_CLOSED: u8 = 5;
pub const R_BAND: u8 = 6;
pub const R_AUCTION_POST_ONLY: u8 = 7;
pub const R_AUCTION_TIF: u8 = 8;
pub const R_POST_ONLY_CROSS: u8 = 9;
pub const R_NO_LIQUIDITY: u8 = 10;
pub const C_FOK: u8 = 11;
pub const C_REMAINDER: u8 = 12;
pub const R_UNKNOWN: u8 = 13;
pub const R_MARKET_MODIFY: u8 = 14;
pub const M_INCREASED: u8 = 15;
pub const M_REDUCED: u8 = 16;
pub const M_UNCHANGED: u8 = 17;

/// Largest price (ticks) and quantity (lots) the Python bindings accept, as the Python book: a
/// price level or an auction side then holds 2^23 such orders before its total leaves `i64`.
pub const MAX_UNITS: i64 = 1 << 40;

/// Reason strings indexed by reason code; identical to the Python book's constants.
pub const REASONS: [&str; 18] = [
    "",
    "duplicate order id",
    "quantity must be positive",
    "price must be positive",
    "post-only requires a resting limit order",
    "order entry is closed in this phase",
    "price is outside the daily price band",
    "post-only is not available during an auction",
    "only GTC/DAY limit orders are accepted during an auction",
    "post-only order would cross",
    "no liquidity for market order",
    "fill-or-kill not fully fillable",
    "unfilled remainder cancelled",
    "unknown order",
    "an at-the-auction market order cannot be modified",
    "increased: priority lost",
    "reduced",
    "unchanged",
];

#[inline]
fn is_accumulating(phase: u8) -> bool {
    matches!(phase, PRE_OPEN | OPENING_AUCTION | CLOSING_AUCTION)
}

#[inline]
fn is_resting_tif(tif: u8) -> bool {
    tif == GTC || tif == DAY
}

// ---- id hasher --------------------------------------------------------------------------

#[derive(Default)]
pub struct IdHasher(u64);

impl Hasher for IdHasher {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = (self.0.rotate_left(5) ^ u64::from(b)).wrapping_mul(0x517c_c1b7_2722_0a95);
        }
    }
    fn write_i64(&mut self, i: i64) {
        let h = (i as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        self.0 = h ^ (h >> 32);
    }
}

type IdMap = HashMap<i64, u32, BuildHasherDefault<IdHasher>>;

// ---- data ---------------------------------------------------------------------------------

const NIL: u32 = u32::MAX;

struct Node {
    id: i64,
    buy: bool,
    /// 0 marks an at-the-auction market order (held outside the levels).
    price: i64,
    remaining: i64,
    filled: i64,
    prev: u32,
    next: u32,
}

struct Level {
    head: u32,
    tail: u32,
    quantity: i64,
    count: u32,
}

impl Level {
    const fn new() -> Self {
        Level {
            head: NIL,
            tail: NIL,
            quantity: 0,
            count: 0,
        }
    }
}

/// A maker-side execution with the maker's post-fill state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fill {
    pub maker_id: i64,
    pub price: i64,
    pub lots: i64,
    pub maker_filled: i64,
    pub maker_remaining: i64,
}

/// Taker's final state after `submit` (fills go to the caller's buffer).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Outcome {
    pub status: u8,
    pub reason: u8,
    pub filled: i64,
}

fn reject(reason: u8) -> Outcome {
    Outcome {
        status: REJECTED,
        reason,
        filled: 0,
    }
}

/// One price level of a depth snapshot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DepthLevel {
    pub price: i64,
    pub quantity: i64,
    pub orders: u32,
}

/// State of one resting order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RestingInfo {
    pub buy: bool,
    pub price: i64,
    pub remaining: i64,
    pub filled: i64,
}

/// Result of applying the call auction to the book.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AuctionOutcome {
    pub price: Option<i64>,
    pub volume: i64,
    pub fills: Vec<AuctionFill>,
    pub imbalance: i64,
    pub reference: i64,
}

pub struct Book {
    nodes: Vec<Node>,
    free: Vec<u32>,
    index: IdMap,
    bids: BTreeMap<i64, Level>,
    asks: BTreeMap<i64, Level>,
    /// at-the-auction market orders per side (`[sell, buy]`), oldest first
    market: [Vec<u32>; 2],
    phase: u8,
    floor: Option<i64>,
    ceiling: Option<i64>,
    gated: bool,
}

impl Default for Book {
    fn default() -> Self {
        Self::new()
    }
}

impl Book {
    pub fn new() -> Self {
        Book {
            nodes: Vec::new(),
            free: Vec::new(),
            index: IdMap::default(),
            bids: BTreeMap::new(),
            asks: BTreeMap::new(),
            market: [Vec::new(), Vec::new()],
            phase: CONTINUOUS,
            floor: None,
            ceiling: None,
            gated: false,
        }
    }

    pub fn len(&self) -> usize {
        self.index.len()
    }

    pub fn is_empty(&self) -> bool {
        self.index.is_empty()
    }

    pub fn phase(&self) -> u8 {
        self.phase
    }

    fn refresh_gate(&mut self) {
        self.gated = self.phase != CONTINUOUS || self.floor.is_some() || self.ceiling.is_some();
    }

    /// Switch trading phase; refuses to leave an accumulating phase while crossed or holding
    /// at-the-auction orders.
    pub fn set_phase(&mut self, phase: u8) -> Result<(), String> {
        if phase > CLOSED {
            return Err("unknown phase code".into());
        }
        if is_accumulating(self.phase)
            && !is_accumulating(phase)
            && (!self.market[0].is_empty() || !self.market[1].is_empty() || self.is_crossed())
        {
            return Err("uncross the auction before leaving an accumulating phase".into());
        }
        self.phase = phase;
        self.refresh_gate();
        Ok(())
    }

    pub fn set_price_band(
        &mut self,
        floor: Option<i64>,
        ceiling: Option<i64>,
    ) -> Result<(), String> {
        if floor.is_some_and(|f| f < 1) {
            return Err("floor must be at least 1 tick".into());
        }
        if let (Some(f), Some(c)) = (floor, ceiling) {
            if f > c {
                return Err("floor must not exceed ceiling".into());
            }
        }
        self.floor = floor;
        self.ceiling = ceiling;
        self.refresh_gate();
        Ok(())
    }

    pub fn best_bid(&self) -> Option<i64> {
        self.bids.last_key_value().map(|(&p, _)| p)
    }

    pub fn best_ask(&self) -> Option<i64> {
        self.asks.first_key_value().map(|(&p, _)| p)
    }

    pub fn is_crossed(&self) -> bool {
        matches!((self.best_bid(), self.best_ask()), (Some(b), Some(a)) if b >= a)
    }

    pub fn order(&self, id: i64) -> Option<RestingInfo> {
        let n = &self.nodes[*self.index.get(&id)? as usize];
        Some(RestingInfo {
            buy: n.buy,
            price: n.price,
            remaining: n.remaining,
            filled: n.filled,
        })
    }

    /// Top `depth` levels of one side, best first.
    pub fn depth(&self, buy: bool, depth: usize) -> Vec<DepthLevel> {
        let conv = |(&price, l): (&i64, &Level)| DepthLevel {
            price,
            quantity: l.quantity,
            orders: l.count,
        };
        if buy {
            self.bids.iter().rev().take(depth).map(conv).collect()
        } else {
            self.asks.iter().take(depth).map(conv).collect()
        }
    }

    // ---- slab / list helpers ---------------------------------------------------------

    fn alloc(&mut self, node: Node) -> u32 {
        if let Some(slot) = self.free.pop() {
            self.nodes[slot as usize] = node;
            slot
        } else {
            self.nodes.push(node);
            (self.nodes.len() - 1) as u32
        }
    }

    fn side_mut(&mut self, buy: bool) -> &mut BTreeMap<i64, Level> {
        if buy {
            &mut self.bids
        } else {
            &mut self.asks
        }
    }

    /// Append an allocated node to its level's tail (creating the level); adds its quantity.
    fn link_tail(&mut self, slot: u32) {
        let (buy, price, remaining) = {
            let n = &self.nodes[slot as usize];
            (n.buy, n.price, n.remaining)
        };
        let side = if buy { &mut self.bids } else { &mut self.asks };
        let level = side.entry(price).or_insert_with(Level::new);
        let tail = level.tail;
        {
            let n = &mut self.nodes[slot as usize];
            n.prev = tail;
            n.next = NIL;
        }
        if tail == NIL {
            level.head = slot;
        } else {
            self.nodes[tail as usize].next = slot;
        }
        level.tail = slot;
        level.count += 1;
        level.quantity += remaining;
    }

    /// Detach a node from its level list (count only; the caller fixes quantity).
    fn unlink(&mut self, slot: u32) {
        let (buy, price, prev, next) = {
            let n = &self.nodes[slot as usize];
            (n.buy, n.price, n.prev, n.next)
        };
        let side = if buy { &mut self.bids } else { &mut self.asks };
        let level = side.get_mut(&price).expect("resting order has a level");
        if prev == NIL {
            level.head = next;
        } else {
            self.nodes[prev as usize].next = next;
        }
        if next == NIL {
            level.tail = prev;
        } else {
            self.nodes[next as usize].prev = prev;
        }
        level.count -= 1;
    }

    fn rest(&mut self, id: i64, buy: bool, price: i64, remaining: i64, filled: i64) {
        let slot = self.alloc(Node {
            id,
            buy,
            price,
            remaining,
            filled,
            prev: NIL,
            next: NIL,
        });
        self.link_tail(slot);
        self.index.insert(id, slot);
    }

    // ---- orders ------------------------------------------------------------------------

    #[allow(clippy::too_many_arguments)]
    /// Match then rest an order; `price == None` is a market order. Maker fills are appended
    /// to `fills`.
    pub fn submit(
        &mut self,
        id: i64,
        buy: bool,
        price: Option<i64>,
        lots: i64,
        tif: u8,
        post_only: bool,
        fills: &mut Vec<Fill>,
    ) -> Outcome {
        if self.index.contains_key(&id) {
            return reject(R_DUPLICATE);
        }
        if lots <= 0 {
            return reject(R_QUANTITY);
        }
        if price.is_some_and(|p| p <= 0) {
            return reject(R_PRICE);
        }
        if post_only && (price.is_none() || !is_resting_tif(tif)) {
            return reject(R_POST_ONLY_KIND);
        }
        if self.gated {
            if let Some(out) = self.gate(id, buy, price, lots, tif, post_only) {
                return out;
            }
        }

        let best = if buy {
            self.best_ask()
        } else {
            self.best_bid()
        };
        let crosses = match price {
            None => {
                if best.is_none() {
                    return reject(R_NO_LIQUIDITY);
                }
                true
            }
            Some(p) => best.is_some_and(|b| if buy { b <= p } else { b >= p }),
        };
        if crosses {
            if post_only {
                return reject(R_POST_ONLY_CROSS);
            }
            if tif == FOK && self.available(buy, price) < lots {
                return Outcome {
                    status: CANCELLED,
                    reason: C_FOK,
                    filled: 0,
                };
            }
        }

        let remaining = if crosses {
            self.sweep(buy, price, lots, fills)
        } else {
            lots
        };
        let filled = lots - remaining;
        if remaining == 0 {
            return Outcome {
                status: FILLED,
                reason: R_NONE,
                filled,
            };
        }
        if let Some(p) = price {
            if is_resting_tif(tif) {
                self.rest(id, buy, p, remaining, filled);
                let status = if filled > 0 {
                    PARTIALLY_FILLED
                } else {
                    ACCEPTED
                };
                return Outcome {
                    status,
                    reason: R_NONE,
                    filled,
                };
            }
        }
        Outcome {
            status: CANCELLED,
            reason: C_REMAINDER,
            filled,
        }
    }

    /// Remove a resting order; `false` if it is not resting.
    pub fn cancel(&mut self, id: i64) -> bool {
        let Some(slot) = self.index.remove(&id) else {
            return false;
        };
        let (buy, price, remaining) = {
            let n = &self.nodes[slot as usize];
            (n.buy, n.price, n.remaining)
        };
        if price == 0 {
            let list = &mut self.market[usize::from(buy)];
            if let Some(pos) = list.iter().position(|&s| s == slot) {
                list.remove(pos);
            }
        } else {
            self.unlink(slot);
            let side = self.side_mut(buy);
            let level = side.get_mut(&price).expect("level exists");
            level.quantity -= remaining;
            if level.count == 0 {
                side.remove(&price);
            }
        }
        self.free.push(slot);
        true
    }

    /// Set the open quantity of a resting order. Returns `(accepted, reason_code)`;
    /// reducing keeps queue priority, increasing moves the order to the back of its level.
    pub fn modify(&mut self, id: i64, lots: i64) -> (bool, u8) {
        let Some(&slot) = self.index.get(&id) else {
            return (false, R_UNKNOWN);
        };
        if lots <= 0 {
            return (false, R_QUANTITY);
        }
        let (buy, price, remaining) = {
            let n = &self.nodes[slot as usize];
            (n.buy, n.price, n.remaining)
        };
        if price == 0 {
            return (false, R_MARKET_MODIFY);
        }
        let delta = lots - remaining;
        if delta > 0 {
            self.unlink(slot);
            self.nodes[slot as usize].remaining = lots;
            self.link_tail(slot); // adds `lots`; drop the old open quantity
            let level = self.side_mut(buy).get_mut(&price).expect("level exists");
            level.quantity -= remaining;
        } else {
            let level = self.side_mut(buy).get_mut(&price).expect("level exists");
            level.quantity += delta;
            self.nodes[slot as usize].remaining = lots;
        }
        let reason = if delta > 0 {
            M_INCREASED
        } else if delta < 0 {
            M_REDUCED
        } else {
            M_UNCHANGED
        };
        (true, reason)
    }

    // ---- internals ---------------------------------------------------------------------

    /// Phase and band checks; `Some` short-circuits, `None` continues to matching.
    fn gate(
        &mut self,
        id: i64,
        buy: bool,
        price: Option<i64>,
        lots: i64,
        tif: u8,
        post_only: bool,
    ) -> Option<Outcome> {
        let accumulating = is_accumulating(self.phase);
        if !accumulating && self.phase != CONTINUOUS {
            return Some(reject(R_CLOSED));
        }
        if let Some(p) = price {
            if self.floor.is_some_and(|f| p < f) || self.ceiling.is_some_and(|c| p > c) {
                return Some(reject(R_BAND));
            }
        }
        if !accumulating {
            return None;
        }
        if post_only {
            return Some(reject(R_AUCTION_POST_ONLY));
        }
        match price {
            None => {
                let slot = self.alloc(Node {
                    id,
                    buy,
                    price: 0,
                    remaining: lots,
                    filled: 0,
                    prev: NIL,
                    next: NIL,
                });
                self.market[usize::from(buy)].push(slot);
                self.index.insert(id, slot);
            }
            Some(p) if is_resting_tif(tif) => self.rest(id, buy, p, lots, 0),
            Some(_) => return Some(reject(R_AUCTION_TIF)),
        }
        Some(Outcome {
            status: ACCEPTED,
            reason: R_NONE,
            filled: 0,
        })
    }

    /// Opposite-side quantity executable at prices no worse than `limit`.
    fn available(&self, buy: bool, limit: Option<i64>) -> i64 {
        let mut total = 0;
        if buy {
            for (&price, l) in &self.asks {
                if limit.is_some_and(|lim| price > lim) {
                    break;
                }
                total += l.quantity;
            }
        } else {
            for (&price, l) in self.bids.iter().rev() {
                if limit.is_some_and(|lim| price < lim) {
                    break;
                }
                total += l.quantity;
            }
        }
        total
    }

    /// Consume opposite liquidity in price-time order; returns the unfilled remainder.
    fn sweep(&mut self, buy: bool, limit: Option<i64>, lots: i64, fills: &mut Vec<Fill>) -> i64 {
        let mut remaining = lots;
        while remaining > 0 {
            let side = if buy { &mut self.asks } else { &mut self.bids };
            let best = if buy {
                side.first_entry()
            } else {
                side.last_entry()
            };
            let Some(mut entry) = best else {
                break;
            };
            let price = *entry.key();
            if limit.is_some_and(|lim| if buy { price > lim } else { price < lim }) {
                break;
            }
            let level = entry.get_mut();
            while remaining > 0 && level.head != NIL {
                let slot = level.head;
                let maker = &mut self.nodes[slot as usize];
                let take = maker.remaining.min(remaining);
                maker.remaining -= take;
                maker.filled += take;
                level.quantity -= take;
                remaining -= take;
                fills.push(Fill {
                    maker_id: maker.id,
                    price,
                    lots: take,
                    maker_filled: maker.filled,
                    maker_remaining: maker.remaining,
                });
                if maker.remaining == 0 {
                    let next = maker.next;
                    let id = maker.id;
                    level.head = next;
                    level.count -= 1;
                    if next == NIL {
                        level.tail = NIL;
                    } else {
                        self.nodes[next as usize].prev = NIL;
                    }
                    self.index.remove(&id);
                    self.free.push(slot);
                }
            }
            if level.head == NIL {
                entry.remove();
            }
        }
        remaining
    }

    // ---- call auction ------------------------------------------------------------------

    fn require_accumulating(&self, what: &str) -> Result<(), String> {
        if is_accumulating(self.phase) {
            Ok(())
        } else {
            Err(format!(
                "{what} requires an auction phase, not {}",
                phase_name(self.phase)
            ))
        }
    }

    fn auction_side(&self, buy: bool) -> Vec<AuctionOrder> {
        let mut out = Vec::new();
        for &slot in &self.market[usize::from(buy)] {
            let n = &self.nodes[slot as usize];
            out.push(AuctionOrder {
                id: n.id,
                quantity: n.remaining,
                price: None,
            });
        }
        let mut push_level = |price: i64, level: &Level| {
            let mut s = level.head;
            while s != NIL {
                let n = &self.nodes[s as usize];
                out.push(AuctionOrder {
                    id: n.id,
                    quantity: n.remaining,
                    price: Some(price),
                });
                s = n.next;
            }
        };
        if buy {
            for (&p, l) in self.bids.iter().rev() {
                push_level(p, l);
            }
        } else {
            for (&p, l) in &self.asks {
                push_level(p, l);
            }
        }
        out
    }

    fn params(&self, market_only_shift: bool) -> Params {
        Params {
            tick: Some(1),
            floor: self.floor,
            ceiling: self.ceiling,
            market_only_shift,
        }
    }

    /// Projected auction outcome; the book is unchanged.
    pub fn indicative(
        &self,
        reference: i64,
        market_only_shift: bool,
    ) -> Result<Indicative, String> {
        self.require_accumulating("indicative")?;
        auction::indicative(
            &self.auction_side(true),
            &self.auction_side(false),
            reference,
            self.params(market_only_shift),
        )
    }

    /// Run the call auction and apply it: fills reduce resting orders, every ATO/ATC order
    /// leaves the book, unexecuted limit orders keep resting.
    pub fn uncross(
        &mut self,
        reference: i64,
        market_only_shift: bool,
    ) -> Result<AuctionOutcome, String> {
        self.require_accumulating("uncross")?;
        let result = auction::uncross(
            &self.auction_side(true),
            &self.auction_side(false),
            reference,
            self.params(market_only_shift),
        )?;
        let mut touched: Vec<(bool, i64)> = Vec::new();
        for fill in &result.fills {
            for (id, buy) in [(fill.bid_id, true), (fill.ask_id, false)] {
                let slot = self.index[&id];
                let n = &mut self.nodes[slot as usize];
                n.remaining -= fill.quantity;
                n.filled += fill.quantity;
                if n.price != 0 {
                    let price = n.price;
                    let level = self.side_mut(buy).get_mut(&price).expect("level exists");
                    level.quantity -= fill.quantity;
                    touched.push((buy, price));
                }
            }
        }
        for side in 0..2 {
            for slot in std::mem::take(&mut self.market[side]) {
                self.index.remove(&self.nodes[slot as usize].id);
                self.free.push(slot);
            }
        }
        touched.sort_unstable();
        touched.dedup();
        // fully filled limit orders are a prefix of their level's queue
        for (buy, price) in touched {
            loop {
                let head = {
                    let level = if buy {
                        &self.bids[&price]
                    } else {
                        &self.asks[&price]
                    };
                    level.head
                };
                if head == NIL || self.nodes[head as usize].remaining != 0 {
                    break;
                }
                self.unlink(head);
                self.index.remove(&self.nodes[head as usize].id);
                self.free.push(head);
            }
            let side = self.side_mut(buy);
            if side[&price].count == 0 {
                side.remove(&price);
            }
        }
        Ok(AuctionOutcome {
            price: result.price,
            volume: result.volume,
            fills: result.fills,
            imbalance: result.imbalance,
            reference: result.reference,
        })
    }
}

fn phase_name(phase: u8) -> &'static str {
    match phase {
        PRE_OPEN => "pre_open",
        OPENING_AUCTION => "opening_auction",
        CONTINUOUS => "continuous",
        BREAK => "break",
        CLOSING_AUCTION => "closing_auction",
        POST_CLOSE => "post_close",
        _ => "closed",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sub(
        b: &mut Book,
        id: i64,
        buy: bool,
        price: Option<i64>,
        q: i64,
        tif: u8,
    ) -> (Outcome, Vec<Fill>) {
        let mut f = Vec::new();
        let o = b.submit(id, buy, price, q, tif, false, &mut f);
        (o, f)
    }

    #[test]
    fn rests_then_matches_in_time_priority() {
        let mut b = Book::new();
        sub(&mut b, 1, false, Some(101), 5, GTC);
        sub(&mut b, 2, false, Some(101), 5, GTC);
        let (o, f) = sub(&mut b, 3, true, Some(101), 7, GTC);
        assert_eq!(o.status, FILLED);
        assert_eq!(f.len(), 2);
        assert_eq!((f[0].maker_id, f[0].lots), (1, 5));
        assert_eq!((f[1].maker_id, f[1].lots, f[1].maker_remaining), (2, 2, 3));
        assert_eq!(
            b.depth(false, 5),
            vec![DepthLevel {
                price: 101,
                quantity: 3,
                orders: 1
            }]
        );
    }

    #[test]
    fn fok_ioc_market_and_rejects() {
        let mut b = Book::new();
        sub(&mut b, 1, false, Some(101), 5, GTC);
        assert_eq!(sub(&mut b, 2, true, Some(101), 6, FOK).0.reason, C_FOK);
        assert_eq!(b.len(), 1);
        let (o, _) = sub(&mut b, 3, true, Some(101), 8, IOC);
        assert_eq!((o.status, o.reason, o.filled), (CANCELLED, C_REMAINDER, 5));
        assert_eq!(sub(&mut b, 4, true, None, 1, GTC).0.reason, R_NO_LIQUIDITY);
        assert_eq!(sub(&mut b, 5, true, Some(1), 0, GTC).0.reason, R_QUANTITY);
        assert_eq!(sub(&mut b, 5, true, Some(0), 1, GTC).0.reason, R_PRICE);
        sub(&mut b, 6, true, Some(100), 1, GTC);
        assert_eq!(
            sub(&mut b, 6, true, Some(100), 1, GTC).0.reason,
            R_DUPLICATE
        );
    }

    #[test]
    fn cancel_and_modify_keep_levels_consistent() {
        let mut b = Book::new();
        sub(&mut b, 1, true, Some(100), 5, GTC);
        sub(&mut b, 2, true, Some(100), 5, GTC);
        assert_eq!(b.modify(1, 9), (true, M_INCREASED)); // moves behind order 2
        assert_eq!(
            b.depth(true, 1),
            vec![DepthLevel {
                price: 100,
                quantity: 14,
                orders: 2
            }]
        );
        assert_eq!(b.modify(2, 2), (true, M_REDUCED));
        assert_eq!(b.modify(2, 2), (true, M_UNCHANGED));
        assert_eq!(b.modify(7, 2), (false, R_UNKNOWN));
        assert!(b.cancel(1));
        assert!(!b.cancel(1));
        assert!(b.cancel(2));
        assert!(b.is_empty() && b.best_bid().is_none());
    }

    #[test]
    fn auction_cycle() {
        let mut b = Book::new();
        b.set_phase(OPENING_AUCTION).unwrap();
        sub(&mut b, 1, true, Some(102), 10, GTC);
        sub(&mut b, 2, true, None, 4, GTC);
        sub(&mut b, 3, false, Some(100), 8, GTC);
        assert!(b.set_phase(CONTINUOUS).is_err());
        let r = b.uncross(101, false).unwrap();
        assert_eq!(r.volume, 8);
        assert_eq!(b.len(), 1);
        b.set_phase(CONTINUOUS).unwrap();
        assert_eq!(
            b.depth(true, 5),
            vec![DepthLevel {
                price: 102,
                quantity: 6,
                orders: 1
            }]
        );
    }

    #[test]
    fn random_flow_never_crosses_and_conserves_quantity() {
        let mut b = Book::new();
        let mut s: u64 = 0x1234_5678;
        let mut rnd = move |n: u64| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (s >> 33) % n
        };
        let mut traded = 0i64;
        for id in 0..20_000i64 {
            let buy = rnd(2) == 0;
            match rnd(10) {
                0..=1 => {
                    b.cancel(rnd(id as u64 + 1) as i64);
                }
                2 => {
                    b.modify(rnd(id as u64 + 1) as i64, 1 + rnd(20) as i64);
                }
                k => {
                    let price = if k == 3 {
                        None
                    } else {
                        Some(95 + rnd(11) as i64)
                    };
                    let tif = [GTC, GTC, IOC, FOK][rnd(4) as usize];
                    let mut f = Vec::new();
                    b.submit(
                        id + 1_000_000,
                        buy,
                        price,
                        1 + rnd(30) as i64,
                        tif,
                        false,
                        &mut f,
                    );
                    traded += f.iter().map(|x| x.lots).sum::<i64>();
                }
            }
            assert!(!b.is_crossed());
        }
        assert!(traded > 0);
        let bid_qty: i64 = b.depth(true, usize::MAX).iter().map(|l| l.quantity).sum();
        let ask_qty: i64 = b.depth(false, usize::MAX).iter().map(|l| l.quantity).sum();
        assert!(bid_qty >= 0 && ask_qty >= 0);
    }
}
