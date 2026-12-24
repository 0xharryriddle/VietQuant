//! Native replay core of `vietquant.hft`: a line-by-line port of `hft/engine.py`, `hft/depth.py`,
//! `hft/queue.py` and `hft/exchange.py` for market-by-price feeds.
//!
//! Scope: depth/snapshot/clear/trade events on both clocks, RiskAverse / Front / StrictCross and
//! probabilistic (power, power2, power3, log, log2) queue models, `NoPartialFill` and
//! `PartialFill` (with the optional liquidity cap), and constant entry/response latency.
//! Market-by-order feeds, other queue models and other latency models stay in Python.
//!
//! The Python engine is the reference.  Every rule here mirrors it, including its quirks, and all
//! floating-point queue arithmetic is evaluated in the same order so results are bit-identical.
//! The strategy-facing state (local orders, fees, cash) lives in Python; this core emits flat
//! records (responses, exchange fills, equity samples, order-log rows, last trades) that the
//! Python side applies in order.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BinaryHeap, HashMap, VecDeque};
use std::hash::{BuildHasherDefault, Hasher};

pub const NO_ASK: i64 = 1 << 62;
pub const NO_BID: i64 = 0;
const INF: i64 = 1 << 62;
const NONE_SLOT: usize = usize::MAX;

// feed event kinds (vietquant.hft.events)
pub const DEPTH: u8 = 1;
pub const SNAPSHOT: u8 = 2;
pub const CLEAR: u8 = 3;
pub const TRADE: u8 = 4;

// time in force / order type
pub const GTC: u8 = 0;
pub const GTX: u8 = 1;
pub const IOC: u8 = 2;
pub const FOK: u8 = 3;
pub const LIMIT: u8 = 0;
pub const MARKET: u8 = 1;

// order status (vietquant.hft.orders.Status)
pub const S_NONE: u8 = 0;
pub const S_NEW: u8 = 1;
pub const S_EXPIRED: u8 = 2;
pub const S_FILLED: u8 = 3;
pub const S_CANCELED: u8 = 4;
pub const S_PARTIAL: u8 = 5;
pub const S_REJECTED: u8 = 6;

// request actions and response kinds
pub const A_NEW: u8 = 0;
pub const A_CANCEL: u8 = 1;
pub const A_MODIFY: u8 = 2;
pub const R_ACK: i64 = 0;
pub const R_FILL: i64 = 1;
pub const R_REQ_REJECT: i64 = 2;

// reason codes (index into REASONS)
pub const REASONS: [&str; 8] = [
    "",
    "rejected on entry",
    "duplicate order id",
    "no liquidity for market order",
    "post-only order would cross",
    "not marketable",
    "fill-or-kill not fully fillable",
    "remainder not executable",
];
const RE_ENTRY: u8 = 1;
const RE_DUP: u8 = 2;
const RE_NO_LIQ: u8 = 3;
const RE_POST_ONLY: u8 = 4;
const RE_NOT_MKT: u8 = 5;
const RE_FOK: u8 = 6;
const RE_REMAINDER: u8 = 7;

/// Stride of one response record handed to Python.
pub const RESP_STRIDE: usize = 15;
/// Stride of one exchange-side record (fill or equity sample).
pub const XREC_STRIDE: usize = 7;
pub const XREC_FILL: i64 = 0;
pub const XREC_MID: i64 = 1;
pub const XREC_SAMPLE: i64 = 2;

type Resp = [i64; RESP_STRIDE];
/// `(order_id, side, price, qty, exec_qty, status, local_ts, exch_ts, rest_ts, first_fill_ts,
/// final_ts, front0)`, the Python `order_log` row.
pub type LogRow = (i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, i64, f64);

// ---- hashing ------------------------------------------------------------------------------

#[derive(Default, Clone, Copy)]
pub struct Fx(u64);

impl Hasher for Fx {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = (self.0.rotate_left(5) ^ u64::from(b)).wrapping_mul(0x517c_c1b7_2722_0a95);
        }
    }
    fn write_i64(&mut self, i: i64) {
        self.0 = (self.0.rotate_left(5) ^ (i as u64)).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
}

type FxMap<V> = HashMap<i64, V, BuildHasherDefault<Fx>>;

// ---- market-impact overlay -----------------------------------------------------------------

/// `hft/impact.py::ImpactModel`: `recovery_ns < 0` means no timed return; `decay` is `decay_ns`.
#[derive(Clone, Copy, Debug)]
pub struct ImpactCfg {
    pub consume: bool,
    pub recovery_ns: i64,
    pub shift: f64,
    pub decay: f64,
    pub visible: bool,
}

#[derive(Clone, Copy, Debug)]
struct ImpEntry {
    expiry: i64,
    side: i64,
    px: i64,
    qty: i64,
    gen: u64,
}

const LN2_HI: f64 = 0.693_147_180_369_123_8;
const LN2_LO: f64 = 1.908_214_929_270_587_7e-10;
const INV_LN2: f64 = std::f64::consts::LOG2_E;

/// `hft/impact.py::exp_neg`: `exp(-x)` from IEEE `+ - * /` only, bit-identical to the Python.
pub fn exp_neg(x: f64) -> f64 {
    if x <= 0.0 {
        return 1.0;
    }
    if x > 700.0 {
        return 0.0;
    }
    let k = (x * INV_LN2 + 0.5).floor() as i64;
    let kf = k as f64;
    let r = (x - kf * LN2_HI) - kf * LN2_LO;
    let mut p = 1.0;
    for n in (1..=18).rev() {
        p = 1.0 + (-r / (n as f64)) * p;
    }
    p * f64::from_bits(((1023 - k) as u64) << 52)
}

// ---- queue models ---------------------------------------------------------------------------

/// Probability that a size decrease happened behind the order (`hft/queue.py`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ProbFn {
    Power(f64),
    Power2(f64),
    Power3(f64),
    Log,
    Log2,
}

/// Rust `f64::min` as `hft/queue.py::_fmin`: a NaN operand yields the other one, and on a tie the
/// second operand is returned.
fn fmin(a: f64, b: f64) -> f64 {
    if a.is_nan() {
        return b;
    }
    if b.is_nan() {
        return a;
    }
    if a < b {
        a
    } else {
        b
    }
}

fn ln1(x: f64) -> f64 {
    (1.0 + x).ln()
}

impl ProbFn {
    pub fn eval(self, f: f64, b: f64) -> f64 {
        match self {
            ProbFn::Power(n) => b.powf(n) / (b.powf(n) + f.powf(n)),
            ProbFn::Power2(n) => b.powf(n) / (b + f).powf(n),
            ProbFn::Power3(n) => 1.0 - (f / (f + b)).powf(n),
            ProbFn::Log => ln1(b) / (ln1(b) + ln1(f)),
            ProbFn::Log2 => ln1(b) / ln1(b + f),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Queue {
    RiskAverse,
    Front,
    Strict,
    Prob(ProbFn),
}

impl Queue {
    fn new_order(self, o: &mut Order, level_qty: i64) {
        match self {
            Queue::Front => {
                o.front = 0.0;
                o.front0 = 0.0;
            }
            Queue::Strict => {
                o.front = f64::INFINITY;
                o.front0 = f64::INFINITY;
            }
            _ => {
                o.front = level_qty as f64;
                o.front0 = o.front;
            }
        }
        o.cum_trade = 0.0;
    }

    fn on_trade(self, o: &mut Order, qty: i64) {
        match self {
            Queue::Strict => {}
            Queue::Prob(_) => {
                o.front -= qty as f64;
                o.cum_trade += qty as f64;
            }
            _ => o.front -= qty as f64,
        }
    }

    fn on_depth(self, o: &mut Order, prev: i64, new: i64) {
        match self {
            Queue::Front | Queue::Strict => {}
            Queue::RiskAverse => {
                if (new as f64) < o.front {
                    o.front = new as f64;
                }
            }
            Queue::Prob(prob) => {
                let chg = (prev - new) as f64 - o.cum_trade;
                o.cum_trade = 0.0;
                let front = o.front;
                if chg < 0.0 {
                    if (new as f64) < front {
                        o.front = new as f64;
                    }
                    return;
                }
                let back = prev as f64 - front;
                let mut p = prob.eval(front, back);
                if p.is_infinite() {
                    p = 1.0;
                }
                let est = front - (1.0 - p) * chg + fmin(back - p * chg, 0.0);
                o.front = fmin(est, new as f64);
            }
        }
    }

    /// hftbacktest `round(-front)` in lots, rounding half up.
    fn filled_lots(self, o: &Order) -> i64 {
        match self {
            Queue::Strict => 0,
            _ => (-o.front + 0.5).floor() as i64,
        }
    }
}

// ---- market-by-price book --------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct Depth {
    pub bids: BTreeMap<i64, i64>,
    pub asks: BTreeMap<i64, i64>,
    pub best_bid: i64,
    pub best_ask: i64,
}

impl Default for Depth {
    fn default() -> Self {
        Depth {
            bids: BTreeMap::new(),
            asks: BTreeMap::new(),
            best_bid: NO_BID,
            best_ask: NO_ASK,
        }
    }
}

impl Depth {
    /// Absolute level update (`qty <= 0` deletes); returns the previous size.  A bid at or above
    /// the best ask (or an ask at or below the best bid) purges the opposite levels it crosses.
    pub fn set_level(&mut self, side: i64, price: i64, qty: i64) -> i64 {
        if side > 0 {
            let prev = self.bids.get(&price).copied().unwrap_or(0);
            if qty > 0 {
                self.bids.insert(price, qty);
                if price > self.best_bid {
                    self.best_bid = price;
                }
                if price >= self.best_ask {
                    self.purge_asks(price);
                }
            } else if prev != 0 {
                self.bids.remove(&price);
                if price == self.best_bid {
                    self.best_bid = self.bids.keys().next_back().copied().unwrap_or(NO_BID);
                }
            }
            prev
        } else {
            let prev = self.asks.get(&price).copied().unwrap_or(0);
            if qty > 0 {
                self.asks.insert(price, qty);
                if price < self.best_ask {
                    self.best_ask = price;
                }
                if price <= self.best_bid {
                    self.purge_bids(price);
                }
            } else if prev != 0 {
                self.asks.remove(&price);
                if price == self.best_ask {
                    self.best_ask = self.asks.keys().next().copied().unwrap_or(NO_ASK);
                }
            }
            prev
        }
    }

    /// Delete asks at or below `price`.
    fn purge_asks(&mut self, price: i64) {
        let keep = self.asks.split_off(&(price + 1));
        self.asks = keep;
        self.best_ask = self.asks.keys().next().copied().unwrap_or(NO_ASK);
    }

    /// Delete bids at or above `price`.
    fn purge_bids(&mut self, price: i64) {
        let _ = self.bids.split_off(&price);
        self.best_bid = self.bids.keys().next_back().copied().unwrap_or(NO_BID);
    }

    pub fn clear(&mut self, side: i64) {
        if side >= 0 {
            self.bids.clear();
            self.best_bid = NO_BID;
        }
        if side <= 0 {
            self.asks.clear();
            self.best_ask = NO_ASK;
        }
    }

    /// Both sides non-empty (a mid price exists).
    pub fn has_both(&self) -> bool {
        !self.bids.is_empty() && !self.asks.is_empty()
    }

    pub fn qty_at(&self, side: i64, price: i64) -> i64 {
        let m = if side > 0 { &self.bids } else { &self.asks };
        m.get(&price).copied().unwrap_or(0)
    }

    /// Best-first `(price, qty)` pairs, at most `n`.
    pub fn levels(&self, side: i64, n: usize) -> Vec<(i64, i64)> {
        if side > 0 {
            self.bids
                .iter()
                .rev()
                .take(n)
                .map(|(&p, &q)| (p, q))
                .collect()
        } else {
            self.asks.iter().take(n).map(|(&p, &q)| (p, q)).collect()
        }
    }
}

// ---- orders and messages ---------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
pub struct Order {
    pub id: i64,
    pub side: i64,
    pub price: i64,
    pub qty: i64,
    pub leaves: i64,
    pub tif: u8,
    pub otype: u8,
    pub status: u8,
    pub exec_qty: i64,
    pub traded_value: i64,
    pub last_price: i64,
    pub last_qty: i64,
    pub last_maker: bool,
    pub local_ts: i64,
    pub exch_ts: i64,
    pub rest_ts: i64,
    pub first_fill_ts: i64,
    pub final_ts: i64,
    pub front: f64,
    pub cum_trade: f64,
    pub front0: f64,
    pub seq: i64,
    pub reason: u8,
    /// Slab slot while resting, else `NONE_SLOT`.
    slot: usize,
    /// Monotone resting stamp: time priority within a price.
    rest_seq: u64,
}

impl Order {
    pub fn new(
        id: i64,
        side: i64,
        price: i64,
        qty: i64,
        tif: u8,
        otype: u8,
        local_ts: i64,
    ) -> Self {
        Order {
            id,
            side,
            price,
            qty,
            leaves: qty,
            tif,
            otype,
            status: S_NONE,
            exec_qty: 0,
            traded_value: 0,
            last_price: 0,
            last_qty: 0,
            last_maker: false,
            local_ts,
            exch_ts: -1,
            rest_ts: -1,
            first_fill_ts: -1,
            final_ts: -1,
            front: 0.0,
            cum_trade: 0.0,
            front0: 0.0,
            seq: 0,
            reason: 0,
            slot: NONE_SLOT,
            rest_seq: 0,
        }
    }

    fn resp(&self, kind: i64) -> Resp {
        [
            kind,
            self.id,
            i64::from(self.status),
            self.leaves,
            self.exec_qty,
            self.traded_value,
            self.price,
            self.qty,
            self.last_price,
            self.last_qty,
            i64::from(self.last_maker),
            self.exch_ts,
            self.seq,
            i64::from(self.reason),
            self.side,
        ]
    }

    pub fn log_row(&self) -> LogRow {
        (
            self.id,
            self.side,
            self.price,
            self.qty,
            self.exec_qty,
            i64::from(self.status),
            self.local_ts,
            self.exch_ts,
            self.rest_ts,
            self.first_fill_ts,
            self.final_ts,
            self.front0,
        )
    }
}

struct ToExch {
    time: i64,
    seq: u64,
    action: u8,
    order: Order,
}

struct ToLocal {
    time: i64,
    seq: u64,
    resp: Resp,
}

macro_rules! min_heap_order {
    ($t:ty) => {
        impl PartialEq for $t {
            fn eq(&self, other: &Self) -> bool {
                self.time == other.time && self.seq == other.seq
            }
        }
        impl Eq for $t {}
        impl PartialOrd for $t {
            fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
                Some(self.cmp(other))
            }
        }
        impl Ord for $t {
            // reversed: `BinaryHeap` is a max-heap, we pop the earliest (time, seq)
            fn cmp(&self, other: &Self) -> Ordering {
                (other.time, other.seq).cmp(&(self.time, self.seq))
            }
        }
    };
}
min_heap_order!(ToExch);
min_heap_order!(ToLocal);

/// A visible-book adjustment due at `time` (`hft/impact.py`): `delta` lots at `(side, px)` made
/// on the exchange at `t_c`.
struct VisMsg {
    time: i64,
    seq: u64,
    side: i64,
    px: i64,
    delta: i64,
    t_c: i64,
}
min_heap_order!(VisMsg);

#[derive(Clone, Copy, Debug)]
pub struct Ev {
    pub ts: i64,
    pub kind: u8,
    pub side: i64,
    pub price: i64,
    pub qty: i64,
    /// The same event's timestamp on the other clock (`-1` if it has none).
    pub other: i64,
}

#[derive(Clone, Copy, Debug)]
pub struct Config {
    pub queue: Queue,
    pub partial: bool,
    pub cap: bool,
    pub entry_ns: i64,
    pub resp_ns: i64,
    pub record_interval: Option<i64>,
    pub impact: Option<ImpactCfg>,
}

/// Records produced since the last drain, in processing order.
#[derive(Default)]
pub struct Out {
    /// Responses reaching the strategy (`RESP_STRIDE` ints each).
    pub resps: Vec<i64>,
    /// Exchange fills and equity samples (`XREC_STRIDE` ints each).
    pub xrecs: Vec<i64>,
    pub logs: Vec<LogRow>,
    /// Local trade prints `(ts, aggressor, price, qty)`.
    pub trades: Vec<(i64, i64, i64, i64)>,
}

#[derive(Debug, Default, Clone, Copy)]
pub struct RunInfo {
    pub hit: bool,
    pub count: i64,
    /// Last local clock value set inside the run, or `-1` when it did not move.
    pub now: i64,
}

pub struct Core {
    cfg: Config,
    ex: Vec<Ev>,
    lc: Vec<Ev>,
    ie: usize,
    il: usize,
    pub x_depth: Depth,
    pub l_depth: Depth,
    to_exch: BinaryHeap<ToExch>,
    to_local: BinaryHeap<ToLocal>,
    seq: u64,
    rest_seq: u64,
    slab: Vec<Order>,
    free: Vec<usize>,
    by_id: FxMap<usize>,
    /// Resting buys keyed `(-price, rest_seq)`: iteration is best price first, then time.
    buys: BTreeMap<(i64, u64), usize>,
    /// Resting sells keyed `(price, rest_seq)`.
    sells: BTreeMap<(i64, u64), usize>,
    /// Whether the last finished order with this id was FILLED (cancel-race detection).
    x_final: FxMap<bool>,
    next_rec: i64,
    pub out: Out,
    pub cancel_rejects: i64,
    pub cancel_races_lost: i64,
    pub entry_count: i64,
    pub resp_count: i64,
    pub moved_x: i64,
    pub moved_l: i64,
    /// Exchange time of the latest depth, snapshot or clear event on the local clock (its local
    /// time when it carries no exchange stamp); `-1` before the first one.
    pub feed_ts: i64,
    scratch: Vec<usize>,
    /// Market-impact overlay: pending returns in expiry order, per-level generation, transient
    /// price displacement (ticks) as of `imp_t`.
    imp_q: VecDeque<ImpEntry>,
    imp_gen: HashMap<(i64, i64), u64>,
    imp_s: f64,
    imp_t: i64,
    vis_q: BinaryHeap<VisMsg>,
    vis_seq: u64,
    vis_lat: i64,
    vis_applied: HashMap<(i64, i64), Vec<(i64, i64)>>,
    vis_void: HashMap<(i64, i64), i64>,
    vis_void_side: HashMap<i64, i64>,
}

/// Stable time sort; returns how many adjacent inversions there were (as `split_timelines`).
fn sort_counting(v: &mut [Ev]) -> i64 {
    let moved = v.windows(2).filter(|w| w[0].ts > w[1].ts).count() as i64;
    if moved > 0 {
        v.sort_by_key(|e| e.ts);
    }
    moved
}

impl Core {
    /// `rows` are `(kind, exch_ts, local_ts, side, price, qty)`; kinds other than depth,
    /// snapshot, clear and trade are rejected by the caller.
    pub fn new(cfg: Config, rows: &[(u8, i64, i64, i64, i64, i64)]) -> Self {
        let mut ex: Vec<Ev> = Vec::new();
        let mut lc: Vec<Ev> = Vec::new();
        for &(kind, xt, lt, side, price, qty) in rows {
            if xt >= 0 {
                ex.push(Ev {
                    ts: xt,
                    kind,
                    side,
                    price,
                    qty,
                    other: lt,
                });
            }
            if lt >= 0 {
                lc.push(Ev {
                    ts: lt,
                    kind,
                    side,
                    price,
                    qty,
                    other: xt,
                });
            }
        }
        let moved_x = sort_counting(&mut ex);
        let moved_l = sort_counting(&mut lc);
        let next_rec = cfg.record_interval.map_or(INF, |step| {
            let first = ex
                .first()
                .map_or(INF, |e| e.ts)
                .min(lc.first().map_or(INF, |e| e.ts));
            let now = if first == INF { 0 } else { first };
            (now / step + 1) * step
        });
        Core {
            cfg,
            ex,
            lc,
            ie: 0,
            il: 0,
            x_depth: Depth::default(),
            l_depth: Depth::default(),
            to_exch: BinaryHeap::new(),
            to_local: BinaryHeap::new(),
            seq: 0,
            rest_seq: 0,
            slab: Vec::new(),
            free: Vec::new(),
            by_id: FxMap::default(),
            buys: BTreeMap::new(),
            sells: BTreeMap::new(),
            x_final: FxMap::default(),
            next_rec,
            out: Out::default(),
            cancel_rejects: 0,
            cancel_races_lost: 0,
            entry_count: 0,
            resp_count: 0,
            moved_x,
            moved_l,
            feed_ts: -1,
            scratch: Vec::new(),
            imp_q: VecDeque::new(),
            imp_gen: HashMap::new(),
            imp_s: 0.0,
            imp_t: 0,
            vis_q: BinaryHeap::new(),
            vis_seq: 0,
            vis_lat: 0,
            vis_applied: HashMap::new(),
            vis_void: HashMap::new(),
            vis_void_side: HashMap::new(),
        }
    }

    /// Earliest feed timestamp on either clock (`INF` for an empty tape).
    pub fn first_ts(&self) -> i64 {
        self.ex
            .first()
            .map_or(INF, |e| e.ts)
            .min(self.lc.first().map_or(INF, |e| e.ts))
    }

    /// Last feed timestamps `(exchange, local)`, `-1` when a clock has no events.
    pub fn last_ts(&self) -> (i64, i64) {
        (
            self.ex.last().map_or(-1, |e| e.ts),
            self.lc.last().map_or(-1, |e| e.ts),
        )
    }

    pub fn done(&self) -> bool {
        self.ie >= self.ex.len()
            && self.il >= self.lc.len()
            && self.to_exch.is_empty()
            && self.to_local.is_empty()
    }

    /// Resting exchange orders in resting order (the Python `x_orders` dict order).
    pub fn x_orders(&self) -> Vec<Order> {
        let mut v: Vec<Order> = self.by_id.values().map(|&i| self.slab[i]).collect();
        v.sort_by_key(|o| o.rest_seq);
        v
    }

    // ===================================================================================
    // strategy side
    // ===================================================================================

    /// Send a request at local time `now`.  `snap` carries id/side/price/qty/tif/otype/local_ts
    /// of the order (for cancels only the id matters, for modifies id, price and new total qty).
    /// Returns the order-log row of an order rejected on entry.
    pub fn send(&mut self, action: u8, now: i64, snap: Order) -> Option<LogRow> {
        self.seq += 1;
        let lat = self.cfg.entry_ns;
        if lat < 0 {
            let mut s = snap;
            s.seq = 1;
            let mut row = None;
            let kind = if action == A_NEW {
                s.status = S_REJECTED;
                s.reason = RE_ENTRY;
                s.final_ts = now - lat;
                row = Some(s.log_row());
                R_ACK
            } else {
                R_REQ_REJECT
            };
            self.to_local.push(ToLocal {
                time: now - lat,
                seq: self.seq,
                resp: s.resp(kind),
            });
            return row;
        }
        self.entry_count += 1;
        self.to_exch.push(ToExch {
            time: now + lat,
            seq: self.seq,
            action,
            order: snap,
        });
        None
    }

    // ===================================================================================
    // main loop
    // ===================================================================================

    pub fn run(&mut self, until: i64, stop_feed: bool, stop_resp: i64, stop_any: bool) -> RunInfo {
        let mut info = RunInfo {
            hit: false,
            count: 0,
            now: -1,
        };
        let nex = self.ex.len();
        let nlc = self.lc.len();
        loop {
            let a = if self.ie < nex {
                self.ex[self.ie].ts
            } else {
                INF
            };
            let b = self.to_exch.peek().map_or(INF, |m| m.time);
            let c = if self.il < nlc {
                self.lc[self.il].ts
            } else {
                INF
            };
            let d = self.to_local.peek().map_or(INF, |m| m.time);
            let r = self.imp_head();
            let v = self.vis_q.peek().map_or(INF, |x| x.time);
            let mut m = if a <= b { a } else { b };
            if c < m {
                m = c;
            }
            if d < m {
                m = d;
            }
            if r < m {
                m = r;
            }
            if v < m {
                m = v;
            }
            if m > until || m == INF {
                break;
            }
            if m >= self.next_rec {
                self.record_until(m);
            }
            if r == m {
                self.imp_restore(m);
            } else if a == m {
                let e = self.ex[self.ie];
                self.x_event(e);
                self.ie += 1;
                info.count += 1;
            } else if b == m {
                let msg = self.to_exch.pop().expect("peeked");
                self.x_request(msg.action, msg.order, m);
            } else if c == m {
                let e = self.lc[self.il];
                self.l_event(e);
                self.il += 1;
                info.count += 1;
                info.now = m;
                if stop_feed {
                    info.hit = true;
                    break;
                }
            } else if v == m {
                self.vis_apply();
            } else {
                let msg = self.to_local.pop().expect("peeked");
                info.now = m;
                let id = msg.resp[1];
                self.out.resps.extend_from_slice(&msg.resp);
                if stop_any || id == stop_resp {
                    info.hit = true;
                    break;
                }
            }
        }
        info
    }

    /// Emit the mid-price probe and every equity sample due up to `t`.
    pub fn record_until(&mut self, t: i64) {
        let d = &self.x_depth;
        let (bid, ask) = (d.best_bid, d.best_ask);
        let (has_bid, has_ask) = (i64::from(!d.bids.is_empty()), i64::from(!d.asks.is_empty()));
        self.out
            .xrecs
            .extend_from_slice(&[XREC_MID, bid, ask, has_bid, has_ask, 0, 0]);
        if let Some(step) = self.cfg.record_interval {
            while self.next_rec <= t {
                self.out
                    .xrecs
                    .extend_from_slice(&[XREC_SAMPLE, self.next_rec, 0, 0, 0, 0, 0]);
                self.next_rec += step;
            }
        }
    }

    // ===================================================================================
    // local side
    // ===================================================================================

    fn l_event(&mut self, e: Ev) {
        let vis = self.cfg.impact.is_some_and(|c| c.visible);
        match e.kind {
            DEPTH | SNAPSHOT => {
                self.l_depth.set_level(e.side, e.price, e.qty);
                self.feed_ts = if e.other >= 0 { e.other } else { e.ts };
                if vis {
                    self.vis_feed(e.side, e.price, e.other, e.qty);
                }
            }
            TRADE => self.out.trades.push((e.ts, e.side, e.price, e.qty)),
            CLEAR => {
                self.l_depth.clear(e.side);
                self.feed_ts = if e.other >= 0 { e.other } else { e.ts };
                if vis {
                    self.vis_clear(e.side, e.other);
                }
            }
            _ => {}
        }
    }

    // ---- visible depletion (`hft/impact.py`) -------------------------------------------------

    /// Schedule a visible-book adjustment one feed latency after the exchange change.
    fn vis_add(&mut self, ts: i64, side: i64, px: i64, delta: i64) {
        self.vis_seq += 1;
        let lat = self.vis_lat.max(0);
        self.vis_q.push(VisMsg {
            time: ts + lat,
            seq: self.vis_seq,
            side,
            px,
            delta,
            t_c: ts,
        });
    }

    fn vis_apply(&mut self) {
        let m = self.vis_q.pop().expect("peeked");
        let key = (m.side, m.px);
        let void = self
            .vis_void
            .get(&key)
            .copied()
            .unwrap_or(-1)
            .max(self.vis_void_side.get(&m.side).copied().unwrap_or(-1));
        if self.vis_q.is_empty() {
            self.vis_void.clear();
            self.vis_void_side.clear();
        }
        if m.t_c < void {
            return;
        }
        let d = &self.l_depth;
        if m.delta > 0 {
            let crossed = if m.side > 0 {
                d.best_ask <= m.px
            } else {
                d.best_bid >= m.px
            };
            if crossed {
                return; // the visible feed moved the other side through the level
            }
        }
        let new = d.qty_at(m.side, m.px) + m.delta;
        self.l_depth.set_level(m.side, m.px, new.max(0));
        self.vis_applied
            .entry(key)
            .or_default()
            .push((m.t_c, m.delta));
    }

    /// A local feed update of one level: drop adjustments the exchange voided at `tx`.
    fn vis_feed(&mut self, side: i64, px: i64, tx: i64, qty: i64) {
        let key = (side, px);
        if tx >= 0 && !self.vis_q.is_empty() && tx > self.vis_void.get(&key).copied().unwrap_or(-1)
        {
            self.vis_void.insert(key, tx);
        }
        let Some(lst) = self.vis_applied.get_mut(&key) else {
            return;
        };
        lst.retain(|x| tx < 0 || x.0 >= tx);
        if lst.is_empty() {
            self.vis_applied.remove(&key);
        } else {
            let net = qty + lst.iter().map(|x| x.1).sum::<i64>();
            self.l_depth.set_level(side, px, net.max(0));
        }
    }

    fn vis_clear(&mut self, side: i64, tx: i64) {
        for s in [1i64, -1] {
            if side != 0 && side != s {
                continue;
            }
            if tx >= 0
                && !self.vis_q.is_empty()
                && tx > self.vis_void_side.get(&s).copied().unwrap_or(-1)
            {
                self.vis_void_side.insert(s, tx);
            }
            for (k, lst) in self.vis_applied.iter_mut() {
                if k.0 == s {
                    lst.retain(|x| tx < 0 || x.0 >= tx);
                }
            }
            self.vis_applied.retain(|_, lst| !lst.is_empty());
        }
    }

    // ===================================================================================
    // exchange side
    // ===================================================================================

    fn respond(&mut self, ts: i64, kind: i64, o: &mut Order) {
        o.seq += 1;
        let lat = self.cfg.resp_ns;
        self.seq += 1;
        self.resp_count += 1;
        self.to_local.push(ToLocal {
            time: ts + lat,
            seq: self.seq,
            resp: o.resp(kind),
        });
    }

    fn x_request(&mut self, action: u8, mut order: Order, ts: i64) {
        match action {
            A_NEW => {
                order.exch_ts = ts;
                self.x_arrive(&mut order, ts);
            }
            A_CANCEL => self.x_cancel(order, ts),
            _ => self.x_modify(order, ts),
        }
    }

    fn x_arrive(&mut self, o: &mut Order, ts: i64) {
        let buy = o.side > 0;
        if self.by_id.contains_key(&o.id) {
            self.x_end(o, ts, S_REJECTED, RE_DUP);
            return;
        }
        if o.otype == MARKET {
            let empty = if buy {
                self.x_depth.asks.is_empty()
            } else {
                self.x_depth.bids.is_empty()
            };
            if empty {
                self.x_end(o, ts, S_REJECTED, RE_NO_LIQ);
                return;
            }
            self.x_take(o, ts);
            return;
        }
        let d = &self.x_depth;
        let marketable = if buy {
            o.price >= d.best_ask
        } else {
            o.price <= d.best_bid
        };
        if marketable {
            if o.tif == GTX {
                self.x_end(o, ts, S_EXPIRED, RE_POST_ONLY);
            } else {
                self.x_take(o, ts);
            }
        } else if o.tif == IOC || o.tif == FOK {
            self.x_end(o, ts, S_EXPIRED, RE_NOT_MKT);
        } else {
            self.x_rest(o, ts);
        }
    }

    fn x_rest(&mut self, o: &mut Order, ts: i64) {
        o.status = if o.exec_qty != 0 { S_PARTIAL } else { S_NEW };
        if o.rest_ts < 0 {
            // a modified order keeps the time it first rested
            o.rest_ts = ts;
        }
        self.rest_seq += 1;
        o.rest_seq = self.rest_seq;
        let level = self.x_depth.qty_at(o.side, o.price);
        self.cfg.queue.new_order(o, level);
        self.respond(ts, R_ACK, o);
        let slot = match self.free.pop() {
            Some(i) => {
                self.slab[i] = *o;
                i
            }
            None => {
                self.slab.push(*o);
                self.slab.len() - 1
            }
        };
        self.slab[slot].slot = slot;
        o.slot = slot;
        self.by_id.insert(o.id, slot);
        if o.side > 0 {
            self.buys.insert((-o.price, o.rest_seq), slot);
        } else {
            self.sells.insert((o.price, o.rest_seq), slot);
        }
    }

    fn unrest(&mut self, o: &mut Order) {
        self.by_id.remove(&o.id);
        if o.side > 0 {
            self.buys.remove(&(-o.price, o.rest_seq));
        } else {
            self.sells.remove(&(o.price, o.rest_seq));
        }
        self.free.push(o.slot);
        o.slot = NONE_SLOT;
    }

    fn x_end(&mut self, o: &mut Order, ts: i64, status: u8, reason: u8) {
        o.status = status;
        o.reason = reason;
        o.final_ts = ts;
        if status == S_FILLED {
            o.leaves = 0;
        }
        self.x_final.insert(o.id, status == S_FILLED);
        self.out.logs.push(o.log_row());
        self.respond(ts, R_ACK, o);
    }

    /// Marketable order: execute against the exchange book as a taker.
    fn x_take(&mut self, o: &mut Order, ts: i64) {
        let buy = o.side > 0;
        if !self.cfg.partial {
            let price = if buy {
                self.x_depth.best_ask
            } else {
                self.x_depth.best_bid
            };
            let n = o.leaves;
            self.x_fill(o, price, n, false, ts);
            return;
        }
        let is_limit = o.otype == LIMIT;
        if is_limit && o.tif == GTC {
            // sweep strictly better levels, then the remainder trades at the limit price
            let sweep: Vec<(i64, i64)> = if buy {
                self.x_depth
                    .asks
                    .range(..o.price)
                    .map(|(&p, &q)| (p, q))
                    .collect()
            } else {
                self.x_depth
                    .bids
                    .range(o.price + 1..)
                    .rev()
                    .map(|(&p, &q)| (p, q))
                    .collect()
            };
            for (p, q) in sweep {
                let n = o.leaves.min(q);
                self.x_fill(o, p, n, false, ts);
                if o.leaves <= 0 {
                    return;
                }
            }
            let n = o.leaves;
            self.x_fill(o, o.price, n, false, ts);
            return;
        }
        let levels: &BTreeMap<i64, i64> = if buy {
            &self.x_depth.asks
        } else {
            &self.x_depth.bids
        };
        let best = if buy {
            self.x_depth.best_ask
        } else {
            self.x_depth.best_bid
        };
        let mut prices: Vec<(i64, i64)> = levels
            .iter()
            .filter(|(&p, _)| {
                if is_limit {
                    if buy {
                        p <= o.price
                    } else {
                        p >= o.price
                    }
                } else {
                    (p - best).abs() < 100
                }
            })
            .map(|(&p, &q)| (p, q))
            .collect();
        if !buy {
            prices.reverse();
        }
        if o.tif == FOK && prices.iter().map(|&(_, q)| q).sum::<i64>() < o.leaves {
            self.x_end(o, ts, S_EXPIRED, RE_FOK);
            return;
        }
        for (p, q) in prices {
            let n = o.leaves.min(q);
            self.x_fill(o, p, n, false, ts);
            if o.leaves <= 0 {
                return;
            }
        }
        self.x_end(o, ts, S_EXPIRED, RE_REMAINDER);
    }

    fn x_fill(&mut self, o: &mut Order, price: i64, qty: i64, maker: bool, ts: i64) {
        let book_px = price;
        let mut price = price;
        let imp = self.cfg.impact;
        if let Some(c) = imp {
            if !maker {
                price = self.imp_price(c, o, price, qty, ts);
            }
        }
        o.exec_qty += qty;
        o.leaves -= qty;
        o.traded_value += price * qty;
        o.last_price = price;
        o.last_qty = qty;
        o.last_maker = maker;
        if o.first_fill_ts < 0 {
            o.first_fill_ts = ts;
        }
        self.out.xrecs.extend_from_slice(&[
            XREC_FILL,
            ts,
            o.id,
            o.side,
            price,
            qty,
            i64::from(maker),
        ]);
        if o.leaves <= 0 {
            if o.slot != NONE_SLOT {
                self.unrest(o);
            }
            o.status = S_FILLED;
            o.final_ts = ts;
            self.x_final.insert(o.id, true);
            self.out.logs.push(o.log_row());
        } else {
            o.status = S_PARTIAL;
        }
        self.respond(ts, R_FILL, o);
        if let Some(c) = imp {
            if !maker && c.consume {
                self.imp_consume(c, -o.side, book_px, qty, ts);
            }
        }
    }

    // ---- market-impact overlay (`hft/impact.py`) ----------------------------------------

    /// Execution price of a taker fill under the transient impact; advances the state.
    fn imp_price(&mut self, c: ImpactCfg, o: &Order, price: i64, qty: i64, ts: i64) -> i64 {
        let g = c.shift;
        if g == 0.0 {
            return price;
        }
        let s = self.imp_s * exp_neg((ts - self.imp_t) as f64 / c.decay);
        let inst = g * (qty as f64);
        // a sell mirrors a buy: both round half a tick away from the touch
        let shift = o.side as i64 * ((o.side as f64) * s + inst * 0.5 + 0.5).floor() as i64;
        let mut px = price + shift;
        if o.otype == LIMIT {
            px = if o.side > 0 {
                px.min(o.price)
            } else {
                px.max(o.price)
            };
        }
        if px < 1 {
            px = 1;
        }
        self.imp_s = s + (o.side as f64) * inst;
        self.imp_t = ts;
        px
    }

    /// Remove up to `qty` lots of our taker fill from the exchange book level.
    fn imp_consume(&mut self, c: ImpactCfg, side: i64, px: i64, qty: i64, ts: i64) {
        let cur = self.x_depth.qty_at(side, px);
        let n = qty.min(cur);
        if n <= 0 {
            return;
        }
        let prev_best = if side > 0 {
            self.x_depth.best_bid
        } else {
            self.x_depth.best_ask
        };
        self.x_depth.set_level(side, px, cur - n);
        if c.visible {
            self.vis_add(ts, side, px, -n);
        }
        if c.recovery_ns >= 0 {
            let gen = *self.imp_gen.entry((side, px)).or_insert(0);
            self.imp_q.push_back(ImpEntry {
                expiry: ts + c.recovery_ns,
                side,
                px,
                qty: n,
                gen,
            });
        }
        if !self.by_id.is_empty() {
            self.x_depth_changed(side, px, cur, cur - n, ts, prev_best);
        }
    }

    /// Expiry of the next live pending return (voided ones are dropped), `INF` if none.
    fn imp_head(&mut self) -> i64 {
        while let Some(&e) = self.imp_q.front() {
            if e.gen == self.imp_gen[&(e.side, e.px)] {
                return e.expiry;
            }
            self.imp_q.pop_front();
        }
        INF
    }

    /// Give the oldest pending return back to the exchange book (its expiry is `ts`).
    fn imp_restore(&mut self, ts: i64) {
        let Some(e) = self.imp_q.pop_front() else {
            return;
        };
        let d = &self.x_depth;
        let stale = if e.side > 0 {
            d.best_ask <= e.px
        } else {
            d.best_bid >= e.px
        };
        if stale {
            return; // the feed moved the other side through the level: the lots are stale
        }
        let cur = d.qty_at(e.side, e.px);
        let prev_best = if e.side > 0 { d.best_bid } else { d.best_ask };
        self.x_depth.set_level(e.side, e.px, cur + e.qty);
        if self.cfg.impact.is_some_and(|c| c.visible) {
            self.vis_add(ts, e.side, e.px, e.qty);
        }
        if !self.by_id.is_empty() {
            self.x_depth_changed(e.side, e.px, cur, cur + e.qty, ts, prev_best);
        }
    }

    /// A feed update of one level (or of a whole side for `px = None`) voids its returns.
    fn imp_refresh(&mut self, side: i64, px: Option<i64>) {
        match px {
            Some(p) => {
                if let Some(g) = self.imp_gen.get_mut(&(side, p)) {
                    *g += 1;
                }
            }
            None => {
                for (k, g) in self.imp_gen.iter_mut() {
                    if side == 0 || k.0 == side {
                        *g += 1;
                    }
                }
            }
        }
    }

    /// Persist a resting order's state after a handler changed its copy.
    fn store(&mut self, o: &Order) {
        if o.slot != NONE_SLOT {
            self.slab[o.slot] = *o;
        }
    }

    fn x_cancel(&mut self, snap: Order, ts: i64) {
        match self.by_id.get(&snap.id).copied() {
            None => {
                self.cancel_rejects += 1;
                if self.x_final.get(&snap.id).copied().unwrap_or(false) {
                    self.cancel_races_lost += 1;
                }
                let mut s = snap;
                s.exch_ts = ts;
                self.respond(ts, R_REQ_REJECT, &mut s);
            }
            Some(i) => {
                let mut o = self.slab[i];
                self.unrest(&mut o);
                self.x_end(&mut o, ts, S_CANCELED, 0);
            }
        }
    }

    fn x_modify(&mut self, snap: Order, ts: i64) {
        let found = self.by_id.get(&snap.id).map(|&i| self.slab[i]);
        let new_leaves = snap.qty - found.map_or(0, |o| o.exec_qty);
        let Some(mut o) = found.filter(|_| new_leaves > 0 && snap.price >= 1) else {
            let mut s = snap;
            s.exch_ts = ts;
            self.respond(ts, R_REQ_REJECT, &mut s);
            return;
        };
        if snap.price == o.price && new_leaves <= o.leaves {
            o.qty = snap.qty;
            o.leaves = new_leaves;
            self.respond(ts, R_ACK, &mut o);
            self.store(&o);
            return;
        }
        self.unrest(&mut o);
        o.price = snap.price;
        o.qty = snap.qty;
        o.leaves = new_leaves;
        self.x_arrive(&mut o, ts);
    }

    // ---- exchange feed -------------------------------------------------------------------

    fn x_event(&mut self, e: Ev) {
        if self.cfg.impact.is_some_and(|c| c.visible) && e.other >= 0 {
            self.vis_lat = e.other - e.ts;
        }
        match e.kind {
            DEPTH | SNAPSHOT => {
                if self.cfg.impact.is_some_and(|c| c.recovery_ns >= 0) {
                    self.imp_refresh(e.side, Some(e.price));
                }
                let prev_best = if e.side > 0 {
                    self.x_depth.best_bid
                } else {
                    self.x_depth.best_ask
                };
                let prev = self.x_depth.set_level(e.side, e.price, e.qty);
                if !self.by_id.is_empty() {
                    self.x_depth_changed(e.side, e.price, prev, e.qty, e.ts, prev_best);
                }
            }
            TRADE => {
                if !self.by_id.is_empty() {
                    self.x_trade(e.side, e.price, e.qty, e.ts);
                }
            }
            CLEAR => {
                if self.cfg.impact.is_some_and(|c| c.recovery_ns >= 0) {
                    self.imp_refresh(e.side, None);
                }
                self.x_depth.clear(e.side);
            }
            _ => {}
        }
    }

    fn x_trade(&mut self, aggressor: i64, px: i64, qty: i64, ts: i64) {
        let q = self.cfg.queue;
        let (partial, cap) = (self.cfg.partial, self.cfg.cap);
        let mut cand = std::mem::take(&mut self.scratch);
        cand.clear();
        if aggressor > 0 {
            // buyer lifts asks: resting sells priced at or below the print, best (lowest) first
            cand.extend(self.sells.range(..(px + 1, 0)).map(|(_, &i)| i));
        } else {
            cand.extend(self.buys.range(..(-px + 1, 0)).map(|(_, &i)| i));
        }
        let mut budget = qty;
        for &i in &cand {
            let mut o = self.slab[i];
            let p = o.price;
            if p == px {
                q.on_trade(&mut o, qty);
                let exe = q.filled_lots(&o);
                if exe > 0 {
                    o.front = 0.0; // hftbacktest `is_filled` resets the queue on execution
                    let mut n = if partial { o.leaves.min(exe) } else { o.leaves };
                    if cap {
                        n = n.min(budget);
                    }
                    if n > 0 {
                        self.x_fill(&mut o, p, n, true, ts);
                        budget -= n;
                    }
                }
            } else {
                // sorted best-first and bounded by the print: every other candidate is through
                let n = if cap { o.leaves.min(budget) } else { o.leaves };
                if n > 0 {
                    self.x_fill(&mut o, p, n, true, ts);
                    budget -= n;
                }
            }
            self.store(&o);
        }
        cand.clear();
        self.scratch = cand;
    }

    fn x_depth_changed(
        &mut self,
        side: i64,
        px: i64,
        prev: i64,
        new: i64,
        ts: i64,
        prev_best: i64,
    ) {
        let q = self.cfg.queue;
        if side > 0 {
            for (_, &i) in self.buys.range((-px, 0)..=(-px, u64::MAX)) {
                q.on_depth(&mut self.slab[i], prev, new);
            }
        } else {
            for (_, &i) in self.sells.range((px, 0)..=(px, u64::MAX)) {
                q.on_depth(&mut self.slab[i], prev, new);
            }
        }
        if side > 0 {
            if !self.sells.is_empty() && self.x_depth.best_bid > prev_best {
                let hi = self.x_depth.best_bid;
                self.x_cross(false, prev_best, hi, ts);
            }
        } else if !self.buys.is_empty() && self.x_depth.best_ask < prev_best {
            let lo = self.x_depth.best_ask;
            self.x_cross(true, lo, prev_best, ts);
        }
    }

    /// The opposite best moved through resting orders: they trade at their own price.  Sells with
    /// `lo < price <= hi` (best bid rose from `lo` to `hi`) or buys with `lo <= price < hi` (best
    /// ask fell from `hi` to `lo`).
    fn x_cross(&mut self, buys: bool, lo: i64, hi: i64, ts: i64) {
        let mut cand: Vec<usize> = Vec::new();
        if buys {
            cand.extend(
                self.buys
                    .range((-(hi - 1), 0)..=(-lo, u64::MAX))
                    .map(|(_, &i)| i),
            );
        } else {
            cand.extend(
                self.sells
                    .range((lo + 1, 0)..=(hi, u64::MAX))
                    .map(|(_, &i)| i),
            );
        }
        let mut used = 0i64;
        for i in cand {
            let mut o = self.slab[i];
            if !self.cfg.cap {
                let n = o.leaves;
                {
                    let px = o.price;
                    self.x_fill(&mut o, px, n, true, ts);
                }
                continue;
            }
            let avail: i64 = if buys {
                self.x_depth
                    .asks
                    .range(..=o.price)
                    .map(|(_, &v)| v)
                    .sum::<i64>()
            } else {
                self.x_depth
                    .bids
                    .range(o.price..)
                    .map(|(_, &v)| v)
                    .sum::<i64>()
            } - used;
            let n = o.leaves.min(avail);
            if n > 0 {
                {
                    let px = o.price;
                    self.x_fill(&mut o, px, n, true, ts);
                }
                used += n;
                self.store(&o);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg(queue: Queue, partial: bool) -> Config {
        Config {
            queue,
            partial,
            cap: false,
            entry_ns: 0,
            resp_ns: 0,
            record_interval: None,
            impact: None,
        }
    }

    fn impact_cfg(recovery_ns: i64, shift: f64, decay: f64) -> ImpactCfg {
        ImpactCfg {
            consume: true,
            recovery_ns,
            shift,
            decay,
            visible: false,
        }
    }

    // (kind, exch_ts, local_ts, side, price, qty)
    fn depth(ts: i64, side: i64, price: i64, qty: i64) -> (u8, i64, i64, i64, i64, i64) {
        (DEPTH, ts, ts, side, price, qty)
    }
    fn trade(ts: i64, side: i64, price: i64, qty: i64) -> (u8, i64, i64, i64, i64, i64) {
        (TRADE, ts, ts, side, price, qty)
    }

    fn buy(id: i64, price: i64, qty: i64) -> Order {
        Order::new(id, 1, price, qty, GTC, LIMIT, 0)
    }

    fn fills(c: &Core) -> Vec<&[i64]> {
        c.out
            .xrecs
            .chunks(XREC_STRIDE)
            .filter(|r| r[0] == XREC_FILL)
            .collect()
    }

    #[test]
    fn feed_ts_is_the_exchange_stamp_of_the_latest_local_book_event() {
        // (kind, exch_ts, local_ts, side, price, qty): a trade does not move the stamp, a depth
        // event without an exchange stamp uses its local time
        let rows = [
            (DEPTH, 1_000, 1_500, 1, 100, 5),
            (TRADE, 1_200, 1_600, -1, 100, 1),
            (DEPTH, -1, 3_000, -1, 101, 5),
        ];
        let mut c = Core::new(cfg(Queue::RiskAverse, false), &rows);
        assert_eq!(c.feed_ts, -1);
        c.run(1_500, false, -1, false);
        assert_eq!(c.feed_ts, 1_000);
        c.run(2_000, false, -1, false);
        assert_eq!(c.feed_ts, 1_000);
        c.run(3_000, false, -1, false);
        assert_eq!(c.feed_ts, 3_000);
    }

    #[test]
    fn depth_purges_crossed_levels() {
        let mut d = Depth::default();
        d.set_level(1, 99, 5);
        d.set_level(1, 98, 5);
        d.set_level(-1, 101, 5);
        d.set_level(-1, 102, 5);
        assert_eq!((d.best_bid, d.best_ask), (99, 101));
        // a bid through the best ask removes the stale asks at or below it
        d.set_level(1, 101, 3);
        assert_eq!(d.best_ask, 102);
        assert_eq!(d.best_bid, 101);
        d.set_level(1, 101, 0);
        assert_eq!(d.best_bid, 99);
        d.clear(0);
        assert_eq!((d.best_bid, d.best_ask), (NO_BID, NO_ASK));
    }

    #[test]
    fn risk_averse_fills_when_the_queue_is_traded_through() {
        let rows = [
            depth(1, 1, 100, 5),
            depth(1, -1, 101, 5),
            trade(10, -1, 100, 3),
            trade(11, -1, 100, 3),
        ];
        let mut c = Core::new(cfg(Queue::RiskAverse, false), &rows);
        c.run(5, false, -1, false); // book is up
        let mut o = buy(1, 100, 2);
        o.local_ts = 5;
        assert!(c.send(A_NEW, 5, o).is_none());
        c.run(100, false, -1, false);
        // queue of 5 ahead: the first trade leaves 2, the second exhausts it and fills the order
        let f = fills(&c);
        assert_eq!(f.len(), 1);
        assert_eq!(f[0][1..], [11, 1, 1, 100, 2, 1]);
        assert!(c.x_orders().is_empty());
    }

    #[test]
    fn prob_queue_matches_the_closed_form() {
        // one lot ahead of two behind, three lots leave: power(1) puts (b/(b+f)) = 2/3 behind
        let mut o = Order::new(1, 1, 100, 1, GTC, LIMIT, 0);
        let q = Queue::Prob(ProbFn::Power(1.0));
        o.front = 3.0;
        q.on_depth(&mut o, 9, 3); // back = 6, chg = 6, p = 6/9
        let p = 6.0 / 9.0;
        let want = 3.0 - (1.0 - p) * 6.0 + fmin(6.0 - p * 6.0, 0.0);
        assert_eq!(o.front, fmin(want, 3.0));
        assert_eq!(o.front, 1.0);
    }

    #[test]
    fn messages_pop_in_time_then_sequence_order() {
        let mut heap = BinaryHeap::new();
        for (t, s) in [(5, 3), (2, 9), (5, 1), (2, 4)] {
            heap.push(ToLocal {
                time: t,
                seq: s,
                resp: [0; RESP_STRIDE],
            });
        }
        let order: Vec<(i64, u64)> =
            std::iter::from_fn(|| heap.pop().map(|m| (m.time, m.seq))).collect();
        assert_eq!(order, [(2, 4), (2, 9), (5, 1), (5, 3)]);
    }

    #[test]
    fn partial_fill_taker_sweeps_levels_and_expires_the_rest() {
        let rows = [
            depth(1, -1, 101, 2),
            depth(1, -1, 102, 3),
            depth(1, 1, 100, 1),
        ];
        let mut c = Core::new(cfg(Queue::RiskAverse, true), &rows);
        c.run(5, false, -1, false);
        let mut o = buy(1, 102, 4);
        o.tif = IOC;
        c.send(A_NEW, 5, o);
        c.run(10, false, -1, false);
        let f: Vec<(i64, i64)> = fills(&c).iter().map(|r| (r[4], r[5])).collect();
        assert_eq!(f, [(101, 2), (102, 2)]);
        let last = &c.out.resps[c.out.resps.len() - RESP_STRIDE..];
        assert_eq!((last[2], last[4]), (i64::from(S_FILLED), 4));
    }
    #[test]
    fn exp_neg_matches_libm_closely() {
        assert_eq!(exp_neg(0.0), 1.0);
        assert_eq!(exp_neg(701.0), 0.0);
        let mut x = 1e-9;
        while x < 700.0 {
            let (got, want) = (exp_neg(x), (-x).exp());
            assert!((got - want).abs() <= 1e-14 * want, "x = {x}");
            x *= 1.37;
        }
    }

    #[test]
    fn consecutive_market_buys_walk_the_book_and_recover() {
        let rows = [
            depth(1, 1, 100, 5),
            depth(1, -1, 101, 5),
            depth(1, -1, 102, 10),
        ];
        let mut cf = cfg(Queue::RiskAverse, true);
        cf.impact = Some(impact_cfg(1000, 0.0, 0.0));
        let mut c = Core::new(cf, &rows);
        c.run(5, false, -1, false);
        let mut m1 = buy(1, 0, 3);
        m1.otype = MARKET;
        c.send(A_NEW, 5, m1);
        let mut m2 = buy(2, 0, 4);
        m2.otype = MARKET;
        c.send(A_NEW, 6, m2);
        c.run(10, false, -1, false);
        let f: Vec<(i64, i64)> = fills(&c).iter().map(|r| (r[4], r[5])).collect();
        assert_eq!(f, [(101, 3), (101, 2), (102, 2)]);
        assert_eq!(c.x_depth.levels(-1, 5), [(102, 8)]);
        c.run(1005, false, -1, false);
        assert_eq!(c.x_depth.levels(-1, 5), [(101, 3), (102, 8)]);
        c.run(1006, false, -1, false);
        assert_eq!(c.x_depth.levels(-1, 5), [(101, 5), (102, 10)]);
    }

    #[test]
    fn transient_impact_shifts_the_fill_price() {
        let rows = [depth(1, 1, 100, 500), depth(1, -1, 101, 500)];
        let mut cf = cfg(Queue::RiskAverse, true);
        cf.impact = Some(ImpactCfg {
            consume: false,
            recovery_ns: -1,
            shift: 2.0,
            decay: 1000.0,
            visible: false,
        });
        let mut c = Core::new(cf, &rows);
        c.run(5, false, -1, false);
        let mut m1 = buy(1, 0, 1);
        m1.otype = MARKET;
        c.send(A_NEW, 5, m1);
        c.run(10, false, -1, false);
        let mut m2 = buy(2, 0, 1);
        m2.otype = MARKET;
        c.send(A_NEW, 1005, m2);
        c.run(2000, false, -1, false);
        let p: Vec<i64> = fills(&c).iter().map(|r| r[4]).collect();
        // floor(0 + 1 + .5) = 1, then floor(2 e^-1 + 1 + .5) = 2
        assert_eq!(p, [102, 103]);
    }
}
