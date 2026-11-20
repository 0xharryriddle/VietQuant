//! Call-auction price discovery and allocation on integer ticks/lots.
//!
//! Mirrors `vietquant.market.auction` exactly: maximum volume, minimum absolute imbalance,
//! closest to the reference, then the deterministic guard (higher price under buying
//! pressure at the reference, else lower). Allocation is market orders first, then limit
//! orders by price (stable, so arrival order within a price); no pro-rata.

use std::cmp::Reverse;

/// An order entering the auction; `price == None` is an at-the-auction (ATO/ATC) order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AuctionOrder {
    pub id: i64,
    pub quantity: i64,
    pub price: Option<i64>,
}

/// One execution at the auction price.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AuctionFill {
    pub bid_id: i64,
    pub ask_id: i64,
    pub price: i64,
    pub quantity: i64,
}

/// Projected outcome; `price == None` when nothing would trade.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Indicative {
    pub price: Option<i64>,
    pub volume: i64,
    pub imbalance: i64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AuctionResult {
    pub price: Option<i64>,
    pub volume: i64,
    pub fills: Vec<AuctionFill>,
    pub imbalance: i64,
    pub reference: i64,
}

struct Side {
    market: i64,
    prices: Vec<i64>,
    prefix: Vec<i64>,
    total: i64,
}

impl Side {
    fn new(orders: &[AuctionOrder]) -> Self {
        let mut market = 0;
        let mut limits: Vec<(i64, i64)> = Vec::new();
        for o in orders {
            match o.price {
                None => market += o.quantity,
                Some(p) => limits.push((p, o.quantity)),
            }
        }
        limits.sort_by_key(|l| l.0);
        let mut prices = Vec::with_capacity(limits.len());
        let mut prefix = Vec::with_capacity(limits.len() + 1);
        let mut acc = 0;
        prefix.push(0);
        for (p, q) in limits {
            prices.push(p);
            acc += q;
            prefix.push(acc);
        }
        Side {
            market,
            prices,
            prefix,
            total: acc,
        }
    }

    fn demand(&self, price: i64) -> i64 {
        let i = self.prices.partition_point(|&p| p < price);
        self.market + self.total - self.prefix[i]
    }

    fn supply(&self, price: i64) -> i64 {
        let i = self.prices.partition_point(|&p| p <= price);
        self.market + self.prefix[i]
    }
}

fn check(orders: &[AuctionOrder], side: &str) -> Result<(), String> {
    for o in orders {
        if o.quantity <= 0 {
            return Err(format!("{side} order {}: quantity must be positive", o.id));
        }
        if let Some(p) = o.price {
            if p <= 0 {
                return Err(format!(
                    "{side} order {}: limit price must be positive",
                    o.id
                ));
            }
        }
    }
    Ok(())
}

fn clamp(price: i64, floor: Option<i64>, ceiling: Option<i64>) -> i64 {
    if let Some(f) = floor {
        if price < f {
            return f;
        }
    }
    if let Some(c) = ceiling {
        if price > c {
            return c;
        }
    }
    price
}

fn within(price: i64, floor: Option<i64>, ceiling: Option<i64>) -> bool {
    floor.is_none_or(|f| price >= f) && ceiling.is_none_or(|c| price <= c)
}

/// Validated options shared by `indicative` and `uncross`.
#[derive(Clone, Copy, Debug, Default)]
pub struct Params {
    pub tick: Option<i64>,
    pub floor: Option<i64>,
    pub ceiling: Option<i64>,
    pub market_only_shift: bool,
}

fn clear(
    bids: &[AuctionOrder],
    asks: &[AuctionOrder],
    reference: i64,
    p: Params,
) -> Result<Indicative, String> {
    if reference <= 0 {
        return Err("reference must be positive".into());
    }
    if p.tick.is_some_and(|t| t <= 0) {
        return Err("tick must be positive".into());
    }
    if p.market_only_shift && p.tick.is_none() {
        return Err("market_only_shift requires tick".into());
    }
    if let (Some(f), Some(c)) = (p.floor, p.ceiling) {
        if f > c {
            return Err("floor must not exceed ceiling".into());
        }
    }
    check(bids, "bid")?;
    check(asks, "ask")?;
    let none = Indicative {
        price: None,
        volume: 0,
        imbalance: 0,
    };
    if bids.is_empty() || asks.is_empty() {
        return Ok(none);
    }
    let buy = Side::new(bids);
    let sell = Side::new(asks);
    let (floor, ceiling) = (p.floor, p.ceiling);
    let reference_clamped = clamp(reference, floor, ceiling);
    let ref_ = reference_clamped;

    let mut prices = vec![ref_];
    if !buy.prices.is_empty() || !sell.prices.is_empty() {
        for &price in buy.prices.iter().chain(sell.prices.iter()) {
            if within(price, floor, ceiling) {
                prices.push(price);
            }
            if let Some(t) = p.tick {
                for edge in [price - t, price + t] {
                    if edge > 0 && within(edge, floor, ceiling) {
                        prices.push(edge);
                    }
                }
            }
        }
        prices.sort_unstable();
        prices.dedup();
    } else if p.market_only_shift {
        let t = p.tick.unwrap_or(1);
        let shift = (buy.market > sell.market) as i64 - (buy.market < sell.market) as i64;
        prices = vec![clamp(ref_ + shift * t, floor, ceiling)];
    }

    let pressure = buy.demand(ref_) - sell.supply(ref_);
    let sign: i64 = if pressure > 0 { -1 } else { 1 };
    let mut best_key: Option<(i64, i64, i64, i64)> = None;
    let mut best = none;
    for &price in &prices {
        let demand = buy.demand(price);
        let supply = sell.supply(price);
        let volume = demand.min(supply);
        if volume <= 0 {
            continue;
        }
        let imbalance = demand - supply;
        let key = (-volume, imbalance.abs(), (price - ref_).abs(), sign * price);
        if best_key.is_none_or(|k| key < k) {
            best_key = Some(key);
            best = Indicative {
                price: Some(price),
                volume,
                imbalance,
            };
        }
    }
    Ok(best)
}

/// Projected auction price, volume and imbalance without allocating fills.
pub fn indicative(
    bids: &[AuctionOrder],
    asks: &[AuctionOrder],
    reference: i64,
    params: Params,
) -> Result<Indicative, String> {
    clear(bids, asks, reference, params)
}

fn priority(orders: &[AuctionOrder], price: i64, buy: bool) -> Vec<AuctionOrder> {
    let mut out: Vec<AuctionOrder> = orders
        .iter()
        .filter(|o| o.price.is_none())
        .copied()
        .collect();
    let mut limits: Vec<AuctionOrder> = orders
        .iter()
        .filter(|o| {
            o.price
                .is_some_and(|p| if buy { p >= price } else { p <= price })
        })
        .copied()
        .collect();
    // stable sorts keep arrival order within a price
    if buy {
        limits.sort_by_key(|o| Reverse(o.price));
    } else {
        limits.sort_by_key(|o| o.price);
    }
    out.extend(limits);
    out
}

/// Clear a call auction: choose the price and allocate executions.
pub fn uncross(
    bids: &[AuctionOrder],
    asks: &[AuctionOrder],
    reference: i64,
    params: Params,
) -> Result<AuctionResult, String> {
    let Indicative {
        price,
        volume,
        imbalance,
    } = clear(bids, asks, reference, params)?;
    let Some(price) = price else {
        return Ok(AuctionResult {
            price: None,
            volume: 0,
            fills: Vec::new(),
            imbalance: 0,
            reference,
        });
    };
    let buy_q = priority(bids, price, true);
    let sell_q = priority(asks, price, false);
    let mut fills = Vec::new();
    let (mut i, mut j) = (0, 0);
    let (mut left_buy, mut left_sell) = (buy_q[0].quantity, sell_q[0].quantity);
    let mut todo = volume;
    while todo > 0 {
        let take = left_buy.min(left_sell).min(todo);
        fills.push(AuctionFill {
            bid_id: buy_q[i].id,
            ask_id: sell_q[j].id,
            price,
            quantity: take,
        });
        todo -= take;
        left_buy -= take;
        left_sell -= take;
        if todo == 0 {
            break;
        }
        if left_buy == 0 {
            i += 1;
            left_buy = buy_q[i].quantity;
        }
        if left_sell == 0 {
            j += 1;
            left_sell = sell_q[j].quantity;
        }
    }
    Ok(AuctionResult {
        price: Some(price),
        volume,
        fills,
        imbalance,
        reference,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn o(id: i64, quantity: i64, price: Option<i64>) -> AuctionOrder {
        AuctionOrder {
            id,
            quantity,
            price,
        }
    }

    #[test]
    fn empty_side_does_not_cross() {
        let r = uncross(&[o(1, 5, Some(10))], &[], 10, Params::default()).unwrap();
        assert_eq!(r.price, None);
        assert!(r.fills.is_empty());
    }

    #[test]
    fn simple_cross_allocates_by_priority() {
        let bids = [o(1, 10, Some(11)), o(2, 10, Some(12)), o(3, 5, None)];
        let asks = [o(4, 12, Some(10)), o(5, 8, Some(11))];
        let p = Params {
            tick: Some(1),
            ..Params::default()
        };
        let r = uncross(&bids, &asks, 11, p).unwrap();
        assert_eq!(r.price, Some(11));
        assert_eq!(r.volume, 20);
        assert_eq!(r.imbalance, 5);
        let ids: Vec<(i64, i64, i64)> = r
            .fills
            .iter()
            .map(|f| (f.bid_id, f.ask_id, f.quantity))
            .collect();
        assert_eq!(ids, vec![(3, 4, 5), (2, 4, 7), (2, 5, 3), (1, 5, 5)]);
    }

    #[test]
    fn rejects_bad_input() {
        assert!(uncross(
            &[o(1, 0, Some(1))],
            &[o(2, 1, Some(1))],
            1,
            Params::default()
        )
        .is_err());
        assert!(uncross(
            &[o(1, 1, Some(1))],
            &[o(2, 1, Some(1))],
            0,
            Params::default()
        )
        .is_err());
    }

    #[test]
    fn market_only_shift_moves_one_tick() {
        let p = Params {
            tick: Some(1),
            market_only_shift: true,
            ..Params::default()
        };
        let r = uncross(&[o(1, 10, None)], &[o(2, 4, None)], 100, p).unwrap();
        assert_eq!(r.price, Some(101));
        assert_eq!(r.volume, 4);
    }
}
