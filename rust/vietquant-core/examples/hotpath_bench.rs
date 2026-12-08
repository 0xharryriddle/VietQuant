//! Pure-Rust timing of the quoting hot path on a packed tape written by
//! `tools/bench_hotpath.py` (seven native-endian `i64` per event).
//!
//! `cargo run --release --example hotpath_bench -- TAPE key=value ...` where the keys are the
//! `HotPathConfig` fields (`micro_coefs` comma separated).  Prints one JSON object: events per
//! second over the whole tape (best of `repeats`), per-event latency percentiles taken with
//! `Instant` around each event, the cost of the timer itself, and the intent count.

use std::time::Instant;

use vietquant_core::quote::{Config, Intent, QuoteCore};

fn parse(args: &[String]) -> Config {
    let mut cfg = Config {
        micro_coefs: vec![500_000],
        ofi_alpha: 200_000,
        ofi_coef: 0,
        flow_alpha: 100_000,
        flow_coef: 0,
        half_spread: 1_500_000,
        skew: 20_000,
        order_lots: 1,
        max_inventory: 10,
        min_requote_ns: 1_000_000,
        max_orders_per_sec: 20,
        min_price_change: 1,
        first_cid: 1,
        max_levels: 256,
    };
    for arg in args {
        let (key, value) = arg.split_once('=').expect("key=value");
        let int = || value.parse::<i64>().expect("integer value");
        match key {
            "micro_coefs" => {
                cfg.micro_coefs = value
                    .split(',')
                    .map(|v| v.parse().expect("integer"))
                    .collect()
            }
            "ofi_alpha" => cfg.ofi_alpha = int(),
            "ofi_coef" => cfg.ofi_coef = int(),
            "flow_alpha" => cfg.flow_alpha = int(),
            "flow_coef" => cfg.flow_coef = int(),
            "half_spread" => cfg.half_spread = int(),
            "skew" => cfg.skew = int(),
            "order_lots" => cfg.order_lots = int(),
            "max_inventory" => cfg.max_inventory = int(),
            "min_requote_ns" => cfg.min_requote_ns = int(),
            "max_orders_per_sec" => cfg.max_orders_per_sec = int() as usize,
            "min_price_change" => cfg.min_price_change = int(),
            "first_cid" => cfg.first_cid = int() as u64,
            "max_levels" => cfg.max_levels = int() as usize,
            "repeats" => {}
            other => panic!("unknown key {other}"),
        }
    }
    cfg
}

fn percentile(sorted: &[u64], q: f64) -> u64 {
    sorted[((sorted.len() - 1) as f64 * q) as usize]
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let bytes = std::fs::read(&args[0]).expect("tape file");
    let cfg = parse(&args[1..]);
    let repeats: usize = args
        .iter()
        .find_map(|a| a.strip_prefix("repeats="))
        .map_or(5, |v| v.parse().expect("repeats"));
    let events: Vec<[i64; 7]> = bytes
        .chunks_exact(56)
        .map(|c| {
            let mut ev = [0i64; 7];
            for (slot, raw) in ev.iter_mut().zip(c.chunks_exact(8)) {
                *slot = i64::from_ne_bytes(raw.try_into().unwrap());
            }
            ev
        })
        .collect();

    let mut out: Vec<Intent> = Vec::with_capacity(1 << 16);
    let mut best = f64::MAX;
    let mut intents = 0usize;
    for _ in 0..repeats {
        let mut core = QuoteCore::new(cfg.clone()).unwrap();
        out.clear();
        let start = Instant::now();
        for ev in &events {
            core.on_event(ev, &mut out).unwrap();
        }
        best = best.min(start.elapsed().as_secs_f64());
        intents = out.len();
    }

    let mut lat: Vec<u64> = Vec::with_capacity(events.len());
    let mut core = QuoteCore::new(cfg.clone()).unwrap();
    out.clear();
    for ev in &events {
        out.clear();
        let t0 = Instant::now();
        core.on_event(ev, &mut out).unwrap();
        lat.push(t0.elapsed().as_nanos() as u64);
    }
    lat.sort_unstable();

    let mut timer: Vec<u64> = Vec::with_capacity(events.len());
    for _ in 0..events.len() {
        let t0 = Instant::now();
        timer.push(t0.elapsed().as_nanos() as u64);
    }
    timer.sort_unstable();

    println!(
        "{{\"events\": {}, \"intents\": {}, \"events_per_s\": {:.0}, \"p50_ns\": {}, \"p99_ns\": {}, \"max_ns\": {}, \"timer_p50_ns\": {}}}",
        events.len(),
        intents,
        events.len() as f64 / best,
        percentile(&lat, 0.5),
        percentile(&lat, 0.99),
        lat[lat.len() - 1],
        percentile(&timer, 0.5),
    );
}
