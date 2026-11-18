# VietQuant Lab — kiến trúc lớp research/simulation/visualization

> Cập nhật 2026-11-18. Tài liệu này mô tả lớp **Lab** được xây trên nền các contract point-in-time đã có (`vq_core`, `vq_data`, `vq_research`…). Mọi kết quả trên dữ liệu synthetic là **mô phỏng**, không phải bằng chứng hiệu quả giao dịch thật; không có live execution.

## 1. Mục tiêu thiết kế

Lớp cũ kiểm soát rất chặt thời gian (effective/available/ingested) nhưng chỉ có một series, một instrument và một strategy cố định. Lab bổ sung xương sống mà một quant desk cần:

| Năng lực | Module | Ý tưởng chính |
|---|---|---|
| Domain model chung | `vq_domain` | `Instrument`, `Bar`, `Order`, `Fill`, `OrderUpdate`; thời gian `int` nanosecond UTC; giá/khối lượng `Decimal` |
| Dữ liệu bar đa tài sản | `vq_bars` | `MarketData` dạng cột theo symbol; CSV OHLCV; universe synthetic có factor tương quan, regime, jump |
| Portfolio/ledger | `vq_portfolio` | Đa tài sản, long/short, đảo vị thế, multiplier, realized/unrealized, phí tách riêng |
| Execution/cost | `vq_execution` | Commission bps/per-share, thuế bán, slippage cố định và square-root impact; fill bar kế tiếp, limit xuyên high/low, participation cap |
| Strategy API | `vq_strategy` | `Strategy` lifecycle + `Context` (history PIT, order/target/rebalance); 5 strategy tham chiếu |
| Engine | `vq_engine` | Event-driven: lệnh đặt sau close bar *t* chỉ khớp ở bar *t+1* → không lookahead theo cấu trúc |
| Analytics | `vq_analytics` | Sharpe/Sortino/Calmar, drawdown, VaR/CVaR, beta/alpha, PSR/DSR, bootstrap CI, IC/quantile factor |
| Limit order book | `vq_book` | L3 price-time priority, limit/market, IOC/FOK, post-only, cancel/modify; tick/lot nguyên |
| Order-flow simulator | `vq_flow` | Mô hình Poisson kiểu Cont–Stoikov–Talreja, market order tự kích thích, latent fair value; agent market-maker Avellaneda–Stoikov |
| Microstructure | `vq_micro` | Mid, microprice, spread, depth imbalance, OFI (Cont–Kukanov–Stoikov), Kyle lambda, VWAP, realized vol |
| Visualization | `vq_viz` + `vq_dashboard.js/.css` | HTML tự chứa, không CDN: candlestick, equity/drawdown, heatmap tháng, phân phối, tương quan, liquidity heatmap, **order book 3D WebGL**, DOM ladder, depth chart, playback và live SSE |
| Orchestration/CLI | `vq_lab`, `vq_cli_lab`, `vq_live` | Config JSON → backtest/sweep/book-sim → JSON + dashboard; server live chỉ bind loopback |

Nguyên tắc:

1. **Không phụ thuộc runtime ngoài stdlib.** Wheel cài `--no-deps` vẫn chạy toàn bộ Lab; numpy/gymnasium chỉ ở extra `rl`.
2. **Dòng phụ thuộc một chiều:** `vq_domain` ← (`vq_bars`, `vq_portfolio`, `vq_execution`, `vq_book`) ← (`vq_strategy`, `vq_engine`, `vq_flow`, `vq_micro`) ← `vq_lab` ← (`vq_cli_lab`, `vq_live`). `vq_analytics` và `vq_viz` không import engine/book: chúng nhận `float`/dict thuần.
3. **Chính xác ở ledger, nhanh ở analytics.** Ledger dùng `Decimal`; matching engine dùng tick/lot nguyên; analytics dùng `float`.
4. **Deterministic:** mọi mô phỏng nhận `seed`; cùng input → cùng output byte-for-byte (trừ `generated_at`).
5. **Fail closed:** input sai → `ValueError`/`LabError` với thông báo cố định, không trả kết quả một phần.

## 2. Timing contract của engine bar

```mermaid
sequenceDiagram
  participant X as Exchange model
  participant P as Portfolio
  participant S as Strategy
  Note over X,S: bar t (open..close)
  X->>P: fill lệnh chờ tại open(t) ± slippage, limit xuyên range(t)
  P->>S: on_fill(fill)
  P->>P: mark-to-market tại close(t)
  S->>S: on_bar(ctx) — history ≤ t
  S-->>X: lệnh mới → chờ bar t+1
```

Lệnh còn chờ sau bar cuối được báo `unfilled`. DAY order hết hạn sau bar nhận nó; GTC tiếp tục.

### Viết strategy riêng

```python
from datetime import UTC, datetime
from decimal import Decimal

from vq_bars import MarketData, synthetic_universe
from vq_engine import BacktestConfig, run_backtest
from vq_execution import BpsCommission, FixedBpsSlippage
from vq_strategy import Context, Strategy


class Breakout(Strategy):
    """Long khi close vượt đỉnh N phiên trước, flat khi thủng đáy."""

    name = "breakout"

    def __init__(self, window: int = 55) -> None:
        super().__init__(window=window)
        self.window = window

    def on_bar(self, ctx: Context) -> None:
        weight = 0.95 / len(ctx.symbols)
        for symbol in ctx.symbols:
            closes = ctx.history(symbol, self.window + 1)  # chỉ dữ liệu ≤ thời điểm hiện tại
            if len(closes) <= self.window:
                continue
            if closes[-1] > max(closes[:-1]):
                ctx.order_target_percent(symbol, weight)
            elif closes[-1] < min(closes[:-1]):
                ctx.order_target_percent(symbol, 0.0)


instruments, bars = synthetic_universe(
    ["AAA", "BBB", "CCC"], start=datetime(2020, 1, 1, tzinfo=UTC), periods=756, seed=1
)
config = BacktestConfig(
    initial_cash=Decimal(1_000_000),
    cost=BpsCommission(Decimal(5)),
    slippage=FixedBpsSlippage(Decimal(2)),
)
result = run_backtest(MarketData.from_bars(bars), instruments, Breakout(), config)
```

`vq_lab.summarize(result, instruments)` trả về performance, PSR, bootstrap CI và thống kê round-trip. `vq_viz.write_dashboard(...)` nhận payload sinh bởi `vq_lab.backtest_payload(...)`.

## 3. Order book và mô phỏng

- Giá dạng tick nguyên, khối lượng dạng lot nguyên; level là FIFO `deque`; giá tốt nhất duy trì bằng danh sách đã sắp xếp + `bisect`.
- Market order quét các level đối diện; phần còn lại bị hủy (không có giá giới hạn). FOK kiểm tra thanh khoản đủ trước khi khớp. Post-only bị từ chối nếu sẽ khớp ngay.
- `vq_flow` sinh sự kiện theo thời gian liên tục: limit arrival theo khoảng cách tới giá đối diện (power-law), cancel tỷ lệ với số lượng đang chờ, market order có cường độ Hawkes mũ; fair value latent đi theo Brownian, kéo phân phối limit order → mid có diffusion thực tế.
- Agent market maker Avellaneda–Stoikov: reservation price `r = s − q·γ·σ²·(T−t)`, spread tối ưu `δ = γ·σ²·(T−t) + (2/γ)·ln(1 + γ/k)`, giới hạn inventory.

## 4. Payload visualization (contract giữa `vq_lab` và `vq_viz`)

Tất cả thời gian là **epoch milliseconds**; số là `float`/`int` JSON hữu hạn; `null` khi không xác định.

`metrics`: `[{"key": str, "label": str, "value": number|null, "format": "pct"|"ratio"|"num"|"int"|"money"|"bps"|"periods"}]`.

### 4.1 `kind = "backtest"`

```json
{
  "kind": "backtest", "title": "…", "subtitle": "…", "generated_at": "ISO-8601", "warnings": ["…"],
  "metrics": [],
  "series": {"t": [], "equity": [], "benchmark": [] , "drawdown": [], "rolling_sharpe": [],
             "rolling_vol": [], "gross_exposure": [], "net_exposure": []},
  "returns": [],
  "monthly_returns": [{"year": 2024, "month": 1, "value": 0.012}],
  "prices": {"SYM": {"t": [], "o": [], "h": [], "l": [], "c": [], "v": []}},
  "fills": [{"t": 0, "symbol": "SYM", "side": "buy", "qty": 1.0, "price": 1.0, "fee": 0.0}],
  "weights": {"t": [], "symbols": [], "values": [[]]},
  "correlation": {"symbols": [], "matrix": [[]]},
  "factor": null,
  "sweep": null
}
```

`benchmark`, `rolling_*` có thể là `null` hoặc chứa `null` trong warm-up. `factor` (tùy chọn): `{"name", "ic": {"t": [], "value": []}, "quantiles": {"labels": [], "mean_return": []}}`. `sweep` (tùy chọn): `{"x_param", "y_param", "x_values", "y_values", "metric", "matrix": [[number|null]]}` với `matrix[y][x]`.

### 4.2 `kind = "orderbook"`

```json
{
  "kind": "orderbook", "title": "…", "subtitle": "…", "generated_at": "…", "warnings": [],
  "instrument": {"symbol": "SIM", "tick_size": 0.01, "currency": "USD"},
  "metrics": [],
  "frames": [{"t": 0, "bids": [[100.0, 5.0]], "asks": [[100.01, 3.0]], "mid": 100.005,
              "microprice": 100.006, "spread": 0.01, "imbalance": 0.25, "ofi": 0.0,
              "last_price": 100.0, "volume": 0.0}],
  "trades": [{"t": 0, "price": 100.0, "qty": 1.0, "side": "buy"}],
  "agent": null
}
```

`bids`/`asks` sắp từ giá tốt nhất ra ngoài. `side` của trade là phía **aggressor**. `agent` (tùy chọn): `{"name", "t": [], "inventory": [], "pnl": [], "bid": [number|null], "ask": [number|null], "fills": [{"t", "price", "qty", "side"}]}`.

### 4.3 Live SSE

`GET /` trả trang live; `GET /stream` là `text/event-stream`, mỗi message `event: frame` với `data` là một object frame như 4.2 cộng `"trades": [...]` phát sinh trong khoảng và `"agent": {"inventory", "pnl", "bid", "ask"}|null`. Một message `event: meta` đầu tiên chứa `{"instrument": {...}, "title": "…"}`.

## 5. Tài liệu tham khảo

1. R. Cont, S. Stoikov, R. Talreja (2010). *A Stochastic Model for Order Book Dynamics*. Operations Research 58(3):549–563. https://doi.org/10.1287/opre.1090.0780
2. M. Avellaneda, S. Stoikov (2008). *High-frequency trading in a limit order book*. Quantitative Finance 8(3):217–224. https://doi.org/10.1080/14697680701381228
3. R. Cont, A. Kukanov, S. Stoikov (2014). *The Price Impact of Order Book Events*. Journal of Financial Econometrics 12(1):47–88. https://arxiv.org/abs/1011.6402
4. D. H. Bailey, M. López de Prado (2014). *The Deflated Sharpe Ratio*. Journal of Portfolio Management 40(5):94–107. https://www.davidhbailey.com/dhbpapers/deflated-sharpe.pdf
