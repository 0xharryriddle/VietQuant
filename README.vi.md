# VietQuant

**Bộ công cụ nghiên cứu định lượng chạy cục bộ**, gồm backtest đa tài sản, mô phỏng sổ lệnh (limit order book), phân tích hiệu suất và dashboard tương tác. Bạn có thể dùng VietQuant như một app, qua CLI hoặc như thư viện Python. Bộ công cụ viết bằng Python thuần, không có runtime dependency và chạy hoàn toàn trên máy của bạn.

[English](README.md) · [Tài liệu](docs/README.md) · [Changelog](CHANGELOG.md) · [Đóng góp](CONTRIBUTING.md)

![Backtest trong VietQuant app](docs/assets/app-backtest.webp)

## Tính năng

- **Backtest:** engine event-driven trên bar, hỗ trợ nhiều tài sản. Lệnh khớp sớm nhất ở bar kế tiếp. Kế toán dùng `Decimal` chính xác, có phí, thuế, slippage và market impact, giới hạn tỷ lệ tham gia khối lượng, đòn bẩy và bán khống.
- **Chiến lược:** 5 chiến lược có sẵn (buy-and-hold, SMA crossover, cross-sectional momentum, z-score reversion, inverse volatility) và API gọn để tự viết chiến lược.
- **Phân tích:** Sharpe, Sortino, Calmar, drawdown, VaR/CVaR, beta/alpha so với benchmark, thống kê giao dịch, IC của factor. Khi quét tham số, kết quả kèm **deflated Sharpe ratio** để lộ rõ overfitting.
- **Vi cấu trúc thị trường:** order book L3 khớp theo giá rồi thời gian, mô phỏng dòng lệnh Hawkes, market maker Avellaneda–Stoikov, cùng các chỉ số microprice, order-flow imbalance và Kyle's λ.
- **Dashboard:** báo cáo HTML độc lập, có order book 3D vẽ bằng WebGL, mở được offline và không cần CDN.
- **App:** `vietquant app` là giao diện web cục bộ viết bằng vanilla JS, nhẹ và nhanh, ưu tiên bàn phím, có giao diện sáng và tối.
- **Mở rộng:** chiến lược, nguồn dữ liệu, mô hình phí/slippage và market maker có thể phát hành dưới dạng gói plugin.
- **Công cụ nghiên cứu:** dữ liệu point-in-time theo revision, purged walk-forward, snapshot store định danh theo nội dung, môi trường Gymnasium cho market making (extra `[rl]`).

## Cài đặt

```bash
pip install "git+https://github.com/0xharryriddle/VietQuant.git"          # Python ≥ 3.11
pip install "vietquant[rl] @ git+https://github.com/0xharryriddle/VietQuant.git"  # kèm gymnasium
```

## Bắt đầu nhanh

```bash
vietquant app --open                                   # app tại http://127.0.0.1:8700
vietquant lab demo --out lab-demo --open               # bộ dashboard mẫu
vietquant lab backtest examples/lab/backtest_momentum.json --html momentum.html
vietquant lab book examples/lab/orderbook.json --html book.html
```

Cùng cấu hình đó, chạy bằng Python:

```python
import vietquant as vq

run = vq.run_backtest_config({
    "data": {"synthetic": {"symbols": ["AAA", "BBB", "CCC"], "periods": 756, "seed": 7}},
    "strategy": {"name": "xs_momentum", "params": {"lookback": 126, "top": 1}},
    "costs": {"commission_bps": "3"},
    "slippage": {"model": "sqrt_impact", "coefficient": "0.1"},
})
print(run.summary["performance"]["sharpe"])
vq.write_dashboard(run.payload, "report.html")
```

Để dùng dữ liệu của bạn, trỏ `"data"` tới một file CSV (`symbol,timestamp,open,high,low,close,volume`) hoặc tới một [data-source plugin](docs/plugins.md).

| Order book | Live stream |
|---|---|
| ![Order book](docs/assets/app-orderbook.webp) | ![Live](docs/assets/app-live.webp) |

## Tài liệu

Tài liệu chi tiết viết bằng tiếng Anh:

| | |
|---|---|
| [Getting started](docs/getting-started.md) | Cài đặt, app, CLI, dữ liệu riêng |
| [Configuration](docs/configuration.md) | Mọi trường của config backtest và order book |
| [CLI reference](docs/cli.md) · [Python API](docs/python-api.md) | Lệnh CLI và cách dùng thư viện |
| [Plugins](docs/plugins.md) | Mở rộng bằng gói plugin |
| [Architecture](docs/architecture.md) · [Methodology](docs/methodology.md) | Thiết kế, bất biến, giới hạn |

## Trạng thái và giới hạn

VietQuant đang ở giai đoạn trước 1.0 (`0.0.0.dev0`), API còn có thể thay đổi. Dự án **không kết nối broker hay sàn giao dịch và không bao giờ đặt lệnh thật.** Dữ liệu đi kèm là dữ liệu tổng hợp. Mô hình dòng lệnh chỉ mang tính minh họa, chưa được hiệu chỉnh theo bất kỳ sàn nào. Mọi kết quả đều là mô phỏng, không chứng minh khả năng sinh lời khi giao dịch thật, và không phải khuyến nghị đầu tư. Xem thêm [methodology](docs/methodology.md).

## Đóng góp

Mọi issue và pull request đều được hoan nghênh. Vui lòng đọc [CONTRIBUTING](CONTRIBUTING.md) và [Code of Conduct](CODE_OF_CONDUCT.md). Nếu phát hiện lỗ hổng bảo mật, hãy báo cáo theo hướng dẫn trong [SECURITY](SECURITY.md).

## Giấy phép

[Apache License 2.0](LICENSE) © 2026 Nguyen Thai Cong (Harry Riddle)
