# VietQuant

**Bộ công cụ nghiên cứu định lượng chạy cục bộ**, gồm backtest đa tài sản, mô phỏng sổ lệnh (limit order book), kiểm tra chất lượng dữ liệu, nghiên cứu feature và factor, phân tích hiệu suất và dashboard tương tác. Bạn có thể dùng VietQuant như một app, qua CLI, như thư viện Python hoặc như package R. Phần lõi viết bằng Python thuần, không có runtime dependency và chạy hoàn toàn trên máy của bạn.

[English](README.md) · [Tài liệu](docs/README.md) · [Changelog](CHANGELOG.md) · [Đóng góp](CONTRIBUTING.md)

![Backtest trong VietQuant app](docs/assets/app-backtest.webp)

## Tính năng

- **Backtest:** engine event-driven trên bar, hỗ trợ nhiều tài sản. Lệnh khớp sớm nhất ở bar kế tiếp. Kế toán dùng `Decimal` chính xác, có phí, thuế, slippage và market impact, giới hạn tỷ lệ tham gia khối lượng, đòn bẩy và bán khống.
- **Chiến lược:** 5 chiến lược có sẵn (buy-and-hold, SMA crossover, cross-sectional momentum, z-score reversion, inverse volatility) và API gọn để tự viết chiến lược.
- **Phân tích:** Sharpe, Sortino, Calmar, drawdown, VaR/CVaR, beta/alpha so với benchmark, thống kê giao dịch, IC của factor. Khi quét tham số, kết quả kèm **deflated Sharpe ratio** để lộ rõ overfitting.
- **Vi cấu trúc thị trường:** order book L3 khớp theo giá rồi thời gian, mô phỏng dòng lệnh Hawkes, market maker Avellaneda–Stoikov, cùng các chỉ số microprice, order-flow imbalance và Kyle's λ.
- **Trực quan hóa:** dashboard HTML độc lập cho backtest, order book và tập dữ liệu, gồm order book 3D vẽ bằng WebGL và bề mặt 3D cho kết quả quét tham số. Dashboard mở được offline, không cần CDN. Ngoài ra còn có tearsheet để in, biểu đồ SVG tĩnh, và hiển thị trực tiếp trong Jupyter, VS Code và Colab.
- **Data engineering:** nguồn dữ liệu CSV, Parquet và DuckDB SQL, resample bar, kiểm tra chất lượng dữ liệu (gap, trùng lặp, OHLC sai, outlier, giá đứng yên) dùng được làm cổng kiểm tra trong pipeline, và các bảng kết quả dạng tidy cho pandas, polars và Arrow (extra `[data]`).
- **Data science:** hơn 20 chỉ báo không bị look-ahead, feature panel có nhãn lợi suất tương lai, báo cáo IC và lợi suất theo nhóm quantile của factor, và chia train/test theo thời gian có khoảng embargo.
- **Chế độ thị trường (market regime):** phân loại xu hướng/đi ngang × êm/biến động mạnh có hysteresis, Gaussian HMM nhân quả, GARCH, ADX, efficiency ratio, Hurst và kiểm định variance ratio, chẩn đoán ACF, độ bền của regime và độ trễ của chỉ báo. Phân tích theo từng lệnh (R-multiple, MAE/MFE, khoảng tin cậy bootstrap theo nhóm, heatmap) và kiểm định bộ lọc (walk-forward, so với bộ lọc ngẫu nhiên, holdout dùng một lần) giúp bộ lọc regime không tự lừa mình.
- **R:** package `vietquant` cho R (qua reticulate) trả về tibble, hỗ trợ `autoplot` và dùng chung các dashboard.
- **App:** `vietquant app` là giao diện web cục bộ viết bằng vanilla JS, nhẹ và nhanh, ưu tiên bàn phím, có giao diện sáng và tối.
- **Mở rộng:** chiến lược, nguồn dữ liệu, mô hình phí/slippage và market maker có thể phát hành dưới dạng gói plugin.
- **Công cụ nghiên cứu:** dữ liệu point-in-time theo revision, purged walk-forward, snapshot store định danh theo nội dung, môi trường Gymnasium cho market making (extra `[rl]`).

## Cài đặt

```bash
pip install "git+https://github.com/0xharryriddle/VietQuant.git"                   # Python ≥ 3.11, không dependency
pip install "vietquant[data] @ git+https://github.com/0xharryriddle/VietQuant.git" # kèm pandas, polars, pyarrow, duckdb
pip install "vietquant[all] @ git+https://github.com/0xharryriddle/VietQuant.git"  # kèm thêm gymnasium
```

Với R: `remotes::install_github("0xharryriddle/VietQuant", subdir = "r/vietquant")`, sau đó chạy `vietquant::vq_install()`.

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

Để dùng dữ liệu của bạn, trỏ `"data"` tới file CSV, file Parquet, một truy vấn DuckDB hoặc một [data-source plugin](docs/plugins.md). Với các tác vụ dữ liệu:

```bash
vietquant data inspect bars.parquet --html quality.html   # kiểm tra dữ liệu; exit 1 nếu có lỗi
vietquant data export-backtest config.json --out results --format parquet
```

Nghiên cứu market regime ([hướng dẫn](docs/regimes.md)):

```bash
vietquant regime study examples/lab/regime_study.json --html regimes.html
```

| Order book | Chất lượng dữ liệu |
|---|---|
| ![Order book](docs/assets/app-orderbook.webp) | ![Chất lượng dữ liệu](docs/assets/viz-dataset.webp) |

![Nghiên cứu market regime](docs/assets/viz-regime.webp)

## Tài liệu

Tài liệu chi tiết viết bằng tiếng Anh:

| | |
|---|---|
| [Getting started](docs/getting-started.md) | Cài đặt, app, CLI, dữ liệu riêng |
| [Configuration](docs/configuration.md) | Mọi trường của config backtest và order book |
| [Data engineering](docs/data.md) · [Features & factors](docs/features.md) | File, SQL, kiểm tra chất lượng, feature panel, báo cáo factor |
| [Market regimes](docs/regimes.md) | Nhận diện regime, độ bền, bộ lọc và cách kiểm định |
| [Visualization](docs/visualization.md) · [R](docs/r.md) | Dashboard, tearsheet, SVG, notebook; package R |
| [CLI reference](docs/cli.md) · [Python API](docs/python-api.md) | Lệnh CLI và cách dùng thư viện |
| [Plugins](docs/plugins.md) | Mở rộng bằng gói plugin |
| [Architecture](docs/architecture.md) · [Methodology](docs/methodology.md) | Thiết kế, bất biến, giới hạn |

Notebook mẫu: [`examples/notebooks`](examples/notebooks).

## Trạng thái và giới hạn

VietQuant đang ở giai đoạn trước 1.0 (`0.0.0.dev0`), API còn có thể thay đổi. Dự án **không kết nối broker hay sàn giao dịch và không bao giờ đặt lệnh thật.** Dữ liệu đi kèm là dữ liệu tổng hợp. Mô hình dòng lệnh chỉ mang tính minh họa, chưa được hiệu chỉnh theo bất kỳ sàn nào. Mọi kết quả đều là mô phỏng, không chứng minh khả năng sinh lời khi giao dịch thật, và không phải khuyến nghị đầu tư. Xem thêm [methodology](docs/methodology.md).

## Đóng góp

Mọi issue và pull request đều được hoan nghênh. Vui lòng đọc [CONTRIBUTING](CONTRIBUTING.md) và [Code of Conduct](CODE_OF_CONDUCT.md). Nếu phát hiện lỗ hổng bảo mật, hãy báo cáo theo hướng dẫn trong [SECURITY](SECURITY.md).

## Giấy phép

[Apache License 2.0](LICENSE) © 2026 Nguyen Thai Cong (Harry Riddle)
