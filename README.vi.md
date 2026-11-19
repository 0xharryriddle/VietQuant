<div align="center">

# VietQuant

**Bộ công cụ nghiên cứu giao dịch định lượng chạy cục bộ, không có dependency khi chạy.**

Backtest chiến lược nhiều tài sản, mô phỏng sổ lệnh giới hạn (limit order book), kiểm tra chất lượng dữ liệu, nghiên cứu feature và chế độ thị trường (market regime), rồi chia sẻ kết quả dưới dạng dashboard mở offline. Dùng được qua app, CLI, thư viện Python hoặc package R.

[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776AB.svg?logo=python&logoColor=white)](pyproject.toml)
[![Runtime dependencies: none](https://img.shields.io/badge/runtime%20dependencies-none-brightgreen.svg)](docs/architecture.md#invariants)
[![R package](https://img.shields.io/badge/R-package-276DC3.svg?logo=r&logoColor=white)](docs/r.md)
[![Status: pre-alpha](https://img.shields.io/badge/status-pre--alpha-orange.svg)](#trạng-thái-dự-án)

[Tài liệu](docs/README.md) · [Hướng dẫn từng bước](#hướng-dẫn-từng-bước) · [Hình ảnh trực quan](#hình-ảnh-trực-quan) · [Ví dụ](examples/README.md) · [Changelog](CHANGELOG.md) · [English](README.md)

![Dashboard backtest](docs/assets/viz-backtest.webp)

</div>

## Vì sao chọn VietQuant

- **Trung thực ngay từ thiết kế.** Lệnh khớp sớm nhất ở bar kế tiếp, chỉ báo chỉ dùng các bar đã đóng, và mọi biến thể có look-ahead (chỉ để minh họa) đều được gắn nhãn. Quét tham số báo cáo deflated Sharpe ratio, và bộ lọc regime được so với bộ lọc ngẫu nhiên.
- **Không có dependency khi chạy.** Phần lõi là Python thuần. pandas, polars, Arrow, DuckDB và Gymnasium là extra tùy chọn, chỉ được import khi bạn dùng tới.
- **Cục bộ và riêng tư.** Mọi thứ chạy trên máy bạn. App và live server chỉ lắng nghe trên loopback, còn dashboard là một file HTML duy nhất, mở được offline.
- **Tái lập được.** Mỗi lần chạy được mô tả bằng một config JSON, mọi thành phần ngẫu nhiên nhận seed, và cùng đầu vào cho cùng kết quả.

## Tính năng

| Mảng | Nội dung |
|---|---|
| **Backtest** | Engine event-driven trên bar cho nhiều tài sản, kế toán `Decimal` chính xác, phí và thuế, mô hình slippage và market impact, giới hạn tỷ lệ tham gia khối lượng, đòn bẩy và bán khống. Năm chiến lược có sẵn và API viết chiến lược gọn nhẹ. |
| **Phân tích hiệu quả** | Sharpe, Sortino, Calmar, drawdown, VaR/CVaR, beta và alpha so với benchmark, thống kê giao dịch, IC của factor, và quét tham số kèm deflated Sharpe ratio. |
| **Market regime** | Phân loại xu hướng/đi ngang × êm/biến động mạnh có hysteresis, Gaussian HMM nhân quả, GARCH, ADX, efficiency ratio, kiểm định Hurst và variance ratio, độ bền của regime và độ trễ của chỉ báo. |
| **Phân tích theo từng lệnh** | R-multiple, MAE/MFE, khoảng tin cậy bootstrap theo nhóm có kiểm soát false discovery, heatmap 2D, và kiểm định bộ lọc (walk-forward, so với bộ lọc ngẫu nhiên, holdout dùng một lần). |
| **Reinforcement learning** | Bốn môi trường chạy trên chính các bộ mô phỏng của kit: giao dịch một tài sản, phân bổ danh mục, thực thi lệnh tối ưu và market making. Quan sát nhân quả, khớp ở bar kế tiếp hoặc ngay trong sổ lệnh, chi phí tường minh, episode có seed, wrapper, agent tham chiếu, baseline theo luật, đánh giá ngoài mẫu theo cặp, và adapter Gymnasium. |
| **Vi cấu trúc thị trường** | Order book L3 khớp theo giá rồi thời gian, mô phỏng dòng lệnh Hawkes, market maker Avellaneda–Stoikov, microprice, order-flow imbalance và Kyle's λ. |
| **Data engineering** | Nguồn CSV, Parquet và DuckDB SQL, resample, kiểm tra chất lượng dữ liệu dùng được làm cổng trong pipeline, và bảng kết quả dạng tidy cho pandas, polars và Arrow. |
| **Feature và factor** | Hơn 30 chỉ báo không bị look-ahead, feature panel có nhãn lợi suất tương lai, báo cáo IC và lợi suất theo quantile, chia train/test theo thời gian có embargo. |
| **Trực quan hóa** | Dashboard HTML độc lập cho backtest, order book, tập dữ liệu, nghiên cứu regime và thí nghiệm RL; tearsheet để in; biểu đồ SVG tĩnh; hiển thị trực tiếp trong Jupyter, VS Code và Colab. |
| **Giao diện** | App web cục bộ ưu tiên bàn phím, CLI `vietquant`, API Python nạp lười (lazy), và package R trả về tibble, hỗ trợ `autoplot`. |
| **Công cụ nghiên cứu** | Dữ liệu point-in-time theo revision, purged walk-forward, và snapshot store định danh theo nội dung. |
| **Mở rộng** | Chiến lược, nguồn dữ liệu, mô hình phí/slippage và market maker phát hành được dưới dạng gói plugin thông thường. |

## Cài đặt

VietQuant cần Python 3.11 trở lên. Gói chưa có trên PyPI; hãy cài từ GitHub:

```bash
pip install "git+https://github.com/0xharryriddle/VietQuant.git"
```

| Extra | Bổ sung | Lệnh cài |
|---|---|---|
| `data` | pandas, polars, pyarrow, duckdb | `pip install "vietquant[data] @ git+https://github.com/0xharryriddle/VietQuant.git"` |
| `rl` | gymnasium | `pip install "vietquant[rl] @ git+https://github.com/0xharryriddle/VietQuant.git"` |
| `all` | cả hai | `pip install "vietquant[all] @ git+https://github.com/0xharryriddle/VietQuant.git"` |

Với R: chạy `remotes::install_github("0xharryriddle/VietQuant", subdir = "r/vietquant")`, sau đó `vietquant::vq_install()`. Xem [R](docs/r.md).

## Bắt đầu nhanh

Mỗi dashboard bên dưới đến từ một lệnh trên các ví dụ dữ liệu tổng hợp đi kèm:

```bash
vietquant lab backtest examples/lab/backtest_momentum.json --html momentum.html  # backtest, quét tham số, báo cáo factor
vietquant lab book examples/lab/orderbook.json --html book.html                  # order book và market maker
vietquant regime study examples/lab/regime_study.json --html regimes.html        # market regime và kiểm định
vietquant rl run examples/lab/rl_execution.json --html rl.html                   # huấn luyện và đánh giá một agent RL
vietquant data inspect examples/data/bars_dirty.csv --html quality.html          # kiểm tra chất lượng dữ liệu
vietquant app --open                                                             # tất cả những thứ trên, tương tác trực tiếp
```

Cùng config đó, chạy bằng Python:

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

Và bằng R:

```r
library(vietquant)
bt <- vq_backtest(list(
  data     = list(synthetic = list(symbols = c("AAA", "BBB"), periods = 504, seed = 7)),
  strategy = list(name = "sma_crossover", params = list(fast = 10, slow = 40))
))
ggplot2::autoplot(bt, "drawdown")
```

Để dùng dữ liệu của bạn, trỏ `"data"` tới file CSV hoặc Parquet, một truy vấn DuckDB hoặc một [data-source plugin](docs/plugins.md).

## Hướng dẫn từng bước

Các bài hướng dẫn (viết bằng tiếng Anh) chạy trọn vẹn trên dữ liệu tổng hợp.

| # | Bài | Bạn sẽ học cách |
|---|---|---|
| 1 | [Your first backtest](docs/tutorials/01-first-backtest.md) | Viết config, chạy, đọc summary và dashboard, thêm chi phí và quét tham số. |
| 2 | [Bring your own data](docs/tutorials/02-your-own-data.md) | Kiểm tra CSV, chuyển đổi và resample, backtest rồi xuất bảng kết quả. |
| 3 | [Write a strategy](docs/tutorials/03-write-a-strategy.md) | Kế thừa `Strategy`, chạy từ config, đóng gói thành plugin. |
| 4 | [Feature and factor research](docs/tutorials/04-feature-research.md) | Dựng feature panel không look-ahead, đánh giá factor, chuyển sang pandas. |
| 5 | [Market regimes](docs/tutorials/05-market-regimes.md) | Nhận diện regime, lọc chiến lược theo regime, phân tích lệnh và kiểm định bộ lọc. |
| 6 | [Order books and market making](docs/tutorials/06-order-books-and-market-making.md) | Mô phỏng dòng lệnh Hawkes, chạy market maker, stream order book trực tiếp. |
| 7 | [The R workflow](docs/tutorials/07-r-workflow.md) | Làm cùng các nghiên cứu đó từ R với tibble, `autoplot` và dashboard. |
| 8 | [Reinforcement learning](docs/tutorials/08-reinforcement-learning.md) | Điều khiển môi trường, huấn luyện agent, và so với baseline trên dữ liệu ngoài mẫu. |

Notebook chạy được nằm trong [`examples/notebooks`](examples/notebooks): từ dữ liệu tới backtest, nghiên cứu feature, market regime, và reinforcement learning.

## Hình ảnh trực quan

Các panel dưới đây được xuất từ dashboard do các lệnh ở phần [bắt đầu nhanh](#bắt-đầu-nhanh) tạo ra. Dashboard tương tác được (zoom, kéo, xoay, sắp xếp) và chạy hoàn toàn offline.

### Phân tích backtest

![Equity so với benchmark](docs/assets/gallery/backtest-equity.webp)

| Đường underwater | Rolling Sharpe |
|---|---|
| ![Đường underwater](docs/assets/gallery/backtest-underwater.webp) | ![Rolling Sharpe](docs/assets/gallery/backtest-rolling-sharpe.webp) |
| **Lợi suất theo tháng** | **Phân phối lợi suất** |
| ![Lợi suất theo tháng](docs/assets/gallery/backtest-monthly-returns.webp) | ![Phân phối lợi suất](docs/assets/gallery/backtest-return-distribution.webp) |
| **Phân bổ theo thời gian** | **Phân tích giao dịch** |
| ![Phân bổ](docs/assets/gallery/backtest-allocation.webp) | ![Lợi suất giao dịch theo thời gian nắm giữ](docs/assets/gallery/backtest-trade-analysis.webp) |

![Giá và các lệnh khớp](docs/assets/gallery/backtest-price-fills.webp)

### Quét tham số và nghiên cứu factor

| Heatmap quét tham số | Bề mặt 3D |
|---|---|
| ![Heatmap quét tham số](docs/assets/gallery/sweep-heatmap.webp) | ![Bề mặt 3D](docs/assets/gallery/sweep-surface.webp) |
| **Lợi suất trung bình theo quantile** | **IC theo kỳ hạn** |
| ![Lợi suất theo quantile](docs/assets/gallery/factor-quantile-returns.webp) | ![IC decay](docs/assets/gallery/factor-ic-decay.webp) |

### Market regime

![Giá kèm dải regime nhân quả](docs/assets/gallery/regime-price-bands.webp)

![Xác suất trạng thái HMM](docs/assets/gallery/regime-hmm-probabilities.webp)

| ACF của lợi suất | ACF của trị tuyệt đối lợi suất |
|---|---|
| ![ACF của lợi suất](docs/assets/gallery/regime-acf-returns.webp) | ![ACF của trị tuyệt đối lợi suất](docs/assets/gallery/regime-acf-abs-returns.webp) |
| **Ma trận chuyển trạng thái** | **Độ dài regime so với độ trễ chỉ báo** |
| ![Ma trận chuyển trạng thái](docs/assets/gallery/regime-transition-matrix.webp) | ![Độ dài regime](docs/assets/gallery/regime-spell-durations.webp) |
| **Whipsaw có và không có hysteresis** | **Nhãn nhân quả so với nhãn look-ahead** |
| ![Whipsaw](docs/assets/gallery/regime-whipsaw.webp) | ![So sánh look-ahead](docs/assets/gallery/regime-lookahead.webp) |

![Equity theo bốn cách dùng regime](docs/assets/gallery/regime-four-uses.webp)

### Phân tích theo từng lệnh và kiểm định bộ lọc

| R-multiple theo nhóm chỉ báo | R trung bình theo hai chỉ báo |
|---|---|
| ![R theo nhóm kèm khoảng tin cậy bootstrap](docs/assets/gallery/trades-r-by-bin.webp) | ![Heatmap 2D của R trung bình](docs/assets/gallery/trades-heatmap.webp) |
| **MAE so với MFE** | **Đường ngưỡng** |
| ![MAE so với MFE](docs/assets/gallery/trades-mae-mfe.webp) | ![Đường ngưỡng làm mượt theo plateau](docs/assets/gallery/validation-threshold-curve.webp) |
| **Walk-forward, ngoài mẫu** | **So với bộ lọc ngẫu nhiên** |
| ![Equity ngoài mẫu ghép nối](docs/assets/gallery/validation-walk-forward.webp) | ![So với bộ lọc ngẫu nhiên](docs/assets/gallery/validation-random-filters.webp) |

### Order book và market making

| Order book 3D | Độ sâu tích lũy |
|---|---|
| ![Order book 3D](docs/assets/gallery/book-3d.webp) | ![Độ sâu tích lũy](docs/assets/gallery/book-depth.webp) |

![Heatmap thanh khoản](docs/assets/gallery/book-liquidity-heatmap.webp)

![Giá chào Avellaneda–Stoikov quanh giá mid](docs/assets/gallery/book-maker-quotes.webp)

| Volume profile | Phân rã P&L của market maker |
|---|---|
| ![Volume profile](docs/assets/gallery/book-volume-profile.webp) | ![Phân rã P&L](docs/assets/gallery/book-maker-pnl.webp) |

### Reinforcement learning

![Dashboard thí nghiệm RL](docs/assets/viz-rl.webp)

| Lợi suất test trung bình so với baseline | Lợi suất test theo từng episode |
|---|---|
| ![Lợi suất test trung bình kèm khoảng tin cậy](docs/assets/gallery/rl-test-returns.webp) | ![Lợi suất test theo từng episode](docs/assets/gallery/rl-episode-returns.webp) |

![Episode thực thi lệnh: agent so với TWAP, aggressive và passive](docs/assets/gallery/rl-execution-rollout.webp)

![Phân phối hành động của agent so với một baseline](docs/assets/gallery/rl-action-distribution.webp)

![Episode danh mục: agent so với equal weight và inverse volatility](docs/assets/gallery/rl-portfolio-rollout.webp)

![Episode market making: agent so với Avellaneda–Stoikov và fixed spread](docs/assets/gallery/rl-market-making-rollout.webp)

### Chất lượng dữ liệu

![Dashboard chất lượng dữ liệu](docs/assets/viz-dataset.webp)

## Tài liệu

Tài liệu chi tiết viết bằng tiếng Anh:

| Hướng dẫn | Nội dung |
|---|---|
| [Getting started](docs/getting-started.md) | Cài đặt, app, CLI và dữ liệu riêng |
| [Configuration](docs/configuration.md) | Mọi trường của config backtest và order book |
| [Data engineering](docs/data.md) | Bảng, nguồn file và SQL, resample, kiểm tra chất lượng, xuất kết quả |
| [Features and factors](docs/features.md) | Feature panel, cam kết chống rò rỉ dữ liệu, báo cáo factor |
| [Market regimes](docs/regimes.md) | Nhận diện regime, độ bền, bộ lọc regime và cách kiểm định |
| [Reinforcement learning](docs/rl.md) | Môi trường, wrapper, agent, đánh giá trung thực, Gymnasium |
| [Visualization](docs/visualization.md) | Dashboard, tearsheet, biểu đồ SVG, notebook |
| [Python API](docs/python-api.md) · [CLI](docs/cli.md) · [R](docs/r.md) | Dùng thư viện, mọi lệnh CLI, package R |
| [Plugins](docs/plugins.md) | Mở rộng VietQuant bằng gói plugin |
| [Architecture](docs/architecture.md) · [Methodology](docs/methodology.md) | Thiết kế và bất biến; những gì bộ mô phỏng mô hình hóa và các thiên lệch cần tránh |

## Trạng thái dự án

VietQuant đang ở giai đoạn trước 1.0 (`0.0.0.dev0`). API công khai là tập tên trong `vietquant.__all__`; API vẫn có thể thay đổi, và mọi thay đổi đều được ghi trong [changelog](CHANGELOG.md).

> [!IMPORTANT]
> VietQuant **không kết nối với broker hay sàn giao dịch và không bao giờ đặt lệnh thật.** Dữ liệu đi kèm là dữ liệu tổng hợp, và bộ mô phỏng dòng lệnh chỉ mang tính minh họa, không được hiệu chỉnh theo sàn nào. Kết quả là mô phỏng, không phải bằng chứng về hiệu quả giao dịch thực tế, và không có nội dung nào là khuyến nghị đầu tư. Hãy đọc [methodology](docs/methodology.md) trước khi rút ra kết luận.

## Đóng góp

Mọi báo lỗi, đề xuất tính năng và pull request đều được hoan nghênh. Bắt đầu với [CONTRIBUTING](CONTRIBUTING.md) (cài đặt, cổng kiểm tra cục bộ và quy tắc viết code), và tuân theo [Code of Conduct](CODE_OF_CONDUCT.md). Báo cáo lỗ hổng bảo mật một cách riêng tư theo hướng dẫn trong [SECURITY](SECURITY.md).

## Trích dẫn

Nếu VietQuant hỗ trợ nghiên cứu của bạn, vui lòng trích dẫn. Nút **Cite this repository** của GitHub đọc từ [`CITATION.cff`](CITATION.cff).

## Giấy phép

Phát hành theo [Apache License 2.0](LICENSE). Bản quyền © 2026 Nguyen Thai Cong (Harry Riddle). Xem [NOTICE](NOTICE).
