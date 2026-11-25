<div align="center">

# VietQuant

**Hạ tầng nghiên cứu và giao dịch định lượng, từ backtest tới paper trading và giao dịch thật.**

Backtest theo đúng luật của sàn cho Việt Nam (HOSE, HNX, UPCoM, VN30F), cổ phiếu Mỹ, crypto, FX và futures; chạy cùng một mã chiến lược ở chế độ replay, paper và live; thu thập dữ liệu thị trường vào data lake cục bộ; tối ưu danh mục, huấn luyện mô hình ML và deep RL, và theo dõi mọi thí nghiệm. Dùng được qua app, CLI, API server, thư viện Python hoặc package R.

[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776AB.svg?logo=python&logoColor=white)](pyproject.toml)
[![Core dependencies: none](https://img.shields.io/badge/core%20dependencies-none-brightgreen.svg)](docs/architecture.md#invariants)
[![R package](https://img.shields.io/badge/R-package-276DC3.svg?logo=r&logoColor=white)](docs/r.md)
[![Status: pre-alpha](https://img.shields.io/badge/status-pre--alpha-orange.svg)](#trạng-thái-dự-án)

[Tài liệu](docs/README.md) · [Hướng dẫn từng bước](#hướng-dẫn-từng-bước) · [Hình ảnh trực quan](#hình-ảnh-trực-quan) · [Ví dụ](examples/README.md) · [Changelog](CHANGELOG.md) · [English](README.md)

![Dashboard backtest](docs/assets/viz-backtest.webp)

</div>

## Vì sao chọn VietQuant

- **Trung thực ngay từ thiết kế.** Lệnh khớp sớm nhất ở bar kế tiếp, chỉ báo chỉ dùng các bar đã đóng, và mọi biến thể có look-ahead (chỉ để minh họa) đều được gắn nhãn. Quét tham số báo cáo deflated Sharpe ratio, mô hình được kiểm định bằng purged walk-forward, và mỗi nhà cung cấp dữ liệu ghi rõ những gì đã được kiểm tra với dịch vụ thật.
- **Một đường code duy nhất.** Chiến lược trên bar chạy nguyên vẹn trong engine backtest, trong replay của runtime sự kiện, trên luồng dữ liệu thật với sàn paper, và qua broker; runtime tái lập chính xác các lệnh khớp của engine backtest.
- **Luật sàn là dữ liệu.** Biên độ giá, bước giá, lô chẵn, thanh toán T+2, phiên khớp lệnh định kỳ ATO/ATC, thuế bán, lịch nghỉ và sự kiện doanh nghiệp được áp dụng giống nhau trong backtest, sàn mô phỏng và kiểm soát rủi ro trước giao dịch.
- **Lõi không có dependency.** Phần lõi là Python thuần. pandas, DuckDB, NumPy, scikit-learn, LightGBM, PyTorch, websockets và lõi Rust là tùy chọn, chỉ được import khi bạn dùng tới.
- **Cục bộ và tái lập được.** Mọi thứ chạy trên máy bạn. Mỗi lần chạy được mô tả bằng một config JSON, mọi thành phần ngẫu nhiên nhận seed, và kho thí nghiệm lưu hash của config, phiên bản code và dấu vân tay của dữ liệu.

## Tính năng

| Mảng | Nội dung |
|---|---|
| **Thị trường** | Hồ sơ sàn HOSE, HNX, UPCoM và VN30F (lịch nghỉ chính thức, âm lịch, biên độ giá, lô, T+2, ATO/ATC, thuế), cổ phiếu Mỹ (lịch NYSE, T+1), crypto spot và perpetual, FX 24/5 và futures CME. |
| **Backtest** | Engine event-driven trên bar cho nhiều tài sản, kế toán `Decimal` chính xác, luật sàn, sự kiện doanh nghiệp, phí và thuế, mô hình slippage và market impact, giới hạn tỷ lệ tham gia khối lượng, đòn bẩy và bán khống. Engine vector hóa bằng NumPy cùng quy ước thời điểm khớp cho các lần quét lớn. |
| **Runtime giao dịch** | Event bus, quản lý lệnh, kiểm soát rủi ro trước giao dịch có kill switch, kế toán có thanh toán T+n, sàn mô phỏng, paper và broker, ghi và replay tất định. Adapter cho Binance, Coinbase, Kraken, CCXT, Alpaca, OANDA, Finnhub, yfinance, FRED, SSI và DNSE. |
| **Data lake** | Parquet phân vùng với số thập phân chính xác, DuckDB SQL, nạp dữ liệu tăng dần từ nhà cung cấp, ghi sự kiện, gộp file và hash nội dung. |
| **Xây dựng danh mục** | Hiệp phương sai Ledoit–Wolf và EWMA, tối ưu minimum-variance, mean–variance, maximum-Sharpe, risk parity, HRP và Black–Litterman, đóng góp rủi ro, VaR/CVaR và mô hình rủi ro theo factor; danh mục học trọng số trực tiếp từ tín hiệu sau phí giao dịch, kiểm định double-selection cho factor mới, và phần dư PCA ngoài mẫu cho chênh lệch thống kê. |
| **Machine learning** | Purged cross-validation và walk-forward, mô hình scikit-learn và LightGBM, huấn luyện gộp hoặc theo từng mã, đánh giá IC và theo quantile, R² ngoài mẫu so với dự báo bằng 0 và kiểm định Diebold–Mariano trên panel, khoảng dự báo conformal thích nghi, chiến lược dựa trên dự báo, và kho thí nghiệm có kiểm tra tái lập. |
| **Reinforcement learning** | Mười lăm môi trường có lời giải giải tích hoặc baseline theo luật để đối chiếu: giao dịch, phân bổ danh mục, thực thi lệnh tối ưu, thanh lý Almgren–Chriss, định tuyến lệnh thông minh, market making, deep hedging, thực hiện quyền chọn kiểu Mỹ, quản lý tài sản Merton, giao dịch cặp, chênh lệch thống kê nhiều tài sản trên phần dư factor, cổ phiếu Việt Nam theo luật HOSE, chọn chiến lược, runtime sự kiện và thị trường nhiều agent. Agent dạng bảng, tuyến tính, policy gradient, actor-critic (A2C, PPO), nhạy cảm rủi ro, dựa trên mô hình, bandit, offline (FQI, CQL, IQL) và học bắt chước, cùng agent Stable-Baselines3 và họ DQN viết bằng PyTorch. Đánh giá off-policy, walk-forward cho RL, CSCV/PBO và deflated Sharpe, kiểm tra độ bền và stress test, tìm siêu tham số kèm báo cáo thiên lệch do chọn lọc, huấn luyện nhiều agent, và adapter Gymnasium. |
| **Vi cấu trúc thị trường** | Order book L3 khớp theo giá rồi thời gian, có phiên khớp lệnh định kỳ, mô phỏng dòng lệnh Hawkes, thị trường dựa trên agent, market maker Avellaneda–Stoikov, microprice, order-flow imbalance và Kyle's λ. Lõi Rust tùy chọn cho order book và phiên khớp định kỳ. |
| **Phân tích và regime** | Sharpe, Sortino, Calmar, drawdown, VaR/CVaR, VaR conformal thích nghi kèm kiểm định Kupiec, IC của factor, deflated Sharpe ratio; regime xu hướng/đi ngang × êm/biến động mạnh, HMM nhân quả, mô hình bước nhảy thống kê (statistical jump model), GARCH; phân tích theo từng lệnh và kiểm định bộ lọc. |
| **Mô phỏng và định giá** | Thị trường tổng hợp (GBM, Heston, rough Bergomi, bước nhảy Merton, OU, GARCH, chuyển regime, cặp đồng tích hợp, mô hình factor có phần dư hồi quy về trung bình), ước lượng độ nhám (roughness), bootstrap, hiệu chỉnh tham số và kịch bản stress; Black–Scholes, biến động ngầm định, cây nhị thức cho quyền chọn kiểu Mỹ và Longstaff–Schwartz. |
| **Data engineering** | Nguồn CSV, Parquet và DuckDB SQL, resample, kiểm tra chất lượng dữ liệu dùng được làm cổng trong pipeline, hơn 30 feature không look-ahead, và bảng kết quả dạng tidy cho pandas, polars và Arrow. |
| **Trực quan hóa** | Dashboard HTML độc lập cho backtest, order book, tập dữ liệu, regime, thí nghiệm RL, walk-forward RL, tìm siêu tham số, RL offline và huấn luyện nhiều agent, danh mục, phiên giao dịch và lịch sàn; tearsheet; biểu đồ SVG; hiển thị trong notebook. |
| **Giao diện** | App web cục bộ, CLI `vietquant`, API server REST và WebSocket có xác thực, image Docker, API Python nạp lười (lazy), và package R. |
| **Mở rộng** | Chiến lược, nguồn dữ liệu, mô hình phí/slippage, market maker, hồ sơ sàn và nhà cung cấp dữ liệu phát hành được dưới dạng plugin thông thường. |

## Cài đặt

VietQuant cần Python 3.11 trở lên. Gói chưa có trên PyPI; hãy cài từ GitHub:

```bash
pip install "git+https://github.com/0xharryriddle/VietQuant.git"
```

| Extra | Bổ sung | Lệnh cài |
|---|---|---|
| `data` | pandas, polars, pyarrow, duckdb (nguồn file, data lake) | `pip install "vietquant[data] @ git+https://github.com/0xharryriddle/VietQuant.git"` |
| `live` | websockets, msgpack (luồng dữ liệu và broker) | `pip install "vietquant[live] @ git+…"` |
| `providers` | ccxt, yfinance | `pip install "vietquant[providers] @ git+…"` |
| `fast` | numpy (engine vector hóa) | `pip install "vietquant[fast] @ git+…"` |
| `ml` | numpy, scikit-learn, lightgbm | `pip install "vietquant[ml] @ git+…"` |
| `rl` | gymnasium (adapter Gymnasium) | `pip install "vietquant[rl] @ git+…"` |
| `studio` | matplotlib (biểu đồ PNG cho báo cáo Studio) | `pip install "vietquant[studio] @ git+…"` |
| `drl` | PyTorch, Stable-Baselines3, sb3-contrib | `pip install "vietquant[drl] @ git+…"` |
| `all` | mọi extra trừ `drl` | `pip install "vietquant[all] @ git+…"` |

Lõi Rust tùy chọn được build bằng `maturin develop --release -m rust/vietquant-core/Cargo.toml`; image Docker chạy API server (xem [deployment](docs/deployment.md)).

Với R: chạy `remotes::install_github("0xharryriddle/VietQuant", subdir = "r/vietquant")`, sau đó `vietquant::vq_install()`. Xem [R](docs/r.md).

## Bắt đầu nhanh

Mỗi dashboard bên dưới đến từ một lệnh trên các ví dụ dữ liệu tổng hợp đi kèm:

```bash
vietquant lab backtest examples/lab/backtest_momentum.json --html momentum.html  # backtest, quét tham số, báo cáo factor
vietquant lab backtest examples/lab/backtest_vn_hose.json                        # cùng engine, theo luật HOSE
vietquant live run examples/live/backtest_sma.json                               # runtime sự kiện, cùng kết quả khớp lệnh
vietquant lab book examples/lab/orderbook.json --html book.html                  # order book và market maker
vietquant regime study examples/lab/regime_study.json --html regimes.html        # market regime và kiểm định
vietquant rl run examples/lab/rl_execution.json --html rl.html                   # huấn luyện và đánh giá một agent RL
vietquant rl walk-forward examples/rl/walk_forward.json --html wf.html           # huấn luyện lại và kiểm tra agent theo từng fold
vietquant rl offline examples/rl/offline.json --html offline.html                # RL offline, kiểm tra bằng đánh giá off-policy
vietquant data inspect examples/data/bars_dirty.csv --html quality.html          # kiểm tra chất lượng dữ liệu
vietquant app --open                                                             # tất cả những thứ trên, tương tác trực tiếp
```

Dữ liệu thị trường trực tiếp và paper trading trên các luồng crypto công khai không cần tài khoản:

```bash
vietquant providers                                                   # mỗi nhà cung cấp có gì và cần gì
vietquant feed tail binance --symbols BTCUSDT --channels trades --limit 5
vietquant live run examples/live/paper_binance_market_maker.json --duration 60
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

Các bài hướng dẫn (viết bằng tiếng Anh) chạy trọn vẹn trên dữ liệu tổng hợp (bài 12 dùng thêm một luồng dữ liệu công khai trực tiếp).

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
| 9 | [The Vietnamese market](docs/tutorials/09-vietnamese-market.md) | Backtest theo luật HOSE: biên độ giá, lô, T+2, lệnh ATC, thuế bán và sự kiện doanh nghiệp. |
| 10 | [Portfolio optimization](docs/tutorials/10-portfolio-optimization.md) | So sánh các ước lượng hiệp phương sai và bộ tối ưu, phân rã rủi ro, và backtest một danh mục tối ưu. |
| 11 | [A machine-learning pipeline](docs/tutorials/11-ml-pipeline.md) | Huấn luyện với purged walk-forward, đánh giá, backtest dự báo và lưu thí nghiệm. |
| 12 | [From backtest to paper trading](docs/tutorials/12-paper-trading.md) | Kiểm tra tính nhất quán của runtime, viết chiến lược theo tick, paper trading trên luồng dữ liệu thật, ghi và replay, dùng kill switch. |
| 13 | [Deep hedging and derivatives](docs/tutorials/13-deep-hedging-and-derivatives.md) | Định giá quyền chọn, phòng hộ một vị thế bán call có phí giao dịch so với delta và Whalley–Wilmott, và thực hiện quyền chọn kiểu Mỹ so với LSM. |
| 14 | [Offline RL and off-policy evaluation](docs/tutorials/14-offline-rl-and-ope.md) | Học từ các quyết định đã ghi lại bằng FQI, CQL và behaviour cloning, rồi kiểm tra bằng các ước lượng IS, WIS, doubly robust và FQE. |
| 15 | [Validating RL strategies](docs/tutorials/15-validating-rl-strategies.md) | Huấn luyện lại theo walk-forward, xác suất overfit của backtest, deflated Sharpe ratio, stress test và tìm siêu tham số trung thực. |
| 16 | [Multi-agent markets](docs/tutorials/16-multi-agent-markets.md) | Huấn luyện nhiều market maker cùng lúc, chạy fictitious self-play và league, đo exploitability và chất lượng thị trường. |
| 17 | [RL execution and deployment](docs/tutorials/17-rl-execution-and-deployment.md) | Thanh lý so với Almgren–Chriss, định tuyến lệnh giữa các sàn, và chạy agent đã huấn luyện trong một node paper trading. |
| 18 | [Research methods from the literature](docs/tutorials/18-research-methods.md) | Regime theo jump model và bẫy look-ahead của nó, VaR conformal, kiểm định dự báo và nhân tố, danh mục học từ tín hiệu với random features, rough volatility và bộ phân bổ CNN-transformer cho statistical arbitrage. |
| 19 | [Publishable market reports with Studio](docs/tutorials/19-studio-reports.md) | Tạo báo cáo thị trường hằng ngày, bài kiểm chứng huyền thoại, lịch sử chỉ số và báo cáo đánh giá độc lập chiến lược dưới dạng thread X, carousel TikTok, bài viết và biểu đồ song ngữ đã được kiểm tra. |

Notebook chạy được nằm trong [`examples/notebooks`](examples/notebooks): từ dữ liệu tới backtest, nghiên cứu feature, market regime, và reinforcement learning.

## Hình ảnh trực quan

Các panel dưới đây được xuất từ dashboard dựng trên các ví dụ dữ liệu tổng hợp đi kèm: các lệnh ở phần [bắt đầu nhanh](#bắt-đầu-nhanh), và với các panel thị trường, runtime, danh mục và agent là các hàm dựng trong [hướng dẫn trực quan hóa](docs/visualization.md#portfolio-runtime-market-and-agent-dashboards). Dashboard tương tác được (zoom, kéo, xoay, sắp xếp) và chạy hoàn toàn offline.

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

![Deep hedging: bộ phòng hộ CEM so với delta Black–Scholes, Whalley–Wilmott, Leland và không phòng hộ khi phí 0,2%](docs/assets/gallery/viz-rl-hedging.webp)

![Walk-forward cho RL: lợi suất từng fold và equity ngoài mẫu ghép nối của agent được huấn luyện lại, so với buy-and-hold và đứng ngoài](docs/assets/gallery/viz-rl-walk-forward.webp)

![RL offline: ước lượng importance sampling, doubly robust và fitted-Q so với giá trị online thật, kèm cỡ mẫu hiệu dụng](docs/assets/gallery/viz-rl-offline.webp)

![Tìm siêu tham số bằng Hyperband: điểm theo ngân sách của từng bracket và báo cáo thiên lệch do chọn lọc](docs/assets/gallery/viz-rl-tune.webp)

![Huấn luyện nhiều agent: hai market maker cùng học bên cạnh một trader, với spread, độ sâu và biến động theo từng vòng](docs/assets/gallery/viz-rl-marl.webp)

### Luật sàn

![HOSE năm 2026: các ngày nghỉ chính thức, các phiên giao dịch, bước giá và biên độ ±7% quanh giá tham chiếu 48.000 VND](docs/assets/gallery/viz-markets.webp)

### Runtime giao dịch

![Backtest momentum trên runtime sự kiện: giới hạn lỗ trong ngày kích hoạt kill switch (đường đứt nét) và các lệnh sau đó bị từ chối](docs/assets/gallery/viz-runtime.webp)

### Xây dựng danh mục

![Tám ngành tổng hợp: đường biên hiệu quả với sáu bộ tối ưu, tương quan theo thứ tự HRP, tỷ trọng, đóng góp rủi ro và phân rã rủi ro theo factor](docs/assets/gallery/viz-portfolio.webp)

### Thị trường dựa trên agent

![Thị trường mô phỏng nhiều agent: spread, imbalance và dòng lệnh, phân phối lợi suất đuôi dày so với phân phối chuẩn, và tự tương quan của lợi suất tuyệt đối vượt dải nhiễu trắng](docs/assets/gallery/viz-agents.webp)

### Chất lượng dữ liệu

![Dashboard chất lượng dữ liệu](docs/assets/viz-dataset.webp)

## Tài liệu

Tài liệu chi tiết viết bằng tiếng Anh:

| Hướng dẫn | Nội dung |
|---|---|
| [Getting started](docs/getting-started.md) | Cài đặt, app, CLI và dữ liệu riêng |
| [Configuration](docs/configuration.md) | Mọi trường của config backtest và order book, gồm luật sàn và sự kiện doanh nghiệp |
| [Markets](docs/markets.md) | Luật sàn cho Việt Nam, cổ phiếu Mỹ, crypto, FX và futures |
| [Live trading](docs/live.md) · [Providers](docs/providers.md) | Runtime sự kiện, rủi ro và sàn; nguồn dữ liệu và broker |
| [Data engineering](docs/data.md) · [Data lake](docs/lake.md) | Bảng, nguồn file và SQL, kiểm tra chất lượng; lưu trữ Parquet/DuckDB và nạp dữ liệu |
| [Features and factors](docs/features.md) · [Market regimes](docs/regimes.md) | Feature panel và báo cáo factor; nhận diện và kiểm định regime |
| [Studio](docs/studio.md) | Báo cáo thị trường Việt Nam có thể xuất bản và kiểm chứng: thread X, bài viết và biểu đồ tiếng Việt và tiếng Anh, có kiểm tra số liệu và ngôn từ |
| [Portfolio construction](docs/portfolio.md) · [Experiments and ML](docs/experiments.md) | Bộ tối ưu và mô hình rủi ro; kho thí nghiệm và kiểm định mô hình |
| [Reinforcement learning](docs/rl.md) | Môi trường, agent, deep RL, RL offline và đánh giá off-policy, kiểm định và tìm siêu tham số, huấn luyện nhiều agent, triển khai, Gymnasium |
| [Synthetic markets](docs/synth.md) · [Derivatives](docs/derivatives.md) | Mô hình ngẫu nhiên, bootstrap, hiệu chỉnh tham số và kịch bản; định giá quyền chọn, Greeks, thực hiện quyền kiểu Mỹ |
| [Performance](docs/performance.md) · [Deployment](docs/deployment.md) | Engine vector hóa, lõi Rust và benchmark; API server, Docker và workflow |
| [Visualization](docs/visualization.md) | Dashboard, tearsheet, biểu đồ SVG, notebook |
| [Python API](docs/python-api.md) · [CLI](docs/cli.md) · [R](docs/r.md) | Dùng thư viện, mọi lệnh CLI, package R |
| [Plugins](docs/plugins.md) | Mở rộng VietQuant bằng gói plugin |
| [Architecture](docs/architecture.md) · [Methodology](docs/methodology.md) | Thiết kế và bất biến; những gì bộ mô phỏng mô hình hóa và các thiên lệch cần tránh |

## Trạng thái dự án

VietQuant đang ở giai đoạn trước 1.0 (`0.0.0.dev0`). API công khai là tập tên trong `vietquant.__all__`; API vẫn có thể thay đổi, và mọi thay đổi đều được ghi trong [changelog](CHANGELOG.md).

> [!IMPORTANT]
> Kết quả từ backtest, bộ mô phỏng và paper trading không phải bằng chứng về hiệu quả giao dịch thực tế, và không có nội dung nào là khuyến nghị đầu tư. Các adapter broker (SSI, DNSE, Alpaca, OANDA, Binance testnet) được viết theo tài liệu của nhà cung cấp nhưng **chưa được chạy thử với tài khoản thật**; các luồng crypto công khai và yfinance đã được kiểm tra trực tiếp, như ghi trong `vietquant providers`. Lệnh chỉ tới broker thật ở chế độ `live` khi có cả cờ `--live` và xác nhận trong config. Hãy đọc giới hạn trong [methodology](docs/methodology.md) và [live trading](docs/live.md) trước khi dựa vào bất kỳ kết quả nào.

## Đóng góp

Mọi báo lỗi, đề xuất tính năng và pull request đều được hoan nghênh. Bắt đầu với [CONTRIBUTING](CONTRIBUTING.md) (cài đặt, cổng kiểm tra cục bộ và quy tắc viết code), và tuân theo [Code of Conduct](CODE_OF_CONDUCT.md). Báo cáo lỗ hổng bảo mật một cách riêng tư theo hướng dẫn trong [SECURITY](SECURITY.md).

## Trích dẫn

Nếu VietQuant hỗ trợ nghiên cứu của bạn, vui lòng trích dẫn. Nút **Cite this repository** của GitHub đọc từ [`CITATION.cff`](CITATION.cff).

## Giấy phép

Phát hành theo [Apache License 2.0](LICENSE). Bản quyền © 2026 Nguyen Thai Cong (Harry Riddle). Xem [NOTICE](NOTICE).
