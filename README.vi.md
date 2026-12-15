<div align="center">

# VietQuant

**Hạ tầng nghiên cứu và giao dịch định lượng, nơi mọi con số đều kiểm chứng được.**

Backtest nói dối theo những cách đã biết: khớp lệnh ở mức giá không thể khớp, giữ lại những cổ phiếu đã phá sản, đọc báo cáo tài chính trước khi nó được công bố, áp luật sàn hôm nay cho thập kỷ trước, và báo cáo kết quả tốt nhất trong một nghìn lần thử như thể đó là lần thử duy nhất. VietQuant được xây để mỗi lỗi đó hoặc không thể xảy ra, hoặc bị gắn cờ. Đây là nền tảng từ nghiên cứu đến quỹ cho thị trường toàn cầu: cổ phiếu và ETF Mỹ, futures CME, FX G10 và perpetual crypto. Nghiên cứu, backtest, paper trading và các adapter broker bao phủ những thị trường đó và Việt Nam; tầng quỹ phòng hộ (điều khoản nhà đầu tư, kế toán, pod, rủi ro và báo cáo) chỉ là mô phỏng và không giao dịch thật. Việt Nam (HOSE, HNX, UPCoM, VN30F) là một thị trường được hỗ trợ đầy đủ, với luật sàn có nguồn và ngày hiệu lực, chứ không phải thị trường duy nhất. Mọi thứ tầng quỹ tạo ra đều là mô phỏng trên dữ liệu tổng hợp hoặc dữ liệu do bạn cung cấp, không phải hồ sơ thành tích. Do người Việt xây, cho mọi thị trường. Dùng được như thư viện Python, CLI, app, API server, MCP server cho AI agent, hoặc package R.

[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776AB.svg?logo=python&logoColor=white)](pyproject.toml)
[![Core dependencies: none](https://img.shields.io/badge/core%20dependencies-none-brightgreen.svg)](docs/architecture.md#invariants)
[![R package](https://img.shields.io/badge/R-package-276DC3.svg?logo=r&logoColor=white)](docs/r.md)
[![Status: pre-alpha](https://img.shields.io/badge/status-pre--alpha-orange.svg)](#trạng-thái-dự-án)

[Tài liệu](docs/README.md) · [Hướng dẫn từng bước](#hướng-dẫn-từng-bước) · [Hình ảnh trực quan](#hình-ảnh-trực-quan) · [Ví dụ](examples/README.md) · [Changelog](CHANGELOG.md) · [English](README.md)

![Dashboard backtest](docs/assets/viz-backtest.webp)

</div>

## Vì sao chọn VietQuant

- **Mọi lần thử đều được đếm.** Một [`Study`](docs/studies.md) ghi lại mọi backtest, mọi điểm quét tham số, mọi mô hình và mọi lần chạy của agent, điều chỉnh kết quả tốt nhất theo số lần thử thực tế (deflated Sharpe ratio) và ước lượng xác suất backtest bị overfit. Tập holdout được niêm phong chỉ mở một lần.
- **Point-in-time ngay từ thiết kế.** Một [`Universe`](docs/data.md#point-in-time-universe-and-fundamentals) gồm niêm yết, hủy niêm yết và thành phần chỉ số tại từng ngày, dữ liệu cơ bản chỉ hiện ra từ ngày công bố (bản điều chỉnh từ ngày của nó), và lệnh khớp sớm nhất ở bar kế tiếp.
- **Luật sàn là dữ liệu có ngày hiệu lực.** Biên độ giá, bước giá, lô chẵn, thanh toán T+n, phiên khớp lệnh định kỳ, thuế, lịch nghỉ, sự kiện doanh nghiệp và ký quỹ phái sinh, dưới dạng các [phiên bản có nguồn và ngày hiệu lực](docs/markets.md#rule-history): backtest năm 2017 chạy theo luật năm 2017, và 299 cổ phiếu HNX chuyển sang HOSE ngày 28/12/2026 đổi luật đúng ngày đó. Thông số hợp đồng futures CME đi kèm URL nguồn và một cờ xác minh cho từng hợp đồng (11 trên 24 được xác nhận từ đoạn trích tìm kiếm của CME; ký quỹ và bộ lọc perpetual chỉ là giá trị tạm).
- **Từ chiến lược đến quỹ.** [`vietquant.fund`](docs/hedge-fund.md) chạy một quỹ phòng hộ đa chiến lược dưới dạng mô phỏng: điều khoản nhà đầu tư với high-water mark, hurdle, gate và side pocket, [kế toán](docs/fund-accounting.md) theo lớp cổ phần và series, các pod có bậc thang drawdown trên một [nền tảng](docs/fund-platform.md), [chiến lược hệ thống](docs/systematic-strategies.md), [rủi ro và phân bổ hiệu suất](docs/fund-risk.md) và báo cáo nhà đầu tư, trên [thị trường toàn cầu](docs/global-markets.md). Mọi con số đến từ một lần chạy có seed trên dữ liệu tổng hợp hoặc dữ liệu do bạn cung cấp.
- **Một đường code duy nhất.** Chiến lược trên bar chạy nguyên vẹn trong engine backtest, trong replay của runtime sự kiện, trên sàn paper với dữ liệu thật, và qua broker; sàn mô phỏng áp cùng luật thị trường và tái lập chính xác các lệnh khớp của engine.
- **AI agent có rào chắn.** `vietquant mcp` cho Claude, Codex hay bất kỳ MCP client nào nghiên cứu bằng VietQuant, qua stdio hoặc Streamable HTTP. Mọi backtest agent chạy đều là một lần thử được đếm trong giới hạn ngân sách, lockbox vẫn niêm phong và mọi kết quả đều kèm bằng chứng. Agent còn đọc được dữ liệu đằng sau kết quả (bar của dataset, các bảng của lần chạy, chuỗi vĩ mô point-in-time) và xem biểu đồ PNG của chúng. Host hỗ trợ MCP Apps có thêm dashboard tương tác ([hướng dẫn](docs/mcp.md)).
- **Đo đạc, không tuyên bố suông.** [Trap Bench](docs/trapbench.md) chạy mười lăm cái bẫy nghiên cứu và khớp lệnh qua VietQuant và các framework khác, đối chiếu với oracle độc lập; Alpha158 và Alpha360 được [đối chiếu với chính Qlib](docs/alpha158.md), chỉ báo được đối chiếu với TA-Lib và khớp lệnh cấp tick với hftbacktest; [tốc độ](docs/performance.md#5-versus-other-frameworks) được đo so với backtrader, backtesting.py, NautilusTrader, vectorbt và Optuna trên cùng một workload, kể cả những chỗ VietQuant chậm hơn.
- **Lõi không có dependency, chạy cục bộ và tái lập được.** Lõi là Python thuần với tiền tệ `Decimal` chính xác; pandas, NumPy, scikit-learn, LightGBM, PyTorch và lõi Rust là tùy chọn. Mỗi lần chạy là một config JSON có seed, và kho thí nghiệm lưu hash của config, phiên bản code và dấu vân tay của dữ liệu.

## Đo đạc so với các framework khác

[Trap Bench](docs/trapbench.md) dựng mười lăm thế giới tổng hợp có seed, mỗi thế giới giấu một cách khiến backtest nói dối, và tính kết quả thực tế bằng một oracle nhỏ, độc lập, không dùng chung code với engine. Mỗi framework làm cùng nhiệm vụ theo đúng cách tài liệu của nó hướng dẫn, với thiết lập mặc định. `✓` là báo kết quả thực tế hoặc từ chối lệnh; `✗` là báo kết quả bị thổi phồng; `–` là không có cách diễn đạt nhiệm vụ; *chưa chạy* là diễn đạt được (toán tử point-in-time của Qlib, Pipeline loader của zipline) nhưng chưa được dựng. Mười hàng đầu được chạy thật ngày 26/11/2026 (zipline-reloaded 3.0.4) và năm hàng cuối ngày 27/11/2026 (zipline-reloaded 3.2.1), trừ các ô ghi *doc*, lấy từ tài liệu của framework.

| Bẫy | VietQuant | vectorbt 1.2.1 | backtrader 1.9.78 | backtesting.py 0.6.6 | bt 1.4.1 | NautilusTrader 1.231 | zipline-reloaded | Qlib 0.9.7 |
|---|---|---|---|---|---|---|---|---|
| `same_bar`: khớp tại chính giá đóng cửa tạo ra tín hiệu | ✓ | ✗ | ✓ | ✓ | ✗ | ✗ | ✓ | – |
| `search`: chiến lược tốt nhất trong 500 chiến lược nhiễu | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ *doc* | ✗ *doc* | ✗ *doc* |
| `survivorship`: bỏ mất cổ phiếu đã hủy niêm yết | ✓ | ✗ | ✗ | – | ✗ | – | ✗ | *chưa chạy* |
| `announcement_lag`: đọc lợi nhuận ngay khi kết thúc kỳ | ✓ | – | – | – | – | – | *chưa chạy* | *chưa chạy* |
| `limit_lock`: mua cổ phiếu đang khóa trần | ✓ | ✗ | ✗ | – | ✗ | ✗ | ✗ | ✗ |
| `settlement`: bán trước T+2 | ✓ | ✗ | ✗ | – | ✗ | ✗ | ✗ | – |
| `rule_change`: áp luật hôm nay cho năm 2022 | ✓ | ✗ | ✗ | – | ✗ | ✗ | ✗ | – |
| `parity`: backtest và sàn mô phỏng lệch nhau | ✓ | – | – | – | – | – | – | – |
| `lockbox`: đánh giá holdout hai lần | ✓ | ✗ *doc* | ✗ *doc* | ✗ *doc* | ✗ *doc* | ✗ *doc* | ✗ *doc* | ✗ *doc* |
| `agent_search`: 200 lần thử của một AI agent | ✓ | – | – | – | – | – | – | – |
| `stop_gap`: lệnh stop bị giá nhảy qua nhưng vẫn khớp tại giá stop | ✓ | ✓ | ✓ | ✓ | – | ✓ | ✗ | – |
| `intrabar_conflict`: stop và chốt lời cùng chạm trong một nến, lấy kết quả lạc quan | ✓ | ✗ | ✗ | ✗ | – | ✗ | ✗ | – |
| `t2_stop`: lệnh stop bảo vệ trên cổ phiếu chưa về (T+2) | ✓ | ✗ | ✗ | – | – | ✗ | ✗ | – |
| `lookahead_indicator`: chỉ báo căn giữa nhìn trước tương lai mà không bị cảnh báo | ✓ | ✗ | ✗ | ✗ | ✗ | ✗ | ✗ | – |
| `margin_call`: khoản vay ký quỹ 1,9 lần không bị gọi ký quỹ khi thị trường sập | ✓ | – | – | ✗ | ✗ | ✗ | ✗ | – |

Nhiều framework trong số này có thể vượt một bẫy nếu viết thêm code riêng, và NautilusTrader cùng LEAN dùng chung một đường code giữa backtest và live theo thiết kế; ghi chú cho từng ô ([mười bẫy đầu](benchmarks/trapbench/results/2026-11-26.md), [năm bẫy cuối](benchmarks/trapbench/results/2026-11-27.md)) giải thích cách làm. Các bẫy biên độ, thanh toán, thay đổi luật và `t2_stop` kiểm tra luật sàn Việt Nam mà các framework khác không mô hình hóa, và đó chính là mức thổi phồng mà người nghiên cứu sẽ gặp khi dùng chúng cho HOSE. Ở `intrabar_conflict`, backtrader và backtesting.py chọn hướng bi quan nhưng bỏ sót trường hợp giá mở cửa đã vượt mức chốt lời thì phải khớp chốt lời. MCP server của QuantConnect, kiểm tra theo tài liệu, không có sổ ghi lần thử cho `agent_search`. Tái lập bằng `vietquant trapbench run` và [`benchmarks/trapbench`](benchmarks/trapbench/README.md).

Kết quả không phụ thuộc vào một seed may mắn: `vietquant trapbench robustness --seeds 1-20` dựng lại mọi thế giới trên 20 seed, và VietQuant khớp oracle ở cả 300 lần chạy trong khi cách làm ngây thơ sai cả 300 lần.

## Tính năng

| Mảng | Nội dung |
|---|---|
| **Nghiên cứu kiểm chứng được** | Kế toán tìm kiếm với deflated Sharpe ratio và PBO trên mọi lần thử, lockbox chỉ mở một lần, universe point-in-time có hủy niêm yết và thành phần chỉ số, dữ liệu cơ bản theo ngày công bố kèm kiểm tra look-ahead, và [Trap Bench](docs/trapbench.md). |
| **Thị trường** | Ưu tiên toàn cầu: cổ phiếu và ETF Mỹ (lịch NYSE, T+1), futures CME (thông số hợp đồng, phiên giao dịch, ký quỹ tạm), FX G10 24/5, và crypto spot và perpetual ([thị trường toàn cầu](docs/global-markets.md)). Việt Nam được hỗ trợ đầy đủ: hồ sơ sàn HOSE, HNX, UPCoM, ETF trên HOSE, chứng quyền có bảo đảm và VN30F (lịch nghỉ chính thức, âm lịch, biên độ giá kèm biên độ rộng ngày niêm yết đầu tiên, lô, T+2, ATO/ATC, thuế, ký quỹ phái sinh, giá thanh toán và ngày đáo hạn, trạng thái cổ phiếu và phiên khớp định kỳ cho cổ phiếu bị hạn chế, room ngoại). Các sàn Việt Nam có lịch sử luật có nguồn và ngày hiệu lực; hồ sơ toàn cầu ghi rõ nguồn và trạng thái xác minh. |
| **Quỹ phòng hộ** | Một quỹ đa chiến lược mô phỏng ([tổng quan](docs/hedge-fund.md)): điều khoản nhà đầu tư với equalisation, high-water mark, hurdle, gate và side pocket cùng [kế toán](docs/fund-accounting.md) quỹ phía sau; [nền tảng](docs/fund-platform.md) pod với bậc thang drawdown và phân bổ vốn; [chiến lược hệ thống](docs/systematic-strategies.md) (time-series momentum, theo xu hướng, long/short cắt ngang có tùy chọn cầu dao chống crash Daniel–Moskowitz, residual momentum, kết hợp value–momentum và đa nhân tố, carry, risk-parity có mục tiêu biến động); thư viện factor và công cụ relative-value; [rủi ro và phân bổ hiệu suất](docs/fund-risk.md); và báo cáo nhà đầu tư dạng Markdown, HTML hoặc JSON. Chạy bằng `vietquant fund run` hoặc công cụ MCP `fund_run`. |
| **Dữ liệu huấn luyện LLM** | `vietquant training` tạo bộ dữ liệu để huấn luyện mô hình về tài chính định lượng và thị trường Việt Nam ([hướng dẫn](docs/training-data.md)): 75 bộ sinh bài tập có đáp án do các hàm của VietQuant tính, kèm lời giải từng bước bằng tiếng Việt và tiếng Anh (SFT); đề có bộ chấm và hàm thưởng tương thích TRL (RLVR); cặp ưu tiên với tám lỗi được đặt tên như nhìn trước, khuyến nghị đầu tư và sai đơn vị (DPO/KTO); hội thoại dùng công cụ MCP thật; và quy trình dữ liệu tiền huấn luyện với bảng thuật ngữ song ngữ, luật sàn, lọc thông tin cá nhân, lọc chất lượng và loại bản gần trùng. Công thức (recipe) cho bộ dữ liệu giống hệt từng byte, kèm dataset card và manifest. |
| **Post-training và eval** | [Post-training](docs/post-training.md): một hàm reward dùng chung cho TRL, verl, OpenRLHF và `verifiers`, reward server cho OpenRLHF, tệp cho LLaMA-Factory và Axolotl, rejection sampling (`training rft`), dữ liệu RL từ tập train của các benchmark công khai, có ghi giấy phép và khử nhiễm theo câu hỏi. [Evals](docs/evals.md): 46 benchmark công khai về quant, tài chính và kinh doanh (FinQA, TAT-QA, FinanceMath, FinanceReasoning, BizBench, MMLU-Pro business, FinBen, BizFinBench.v2, VMLU, Vals Finance Agent, FinSearchComp, GDPval và các bộ khác) ở phiên bản cố định, chấm bằng luật hoặc LLM judge, pass@k và maj@n, so sánh checkpoint theo cặp, sweep và gate cho CI |
| **Tư liệu video cho agent** | `vietquant video` biến dữ liệu và tin tức mà agent thu thập thành những gì công cụ dựng video của agent cần ([hướng dẫn](docs/video.md), [quy chuẩn thiết kế](docs/video-design.md)): phân tích thành dữ kiện và nhận định xếp hạng, coi biến động quanh tin tức là trùng thời điểm chứ không phải nguyên nhân; storyboard theo mẫu cho bản tin thị trường, tin nhanh và video giải thích; lời dẫn sẵn cho TTS, phụ đề SRT và WebVTT, căn lại thời lượng theo giọng đọc thật; khung hình SVG theo từng bước hiện, thành phần SVG và HTML có chuyển động cùng đặc tả chuyển động; và bước kiểm tra câu chữ, nguồn gốc con số, nhịp đọc, độ vừa khung, độ tương phản và vùng an toàn. Có cả bộ công cụ MCP `video`. VietQuant không tự xuất file video. |
| **Research Card và Ask** | Đơn vị đầu ra là một [Research Card](docs/research-cards.md): một kết luận chỉ gồm các con số đã tính, một phán quyết, quy tắc bác bỏ được nêu trước khi chạy, bằng chứng, giới hạn, chi phí và hai mã băm mà `vietquant card verify` kiểm lại. `vietquant ask` biến một câu hỏi tiếng Việt hoặc tiếng Anh thành kế hoạch đăng ký trước rồi chạy, không cần mạng, mô hình hay khóa API ([hướng dẫn](docs/ask.md)); `research-auto` đếm mọi giả thuyết trong một study. 76 [recipe](docs/recipes.md) là các câu hỏi kinh điển dưới dạng dữ liệu. [Badge](docs/badges.md) ghi lại những gì đã được kiểm tra bằng máy. |
| **Danh mục dữ liệu và data pack** | `vietquant data catalog` liệt kê mọi nguồn dữ liệu cùng cách xác thực, giấy phép, điều khoản phân phối lại và cách gắn ngày point-in-time ([danh mục](docs/data-catalog.md)); một [data pack](docs/data-packs.md) mô tả bộ dữ liệu bằng mã băm nội dung, kèm giấy phép cho từng file, và thẻ trích dẫn nó mà không phân phối lại dữ liệu có bản quyền. |
| **Tin tức và sự kiện** | Kho tin tức point-in-time (`published_at` so với `captured_at`), nạp từ JSONL, CSV và RSS/Atom, event study ghi ra một thẻ, và brief video ([hướng dẫn](docs/news-events.md)). |
| **Track record, registry và sản phẩm** | [Signal feed](docs/signal-feed.md) nối chuỗi mã băm gồm các mức phơi nhiễm đăng ký trước, có chữ ký SSH tùy chọn và track record thực tế; [registry](docs/registry.md) lưu thẻ đã niêm phong, đặt được trên git, kèm website tĩnh; [sản phẩm](docs/products.md) (thread, bài viết, brief video, config paper trading, pitch) làm từ một thẻ. Bốn [playbook](docs/playbooks/newsletter.md) minh họa các mô hình kinh doanh một người dựa trên thẻ. |
| **Agent, benchmark và khóa học** | [Agent skill](docs/agent-skills.md) cho Claude Code, Codex và Cursor cùng cấu hình MCP; [Evalbench](docs/evalbench.md), 316 câu hỏi có đáp án được tính sẵn để chấm một trợ lý AI về phương pháp định lượng, các cái bẫy và luật thị trường Việt Nam; [khóa học](docs/learn.md) mười tám bài song ngữ Việt–Anh có bài tập được chấm tự động, từ vệ sinh nghiên cứu đến toán của market making và kỹ thuật HFT thực tế. |
| **Xuất bản và plugin** | [Xuất bản lên Hugging Face](docs/publishing.md), chỉ chạy thử trừ khi có `--yes`; chỉ mục [marketplace plugin](docs/marketplace.md) có kiểm tra mã băm và chữ ký SSH cùng lệnh cài ghim mã băm. Plugin không chạy trong sandbox. Một bản [fine-tune LoRA](docs/finetune.md) tùy chọn trên ngân hàng bài tập chạy bằng MLX trong môi trường riêng. |
| **Backtest** | Engine event-driven trên bar cho nhiều tài sản, kế toán `Decimal` chính xác, luật sàn theo ngày hiệu lực, universe point-in-time, sự kiện doanh nghiệp có ngày niêm yết bổ sung và mô phỏng phát hành quyền mua, phí và thuế, mô hình slippage và market impact, giới hạn tỷ lệ tham gia khối lượng, đòn bẩy và bán khống. Tùy chọn mô phỏng tài khoản sát thực tế: lãi vay ký quỹ và gọi ký quỹ kèm bán giải chấp, phí vay chứng khoán, funding, thanh toán tiền T+n kèm ứng trước tiền bán, nạp và rút tiền, ký quỹ biến động VN30F, đáo hạn và chuyển hợp đồng, và room ngoại ([financing](docs/financing.md)). Engine vector hóa bằng NumPy cùng quy ước thời điểm khớp cho các lần quét lớn, và một engine tùy chọn biên dịch bằng Numba. |
| **Lệnh và khớp lệnh** | Lệnh thị trường, giới hạn, stop, stop-limit, MIT, LIT, trailing, MTL/MOK/MAK, GTD, post-only và reduce-only; bracket, nhóm OCO/OUO/OTO và lệnh rổ khớp tất cả hoặc không; lệnh PLO của HNX, giao dịch thỏa thuận và sàn lô lẻ; chế độ vị thế ròng hoặc hedging; giả lập lệnh stop trên sàn không hỗ trợ, chờ đến khi cổ phiếu T+2 về tài khoản; chính sách xử lý khi stop và chốt lời cùng chạm trong một nến; khớp lệnh giới hạn theo chạm giá, xuyên giá, xác suất hoặc vị trí hàng đợi; sàn từ chối lệnh ngẫu nhiên có seed; tác động giá căn bậc hai, Almgren–Chriss và tác động tạm thời, hiệu chỉnh từ chính lệnh khớp của bạn; thuật toán TWAP, VWAP, POV và iceberg, lịch khớp Almgren–Chriss, Obizhaeva–Wang và Gatheral–Schied–Slynko dưới dạng thuật toán, và TCA theo implementation shortfall; executor kiểu Hummingbot cho vị thế, DCA, lưới, chênh lệch giá và tạo lập thị trường. |
| **Tìm tham số** | Bộ lấy mẫu lưới, ngẫu nhiên, Latin hypercube, successive halving, Hyperband, TPE, Gaussian process, di truyền và CMA-ES có ràng buộc, bộ nhớ đệm và chạy song song; tối ưu walk-forward có purge và embargo; mọi lần thử được đếm cho deflated Sharpe ratio; lưới stop trên engine vector hóa. |
| **Khung chiến lược** | Insight kiểu LEAN có chấm điểm, mô hình xây dựng danh mục, quản lý rủi ro và thực thi; bộ định cỡ lệnh kiểu backtrader; thực thi lồng kiểu Qlib (quyết định theo ngày, khớp trên bar trong phiên) kèm implementation shortfall; xếp chồng thuật toán kiểu bt; dữ liệu đa khung thời gian, lịch chạy và warm-up giống hệt giữa backtest và runtime ([framework](docs/framework.md)). |
| **Backtest cấp tick** | Replay dữ liệu tick, L2 và L3 với đồng hồ sàn và đồng hồ cục bộ, mô hình hàng đợi và độ trễ tương thích hftbacktest, khớp một phần, phí kèm hoàn phí và bậc giá thay đổi, đối chiếu từng lệnh khớp với hftbacktest; lệnh taker của chính bạn làm vơi order book đang replay và có thể đẩy giá khớp của các lệnh sau; lõi Rust tùy chọn. Hiệu chỉnh từ dữ liệu bạn tự ghi: độ trễ feed và độ trễ lệnh, mô hình hàng đợi, phí của sàn và funding của hợp đồng vĩnh cửu, kèm báo cáo so sánh lệnh khớp mô phỏng với lệnh khớp thật ([hướng dẫn](docs/hft-calibration.md)). |
| **Hợp đồng vĩnh cửu crypto** | Hyperliquid và Binance USD-M: ghi order book, giao dịch và funding qua websocket vào lake, nghiên cứu alpha dòng lệnh với markout và Research Card (`vietquant hft study`), làm market making trên một sàn theo giá của sàn khác (Binance đi trước Hyperliquid) với kết quả tách trong mẫu và ngoài mẫu và một phiên paper bốn giờ trên dữ liệu trực tiếp, được kiểm tra bằng audit phiên và chạy lại ([cross-venue](docs/cross-venue.md)), bộ kit market making HFT cho cả simulator lẫn runtime live: fair value có alpha online từ tín hiệu dòng lệnh, mô hình báo giá cắm được (GLFT, Avellaneda–Stoikov), phần bù adverse selection đo từ markout và cơ chế huỷ lệnh khi sàn tham chiếu đi trước ([HFT kit](docs/hft-kit.md)), nghiên cứu phí: replay một market maker đặt lệnh ở giá tốt nhất một lần rồi tính lại các lệnh khớp theo nhiều mức phí so với spread (`vietquant hft fees`, [hướng dẫn](docs/market-making-fees.md)), bot Telegram để khởi động, theo dõi (lãi lỗ, markout, độ trễ, sàn nào đi trước), tạm dừng, chỉnh tham số và thử nghiệm A/B các phiên từ điện thoại, với block ghép cặp và thống kê tuần tự luôn hợp lệ ([bot](docs/bot.md)), broker testnet với lệnh được ký, đối soát với sàn và kill switch, cổng chặn mainnet, và lõi báo giá bằng Rust ([Hyperliquid](docs/hyperliquid.md), [Binance USD-M](docs/binance-usdm.md), [live](docs/live-crypto.md)). |
| **Runtime giao dịch** | Event bus, quản lý lệnh, kiểm soát rủi ro trước giao dịch có kill switch, kế toán có thanh toán T+n, lãi vay và gọi ký quỹ giống engine backtest, sàn mô phỏng, paper và broker, thuật toán TWAP/VWAP/POV/iceberg trên runtime, nhận cảnh báo webhook có ký kiểu TradingView, ghi và replay tất định. Adapter cho Binance, Coinbase, Kraken, CCXT, Alpaca, OANDA, Finnhub, yfinance, FRED, SSI và DNSE, cùng dữ liệu tham chiếu và dòng tiền Việt Nam (danh sách mã, rổ chỉ số, giá trần/sàn, trạng thái, khối ngoại, tự doanh, giao dịch khối) từ API chính thức của SSI và DNSE. |
| **Data lake** | Parquet phân vùng với số thập phân chính xác, DuckDB SQL, nạp dữ liệu tăng dần từ nhà cung cấp mà không bao giờ lưu nến đang hình thành như nến hoàn chỉnh, snapshot dữ liệu tham chiếu point-in-time, trích dẫn nguồn kèm hash nội dung cho mọi bảng tải về, ghi sự kiện và gộp file. |
| **Dữ liệu vĩ mô và vi mô thế giới** | Kết nối tới các nguồn chính thức, 33 trên 40 nguồn không cần API key: IMF, World Bank, OECD, BIS, ECB, Eurostat, ILO, DBnomics (NBS Trung Quốc và hơn 90 nguồn khác), UN Comtrade, FRED/ALFRED và bộ dữ liệu real-time của Fed Philadelphia, cơ quan thống kê và ngân hàng trung ương các nước (Bộ Tài chính Mỹ, Fed New York, Hội đồng Thống đốc Fed, BLS, Anh, Thụy Sĩ, Đức, Na Uy, Thụy Điển, Canada, Nhật, Hàn Quốc, Hồng Kông, Malaysia, Brazil, Mexico, Úc, Pháp), chỉ số biến động Cboe, giá hàng hóa của World Bank, cùng NHNN, Tổng cục Thống kê, đường cong lợi suất HNX và tỷ giá Vietcombank. Báo cáo tài chính doanh nghiệp lấy từ SEC EDGAR, EDINET và ESEF. Mọi giá trị được lưu vào kho point-in-time kèm thời điểm nó được biết (vintage của nguồn, lịch công bố, lần tải đầu tiên hoặc ước tính có đánh dấu), và `macro watch` tải định kỳ các nguồn chỉ hiện số mới nhất để lịch sử tự tích lũy. Phía trên là các khái niệm chuẩn hóa với chuỗi nguồn ưu tiên nguồn không cần key cho từng nước, khu vực có ngày gia nhập, bảng so sánh các nước, `Context.macro` trong backtest, chiến lược lọc theo vĩ mô, lãi suất phi rủi ro thay đổi theo thời gian, báo cáo theo USD và trang World data. Không đóng gói sẵn dữ liệu nào; dữ liệu được tải về theo điều khoản của từng nguồn. |
| **Xây dựng danh mục** | Hiệp phương sai Ledoit–Wolf, OAS, EWMA, semicovariance, Gerber, graphical lasso và khử nhiễu; tối ưu minimum-variance, mean–variance, maximum-Sharpe, risk parity, risk budgeting, HRP, HERC, NCO và Black–Litterman; tối ưu mean-risk trên 15 thước đo rủi ro (CVaR, CDaR, MAD, EVaR và các thước đo khác) với ràng buộc theo nhóm, số lượng mã, vòng quay và tracking error; entropy pooling; danh mục mục tiêu Gârleanu–Pedersen với điều chỉnh từng phần; Kelly phân số có trừ hao theo bằng chứng và đệm drawdown Grossman–Zhou làm sizer; phân bổ theo lô nguyên; tái cân bằng theo lịch và theo độ lệch, chiến lược xếp chồng thuật toán; danh mục học trọng số trực tiếp từ tín hiệu sau phí giao dịch, kiểm định double-selection cho factor mới, và phần dư PCA ngoài mẫu cho chênh lệch thống kê, được giao dịch bằng các chiến lược `stat_arb_pca` (Avellaneda–Lee) và `pairs_trading` ([chênh lệch thống kê](docs/statistical-arbitrage.md)). |
| **Machine learning** | Purged cross-validation, walk-forward và combinatorial purged cross-validation, nhãn triple-barrier và meta-label, bar theo thông tin, vi phân phân số, trọng số theo độ độc nhất của mẫu và định cỡ lệnh; độ quan trọng feature MDI, MDA, SFI và theo cụm; kiểm định gãy cấu trúc; mô hình scikit-learn, LightGBM và PyTorch, cùng XGBoost và CatBoost khi bạn tự cài; ensemble và học trực tuyến; đánh giá IC và theo quantile, R² ngoài mẫu và kiểm định Diebold–Mariano trên panel, khoảng conformal thích nghi, chiến lược top-k-drop dựa trên mô hình, chọn top-N so với chỉ số sau phí với vùng đệm thứ hạng và giới hạn turnover (`vietquant factor topn`, [hướng dẫn](docs/topn-costs.md)), và kho thí nghiệm có kiểm tra tái lập. |
| **Reinforcement learning** | Mười lăm môi trường có lời giải giải tích hoặc baseline theo luật để đối chiếu: giao dịch, phân bổ danh mục, thực thi lệnh tối ưu, thanh lý Almgren–Chriss, định tuyến lệnh thông minh, market making, deep hedging, thực hiện quyền chọn kiểu Mỹ, quản lý tài sản Merton, giao dịch cặp, chênh lệch thống kê nhiều tài sản trên phần dư factor, cổ phiếu Việt Nam theo luật HOSE, chọn chiến lược, runtime sự kiện và thị trường nhiều agent. Agent dạng bảng, tuyến tính, policy gradient, actor-critic (A2C, PPO), nhạy cảm rủi ro, dựa trên mô hình, bandit, offline (FQI, CQL, IQL) và học bắt chước, cùng agent Stable-Baselines3 và họ DQN viết bằng PyTorch. Đánh giá off-policy, walk-forward cho RL, CSCV/PBO và deflated Sharpe, kiểm tra độ bền và stress test, tìm siêu tham số kèm báo cáo thiên lệch do chọn lọc, huấn luyện nhiều agent, và adapter Gymnasium. |
| **Vi cấu trúc thị trường** | Order book L3 khớp theo giá rồi thời gian, có phiên khớp lệnh định kỳ, mô phỏng dòng lệnh Hawkes, thị trường dựa trên agent có độ trễ theo từng agent và độ trễ của sàn kiểu ABIDES, market maker Avellaneda–Stoikov và thực thi Cartea–Jaimungal dạng nghiệm đóng, microprice, order-flow imbalance và Kyle's λ. Lõi Rust tùy chọn cho order book và phiên khớp định kỳ. |
| **Phân tích và regime** | Sharpe, Sortino, Calmar, bảng các đợt drawdown, VaR/CVaR, xác suất cháy tài khoản bằng Monte Carlo, VaR conformal thích nghi kèm kiểm định Kupiec, tear sheet factor kiểu alphalens, nghiên cứu sự kiện, deflated Sharpe ratio; regime xu hướng/đi ngang × êm/biến động mạnh, HMM nhân quả, mô hình bước nhảy thống kê (statistical jump model), GARCH; phân tích theo từng lệnh, kiểm định bộ lọc, và kiểm tra look-ahead và feature đệ quy của chiến lược. |
| **Mô phỏng và định giá** | Thị trường tổng hợp (GBM, Heston, rough Bergomi, bước nhảy Merton, OU, GARCH, chuyển regime, cặp đồng tích hợp, mô hình factor có phần dư hồi quy về trung bình), ước lượng độ nhám (roughness), bootstrap, hiệu chỉnh tham số và kịch bản stress; Black–Scholes, biến động ngầm định, cây nhị thức cho quyền chọn kiểu Mỹ và Longstaff–Schwartz. |
| **Toán định lượng** | Thuần Python, đối chiếu với QuantLib, statsmodels, `highfrequency` của R, hawkeslib, pyvinecopulib và iisignature: Heston, Bates, Kou, variance gamma, NIG và CGMY định giá bằng COS, FFT Carr–Madan và Lewis; hiệu chỉnh Heston và đường đi QE; SVI/SSVI kèm kiểm tra arbitrage, SABR, biến động cục bộ Dupire và PDE Crank–Nicolson; QMC Sobol, giảm phương sai, Greeks bằng AAD và Monte Carlo đa mức; rough Heston và chuyển động Brown phân thứ chính xác; realized kernel, TSRV, pre-averaging, Hayashi–Yoshida và kiểm định bước nhảy; Hawkes ước lượng MLE, EM và kiểm định độ phù hợp; tạo lập thị trường GLFT, micro-price, mô hình hàng đợi, thực thi Obizhaeva–Wang và Cartea–Jaimungal; Johansen, Kalman EM, ngưỡng Bertram và Leung–Li, copula, EVT và path signature; trái phiếu, đường cong zero, Nelson–Siegel, swap, cap và swaption, Vasicek, CIR và Hull–White; Merton, đường cong hazard và CDS, mô hình danh mục Vasicek, công thức Basel IRB và CVA; kiểm định VaR và expected shortfall, hàm chấm điểm dự báo và VaR điều chỉnh thanh khoản; quyền chọn barrier, digital, lookback, Asian và spread dạng công thức đóng, quyền chọn FX và quanto; ARIMA, VAR và kiểm định nghiệm đơn vị ([tổng quan](docs/quant-math.md)). |
| **Data engineering** | Nguồn CSV, Parquet và DuckDB SQL, resample và gộp bar theo luồng, kiểm tra chất lượng dữ liệu dùng được làm cổng trong pipeline, hợp đồng tương lai liên tục, ngôn ngữ biểu thức tương thích Qlib cùng Alpha158 và Alpha360, khai phá factor với mọi ứng viên đều được đếm, 51 chỉ báo kiểu TA-Lib và 38 mẫu nến, và bảng kết quả dạng tidy cho pandas, polars và Arrow. |
| **Trực quan hóa** | Dashboard HTML độc lập cho backtest, tìm tham số, factor, backtest cấp tick, nghiên cứu sự kiện, order book, tập dữ liệu, regime, thí nghiệm RL, walk-forward RL, tìm siêu tham số, RL offline và huấn luyện nhiều agent, danh mục và đường biên hiệu quả, phiên giao dịch và lịch sàn; tearsheet; biểu đồ SVG; hiển thị trong notebook. |
| **Giao diện** | App web cục bộ song ngữ Việt–Anh có trang Ask ([hướng dẫn](docs/app-vietnamese.md)), CLI `vietquant`, MCP server cho AI agent (47 công cụ, gồm bộ công cụ `ask` và `evals`), API server REST và WebSocket có xác thực kèm các endpoint nghiên cứu, image Docker, API Python nạp lười (lazy), và package R. |
| **Layer và mở rộng** | Bảy layer, import chỉ đi từ trên xuống và được kiểm tra bằng `vietquant layers check`. Mỗi loại thành phần là một trong 32 slot (chiến lược, mô hình báo giá, bộ ước lượng hiệp phương sai, bộ tối ưu, thước đo rủi ro, feature, mô hình ML, agent RL, nhà cung cấp dữ liệu, benchmark, bộ công cụ MCP và các loại khác): cắm thành phần vào từ mã của bạn hoặc từ một gói đã cài, tắt bất kỳ thành phần nào, hoặc chạy một tiến trình không có các layer phía trên ([hướng dẫn](docs/layers.md)). `vietquant layers doctor` kiểm tra mọi layer và thành phần, `layers extract` chép một module cùng những gì nó cần sang project khác, và `vietquant diag` cho biết layer và thành phần nào chậm hoặc lỗi ([diagnostics](docs/diagnostics.md)). Chiến lược, nguồn dữ liệu, mô hình phí/slippage, market maker, hồ sơ sàn và nhà cung cấp dữ liệu phát hành được dưới dạng plugin thông thường; phần vận hành có cơ chế bảo vệ kiểu freqtrade và thông báo qua webhook hoặc Telegram. |

## Cài đặt

VietQuant cần Python 3.11 trở lên. Bản phát hành hiện tại là [0.4.0](https://github.com/0xharryriddle/VietQuant/releases/tag/v0.4.0). Gói chưa có trên PyPI; hãy cài từ GitHub:

```bash
pip install "vietquant @ git+https://github.com/0xharryriddle/VietQuant.git@v0.4.0"
# hoặc wheel đính kèm bản phát hành
pip install "https://github.com/0xharryriddle/VietQuant/releases/download/v0.4.0/vietquant-0.4.0-py3-none-any.whl"
```

Bỏ `@v0.4.0` ở lệnh đầu để cài bản mới nhất trên `main`.

VietQuant gồm hai distribution build từ một cây mã nguồn. `vietquant` là lõi định lượng: dữ liệu, backtest, sổ lệnh, mô hình, runtime, app, API server và chat bot. `vietquant-agents` thêm những gì xây trên lõi đó: Research Card, `ask` và `recipes`, tin tức, sản phẩm, signal feed, registry và marketplace, Studio, video, MCP server, agent skills, dữ liệu huấn luyện, Evalbench, evals, khóa học và đăng lên Hugging Face. Cài cả hai để có mọi thứ trong README này:

```bash
pip install \
  "vietquant @ git+https://github.com/0xharryriddle/VietQuant.git@v0.4.0" \
  "vietquant-agents @ git+https://github.com/0xharryriddle/VietQuant.git@v0.4.0#subdirectory=packages/vietquant-agents"
```

`vietquant-agents` yêu cầu đúng cùng phiên bản `vietquant`. Chỉ cài lõi thì `vietquant --help` vẫn liệt kê mọi lệnh và đánh dấu những lệnh cần `vietquant-agents` (`ask`, `card`, `studio`, `mcp`, `evals`, ...); chạy một lệnh như vậy sẽ in một dòng nêu tên distribution và lệnh cài, rồi thoát với mã 2. Các tùy chọn của lõi có ghi card (`vietquant lab backtest --card`, `fund --card`), trang Ask của app và bẫy MCP của Trap Bench cũng báo như vậy. Hai wheel cài vào cùng thư mục `vietquant/`, không file nào thuộc cả hai ([kiến trúc](docs/architecture.md#two-distributions)). Image Docker của bot gồm `vietquant-agents`; image API server không cần nó.

| Extra | Bổ sung | Lệnh cài |
|---|---|---|
| `data` | pandas, polars, pyarrow, duckdb (nguồn file, data lake) | `pip install "vietquant[data] @ git+https://github.com/0xharryriddle/VietQuant.git@v0.4.0"` |
| `live` | websockets, msgpack (luồng dữ liệu và broker) | `pip install "vietquant[live] @ git+…"` |
| `providers` | ccxt, yfinance | `pip install "vietquant[providers] @ git+…"` |
| `fast` | numpy (engine vector hóa) | `pip install "vietquant[fast] @ git+…"` |
| `jit` | numba (engine vector hóa được biên dịch, `engine="numba"`) | `pip install "vietquant[jit] @ git+…"` |
| `ml` | numpy, scikit-learn, lightgbm | `pip install "vietquant[ml] @ git+…"` |
| `rl` | gymnasium (adapter Gymnasium) | `pip install "vietquant[rl] @ git+…"` |
| `studio` (của `vietquant-agents`) | matplotlib (biểu đồ PNG cho báo cáo Studio) | `pip install "vietquant-agents[studio] @ git+…#subdirectory=packages/vietquant-agents"` |
| `drl` | PyTorch, Stable-Baselines3, sb3-contrib | `pip install "vietquant[drl] @ git+…"` |
| `agents` | distribution `vietquant-agents`, ghim đúng phiên bản này (cài từ index hoặc `--find-links`; từ GitHub dùng lệnh hai gói ở trên) | `pip install "vietquant[agents]"` |
| `all` | mọi extra của lõi trừ `agents`, `drl` và `jit` | `pip install "vietquant[all] @ git+…"` |

Lõi Rust tùy chọn được build bằng `maturin develop --release -m rust/vietquant-core/Cargo.toml`; image Docker chạy API server (xem [deployment](docs/deployment.md)).

Với R: chạy `remotes::install_github("0xharryriddle/VietQuant@v0.4.0", subdir = "r/vietquant")`, sau đó `vietquant::vq_install()`. Xem [R](docs/r.md).

## Bắt đầu nhanh

Đặt một câu hỏi và nhận về một [Research Card](docs/research-cards.md) tự kiểm tra được. `vietquant quickstart` chạy công thức giao cắt SMA 20/50 trên dữ liệu tổng hợp có seed, không cần mạng, khóa API hay file dữ liệu, rồi ghi `card.json`, `card.md` và `card.html`:

```console
$ vietquant quickstart --lang vi --out card-demo
Giao cắt SMA 20/50
==================

Kết luận: Không được ủng hộ
Câu hỏi: Chiến lược giao cắt SMA 20/50 có hiệu quả không?
Giả thuyết: Giao cắt SMA 20/50 mang lại tỷ lệ Sharpe dương có ý nghĩa thống kê sau khi trừ phí và đếm mọi cấu hình đã thử.
  → Bác bỏ nếu xác suất Sharpe giảm phát của cấu hình tốt nhất trong 3 cấu hình đã thử dưới 0,95, hoặc PBO vượt 0,5, hoặc kiểm tra nhìn trước thất bại. Kết luận chưa đủ bằng chứng nếu mẫu ngắn hơn độ dài hồ sơ tối thiểu.

Trên dữ liệu mô phỏng (seed 7, 756 ngày), giao cắt SMA 20/50 đạt tỷ lệ Sharpe 0,72 và sụt giảm tối đa −15,0%; sau khi đếm 3 lần thử, xác suất Sharpe giảm phát của cấu hình tốt nhất là 86% và xác suất quá khớp backtest (PBO) là 88%, vượt ngưỡng 50%, nên giả thuyết không được ủng hộ.
…
Số lần thử được đếm: 3 · Xác suất Sharpe giảm phát: 0,86 · Xác suất backtest quá khớp: 0,88 · Kiểm tra nhìn trước: đạt
…
result_sha256 a46f82a1ebfc4f8f  card_sha256 99ccebafe946e5c1
hashes OK
Lệnh chạy lại: vietquant recipes run sma-20-50 --lang vi --seed 7
Thống kê từ dữ liệu quá khứ hoặc mô phỏng, không phải khuyến nghị đầu tư.
```

Sau đó hãy tự hỏi bằng tiếng Việt hoặc tiếng Anh, kiểm tra thẻ và chạy lại:

```bash
vietquant ask "Hiệu ứng tháng 1 có tồn tại không?" --card january.html   # kế hoạch, chạy, thẻ
vietquant ask "Is there a January effect?" --lang en --plan               # chỉ in kế hoạch đã đăng ký trước
vietquant card verify card-demo/card.json                                 # băm lại: thoát với mã 1 nếu bị sửa
vietquant card reproduce card-demo/card.json                              # chạy lại và so mã băm
vietquant recipes list                                                    # 76 câu hỏi nghiên cứu có sẵn
```

Một thẻ cho biết đã kiểm định điều gì, mất bao nhiêu lần thử và kết quả không chứng minh điều gì; đó là thống kê hoặc mô phỏng, không bao giờ là lời khuyên. Xem [ask](docs/ask.md), [recipes](docs/recipes.md) và [badges](docs/badges.md).

### Thêm lệnh

Mỗi dashboard bên dưới đến từ một lệnh trên các ví dụ dữ liệu tổng hợp đi kèm. Thêm `--card OUT` vào `lab backtest`, `fund run|demo`, `video export` hoặc `training build` để ghi thêm một Research Card:

```bash
vietquant trapbench run                                                          # mười lăm cái bẫy nghiên cứu, mỗi bẫy đối chiếu với một oracle độc lập
vietquant trapbench robustness --seeds 1-20                                      # chạy lại mọi bẫy trên 20 seed
vietquant markets vn.hose --history                                              # các phiên bản luật sàn có ngày hiệu lực và nguồn
vietquant lab backtest examples/lab/backtest_momentum.json --html momentum.html  # backtest, quét tham số, báo cáo factor
vietquant lab backtest examples/lab/backtest_vn_hose.json                        # cùng engine, theo luật HOSE
vietquant live run examples/live/backtest_sma.json                               # runtime sự kiện, cùng kết quả khớp lệnh
vietquant lab book examples/lab/orderbook.json --html book.html                  # order book và market maker
vietquant regime study examples/lab/regime_study.json --html regimes.html        # market regime và kiểm định
vietquant rl run examples/lab/rl_execution.json --html rl.html                   # huấn luyện và đánh giá một agent RL
vietquant rl walk-forward examples/rl/walk_forward.json --html wf.html           # huấn luyện lại và kiểm tra agent theo từng fold
vietquant rl offline examples/rl/offline.json --html offline.html                # RL offline, kiểm tra bằng đánh giá off-policy
vietquant data inspect examples/data/bars_dirty.csv --html quality.html          # kiểm tra chất lượng dữ liệu
vietquant fund demo --html fund.html                                             # một quỹ đa chiến lược toàn cầu mô phỏng và báo cáo nhà đầu tư của nó
vietquant training build examples/training/recipe.json --out quant-data          # dữ liệu huấn luyện LLM kèm dataset card
vietquant video export examples/video/brief.json --out video-kit                 # storyboard, khung hình, phụ đề, chuyển động cho video tài chính
vietquant app --open                                                             # tất cả những thứ trên, tương tác trực tiếp
```

Bản demo quỹ không cần dữ liệu hay tài khoản: nó chạy một quỹ đa chiến lược có seed trên thị trường toàn cầu tổng hợp và ghi một báo cáo nhà đầu tư HTML tự đóng gói (`vietquant fund demo --seed N` đổi seed; không có `--html` thì báo cáo được in ra dạng Markdown). Để chạy quỹ của riêng bạn, viết một spec JSON như [`examples/fund/global_multistrat.json`](examples/fund/global_multistrat.json) rồi chạy `vietquant fund run SPEC --html report.html`. [Hướng dẫn quỹ phòng hộ](docs/hedge-fund.md) giải thích spec.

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
| 20 | [Verifiable research end to end](docs/tutorials/20-verifiable-research.md) | Xem các bẫy khiến backtest nói sai, giao dịch theo đúng quy định và danh sách niêm yết của từng ngày, đếm mọi lần thử, mở lockbox đã niêm phong đúng một lần, và để AI agent nghiên cứu mà không giấu được số lần thử. |
| 21 | [Stops and brackets on HOSE](docs/tutorials/21-stops-and-brackets.md) | Bảo vệ vị thế bằng lệnh stop giả lập và bracket dưới T+2 và biên ±7%, xem lệnh khớp khi giá nhảy qua mức stop, so sánh các chính sách intrabar và bọc cả chiến lược bằng `exits`. |
| 22 | [Parameter search and walk-forward](docs/tutorials/22-parameter-search-and-walk-forward.md) | So sánh tìm kiếm ngẫu nhiên, TPE và lưới, chạy tối ưu walk-forward và đếm mọi lần thử trong một study với deflated Sharpe ratio. |
| 23 | [Labels and meta-labelling](docs/tutorials/23-labels-and-meta-labeling.md) | Tạo sự kiện CUSUM và nhãn triple-barrier theo luật HOSE, meta-label cho tín hiệu SMA, đặt trọng số mẫu và đánh giá bằng CPCV. |
| 24 | [Portfolio risk measures](docs/tutorials/24-portfolio-risk-measures.md) | So sánh minimum variance, minimum CVaR và HERC, thêm trần theo ngành và đổi trọng số thành lô 100 cổ phiếu nguyên. |
| 25 | [Tick-level backtesting](docs/tutorials/25-tick-level-backtesting.md) | Chạy market maker trên dữ liệu tick tổng hợp và so sánh mô hình hàng đợi và độ trễ. |
| 26 | [Factor research with expressions](docs/tutorials/26-factor-mining-with-expressions.md) | Viết biểu thức kiểu Qlib, dựng Alpha360 và khai phá factor với mọi lần thử đều được đếm. |
| 27 | [World macro data](docs/tutorials/27-world-macro-data.md) | Tải chuỗi vĩ mô chính thức theo point-in-time, lọc backtest theo dữ liệu đó mà không nhìn trước tương lai, và tính Sharpe cùng lợi suất USD dựa trên chúng. |
| 28 | [AI agents, data and charts](docs/tutorials/28-ai-agents-data-and-charts.md) | Kết nối agent qua MCP, cho agent đọc các bảng đằng sau một backtest và xem biểu đồ của chúng, và vẽ chuỗi vĩ mô như được biết tại một ngày. |
| 29 | [Quant mathematics on a VN30F day](docs/tutorials/29-quant-mathematics.md) | Đo phương sai trong ngày có nhiễu và bước nhảy, ước lượng dòng lệnh Hawkes, báo giá và thực thi trên bước giá 0,1 điểm, định giá chứng quyền theo Heston và khớp smile của nó, và kiểm định một cặp đồng tích hợp. |
| 30 | [A global multi-strategy hedge fund](docs/tutorials/30-global-hedge-fund.md) | Chạy một quỹ đa chiến lược mô phỏng trên thị trường toàn cầu: điều khoản nhà đầu tư và kế toán, các pod có bậc thang drawdown, chiến lược hệ thống, rủi ro và phân bổ hiệu suất, và báo cáo nhà đầu tư. |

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

Tài liệu cũng có trên website [https://0xharryriddle.github.io/VietQuant/](https://0xharryriddle.github.io/VietQuant/), kèm [sổ đăng ký nghiên cứu](https://0xharryriddle.github.io/VietQuant/research/vi/) công khai gồm các card đã niêm phong và [bảng xếp hạng Evalbench](https://0xharryriddle.github.io/VietQuant/leaderboard/vi.html). Workflow `Docs` dựng lại website sau mỗi lần push lên `main`; `tools/build_site.sh` dựng các trang tương tự trên máy.

Tài liệu chi tiết viết bằng tiếng Anh:

| Hướng dẫn | Nội dung |
|---|---|
| [Getting started](docs/getting-started.md) | Cài đặt, app, CLI và dữ liệu riêng |
| [Strategy and mathematics atlas](docs/atlas.md) · [Crypto HFT playbook](docs/hft-playbook.md) · [Curriculum](docs/curriculum.md) | Mười ba nhóm chiến lược giao dịch và toán học đằng sau, từ bài báo học thuật đến thực tiễn công nghiệp, mỗi mục chỉ ra module VietQuant hiện thực nó; các nguyên tắc HFT crypto của Jeff Yan gắn với công cụ VietQuant; lộ trình học từ toán nền tảng đến HFT thực tế với sách, khóa học và bài học |
| [Trap Bench](docs/trapbench.md) · [Studies](docs/studies.md) · [AI agents (MCP)](docs/mcp.md) | Các cái bẫy và điểm của từng framework; kế toán tìm kiếm và lockbox; server cho agent có rào chắn, tài nguyên dữ liệu và biểu đồ của nó |
| [Configuration](docs/configuration.md) | Mọi trường của config backtest và order book, gồm luật sàn và sự kiện doanh nghiệp |
| [Markets](docs/markets.md) | Luật sàn cho Việt Nam, cổ phiếu Mỹ, crypto, FX và futures |
| [Hedge fund](docs/hedge-fund.md) · [Fund accounting](docs/fund-accounting.md) · [Fund platform](docs/fund-platform.md) | Tầng quỹ mô phỏng: điều khoản, kế toán, equalisation, pod, bậc thang drawdown và báo cáo |
| [Systematic strategies](docs/systematic-strategies.md) · [Fund risk](docs/fund-risk.md) · [Global markets](docs/global-markets.md) | Các chiến lược và factor đã đăng ký; rủi ro, định cỡ vị thế và phân bổ hiệu suất; cổ phiếu Mỹ, futures CME, FX G10 và perpetual crypto |
| [Live trading](docs/live.md) · [Providers](docs/providers.md) | Runtime sự kiện, rủi ro và sàn; nguồn dữ liệu và broker |
| [Hyperliquid](docs/hyperliquid.md) · [Binance USD-M](docs/binance-usdm.md) · [Crypto live](docs/live-crypto.md) | Dữ liệu và broker cho hợp đồng vĩnh cửu, đối soát và kill switch |
| [HFT calibration](docs/hft-calibration.md) · [Crypto alpha](docs/crypto-alpha.md) · [Cross-venue](docs/cross-venue.md) · [HFT kit](docs/hft-kit.md) · [Hot path](docs/hot-path.md) · [Telegram bot](docs/bot.md) | Phí, funding, hiệu chỉnh độ trễ và hàng đợi; tín hiệu dòng lệnh và markout; báo giá trên một sàn theo giá của sàn khác; lõi báo giá native; vận hành phiên từ Telegram |
| [Data engineering](docs/data.md) · [Data lake](docs/lake.md) | Bảng, nguồn file và SQL, kiểm tra chất lượng; lưu trữ Parquet/DuckDB và nạp dữ liệu |
| [Features and factors](docs/features.md) · [Alpha158](docs/alpha158.md) · [Market regimes](docs/regimes.md) | Feature panel, đầu vào point-in-time và báo cáo factor; Alpha158 của Qlib đối chiếu với chính Qlib; nhận diện và kiểm định regime |
| [Research Card](docs/research-cards.md) · [Badges](docs/badges.md) · [Ask](docs/ask.md) · [Recipes](docs/recipes.md) | Đơn vị đầu ra và mã băm của nó; badge kiểm tra điều gì; đặt câu hỏi; 76 câu hỏi dưới dạng dữ liệu |
| [Products](docs/products.md) · [Signal feed](docs/signal-feed.md) · [Registry](docs/registry.md) · [News and events](docs/news-events.md) | Thread, bài viết, brief video, config paper và pitch từ một thẻ; track record nối chuỗi mã băm; thẻ đã niêm phong và website tĩnh; kho tin tức point-in-time và event study |
| [Data catalog](docs/data-catalog.md) · [Data packs](docs/data-packs.md) | Các nguồn kèm giấy phép; bộ dữ liệu băm nội dung với giấy phép cho từng file |
| [Playbooks](docs/playbooks/newsletter.md) | [Bản tin](docs/playbooks/newsletter.md), [kênh video](docs/playbooks/video-channel.md), [quỹ mô phỏng](docs/playbooks/simulated-fund.md) và [dịch vụ nghiên cứu](docs/playbooks/research-service.md), kèm ghi chú tuân thủ tại Việt Nam |
| [Course](docs/learn.md) · [Evalbench](docs/evalbench.md) · [Agent skills](docs/agent-skills.md) | Khóa học song ngữ; benchmark cho trợ lý AI; skill cho trợ lý lập trình |
| [Publishing](docs/publishing.md) · [Marketplace](docs/marketplace.md) · [Fine-tuning](docs/finetune.md) | Xuất bản lên Hugging Face; chỉ mục plugin có chữ ký; fine-tune LoRA bằng MLX tùy chọn |
| [App song ngữ](docs/app-vietnamese.md) | App cục bộ bằng tiếng Việt và tiếng Anh |
| [Studio](docs/studio.md) | Báo cáo thị trường Việt Nam có thể xuất bản và kiểm chứng: thread X, bài viết và biểu đồ tiếng Việt và tiếng Anh, có kiểm tra số liệu và ngôn từ |
| [Dữ liệu huấn luyện LLM](docs/training-data.md) | Ngân hàng bài tập, bộ chấm và hàm thưởng, cặp ưu tiên, hội thoại dùng công cụ, kho văn bản tiền huấn luyện và recipe |
| [Post-training](docs/post-training.md) · [Evals](docs/evals.md) | Reward và tệp cho các framework, rejection sampling, khử nhiễm; benchmark công khai, so sánh checkpoint và gate |
| [Tư liệu video](docs/video.md) · [Thiết kế video](docs/video-design.md) | Brief, phân tích, storyboard, lời dẫn, phụ đề, khung hình, thành phần chuyển động và quy chuẩn thiết kế |
| [Portfolio construction](docs/portfolio.md) · [Experiments and ML](docs/experiments.md) | Bộ tối ưu và mô hình rủi ro; kho thí nghiệm và kiểm định mô hình |
| [Reinforcement learning](docs/rl.md) | Môi trường, agent, deep RL, RL offline và đánh giá off-policy, kiểm định và tìm siêu tham số, huấn luyện nhiều agent, triển khai, Gymnasium |
| [Synthetic markets](docs/synth.md) · [Derivatives](docs/derivatives.md) | Mô hình ngẫu nhiên, bootstrap, hiệu chỉnh tham số và kịch bản; định giá quyền chọn, Greeks, thực hiện quyền kiểu Mỹ |
| [Performance](docs/performance.md) · [Deployment](docs/deployment.md) | Engine vector hóa, lõi Rust, benchmark và so sánh đo đạc với framework khác; API server, Docker và workflow |
| [Visualization](docs/visualization.md) | Dashboard, tearsheet, biểu đồ SVG, notebook |
| [Python API](docs/python-api.md) · [CLI](docs/cli.md) · [R](docs/r.md) | Dùng thư viện, mọi lệnh CLI, package R |
| [Layers and slots](docs/layers.md) · [Plugins](docs/plugins.md) | Các layer, cắm thành phần vào và tắt thành phần; mở rộng VietQuant bằng gói plugin |
| [Architecture](docs/architecture.md) · [Methodology](docs/methodology.md) | Thiết kế và bất biến; những gì bộ mô phỏng mô hình hóa và các thiên lệch cần tránh |

## Trạng thái dự án

VietQuant đang ở giai đoạn trước 1.0; bản phát hành hiện tại là `0.4.0` ([ghi chú phát hành](https://github.com/0xharryriddle/VietQuant/releases/tag/v0.4.0)). API công khai là tập tên trong `vietquant.__all__`; API vẫn có thể thay đổi giữa các phiên bản minor, và mọi thay đổi đều được ghi trong [changelog](CHANGELOG.md).

> [!IMPORTANT]
> Kết quả từ backtest, bộ mô phỏng và paper trading không phải bằng chứng về hiệu quả giao dịch thực tế, và không có nội dung nào là khuyến nghị đầu tư. Các adapter broker (SSI, DNSE, Alpaca, OANDA, Binance testnet) được viết theo tài liệu của nhà cung cấp nhưng **chưa được chạy thử với tài khoản thật**; các luồng crypto công khai và yfinance đã được kiểm tra trực tiếp, như ghi trong `vietquant providers`. Lệnh chỉ tới broker thật ở chế độ `live` khi có cả cờ `--live` và xác nhận trong config. Hãy đọc giới hạn trong [methodology](docs/methodology.md) và [live trading](docs/live.md) trước khi dựa vào bất kỳ kết quả nào.

## Đóng góp

Mọi báo lỗi, đề xuất tính năng và pull request đều được hoan nghênh. Bắt đầu với [CONTRIBUTING](CONTRIBUTING.md) (cài đặt, cổng kiểm tra cục bộ và quy tắc viết code), và tuân theo [Code of Conduct](CODE_OF_CONDUCT.md). Báo cáo lỗ hổng bảo mật một cách riêng tư theo hướng dẫn trong [SECURITY](SECURITY.md).

## Trích dẫn

Nếu VietQuant hỗ trợ nghiên cứu của bạn, vui lòng trích dẫn. Nút **Cite this repository** của GitHub đọc từ [`CITATION.cff`](CITATION.cff).

## Giấy phép

Phát hành theo [Apache License 2.0](LICENSE). Bản quyền © 2026 Nguyen Thai Cong (Harry Riddle). Xem [NOTICE](NOTICE).
