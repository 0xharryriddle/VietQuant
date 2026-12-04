---
title: VietQuant bằng tiếng Việt
description: Nghiên cứu định lượng có thể kiểm chứng. Mỗi câu hỏi kết thúc bằng một Research Card đã niêm phong.
hide:
  - navigation
---

<div class="vq-home" markdown>

# VietQuant

<p class="vq-lede">Bộ công cụ Python cho nghiên cứu định lượng mà người khác kiểm chứng được. Bạn đặt câu
hỏi; VietQuant nêu giả thuyết và quy tắc bác bỏ nó, chạy kiểm định, đếm mọi cấu hình đã thử,
rồi niêm phong câu trả lời trong một <strong>Research Card</strong> kèm bằng chứng, giới hạn và
hai mã băm. Luật thị trường Việt Nam có sẵn, hỗ trợ thị trường quốc tế, và phần chạy chỉ dùng
thư viện chuẩn của Python.</p>

<p class="vq-statement">Trên dữ liệu mô phỏng (seed 7, 756 ngày), giao cắt SMA 20/50 đạt tỷ lệ Sharpe
0,72 và sụt giảm tối đa −15,0%; sau khi đếm 3 lần thử, xác suất Sharpe giảm phát của cấu hình
tốt nhất là 86%, nên giả thuyết không được ủng hộ.</p>
<p class="vq-verdict"><span class="vq-dot"></span>Kết luận: không được ủng hộ · quy tắc đặt trước khi chạy:
bác bỏ nếu dưới 95%</p>
<p class="vq-provenance">vietquant quickstart --lang vi · recipe sma-20-50 · seed 7 · 755 quan sát ·
3 lần thử · result_sha256 e436aa9b300f… · <a href="../research/vi/cards/recipe-e436aa9b300f.html">mở card này</a></p>

<div class="vq-actions" markdown>
[Bắt đầu](getting-started.md){ .md-button .md-button--primary }
[Đặt câu hỏi](ask.md){ .md-button }
[Sổ đăng ký nghiên cứu](https://0xharryriddle.github.io/VietQuant/research/vi/){ .md-button }
[Bảng xếp hạng Evalbench](https://0xharryriddle.github.io/VietQuant/leaderboard/vi.html){ .md-button }
[English](index.md){ .md-button }
</div>

</div>

Câu trên là kết luận của một card thật, dòng đầu tiên mà `vietquant quickstart --lang vi` in ra.
Kết luận là *không được ủng hộ* vì quy tắc viết trước khi chạy đòi xác suất Sharpe giảm phát 95%
sau khi đếm cả ba cấu hình, và cấu hình tốt nhất chỉ đạt 86%. Một báo cáo backtest thông thường
sẽ dừng ở con số Sharpe 0,72.

Tài liệu chi tiết viết bằng tiếng Anh. Phần mềm, app, khóa học, card và sản phẩm đều có tiếng Việt.

## Từ câu hỏi đến card

```mermaid
flowchart LR
  Q["Câu hỏi<br/>(tiếng Việt hoặc tiếng Anh)"] --> P["Kế hoạch<br/>giả thuyết, dữ liệu,<br/>quy tắc bác bỏ, các bước"]
  P --> R["Chạy<br/>dữ liệu có seed, CSV<br/>hoặc data pack"]
  R --> C["Research Card<br/>kết luận, bằng chứng,<br/>giới hạn, chi phí, mã băm"]
  C --> V["card verify<br/>card reproduce"]
  C --> G["sổ đăng ký, huy hiệu"]
  C --> D["sản phẩm, signal feed"]
```

1. **Lập kế hoạch.** `vietquant ask` biến câu hỏi thành giả thuyết có thể bác bỏ, dữ liệu cần dùng
   và quy tắc bác bỏ, trước khi chạy bất cứ thứ gì. Bộ lập kế hoạch theo luật chạy offline; mô
   hình ngôn ngữ cũng có thể đề xuất kế hoạch, và VietQuant kiểm tra nghiêm ngặt trước khi dùng.
2. **Chạy.** Engine áp luật của sàn (biên độ giá HOSE, lô 100, thanh toán T+2, phí và thuế, hoặc
   luật của sàn quốc tế), ghi mọi lần thử vào một study và kiểm tra lỗi nhìn trước (look-ahead).
3. **Niêm phong.** Card chứa câu kết luận dựng từ số đã tính, phán quyết (`supported`,
   `not_supported`, `inconclusive`, `descriptive` hoặc `refused`), bằng chứng, giới hạn và chi phí.
   `result_sha256` phủ phần phải tái lập chính xác; `card_sha256` phủ toàn bộ card.
4. **Kiểm tra và dùng.** Ai cũng có thể kiểm tra mã băm, chạy lại lệnh, đưa card vào sổ đăng ký,
   hoặc biến nó thành thread, bài viết, brief video hay cấu hình paper trading.

<figure markdown>
![Research Card của quick start](assets/site/card-vi-light.webp#only-light){ loading=lazy }
![Research Card của quick start](assets/site/card-vi-dark.webp#only-dark){ loading=lazy }
<figcaption>Card ở dạng trang HTML độc lập (<code>vietquant card render</code>).
Mọi con số truy được về lần chạy, và mục giới hạn nói rõ kết quả không chứng minh điều gì.</figcaption>
</figure>

## Bắt đầu nhanh

VietQuant cần Python 3.11 trở lên. Gói chưa có trên PyPI; hãy cài bản phát hành từ GitHub.

=== "pip"

    ```bash
    pip install "vietquant @ git+https://github.com/0xharryriddle/VietQuant.git@v0.3.1"
    vietquant quickstart --lang vi          # ghi card.json, card.md, card.html
    vietquant card verify card.json         # tính lại hai mã băm
    ```

=== "uv"

    ```bash
    uv tool install "vietquant @ git+https://github.com/0xharryriddle/VietQuant.git@v0.3.1"
    vietquant ask "Có hiệu ứng tháng Một không?" --lang vi --card thang-mot.html
    vietquant recipes list                  # 76 câu hỏi kinh điển, chạy được ngay
    ```

=== "Python"

    ```python
    from vietquant.ask import ask

    result = ask("Động lượng có còn hiệu quả sau phí 30 bps không?", lang="vi", seed=7)
    print(result.card.verdict, result.card.claim)
    result.card.write("dong-luong.html")
    ```

=== "Khóa học"

    ```bash
    vietquant learn list                    # 10 bài, tiếng Việt và tiếng Anh
    vietquant learn lesson 1 --lang vi
    vietquant learn exercise 1 --lang vi    # bài tập có chấm điểm
    ```

    Xem [khóa học](learn.md) và [app tiếng Việt](app-vietnamese.md) (`vietquant app`).

## Có gì trong bộ công cụ

| Mảng | Bạn có gì | Bắt đầu ở đâu |
|---|---|---|
| Research Card | Kết luận, phán quyết, quy tắc đặt trước, bằng chứng, giới hạn, chi phí và hai mã băm; xuất ra text, Markdown, HTML, JSON; kiểm tra và chạy lại | [Research Cards](research-cards.md) |
| Hỏi và recipe | Câu hỏi tiếng Việt hoặc tiếng Anh thành kế hoạch đã kiểm tra và một card; 76 câu hỏi kinh điển; `research-auto` giữ một ngân sách thử cho nhiều giả thuyết | [Ask](ask.md), [Recipes](recipes.md) |
| Backtest trung thực | Engine theo nến và theo tick với luật HOSE, HNX, UPCoM, VN30F và các sàn quốc tế, phí, ký quỹ, thanh toán; chẩn đoán xếp hạng điểm yếu của một kết quả | [Hướng dẫn 9](tutorials/09-vietnamese-market.md), [Lệnh](orders.md), [Kiểm toán chiến lược](strategy-audit.md) |
| Kế toán tìm kiếm | Study đếm mọi lần thử, Sharpe giảm phát, PBO, Reality Check, SPA, lockbox chỉ mở một lần; Trap Bench với mười cái bẫy backtest | [Studies](studies.md), [Trap Bench](trapbench.md) |
| Dữ liệu | Nguồn dữ liệu kèm giấy phép và ghi chú point-in-time, data pack định danh bằng mã băm, data lake Parquet, chuỗi vĩ mô theo ngày, kho tin tức point-in-time và event study | [Data catalog](data-catalog.md), [Data packs](data-packs.md), [Tin tức](news-events.md) |
| Mô hình và đặc trưng | Đặc trưng không rò rỉ, Alpha158 và Alpha360, nhãn, purged cross-validation, chế độ thị trường, tối ưu danh mục, học tăng cường với 15 môi trường | [Features](features.md), [Model validation](model-validation.md), [RL](rl.md) |
| Toán tài chính | Định giá quyền chọn bằng hàm đặc trưng, SVI và SABR, biến động thực hiện và kiểm định bước nhảy, quá trình Hawkes, tạo lập thị trường và khớp lệnh tối ưu, copula và rủi ro đuôi | [Quant mathematics](quant-math.md) |
| Mô phỏng quỹ | Các pod chiến lược, nền tảng có thang sụt giảm, điều khoản nhà đầu tư, phí, equalisation, gate và báo cáo nhà đầu tư | [Hedge fund](hedge-fund.md) |
| AI agent và dữ liệu cho mô hình | Server MCP 41 tool, agent skill, Evalbench, bộ dựng dữ liệu huấn luyện LLM, ví dụ fine-tune, xuất bản lên Hugging Face | [MCP](mcp.md), [Evalbench](evalbench.md), [Training data](training-data.md) |
| Sản phẩm từ bằng chứng | Thread, bài viết, brief video, cấu hình paper trading và pitch từ một card; signal feed nối chuỗi băm kèm track record; bốn playbook kinh doanh một người | [Products](products.md), [Signal feed](signal-feed.md) |
| Tin cậy | Sổ đăng ký nghiên cứu có site tĩnh, huy hiệu tính bằng luật, chỉ mục plugin kiểm bằng mã băm và chữ ký SSH | [Registry](registry.md), [Badges](badges.md), [Marketplace](marketplace.md) |
| Học | Khóa học mười bài tiếng Việt và tiếng Anh có bài tập chấm điểm; 30 hướng dẫn chạy từ đầu đến cuối | [Khóa học](learn.md), [Hướng dẫn](tutorials/01-first-backtest.md) |
| Giao diện | App web cục bộ tiếng Việt và tiếng Anh, dashboard HTML offline, báo cáo Studio, gói R | [App](app-vietnamese.md), [Visualization](visualization.md), [R](r.md) |

## Số liệu và nguồn gốc

<div class="vq-facts" markdown>

| Số liệu | Giá trị | Nguồn |
|---|---|---|
| Test đạt trong cổng phát hành | 11.195 (484 bỏ qua) | `./verify.sh` với extra RL, data và R, macOS, 04/12/2026 |
| Phụ thuộc lúc chạy | 0 | `dependencies = []` trong `pyproject.toml`; extra là tùy chọn |
| Recipe | 76 | `vietquant recipes list` |
| Card trong sổ đăng ký công khai | 154 | `vietquant registry verify --registry public/registry` |
| Tool MCP | 41 | `tools/list` của `vietquant mcp` |
| Câu hỏi Evalbench v1 | 316 | `vietquant evalbench info` |
| Nguồn dữ liệu trong catalog | 76 | `vietquant data catalog` |
| Hướng dẫn từng bước | 30 | website này |

</div>

Số test là một lần chạy trên máy; GitHub Actions chạy cùng cổng kiểm tra trên Linux và macOS với
Python 3.11 đến 3.13.

## Bằng chứng đã công bố

<div class="vq-pair" markdown>

<figure markdown>
[![Sổ đăng ký nghiên cứu](assets/site/registry-light.webp#only-light){ loading=lazy }![Sổ đăng ký nghiên cứu](assets/site/registry-dark.webp#only-dark){ loading=lazy }](https://0xharryriddle.github.io/VietQuant/research/vi/)
<figcaption><a href="https://0xharryriddle.github.io/VietQuant/research/vi/">Sổ đăng ký nghiên cứu</a>:
154 card đã niêm phong, được băm lại mỗi lần dựng site. Phần lớn recipe ra <em>không được ủng
hộ</em> trên dữ liệu mô phỏng, và một hiệu ứng lịch qua được ngưỡng do may rủi: sổ đăng ký là bài
học về kiểm định nhiều lần
(<a href="https://github.com/0xharryriddle/VietQuant/blob/main/public/README.md">vì sao</a>).</figcaption>
</figure>

<figure markdown>
[![Bảng xếp hạng Evalbench](assets/site/leaderboard-light.webp#only-light){ loading=lazy }![Bảng xếp hạng Evalbench](assets/site/leaderboard-dark.webp#only-dark){ loading=lazy }](https://0xharryriddle.github.io/VietQuant/leaderboard/vi.html)
<figcaption><a href="https://0xharryriddle.github.io/VietQuant/leaderboard/vi.html">Bảng xếp hạng Evalbench</a>:
316 câu hỏi chấm điểm bằng tiếng Việt và tiếng Anh. Model 0,5B đã tinh chỉnh dẫn đầu với 22,8%,
nhưng nó được huấn luyện trên ngân hàng bài tập của chính VietQuant, nên mức tăng không phải năng
lực tổng quát (<a href="evalbench.md#published-results">chi tiết</a>).</figcaption>
</figure>

</div>

Thêm hình ảnh: [thư viện](gallery.md) dashboard, biểu đồ và báo cáo.

## VietQuant không phải là

- **Không phải khuyến nghị đầu tư.** Card và sản phẩm nêu kết quả thống kê kèm giới hạn; từ ngữ
  mang tính khuyến nghị bị loại khỏi mọi thứ VietQuant viết ra.
- **Mặc định không giao dịch thật.** Backtest và phiên paper là mô phỏng. Có adapter giao dịch
  thật, và hướng dẫn [live trading](live.md) nói rõ chúng bảo đảm và không bảo đảm điều gì.
- **Không phải sandbox.** Plugin là mã Python bình thường chạy trong tiến trình VietQuant.
- **Không phải nhà cung cấp dữ liệu.** VietQuant không phân phối lại dữ liệu có bản quyền; data
  pack mô tả file bằng mã băm và chỉ xuất những gì giấy phép cho phép.

## Trích dẫn và giấy phép

VietQuant phát hành theo Apache License 2.0. Để trích dẫn, dùng
[`CITATION.cff`](https://github.com/0xharryriddle/VietQuant/blob/main/CITATION.cff). Thay đổi
được ghi trong [changelog](https://github.com/0xharryriddle/VietQuant/blob/main/CHANGELOG.md), và
các bản phát hành ở [GitHub](https://github.com/0xharryriddle/VietQuant/releases).
