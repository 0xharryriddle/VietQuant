---
title: "VietQuant bằng tiếng Việt"
description: "Nghiên cứu định lượng có thể kiểm chứng. Mỗi câu hỏi kết thúc bằng một Thẻ nghiên cứu (Research Card) đã niêm phong, kèm bằng chứng, giới hạn và hai mã băm."
hide:
  - navigation
---

<div class="vq-home" markdown>

# VietQuant

<p class="vq-lede">Bộ công cụ Python cho nghiên cứu định lượng mà người khác kiểm chứng được. Bạn đặt câu
hỏi; VietQuant nêu giả thuyết và quy tắc bác bỏ nó, chạy kiểm định, đếm mọi cấu hình đã thử,
rồi niêm phong câu trả lời trong một <strong>Thẻ nghiên cứu (Research Card)</strong> kèm bằng chứng,
giới hạn và hai mã băm. Tích hợp sẵn quy định của thị trường Việt Nam, hỗ trợ thị trường quốc tế,
và khi chạy chỉ cần thư viện chuẩn của Python.</p>

<div class="vq-actions" markdown>
[Bắt đầu](getting-started.md){ .md-button .md-button--primary }
[Đặt câu hỏi](ask.md){ .md-button }
[Sổ đăng ký nghiên cứu](https://0xharryriddle.github.io/VietQuant/research/vi/){ .md-button }
[Bảng xếp hạng Evalbench](https://0xharryriddle.github.io/VietQuant/leaderboard/vi.html){ .md-button }
[English](index.md){ .md-button }
</div>

</div>

## Một câu trả lời trông như thế nào

<div class="vq-example" markdown>
<p class="vq-example-label">Ví dụ một kết quả nghiên cứu: kết luận về một ý tưởng giao dịch, không phải về VietQuant. Thẻ do <code>vietquant quickstart --lang vi</code> in ra</p>
<p class="vq-question">Câu hỏi: Chiến lược giao cắt SMA 20/50 có hiệu quả không?</p>
<p class="vq-statement">Trên dữ liệu mô phỏng (seed 7, 756 ngày), giao cắt SMA 20/50 đạt tỷ lệ Sharpe
0,72 và sụt giảm tối đa −15,0%; sau khi đếm 3 lần thử, xác suất Sharpe giảm phát là 84% và xác
suất quá khớp backtest (PBO) là 88%, vượt ngưỡng 50%, nên giả thuyết không được ủng hộ.</p>
<p class="vq-verdict"><span class="vq-dot" aria-hidden="true"></span><strong>Kết luận: dữ liệu không ủng hộ ý tưởng giao dịch này.</strong>
Hai ngưỡng được đặt trước khi chạy: xác suất Sharpe giảm phát (deflated Sharpe) tối thiểu 95% sau
khi đếm cả 3 cấu hình, và xác suất quá khớp backtest (PBO) tối đa 50%. Lần chạy này đạt 84% và
88%, nên không qua cả hai ngưỡng.</p>
<p class="vq-provenance">vietquant quickstart --lang vi · recipe sma-20-50 · seed 7 · 756 ngày (755 lợi suất ngày) ·
3 lần thử · result_sha256 e97b2c05f204… · <a href="../research/vi/cards/recipe-a46f82a1ebfc.html">thẻ đã công bố</a> do một phiên bản trước tạo và báo 86%</p>
</div>

Kết luận nói về ý tưởng giao dịch, không nói về VietQuant. Tỷ lệ Sharpe 0,72 nhìn riêng thì
khá tốt, và một báo cáo backtest thông thường sẽ dừng ở đó; khi đếm cả ba cấu hình đã thử, bằng
chứng không qua cả hai ngưỡng đã ghi ra từ trước, nên thẻ nói rõ điều đó. Mỗi thẻ kết thúc bằng
một trong năm kết luận: **được ủng hộ** (bằng chứng đạt các ngưỡng), **không được ủng hộ** (không
đạt), **chưa đủ bằng chứng** (dữ liệu chưa đủ để quyết định: mẫu ngắn hơn track record tối thiểu
và chỉ hụt ngưỡng Sharpe giảm phát, quá ít quan sát hoặc sự kiện, hoặc một bước cần thiết không
chạy được), **mô tả** (chỉ đo lường, không kiểm định giả thuyết) hoặc **từ chối** (câu hỏi xin
khuyến nghị mua, bán, nắm giữ hoặc dự báo giá). Kết quả tiêu cực được báo cáo rõ ràng như kết quả
tích cực; nhờ vậy kết quả tích cực mới đáng tin.

Tài liệu chi tiết viết bằng tiếng Anh. Phần mềm, app, khóa học, thẻ và sản phẩm đều có tiếng Việt.

## Từ câu hỏi đến thẻ

```mermaid
flowchart LR
  Q["Câu hỏi<br/>(tiếng Việt hoặc tiếng Anh)"] --> P["Kế hoạch<br/>giả thuyết, dữ liệu,<br/>quy tắc bác bỏ, các bước"]
  P --> R["Chạy<br/>dữ liệu có seed, CSV<br/>hoặc data pack"]
  R --> C["Thẻ nghiên cứu<br/>nhận định, kết luận, bằng chứng,<br/>giới hạn, chi phí, mã băm"]
  C --> V["card verify<br/>card reproduce"]
  C --> G["sổ đăng ký, huy hiệu"]
  C --> D["sản phẩm, signal feed"]
```

Tóm tắt bằng chữ: câu hỏi thành một kế hoạch, kế hoạch chạy trên dữ liệu có seed, CSV của bạn
hoặc data pack, và lần chạy kết thúc bằng một thẻ có thể kiểm tra, chạy lại, đưa vào sổ đăng ký
hoặc biến thành sản phẩm.

1. **Lập kế hoạch.** `vietquant ask` biến câu hỏi thành giả thuyết có thể bác bỏ, dữ liệu cần dùng
   và quy tắc bác bỏ, trước khi chạy bất cứ thứ gì. Bộ lập kế hoạch theo luật chạy offline; mô
   hình ngôn ngữ cũng có thể đề xuất kế hoạch, và VietQuant kiểm tra nghiêm ngặt trước khi dùng.
2. **Chạy.** Engine áp luật của sàn (biên độ giá HOSE, lô 100, thanh toán T+2, phí và thuế, hoặc
   luật của sàn quốc tế), ghi mọi lần thử vào một study và kiểm tra lỗi nhìn trước (look-ahead).
3. **Niêm phong.** Thẻ chứa câu nhận định dựng từ số đã tính, kết luận (`supported`,
   `not_supported`, `inconclusive`, `descriptive` hoặc `refused`), bằng chứng, giới hạn và chi phí.
   `result_sha256` được tính trên phần phải tái lập chính xác; `card_sha256` được tính trên toàn
   bộ thẻ.
4. **Kiểm tra và dùng.** Ai cũng có thể kiểm tra mã băm, chạy lại lệnh, đưa thẻ vào sổ đăng ký,
   hoặc biến nó thành thread, bài viết, brief video hay, với thẻ backtest, cấu hình paper trading.

<figure markdown>
![Thẻ nghiên cứu của quick start](assets/site/card-vi-light.webp#only-light){ loading=lazy }
![Thẻ nghiên cứu của quick start](assets/site/card-vi-dark.webp#only-dark){ loading=lazy }
<figcaption>Thẻ ở dạng trang HTML độc lập (<code>vietquant card render</code>).
Mọi con số truy được về lần chạy, và mục giới hạn nói rõ kết quả không chứng minh điều gì.</figcaption>
</figure>

## Bắt đầu nhanh

VietQuant cần Python 3.11 trở lên. Gói chưa có trên PyPI; hãy cài bản phát hành từ GitHub.

=== "pip"

    ```bash
    pip install "vietquant @ git+https://github.com/0xharryriddle/VietQuant.git@v0.4.0"
    vietquant quickstart --lang vi --out quickstart   # ghi quickstart/card.json, card.md, card.html
    vietquant card verify quickstart/card.json        # tính lại hai mã băm
    ```

=== "uv"

    ```bash
    uv tool install "vietquant @ git+https://github.com/0xharryriddle/VietQuant.git@v0.4.0"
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
    vietquant learn list                    # 18 bài, tiếng Việt và tiếng Anh
    vietquant learn lesson 1 --lang vi
    vietquant learn exercise 1 --lang vi    # bài tập có chấm điểm
    ```

    Xem [khóa học](learn.md) và [app tiếng Việt](app-vietnamese.md) (`vietquant app`).

## Có gì trong bộ công cụ

| Mảng | Bạn có gì | Bắt đầu ở đâu |
|---|---|---|
| Thẻ nghiên cứu | Nhận định, kết luận, quy tắc đặt trước, bằng chứng, giới hạn, chi phí và hai mã băm; xuất ra text, Markdown, HTML, JSON; kiểm tra và chạy lại | [Thẻ nghiên cứu](research-cards.md) |
| Hỏi và recipe | Câu hỏi tiếng Việt hoặc tiếng Anh thành kế hoạch đã kiểm tra và một thẻ; 76 câu hỏi kinh điển; `research-auto` giữ một ngân sách thử cho nhiều giả thuyết | [Ask](ask.md), [Recipes](recipes.md) |
| Backtest trung thực | Engine theo nến và theo tick với luật HOSE, HNX, UPCoM, VN30F và các sàn quốc tế, phí, ký quỹ, thanh toán; chẩn đoán xếp hạng điểm yếu của một kết quả | [Hướng dẫn 9](tutorials/09-vietnamese-market.md), [Lệnh](orders.md), [Kiểm toán chiến lược](strategy-audit.md) |
| Đếm số lần thử (search accounting) | Study đếm mọi lần thử, Sharpe giảm phát, PBO, Reality Check, SPA, lockbox chỉ mở một lần; Trap Bench với 15 bẫy backtest | [Studies](studies.md), [Trap Bench](trapbench.md) |
| Dữ liệu | Nguồn dữ liệu kèm giấy phép và ghi chú point-in-time, data pack định danh bằng mã băm, data lake Parquet, chuỗi vĩ mô theo ngày, kho tin tức point-in-time và event study | [Data catalog](data-catalog.md), [Data packs](data-packs.md), [Tin tức](news-events.md) |
| Mô hình và đặc trưng | Đặc trưng không rò rỉ, Alpha158 và Alpha360, nhãn, purged cross-validation, chế độ thị trường, tối ưu danh mục, học tăng cường với 15 môi trường | [Features](features.md), [Model validation](model-validation.md), [RL](rl.md) |
| Toán tài chính | Định giá quyền chọn bằng hàm đặc trưng, SVI và SABR, biến động thực hiện và kiểm định bước nhảy, quá trình Hawkes, tạo lập thị trường và khớp lệnh tối ưu, copula và rủi ro đuôi, trái phiếu và đường cong lãi suất, mô hình lãi suất ngắn hạn, rủi ro tín dụng, kiểm định VaR, quyền chọn exotic và FX, ARIMA và VAR | [Quant mathematics](quant-math.md) |
| Mô phỏng quỹ | Các pod chiến lược, nền tảng có thang sụt giảm, điều khoản nhà đầu tư, phí, equalisation, gate và báo cáo nhà đầu tư | [Hedge fund](hedge-fund.md) |
| AI agent và dữ liệu cho mô hình | Server MCP 47 tool, agent skill, Evalbench, bộ dựng dữ liệu huấn luyện LLM, ví dụ fine-tune, xuất bản lên Hugging Face | [MCP](mcp.md), [Evalbench](evalbench.md), [Training data](training-data.md) |
| Post-training và eval | 48 benchmark công khai về quant, tài chính và kinh doanh, có pass@k, so sánh checkpoint theo cặp và gate cho CI; một hàm reward dùng chung cho TRL, verl, OpenRLHF và `verifiers`; rejection sampling; dữ liệu RL đã khử nhiễm từ tập train của benchmark | [Post-training](post-training.md), [Evals](evals.md) |
| Sản phẩm từ bằng chứng | Thread, bài viết, brief video, cấu hình paper trading và pitch từ một thẻ; signal feed nối chuỗi băm kèm track record; bốn cẩm nang kinh doanh cho người làm một mình | [Products](products.md), [Signal feed](signal-feed.md) |
| Tin cậy | Sổ đăng ký nghiên cứu có site tĩnh, huy hiệu cấp theo quy tắc kiểm tra tự động, chỉ mục plugin kiểm bằng mã băm và chữ ký SSH | [Registry](registry.md), [Badges](badges.md), [Marketplace](marketplace.md) |
| Học | Khóa học mười tám bài tiếng Việt và tiếng Anh có bài tập chấm điểm; 30 hướng dẫn chạy từ đầu đến cuối | [Khóa học](learn.md), [Hướng dẫn](tutorials/01-first-backtest.md) |
| Giao diện | App web cục bộ tiếng Việt và tiếng Anh, dashboard HTML offline, báo cáo Studio, gói R | [App](app-vietnamese.md), [Visualization](visualization.md), [R](r.md) |

## Số liệu và nguồn gốc

<div class="vq-facts" markdown>

| Số liệu | Giá trị | Nguồn |
|---|---|---|
| Số test đạt khi kiểm tra trước phát hành | 11.195 (484 bỏ qua) | `./verify.sh` với extra RL, data và R, macOS, 04/12/2026 |
| Phụ thuộc lúc chạy | 0 | `dependencies = []` trong `pyproject.toml`; extra là tùy chọn |
| Recipe | 76 | `vietquant recipes list` |
| Thẻ trong sổ đăng ký công khai | 154 | `vietquant registry verify --registry public/registry` |
| Tool MCP | 41 | `tools/list` của `vietquant mcp` |
| Câu hỏi Evalbench v1 | 316 | `vietquant evalbench info --set v1` |
| Nguồn dữ liệu trong catalog | 76 | `vietquant data catalog` |
| Hướng dẫn từng bước | 30 | website này |

</div>

Số test lấy từ một lần chạy trên máy cục bộ; GitHub Actions chạy cùng cổng kiểm tra trên Linux và macOS với
Python 3.11 đến 3.13.

## Bằng chứng đã công bố

<div class="vq-pair" markdown>

<figure markdown>
[![Sổ đăng ký nghiên cứu](assets/site/registry-light.webp#only-light){ loading=lazy }![Sổ đăng ký nghiên cứu](assets/site/registry-dark.webp#only-dark){ loading=lazy }](https://0xharryriddle.github.io/VietQuant/research/vi/)
<figcaption><a href="https://0xharryriddle.github.io/VietQuant/research/vi/">Sổ đăng ký nghiên cứu</a>:
154 thẻ đã niêm phong, được băm lại mỗi lần dựng site. Phần lớn recipe ra <em>không được ủng
hộ</em> trên dữ liệu mô phỏng, và một hiệu ứng lịch qua được ngưỡng do may rủi: sổ đăng ký là bài
học về kiểm định nhiều lần
(<a href="https://github.com/0xharryriddle/VietQuant/blob/main/public/README.md">vì sao</a>).</figcaption>
</figure>

<figure markdown>
[![Bảng xếp hạng Evalbench](assets/site/leaderboard-light.webp#only-light){ loading=lazy }![Bảng xếp hạng Evalbench](assets/site/leaderboard-dark.webp#only-dark){ loading=lazy }](https://0xharryriddle.github.io/VietQuant/leaderboard/vi.html)
<figcaption><a href="https://0xharryriddle.github.io/VietQuant/leaderboard/vi.html">Bảng xếp hạng Evalbench</a>:
316 câu hỏi chấm điểm bằng tiếng Việt và tiếng Anh. Mô hình 0,5B đã tinh chỉnh dẫn đầu với 22,8%,
nhưng nó được huấn luyện trên ngân hàng bài tập của chính VietQuant, nên mức tăng không phải năng
lực tổng quát (<a href="evalbench.md#published-results">chi tiết</a>).</figcaption>
</figure>

</div>

Thêm hình ảnh: [thư viện](gallery.md) dashboard, biểu đồ và báo cáo.

## Những gì VietQuant không làm

- **Không phải khuyến nghị đầu tư.** Thẻ và sản phẩm nêu kết quả thống kê kèm giới hạn; từ ngữ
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
