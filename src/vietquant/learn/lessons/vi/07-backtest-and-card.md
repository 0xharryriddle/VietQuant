---
id: backtest_card
title: Backtest với VietQuant và cách đọc Thẻ nghiên cứu
summary: Chạy một backtest trên dữ liệu tổng hợp, kiểm tra nhìn trước và đọc thẻ ghi lại kết quả.
exercises: beta, correlation, information_ratio
---
## Sau bài này bạn làm được gì

- Sinh dữ liệu tổng hợp, chạy backtest từ cấu hình JSON và đọc các con số chính.
- Kiểm tra cấu hình xem có nhìn trước hay không.
- Đọc một Thẻ nghiên cứu, kiểm tra mã băm và xem thẻ đạt huy hiệu nào.

## 1. Dữ liệu và cấu hình

Mọi thứ ở đây đều là dữ liệu tổng hợp, vì vậy chạy được ở bất cứ đâu:

```bash
vietquant lab synth --symbols VNA,VNB --periods 400 --seed 7 --out bars.csv
```

```python
import json
from pathlib import Path

config = {
    "title": "Giao cắt SMA trên dữ liệu tổng hợp",
    "data": {"csv": "bars.csv"},
    "strategy": {"name": "sma_crossover", "params": {"fast": 20, "slow": 100}},
    "account": {"initial_cash": "1000000"},
    "costs": {"commission_bps": "15", "sell_tax_bps": "10"},
}
Path("config.json").write_text(json.dumps(config, indent=2))
print(sorted(config))
```

```output
['account', 'costs', 'data', 'strategy', 'title']
```

## 2. Chạy và đọc kết quả

```python
from vietquant import lab

run = lab.run_backtest_config(config, base_dir=Path("."))
perf, trading = run.summary["performance"], run.summary["trading"]
print(
    f"tổng lợi suất {perf['total_return']:+.2%} so với chuẩn so sánh {perf['benchmark_return']:+.2%}"
)
print(
    f"Sharpe {perf['sharpe']:.2f}, sụt giảm tối đa {perf['max_drawdown']:.2%}, số kỳ {perf['periods']}"
)
print(f"số lệnh {trading['trades']}, phí đã trả {trading['fees']:.0f}")
```

```output
tổng lợi suất -5.77% so với chuẩn so sánh -10.33%
Sharpe -0.34, sụt giảm tối đa -12.35%, số kỳ 399
số lệnh 4, phí đã trả 7827
```

Bốn lệnh trong 400 thanh là quá ít để kết luận điều gì. Cách đọc đúng là xem số lệnh, chuẩn so
sánh, chi phí và mức sụt giảm trước khi nhìn lợi suất chính. Tệp có thanh giá cho mọi ngày trong
tuần nên tỷ lệ Sharpe tính 365 thanh mỗi năm; thanh chỉ có ngày làm việc thì tính 252.

Các bài tập so sánh lợi suất `r` của chiến lược với lợi suất `b` của chuẩn so sánh trên cùng các kỳ:

- **Hệ số tương quan** là tương quan mẫu (Pearson) của `r` và `b`.
- **Beta** là `cov(r, b) / var(b)`, hiệp phương sai mẫu chia cho phương sai mẫu: chiến lược dịch
  chuyển bao nhiêu khi chuẩn so sánh dịch chuyển một đơn vị.
- **Tỷ số thông tin** là trung bình lợi suất chủ động `r - b` chia cho độ lệch chuẩn mẫu của nó,
  năm hóa bằng `√12` với lợi suất tháng.

## 3. Kiểm tra nhìn trước

```bash
vietquant audit lookahead config.json
```

Công cụ chạy lại cấu hình sau khi bỏ các thanh về sau tại những thời điểm quyết định được lấy mẫu
rồi so sánh các quyết định tại đó: quyết định nào thay đổi khi bỏ các thanh về sau đã dùng thông
tin lẽ ra không được có. Kết quả đạt chỉ bao phủ các thời điểm đã kiểm tra.

## 4. Thẻ nghiên cứu

Thẻ ghi lại một kết quả để người đọc kiểm tra được: câu hỏi, giả thuyết nêu trước khi chạy, kết
luận, bằng chứng, giới hạn và lệnh chạy lại. Hai mã băm làm thẻ khó bị sửa lén: `result_sha256`
bao phủ phần phải tái lập chính xác, `card_sha256` bao phủ toàn bộ thẻ.

```python
from dataclasses import replace

from vietquant.card import Metric, ResearchCard, verify_card
from vietquant.card.badge import evaluate

card = ResearchCard(
    kind="backtest",
    title="Giao cắt SMA trên dữ liệu tổng hợp",
    question="Giao cắt SMA 20/100 có thắng mua và nắm giữ sau chi phí không?",
    hypothesis="Chiến lược giao cắt có hệ số Sharpe dương sau chi phí.",
    claim=f"Sharpe {perf['sharpe']:.2f} trong {perf['periods']} ngày; lợi suất chuẩn so sánh "
    f"{perf['benchmark_return']:+.1%}.",
    verdict="inconclusive",
    lang="vi",
    metrics=(Metric("sharpe", "Sharpe", round(perf["sharpe"], 4), headline=True),),
    evidence={"trials": {"n": 1, "budget": None}, "lookahead_audit": "pass", "lockbox": "not_used"},
    limits=("Dữ liệu tổng hợp; một cấu hình; bốn lệnh.",),
    provenance={"seed": 7, "command": "vietquant lab backtest config.json"},
).sealed()

print("vấn đề:", verify_card(card))
tampered = replace(card, claim="Sharpe 3.00 trong 400 ngày.")
print("sau khi sửa kết luận:", len(verify_card(tampered)), "vấn đề")
for level, badge in evaluate(card).items():
    print(level, "đạt" if badge.earned else "chưa đạt")
for reason in evaluate(card)["verified"].reasons:
    print("-", reason)
```

```output
vấn đề: []
sau khi sửa kết luận: 2 vấn đề
verified chưa đạt
reproduced chưa đạt
lockbox chưa đạt
- dsr_pbo: a strategy card needs deflated Sharpe and PBO as probabilities in [0, 1]
```

Thẻ còn nguyên vẹn (không có vấn đề) và bản bị sửa bị mã băm phát hiện. Thẻ chưa đạt `verified` vì
thẻ kiểm định một chiến lược còn phải có Sharpe giảm phát và PBO: các quy tắc nằm trong
`vietquant.card.badge` và được giải thích ở `docs/badges.md` (bằng tiếng Anh). Mã băm chứng minh thẻ
không bị sửa và lần chạy lại cho cùng kết quả; nó không chứng minh phương pháp đúng.

Làm bài tập: `vietquant learn exercise backtest_card`.
