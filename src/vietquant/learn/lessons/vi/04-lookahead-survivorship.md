---
id: lookahead_survivorship
title: Thiên lệch nhìn trước và thiên lệch người sống sót
summary: Hai cách một backtest dùng thông tin chưa từng tồn tại, kèm ví dụ minh họa và cách kiểm tra.
exercises: concept_lookahead, concept_survivorship
---
## Sau bài này bạn làm được gì

- Nhận ra thiên lệch nhìn trước và thiên lệch người sống sót trong một thiết kế.
- Thấy nhiễu thuần túy có thể cho ra lợi nhuận lớn thế nào khi thông tin bị rò rỉ.
- Chạy công cụ kiểm tra nhìn trước của VietQuant.

## Thiên lệch nhìn trước

Backtest có thiên lệch nhìn trước khi quyết định tại thời điểm `t` dùng dữ liệu chưa được biết tại
`t`. Các dạng thường gặp: giao dịch tại giá đóng cửa bằng tín hiệu tính từ chính giá đóng cửa đó,
dùng báo cáo tài chính theo ngày cuối kỳ thay vì ngày công bố, dùng danh sách thành phần chỉ số
hiện tại cho quá khứ, và chuẩn hóa bằng thống kê của toàn bộ mẫu.

Ví dụ dưới đây giao dịch trên một bước đi ngẫu nhiên. Không có gì để dự đoán, nên một quy tắc
trung thực không kiếm được gì.

```python
import math
import random
import statistics

rng = random.Random(5)
returns = [rng.gauss(0.0, 0.01) for _ in range(1000)]


def sharpe(x):
    return statistics.mean(x) / statistics.stdev(x) * math.sqrt(252)


# Thiên lệch: vị thế ngày t là dấu của chính lợi suất ngày t.
biased = [abs(r) for r in returns]
# Trung thực: vị thế ngày t là dấu của lợi suất ngày t-1.
honest = [(1 if returns[t - 1] > 0 else -1) * returns[t] for t in range(1, len(returns))]
print(f"Sharpe thiên lệch {sharpe(biased):.1f}, Sharpe trung thực {sharpe(honest):.2f}")
```

```output
Sharpe thiên lệch 20.4, Sharpe trung thực -0.06
```

Quy tắc thiên lệch trông như một phép màu. Cách chữa nằm ở cấu trúc: tín hiệu tính bằng dữ liệu
đến thanh `t` chỉ được khớp lệnh ở thanh `t + 1` trở đi. Để kiểm tra một chiến lược thay vì tin
nó, `vietquant audit lookahead CONFIG` chạy lại cấu hình sau khi bỏ các thanh về sau tại những
thời điểm quyết định được lấy mẫu và kiểm tra rằng quyết định tại đó không đổi (bài 7 sẽ chạy
lệnh này). Kết quả đạt chỉ bao phủ các thời điểm đã kiểm tra; báo cáo cho biết đã kiểm tra bao
nhiêu thời điểm và khả năng mẫu bỏ sót một lỗi chỉ xảy ra ở vài thời điểm.

## Thiên lệch người sống sót

Kiểm tra trên danh sách cổ phiếu của hôm nay (ví dụ VN30 hiện tại) lặng lẽ bỏ đi các công ty đã bị
hủy niêm yết, sáp nhập hoặc rớt khỏi chỉ số. Lịch sử của chúng chính là phần xấu của mẫu, nên kết
quả trung bình quá đẹp.

```python
rng = random.Random(3)
finals = []
for _ in range(500):  # 500 cổ phiếu, ba năm phiên ngày, không có kỹ năng nào
    daily = [rng.gauss(0.0, 0.02) for _ in range(750)]
    finals.append(math.prod(1 + x for x in daily) - 1)
survivors = [f for f in finals if f > -0.5]  # những mã không sụp đổ
print(f"cả {len(finals)} cổ phiếu: trung bình {statistics.mean(finals):+.1%}")
print(f"người sống sót ({len(survivors)}): trung bình {statistics.mean(survivors):+.1%}")
```

```output
cả 500 cổ phiếu: trung bình -2.2%
người sống sót (416): trung bình +10.0%
```

Cách khắc phục: dùng danh sách thành phần đúng tại từng thời điểm và giữ lại các mã đã hủy niêm
yết cùng giá cuối cùng của chúng; nếu không làm được, hãy nêu điều đó trong phần giới hạn của kết
quả và chấp nhận rằng các con số có xu hướng lạc quan.

## Các bẫy liên quan

- **Dữ liệu bị điều chỉnh lại:** dùng giá trị như lúc công bố lần đầu, không dùng số đã sửa.
- **Khả năng giao dịch:** backtest mua cổ phiếu tại giá trần của ngày chưa chứng minh được có ai
  khớp được lệnh đó.

Làm bài tập: `vietquant learn exercise lookahead_survivorship`.
