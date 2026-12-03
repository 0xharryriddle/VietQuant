---
id: returns
title: Lợi suất và lãi kép
summary: Lợi suất đơn và lợi suất log, vì sao số trung bình đánh lừa, và cách quy đổi kết quả theo năm.
exercises: simple_return, log_return, compound_return, annualized_return
---
## Sau bài này bạn làm được gì

- Tính lợi suất đơn và lợi suất logarit từ giá.
- Ghép một chuỗi lợi suất và giải thích vì sao trung bình cộng không phải tốc độ tăng trưởng.
- Quy đổi lợi suất theo năm cho mọi kỳ hạn, và biết nên dùng chuỗi giá nào.

## Hai loại lợi suất

Với giá `P`, **lợi suất đơn** trong một kỳ là `r = P_t / P_{t-1} - 1`. **Lợi suất log** là
`ln(P_t / P_{t-1})`.

| | Theo thời gian | Giữa các tài sản trong danh mục |
|---|---|---|
| Đơn | nhân: `(1 + r1)(1 + r2) - 1` | cộng có trọng số: `Σ w_i r_i` |
| Log | cộng: `Σ ln(1 + r_t)` | không cộng được |

Dùng lợi suất đơn để báo cáo danh mục đã sinh lời bao nhiêu, và lợi suất log khi cần cộng các kỳ
(mô hình biến động, hồi quy). Hai loại gần bằng nhau khi biến động nhỏ và lệch nhau khi biến động
lớn.

```python
import math

prices = [100.0, 110.0, 99.0, 108.9]
simple = [b / a - 1 for a, b in zip(prices, prices[1:])]
logs = [math.log(b / a) for a, b in zip(prices, prices[1:])]

print("lợi suất đơn:", [f"{r:+.4f}" for r in simple])
print("tổng các lợi suất đơn:", f"{sum(simple):.4f}")
print("ghép các lợi suất đơn:", f"{math.prod(1 + r for r in simple) - 1:.4f}")
print("exp(tổng lợi suất log) - 1:", f"{math.exp(sum(logs)) - 1:.4f}")
print("giá cuối / giá đầu - 1:", f"{prices[-1] / prices[0] - 1:.4f}")
```

```output
lợi suất đơn: ['+0.1000', '-0.1000', '+0.1000']
tổng các lợi suất đơn: 0.1000
ghép các lợi suất đơn: 0.0890
exp(tổng lợi suất log) - 1: 0.0890
giá cuối / giá đầu - 1: 0.0890
```

Cộng các lợi suất đơn (0,1000) là sai; ghép chúng, hoặc lấy mũ của tổng lợi suất log, mới cho
đúng 8,90%.

## Trung bình cộng đánh lừa

Một quỹ lãi 50% rồi lỗ 50% không hề hòa vốn:

```python
print(f"{(1 + 0.5) * (1 - 0.5) - 1:+.2%}")
```

```output
-25.00%
```

Trung bình cộng của hai lợi suất là 0, nhưng tài sản thay đổi -25%. Luôn phải ghép lợi suất.

## Quy đổi theo năm

Tăng trưởng qua `n` kỳ với `k` kỳ mỗi năm là `(1 + R)^(k / n) - 1`. Dữ liệu ngày dùng `k = 252` theo
quy ước (xấp xỉ số phiên giao dịch trong một năm; số chính xác khác nhau theo thị trường và theo
năm, nên hãy nêu rõ quy ước bạn dùng).

```python
total, days = 0.20, 126
print(f"{(1 + total) ** (252 / days) - 1:.2%}")
```

```output
44.00%
```

Quy đổi theo năm một khoảng ngắn là ngoại suy. Lãi 20% trong nửa năm không nói chắc điều gì về
nửa năm tiếp theo; hãy ghi kèm kỳ gốc bên cạnh con số theo năm.

## Dùng giá đã điều chỉnh

Cổ phiếu thưởng, chia tách cổ phiếu hay cổ tức tiền mặt làm giá niêm yết thay đổi mà phần tài sản
của người nắm giữ không đổi. Lợi suất tính trên giá chưa điều chỉnh quanh ngày giao dịch không
hưởng quyền sẽ cho một khoản lỗ giả. Backtest của VietQuant nhận sự kiện doanh nghiệp như một
khối khai báo riêng (xem `examples/lab/backtest_vn_hose.json`) để lợi suất, cổ tức và thuế chỉ
được tính một lần. Nguồn dữ liệu công khai cũng thường niêm yết giá cổ phiếu Việt Nam theo nghìn
đồng (`25.35` nghĩa là 25.350 đồng); hãy quy đổi trước khi áp dụng quy tắc bước giá hay phí.

## Thử ngay

In một ví dụ được sinh sẵn kèm lời giải từng bước:

```bash
vietquant training sample simple_return --seed 1 --lang vi
```

Sau đó làm bài tập: `vietquant learn exercise returns`, và nộp bài bằng
`vietquant learn submit returns 1 --answer "12,15%"`.
