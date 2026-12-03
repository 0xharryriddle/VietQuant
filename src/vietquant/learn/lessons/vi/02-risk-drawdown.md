---
id: risk_drawdown
title: Rủi ro và mức sụt giảm
summary: Độ biến động, mức sụt giảm tối đa, VaR và thiếu hụt kỳ vọng tính từ chuỗi lợi suất.
exercises: annualized_volatility, max_drawdown, drawdown_length, historical_var, historical_cvar
---
## Sau bài này bạn làm được gì

- Đo rủi ro theo ba cách: độ biến động, mức sụt giảm và tổn thất ở đuôi phân phối.
- Đọc một mức sụt giảm theo cả độ sâu và độ dài.
- Nói được mỗi thước đo che giấu điều gì.

## Độ biến động

Độ biến động là **độ lệch chuẩn mẫu** (chia cho `n - 1`) của lợi suất theo kỳ. Để quy đổi theo
năm, nhân với `√k`: `√252` cho dữ liệu ngày, `√12` cho dữ liệu tháng. Quy tắc căn bậc hai giả định
các kỳ độc lập với nhau; chiến lược có tính xu hướng hoặc hồi quy về trung bình sẽ làm quy tắc này
sai.

## Mức sụt giảm

Mức sụt giảm tại thời điểm `t` là phần giảm so với đỉnh cao nhất tính đến lúc đó:
`V_t / max(V_0..V_t) - 1`. **Mức sụt giảm tối đa** là mức sâu nhất. **Độ dài** của nó là thời gian
từ đỉnh đến đáy (toàn bộ thời gian nằm dưới đỉnh còn gồm cả quãng hồi phục, và có thể không bao giờ
kết thúc).

```python
import math
import random
import statistics

from vietquant.analytics import max_drawdown

rng = random.Random(7)
returns = [rng.gauss(0.0004, 0.012) for _ in range(756)]  # ba năm phiên ngày tổng hợp
equity = [1.0]
for r in returns:
    equity.append(equity[-1] * (1 + r))

depth, peak, trough, recovery = max_drawdown(equity)
print(f"độ biến động theo năm: {statistics.stdev(returns) * math.sqrt(252):.2%}")
print(f"sụt giảm tối đa: {depth:.2%}, đỉnh ở ngày {peak}, đáy ở ngày {trough}")
print("đã hồi phục:", "có, ngày %d" % recovery if recovery is not None else "chưa")
```

```output
độ biến động theo năm: 19.10%
sụt giảm tối đa: -25.39%, đỉnh ở ngày 436, đáy ở ngày 513
đã hồi phục: có, ngày 575
```

Mức sụt giảm tối đa phụ thuộc vào đúng một đường đi xấu nhất. Nó tăng theo độ dài mẫu, nên hai
chiến lược chỉ so sánh được trên cùng một khoảng thời gian.

## VaR và thiếu hụt kỳ vọng

**VaR** lịch sử mức 95% là mức lỗ bị vượt trong khoảng 5% số ngày. Với `T` quan sát, sắp xếp các
khoản lỗ và lấy giá trị nhỏ thứ `ceil(0,95 T)`. **Thiếu hụt kỳ vọng** (expected shortfall, CVaR) là
trung bình của các khoản lỗ vượt ngưỡng đó, nên cho thấy những ngày xấu tệ đến đâu.

```python
losses = sorted(-r for r in returns)  # các khoản lỗ tăng dần
t = len(losses)
k = math.ceil(0.95 * t)
var95 = losses[k - 1]
cvar95 = sum(losses[k - 1 :]) / len(losses[k - 1 :])
print(f"VaR 95%: {var95:.2%}   CVaR 95%: {cvar95:.2%}")
```

```output
VaR 95%: 2.06%   CVaR 95%: 2.52%
```

VaR không nói gì về các khoản lỗ vượt ngưỡng, và một giai đoạn lịch sử yên ắng cho VaR nhỏ ngay
trước khi thị trường đổi trạng thái. Hãy xem nó là một cách mô tả quá khứ, không phải hạn mức.

## Những cái bẫy

- Chiến lược biến động thấp vẫn có thể sụt giảm sâu (thua dần, hoặc một cú nhảy giá).
- Giá chốt ngày của cổ phiếu kém thanh khoản làm độ biến động bị đánh giá thấp; giá thoát thực tế
  còn xấu hơn.
- Chỉ so sánh các thước đo rủi ro trên cùng tần suất, cùng khoảng thời gian và cùng đồng tiền.

Làm bài tập: `vietquant learn exercise risk_drawdown`.
