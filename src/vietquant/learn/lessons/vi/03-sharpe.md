---
id: sharpe
title: Hệ số Sharpe và những cái bẫy
summary: Tính hệ số Sharpe, đặt sai số cho nó và biết khi nào nó gây hiểu lầm.
exercises: sharpe_ratio, sortino_ratio, calmar_ratio
---
## Sau bài này bạn làm được gì

- Tính hệ số Sharpe theo năm và các hệ số cùng họ là Sortino và Calmar.
- Nói được cần bao nhiêu dữ liệu thì hệ số Sharpe mới có ý nghĩa.
- Liệt kê các cách nó bị thổi phồng hoặc đọc sai.

## Định nghĩa

Với lợi suất theo kỳ `r`, lãi suất phi rủi ro mỗi kỳ `r_f` và `k` kỳ mỗi năm:

`Sharpe = mean(r - r_f) / stdev(r - r_f) × √k` (độ lệch chuẩn mẫu). Lãi suất năm `R_f` thành
`r_f = R_f / k` mỗi kỳ; các bài tập dùng `R_f / 12` với lợi suất tháng.

- **Sortino** thay độ lệch chuẩn bằng độ lệch xuống `√(Σ min(r, 0)² / n)`, nên chỉ các khoản lỗ
  được tính là rủi ro.
- **Calmar** là lợi suất quy đổi theo năm (CAGR) chia cho trị tuyệt đối của mức sụt giảm tối đa
  trên đường giá trị ghép lãi bắt đầu từ 1, nên khoản lỗ ở kỳ đầu tiên cũng được tính.

## Hệ số Sharpe là một ước lượng

```python
import math
import random
import statistics

from vietquant.analytics import min_track_record_length, probabilistic_sharpe_ratio

rng = random.Random(7)
returns = [rng.gauss(0.0004, 0.012) for _ in range(756)]
n = len(returns)
mu, sd = statistics.mean(returns), statistics.stdev(returns)
sr = mu / sd  # theo ngày
skew = sum(((r - mu) / sd) ** 3 for r in returns) / n
kurt = sum(((r - mu) / sd) ** 4 for r in returns) / n

print(f"Sharpe ngày {sr:.4f}, theo năm {sr * math.sqrt(252):.2f}")
print(f"xác suất Sharpe thật lớn hơn 0: {probabilistic_sharpe_ratio(sr, 0.0, n, skew, kurt):.2f}")
print("số ngày cần để đạt độ tin cậy 95%:", min_track_record_length(sr, 0.0, skew, kurt))
```

```output
Sharpe ngày 0.0615, theo năm 0.98
xác suất Sharpe thật lớn hơn 0: 0.95
số ngày cần để đạt độ tin cậy 95%: 725
```

Hệ số Sharpe theo năm gần 1 trên ba năm dữ liệu nằm đúng sát ngưỡng 95%: ước lượng này cần khoảng
725 ngày mới vượt qua. Cùng hệ số đó trên một năm dữ liệu thì còn xa mới tới. Hệ số Sharpe xác
suất (Bailey và López de Prado, 2012) dùng độ dài mẫu, độ lệch và độ nhọn để biến ước lượng thành
xác suất rằng Sharpe thật lớn hơn một mốc so sánh, ở đây là 0.

## Những cái bẫy

1. **Mẫu ngắn.** Với lợi suất độc lập, sai số chuẩn của Sharpe theo năm `SR` xấp xỉ
   `√((1 + SR²/(2k)) / số năm)` với `k` kỳ mỗi năm (Lo, 2002): khoảng `√(1 / số năm)`, nên ba năm
   dữ liệu vẫn để lại sai số gần 0,6.
2. **Độ lệch và đuôi dày.** Bán bảo hiểm (nhiều khoản lãi nhỏ, hiếm khi lỗ lớn) cho Sharpe cao cho
   đến khi cái đuôi xuất hiện.
3. **Tự tương quan.** Giá được làm mượt hoặc cũ (cổ phiếu kém thanh khoản, tài sản định giá theo
   thẩm định) làm Sharpe cao giả và khiến việc nhân `√k` sai.
4. **Đòn bẩy ẩn trong tỷ số.** Sharpe không đổi theo đòn bẩy; mức sụt giảm thì có.
5. **Chọn lọc.** Kết quả tốt nhất trong nhiều lần thử có Sharpe cao do may mắn: nội dung bài số 5.
6. **Lãi suất phi rủi ro và đồng tiền.** Dùng lãi suất cùng đồng tiền với lợi suất và nói rõ đó là
   lãi suất nào.

Làm bài tập: `vietquant learn exercise sharpe`.
