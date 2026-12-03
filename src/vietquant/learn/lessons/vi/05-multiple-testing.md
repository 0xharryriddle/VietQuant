---
id: multiple_testing
title: Kiểm định nhiều lần và hệ số Sharpe giảm phát
summary: Vì sao kết quả tốt nhất trong nhiều backtest bị thiên lệch, và cách hiệu chỉnh theo số lần thử.
exercises: concept_multiple_testing, deflated_sharpe, min_backtest_length
---
## Sau bài này bạn làm được gì

- Giải thích vì sao backtest tốt nhất trong nhiều backtest không phải bằng chứng của kỹ năng.
- Tính xác suất Sharpe giảm phát và độ dài backtest tối thiểu.
- Giữ lại số lần thử để một kết quả được công bố một cách trung thực.

## Vấn đề

Thử 100 chiến lược không có kỹ năng gì, thế nào cũng có một chiến lược trông rất tốt. Mỗi tham số
bạn đã chỉnh, mỗi ý tưởng bạn đã bỏ đều là một lần thử. Kết quả được báo cáo mà không kèm số lần
thử thì không thể đánh giá.

Thí nghiệm dưới đây sinh 100 chiến lược chỉ gồm nhiễu (mỗi chiến lược một năm lợi suất ngày).

```python
import math
import random
import statistics

from vietquant.analytics import (
    deflated_sharpe_ratio,
    expected_max_sharpe,
    min_backtest_length,
    probabilistic_sharpe_ratio,
)

rng = random.Random(11)
trials = []
for _ in range(100):
    x = [rng.gauss(0, 0.01) for _ in range(252)]
    trials.append(statistics.mean(x) / statistics.stdev(x))  # Sharpe theo ngày

best = max(trials)
spread = statistics.variance(trials)
a = math.sqrt(252)
print(f"Sharpe theo năm tốt nhất trong 100 chiến lược nhiễu: {best * a:.2f}")
print(
    f"Giá trị tốt nhất kỳ vọng của 100 lần thử khi không có kỹ năng: {expected_max_sharpe(100, spread) * a:.2f}"
)
print(
    f"Sharpe xác suất (bỏ qua 100 lần thử): {probabilistic_sharpe_ratio(best, 0.0, 252, 0.0, 3.0):.3f}"
)
print(
    f"Sharpe giảm phát (tính cả 100 lần thử): {deflated_sharpe_ratio(best, 252, 0.0, 3.0, 100, spread):.3f}"
)
```

```output
Sharpe theo năm tốt nhất trong 100 chiến lược nhiễu: 2.64
Giá trị tốt nhất kỳ vọng của 100 lần thử khi không có kỹ năng: 2.29
Sharpe xác suất (bỏ qua 100 lần thử): 0.996
Sharpe giảm phát (tính cả 100 lần thử): 0.638
```

Phép kiểm tra ngây thơ tin 99,6% rằng chiến lược tốt nhất có kỹ năng. Hệ số Sharpe giảm phát
(Bailey và López de Prado, 2014) so nó với Sharpe tốt nhất bạn kỳ vọng từ 100 lần thử không có kỹ
năng, và xác suất tụt xa dưới 95%. Tất cả các chiến lược này đều chỉ là nhiễu.

## Backtest phải dài bao nhiêu?

```python
print(
    f"số năm dữ liệu để chiến lược nhiễu tốt nhất trong 100 lần thử vẫn dưới Sharpe 1,0: "
    f"{min_backtest_length(100, 1.0):.1f}"
)
```

```output
số năm dữ liệu để chiến lược nhiễu tốt nhất trong 100 lần thử vẫn dưới Sharpe 1,0: 6.4
```

Càng nhiều lần thử càng cần lịch sử dài để tách kỹ năng khỏi may rủi.

## Nguyên tắc làm việc

1. **Đếm số lần thử** từ ý tưởng đầu tiên, kể cả những lần bạn đã bỏ.
2. **Báo cáo Sharpe giảm phát** (và xác suất quá khớp backtest, PBO, tính bằng kiểm định chéo đối
   xứng tổ hợp) bên cạnh con số chính.
3. **Giữ một lockbox**: dữ liệu chưa ai nhìn, chỉ mở một lần với cấu hình đã đóng băng.
4. **Ưu tiên ít giả thuyết có cơ sở** hơn là một lưới tham số.

`vietquant study` ghi mọi lần thử vào một cơ sở dữ liệu và báo cáo Sharpe giảm phát, PBO và trạng
thái lockbox (`vietquant study report`).

Làm bài tập: `vietquant learn exercise multiple_testing`.
