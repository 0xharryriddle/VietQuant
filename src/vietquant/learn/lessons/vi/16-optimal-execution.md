---
id: optimal_execution
title: Thực thi và tác động thị trường: luật căn bậc hai và Almgren-Chriss
summary: Một lệnh lớn làm giá dịch chuyển ra sao, luật căn bậc hai, và sự đánh đổi của Almgren-Chriss giữa chi phí tác động và rủi ro khi chờ.
exercises: sqrt_impact_cost, almgren_chriss_first
---
## Sau bài này bạn làm được gì

- Ước lượng tác động của một lệnh lớn bằng luật căn bậc hai và hiệu chỉnh hằng số của nó.
- Phát biểu bài toán Almgren-Chriss và thấy ngại rủi ro dồn lịch giao dịch về phía đầu ra sao.
- Đọc một kế hoạch thực thi theo số cổ phiếu mỗi khoảng.

## Bài này nằm ở đâu

Đây là phần thực thi của Giai đoạn 4. Phần thư viện là `vietquant.optimal.impact` (`sqrt_impact`,
`fit_square_root_impact`, các mô hình lan truyền), `vietquant.optimal.execution`
(`almgren_chriss`, Obizhaeva-Wang và các mô hình khác) và `vietquant.backtest.algos` (`Twap`,
`Vwap`, `Pov`). Tài liệu đọc: Gueant, *The Financial Mathematics of Market Liquidity*, phần thực
thi của sách "inspired from the Almgren-Chriss approach" (lấy cảm hứng từ cách tiếp cận
Almgren-Chriss; https://www.routledge.com/The-Financial-Mathematics-of-Market-Liquidity-From-Optimal-Execution-to-Market-Making/Gueant/p/book/9781498725477);
Bouchaud, Bonart, Donier và Gould, mà lời giới thiệu gọi "the square root law of market impact as
its climax" (luật căn bậc hai của tác động thị trường là đỉnh điểm của sách;
https://www.cambridge.org/9781107156050).

## Luật căn bậc hai

Một lệnh lớn `Q` cổ phiếu trong mã có khối lượng ngày `V` và độ biến động ngày `sigma` làm giá
dịch chuyển trung bình khoảng `Y * sigma * sqrt(Q / V)`, với `Y` là hằng số cỡ một mà bạn hiệu
chỉnh. Tác động tăng theo căn bậc hai của cỡ lệnh, nên gấp đôi lệnh làm mỗi cổ phiếu đắt thêm
khoảng 41%, không phải gấp đôi. Việc khớp là hồi quy `ln(tác động / sigma)` theo `ln(Q / V)`.

```python
import math
import random

from vietquant.optimal import fit_square_root_impact, sqrt_impact

print(f"{sqrt_impact(100_000, 2_000_000, 0.02) * 1e4:.1f} bps")

rng = random.Random(8)
sizes = [rng.randrange(1, 40) * 10_000 for _ in range(60)]
vols = [2_000_000] * 60
sig = [0.02] * 60
imp = [0.9 * 0.02 * math.sqrt(q / 2_000_000) * math.exp(rng.gauss(0, 0.3)) for q in sizes]
fit = fit_square_root_impact(sizes, vols, sig, imp)
print(f"Y {fit.y:.2f} (thật 0.9), delta {fit.delta:.2f} (thật 0.5), R2 {fit.r_squared:.2f}")
```

```output
44.7 bps
Y 1.06 (thật 0.9), delta 0.54 (thật 0.5), R2 0.69
```

Dữ liệu ở đây là tổng hợp với đáp án đã biết và nhiễu log chuẩn; dữ liệu tác động thật nhiễu hơn
và phụ thuộc vào cách lệnh được thực thi. Tác động ước lượng từ chính các lệnh của bạn mới là cái
đáng tin, và cũng là lý do mô phỏng lịch sử không cho bạn biết tác động của chính mình (xem bài
về A/B).

## Almgren-Chriss

Thanh lý `X` cổ phiếu trên `[0, T]` trong `N` khoảng: giao dịch nhanh tốn chi phí tác động (tác
động tạm thời `eta` trên mỗi đơn vị tốc độ giao dịch) và giao dịch chậm khiến bạn chịu rủi ro
giá (`sigma`). Almgren và Chriss cực tiểu hóa `E[chi phí] + lambda * Var[chi phí]`; vị thế tối ưu
là `x(t) = X sinh(kappa (T - t)) / sinh(kappa T)` với `kappa` xấp xỉ `sqrt(lambda sigma^2 / eta)`.
Trên lưới các khoảng dài `tau = T / N`, `almgren_chriss` và các bài tập dùng hệ thức rời rạc chính
xác `cosh(kappa tau) = 1 + lambda sigma^2 tau^2 / (2 eta_tilde)`, với
`eta_tilde = eta - gamma tau / 2` và `gamma` là tác động vĩnh viễn; căn bậc hai là giới hạn của nó
khi `tau` nhỏ. Với `lambda = 0` kế hoạch là TWAP (các phần bằng nhau); người ngại rủi ro dồn về
phía đầu.

```python
from vietquant.optimal import almgren_chriss

for lam in (0.0, 2e-6, 2e-5):
    sol = almgren_chriss(100_000, 5, 1.0, 0.8, 2.5e-5, 0.0, lam)
    print(f"lambda {lam:g}: các lệnh {[round(x) for x in sol.trades]}")
    print(
        f"   chi phí kỳ vọng {sol.expected_cost:,.0f}, độ lệch chuẩn {math.sqrt(sol.variance):,.0f}"
    )
```

```output
lambda 0: các lệnh [20000, 20000, 20000, 20000, 20000]
   chi phí kỳ vọng 250,000, độ lệch chuẩn 39,192
lambda 2e-06: các lệnh [20245, 20081, 19959, 19878, 19837]
   chi phí kỳ vọng 250,014, độ lệch chuẩn 39,016
lambda 2e-05: các lệnh [22352, 20762, 19597, 18833, 18455]
   chi phí kỳ vọng 251,253, độ lệch chuẩn 37,517
```

Tăng mức ngại rủi ro đánh đổi chi phí kỳ vọng cao hơn một chút lấy độ phân tán kết quả thấp hơn.
Ở Việt Nam kế hoạch còn phải được làm tròn theo lô 100 cổ phiếu và theo biên độ giá, việc mà
`optimal.round_schedule_vn` thực hiện.

## Những cái bẫy

- Mô hình giả định `sigma` đã biết, tác động tạm thời tuyến tính và không có quan điểm về giá.
  Nó là đường cơ sở, không phải dự báo các lệnh khớp của bạn.
- Tác động căn bậc hai là trung bình trên nhiều lệnh lớn; một lệnh riêng lẻ có thể lệch xa.
- Đơn vị: `eta` là giá trên mỗi cổ phiếu trên (cổ phiếu trên đơn vị thời gian); giữ thời gian cùng
  đơn vị với `sigma`.

Làm bài tập: `vietquant learn exercise optimal_execution`.
