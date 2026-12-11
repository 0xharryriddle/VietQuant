---
id: stochastic_calculus
title: Giải tích ngẫu nhiên: chuyển động Brown, Itô và GBM
summary: Chuyển động Brown và biến phân bậc hai của nó, số hạng hiệu chỉnh Itô trong chuyển động Brown hình học, trung bình so với trung vị, và vì sao độ trôi khó ước lượng.
exercises: gbm_fit_drift, gbm_prob_above, gbm_interval_upper, bs_call_price
---
## Sau bài này bạn làm được gì

- Nói được chuyển động Brown là gì và kiểm tra biến phân bậc hai của nó bằng mô phỏng.
- Dùng bổ đề Itô để giải chuyển động Brown hình học (GBM) và giải thích vì sao trung bình khác trung vị.
- Tính xác suất hoặc khoảng giá GBM tại một ngày trong tương lai.
- Thấy vì sao độ biến động dễ ước lượng còn độ trôi thì không, và định giá phi rủi ro né độ trôi như thế nào.

## Bài này nằm ở đâu

Đây là Giai đoạn 2 của lộ trình. Phần thư viện là `vietquant.synth` (`gbm_paths`, `fit_gbm`),
`vietquant.derivatives` (`bs_price` và các bộ định giá Monte Carlo) và `vietquant.numerics.special`
(`normal_cdf`, `normal_ppf`). Bài 9 nói về quyền chọn cơ bản; bài này cung cấp phần toán bên dưới.

## Chuyển động Brown

Chuyển động Brown `W` bắt đầu từ 0, có số gia độc lập, và `W_t - W_s` là phân phối chuẩn với
trung bình 0 và phương sai `t - s`. Đường đi của nó liên tục nhưng gồ ghề đến mức tổng bình
phương các số gia trên `[0, T]` không triệt tiêu khi bước nhỏ dần: nó hội tụ về `T` (**biến phân
bậc hai**). Theo ký hiệu vi phân, `dW^2 = dt`, và đó là nguồn gốc số hạng thêm của bổ đề Itô.

## Chuyển động Brown hình học

`dS = mu S dt + sigma S dW` là mô hình chuẩn của một giá. Áp dụng bổ đề Itô cho `ln S` được
`d ln S = (mu - sigma^2 / 2) dt + sigma dW`, nên `ln S_T` là phân phối chuẩn với trung bình
`ln S_0 + (mu - sigma^2 / 2) T` và độ lệch chuẩn `sigma sqrt(T)`. Hệ quả:

- trung bình là `S_0 e^(mu T)` nhưng **trung vị** là `S_0 e^((mu - sigma^2 / 2) T)`, thấp hơn;
- `P(S_T > K) = Phi(z)` với `z = [ln(S_0 / K) + (mu - sigma^2 / 2) T] / (sigma sqrt(T))`;
- khoảng giữa 95% là `exp(ln S_0 + (mu - sigma^2 / 2) T +- 1,96 sigma sqrt(T))`.

```python
import math
import random
import statistics

from vietquant.synth.calibrate import fit_gbm
from vietquant.synth.models import gbm_paths

rng = random.Random(5)
steps, horizon = 10_000, 1.0
dt = horizon / steps
dw = [rng.gauss(0.0, math.sqrt(dt)) for _ in range(steps)]
print(f"W_T = {sum(dw):+.4f}; biến phân bậc hai = {sum(d * d for d in dw):.4f} (T = {horizon})")

s0, mu, sigma = 100.0, 0.08, 0.20
paths = gbm_paths(s0, mu, sigma, 1 / 252, 252, 4000, random.Random(2))
end = [p[-1] for p in paths]
print(f"trung bình {statistics.fmean(end):7.2f}  công thức {s0 * math.exp(mu):7.2f}")
print(
    f"trung vị   {statistics.median(end):7.2f}  công thức {s0 * math.exp(mu - sigma**2 / 2):7.2f}"
)
```

```output
W_T = -1.0969; biến phân bậc hai = 0.9934 (T = 1.0)
trung bình  108.38  công thức  108.33
trung vị    105.93  công thức  106.18
```

## Độ trôi khó ước lượng

Trên một cửa sổ `Y` năm, sai số chuẩn của độ trôi ước lượng khoảng `sigma / sqrt(Y)`, bất kể tần
suất lấy mẫu: với `sigma = 20%` và mười năm, nó vào khoảng 6 điểm phần trăm, lớn bằng nhiều mức
lợi suất kỳ vọng. Trái lại, độ biến động chính xác dần khi có thêm quan sát trong cùng cửa sổ.

```python
one = gbm_paths(s0, mu, sigma, 1 / 252, 2520, 1, random.Random(6))[0]
fit = fit_gbm(one, 1 / 252)
print(f"mười năm: sigma {fit.sigma:.3f} (thật {sigma}), mu {fit.mu:.3f} (thật {mu})")
print(f"sai số chuẩn của mu khoảng {sigma / math.sqrt(10):.3f}")
```

```output
mười năm: sigma 0.200 (thật 0.2), mu 0.160 (thật 0.08)
sai số chuẩn của mu khoảng 0.063
```

## Định giá phi rủi ro

Giá quyền chọn không phụ thuộc `mu`. Phòng ngừa rủi ro loại bỏ độ trôi, và giá là kỳ vọng chiết
khấu của khoản chi trả khi tài sản tăng theo lãi suất phi rủi ro `r` (đổi độ đo, Girsanov). Vì
vậy trung bình Monte Carlo của các khoản chi trả đã chiết khấu khớp với công thức Black-Scholes
trong phạm vi sai số chuẩn của nó:

```python
from vietquant.derivatives.pricing import bs_price

r, k = 0.03, 100.0
rn = gbm_paths(s0, r, sigma, 1 / 252, 252, 4000, random.Random(4))
pay = [math.exp(-r) * max(p[-1] - k, 0.0) for p in rn]
se = statistics.stdev(pay) / math.sqrt(len(pay))
print(
    f"Monte Carlo {statistics.fmean(pay):.2f} +- {se:.2f}; Black-Scholes {bs_price(s0, k, 1.0, r, sigma):.2f}"
)
```

```output
Monte Carlo 9.45 +- 0.23; Black-Scholes 9.41
```

## Những cái bẫy

- Dùng `mu` thay cho `mu - sigma^2 / 2` làm độ trôi của log giá sẽ phóng đại mức tăng điển hình
  `sigma^2 / 2` mỗi năm.
- GBM có độ biến động không đổi và không có bước nhảy; lợi suất thật có đuôi dày và tụ biến động
  (bài 12). `vietquant.derivatives` có các mô hình biến động ngẫu nhiên và bước nhảy cho việc đó.
- Một xác suất thực tế như trong bài tập dùng độ trôi thực tế mà bạn không biết; còn một mức giá
  dùng độ trôi phi rủi ro mà bạn biết.

## Tài liệu đọc thêm

Các trang mô tả nội dung, như đã đọc cho ghi chú nghiên cứu:

- Shreve, *Stochastic Calculus for Finance I*: https://link.springer.com/book/10.1007/978-0-387-22527-2
- Joshi, *The Concepts and Practice of Mathematical Finance*: https://www.cambridge.org/gb/universitypress/subjects/mathematics/mathematical-finance/concepts-and-practice-mathematical-finance-2nd-edition
- Wilmott, *Paul Wilmott Introduces Quantitative Finance*: https://www.wiley.com/en-us/Paul+Wilmott+Introduces+Quantitative+Finance%2C+2nd+Edition-p-9780470319581
- Glasserman, *Monte Carlo Methods in Financial Engineering*: https://link.springer.com/book/10.1007/978-0-387-21617-1

Làm bài tập: `vietquant learn exercise stochastic_calculus`.
