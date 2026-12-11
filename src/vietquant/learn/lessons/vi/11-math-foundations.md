---
id: math_foundations
title: Nền tảng toán cho nghiên cứu định lượng
summary: Trung bình và sai số của nó, chọn cỡ mẫu Monte Carlo, ma trận hiệp phương sai và Cholesky, bình phương tối thiểu, và phương pháp Newton cho bài toán Kelly.
exercises: mc_standard_error, parametric_var_vnd, cholesky_entry, pca_first_share, kelly_leverage, kelly_discrete
---
## Sau bài này bạn làm được gì

- Nói được sai số của một trung bình giảm thế nào theo cỡ mẫu, và dùng nó để chọn số đường Monte Carlo.
- Biến ma trận hiệp phương sai thành các mẫu ngẫu nhiên tương quan (Cholesky) và đọc các thành phần chính của nó.
- Khớp một đường thẳng bằng bình phương tối thiểu và thấy hệ số góc chính là `Cov(x, y) / Var(x)`.
- Coi việc định cỡ theo Kelly là một bài toán tối ưu và giải nó bằng phương pháp Newton.

## Bài này nằm ở đâu

Đây là Giai đoạn 0 của lộ trình trong ghi chú nghiên cứu của VietQuant: xác suất, đại số tuyến
tính, tối ưu hóa và số học tính toán. Mã nằm trong `vietquant.numerics` (`cholesky`, `eigh`,
`lstsq`, `newton`, `normal_ppf`), viết bằng Python thuần cho các bài toán cỡ hiệu chỉnh mô hình,
không dành cho dữ liệu khối lượng lớn.

## Trung bình có sai số

Với `n` lần rút độc lập có độ lệch chuẩn `s`, trung bình mẫu có sai số chuẩn `s / sqrt(n)` (luật
số lớn và định lý giới hạn trung tâm). Muốn giảm sai số một nửa cần gấp bốn lần số mẫu, nên giá
Monte Carlo hội tụ chậm và nên mới có các kỹ thuật giảm phương sai.

```python
import math
import random
import statistics

rng = random.Random(8)
print("n      trung bình  sai số chuẩn")
for n in (100, 400, 1600, 6400):
    draws = [rng.gauss(0.0, 2.0) for _ in range(n)]
    print(f"{n:<6} {statistics.fmean(draws):+.4f}     {2.0 / math.sqrt(n):.4f}")
```

```output
n      trung bình  sai số chuẩn
100    +0.3794     0.2000
400    -0.0814     0.1000
1600   +0.0220     0.0500
6400   -0.0032     0.0250
```

Cùng ý tưởng đó biến độ biến động thành một phân vị thua lỗ. VaR chuẩn trong `h` ngày là
`z * sigma * sqrt(h) * giá trị`, với `z` là phân vị chuẩn của mức tin cậy:

```python
from vietquant.numerics.special import normal_ppf

z = normal_ppf(0.95)
value, sigma, days = 1_000_000_000, 0.02, 5
print(f"z = {z:.4f}; VaR 95% trong 5 ngày = {z * sigma * math.sqrt(days) * value:,.0f} đồng")
```

```output
z = 1.6449; VaR 95% trong 5 ngày = 73,560,090 đồng
```

## Ma trận hiệp phương sai

Ma trận hiệp phương sai `S` đối xứng và nửa xác định dương. **Thừa số Cholesky** `L` của nó
(tam giác dưới, `L * L^T = S`) biến các số chuẩn tắc độc lập `z` thành các mẫu tương quan `L z`;
các **trị riêng** là phương sai dọc theo các thành phần chính.

```python
from vietquant.numerics import cholesky, eigh

cov = [[0.04, 0.018], [0.018, 0.0625]]
low = cholesky(cov)
print([[round(x, 4) for x in row] for row in low])

rng = random.Random(1)
xs, ys = [], []
for _ in range(20000):
    z1, z2 = rng.gauss(0, 1), rng.gauss(0, 1)
    xs.append(low[0][0] * z1)
    ys.append(low[1][0] * z1 + low[1][1] * z2)
print(f"tương quan mục tiêu {0.018 / (0.2 * 0.25):.3f}, mẫu {statistics.correlation(xs, ys):.3f}")

values, _ = eigh(cov)
print(f"thành phần chính thứ nhất chiếm {max(values) / sum(values):.1%}")
```

```output
[[0.2, 0.0], [0.09, 0.2332]]
tương quan mục tiêu 0.360, mẫu 0.361
thành phần chính thứ nhất chiếm 70.7%
```

Thành phần thứ nhất chiếm phần lớn phương sai khi các tài sản tương quan mạnh hoặc một tài sản
biến động mạnh hơn hẳn. Ước lượng `S` từ mẫu ngắn rất nhiễu, vì vậy bài về danh mục nói đến các
ước lượng co (shrinkage).

## Bình phương tối thiểu

Hồi quy `y` theo `x` có hệ số chặn là giải `min ||y - a - b x||^2`. Hệ số góc là
`Cov(x, y) / Var(x)`; khi `y` là một cổ phiếu và `x` là chỉ số tham chiếu, đó chính là beta của
cổ phiếu.

```python
from vietquant.numerics import lstsq

x = [0.01, -0.02, 0.015, 0.03, -0.01, 0.005]
y = [0.012, -0.025, 0.02, 0.041, -0.008, 0.002]
a, b = lstsq([[1.0, xi] for xi in x], y)
slope = statistics.covariance(x, y) / statistics.variance(x)
print(f"hệ số chặn {a:+.5f}, hệ số góc {b:.4f}, cov/var {slope:.4f}")
```

```output
hệ số chặn +0.00066, hệ số góc 1.2688, cov/var 1.2688
```

## Tối ưu hóa: Kelly và Newton

Làm vốn tăng trưởng qua nhiều lần đặt cược nghĩa là cực đại hóa tăng trưởng log kỳ vọng `g(f)`
của tỷ lệ `f` bạn đặt. Với một lệnh thắng `b` trên mỗi đơn vị với xác suất `p`,
`g(f) = p ln(1 + b f) + (1 - p) ln(1 - f)`, và điểm tối ưu là `f* = p - (1 - p) / b`. Với lợi suất
liên tục nó là `mu / sigma^2`. Phương pháp Newton tìm nghiệm của `g'(f)` từ đạo hàm và đạo hàm
bậc hai, và nó rơi đúng vào công thức đóng:

```python
import math

from vietquant.numerics import newton
from vietquant.fund.sizing import kelly_fraction

p, odds = 0.55, 1.0


def dg(f):
    return p * odds / (1 + f * odds) - (1 - p) / (1 - f)


def d2g(f):
    return -p * odds**2 / (1 + f * odds) ** 2 - (1 - p) / (1 - f) ** 2


def growth(f):
    return p * math.log(1 + f * odds) + (1 - p) * math.log(1 - f)


f_star = newton(dg, d2g, 0.05)
print(f"Newton {f_star:.4f}, công thức đóng {p - (1 - p) / odds:.4f}")
for k in (0.5, 1.0, 2.0, 3.0):
    print(f"{k:.1f} x Kelly: tăng trưởng mỗi lệnh {growth(k * f_star):+.5f}")
print(f"nửa Kelly với mu 8%, sigma 20%: đòn bẩy {kelly_fraction(0.08, 0.20, fraction=0.5):.4f}")
```

```output
Newton 0.1000, công thức đóng 0.1000
0.5 x Kelly: tăng trưởng mỗi lệnh +0.00375
1.0 x Kelly: tăng trưởng mỗi lệnh +0.00501
2.0 x Kelly: tăng trưởng mỗi lệnh -0.00014
3.0 x Kelly: tăng trưởng mỗi lệnh -0.01620
nửa Kelly với mu 8%, sigma 20%: đòn bẩy 1.0000
```

Đặt gấp đôi tỷ lệ Kelly đã gần như không còn lãi, và gấp ba thì lỗ. Vì `p`, `mu` và `sigma` đều
là ước lượng, người làm nghề chỉ đặt một phần của nó.

## Những cái bẫy

- Trung bình của các mẫu phụ thuộc nhau (một chuỗi thời gian) có sai số lớn hơn `s / sqrt(n)`.
- Ma trận hiệp phương sai mẫu từ ít quan sát hơn số tài sản là suy biến, và `cholesky` báo
  `LinAlgError` với ma trận không xác định dương thay vì trả về kết quả vô nghĩa.
- Một bước Newton có thể ra khỏi miền hàm số xác định (`f >= 1` ở trên); hãy cho nó một khoảng
  chặn (`newton(..., bracket=(lo, hi))`) khi điều đó có thể xảy ra.

## Tài liệu đọc thêm

Các trang mô tả nội dung, như đã đọc cho ghi chú nghiên cứu (công thức ở đây là định nghĩa chuẩn,
không trích nguyên văn từ các trang đó):

- Blitzstein và Hwang, *Introduction to Probability*: https://www.routledge.com/Introduction-to-Probability-Second-Edition/Blitzstein-Hwang/p/book/9781138369917
- Strang, MIT OCW 18.06 Linear Algebra: https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/
- Boyd và Vandenberghe, *Convex Optimization* (đọc miễn phí): https://web.stanford.edu/~boyd/cvxbook/
- Glasserman, *Monte Carlo Methods in Financial Engineering*: https://link.springer.com/book/10.1007/978-0-387-21617-1

Làm bài tập: `vietquant learn exercise math_foundations`.
