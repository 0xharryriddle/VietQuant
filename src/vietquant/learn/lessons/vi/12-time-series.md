---
id: time_series
title: Chuỗi thời gian: lợi suất, tự tương quan, ARMA và GARCH
summary: Vì sao lợi suất trông như nhiễu còn độ lớn của nó thì tụ lại, cách đọc hàm tự tương quan, họ ARMA, tính dừng, và dự báo độ biến động bằng GARCH(1,1).
exercises: sample_acf_lag, arma11_acf, garch_next_vol, garch_half_life
---
## Sau bài này bạn làm được gì

- Tính và đọc hàm tự tương quan mẫu (ACF), và nói được dải quanh số 0 có nghĩa gì.
- Viết một mô hình ARMA(1,1), biết khi nào nó dừng, và tính ACF lý thuyết của nó.
- Phân biệt mức giá (nghiệm đơn vị) với chuỗi lợi suất bằng kiểm định nghiệm đơn vị.
- Khớp GARCH(1,1), đọc độ bền và chu kỳ bán rã của nó, và chạy đệ quy dự báo phương sai.

## Bài này nằm ở đâu

Đây là Giai đoạn 1 của lộ trình. Phần thư viện là `vietquant.stats`: `acf`, `ljung_box`,
`adf_test`, `fit_arima`, `arma_acf`, và `fit_garch` / `GarchModel` trong `stats.volatility`.
Tài liệu đọc cho giai đoạn này là Hamilton, *Time Series Analysis*; Tsay, *Analysis of Financial
Time Series*; và Brockwell với Davis (liên kết ở cuối bài).

## Lợi suất gần như không dự đoán được, độ lớn của nó thì có

Lợi suất ngày có ACF gần bằng 0 (khó đoán hướng đi), nhưng ACF của lợi suất tuyệt đối dương và
giảm chậm (**độ biến động tụ lại**). GARCH(1,1) nắm được điều đó:
`var_t = omega + alpha * e_(t-1)^2 + beta * var_(t-1)`, với `alpha + beta < 1` để có phương sai
dài hạn hữu hạn `omega / (1 - alpha - beta)`. Khối mã mô phỏng một chuỗi như vậy rồi khớp ngược
lại. Dải "không tự tương quan" với 1.000 điểm khoảng cộng trừ 0,06.

```python
import math
import random

from vietquant.stats import acf, fit_garch


def garch_returns(n, omega, alpha, beta, seed):
    rng = random.Random(seed)
    var = omega / (1 - alpha - beta)
    out = []
    for _ in range(n):
        r = math.sqrt(var) * rng.gauss(0, 1)
        out.append(r)
        var = omega + alpha * r * r + beta * var
    return out


r = garch_returns(1000, 2e-6, 0.10, 0.85, 4)
print("acf của lợi suất      :", [round(v, 3) for v in acf(r, 3)[1:]])
print("acf của |lợi suất|    :", [round(v, 3) for v in acf([abs(v) for v in r], 3)[1:]])
fit = fit_garch(r)
print(f"alpha {fit.alpha:.3f} beta {fit.beta:.3f} độ bền {fit.persistence:.3f}")
print(
    f"chu kỳ bán rã {fit.half_life:.1f} nến; biến động dài hạn {fit.unconditional_vol:.4%} mỗi nến"
)
```

```output
acf của lợi suất      : [-0.002, 0.009, 0.037]
acf của |lợi suất|    : [0.207, 0.142, 0.206]
alpha 0.089 beta 0.876 độ bền 0.965
chu kỳ bán rã 19.2 nến; biến động dài hạn 0.6360% mỗi nến
```

Giá trị thật là `alpha = 0,10`, `beta = 0,85`. Chu kỳ bán rã là số nến để một cú sốc phương sai
mất một nửa độ lệch so với mức dài hạn: `ln 0,5 / ln(alpha + beta)`.
`GarchModel.forecast(h, last_returns=...)` chạy đệ quy tiến lên và trả về độ biến động mỗi nến
cho `h` nến kế tiếp; nó bắt đầu từ phương sai dài hạn và chỉ dùng các lợi suất bạn truyền vào,
nên không nhìn trước tương lai.

Jeff Yan, người từng điều hành một công ty tạo lập thị trường tiền mã hóa, đưa ra một cách hiểu
cho hiện tượng tụ biến động: "the fundamental reason for volatility autocorrelation is information
propagation" (lý do căn bản của tự tương quan độ biến động là thông tin lan truyền;
https://threadreaderapp.com/thread/1636350311974715393.html, ngày 16/3/2023). Một cú sốc không
được hấp thụ ngay; nó diễn ra dần qua các nến kế tiếp.

## ARMA và tính dừng

Mô hình ARMA(`p`, `q`) là `x_t = phi_1 x_(t-1) + ... + e_t + theta_1 e_(t-1) + ...`. Nó dừng khi
các nghiệm của đa thức AR nằm ngoài vòng tròn đơn vị; với AR(1) đó là `|phi| < 1`, và ACF của nó
là `phi^k`. ARMA(1,1) có `rho_1 = (1 + phi theta)(phi + theta) / (1 + 2 phi theta + theta^2)` và
sau đó `rho_k = phi rho_(k-1)`. Một **mức giá** thường là quá trình có nghiệm đơn vị; lợi suất của
nó thì dừng:

```python
from vietquant.stats import adf_test, arma_acf, fit_arima, simulate_arima

x = simulate_arima(1500, ar=[0.6], seed=3)
print("mẫu       ", [round(v, 3) for v in acf(x, 4)[1:]])
print("lý thuyết ", [round(v, 3) for v in arma_acf([0.6], [], 4)[1:]])
print("phi khớp được", round(fit_arima(x, (1, 0, 0)).ar[0], 3))

walk = simulate_arima(500, d=1, seed=5)
steps = [b - a for a, b in zip(walk, walk[1:])]
print(f"p-value ADF, mức giá {adf_test(walk).pvalue:.2f}; biến thiên {adf_test(steps).pvalue:.4f}")
```

```output
mẫu        [0.603, 0.373, 0.202, 0.095]
lý thuyết  [0.6, 0.36, 0.216, 0.13]
phi khớp được 0.603
p-value ADF, mức giá 0.82; biến thiên 0.0000
```

p-value ADF cao nghĩa là không bác bỏ được nghiệm đơn vị, nên hãy hồi quy và dự báo trên lợi
suất, không phải trên giá.

## Những cái bẫy

- `acf` và `fit_garch` dùng toàn bộ mẫu: chúng chẩn đoán, không để giao dịch. Mọi thứ bạn giao
  dịch theo phải được tính từ dữ liệu đến thời điểm ra quyết định (`GarchModel.filter` là nhân
  quả).
- Tham số GARCH trôi theo thời gian; hãy khớp lại trên cửa sổ trượt và kiểm tra `alpha + beta`
  vẫn dưới 1.
- Dự báo GARCH là một độ biến động, không phải một hướng đi.

## Tài liệu đọc thêm

- Hamilton, *Time Series Analysis* (Princeton): https://press.princeton.edu/books/hardcover/9780691042893/time-series-analysis
- Tsay, *Analysis of Financial Time Series*, ấn bản 3: https://www.wiley.com/en-us/Analysis+of+Financial+Time+Series%2C+3rd+Edition-p-9780470414354
- Brockwell và Davis, *Introduction to Time Series and Forecasting*: https://link.springer.com/book/10.1007/978-3-319-29854-2
- Đề cương MIT 18.S096 (chuỗi thời gian, mô hình hóa độ biến động): https://ocw.mit.edu/courses/18-s096-topics-in-mathematics-with-applications-in-finance-fall-2013/pages/syllabus/

Làm bài tập: `vietquant learn exercise time_series`.
