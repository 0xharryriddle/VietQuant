---
id: options_basics
title: Quyền chọn cơ bản
summary: Quyền chọn mua và bán, Black-Scholes, ngang giá mua bán, delta, độ biến động hàm ý và hợp đồng tương lai VN30.
exercises: bs_call_price, bs_put_price, bs_delta, put_call_parity, implied_volatility, vn30f_net_pnl
---
## Sau bài này bạn làm được gì

- Định giá một quyền chọn kiểu châu Âu bằng Black-Scholes và kiểm tra ngang giá mua bán.
- Đọc delta, và suy ra độ biến động hàm ý từ một mức giá.
- Tính kết quả ròng của một giao dịch hợp đồng tương lai VN30.

## Mô hình và đường thanh toán

Quyền chọn **mua** (call) trả `max(S - K, 0)` khi đáo hạn, quyền chọn **bán** (put) trả
`max(K - S, 0)`. Black-Scholes định giá quyền chọn kiểu châu Âu từ giá hiện tại `S`, giá thực hiện
`K`, thời gian đến hạn `T` tính theo năm, lãi suất `r`, tỷ suất cổ tức `q` và độ biến động `σ`, với
giả định giá có phân phối lognormal và độ biến động không đổi. Thực tế có những cú nhảy giá và nụ
cười biến động, nên hãy coi giá này là giá trị theo mô hình.

```python
import math

from vietquant.derivatives.pricing import bs_delta, bs_price, implied_vol

s, k, t, r, sigma = 100.0, 100.0, 0.5, 0.03, 0.20
call = bs_price(s, k, t, r, sigma)
put = bs_price(s, k, t, r, sigma, kind="put")
print(f"mua {call:.4f}, bán {put:.4f}")
print(f"mua - bán = {call - put:.4f}, S - K·e^(-rT) = {s - k * math.exp(-r * t):.4f}")
print(f"delta của quyền chọn mua {bs_delta(s, k, t, r, sigma):.4f}")
print(f"độ biến động hàm ý suy từ giá quyền chọn mua: {implied_vol(call, s, k, t, r):.4f}")
```

```output
mua 6.3710, bán 4.8822
mua - bán = 1.4888, S - K·e^(-rT) = 1.4888
delta của quyền chọn mua 0.5702
độ biến động hàm ý suy từ giá quyền chọn mua: 0.2000
```

- **Ngang giá mua bán (put-call parity):** `C - P = S e^{-qT} - K e^{-rT}` đúng với quyền chọn
  kiểu châu Âu khi không có chênh lệch giá, bất kể độ biến động. Nếu một cặp giá niêm yết vi phạm
  nó nhiều hơn chi phí, hãy kiểm tra lại đầu vào trước.
- **Delta** là thay đổi của giá quyền chọn trên mỗi đơn vị thay đổi của giá cơ sở (ở đây khoảng
  0,57); delta của quyền chọn mua nằm giữa 0 và 1, của quyền chọn bán nằm giữa -1 và 0.
- **Độ biến động hàm ý** là `σ` làm giá mô hình bằng giá thị trường. So nó với độ biến động thực
  hiện là phép kiểm tra thông thường.

## Việt Nam

Các hồ sơ thị trường Việt Nam của VietQuant có **chứng quyền có bảo đảm**
(`vietquant.markets.vn_cw`) và **hợp đồng tương lai VN30** (VN30F), không có quyền chọn cổ phiếu niêm
yết tại sở giao dịch. VN30F trả 100.000 đồng cho mỗi điểm chỉ số, ghi nhận lãi lỗ theo ngày, và kết
quả ròng của một giao dịch là số điểm nhân hệ số nhân trừ chi phí:

```bash
vietquant training sample vn30f_net_pnl --seed 1 --lang vi
```

Đòn bẩy có tác dụng hai chiều: ký quỹ khoảng 17% giá trị hợp đồng nghĩa là chỉ số biến động 6%
tương đương 35% trên số tiền ký quỹ. Biên độ ±7% so với giá tham chiếu chỉ giới hạn biến động
trong một ngày, không giới hạn mức lỗ qua nhiều ngày.

Làm bài tập: `vietquant learn exercise options_basics`.
