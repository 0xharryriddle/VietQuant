---
id: microstructure
title: Vi cấu trúc thị trường: chênh lệch giá, giá vi mô và mất cân bằng dòng lệnh
summary: Chênh lệch mua bán trả cho điều gì, kích thước hàng đợi dịch chuyển giá hợp lý ra sao (giá giữa có trọng số, giá vi mô), mất cân bằng dòng lệnh, và công thức Roll ước lượng chênh lệch.
exercises: weighted_mid, ofi_event, roll_spread_est
---
## Sau bài này bạn làm được gì

- Nói được chênh lệch niêm yết, giá giữa và chênh lệch hiệu dụng là gì, và vì sao chênh lệch không phải lợi nhuận miễn phí.
- Tính giá giữa có trọng số theo khối lượng và giải thích giá vi mô cải tiến điều gì.
- Tính mất cân bằng dòng lệnh của một lần cập nhật sổ lệnh và nói nó dự báo điều gì.
- Ước lượng chênh lệch chỉ từ giá khớp bằng công thức Roll.

## Bài này nằm ở đâu

Đây là nửa đầu Giai đoạn 4 của lộ trình. Phần thư viện là `vietquant.optimal.microprice`
(`weighted_mid`, `fit_microprice`), `vietquant.market.micro` (`order_flow_imbalance`,
`kyle_lambda`), `vietquant.features.microstructure` (`roll_spread`) và bộ mô phỏng cấp tick
trong `vietquant.hft`. Tài liệu đọc: Hasbrouck, *Empirical Market Microstructure*; Bouchaud,
Bonart, Donier và Gould, *Trades, Quotes and Prices* (liên kết ở cuối bài).

## Chênh lệch và giá hợp lý

**Chênh lệch niêm yết** là giá bán tốt nhất trừ giá mua tốt nhất; **giá giữa** là trung bình của
chúng. Lệnh thị trường trả khoảng nửa chênh lệch cộng tác động giá; lệnh chờ chỉ nhận được nó nếu
được khớp và giá không đi ngược. Do đó chênh lệch là khoản bù cho chọn lọc bất lợi, rủi ro tồn
kho và phí, không phải quà tặng. Ở sàn có hoàn phí cho bên maker, chênh lệch có thể rất hẹp vì
lý do đó: "The spread is only so tight because of maker rebates. [...] So the spread is
meaningless. All we know is that the fair price is within 2bps of the BBO" (chênh lệch hẹp chỉ vì
hoàn phí maker; nên nó vô nghĩa; ta chỉ biết giá hợp lý nằm trong khoảng 2 bps quanh giá tốt nhất;
Jeff Yan, 28/2/2023, https://threadreaderapp.com/thread/1630593056612446208.html).

Giá giữa bỏ qua các hàng đợi. Nếu hàng đợi mua dài còn hàng đợi bán mỏng, bước giá kế tiếp nhiều
khả năng đi lên. **Giá giữa có trọng số** `I * ask + (1 - I) * bid`, với
`I = bid_size / (bid_size + ask_size)`, nghiêng về phía mỏng. **Giá vi mô** của Stoikov là kỳ vọng
có điều kiện của giá giữa tương lai theo mất cân bằng `I` và chênh lệch `S`; theo cách xây dựng nó
là một martingale, và hiệu chỉnh của nó nhỏ hơn nửa chênh lệch
(https://jamesstuchbery.com.au/assets/pdfs/OBI.pdf, bản thảo của tác giả). `fit_microprice` ước
lượng nó từ các ảnh chụp cấp 1. Khối mã dùng một sổ lệnh tổng hợp trong đó các giá chào đi lên
với xác suất bằng mất cân bằng, nên hiệu chỉnh khớp được bám theo mất cân bằng theo cách xây
dựng; trên dữ liệu thật, hình dạng đó là câu hỏi thực nghiệm.

```python
import random

from vietquant.optimal.microprice import fit_microprice, weighted_mid

bid, ask = 25.00, 25.05
for qb, qa in ((500, 500), (900, 100), (100, 900)):
    print(
        f"KL mua {qb:>3}, KL bán {qa:>3}: giá giữa {(bid + ask) / 2:.3f}, giữa có trọng số {weighted_mid(bid, ask, qb, qa):.4f}"
    )

rng = random.Random(4)
tick, b, a = 0.05, 25.00, 25.05
rows = []
for _ in range(20000):
    qb, qa = rng.randrange(10, 1000), rng.randrange(10, 1000)
    rows.append((b, a, qb, qa))
    if rng.random() < 0.5:  # giá chào dịch chuyển; mất cân bằng nghiêng hướng đi
        step = tick if rng.random() < qb / (qb + qa) else -tick
        b, a = round(b + step, 2), round(a + step, 2)
model = fit_microprice(*zip(*rows), tick=tick, n_imbalance=5)
for bucket in range(5):
    print(f"nhóm mất cân bằng {bucket}: hiệu chỉnh {model.adjustments[(bucket, 1)]:+.4f}")
```

```output
KL mua 500, KL bán 500: giá giữa 25.025, giữa có trọng số 25.0250
KL mua 900, KL bán 100: giá giữa 25.025, giữa có trọng số 25.0450
KL mua 100, KL bán 900: giá giữa 25.025, giữa có trọng số 25.0050
nhóm mất cân bằng 0: hiệu chỉnh -0.0203
nhóm mất cân bằng 1: hiệu chỉnh -0.0094
nhóm mất cân bằng 2: hiệu chỉnh +0.0000
nhóm mất cân bằng 3: hiệu chỉnh +0.0094
nhóm mất cân bằng 4: hiệu chỉnh +0.0203
```

## Mất cân bằng dòng lệnh

Cont, Kukanov và Stoikov chỉ ra rằng thay đổi giá chủ yếu do **mất cân bằng dòng lệnh** (OFI) tại
giá tốt nhất, với độ dốc tỷ lệ nghịch với độ sâu thị trường (https://arxiv.org/abs/1011.6402;
nghiên cứu dùng cổ phiếu Mỹ). Với mỗi lần cập nhật giá tốt nhất,

`e = 1[Pb' >= Pb] qb' - 1[Pb' <= Pb] qb - 1[Pa' <= Pa] qa' + 1[Pa' >= Pa] qa`

với dấu phẩy chỉ trạng thái mới: áp lực mua cộng vào `e`, áp lực bán trừ đi. Cộng trên một cửa sổ
ta được OFI, mà `vietquant.hft.alpha` và `market.micro.order_flow_imbalance` tính.

```python
from decimal import Decimal

from vietquant.market.book import BookLevel, BookSnapshot
from vietquant.market.micro import order_flow_imbalance


def snap(ts, bid, qb, ask, qa):
    level = lambda price, qty: (BookLevel(Decimal(price), Decimal(qty), 1),)
    return BookSnapshot(ts, level(bid, qb), level(ask, qa))


book = [
    snap(0, "100.0", 50, "100.1", 40),
    snap(1, "100.0", 80, "100.1", 40),  # thêm 30 lô vào bên mua
    snap(2, "100.1", 20, "100.2", 60),  # giá mua đi lên, giá bán theo sau
    snap(3, "100.1", 20, "100.2", 25),  # 35 lô rời bên bán
]
print(order_flow_imbalance(book))
```

```output
[0.0, 30.0, 60.0, 35.0]
```

Mất cân bằng cũng là thứ kẻ thao túng sổ lệnh (spoofer) làm giả: Yan lưu ý rằng "trade messages
are more informative than book updates. Especially when book and trade messages align" (thông
điệp giao dịch nhiều thông tin hơn cập nhật sổ lệnh, nhất là khi hai bên khớp nhau;
https://threadreaderapp.com/thread/1640008280457248768.html, 26/3/2023), nên giá hợp lý chỉ dựa
vào mất cân bằng sổ lệnh cần một lớp bảo vệ. Một nghiên cứu trên 232.897 lệnh maker cỡ tối thiểu
trên hợp đồng vĩnh viễn Bitcoin của Binance báo cáo tương quan âm giữa khả năng được khớp và lợi
suất sau khớp (https://arxiv.org/abs/2502.18625). Một cơ chế được mô tả: "If the next price move
is against a maker order in the top-of-book queue, that order automatically fills, with
probability 1" (nếu bước giá kế tiếp đi ngược lệnh maker ở đầu hàng đợi, lệnh đó tự động được
khớp), nên các lệnh khớp bạn nhận được thiên về những lệnh mà thị trường sau đó đi xuyên qua.

## Chênh lệch Roll

Roll (1984) ước lượng chênh lệch hiệu dụng chỉ từ các giao dịch: nếu giá bật qua lại giữa giá mua
và giá bán, các thay đổi giá liên tiếp tương quan âm và chênh lệch là
`2 * sqrt(-Cov(dp_t, dp_(t-1)))`. Hiệp phương sai không âm thì không có nghiệm và cho kết quả 0.

```python
from vietquant.features.microstructure import roll_spread

rng = random.Random(6)
mid, prices = 50.0, []
for _ in range(400):
    mid += rng.choice([-0.1, 0.0, 0.0, 0.1])
    prices.append(round(mid + 0.05 * rng.choice([-1, 1]), 2))
est = roll_spread(prices, window=399)[-1]
print(f"nửa chênh lệch 0.05 nghĩa là chênh lệch 0.10; ước lượng Roll {est:.3f}")
```

```output
nửa chênh lệch 0.05 nghĩa là chênh lệch 0.10; ước lượng Roll 0.107
```

## Những cái bẫy

- Giá giữa có trọng số có thể đi sai hướng sau một giao dịch; giá vi mô sửa điều đó bằng chuỗi
  các trạng thái tương lai, không phải bằng hệ số nhân lớn hơn.
- `fit_microprice` nhìn toàn bộ mẫu: hãy khớp trên dữ liệu quá khứ rồi áp dụng cho dữ liệu sau.
- OFI dự báo tốt nhất ở chân trời ngắn và ở các cổ phiếu đã nghiên cứu; hãy kiểm tra trên sàn của bạn.

## Tài liệu đọc thêm

- Stoikov, giá vi mô (bản thảo): https://jamesstuchbery.com.au/assets/pdfs/OBI.pdf
- Cont, Kukanov và Stoikov, tác động giá của các sự kiện sổ lệnh: https://arxiv.org/abs/1011.6402
- Albers, Cucuringu, Howison và Shestopaloff, thế khó của nhà tạo lập: https://arxiv.org/abs/2502.18625
- Hasbrouck, *Empirical Market Microstructure* (mục lục): https://library.wolfram.com/infocenter/Books/7146
- Bouchaud, Bonart, Donier và Gould, *Trades, Quotes and Prices*: https://www.cambridge.org/9781107156050

Làm bài tập: `vietquant learn exercise microstructure`.
