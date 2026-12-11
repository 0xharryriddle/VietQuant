---
id: market_making
title: Tạo lập thị trường: báo giá, tồn kho, markout và phí
summary: Làm thị trường so với lấy thanh khoản, báo giá Avellaneda-Stoikov và GLFT, markout và chọn lọc bất lợi, và vì sao phí quyết định một mức chênh lệch có đáng để báo giá.
exercises: as_quotes, glft_half_spread, glft_skewed_quote, maker_markout, maker_net_edge
---
## Sau bài này bạn làm được gì

- Giải thích làm thị trường (making) so với lấy thanh khoản (taking), và vì sao lệnh chờ bị chọn lọc bất lợi.
- Tính báo giá Avellaneda-Stoikov và GLFT dừng, và thấy tồn kho làm lệch báo giá ra sao.
- Tính markout, tách nó thành phần thu được và phần trôi, và đọc chọn lọc bất lợi từ đó.
- So lợi thế mỗi lệnh khớp với phí, kể cả khi được hoàn phí.

## Bài này nằm ở đâu

Đây là nửa sau Giai đoạn 4. Phần thư viện là `vietquant.rl.analytic` (`as_quotes`),
`vietquant.optimal` (`glft_asymptotic`, `glft_exact_depths`), `vietquant.hft.markout`
(`markouts`, `adverse_selection`) và `vietquant.hft.fees`. Không có gì ở đây là khuyến nghị giao
dịch; kết quả mô phỏng và giao dịch giấy không phải là thực thi thật.

## Làm thị trường so với lấy thanh khoản

Ví dụ của Jeff Yan (10/3/2023, https://threadreaderapp.com/thread/1634021048961363969.html):
giá mua 99, giá bán 100, giá hợp lý 101. Lấy thanh khoản bên bán ở 100 cho kỳ vọng lãi `101 - 100 = 1`. Một lệnh mua chờ ở
99 thu `Pr(khớp) * E[101 - 99 | khớp]`, và các lệnh khớp bị chọn lọc bất lợi: "If the price moves
straight up, you miss your fill. Straight down, you get a fill but lose money" (giá đi thẳng lên
thì bạn lỡ lệnh; đi thẳng xuống thì bạn khớp nhưng lỗ). Ông gọi making là "infra quirks, live
experimentation, game theory" và taking là "more statistical study and modeling of market data",
và nói thêm "pnl is always the market paying you to correct an efficiency" (lãi lỗ luôn là thị
trường trả tiền cho bạn để sửa một sự kém hiệu quả;
https://threadreaderapp.com/thread/1637986806749872128.html, 21/3/2023).

## Báo giá có tồn kho

Avellaneda và Stoikov (https://math.nyu.edu/inmemoriam/avellaneda//HighFrequencyTrading.pdf) báo
giá quanh một **giá bảo lưu** `r = s - q * gamma * sigma^2 * (T - t)`, với `s` là giá giữa, `q`
là tồn kho có dấu, `gamma` là hệ số ngại rủi ro và `sigma` là độ biến động, cùng tổng chênh lệch
`gamma sigma^2 (T - t) + (2 / gamma) ln(1 + gamma / k)`; lệnh khớp đến với cường độ
`A e^(-k delta)` ở độ sâu `delta`. Vị thế mua làm giảm `r`, nên cả hai giá chào dịch xuống: nhà
tạo lập bán dễ hơn và mua khó hơn. Gueant, Lehalle và Fernandez-Tapia
(https://arxiv.org/abs/1105.3115) giải bài toán có giới hạn tồn kho; dạng đóng dừng có nửa chênh
lệch `c1 + (Delta / 2) sigma c2` và độ lệch `sigma c2` cho mỗi đơn vị tồn kho.

```python
from vietquant.optimal import glft_asymptotic
from vietquant.rl.analytic import as_quotes

for q in (-5, 0, 5):
    quote = as_quotes(100.0, q, gamma=0.1, sigma=2.0, k=1.5, tau=1.0)
    print(
        f"q {q:+d}: giá bảo lưu {quote.reservation:7.3f}  mua {quote.bid:7.3f}  bán {quote.ask:7.3f}"
    )

kw = dict(a=2.986162360812285, k=0.04235741115084049, gamma=0.05, sigma=10.69)
g = glft_asymptotic(**kw)
print(f"nửa chênh lệch {g.half_spread:.3f}, độ lệch {g.skew:.3f}")
for q in (-2, 0, 2):
    print(f"q {q:+d}:", tuple(round(x, 3) for x in g.quotes(1000.0, q)))
```

```output
q -5: giá bảo lưu 102.000  mua 101.155  bán 102.845
q +0: giá bảo lưu 100.000  mua  99.155  bán 100.845
q +5: giá bảo lưu  98.000  mua  97.155  bán  98.845
nửa chênh lệch 20.472, độ lệch 9.763
q -2: (999.054, 1039.999)
q +0: (979.528, 1020.472)
q +2: (960.001, 1000.946)
```

Các đầu vào `A` và `k` phải được hiệu chỉnh từ chính các lệnh khớp của bạn theo độ sâu
(`optimal.fit_intensity`), và chúng nhanh lỗi thời. Cả hai mô hình đều giả định không có quan
điểm về độ trôi và không có vấn đề vị trí hàng đợi; nghiên cứu Albers ở bài trước báo cáo rằng
giả định thứ hai không đứng vững.

## Markout

Với một lệnh khớp bên `s` (+1 mua, -1 bán) tại giá `p`, **markout** ở chân trời `h` là
`s * (mid(t + h) - p) / p`, theo điểm cơ bản. Nó tách đúng thành phần chênh lệch bạn **thu được**
so với giá chào bạn khớp và phần **trôi** mà thị trường cộng thêm sau đó; độ trôi trung bình âm
trên các lệnh maker là chọn lọc bất lợi. Quy tắc của Yan: "Compute markouts to determine if you
have edge" (hãy tính markout để biết bạn có lợi thế không;
https://threadreaderapp.com/thread/1674922352860094465.html, 30/6/2023).

```python
from vietquant.hft import events as ev
from vietquant.hft.markout import Execution, MidPath, adverse_selection, markouts

MS = 1_000_000
# (mua, bán) lúc lệnh bị khớp, và (mua, bán) một giây sau; tick nguyên
cases = [
    ((10_000, 10_002), (9_999, 10_001)),
    ((10_010, 10_012), (10_008, 10_010)),
    ((10_030, 10_032), (10_029, 10_031)),
    ((10_020, 10_022), (10_020, 10_022)),
    ((10_040, 10_042), (10_037, 10_039)),
    ((10_050, 10_052), (10_049, 10_051)),
]
tape, fills, previous = [], [], None
for i, (before, after) in enumerate(cases):
    start = i * 10_000
    for ms, (bid, ask) in ((start, before), (start + 600, after)):
        if previous is not None:
            tape += [ev.depth_event(ms * MS, ms * MS, 1, previous[0], 0)]
            tape += [ev.depth_event(ms * MS, ms * MS, -1, previous[1], 0)]
        tape += [ev.depth_event(ms * MS, ms * MS, 1, bid, 5)]
        tape += [ev.depth_event(ms * MS, ms * MS, -1, ask, 5)]
        previous = (bid, ask)
    fills.append(Execution((start + 300) * MS, 1, float(before[0]), 1.0, "maker", 0.5))
tape.append(ev.depth_event(70_000 * MS, 70_000 * MS, 1, previous[0], 6))

report = markouts(fills, MidPath(tape), [1_000])
g = report.overall
print(
    f"thu được {g.capture[1000]:+.2f} bps, trôi {g.drift[1000]:+.2f} bps, markout {g.markout[1000]:+.2f} bps"
)
a = adverse_selection(report, 1_000)
print(
    f"reading = {a.reading};",
    f"t của độ trôi {a.drift_t:+.1f}, phần bị trả lại {a.lost_share:.0%}, ròng sau phí {a.net_edge_bps:+.2f} bps",
)
```

```output
thu được +1.00 bps, trôi -1.33 bps, markout -0.33 bps
reading = adverse; t của độ trôi -3.2, phần bị trả lại 133%, ròng sau phí -0.83 bps
```

Nhà tạo lập mua ở giá mua sáu lần và mỗi lần thu được 1 bp, nhưng giá giữa sau đó giảm trung bình
1,33 bps: độ trôi trả lại nhiều hơn toàn bộ phần thu được (phần bị trả lại trên 100%) và markout
âm trước cả phí 0,5 bp. Các lệnh khớp ở đây là tổng hợp và được chọn để cho thấy hiệu ứng; trên
dữ liệu thật, mẫu nhiễu và thống kê t mới là điều quan trọng.

## Phí so với chênh lệch

Lợi thế mỗi lệnh khớp = thu được + trôi - phí, cùng đơn vị. Theo biểu phí đã công bố của
Hyperliquid, maker hợp đồng vĩnh viễn ở bậc cơ bản trả 1,5 bps, và maker chiếm hơn 0,5% khối
lượng maker của nền tảng được hoàn phí 0,1 bp
(https://hyperliquid.gitbook.io/hyperliquid-docs/trading/fees.md, đã đọc cho ghi chú nghiên cứu;
các sàn đổi phí, nên hãy kiểm tra lại trang trước khi dựa vào một con số):

```python
from vietquant.hft.fees import hyperliquid_fees

for share in (None, "0.006"):
    tier = hyperliquid_fees(0, maker_volume_share=share)
    print(f"maker {tier.maker_bps} bps, taker {tier.taker_bps} bps")
```

```output
maker 1.500 bps, taker 4.500 bps
maker -0.100 bps, taker 4.500 bps
```

Với phí 1,5 bp, nửa chênh lệch phải bù cả phí lẫn độ trôi bất lợi rồi mới có lợi thế; có hoàn phí
thì cùng một lệnh khớp giá trị hơn 1,6 bps. Vì thế bậc phí thuộc về mô hình báo giá, không phải
chuyện nghĩ sau.

## Những cái bẫy

- Markout cần đường giá giữa tại thời điểm khớp và tại chân trời; lệnh khớp gần cuối dữ liệu bị
  bỏ. Dùng đồng hồ của sàn, không phải đồng hồ của bạn.
- Mức dịch giá bảo lưu tăng theo `sigma^2 * tau`: `sigma` lỗi thời làm lệch sai.
- Một lệnh khớp "độc hại" không tự nó là lệnh xấu; hãy so độ trôi với phần thu được và phí.

## Tài liệu đọc thêm

- Avellaneda và Stoikov: https://math.nyu.edu/inmemoriam/avellaneda//HighFrequencyTrading.pdf
- Gueant, Lehalle và Fernandez-Tapia: https://arxiv.org/abs/1105.3115
- Cartea, Jaimungal và Penalva, *Algorithmic and High-Frequency Trading*: https://www.cambridge.org/9781107091146
- Jeff Yan, các chuỗi 21/3, 10/3 và 30/6/2023: https://threadreaderapp.com/thread/1637986806749872128.html

Làm bài tập: `vietquant learn exercise market_making`.
