---
id: costs_vn_rules
title: Chi phí và quy tắc thị trường Việt Nam
summary: Biên độ giá, bước giá, thanh toán T+2 và phí theo cách VietQuant mô hình hóa, và vì sao chi phí quyết định kết quả.
exercises: vn_band_hose, vn_tick_size, vn_round_trip_cost, vn_settlement_date, vn_trading_days
---
## Sau bài này bạn làm được gì

- Tính giá sàn, giá trần trong ngày và bước giá trên HOSE.
- Tính ngày thanh toán và chi phí của một vòng mua rồi bán.
- Đọc quy tắc từ `vietquant.markets` thay vì học thuộc.

## Vì sao phải tính chi phí trước

Chiến lược giao dịch thường xuyên chỉ kiếm lợi thế gộp một lần nhưng trả chi phí ở mỗi lệnh. Giả
định chi phí quá thấp là một lý do phổ biến khiến backtest thất bại trên thực tế. Hãy mô hình hóa
hoa hồng, thuế, trượt giá và các quy tắc ngăn một lệnh khớp.

## Quy tắc, theo các hồ sơ thị trường kèm theo VietQuant (cuối năm 2026)

Hãy đọc chúng từ mã, kèm nguồn và lịch sử thay đổi:

```bash
vietquant markets vn.hose
```

```python
from datetime import date
from decimal import Decimal

from vietquant.core.domain import Side
from vietquant.markets import get_market

hose = get_market("vn.hose")
ref = Decimal("25350")
print("bước giá tại 25.350 đồng:", hose.ticks.tick(ref))
print(
    "bước giá tại 9.990 / 10.000 / 50.000:",
    [int(hose.ticks.tick(Decimal(p))) for p in ("9990", "10000", "50000")],
)
floor, ceiling = hose.limits(ref)
print("biên độ ±7% quanh 25.350:", floor, ceiling)
print(
    "ngày thanh toán của lệnh mua ngày 2026-12-03 (T+2):",
    hose.calendar.add_trading_days(date(2026, 12, 3), hose.settlement_days),
)

qty = Decimal(1000)
buy = hose.fees.fee(Side.BUY, qty, Decimal(25000), Decimal(1))
sell = hose.fees.fee(Side.SELL, qty, Decimal(27000), Decimal(1))
print("phí khi mua 1.000 cổ phiếu giá 25.000 và bán giá 27.000:", buy, sell, "tổng", buy + sell)
```

```output
bước giá tại 25.350 đồng: 50
bước giá tại 9.990 / 10.000 / 50.000: [10, 50, 100]
biên độ ±7% quanh 25.350: 23600 27100
ngày thanh toán của lệnh mua ngày 2026-12-03 (T+2): 2026-12-07
phí khi mua 1.000 cổ phiếu giá 25.000 và bán giá 27.000: 37500 67500 tổng 105000
```

Các con số cho thấy:

- **Biên độ.** Cổ phiếu HOSE chỉ được dao động tối đa ±7% so với giá tham chiếu (UPCoM ±15%), làm
  tròn theo bước giá; ngày giao dịch đầu tiên sau niêm yết dùng biên độ rộng hơn. Giá sàn và giá
  trần là giới hạn nơi lệnh được khớp, không phải dự đoán. HNX (±10%) có phiên giao dịch cổ phiếu
  cuối cùng ngày 2026-12-23; cổ phiếu của sàn tạm ngừng hai ngày rồi giao dịch trên HOSE từ ngày
  2026-12-28.
- **Bước giá.** Trên HOSE, bước giá là 10 đồng dưới 10.000 đồng, 50 đồng từ 10.000 đến 49.950 đồng
  và 100 đồng từ 50.000 đồng (ETF và chứng quyền có bảo đảm khác).
- **Thanh toán.** Cổ phiếu đã mua chỉ bán được sau khi thanh toán xong, hai ngày giao dịch sau
  (T+2), tính cả ngày nghỉ lễ của Việt Nam; không được bán khống cổ phiếu.
- **Phí.** Biểu phí mặc định tính hoa hồng 15 bps mỗi chiều (mặc định của công ty chứng khoán, không
  phải quy định của sở giao dịch) và thuế 10 bps khi bán. Bán 27.000.000 đồng cổ phiếu mất 67.500
  đồng; vòng mua bán ở trên mất 105.000 đồng, tức 0,39% của 27 triệu, chưa tính trượt giá.
- **Hợp đồng tương lai.** VN30F trả 100.000 đồng cho mỗi điểm chỉ số, ghi nhận lãi lỗ theo ngày và
  yêu cầu ký quỹ ban đầu (17% trong hồ sơ kèm theo); chi phí tính theo hợp đồng cộng một khoản
  thuế nhỏ.

Quy tắc thay đổi theo thời gian; `vietquant markets vn.hose --history` liệt kê các phiên bản có
ngày hiệu lực kèm nguồn, và `--on NGÀY` cho biết quy tắc đang hiệu lực vào một ngày. Hãy dùng
phiên bản áp dụng tại thời điểm giao dịch giả định xảy ra.

Làm bài tập: `vietquant learn exercise costs_vn_rules`.
