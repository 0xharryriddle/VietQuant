---
id: hft_engineering
title: Kỹ thuật HFT cho sản xuất: độ trễ, đơn vị và việc phải làm đúng trước
summary: Các nguyên tắc kỹ thuật của Jeff Yan - bắt đầu bằng Python, đo độ trễ bằng dấu thời gian của máy khớp lệnh, giữ đúng đơn vị, và tách bài toán chặt khỏi bài toán lỏng.
exercises: feed_latency_quantile, queue_backlog, notional_ticks_lots, concept_strict_loose, concept_timestamp
---
## Sau bài này bạn làm được gì

- Nói được cần đo gì trước trong một hệ thống giao dịch và dùng dấu thời gian nào.
- Nhận ra khi nào chiến lược không theo kịp nguồn dữ liệu, và tính được nó tụt lại bao xa.
- Giữ giá, khối lượng và giá trị danh nghĩa theo đúng đơn vị, và dùng tick và lô nguyên.
- Tách các bài toán của một hệ thống tạo lập thị trường thành "chặt" và "lỏng" và sắp thứ tự công việc.

## Bài này nằm ở đâu

Đây là Giai đoạn 6 của lộ trình. Các nguyên tắc là lời khuyên thực hành của Jeff Yan, người sáng
lập công ty tạo lập thị trường tiền mã hóa Chameleon Trading; các chuỗi bài đều công khai (có bản
sao trên threadreaderapp) và các câu trích dưới đây là nguyên văn. Đó là quan điểm của một người
làm nghề về thị trường tiền mã hóa năm 2023, không phải quy tắc cho mọi sàn. Phần thư viện là
`vietquant.hft` (`calibrate`, `latency`, `hotpath`), `vietquant.runtime` (vòng lặp sự kiện, đối
soát, công tắc ngắt) và `docs/hot-path.md`.

## Bắt đầu đơn giản và đo lường

Hệ thống đầu tiên của Yan "began as a single file python script", còn hệ thống sản xuất viết bằng
Rust (https://threadreaderapp.com/thread/1645071419724926976.html, 9/4/2023). Lời khuyên của ông:
"network latency dominates compute latency. Doesn't matter what language you're using, make sure
to measure latencies as early as possible" (độ trễ mạng lấn át độ trễ tính toán; dùng ngôn ngữ nào
cũng phải đo độ trễ càng sớm càng tốt); "If I had started with rust or C++ from day 1, there
would've been no trading. Start where you're comfortable" (nếu ngay từ đầu dùng Rust hoặc C++ thì
đã không có giao dịch nào; hãy bắt đầu ở nơi bạn thoải mái); "Put the book building and strategy
on the same single-threaded code path" (đặt dựng sổ lệnh và chiến lược trên cùng một đường mã đơn
luồng); và khi viết lại, "come into the rewrite with a concrete spec of what the trading strategy
will need" (vào cuộc viết lại với đặc tả cụ thể về điều chiến lược cần). VietQuant theo đúng mẫu
đó: đường nóng `vietquant.hft.hotpath` có bản tham chiếu Python thuần và lõi Rust phải cho ra
cùng các ý định lệnh trên cùng một băng dữ liệu. (Yan cũng gọi PyPy là "the #1 trick" để Python
đủ nhanh cho sản xuất; VietQuant không ghi tài liệu về tương thích PyPy, nên hãy coi đó là chưa
kiểm chứng.) Jane Street mô tả cùng kỷ luật này trong bài về Flex Model: cùng một mã đặc trưng
chạy trực tiếp và ở chế độ lịch sử
(https://blog.janestreet.com/flex-model-an-event-driven-feature-engineering-system/).

## Dấu thời gian nào, và vẽ gì

Về đo độ trễ (https://threadreaderapp.com/thread/1649770610711580672.html, 22/4/2023): "If
multiple time fields exist, use the one corresponding to matching engine time. The other fields
are edge server times, which add more noise" (nếu có nhiều trường thời gian, dùng trường ứng với
thời gian máy khớp lệnh; các trường khác là thời gian máy chủ biên, thêm nhiễu), rồi "plot the
difference between your clock and the matching engine clock at the time of receipt of each
message" (vẽ chênh lệch giữa đồng hồ của bạn và đồng hồ máy khớp lệnh lúc nhận mỗi thông điệp).
Các đỉnh nhọn có "two common causes: 1) the exchange is overloaded or 2) your strategy is having
trouble keeping up with incoming data" (hai nguyên nhân phổ biến: sàn quá tải, hoặc chiến lược
của bạn không theo kịp dữ liệu đến). Chênh lệch hai đồng hồ không chỉ là độ trễ: nếu đồng hồ của
bạn chậm hơn sàn, một phần mỗi mẫu là độ lệch đồng hồ, và có mẫu có thể âm.

```python
import random

from vietquant.hft.calibrate import LatencyStats

rng = random.Random(21)
offset_ms = -12.0  # đồng hồ của ta chậm hơn sàn 12 ms
true_delay = [8 + rng.expovariate(1 / 6) for _ in range(2000)]
true_delay += [rng.uniform(150, 400) for _ in range(20)]  # một đỉnh nhọn
raw = [round((d + offset_ms) * 1e6) for d in true_delay]
stats = LatencyStats.from_samples(raw)
print(f"p50 {stats.q50 / 1e6:.1f} ms  p99 {stats.q99 / 1e6:.1f} ms  max {stats.max / 1e6:.0f} ms")
print(f"số mẫu âm (lệch đồng hồ): {stats.negative}")
```

```output
p50 0.2 ms  p99 33.3 ms  max 379 ms
số mẫu âm (lệch đồng hồ): 974
```

Hãy dùng phân vị, không dùng trung bình: đỉnh nhọn kéo trung bình cao hơn xa thông điệp điển
hình. Số mẫu `negative` lớn hơn 0 là dấu hiệu lệch đồng hồ, nên hãy đồng bộ đồng hồ trước khi tin
các con số tuyệt đối.

## Khi chiến lược không theo kịp

Nếu nguồn dữ liệu gửi `rate` thông điệp mỗi giây và chiến lược cần `service` giây cho mỗi thông
điệp trên một luồng, hệ số sử dụng là `rho = rate * service`. Với `rho > 1` không thông điệp nào
bị bỏ nhưng hàng đợi tăng vô hạn. Bắt đầu từ hàng đợi trống, sau `T` giây đã có `rate * T` thông
điệp đến và `T / service` thông điệp được xử lý, nên một thông điệp đến lúc `T` phải chờ
`(rho - 1) * T` trước khi chiến lược bắt đầu xử lý nó. Thông điệp đang được xử lý lúc `T` đến lúc
`T / rho`: dữ liệu chiến lược dùng đã cũ `T * (1 - 1 / rho)`. Cả hai đều tăng theo `T`; hãy nói rõ
bạn muốn nói đại lượng nào. Phép thử của Yan là vẽ độ trễ cạnh tốc độ thông điệp: "If the blue
line increases 1) accumulate for a bit instead of reverting and 2) line up with the red line
spikes then you know you're too slow. Simplify or
parallelize" (nếu đường xanh tăng, tích lũy thay vì quay về và trùng với các đỉnh của đường đỏ
thì bạn biết mình quá chậm; hãy đơn giản hóa hoặc song song hóa). Trong ví dụ của ông, thông
điệp đến với tốc độ hơn mười lần bình thường lúc biến động mạnh, và hành động là "get a lot more
boxes and split up the symbols" (thêm nhiều máy và chia nhỏ các mã).

```python
rate, service, t = 8_000, 150e-6, 10.0
rho = rate * service
print(f"hệ số sử dụng {rho:.2f}")
print(f"thời gian chờ của thông điệp đến lúc {t:.0f} giây: {(rho - 1) * t * 1000:.0f} ms")
print(f"tuổi của thông điệp được xử lý lúc {t:.0f} giây: {t * (1 - 1 / rho) * 1000:.0f} ms")
```

```output
hệ số sử dụng 1.20
thời gian chờ của thông điệp đến lúc 10 giây: 2000 ms
tuổi của thông điệp được xử lý lúc 10 giây: 1667 ms
```

## Đơn vị

Yan về đơn vị (https://threadreaderapp.com/thread/1652778366125129729.html, 30/4/2023):
"Price(2000, USDT/BTC) * Size(2, BTC) = Notional(4000, USDT)", và "include the exchange as part of
the symbol too, so that you can't directly compare BTC on Binance with BTC on Coinbase" (đưa cả
tên sàn vào mã để không thể so trực tiếp BTC trên Binance với BTC trên Coinbase). Cộng khối lượng
của hai tài sản khác nhau là lỗi thứ nguyên, như cộng mét với giây. Hai thói quen rẻ: giữ tiền
bằng `Decimal` (số thực cho `0.1 + 0.2 = 0.30000000000000004`), và giữ giá và khối lượng dưới dạng
tick và lô nguyên như đường nóng làm, để phép tính chính xác và giống hệt nhau giữa các ngôn
ngữ.

```python
from decimal import Decimal

from vietquant.hft.hotpath import ASK, BID, HotPathConfig, make_hotpath

print(0.1 + 0.2, Decimal("0.1") + Decimal("0.2"))
price, size = Decimal("2000"), Decimal("2")
print(f"{price} USDT/BTC x {size} BTC = {price * size} USDT")

config = HotPathConfig(
    half_spread=1_500_000,
    order_lots=2,
    max_inventory=20,
    min_requote_ns=1_000_000,
    max_orders_per_sec=10,
)
hp = make_hotpath(config, backend="python")
t = 1_000_000_000
print(hp.on_depth(t, BID, 9_999, 12))  # mới có một bên: chưa có gì để báo giá
print(hp.on_depth(t, ASK, 10_001, 9))  # đặt cả hai bên, bằng tick và lô nguyên
print(hp.on_fill(t + 3_000_000, BID, 1, 9_998, 2), "tồn kho", hp.inventory)
```

```output
0.30000000000000004 0.3
2000 USDT/BTC x 2 BTC = 4000 USDT
[]
[(1, 1, 1, 0, 9998, 2), (1, -1, 2, 0, 10002, 2)]
[(1, 1, 3, 0, 9998, 2)] tồn kho 2
```

## Bài toán chặt và bài toán lỏng

Từ chuỗi bài về tạo lập thị trường thực hành (https://threadreaderapp.com/thread/1674922352860094465.html,
30/6/2023): "in HFT there are 'strict' problems that you must get right and 'loose' problems
that you just want to 80/20 at the beginning. More problems than you think will fall into the
second bucket. Problems will migrate to the first bucket, but slower than you think." (trong HFT
có bài toán "chặt" phải làm đúng và bài toán "lỏng" lúc đầu chỉ cần 80/20; nhiều bài toán thuộc
nhóm sau hơn bạn nghĩ; chúng sẽ chuyển sang nhóm đầu, nhưng chậm hơn bạn nghĩ). "When getting
started, only model, strategy, and latency should be part of the first problem class" (lúc mới
bắt đầu, chỉ mô hình, chiến lược và độ trễ thuộc nhóm bài toán đầu), còn xử lý 80/20 dành cho
"1) inventory management 2) sizing 3) hedging" (quản lý tồn kho, định cỡ, phòng ngừa). Quy tắc
tồn kho của ông cố tình thô: hỏi vị thế định kỳ, nghe luồng lệnh khớp, và "when your position
changed, don't bother figuring out by how much. Instead, fade your top of book orders and don't
take until you re-query" (khi vị thế đổi, đừng bận tâm đổi bao nhiêu; hãy rút các lệnh đầu sổ và
đừng lấy thanh khoản cho đến khi hỏi lại). Chuỗi bài tổng hợp cho thấy thái độ: "The key here is
to question your assumptions and measure, measure, measure" (mấu chốt là nghi ngờ giả định của
mình và đo, đo, đo; https://threadreaderapp.com/thread/1650868903114067968.html).

## Những cái bẫy

- Nghiên cứu độ trễ trên đồng hồ máy tính xách tay đo đồng hồ nhiều như đo mạng.
- Độ trễ trung bình giấu các đỉnh nhọn gây tốn tiền; hãy báo cáo p50, p99 và giá trị lớn nhất.
- "Lỏng" là điểm xuất phát: các bài toán chuyển sang chặt khi chiến lược lớn lên.
- Không có gì trong bài này nói một chiến lược sinh lời; bài nói về việc không thua vì chính hệ
  thống của mình.

Làm bài tập: `vietquant learn exercise hft_engineering`.
