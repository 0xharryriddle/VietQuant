# M00 — Đợt khảo sát mã nguồn đầu tiên: dữ liệu và mô phỏng

> **Trạng thái:** nghiên cứu từng phần đang thực hiện, không phải kiến trúc, spec, quyết định công nghệ hay implementation được duyệt. Tài liệu này bổ sung [agenda đa thị trường](2026-11-16-multi-market-research-agenda.md) và triển khai bước đầu của [M00-T01/T02](../MILESTONE_PROGRAM.md). Ngày đọc: 2026-11-16.

## Tóm tắt cho chủ dự án

Đã đọc trực tiếp hai module Qlib và hai module Zipline Reloaded tại hai commit cụ thể đã được nhận diện trước đây, cùng file license gốc của mỗi repo. Khảo sát làm rõ hai vấn đề cần đưa vào thiết kế: **dữ liệu phục vụ huấn luyện khác phân chia train/test**, và **thời điểm lấy dữ liệu, điều chỉnh corporate action, xử lý order/fill phải là các giả định có thể kiểm tra**. Đây chưa đủ để chọn engine hay chứng minh tính tương thích của VietQuant.

## Câu hỏi, phạm vi và cách đọc

**Câu hỏi:** các hệ thống tham khảo tách dữ liệu nghiên cứu và mô phỏng thế nào, và các quyết định nào của chúng không nên vô tình trở thành quy tắc phổ quát của một kit đa thị trường?

**Phạm vi đợt đầu:** bốn module và hai file license; chỉ đọc tĩnh, không cài hoặc chạy framework. Ngân sách đợt này được giới hạn trước ở sáu lượt đọc nguồn ngoài và không tìm kiếm; thực tế sáu lượt đọc thành công, không phát sinh tìm kiếm. Hai dự án đã được đọc ở vòng trước; lần đọc này kiểm tra lại các đường dẫn tại commit cụ thể, không phải khảo sát mới của toàn hệ sinh thái. Các con số này không thay thế kế toán của vòng nghiên cứu trước vốn đã vượt ngân sách. Chưa đánh giá đầy đủ dependencies, lịch sử dự án, tính bảo trì, bảo mật hay toàn bộ license của code và dữ liệu liên quan.

[Ledger URL và quote của đợt này](evidence/2026-11-16-m00-reference-study-01-ledger.json) được giữ cùng tài liệu. Kiểm tra citation chỉ đối chiếu ID/URL và việc có quote; các dòng trong bảng không được tính vào tỷ lệ coverage của tool, và kết quả không chứng minh mọi claim hay nguồn là đúng.

## Quan sát từ mã nguồn gốc

| Hệ thống và phạm vi đọc | Quan sát trực tiếp | Giới hạn diễn giải |
|---|---|---|
| **Qlib**, `54355232463878d2eebb91fe0ee5fa7fa1f5976c`: `qlib/data/dataset/handler.py`, `DataHandlerABC.fetch`, `DataHandler`, `DataHandlerLP` | `DataHandler` mô tả index hai cấp datetime/instrument và dữ liệu dạng DataFrame; `DataHandlerLP` tách các trạng thái raw, infer, learn và nêu rõ chúng khác các time segment train/test.[2] | Việc phân biệt các trạng thái không tự chứng minh cấu hình preprocessing không leakage. Đoạn đã đọc không chứng minh mọi dataset phải có instrument hay Qlib không thể được mở rộng. |
| **Qlib**, cùng commit: `qlib/backtest/exchange.py`, `Exchange` | Phần cấu hình có giá khớp, phí, giới hạn volume và trade unit; code chuyển sang chế độ adjusted price nếu factor thiếu và đưa cảnh báo. Với `extra_quote`, code dùng giá close hoặc factor mặc định khi một số trường không có, và log cảnh báo.[3] | Đây là hành vi của nhánh code đã đọc, không phải kết luận về mọi cấu hình Qlib. Giá thay thế/cảnh báo không tự chứng minh tính phù hợp market hoặc fill được ngoài thực tế. |
| **Zipline Reloaded**, `b3dfc1b6cda4409506e94913b622a8c2e5e56b75`: `src/zipline/data/data_portal.py`, `DataPortal` | Constructor dùng calendar, asset finder, reader theo daily/minute và equity/future; adjustment reader áp dụng dữ liệu chia tách/cổ tức. Hàm `get_adjustments` nhận cả thời điểm dữ liệu và thời điểm nhìn lại (`perspective_dt`).[5] | Có `perspective_dt` trong API không đủ chứng minh availability lịch sử, sửa đổi nguồn hay mọi đường gọi đều point-in-time đúng. |
| **Zipline Reloaded**, cùng commit: `src/zipline/gens/tradesimulation.py`, `AlgorithmSimulator.transform` | Vòng lặp dùng clock; ở nhánh `every_bar`, lấy transaction/commission từ blotter rồi gọi handler của thuật toán cho bar hiện tại. Nhánh mở phiên xử lý split cho positions và open orders.[6] | Đây là trình tự của code được đọc, không phải chuẩn thời gian thực cho mọi thị trường; chưa chạy simulator, chưa xác minh đủ toàn bộ semantics order. |

**License file của hai repo tại các commit đã đọc:** Qlib có file MIT; Zipline Reloaded có file Apache License 2.0.[1][4] Đây là quan sát ở root license, không phải kết luận pháp lý, không chứng minh mọi dependency/dataset/asset có cùng license, và chưa chọn license cho VietQuant.

## Những điều có thể dùng để thiết kế tiếp

Các mục sau là **đề xuất cần kiểm chứng**, không phải quyết định đã chốt:

1. **Tách ba khái niệm:** snapshot dữ liệu, pipeline/phiên bản transform được fit, và split phục vụ đánh giá. Không coi việc đặt tên `learn`/`infer` hay chia thời gian tự đủ chống leakage.
2. **Khai báo hành vi khi thiếu dữ liệu:** đối với từng workflow, báo missing/unknown, giá trị thay thế, adjustment và hậu quả tới giả định; không mặc định missing price hay bar chứng minh thanh khoản và khả năng fill.
3. **Tách sự kiện và đồng hồ:** trace phải cho thấy thứ tự publication/availability, simulator tick, quyết định và fill; quy tắc cụ thể phụ thuộc domain profile và dữ liệu thực sự có được.
4. **Không đưa semantics một engine thành core phổ quát:** xét các dataset không gắn instrument, các thị trường có funding/order-book events và các workflow không cần simulator bên cạnh workflow cổ phiếu.
5. **Giữ dữ liệu và quyền riêng:** quyền user cung cấp dữ liệu, quyền dự án dùng/cache và quyền tái phân phối là các câu hỏi khác nhau; mã nguồn mở không tự cấp quyền dataset.

## Ca đối chứng cho việc thiết kế

Đây là input/gate được đề xuất, **chưa có test thực thi**:

- **A — Equity + revision:** một fact có effective time trước quyết định nhưng được công bố hoặc sửa sau quyết định. Thay fact/revision tương lai không được làm thay đổi observation, quyết định hay trace trước thời điểm công bố; nếu thời điểm khả dụng không biết, không khẳng định point-in-time.
- **B — Perpetual hoặc spot + event:** dữ liệu trade, order-book và funding không nhất thiết cùng khả năng; thiếu sequence hoặc thiếu loại event phải được biểu diễn tường minh. Tách cơ chế fill khỏi giả định một bar là liquidity có thể giao dịch.
- **C — Dataset không có instrument:** ví dụ chuỗi lịch sự kiện kinh tế tổng hợp; adapter không phải bịa `instrument_id` để tồn tại. Một tác vụ thực sự cần instrument phải từ chối có lý do nếu capability không có.
- **D — Chênh lệch workflow:** cùng một dataset/snapshot và transform, thay test window hay đổi tham số fit; contract phải nêu rõ phần nào được fit và thời điểm fit, không lấy dữ liệu test làm thống kê train.
- **E — Quyền:** nguồn cho phép đọc nhưng chưa xác nhận chia sẻ hoặc gửi cho AI; quyền đọc không tự cấp hai quyền kia. Đối chứng thiếu/không khớp quyền phải được từ chối trước tác động tương ứng.

A và B chỉ là các trường hợp đối chứng cho kiến trúc; không mặc định đã chọn market, nguồn hay thứ tự build đầu tiên. C, D và E là bổ sung cho thiết kế/gate, không chứng minh hành vi hiện có.

## So sánh phương án và vấn đề còn mở

| Phương án cần khảo sát tiếp | Khả năng đáng cân nhắc | Giới hạn/câu hỏi còn mở |
|---|---|---|
| Một framework làm lõi duy nhất | Tái dùng trực tiếp workflow có sẵn. | Chưa chứng minh biểu diễn được các case A–E, AI, streaming và RL; khả năng tùy biến, tính ổn định và chi phí chuyển đổi chưa đo. |
| Core contract hẹp, profile/adapter tách biệt | **Giả thuyết** có thể giữ domain semantics riêng và chọn backend theo tác vụ. | Phải chứng minh contract đủ dùng, overhead chấp nhận được, compatibility/versioning và plugin trust; hiện chưa có spike. |
| Xây mọi engine riêng | Có quyền kiểm soát thiết kế và workflow. | Chưa ước lượng được chi phí maintenance, kiểm chứng và mô hình hóa từng domain; không có bằng chứng cách này tốt hơn. |

**Chưa đủ evidence để chọn:** ngôn ngữ/runtime; engine; layout hoặc public API; storage; schema và versioning; nguồn/giấy phép dữ liệu; AI protocol/provider; RL wrapper; first validation slice; OSS license. Chưa chọn nhà cung cấp, chưa có tích hợp, hiệu năng đo, đánh giá user, chạy code hay benchmark. Danh sách ứng viên còn mở; hai framework này không đại diện toàn bộ không gian thiết kế.

## Bước kế tiếp trong M00

- Khảo sát mã nguồn ở commit và license cụ thể cho các trục còn thiếu: dữ liệu/event phi-OHLCV, reactive simulation, RL wrapper, AI tool interface và plugin boundary; đối chiếu primary documentation ở đúng phiên bản.
- Dùng những ca đối chứng ở trên để so sánh contract và ranh giới, sau đó soạn các phương án ADR, threat model và spec/plan M01 để review theo [gate M00](../MILESTONE_PROGRAM.md).
- Chỉ ghi một dataset được phép/market profile là supported sau khi có qualification và test tương ứng; research này không chứng minh support.

## Sources

[1] https://raw.githubusercontent.com/microsoft/qlib/54355232463878d2eebb91fe0ee5fa7fa1f5976c/LICENSE
    > "The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software."
[2] https://raw.githubusercontent.com/microsoft/qlib/54355232463878d2eebb91fe0ee5fa7fa1f5976c/qlib/data/dataset/handler.py
    > "Please note processed data like `self._infer` or `self._learn` are concepts different from `segments` in Qlib's `Dataset` like "train" and "test""
[3] https://raw.githubusercontent.com/microsoft/qlib/54355232463878d2eebb91fe0ee5fa7fa1f5976c/qlib/backtest/exchange.py
    > "if any $factor is missing when $close exists, trading unit rounding will be disabled"
[4] https://raw.githubusercontent.com/stefan-jansen/zipline-reloaded/b3dfc1b6cda4409506e94913b622a8c2e5e56b75/LICENSE
    > "Licensed under the Apache License, Version 2.0 (the "License");"
[5] https://raw.githubusercontent.com/stefan-jansen/zipline-reloaded/b3dfc1b6cda4409506e94913b622a8c2e5e56b75/src/zipline/data/data_portal.py
    > "The adjustment reader. This is used to apply splits, dividends, and other adjustment data to the raw data from the readers."
[6] https://raw.githubusercontent.com/stefan-jansen/zipline-reloaded/b3dfc1b6cda4409506e94913b622a8c2e5e56b75/src/zipline/gens/tradesimulation.py
    > "# handle any transactions and commissions coming out new orders
            # placed in the last bar"
