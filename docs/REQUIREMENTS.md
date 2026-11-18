# Yêu cầu và tiêu chí acceptance đề xuất

> Đây là yêu cầu mục tiêu cho thiết kế/triển khai tương lai, không phải mô tả tính năng đang tồn tại. Ưu tiên và phạm vi cần được chủ dự án xác nhận.

Chủ dự án đã xác nhận mục tiêu [đa thị trường, nhiều dataset, nhiều hình thức sử dụng, AI-compatible và simulation/RL](OWNER_INTENT.md); các acceptance chi tiết bên dưới vẫn là đề xuất, không phải kết quả được kiểm thử.

## Yêu cầu chức năng

| ID | Yêu cầu đề xuất | Tiêu chí acceptance mục tiêu |
|---|---|---|
| FR-01 | Quản lý định nghĩa nguồn dữ liệu và quyền sử dụng | Nguồn do dự án tích hợp/phân phối có metadata quyền và review phù hợp; dữ liệu do user cung cấp được nhận diện và xử lý theo phạm vi/quyền user chịu trách nhiệm khai báo. Nguồn chưa rõ quyền không được mặc định phân phối. |
| FR-02 | Chuẩn hóa dữ liệu đầu vào | Mô tả schema, đơn vị, thời gian, lịch, định danh và xử lý missing/duplicate theo loại dữ liệu; phép biến đổi có phiên bản và không che giấu ngữ nghĩa bị mất. |
| FR-03 | Kiểm tra chất lượng dữ liệu | Chạy kiểm tra cấu trúc, miền giá trị, tính đầy đủ, uniqueness, thứ tự thời gian và bất thường; lỗi không bị giấu và cảnh báo được đưa vào kết quả. |
| FR-04 | Ghi provenance | Báo cáo hoặc run record liên kết được với nguồn, snapshot/version, thời điểm lấy, bước biến đổi và cấu hình sử dụng, trong giới hạn quyền dữ liệu. |
| FR-05 | Khai báo universe nghiên cứu | Có thể nêu cách chọn universe và thời điểm thành viên được biết; thiết kế phải hỗ trợ kiểm tra survivorship bias khi dữ liệu thành viên lịch sử sẵn có. |
| FR-06 | Cấu hình corporate actions | Quy tắc điều chỉnh/ghi nhận sự kiện được khai báo riêng và thể hiện trong báo cáo; không trộn series điều chỉnh và không điều chỉnh mà không chú thích. |
| FR-07 | Cấu hình backtest | Giả định thời điểm tín hiệu, thực thi, giá khớp, phí, thuế, trượt giá, thanh khoản và giới hạn phải là tường minh hoặc được báo là chưa mô hình hóa. |
| FR-08 | Tái lập kết quả | Run record đủ thông tin để tái chạy với cùng artifact dữ liệu và cấu hình trong môi trường được hỗ trợ; khác biệt do môi trường/phiên bản phải được ghi nhận. |
| FR-09 | Báo cáo nghiên cứu | Phân biệt rõ quan sát lịch sử, giả định, giới hạn dữ liệu và kết quả; không diễn đạt như lời khuyên hay bảo đảm tương lai. |
| FR-10 | AI compatibility và nghiên cứu có nguồn | AI có thể tương tác qua các capability được thiết kế; claim được trích xuất liên kết tới nguồn, phiên bản, vị trí; thiếu căn cứ thì đánh dấu hoặc abstain. Quyền và phương thức approval cụ thể cần được thiết kế. |
| FR-11 | Core và public extension contracts | Builder có thể sử dụng như dependency/framework và bổ sung adapter, domain profile hoặc thành phần nghiên cứu qua ranh giới/version được công bố. |
| FR-12 | Application dùng capability chung | Application được cung cấp có thể chạy trực tiếp và không bỏ qua validation/quyền mà library công bố; parity phụ thuộc contract được chốt. |
| FR-13 | Simulation và real-time-oriented research | Hỗ trợ mô phỏng theo input/event/clock và capability tương ứng; phân biệt historical, synthetic và streaming/paper; không coi simulation là bằng chứng live execution. |
| FR-14 | RL environment | Định nghĩa quan sát, action, reward, reset, termination/truncation, seed và nguồn theo contract; kiểm tra compatibility với framework/version được chọn. |
| FR-15 | Dataset compatibility | User chọn dữ liệu/nguồn phù hợp; từng adapter công bố schema, semantics, quyền và các giới hạn được kiểm thử, không nhận mọi dataset là đã tương thích. |

## Yêu cầu phi chức năng đề xuất

- **Reproducibility:** lưu cấu hình và tham chiếu dữ liệu có thể xác định chính xác; cơ chế snapshot/version cụ thể cần quyết định.
- **Auditability:** có thể truy nguyên biến đổi và quyết định xử lý dữ liệu quan trọng.
- **Data safety:** không để artifact nghiên cứu vô tình chứa token, dữ liệu cá nhân hoặc dữ liệu nguồn bị cấm chia sẻ.
- **Portability:** ưu tiên thiết kế có thể chạy cục bộ và không bắt buộc gửi dữ liệu người dùng ra dịch vụ bên ngoài; cách triển khai chưa được chọn.
- **Clarity:** báo cáo phải giúp nhận ra rủi ro look-ahead, survivorship, missing data và giả định chi phí.
- **Maintainability:** schema và quy tắc có phiên bản; thay đổi phá vỡ tương thích cần được thông báo và di trú có kiểm soát.
- **Accessibility of claims:** không công bố benchmark hay cam kết hiệu năng cho đến khi có phương pháp đo, dữ liệu và kết quả kiểm tra được.

## Acceptance gate trước khi có tích hợp nguồn

1. Quyền truy cập, lưu trữ, biến đổi, cache, xuất kết quả và tái phân phối được xem xét cho từng nguồn.
2. Schema và semantics được mô tả trước khi viết adapter.
3. Có bộ kiểm tra chất lượng với lỗi/cảnh báo nhìn thấy được; chính sách lỗi chưa chốt cần được quyết định theo loại vấn đề.
4. Có provenance tối thiểu mà không làm lộ thông tin bí mật hoặc vi phạm điều khoản.
5. Có dữ liệu thử nghiệm được phép sử dụng; không dùng dữ liệu thật không rõ quyền làm fixture.

## Acceptance gate nghiên cứu/backtest đề xuất

- Có thể giải thích thời điểm mỗi tín hiệu được hình thành và khi nào giả định lệnh được thực hiện.
- Universe và corporate actions được ghi nhận; dữ liệu tương lai không rò vào quyết định quá khứ.
- Chi phí, thuế, slippage, liquidity/market impact được khai báo hoặc nêu rõ là chưa mô hình hóa.
- Báo cáo chỉ số không che giấu khoảng thời gian, thiếu dữ liệu, cấu hình hay giới hạn.
- Kiểm tra phương pháp có cả ví dụ dương và tình huống bất lợi; yêu cầu kiểm thử cụ thể sẽ được thiết kế sau khi chọn stack.

## Blockers và phụ thuộc

- Xác nhận nhu cầu thực tế và workflow đầu tiên của nhóm researcher/builder đã được owner chỉ định.
- Chọn nguồn dữ liệu, có xác nhận quyền dùng/tái phân phối và điều kiện lưu trữ.
- Chọn phạm vi thị trường, tài sản, tần suất và schema ban đầu.
- Chốt định nghĩa corporate actions, lịch giao dịch và chi phí có thể hỗ trợ.
- Chọn mô hình giấy phép cho phần mềm và xử lý dữ liệu người dùng đóng góp.
- Chọn kiến trúc lưu trữ, run identity và phạm vi tái lập.

Chưa có các acceptance gate nào được chạy; xem [trạng thái](STATUS.md) và [quyết định mở](OPEN_DECISIONS.md).

Ma trận đề xuất từ FR/NFR đến công việc milestone và verification scenario nằm ở [chương trình milestone](MILESTONE_PROGRAM.md); mapping không chứng minh implementation hoặc test đã chạy.
