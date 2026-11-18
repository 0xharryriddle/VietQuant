# Dữ liệu, provenance và quyền sử dụng

> Chưa chọn hay tích hợp nguồn dữ liệu nào. Phần này đặt ra nguyên tắc và câu hỏi cần giải quyết, không xác nhận quyền hoặc điều khoản của bất kỳ nhà cung cấp cụ thể nào.

> **Phạm vi đa thị trường:** Chủ dự án muốn user tự chọn dữ liệu theo mục đích và kit mở rộng tương thích nhiều dataset. Nguồn do dự án phân phối/tích hợp và dữ liệu riêng do user cung cấp là hai trường hợp khác nhau; không đặt mọi nguồn của user dưới một danh sách nhà cung cấp tập trung. Mọi adapter phải công bố chính xác phạm vi đã kiểm thử và quyền còn thuộc user/nguồn; xem [OWNER_INTENT](OWNER_INTENT.md).

## Nguyên tắc quyền dữ liệu

- Đánh giá quyền trước khi tải tự động, lưu trữ, cache, biến đổi, dùng trong benchmark, chia sẻ hoặc phân phối dữ liệu.
- Không suy ra quyền tái sử dụng từ việc một trang hay tệp có thể xem công khai.
- Phân biệt quyền sử dụng nội bộ, phân tích, tạo dẫn xuất, trích dẫn, chia sẻ artifact và tái phân phối raw data.
- Kiểm tra điều khoản, yêu cầu ghi nguồn, giới hạn người dùng/vùng lãnh thổ/thời hạn, hạn chế scraping/API và quy tắc xóa.
- Nếu không rõ, dừng tích hợp/phân phối và ghi nhận blocker để xin xác nhận pháp lý/chủ nguồn.
- Không đưa nội dung bị hạn chế vào test fixture, ví dụ tài liệu, CI artifact hay model training nếu chưa được phép.

Đây là quy tắc dự kiến của dự án; chưa có review pháp lý hoặc nguồn được duyệt.

## Source registry đề xuất

Mỗi nguồn được đánh giá nên có hồ sơ tối thiểu:

| Trường | Ý nghĩa |
|---|---|
| `source_id` | Định danh nội bộ ổn định; chưa định nghĩa format. |
| Chủ nguồn / URL hoặc kênh truy cập | Bên cung cấp và cách truy cập đã được kiểm chứng. |
| Dataset/scope | Loại tài sản, trường dữ liệu, định danh, thị trường và khoảng thời gian. |
| Legal basis / terms | Điều khoản/quyền được rà soát, ngày/phiên bản và người xác nhận. |
| Allowed operations | Lấy, lưu, cache, biến đổi, dùng nghiên cứu, xuất báo cáo, chia sẻ hoặc tái phân phối. |
| Restrictions | Giới hạn tần suất, thời hạn, attribution, vùng, người dùng, xóa. |
| Provenance mode | Metadata/ID/checksum/trích dẫn nào được phép lưu. |
| Review state | Chưa rà soát, đang làm rõ, được duyệt có điều kiện, không được dùng. |

Đây là mẫu khái niệm, không phải schema đã implement. Không được ghi credential vào registry công khai.

## Provenance đề xuất

Run/report manifest nên ghi được, nếu quyền cho phép:

- source ID và nhận diện dataset/snapshot; thời điểm lấy hoặc cập nhật;
- vùng thời gian, universe và các bộ lọc;
- phiên bản schema/normalization và market-specific policy tương ứng, ví dụ corporate action hoặc funding;
- quality checks, cảnh báo, lỗi và chính sách xử lý;
- cấu hình nghiên cứu, phí, giả định thực thi và phiên bản công cụ;
- liên kết đến artifact được phép, checksum hoặc identifier thích hợp;
- hạn chế chia sẻ, thời điểm hết hạn/xóa và attribution cần thiết.

Checksum giúp kiểm tra tính toàn vẹn nhưng không chứng minh nguồn, tính đúng hay quyền sử dụng. Nếu raw data không được phép lưu hoặc chia sẻ, manifest phải dùng reference/metadata ở mức được cấp phép, không sao chép nội dung bị hạn chế.

## Chất lượng và sửa đổi dữ liệu

Validation đề xuất cần phát hiện cấu trúc sai, thiếu timestamp, duplicate, giá trị ngoài miền hợp lý, khoảng trống phiên, đơn vị không nhất quán và thay đổi nguồn. Ngưỡng/định nghĩa không được tự bịa: chúng phụ thuộc schema, thị trường, tần suất và nguồn. Backfill hoặc correction cần được biểu thị như một phiên bản/sự kiện thay đổi thay vì lặng lẽ ghi đè lịch sử nghiên cứu.

[Research point-in-time và stream recovery](research/2026-11-16-m00-point-in-time-events.md) đưa ra ví dụ đối chứng và test đề xuất cho granularity, revision, quyền theo thao tác và gap; không phải adapter hay data-rights assessment đã hoàn tất.

## Rủi ro phân tích

- **Look-ahead:** sử dụng dữ liệu/corporate action/chỉ số tài chính trước thời điểm chúng sẵn có.
- **Survivorship:** chỉ giữ chứng khoán còn tồn tại hoặc đang được niêm yết.
- **Restatement/revision:** dùng dữ liệu đã hiệu chỉnh mà không biết trạng thái lịch sử lúc đó.
- **Corporate actions:** phân phối, chia/gộp, quyền mua, hủy niêm yết hoặc sự kiện khác có thể tác động giá/return; semantics và nguồn cần xác nhận.
- **Calendar/identifier drift:** thay mã, lịch giao dịch, phiên và múi giờ có thể gây ghép nối sai.

Không có nguồn hay snapshot lịch sử nào hiện được xác nhận để xử lý các rủi ro này.

## Điều kiện trước khi duyệt nguồn

1. Xác định điều khoản và phạm vi quyền truy cập, lưu, biến đổi, sử dụng và phân phối.
2. Xác định chủ thể phải chấp thuận; cần tư vấn pháp lý khi điều khoản mơ hồ.
3. Mô tả các trường/schema và độ trễ/correction semantics được xác minh từ tài liệu nguồn.
4. Xây kế hoạch xử lý credential, rate/usage restrictions và xóa dữ liệu.
5. Chỉ sau đó mới định nghĩa adapter và acceptance tests phù hợp; hiện chưa có tests.

Xem [quyết định mở](OPEN_DECISIONS.md) để theo dõi lựa chọn chưa chốt.
