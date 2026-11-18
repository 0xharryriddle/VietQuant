# Sản phẩm, mục tiêu và giới hạn

> **Định hướng được chủ dự án xác nhận; thiết kế và implementation chưa được phê duyệt.** Xem [yêu cầu nguồn](OWNER_INTENT.md). Chưa có user research độc lập hoặc mã sản phẩm.

## Tóm tắt

VietQuant Research Kit hướng tới một bộ công cụ mã nguồn mở cho researcher và builder tự chọn thị trường, dataset, phương pháp và tác vụ của mình. Người dùng có thể dùng core như thư viện/framework hoặc dependency, xây application riêng, chạy các application được cung cấp và tương tác qua AI. Mục tiêu mở rộng gồm phân tích, nghiên cứu chiến lược, simulation cho tác vụ real-time và môi trường reinforcement learning (RL). Đây là **phạm vi tầm nhìn**, không phải danh sách tính năng hay dataset đã hoạt động.

## Vấn đề giả định

**Giả thuyết:** nghiên cứu đa thị trường khó kết hợp và tái lập khi dữ liệu khác schema/nguồn, sự kiện có thời điểm khả dụng khác nhau, hoặc mô hình mô phỏng và chi phí không được ghi rõ. Đối tượng hướng tới đã được chủ dự án xác nhận là researcher/builder; chưa có bằng chứng độc lập về mức độ phổ biến của vấn đề, nhu cầu hay giải pháp họ đang dùng.

### Cần kiểm chứng trước khi đóng khung sản phẩm

- Trong nhóm researcher/builder, workflow và người dùng thực tế đầu tiên nào phù hợp để kiểm chứng?
- Họ có quyền hợp pháp với dữ liệu nào và có thể chia sẻ artifact nào?
- Phần nào của quy trình hiện gây tốn thời gian hoặc sai lệch đáng kể?
- Dataset, thị trường, loại tài sản và tần suất nào cần dùng làm lát cắt kiểm chứng đầu tiên?
- Các ứng dụng, API và khả năng AI/RL nào người dùng thực sự có thể sử dụng và mở rộng?

## Tầm nhìn đề xuất

Cung cấp các khối nghiên cứu có thể kết hợp từ dữ liệu đầu vào đến kết quả: nguồn và quyền được ghi nhận; dữ liệu được chuẩn hóa kèm cảnh báo nhưng không bị ép mất ngữ nghĩa; market profile và giả định là tường minh; simulation và RL dùng cùng các hợp đồng phù hợp; kết quả đi cùng cấu hình, phiên bản dữ liệu và giới hạn diễn giải. Điều kiện kiểm chứng một lát cắt không thu hẹp tầm nhìn sang một market.

## Nguyên tắc sản phẩm

1. **Tái lập trước tiện lợi:** mỗi kết quả cần gắn với cấu hình và danh tính dữ liệu rõ ràng.
2. **Provenance trước độ phủ:** chỉ tích hợp nguồn sau khi đánh giá quyền sử dụng và khả năng truy nguyên.
3. **Thiếu dữ liệu phải hiện ra:** không lấp im lặng bằng giá trị đoán hoặc mặc định ẩn.
4. **Phương pháp minh bạch:** nêu rõ universe, thời điểm biết thông tin, corporate actions, phí và giả định khớp lệnh.
5. **Công cụ nghiên cứu, không phải lời khuyên:** người dùng chịu trách nhiệm đánh giá và diễn giải kết quả.
6. **AI không thay chứng cứ:** mọi trích xuất phải dẫn về nguồn; nội dung máy sinh không được trình bày như dữ kiện đã kiểm chứng.

## Non-goals

- Không cung cấp khuyến nghị mua/bán, chấm điểm cá nhân hóa hay tư vấn đầu tư.
- Chưa yêu cầu hay cho phép tích hợp đặt lệnh thật, quản lý tài sản hoặc thực hiện quyết định thay người dùng; simulation/real-time data không đồng nghĩa live execution. Nếu sau này có đề xuất live execution, cần phạm vi, bảo mật và phê duyệt riêng.
- Không hứa tạo lợi nhuận, tìm alpha, dự báo đúng hay vượt benchmark.
- Không né paywall, điều khoản sử dụng, DRM hoặc hạn chế truy cập; không mặc định dữ liệu công khai được phép sao chép/tái phân phối.
- Không coi backtest là bằng chứng về kết quả tương lai.
- AI không được tự xác minh sự thật nếu không có trích dẫn nguồn có thể kiểm tra.

## Phạm vi năng lực mục tiêu (chưa có)

- Khả năng nhập và kết nối các nguồn/dataset theo mục đích người dùng và trong phạm vi quyền của từng nguồn.
- Protocol cho dữ liệu, định danh, thời gian, đơn vị và ngữ nghĩa; market profile/adapter bổ sung các quy tắc chuyên biệt.
- Validation, báo cáo lỗi/cảnh báo và lineage dữ liệu.
- Nghiên cứu lịch sử và backtest có cấu hình tái lập, báo cáo giả định và giới hạn.
- Simulation phù hợp tác vụ streaming/real-time và environment RL với quan sát, hành động và reward được định nghĩa rõ.
- Thư viện/framework có extension points; application chạy sẵn và tích hợp AI sử dụng các capability công khai thay vì đường logic riêng khó kiểm chứng.
- Xuất artifact báo cáo tự mô tả, có thể đối chiếu với nguồn dữ liệu được cấp phép.
- AI compatibility là yêu cầu định hướng; trợ lý lập protocol, trích xuất thông tin hay giao diện cụ thể vẫn cần thiết kế và đánh giá. Chỉ dùng khi có quyền, quy trình đánh giá và kiểm soát rủi ro phù hợp.

## Tiêu chí chấp nhận sản phẩm đề xuất

Một tranche nghiên cứu chỉ nên được xem là sẵn sàng khi người đánh giá có thể xác định input, phiên bản dữ liệu, cấu hình, phương pháp, giả định và output; các thiếu hụt/giới hạn nổi bật; và không có diễn đạt biến kết quả quá khứ thành cam kết hoặc khuyến nghị. Đây là tiêu chí thiết kế, chưa có triển khai để kiểm chứng.
