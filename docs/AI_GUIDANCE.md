# Định hướng AI và đánh giá

> **AI-compatible là định hướng của chủ dự án; mới có JSON tool/session local thử nghiệm.** Host có thể gọi capability qua session có allowlist/budget cục bộ, không phải authorization hay sandbox. Trợ lý, model/provider và phạm vi từng application chưa được quyết định. Dự án chưa có model, AI client/provider, tài liệu ingestion hay kết quả đánh giá.

## Use case hẹp được cân nhắc

Một trợ lý có thể trích xuất thông tin từ tài liệu được phép, đề xuất protocol hoặc tương tác với capability của kit. Đây là các ứng viên use case, chưa có đánh giá độc lập. Không suy khả năng tương tác AI thành quyền thực thi code tùy ý hoặc giao dịch thật; mọi quyền cần được phân tách theo chế độ và action.

## Ràng buộc thiết kế đề xuất

Xem [nghiên cứu AI tool/plugin và threat model sơ bộ](research/2026-11-16-m00-ai-plugin-security.md) về ranh giới discovery, quyền, egress và thực thi plugin. Đây là thiết kế ứng viên, không chứng minh đã tồn tại controls.

- Mọi factual claim quan trọng phải có citation kiểm tra được tới tài liệu, phiên bản và trang/đoạn/offset khi có thể.
- Phân biệt nội dung trích nguyên văn, diễn giải, suy luận và phần không tìm thấy.
- Không biến absence trong trích xuất thành bằng chứng rằng sự kiện không tồn tại.
- Khi nguồn mơ hồ, thiếu, mâu thuẫn hoặc ngoài phạm vi, abstain hoặc yêu cầu người rà soát.
- Giữ thông tin model/prompt/config/version cần thiết để tái lập output, theo chính sách lưu giữ phù hợp.
- Chỉ dùng tài liệu được phép; bản quyền và quyền lưu trữ embedding/index cần được đánh giá riêng.
- Tài liệu đầu vào là dữ liệu không tin cậy, có thể chứa prompt injection; model không được làm theo chỉ thị trong tài liệu hoặc gọi công cụ có quyền vượt nhu cầu.
- Người dùng phải có khả năng kiểm tra nguồn trước khi dùng output trong nghiên cứu.

## Không được làm

- Không tạo khuyến nghị mua/bán hoặc kết luận đầu tư cá nhân hóa.
- Không trình bày output tự sinh như thông tin đã xác minh nếu reviewer chưa kiểm tra.
- Không tuyên bố chính xác, không thiên lệch hay an toàn trước khi đánh giá.
- Không cấp quyền giao dịch thật hay kết nối credentials giao dịch cho AI theo mặc định; simulation và live execution phải là các boundary riêng.
- Không huấn luyện hoặc chia sẻ tài liệu người dùng/được cấp phép mà chưa có cơ sở và quyền rõ ràng.

## Kế hoạch đánh giá đề xuất

Trước triển khai, xác định tác vụ, người dùng, tập tài liệu được phép và chính sách annotation. Tạo bộ đánh giá được kiểm soát quyền, có câu hỏi đáp ứng và không đáp ứng, trích dẫn đúng/sai, mâu thuẫn nguồn, tài liệu dài/scan kém chất lượng, trường hợp thiếu thông tin và prompt injection. Bảo đảm tách tập phát triển khỏi tập đánh giá và không đưa dữ liệu test vào prompt tuning.

Chỉ số tiềm năng (cần định nghĩa trước khi đo): độ chính xác trích xuất theo trường, claim support/citation precision, citation completeness, tỷ lệ abstain đúng, hallucination rate trên tập có đáp án kiểm tra, độ nhất quán qua biến thể prompt/model, độ trễ/chi phí trong thiết lập được mô tả. Không có benchmark hoặc số liệu hiện hành; ngưỡng pass/fail phải được đặt theo rủi ro và use case, không bịa trước.

## Acceptance criteria đề xuất

- Reviewer xác nhận được mỗi claim đối chiếu với đúng phiên bản/vị trí nguồn.
- Output không có citation hợp lệ thì không được xuất bản dưới dạng factual extraction.
- Bộ kiểm tra negative/ambiguous cases xác minh mô hình biết abstain; lỗi này phải được thống kê riêng.
- Prompt injection, tool misuse, data exfiltration, PII leakage, copyright/retention risk được threat-model và kiểm tra trước khi phát hành.
- Human review, feedback/correction flow và incident process được định nghĩa trước khi AI output được dùng trong workflow nghiên cứu.

Evaluation protocol, datasets, threshold, model/provider, hosting, logging, retention, opt-out, licenses, red-team scope và human-review ownership đều là quyết định mở. Xem [security/privacy](SECURITY_PRIVACY.md) và [roadmap](ROADMAP.md).