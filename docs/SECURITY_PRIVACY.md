# Security và privacy

> Đây là baseline chính sách đề xuất cho dự án chưa triển khai. Chưa có threat model được phê duyệt, security controls, audit hay kiểm thử bảo mật.

> [Threat model sơ bộ cho AI/plugin](research/2026-11-16-m00-ai-plugin-security.md) mô tả luồng ứng viên và test cần có; mọi control trong đó vẫn là đề xuất, không phải bằng chứng đã triển khai.

## Mục tiêu

- Bảo vệ credentials, dữ liệu người dùng và tài liệu nghiên cứu.
- Hạn chế lưu và truyền dữ liệu tới mức cần thiết.
- Không để nội dung bên ngoài kích hoạt hành động hoặc tiết lộ dữ liệu.
- Không nhầm provenance/integrity checks với tính đúng đắn hoặc quyền sử dụng.
- Báo cáo security posture trung thực; không tự nhận secure/compliant.

## Tài sản và mối đe dọa cần xem xét

| Tài sản | Mối đe dọa ví dụ | Biện pháp mục tiêu cần thiết |
|---|---|---|
| API keys/credentials | Commit, log hoặc artifact làm lộ secrets | Secret handling, redaction, least privilege, rotation/revocation. |
| Raw/derived market data | Phân phối trái quyền hoặc rò rỉ | Phân loại quyền, lưu trữ hạn chế, export review, retention/deletion. |
| User research/config | Lộ chiến lược, mã hoặc dữ liệu riêng | Mặc định cục bộ nếu có thể; xác định rõ remote service và quyền truy cập. |
| Research report | Output bị sửa hoặc trình bày thiếu cảnh báo | Provenance, versioning/integrity metadata, giới hạn và phương pháp hiển thị. |
| Tài liệu đầu vào AI (tương lai) | Prompt injection, malware, nội dung độc hại | Parsing sandbox, không thực thi chỉ thị trong tài liệu, quyền tối thiểu, citation/review. |
| Dependency/build chain | Package độc hại, artifact bị thay đổi | Dependency pinning/review, nguồn artifact, build/release hygiene khi có build system. |

Các rủi ro trên là threat candidates, chưa phải bằng chứng đã tồn tại trong một implementation.

## Chính sách đề xuất

- Không ghi secrets, token hay dữ liệu cá nhân không cần thiết vào repo, log, report hoặc bug report.
- Nếu xuất hiện credential nghi bị lộ: thu hồi/rotate qua chủ thể được phép, rà soát phạm vi truy cập và làm sạch bản sao cần thiết; không coi việc xóa khỏi file hiện tại là đã thu hồi.
- Chọn retention và xóa dữ liệu theo quyền, mục đích, user choice và yêu cầu áp dụng; hiện chưa đặt thời hạn.
- Nếu có dịch vụ bên ngoài/AI provider, công bố loại dữ liệu gửi đi, mục đích, retention, training-use policy và lựa chọn opt-out trước khi dùng.
- Không thu thập dữ liệu cá nhân nếu không cần; cần phân loại và đánh giá privacy trước khi hỗ trợ use case liên quan.
- Tách data access khỏi quyền chạy code; đầu vào không tin cậy không được có quyền gọi lệnh tùy ý.
- Artifact chia sẻ phải được kiểm tra metadata/secret và quyền dữ liệu trước khi phát hành.
- Có quy trình tiếp nhận và xử lý vulnerability report trước khi tuyên bố kênh hỗ trợ.

## AI-specific security

Nếu trợ lý AI được xem xét, nó phải hoạt động với quyền tối thiểu, không được truy cập credentials giao dịch hay thực hiện lệnh/giao dịch. Tài liệu được phân tích là dữ liệu không tin cậy. Citation phải được kiểm tra tách biệt với nội dung model; model confidence không thay kiểm chứng. Ghi log cần tránh lưu toàn bộ tài liệu/câu hỏi nếu retention chưa được chấp thuận.

## Acceptance criteria trước khi phát hành

1. Có threat model gắn với các luồng dữ liệu/thành phần thực tế.
2. Có thiết kế secrets, logging, storage, retention, deletion và quyền truy cập.
3. Có cơ chế xử lý vulnerability report và release integrity phù hợp với cách phân phối.
4. Có kiểm tra rò rỉ secret/privacy/data-rights trên artifact phát hành.
5. Với AI: có adversarial evaluation cho prompt injection/data exfiltration, human review và provider/retention disclosure.

Chưa có acceptance nào được kiểm thử. Câu hỏi về deployment, telemetry, AI provider, privacy jurisdiction và disclosure process nằm trong [quyết định mở](OPEN_DECISIONS.md).