# Kiến trúc đề xuất

> Sơ đồ/ranh giới dưới đây là hướng thiết kế ban đầu. Hiện có CLI `doctor`, capability, identity và lựa chọn revision in-memory thử nghiệm; chưa có schema dữ liệu đầy đủ hay các thành phần research mô tả bên dưới. Xem [STATUS](STATUS.md).

> **Ranh giới phạm vi:** Mục tiêu của chủ dự án là research kit đa thị trường với core, library/framework, application, AI compatibility, simulation và RL. Pipeline cổ phiếu dưới đây là một ví dụ lịch sử, không phải pipeline bắt buộc hay mô hình core duy nhất. Xem [hướng nghiên cứu đa thị trường](research/2026-11-16-multi-market-research-agenda.md) và [yêu cầu của owner](OWNER_INTENT.md).

> [Dự thảo kiến trúc M00 đa market](DESIGN_M00_ARCHITECTURE.md) tổng hợp các ranh giới và ca đối chứng mới hơn để review; cả hai tài liệu đều chưa được phê duyệt. Owner đã trực tiếp yêu cầu tiếp tục implementation theo roadmap, không suy đó là approval spec.

## Nguyên tắc

- Pipeline đơn hướng và có thể quan sát: nguồn → ingestion → vùng dữ liệu thô (nếu được phép) → chuẩn hóa → validation → tập dữ liệu nghiên cứu → phân tích/backtest → báo cáo.
- Metadata/provenance đi theo dữ liệu; không chỉ ghi log rời rạc.
- Tách adapter nguồn khỏi schema chuẩn hóa để có thể thay thế nguồn mà không thay đổi ngầm ý nghĩa dữ liệu.
- Giữ nguyên khả năng phân biệt giá thô, giá điều chỉnh và dữ liệu đã biến đổi; không mặc định một loại đúng cho mọi mục đích.
- Lưu cấu hình nghiên cứu và giả định cùng kết quả.
- Mỗi lớp có thể báo lỗi/cảnh báo và nguồn gốc; không âm thầm thay missing values.
- Ưu tiên kiến trúc tối giản cho MVP; lựa chọn ngôn ngữ, storage, orchestration và giao diện còn mở.

## Luồng tham khảo

```text
Nguồn được duyệt
      │ (quyền + metadata nguồn)
      ▼
Adapter ingestion ──► vùng raw/versioned (chỉ khi quyền cho phép)
      │                         │
      └──────────────► chuẩn hóa + corporate-action policy
                                  │
                                  ▼
                         validation / quality report
                                  │
                                  ▼
                dataset snapshot + provenance manifest
                                  │
                                  ▼
                 nghiên cứu / backtest có cấu hình
                                  │
                                  ▼
           report + run manifest + giới hạn diễn giải
```

Đây là sơ đồ đề xuất, không biểu thị code hoặc luồng đã hoạt động.

## Ranh giới thành phần mục tiêu

1. **Source registry:** định danh nguồn, điều khoản, quyền, giới hạn lưu/xuất và lần rà soát.
2. **Ingestion adapters:** chuyển dữ liệu từ nguồn hợp pháp vào định dạng đầu vào có kiểm soát; adapter chưa được chọn hoặc viết.
3. **Canonical data model:** biểu diễn dữ liệu thị trường và reference data; trường cụ thể phụ thuộc vào phạm vi nguồn.
4. **Quality & validation:** kiểm tra schema, timestamp, duplicate, missingness và các bất biến phù hợp dữ liệu.
5. **Corporate-action processing:** chính sách độc lập, có phiên bản; lưu khả năng truy về input và output.
6. **Research/backtest engine:** chạy logic nghiên cứu trên dữ liệu đã chốt, nhận cấu hình chi phí và thời điểm thông tin tường minh.
7. **Run/provenance manifest:** ghi tham chiếu dữ liệu, cấu hình, phiên bản công cụ/môi trường nếu khả thi, thời điểm tạo và cảnh báo.
8. **Reporting:** xuất kết quả, phương pháp, quality warnings và giới hạn; thiết kế để không tạo hàm ý tư vấn.
9. **AI research assistant (phạm vi còn mở):** ranh giới riêng, đọc tài liệu được phép; đề xuất protocol hoặc claim kèm nguồn, người dùng duyệt và hệ xác định được kiểm tra trước khi thực thi. Chưa quyết định có nằm trong MVP.

## Ranh giới tin cậy

- Dữ liệu ngoài, tài liệu tải về, notebook hoặc script do người dùng cung cấp được coi là input không tin cậy.
- Secrets và thông tin xác thực của nhà cung cấp không được ghi vào artifact hoặc log.
- Nội dung báo cáo/tài liệu có thể chứa prompt injection; pipeline AI tương lai không được coi tài liệu là chỉ thị hệ thống.
- Artifact phân phối không được nhúng raw data nếu quyền cấp phép chưa xác nhận.

## Hợp đồng dữ liệu cần chốt trước implementation

- Định danh instrument khi domain cần; timestamp, timezone và calendar/session semantics khi phù hợp. Dataset hoặc event không có instrument không được buộc bịa định danh.
- Đơn vị, precision, trạng thái missing và cách biểu diễn sửa đổi/backfill.
- Giá/khối lượng raw hay adjusted và liên hệ corporate actions.
- Versioning/snapshot, checksum hoặc cách nhận dạng artifact trong phạm vi quyền.
- Idempotency khi ingest lặp, xử lý partial failure và thay đổi nguồn.
- Chính sách dữ liệu lỗi: chặn, cảnh báo hay quarantine theo loại.

Không có schema hay API contract hiện hành. Các lựa chọn trên cần thành quyết định có phiên bản trước khi coi là hợp đồng.

## AI — ranh giới và quyết định mở

Có thể đánh giá trợ lý AI như một client đọc tài liệu và nguồn có phép, nhưng không gắn trực tiếp vào hành động đầu tư. Mô hình phải được cách ly khỏi secrets, không thực thi nội dung tài liệu, giữ citation mapping và cho phép người dùng kiểm tra đầu ra. Thời điểm đưa AI vào MVP còn mở; xem [nghiên cứu mới](research/2026-11-16-vietquant-research-kit-build.md), [AI guidance](AI_GUIDANCE.md) và [security/privacy](SECURITY_PRIVACY.md).
