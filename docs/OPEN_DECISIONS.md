# Quyết định mở và blockers

> Chủ dự án đã xác nhận định hướng open-source, researcher/builder, khả năng mở rộng nhiều market/dataset, library/framework/application, AI compatibility và simulation/RL. Các lựa chọn thiết kế/cụ thể hóa dưới đây vẫn mở; không tự coi định hướng là phê duyệt kiến trúc. Xem [OWNER_INTENT](OWNER_INTENT.md).

Vòng [nghiên cứu cổ phiếu Việt Nam](research/2026-11-16-vietquant-research-kit-build.md) là case lịch sử; [agenda đa thị trường](research/2026-11-16-multi-market-research-agenda.md) nêu các trục cần nghiên cứu tiếp. Không khóa sản phẩm vào một sàn, market, dataset hay giao diện chỉ vì chọn một lát cắt kiểm chứng đầu tiên.

## Quyết định cần có trước MVP

| ID | Câu hỏi | Vì sao cần quyết định | Block nếu chưa chốt |
|---|---|---|---|
| D-01 | Workflow và người dùng thực tế đầu tiên trong nhóm researcher/builder là ai, giả thuyết vấn đề có đúng không? | Đối tượng hướng tới đã được owner xác nhận; cần validation sử dụng độc lập. | Không tuyên bố nhu cầu/adoption đã xác minh. |
| D-02 | Những market, dataset, tác vụ và tần suất nào là lát cắt kiểm chứng đầu tiên? | Tầm nhìn nhiều market được xác nhận; từng profile có semantics khác nhau. | Không khẳng định hỗ trợ profile chưa kiểm chứng; không thu hẹp tầm nhìn. |
| D-03 | Với từng nguồn/adapter hoặc dữ liệu user cung cấp, ai xác nhận quyền nào? | Quyết định ingestion, lưu, cache, AI processing, chia sẻ và xóa; user chọn theo mục đích. | Không phân phối hoặc tích hợp nguồn cụ thể khi quyền chưa rõ. |
| D-04 | Phần mềm dùng license nào? Cách tách license/code khỏi dữ liệu? | Ảnh hưởng đóng góp và phân phối. | Không phát hành như mã nguồn mở với license chưa rõ. |
| D-05 | Giá raw/adjusted, corporate actions, lịch và identifier semantics nào được hỗ trợ? | Tránh sai lệch hoặc trộn dữ liệu không tương thích. | Không xác định kết quả return/backtest. |
| D-06 | Mô hình phí, thuế, slippage, thanh khoản và execution timing nào có thể mô hình hóa? | Ảnh hưởng đáng kể tới kết quả giả lập. | Không diễn giải kết quả như khả năng thực thi. |
| D-07 | Cơ chế snapshot/version/provenance nào khả thi và tuân quyền? | Cần cho tái lập, audit và correction. | Không thể xác nhận reproducibility. |
| D-08 | Stack triển khai, storage và hình thức giao diện nào phù hợp? | Tác động portability, maintenance và người dùng. M01 tạm dùng Python/uv; stack core/engine dài hạn chưa chốt. | Không coi stack foundation tạm thời là quyết định cuối cho mọi subsystem. |
| D-09 | Dữ liệu người dùng được lưu/log/telemetry ra sao? Có remote service không? | Privacy và security phụ thuộc deployment. | Không bật telemetry/remote processing. |
| D-10 | AI compatibility được cung cấp qua protocol/capability nào; use case, mức quyền và provider/local model nào? | AI tương tác với kit là định hướng đã xác nhận; phương án kỹ thuật còn mở. | Không tuyên bố tích hợp hay cấp quyền chưa thiết kế/kiểm thử. |
| D-11 | AI evaluation dataset, citation quality, abstention và release threshold ra sao? | Tránh output không có căn cứ. | Không tuyên bố AI readiness/accuracy. |
| D-12 | Ai chịu trách nhiệm review phương pháp, quyền dữ liệu và security? | Làm rõ ownership và quy trình phát hành. | Không thể phê duyệt nguồn/tranche phát hành. |
| D-13 | Core, public protocol và domain profiles chia ranh giới/versioning ra sao? | Cần mở rộng được mà không áp semantics một market lên tất cả. | Không khóa API hoặc tuyên bố compatibility. |
| D-14 | Simulation, streaming/paper và RL environment dùng clock, event, action, reward và termination semantics nào? | Owner yêu cầu simulation phục vụ real-time và environment RL; live execution chưa được duyệt. | Không tuyên bố simulator/RL tương thích hoặc live-ready. |
| D-15 | Library/framework, bundled applications và AI interface chia sẻ capability, lifecycle, quyền và errors ra sao? | Đảm bảo builder tùy biến và app không bỏ qua hợp đồng. | Không công bố extension API hay app parity. |

## Blockers hiện tại

1. Đối tượng mục tiêu do owner xác nhận là researcher/builder; không có user research độc lập hay validation vấn đề.
2. Không có nguồn dữ liệu được chọn hoặc quyền sử dụng/tái phân phối đã xác nhận.
3. Có foundation và workflow CSV/as-of, report, split, observation replay thử nghiệm; chưa có schema domain đầy đủ, backtest engine, release channel hoặc provider integration. Availability do caller cung cấp, không được xác minh độc lập.
4. Chưa xác định license, MVP boundary, storage/provenance mechanism, corporate-action policy hay cost model.
5. Chưa có đánh giá AI, security/privacy audit hoặc benchmark.

## Decision record format đề xuất

Khi một mục được quyết định, ghi: ID, ngày, người/nhóm phê duyệt, lựa chọn, phương án đã cân nhắc, rationale/evidence, hệ quả, rủi ro, trạng thái và điều kiện xem xét lại. Cập nhật roadmap và status liên quan. Không gán owner hoặc ngày giả định.
