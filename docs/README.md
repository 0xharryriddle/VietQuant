# VietQuant Research Kit — tài liệu dự án

> **Trạng thái:** M00–M10 có các lát cắt đang tiến hành; có research, simulation và local tool thử nghiệm. Chưa có tích hợp provider, historical backtest engine hay AI provider; thiết kế vẫn cần review.

Chủ dự án định hướng VietQuant Research Kit là bộ công cụ mã nguồn mở cho researcher và builder, có core, library/framework, application chạy sẵn và khả năng tương tác qua AI; mục tiêu dài hạn là mở rộng nhiều thị trường, tác vụ và dataset, bao gồm simulation và môi trường RL. Xem [định hướng đã xác nhận](OWNER_INTENT.md). Chưa có user research độc lập hoặc tích hợp provider; profile lịch và ví dụ CSV là giả định tổng hợp, không chứng minh venue thực.

## Đọc theo chủ đề

- [Định hướng do chủ dự án cung cấp](OWNER_INTENT.md)
- [Sản phẩm, mục tiêu và giới hạn](PRODUCT.md)
- [Yêu cầu và tiêu chí acceptance đề xuất](REQUIREMENTS.md)
- [Kiến trúc đề xuất](ARCHITECTURE.md)
- [M00: phương án kiến trúc đa market để review](DESIGN_M00_ARCHITECTURE.md)
- [Dữ liệu, provenance và quyền sử dụng](DATA_GOVERNANCE.md)
- [Phương pháp nghiên cứu và backtest](METHODOLOGY.md)
- [Nghiên cứu hướng xây Research Kit — từng phần](research/2026-11-16-vietquant-research-kit-build.md)
- [Hướng nghiên cứu kiến trúc đa thị trường](research/2026-11-16-multi-market-research-agenda.md)
- [M00: đối chiếu Qlib và Zipline tại commit cố định — nghiên cứu từng phần](research/2026-11-16-m00-reference-study-01.md)
- [M00: nghiên cứu RL environment tại commit Gymnasium cố định](research/2026-11-16-m00-rl-environment-study.md)
- [M00: replay và event-driven simulation tại commit ABIDES cố định](research/2026-11-16-m00-event-driven-simulation.md)
- [M00: point-in-time, revisions và stream recovery — research đối chứng](research/2026-11-16-m00-point-in-time-events.md)
- [M00: AI tool, plugin và threat model sơ bộ](research/2026-11-16-m00-ai-plugin-security.md)
- [M00: experiment tracking, provenance và tái lập — nghiên cứu từng phần](research/2026-11-17-m00-experiment-provenance.md)
- [M01: review hẹp execution guard sau sửa](reviews/2026-11-17-m01-execution-guard-review.md)
- [M02: review capability và wheel checker](reviews/2026-11-17-m02-first-slice-review.md)
- [Kế hoạch M01 foundation đang thực hiện](PLAN_M01_FOUNDATION.md)
- [M02: lát cắt capability assessment thử nghiệm](PLAN_M02_FIRST_SLICE.md)
- [Dự thảo đặc tả M01 foundation — chưa review/phê duyệt](SPEC_M01_FOUNDATION.md)
- [Định hướng AI và đánh giá](AI_GUIDANCE.md)
- [Security và privacy](SECURITY_PRIVACY.md)
- [Chương trình milestone, tasks và kiểm thử — các lát cắt M00–M10 đang tiến hành](MILESTONE_PROGRAM.md)
- [Roadmap tranche lịch sử](ROADMAP.md)
- [Trạng thái hiện tại](STATUS.md) · [STATUS.json](STATUS.json)
- [Hướng dẫn đóng góp](CONTRIBUTING.md)
- [Thuật ngữ](GLOSSARY.md)
- [Quyết định mở và blockers](OPEN_DECISIONS.md)

## Thứ tự ưu tiên khi tài liệu bất đồng

1. Yêu cầu và phạm vi do người dùng/chủ dự án xác nhận gần nhất.
2. `OWNER_INTENT.md` ghi lại yêu cầu gần nhất; không tự biến nó thành phê duyệt thiết kế/implementation.
3. `STATUS.md` và `STATUS.json` cho hiện trạng đã quan sát; đối chiếu claim với code và kết quả test thực tế.
4. `OPEN_DECISIONS.md` cho các lựa chọn chưa chốt.
5. Cấu trúc và ý chính roadmap M00–M12 đã được chủ dự án chấp thuận; chi tiết sản phẩm, kiến trúc, phương pháp, specs và implementation plans vẫn là đề xuất. Nghiên cứu cổ phiếu Việt Nam cũ chỉ là một case.

## Quy ước đọc

- **Đã quan sát:** chỉ điều kiểm tra được trong repo tại thời điểm ghi trạng thái.
- **Đề xuất:** thiết kế hoặc hướng làm được đề nghị để thảo luận.
- **Giả định:** giả thuyết cần kiểm chứng, không xem là sự thật.
- **Blocker:** điều kiện chưa được giải quyết có thể ngăn xây dựng hoặc phát hành an toàn.
- Các acceptance criteria ở đây là điều kiện mục tiêu cho các tranche tương lai; chúng chưa được thực thi hoặc xác nhận.

CLI `vietquant doctor` chỉ kiểm tra thông tin runtime; hướng dẫn các workflow local, gồm research và backtest giả định trên input do caller cung cấp, nằm ở [README gốc](../README.md). Đã chạy backtest với fixture tổng hợp; chưa có benchmark hiệu năng, provider/feed thực, user validation hay evidence hiệu quả strategy. Chưa chọn giấy phép phần mềm hoặc quyền tái phân phối dữ liệu; xem [quyết định mở](OPEN_DECISIONS.md).
