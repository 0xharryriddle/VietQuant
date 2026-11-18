# Roadmap đề xuất

> **LỊCH SỬ — KHÔNG DÙNG CÁC TRANCHE BÊN DƯỚI LÀM KẾ HOẠCH HIỆN HÀNH.** Roadmap chương trình đa thị trường nằm tại [MILESTONE_PROGRAM.md](MILESTONE_PROGRAM.md). Chủ dự án đã chấp thuận cấu trúc và ý chính M00–M12; đây không phải ủy quyền implementation hay phê duyệt spec chi tiết. Các đề xuất cũ được giữ để truy xuất bối cảnh nghiên cứu; khi có khác biệt về scope hoặc thứ tự, đọc chương trình mới và yêu cầu trực tiếp mới nhất của chủ dự án.

> Trình tự dưới đây là đề xuất, không phải cam kết thời gian hay roadmap đã được chủ dự án phê duyệt. Trạng thái code hiện tại vẫn trống; đã có tài liệu định hướng và [một vòng nghiên cứu kỹ thuật từng phần](research/2026-11-16-vietquant-research-kit-build.md).

> **Phạm vi mới:** Chủ dự án xác nhận định hướng open-source cho researcher/builder, đa thị trường/dataset, core + library/framework + application, AI-compatible và simulation/RL; xem [OWNER_INTENT](OWNER_INTENT.md). Các tranche bên dưới là đề xuất lịch sử cần được tái nghiên cứu trước khi dùng làm kế hoạch: không coi một sàn, một loại tài sản, EOD hoặc backtest cổ phiếu là giới hạn của sản phẩm, và không gác library/framework/application/AI khỏi kiến trúc chỉ vì một lát cắt thực nghiệm nhỏ hơn.

## Checkpoint nghiên cứu — 2026-11-16

- Đã nghiên cứu trực tiếp một số module Qlib và Zipline tại ref xác định, đọc biểu phí HOSE và bài VSDC/UBCK, cùng paper về backtest overfitting; phạm vi và giới hạn được ghi trong nghiên cứu.
- Kết quả là đề xuất data contract, sáu ca fixture tổng hợp, protocol so sánh engine và phương án trợ lý nghiên cứu AI-native hẹp; không phải code, integration, user validation hay quyết định đã phê duyệt.
- Vòng tìm/đọc đã vượt ngân sách công bố, `omh_search` báo `backend_unavailable`; nguồn thứ ba và điều khoản vendor còn thiếu, nên research **partial**, chưa thể gọi exhaustive hay xác nhận quyền dữ liệu.
- Owner đã xác nhận hướng sản phẩm rộng; thiết kế chi tiết vẫn cần được đề xuất và review, sau đó viết spec và implementation plan. Các tranche sau vẫn là đề xuất.

## Trình tự ưu tiên

Các tranche đánh số dưới đây phản ánh đề xuất trước khi owner mở rộng phạm vi; chúng chưa được phê duyệt. Các hướng phải nghiên cứu song song gồm: core/public contracts; data adapters và market profiles; research workflows; simulation/RL; library/framework + applications; AI compatibility; testing/security/reproducibility. Thứ tự implementation sẽ được đề xuất sau khi nghiên cứu và không mặc định bất kỳ lane nào thuộc ngoài tầm nhìn.

### Tranche 0 — Định hướng và tài liệu đề xuất
**Trạng thái:** tài liệu docs-only được tạo trong lần làm việc này; chưa có implementation. Xem [STATUS](STATUS.md).

- Ghi rõ vấn đề là giả thuyết chưa xác minh.
- Ghi non-goals, yêu cầu mục tiêu, kiến trúc đề xuất, nguyên tắc dữ liệu/phương pháp/security và quyết định mở.
- Chỉ được coi tranche này hoàn tất khi bộ tài liệu tự nhất quán, local links hợp lệ và JSON parse được; chưa khẳng định các gates sản phẩm đã được kiểm thử.

### Tranche 1 — Xác nhận nhu cầu, phạm vi và quyền dữ liệu
**Trạng thái:** nghiên cứu kỹ thuật sơ bộ từng phần; validation nhu cầu, quyền và các quyết định chủ dự án vẫn chưa hoàn tất.

- Xác định nhóm người dùng và vấn đề thực tế qua trao đổi/feedback có thể truy nguyên.
- Chọn phạm vi thị trường/tài sản, chu kỳ dữ liệu và câu hỏi nghiên cứu ưu tiên.
- Đánh giá nguồn dữ liệu và quyền truy cập, lưu, biến đổi, sử dụng, chia sẻ, tái phân phối.
- Chọn giấy phép phần mềm và cách xử lý dữ liệu/fixture đóng góp.
- Chốt một schema/scope nhỏ và acceptance criteria đo được; xem các fixture C1–C6 trong nghiên cứu như đề xuất, không phải test đã chạy.

**Gate:** chưa có integration work cho nguồn nào cho đến khi quyền và semantics được xác nhận; chưa có backtest claims khi nguồn, dữ liệu lịch sử và phương pháp chưa đủ.

### Tranche 2 — MVP data foundation
**Trạng thái:** đề xuất; phụ thuộc Tranche 1.

- Xây source registry và quy trình phê duyệt.
- Chọn schema canonical, ingestion contract, provenance manifest, versioning/snapshot strategy.
- Thêm normalization và data-quality checks với lỗi/cảnh báo minh bạch.
- Dùng chỉ data fixtures được phép và thiết kế test cho missing, duplicate, correction và lỗi nguồn.

**Gate:** adapter không được phát hành nếu quyền, correction semantics, idempotency, failure handling, secret handling và provenance chưa được review.

### Tranche 3 — Nghiên cứu và backtest tái lập
**Trạng thái:** đề xuất; phụ thuộc dữ liệu/schema đủ dùng.

- Định nghĩa cấu hình nghiên cứu, universe và thời điểm thông tin.
- Xử lý corporate actions rõ policy/version.
- Mô hình hóa hoặc công khai giới hạn của phí, thuế, slippage, thanh khoản và execution timing.
- Tạo run manifest và báo cáo nêu dữ liệu, giả định, cảnh báo, giới hạn.
- Kiểm tra look-ahead/survivorship bias và tái lập trước khi công bố kết quả.

**Gate:** không diễn đạt historical result như lợi nhuận kỳ vọng, alpha đã xác nhận, khuyến nghị hoặc đảm bảo.

### Tranche 4 — UX và workflow developer
**Trạng thái:** đề xuất lịch sử, cần tái nghiên cứu theo yêu cầu library/framework/application của owner.

Nghiên cứu thiết kế các bề mặt library, framework, ứng dụng chạy sẵn và AI-compatible cùng khả năng kết hợp chúng. Thứ tự phát hành và cách kiểm chứng từng bề mặt chưa được chốt; một lát cắt đầu không loại những bề mặt khác khỏi sản phẩm.

### Tranche 5 — Đánh giá AI cho trích xuất tài liệu
**Trạng thái:** AI compatibility là mục tiêu được owner xác nhận; phương án AI interface, use case, model và điều kiện phát hành chưa được chọn. Trích xuất tài liệu chỉ là một use case, không phải toàn bộ AI compatibility.

- Xác nhận use case và quyền xử lý/lưu/index tài liệu.
- Thiết kế citation-level evaluation, abstention, human review, prompt-injection/security và privacy controls.
- Đặt acceptance thresholds dựa trên rủi ro trước khi đánh giá; công bố protocol và giới hạn.
- Chỉ thử nghiệm có phạm vi hẹp; không tự động hóa quyết định đầu tư hoặc giao dịch.

**Gate:** không bắt đầu triển khai AI trước khi quyền dữ liệu, đánh giá, lưu trữ, provider và quy trình rà soát được chốt.

## Blockers xuyên suốt

- Đối tượng researcher/builder đã được owner xác nhận; nhu cầu và workflow thực tế chưa được validation độc lập.
- Nguồn dữ liệu/quyền sử dụng chưa chọn.
- Phạm vi sản phẩm, schema, corporate-action semantics và chi phí chưa chốt.
- Chưa có license, build/test stack, mô hình lưu trữ hay kênh báo cáo bảo mật.
- Chưa có bằng chứng kiểm thử hoặc tích hợp nào.

## Điều kiện dịch chuyển tranche

Không đổi status thành “in progress” hay “complete” dựa trên tài liệu định hướng. Mỗi tranche tiếp theo cần issue/decision owner, đầu vào có quyền, acceptance criteria cụ thể, bằng chứng chạy thực tế và cập nhật đồng bộ [STATUS](STATUS.md), [STATUS.json](STATUS.json) và các docs liên quan.
