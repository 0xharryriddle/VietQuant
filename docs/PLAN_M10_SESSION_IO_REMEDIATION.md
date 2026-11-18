# M10 — Phân xử review và sửa ranh giới stream local

## Phát hiện trên source đã review

- Với pipe stdin nonblocking, `TextIOWrapper.readline` có thể nhận would-block dưới dạng EOF, dispatch một JSON prefix hợp lệ trước LF hoặc EOF thật. Reproducer độc lập và chạy lại local: prefix `capabilities` chưa kết thúc được thực thi, hậu tố làm quá giới hạn đến sau; với pipe blocking, cùng byte stream bị từ chối quá dài. Đây là lỗi framing/budget, không chỉ là giới hạn read-ahead đã công bố.
- `print` không kiểm số ký tự được text writer nhận: writer trả short count khiến response bị cắt nhưng hàm trả success. Một lỗi flush source trong `detach()` có thể che output exception gốc. Cả hai được probe lại với fake stream do caller sở hữu.
- Review purge phát hiện library/CSV báo xung đột option, trong khi CLI snapshot, manifest và JSON tool chỉ trả mã chung. Việc từ chối là đúng, nhưng chưa đủ hữu dụng theo contract yêu cầu nêu rõ; không được sửa bằng cách đưa exception hoặc input thô vào output.

## Phạm vi và thứ tự

1. Thêm regression RED cho nonblocking pipe thực, raw stream trả `None` khi would-block, frame trước tốt/frame kế tiếp thiếu EOF, short/zero writes, đồng thời lỗi cleanup và output; giữ control blocking và EOF hợp lệ. Không tái sử dụng stream sau lỗi hoặc decoder read-ahead.
2. Chuyển lớp text decoding sang adapter nhị phân không đóng source: lấy `readinto1` nếu có để hỗ trợ pipe tương tác, nếu không dùng `readinto`; kết quả `None` chuyển thành `BlockingIOError` thay vì EOF. Library propagate lỗi, không dispatch prefix, không ép đổi blocking flag; CLI chặn lỗi nonblocking bằng stderr cố định và exit 2. Lỗi đọc khác tiếp tục propagate như trước. Dùng output write loop kiểm partial/zero/invalid counts, flush trước khi nhận frame sau; exception không rollback operation hay budget. Không tuyên bố delivery tới peer từ write/flush.
3. Thêm exception loại hẹp cho riêng cấu hình label purge không tương thích; manifest/snapshot CLI xuất diagnostic cố định, JSON tool/session trả code cố định không chứa payload/exception. Bảo toàn lỗi opaque cũ cho các trường hợp khác. Regression RED/GREEN trên cả các public surface, kèm negative canary và positive control.
4. Chạy focused session/purge tests, mutation controls, `./verify.sh` offline RL, wheel/sdist và legacy parity; cập nhật roadmap, `STATUS.md`, `STATUS.json` với hash và phân biệt review trên predecessor với bản sửa.

## Không cam kết

Không hỗ trợ resume nonblocking source sau lỗi, stream retry, hard timeout, xử lý broken pipe hoặc đảm bảo nhận output phía client; không sandbox/auth/egress, không live execution. Không xác nhận M10, M05, M09 hoặc production readiness. Không sửa/xóa work ngoài task; repo không có Git.

## Kết quả local và giới hạn review

- Hai review read-only đã kết thúc trên source trước remediation. Reviewer M10 xác nhận nonblocking và short-write/cleanup; reviewer purge xác nhận từ chối nhưng CLI/tool che nguyên nhân. Đã tự chạy lại probe trên đúng source trước sửa; hai báo cáo không phải approval hay review của bytes sửa sau đó.
- Trước sửa, selector bốn ca I/O có **4 fail**; selector hai ca xung đột có **2 fail**. Sau sửa, `pytest -q tests/test_tool_session.py tests/test_research_simulation.py tests/test_verify_preflight.py` chạy **121 passed**. Các test mới bổ sung sau RED là GREEN-only; ba bộ scratch trước đó đạt **19 passed**.
- Gate `VIETQUANT_VERIFY_RL=1 ./verify.sh` offline đạt **466 collected/466 passed**, không skip, **77.01s**. Wheel cài sạch kiểm nonblocking pipe, short write, conflict code và UTF-8 framing; archive allowlist wheel 30/sdist 71. Log: `/home/harry-riddle/.hermes/cache/scratch/vq-io-remediation.Bl9t9e31/verify.log`.
- Sdist cài riêng offline với build backend từ cache; console/module kiểm valid frame rồi invalid UTF-8 và pipe nonblocking, library kiểm short writer, tool/session kiểm conflict. Mười một ca legacy synthetic giữa hai wheel cài riêng khớp exit/stdout/stderr.
- Hai bản sao runner cô lập có test control pass đã lần lượt từ chối mutant would-block thành EOF và mutant trả mã lỗi chung; chỉ chứng minh smoke sensitivity, không chứng minh từng guard là nguyên nhân duy nhất. Bản sửa chưa được reviewer độc lập re-review; không suy M05/M09/M10 hoàn tất.
