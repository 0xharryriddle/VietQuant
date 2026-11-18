# M10-T01 — local bounded tool session

## Mục tiêu

Đưa JSON dispatcher hiện có vào một đường tương tác nhiều lần có ích cho client tự tích hợp: host tạo policy allowlist cho từng process/session, gửi từng request JSON trên stdin và nhận từng response JSON trên stdout. Đây là một lát cắt local cho AI-compatible interface, không phải AI model/client, provider integration hay MCP server. Không thay đổi contract của `vietquant tool` hoặc `invoke_local_tool` hiện có.

## Contract dự kiến

- Host phải chọn tường minh method được phép và giới hạn số attempt; tên method phải tồn tại trong `capabilities` hiện tại. Policy mặc định đóng, không có quyền thêm method động. `capabilities` chỉ liệt kê phần mà session cho phép, không biến discovery thành authorization hay xác nhận rights.
- Mỗi input line là một request `{"method": ..., "params": {...}}` theo contract dispatcher. Đầu vào là UTF-8 bất kể locale; giới hạn tính ký tự trước parse, không tính LF hoặc CRLF kết thúc, và chấp nhận frame cuối không newline. Reject duplicate keys, Unicode không hợp lệ, non-finite number và envelope sai. Mỗi line, kể cả invalid/denied, tiêu hao một attempt; sau khi hết budget không tiếp tục dispatch. Với line vượt giới hạn hoặc UTF-8 sai, trả error cố định và đóng session thay vì hiểu phần còn lại thành request mới; frame trước phải được xử lý và trả trước. Binary stream source và output là caller-owned; output error propagate, không rollback operation đã chạy hay budget. Decoder có thể đọc trước khỏi binary source: stream không bị đóng, nhưng vị trí sau khi dừng không bảo đảm giữ các frame chưa xử lý; không tái sử dụng source để tiếp tục session khác.
- Response là một JSON object trên một line với `ok`, `remaining` và `result` khi thành công hoặc `error.code` cố định khi từ chối. Không đưa raw input, exception hay thông tin môi trường vào error. Output cũng có giới hạn serialized; giới hạn output không ngăn allocation/tính toán xảy ra trước khi có kết quả.
- Session in-process serialize các call qua lock; budget không thể vượt vì race trong cùng session. Host phải route mọi cuộc gọi của client qua instance này. Không claim ngăn caller gọi trực tiếp API cũ hoặc code cùng process; không có process isolation, principal, authentication, approval, time limit/preemption, rate limit toàn cục hay persistence/restart của budget.
- Không có network, provider, file access hay live order được bổ sung. Quyền dữ liệu, consent và egress là trách nhiệm của host. Kết quả được phép có thể lặp lại dữ liệu do caller cung cấp; không phải redaction hay đảm bảo bí mật.

## Files và các bước

1. `src/vq_tool_session.py`: policy tường minh, method-filtered discovery, budget và JSON response; handler stdin/stdout bounded tách khỏi CLI orchestration.
2. `src/vietquant.py`, `src/vq_cli_parser.py`: re-export API phù hợp và lệnh `tool-session` với allowlist/budget do host chọn, không sửa lệnh `tool` cũ.
3. `tests/test_tool_session.py`: parity real research/simulation, discovery, deny/unknown/live-order, invalid JSON/Unicode/duplicate, input/output bounds, budget kể cả lỗi, concurrency, subprocess JSONL và non-echo; test đường `tool` cũ. Không dùng dữ liệu thật hay secret.
4. `pyproject.toml`, `tools/check_artifacts.py`, `tests/test_artifacts.py`, `tests/test_verify_execution_guard.py`, `verify.sh`: đưa module/test vào wheel/sdist, kiểm archive, bổ sung smoke wheel cài sạch và control lỗi smoke.
5. `README.md`, `docs/MILESTONE_PROGRAM.md`, `docs/STATUS.md`, `docs/STATUS.json`, `docs/SPEC_M01_FOUNDATION.md`: ví dụ chạy được, kết quả đo và giới hạn; M10/S10 vẫn mở.

## Verification và ranh giới

- Focused tests qua public API và process CLI; test đối chứng bị từ chối phải chứng minh operation không được gọi. Kiểm request cuối hợp lệ, attempt vượt budget, malformed/oversized frame và thread contention bằng bộ đếm thực.
- Đối chiếu wheel tiền nhiệm ở các method/lệnh cũ; `./verify.sh` local offline RL, cài wheel ngoài checkout, kiểm archive; cài sdist riêng với warm cache trước khi claim. Chạy lint/format và `uv lock --check`.
- Không tự bật CI, khởi tạo Git, commit, push, phát hành, kết nối provider hoặc xử lý dữ liệu hạn chế. Không tự đổi source quyền hay kết luận M10 hoàn tất. Đây là thiết kế triển khai thử nghiệm cần review; thay đổi có kiểm chứng theo từng tranche, không giả định rollback bằng Git trong workspace chưa có Git.
