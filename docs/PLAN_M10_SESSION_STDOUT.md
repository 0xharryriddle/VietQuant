# M10-T01 — ổn định encoding output của local tool-session CLI

## Bối cảnh và phạm vi

Review độc lập đến muộn đọc `src/vq_tool_session.py` tại SHA-256 `025c0d6cf5525854cfc5e6a7f6a56c3c496043e4be7f8129095d5cc5232ce5af`, không phải source hiện tại. Sau remediation trước, short-write được kiểm soát. Binary input caller-owned có thể bị decoder đọc trước và không được tái dùng sau khi runner dừng; đây là giới hạn đã công bố, không thay input/framing trong lát cắt này.

Probe lại trên bản hiện tại: `PYTHONIOENCODING=utf-16:strict` làm CLI xuất UTF-16LE dù input UTF-8; client đọc JSON Lines UTF-8 không parse được. Contract trước đó quy định UTF-8 cho input nhưng chưa quy định bytes output. Lát cắt này chọn JSONL output ASCII-escaped, UTF-8-compatible độc lập locale cho CLI `tool-session`; consumer cố ý đọc UTF-16 theo `PYTHONIOENCODING` cần cập nhật. CLI `tool` cũ và library runner nhận text writer giữ nguyên contract.

## Thực hiện và verification

1. Regression trước sửa: chạy CLI `tool-session` bằng stdin bytes và `PYTHONIOENCODING` UTF-8/ASCII/Latin-1/UTF-16/UTF-32, parse stdout như UTF-8 JSONL; test valid, rejected frame, Unicode và multi-frame, không in stderr khi thành công. Test source/output caller-owned và short/invalid write/flush tại adapter; không fake thành công peer delivery.
2. Truyền binary `sys.stdout.buffer` qua adapter text ghi ASCII vào cùng stream; serialize JSON `ensure_ascii` như hiện tại và tái dùng write-all kiểm short/invalid counts và flush. Không thay đổi `sys.stdout`, không đóng stdout/source; lỗi output propagate, operation/budget không rollback.
3. Kiểm call qua installed wheel/sdist, so predecessor trên encodings ASCII-compatible, giữ `tool` không đổi; chứng minh runner smoke bằng mutant trên bản sao cô lập. Chạy `VIETQUANT_VERIFY_RL=1 ./verify.sh`, đồng bộ roadmap/status/hashes bằng evidence thật.

Không thêm framing resumability, timeout, authentication, sandbox, egress, transport retry hay data rights; không claim M10/S10 đã hoàn tất. Không bật CI, Git init, commit/push, release hay liên hệ provider.

## Evidence sau thực hiện

- Trên source trước adapter, test CLI năm encoding cho **2 failed, 3 passed**: UTF-16 và UTF-32 không parse thành UTF-8 JSONL. Sáu control I/O cũ pass. Trên source sau sửa, `tests/test_tool_session.py` có **53 passed**; selector session/CLI/layout/preflight có **101 passed**.
- Lần full gate đầu sau thay runner có **484 passed, 4 failed**: smoke mới ghi đè biến `wire` từ text thành bytes sau vòng thứ nhất. Đã tách `utf16_wire`, chạy riêng `tests/test_verify_execution_guard.py`: **17 passed**; không tính lần gate lỗi là pass. Lần runner-mutant đầu bị Ruff format chặn trước smoke nên không tính làm chứng cứ sensitivity.
- Gate cuối `env -u PYTEST_ADDOPTS -u PYTHONOPTIMIZE RUNNER_TEMP=/home/harry-riddle/.hermes/cache/scratch/vq-session-stdout-final.1AocCp6n UV_OFFLINE=1 VIETQUANT_VERIFY_RL=1 PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 ./verify.sh`: exit **0**, **488 collected, 488 passed in 81.43s**, không skip; Ruff, wheel/sdist path allowlist **30/71**, installed wheel và RL smoke pass. Log `/home/harry-riddle/.hermes/cache/scratch/vq-session-stdout-final.1AocCp6n/verify.log`.
- Runner thật trên bản sao có một test positive pass, sau đó wheel smoke từ chối mutant dùng lại stdout text với UTF-16, exit **1**; log `/home/harry-riddle/.hermes/cache/scratch/vq-stdout-controls.mNDEMklI/mutant-v2.log`. Đây là kiểm sensitivity của smoke, không phải review độc lập.
- Sdist được cài riêng offline bằng backend từ cache và chạy console/module với năm encoding, cả ba frame success/error/success và Unicode: **10 tổ hợp** pass. Hai wheel cài riêng khớp **21** ca exit/stdout/stderr trên UTF-8/ASCII/Latin-1, gồm `tool-session` và `tool`; không suy compatibility tổng quát. Hai module wheel và bốn file sdist chọn lọc khớp bytes source lúc test.
- Thay đổi output UTF-16/UTF-32 là có chủ đích; client từng chọn các encoding đó phải chuyển sang UTF-8. Chưa có independent re-review bytes sửa. Write/flush không chứng minh delivery, lỗi output không rollback operation, và decoder vẫn có thể đọc trước.
