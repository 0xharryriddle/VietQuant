# M05-T03/M09-T04 — Causal rolling trực tiếp từ CLI

## Phát hiện và mục tiêu

`research_run`, manifest `research-run`/`store-research-run` và JSON tool đã nhận `causal_window`; hai CLI trực tiếp `research` và `store-research` chưa nhận tùy chọn này. Do đó người dùng có dữ liệu local phải tự tạo manifest chỉ để dùng cùng phép tính. Hai CLI cần đi vào chính `research_run` và giữ nguyên output khi không chọn option.

## Contract của lát cắt

- Bổ sung `--causal-window N` cho hai lệnh trực tiếp; cùng validation của core: số nguyên 2–99, phải có ít nhất một decision sau N lịch sử. Không kết hợp với `--normalize-mean`; từ chối exit 2, không JSON output.
- Output và warnings phải giống library với cùng input/config sau khi bỏ metadata riêng của CLI. History gồm decisions trong gaps và test trước đó; mỗi score chỉ fit từ N mean trước decision hiện tại. Không suy PIT, label isolation, nguồn, quyền hay hiệu quả giao dịch. Toàn input vẫn được validate.
- Không thay semantics, default, normalization, JSON tool, snapshot, manifest, lưu trữ hay lựa chọn version. Không mở provider/feed, live execution hoặc network; không sửa workflow CI.

## Các bước và xác minh

1. `src/vq_cli_parser.py`, `src/vq_cli_research.py`, `src/vq_cli_store.py`: định nghĩa option và chuyển xuống implementation duy nhất, tránh rẽ nhánh tính toán mới.
2. `tests/test_research_simulation.py`: kiểm cả CLI CSV và stored snapshot so report với library, tool/manifest; absent-default, bounds, conflict, future mutation, gap history và input/database không đổi.
3. `README.md`, `verify.sh`: hướng dẫn lệnh dùng fixture tổng hợp; smoke wheel ngoài checkout cho hai CLI, gồm ca từ chối. Artifact path guard và fake preflight controls giữ nguyên khi không thêm `python -I -c` riêng.
4. Chạy focused tests, Ruff/format/lock, so với wheel tiền nhiệm cho options cũ, `VIETQUANT_VERIFY_RL=1 ./verify.sh`; kiểm riêng sdist cài offline có cache nếu claim. Cập nhật `docs/MILESTONE_PROGRAM.md`, `docs/STATUS.md`, `docs/STATUS.json` với evidence và ranh giới thực.

Không có Git tại workspace: không reset, xóa hoặc ghi đè nội dung không liên quan. Đây là một lát cắt M05-T03/M09-T04, không đóng milestone hay gate subsystem.
