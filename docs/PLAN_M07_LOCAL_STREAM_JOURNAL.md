# M07: local numeric-stream journal — lát cắt thử nghiệm

## Mục tiêu và phạm vi

Bổ sung restart cho numeric replacement replay **offline** bằng SQLite riêng, không thay đổi snapshot store hay biến JSON tool data-in/data-out thành công cụ mở file. Dữ liệu và kết quả hoàn toàn do caller cung cấp/giả định; không có feed, broker, external side effect hoặc paper mode.

## Contract

- Tạo database mới với intent `retain_local=True`/`--retain-local`, không ghi đè file có sẵn; file không mã hóa. Việc ghi từng chunk cũng cần intent riêng. Đọc không tự tạo file. SQLite journal files có thể lưu lại khi process chết.
- Mỗi database là một stream duy nhất, bắt đầu rỗng. Caller đặt `chunk_id` bounded và cung cấp object `source,events`; checkpoint đầu vào đến từ journal trong cùng `BEGIN IMMEDIATE`, không nhận checkpoint bên ngoài. Cùng `chunk_id` và JSON canonical chính xác là retry trả lại kết quả đã lưu; cùng ID khác nội dung bị từ chối. Chunk mới validate toàn bộ trước insert; chỉ sau khi state đã được đọc dưới write lock. Hai writer khác nhau được tuần tự hóa nhưng thứ tự đến không được hứa; input stale bị từ chối theo stream semantics.
- Một transaction lưu request, output (gồm checkpoint), vị trí và metadata count/source. Đọc lại cả lịch sử bounded, kiểm metadata và replay trước khi tiếp tục hoặc trả report. Một lỗi validation/SQLite không được trả success; trạng thái sau crash trước/sau commit được test riêng. Nếu reply bị mất, caller có thể lấy theo `chunk_id` hoặc retry cùng request. Retrying không transactionally xử lý tác động ngoài DB, delivery hay consumer offset.
- Có giới hạn chunk, kích thước mỗi request/result và tổng lưu; từ chối khi đầy, không xóa tự động. Không có migration/version compatibility được cam kết. Mỗi lần đọc lại tốn công tỷ lệ lịch sử; không có performance claim.
- File DB/output chứa dữ liệu caller, unencrypted; `retain_local` không chứng minh quyền. Validation và replay phát hiện các sai lệch trong history được lưu nhưng không chống attacker sửa lại toàn DB hoặc rollback bản sao. Không chứng minh power loss, disk fault, network filesystem, multi-host hay tính đúng nguồn/clock.

## Files và kiểm chứng

- `src/vq_stream_journal.py`: schema riêng, admission, in-lock replay, readback và retry.
- `src/vietquant.py`, `src/vq_cli_parser.py`, `src/vq_cli_store.py`: library facade và CLI init/append/inspect/get; JSON tool tiếp tục không mở path.
- `tests/test_stream_journal.py`: synthetic parity, exact retry/conflict, malformed/stale/capacity, file/retention, tamper/refusal, concurrent process, POSIX SIGKILL trước/sau commit và retry.
- `pyproject.toml`, artifact allowlists, runner fixture list và `verify.sh`: wheel/sdist và installed-wheel positive/negative smoke.
- `README.md`, `docs/MILESTONE_PROGRAM.md`, `docs/STATUS.md`, `docs/STATUS.json`: semantics, kết quả thực và blockers sau verify.

Thứ tự: kiểm thử hẹp + Ruff; `./verify.sh` offline với RL; kiểm installed sdist riêng nếu có cache; sau cùng cập nhật bằng chứng/hashes. Không sửa remote CI hay Git. Nếu lỗi trước commit, transaction SQLite rollback; nếu commit đã xảy ra nhưng response bị mất, dùng cùng ID/request để lấy đúng result. Không xóa file database hoặc thay đổi không thuộc lát cắt.
