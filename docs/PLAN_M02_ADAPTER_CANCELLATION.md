# M02 — cooperative cancellation cho temporal adapter

## Phạm vi và contract

Bổ sung `cancel` tùy chọn cho `NegotiatedTemporalAdapterRegistry.load`; `TemporalAdapterRegistry` cũ không đổi chữ ký hoặc hành vi. `cancel` là `threading.Event` do caller giữ, mặc định `None`. Khi chưa cung cấp token, giữ đường xử lý cũ để tránh thay đổi error precedence và output.

Registry kiểm tra trạng thái event ở các điểm hợp tác: sau kiểm kiểu series/token, sau khi đọc requirements, ngay trước/sau lời gọi loader, trước/sau `iter`, trước/sau mỗi `next` (kể cả khi iterator kết thúc), và trước khi trả kết quả đã validate. Nếu quan sát event đã set, raise `AdapterLoadCancelled`, không trả partial rows. Event đã set lúc bắt đầu được từ chối trước lookup/requirements/loader; event được set trong requirements được kiểm trước đánh giá kết quả negotiation. Caller phải giữ event set tới khi call kết thúc; event có thể set sau checkpoint cuối nên không có bảo đảm linearizable hay chặn mọi cuộc gọi khi có race.

Cancellation là cooperative: không thể ngắt loader, `iter`, `next`, requirements iterator hoặc I/O đang block. Error do các lời gọi này raise vẫn propagate, kể cả khi event đồng thời set, ngoại trừ `StopIteration` nơi event được kiểm sau khi iterator kết thúc. Input stream và iterator do caller/loader sở hữu; registry không gọi `close`, không bảo đảm generator cleanup tức thời, không rollback side effect, không sandbox và không cho phép live execution. Cancellation không hủy operation khi `cancel` không được truyền; không áp dụng cho registry cũ. API vẫn thử nghiệm.

## Files và verification

- `src/vq_data.py`, `src/vietquant.py`: cooperative checks và exception re-export.
- `tests/test_capabilities.py`: pre-set, requirements, loader, iterator/`next` và `StopIteration`, thread thực bị block rồi release, failure precedence, no-partial/no-input-close, valid token parity, bounds và registry cũ.
- `verify.sh`: installed-wheel success/pre-set refusal trên adapter thật; smoke package ngoài core vẫn chạy. So sánh predecessor wheel trên ca không token; cài sdist offline riêng trước khi claim.
- `README.md`, roadmap/status (`docs/STATUS.md`, `docs/STATUS.json`) và M01 spec: ghi contract, test evidence và giới hạn; không thay trạng thái milestone/gate thành hoàn tất.

Chạy focused tests, Ruff rồi `./verify.sh` offline với RL; không bật CI, release, Git init/commit/push hay xóa file không thuộc task.
