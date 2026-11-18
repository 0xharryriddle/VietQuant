# M02-T05 — package adapter temporal bên ngoài core

## Phạm vi

Tạo package mẫu có build metadata riêng trong `examples/declared_temporal_adapter/`, cài cạnh wheel VietQuant chứ không đưa module adapter vào wheel core. Package sử dụng public negotiation API; không tự discovery, không sửa core, không thực hiện network/storage và không phát hành. Mọi data trong demo đều synthetic.

Hai loader đối chứng ánh xạ hai schema: macro có `published_at`; price giả định có `day`, `revision_id`, `event_at`, `published_at`, `received_at`, `close`. Caller vẫn tự cung cấp `ResourceRef`, unit và quyền; giá không tự được suy raw/adjusted hay fillable. Mỗi loader khai báo identity riêng, chỉ `supported` capability được mẫu này cần và `unsupported` order book. Không claim market, feed, venue hay dataset thực.

## Contract và files

- `examples/declared_temporal_adapter/pyproject.toml`: package metadata độc lập, pin VietQuant dev version được test; không phải policy compatibility/release.
- `examples/declared_temporal_adapter/src/vq_example_adapters.py`: đăng ký một profile được chọn vào registry, từ chối profile lạ/duplicate; demo `python -m vq_example_adapters` chạy cả hai loader → decision-time research.
- `tests/test_external_adapter.py`: hai schema, revision/time qua research, duplicate/unknown profile, thiếu capability trước khi đọc input, malformed CSV và import không chạy demo. Không coi plugin trusted là sandbox.
- `tools/check_artifacts.py`, `tests/test_artifacts.py`, `tests/test_verify_execution_guard.py`: bổ sung đúng các file vào sdist allowlist và runner copy; wheel core tiếp tục không chứa package mẫu.
- `verify.sh`: build wheel package mẫu riêng với backend local, cài `--no-deps --no-index` vào clean venv đã cài wheel core, chạy demo qua `python -I -m` bên ngoài checkout, kiểm origin hai module và negative controls. `README.md` hướng dẫn chạy; roadmap/status cập nhật theo evidence.

Giới hạn tại thời điểm tranche này: exact local dev version chỉ là pin của ví dụ, không phải compatibility matrix. Code import/adapter và requirements iterable chạy cùng process, không sandbox; khi đó chưa có lifecycle/cancellation hay license/release được xác nhận. Lát cắt cancellation tiếp theo được mô tả riêng trong [plan](PLAN_M02_ADAPTER_CANCELLATION.md). Không suy M02/S02 hoàn tất. Chạy tests hẹp, Ruff và `./verify.sh` offline; không sửa CI, không xóa file ngoài phạm vi.
