# M02 — adapter temporal có declaration và negotiation thử nghiệm

## Mục tiêu

Bổ sung một registry **opt-in, tách biệt** khỏi `TemporalAdapterRegistry` hiện tại: builder khai báo identity, phiên bản interface và capability của callable trusted; consumer yêu cầu capability trước khi callable được gọi. Giữ nguyên đường legacy, không coi registry là authorization hay sandbox.

## Contract hẹp

- `TemporalAdapterDeclaration` là giá trị bất biến với tên, adapter version, interface version và tối đa 64 cặp capability `(name, Capability)` dạng tuple. Không normalize tên; từ chối duplicate, loại sai hoặc dữ liệu quá giới hạn. `Capability` và trạng thái là declaration của user.
- `NegotiatedTemporalAdapterRegistry` chỉ chấp nhận interface `vietquant.temporal-observation.v1` theo đúng chuỗi, không đoán SemVer hay downgrade. Mỗi identity là `(name, adapter_version)`; duplicate, sai interface hoặc loader không callable bị từ chối trước đăng ký.
- `assess` nhận 1–64 required capability, dùng `supported`/`unsupported`/`unknown` với precedence của core, không gọi loader. `load` chỉ gọi loader khi mọi required là supported; nếu không, `AdapterNegotiationError.assessment` giữ đầy đủ finding. Kiểm series và yêu cầu trước khi gọi; cùng validation output/giới hạn 100.000 rows của registry cũ. Không suy capability thiếu là supported, không fallback hay tự downgrade.
- Registry mới không discover/import code và không chạy callback khi đăng ký/assess. Sau khi cho phép, loader là code trusted cùng process, có thể side effect, lỗi hoặc không kết thúc. Không áp dụng policy này cho `TemporalAdapterRegistry` cũ; không xác minh source, quyền, correctness hay compatibility thực. Không hứa thread-safety/API stability.

## Files và kiểm chứng

- `src/vq_data.py` và `src/vietquant.py`: contract, registry mới, chia sẻ validation rows với registry cũ; public re-export.
- `tests/test_capabilities.py`: declared capabilities positive, unknown/unsupported, exact version, invalid/duplicate contract, no-loader/no-stream side effects, output refusal, legacy unaffected.
- `verify.sh`: installed-wheel synthetic consumer và negative control không gọi loader; so với wheel predecessor và sdist install riêng.
- `README.md`, `docs/MILESTONE_PROGRAM.md`, `docs/STATUS.md`, `docs/STATUS.json`: giải thích giới hạn và ghi evidence thực.

Chạy focused tests/Ruff rồi `./verify.sh` với RL; so public behavior cũ từ installed wheel. Không bật CI, không xóa hoặc ghi đè file không liên quan. M02/S02 vẫn mở cho discovery, lifecycle, compatibility policy và independent review.
