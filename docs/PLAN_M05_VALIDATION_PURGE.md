# M05-T03/M09-T04 — Purge nhãn với validation

> Lát cắt dưới đây là lịch sử; causal rolling kết hợp purge được triển khai tiếp tại [plan causal purge](PLAN_M05_CAUSAL_PURGE.md).

## Hiện trạng và mục tiêu

Trước lát cắt này `research_run` đã nhận `label_ends` cho train/gap/test, nhưng từ chối khi có validation; CLI, manifest và JSON tool truyền option tới cùng hàm. Mục tiêu là mở rộng workflow local hiện hữu, không thêm provider hay giả định dữ liệu thật.

## Contract đề xuất của lát cắt

- `label_ends` vẫn opt-in, gồm một datetime có offset cho từng decision gốc, inclusive và không trước decision, tối đa 100; toàn bộ input, kể cả gaps/test, phải được validate. Không truyền option không đổi hành vi.
- Với validation: thứ tự gốc là train → validation_gap → validation → gap → test. Purge khỏi train mọi label có `end >= validation_start` (cả equality), trước summaries và fit. Purge khỏi validation mọi label có `end >= test_start`. Hai gap chỉ bị tách theo số decision, không tự được dùng làm train/validation. Từ chối nếu train hoặc validation rỗng sau purge; normalization vẫn cần tối thiểu hai train mean và variance khác 0.
- Giữ train bị loại trong `purged` như API cũ; thêm `purged_validation` chỉ khi có cả validation và label purge. Mỗi danh sách giữ bản đầy đủ theo thứ tự gốc. Gaps/test giữ nguyên. Trả mọi decision và endpoint gốc theo thứ tự trong resolved `run_request`, bảo đảm replay.
- `label_ends` với `causal_window` vẫn từ chối bằng diagnostic/codes cố định. Không claim purge gap labels, feature isolation, label validity, test independence, quyền dữ liệu hay online-causal normalized training.

## Thực hiện và kiểm tra

1. Viết regression RED dùng fixture tổng hợp: inclusive before/at/after ở hai boundary, fit oracle, gap, timezone, missing/invalid horizon và train/validation rỗng; giữ control legacy và causal refusal.
2. Mở rộng `src/vq_research.py` tại boundary hiện có, dùng oracle `walk_forward_folds` và giữ nguyên đường không validation; bảo toàn report/replay và các public entrypoint hiện tại. Điều chỉnh regression conflict chỉ cho combination vẫn bị từ chối.
3. Kiểm library, direct CSV/snapshot CLI, manifest CSV/snapshot/group, JSON tool/session, replay và store non-mutation; smoke installed wheel, kiểm sdist phù hợp. Cập nhật README đúng semantics.
4. Chạy focused tests và `VIETQUANT_VERIFY_RL=1 ./verify.sh` offline, sau đó đồng bộ `docs/MILESTONE_PROGRAM.md`, `docs/STATUS.md`, `docs/STATUS.json` với logs, hashes và blockers; không đóng M05/M09, S05/S09 hoặc khẳng định independent review.

Workspace không có Git; không reset/ghi đè unrelated work, không bật CI, release, dùng dữ liệu thật hoặc live trading. Đây là plan kỹ thuật thực thi theo chỉ đạo tiếp tục, không phải owner approval cho spec/gate.

## Kết quả quan sát

- Hai test mới trước sửa thất bại vì validation bị từ chối; selector positive control cũ đạt **3 pass**. Sau triển khai selector liên quan đạt **7 pass, 59 deselected**. Fixture normalization zero-variance ban đầu chưa thực sự tạo mean bằng nhau và fail; đã sửa cả hai raw values để thực hiện negative control đúng.
- Oracle index/UTC viết riêng chạy các split synthetic: **67 nhận, 30 từ chối train rỗng, 81 từ chối validation rỗng**; đã so train/purged/gaps/validation/test và horizon. Đây không phải review độc lập hay proof tổng quát.
- `./verify.sh` local offline với RL exit **0**, **467 collected/467 passed**, không skip, **78.72s**; wheel/sdist path allowlist **30/71**, wheel cài sạch chạy hai boundary, CLI và manifest replay. Sdist cài riêng với backend có sẵn trong cache chạy console/module, replay và causal refusal. **11** ca legacy synthetic giữa hai wheel cài riêng khớp exit/stdout/stderr; thông báo causal conflict thay đổi có chủ đích.
- Bản sao runner thực với một positive test bị từ chối tại wheel smoke khi cố tình bỏ purge validation. Mutant đầu tiên bị Ruff chặn trước smoke vì biến không dùng; chỉ bản sửa mutant thứ hai chứng minh smoke sensitivity. Log gate: `/home/harry-riddle/.hermes/cache/scratch/vq-validation-purge.hbDGmO2Q/verify.log`; log mutant: `/home/harry-riddle/.hermes/cache/scratch/vq-validation-purge.hbDGmO2Q/validation-mutant-v2.log`.
- Review độc lập của bytes mới chưa có. Endpoint vẫn là tự khai, gap không dùng làm train/validation và không purge; split không xác minh feature isolation, provenance, quyền, independent holdout hay hiệu quả. M05/M09 và S05/S09 vẫn mở.
