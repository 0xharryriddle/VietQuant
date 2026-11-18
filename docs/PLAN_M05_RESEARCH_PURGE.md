# M05-T03 — Purge label horizon trong research run

> Contract và kết quả bên dưới mô tả lát cắt ban đầu; hỗ trợ validation được bổ sung sau đó tại [plan validation purge](PLAN_M05_VALIDATION_PURGE.md).

## Phát hiện và mục tiêu

`walk_forward_folds` đã purge label inclusive chạm test start, nhưng `research_run` chỉ split theo số decision và fit normalization trên toàn train. Người dùng không thể truyền horizon vào workflow research để ngăn label train chồng lên test. Probe synthetic cho train means `[100,101,102,103]`, fit mean `101.5`; cùng split, fold oracle loại hai decision có horizon chạm/vượt test start và chỉ giữ decision thứ nhất và thứ ba. Không nói rằng feature hay label đã độc lập chỉ vì có purge.

## Contract của lát cắt

- Option `label_ends` opt-in là danh sách thời điểm kết thúc label, một phần tử cho **mọi** decision theo thứ tự ban đầu, inclusive `[decision_at, label_end]`. Mỗi endpoint phải có timezone, không trước decision, tối đa 100 và bằng số decision; thiếu/sai bị từ chối trước report. Tất cả timestamp được chuẩn hóa UTC.
- Chỉ hỗ trợ `validation_size=0` và không kết hợp `causal_window` trong lát cắt này; từ chối cấu hình không hỗ trợ rõ ràng. `gap` tùy chọn tiếp tục loại khoảng trước test theo số decision; nó không thay thế purge. Test start là decision đầu của test sau gap.
- Loại mọi decision train có `label_end >= test_start`, kể cả bằng nhau; record các decision bị loại theo thứ tự trong `purged`, giữ nguyên dữ liệu đầy đủ của chúng. Test/gap giữ nguyên. Train rỗng phải từ chối; `normalize_mean` fit duy nhất trên train còn lại, yêu cầu ít nhất hai giá trị và variance khác 0 như trước.
- Manifest resolved phải giữ **toàn bộ decision ban đầu theo thứ tự** cùng `label_ends` đã chuẩn hóa: report đã purge không thể dùng để dựng lại đầu vào bằng nối train/gap/test. Manifest JSON, tool và CLI trực tiếp đi qua cùng implementation; không truyền option giữ nguyên chính xác output và exception precedence hiện hữu trong các case đối chứng.
- Tất cả dữ liệu, times, clocks, label horizons và quyền là khai báo của caller; không tạo label, kiểm chứng thực tế, chống repeated test selection, ngăn leakage trong features hay thêm provider/network. Quality tiếp tục nhìn toàn input bao gồm future; nếu normalization đã fit thì train output không phải causal online.

## Thực thi và verification

1. `src/vq_research.py`: reuse hoặc trích shared validation/purge của folds mà không đổi contract cũ; purge trước summaries/fit, giữ các rows đã purge riêng; trả metadata/limitation rõ ràng chỉ khi được chọn.
2. `src/vq_manifest.py`, `src/vq_tool.py`, `src/vq_cli_parser.py`, `src/vq_cli_research.py`, `src/vq_cli_store.py`: truyền endpoints, giữ resolved replay, từ chối kiểu JSON sai; `--label-end` lặp theo thứ tự decisions cho hai CLI trực tiếp.
3. `tests/test_research_simulation.py`: oracle độc lập equality/after/before, fit mean/scale sau purge, cases ít dữ liệu, sai type/time/count, timezone, future mutation, rerun, CLI/tool/manifest/snapshot parity và DB không đổi. Trước implementation capture RED; sau sửa chạy lại.
4. `README.md`, `verify.sh`: ví dụ synthetic, wheel clean-install chạy parity/refusal; so predecessor cho options cũ; riêng sdist offline warm-cache.
5. Chạy focused tests, lint/format/lock, `VIETQUANT_VERIFY_RL=1 ./verify.sh`; cập nhật roadmap, status và machine-readable hashes theo evidence, không đóng M05/M09 hoặc gate subsystem.

Không có Git tại workspace: không reset hay xóa các thay đổi không rõ ownership. Không tự bật CI, release, live trading hoặc đưa dữ liệu thật.

## Kết quả quan sát 2026-11-18

- Bản pre-implementation trong scratch có một control cũ pass và các test option mới fail; sau triển khai, hai bộ scratch đạt **9/9**. Test trong repo kiểm partition, inclusive boundary, normalizer oracle, UTC offset, future mutation, input sai, CLI/tool, snapshot-group và manifest replay; selector liên quan đạt **7 passed, 56 deselected**.
- `VIETQUANT_VERIFY_RL=1 ./verify.sh` chạy offline, exit 0: **454 collected, 454 passed**, không skip; wheel cài sạch chạy positive/refusal cho hai CLI và manifest replay. Path allowlist wheel 30, sdist 71; log `/home/harry-riddle/.hermes/cache/scratch/vq-label-purge-gate.VM7haJpx/verify.log`.
- Wheel tiền nhiệm và hiện tại cho exit/stdout/stderr giống nhau trên tám ca legacy synthetic; sdist được cài riêng bằng cache offline và chạy console/module, snapshot read-only, refusal và resolved manifest replay. Wheel/sdist của lần gate khớp bytes sáu source module thay đổi; README/test trong sdist khớp bytes tại lúc build.
- Trên bản sao runner cô lập với một test pass, đổi inclusive `>=` thành `>` khiến clean-wheel smoke từ chối và `verify.sh` exit 1; không suy test body là guard duy nhất. Runner preflight/execution controls **34 passed**. Tại thời điểm gate này, review độc lập implementation đang chờ; kết quả và remediation sau đó được ghi trong [plan I/O](PLAN_M10_SESSION_IO_REMEDIATION.md). Chưa đóng M05/M09 hay subsystem gate.
