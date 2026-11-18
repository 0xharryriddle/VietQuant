# M03-T03 — Kiểm trễ ingestion theo ngưỡng caller

## Phát hiện và phạm vi

`late_ingestion` hiện đánh dấu mọi row có `ingested_at > available_at`, không thể chọn độ trễ chấp nhận. Người dùng cần một policy opt-in cho ngưỡng, không thay đổi check cũ. Những clock này do caller khai báo; độ trễ được tính không chứng minh clock chính xác, SLO feed hay data rights.

## Contract đề xuất

- Policy chọn check `ingestion_delay` trong `reject_on` và bắt buộc có `max_ingestion_delay_us`: integer chính xác, không nhận bool, từ 0 đến `10**15` microseconds inclusive. Thiếu/thừa field hoặc chỉ khai báo field mà không chọn check bị từ chối. Các policy cũ giữ nguyên output và behavior.
- So UTC instants bằng phép trừ `datetime`/`timedelta` chính xác đến microsecond, không dùng float. Delay **lớn hơn** threshold mới vi phạm; bằng threshold được chấp nhận. Row ingestion sớm hơn availability không vi phạm check delay: chọn thêm `early_ingestion` nếu muốn từ chối trường hợp đó. Empty không bị từ chối trừ khi chọn `empty`.
- Chỉ khi chọn check mới có `quality.ingestion_delay` gồm `max_ingestion_delay_us`, `violation_count` và danh sách `{row, delay_us}`; đánh số row từ 1 theo input, không in giá trị observation. `violation_counts` và `failed_checks` dùng tên check. Một input hợp lệ bị từ chối trước khi research/snapshot/batch/backfill ghi; toàn bộ input bao gồm future được kiểm. Batch/backfill kiểm từng file, group research kiểm toàn union như policy hiện có.
- CLI `quality --quality-policy`, research/manifest, local tool/session và store dùng cùng policy; snapshot không lưu policy. Không claim quarantine, verified publication/clock, quyền dữ liệu, provider hay toàn bộ M03.

## Thực hiện và xác minh

1. Viết regression trước implementation: ranh giới âm/zero/bằng/vượt 1µs, offset UTC, empty, maximum, missing/extra/type; positive control policy cũ.
2. Mở rộng validator/diagnostics tại `src/vq_quality.py`; giữ snapshot policy an toàn qua iterator và behavior cũ khi không chọn.
3. Test parity tool/CLI/manifest, future-row refusal, batch/backfill single/store denial và DB không đổi; công bố policy không lưu trong snapshot. Thêm smoke vào wheel hiện tại và negative control thật cho smoke.
4. Chạy focused và `VIETQUANT_VERIFY_RL=1 ./verify.sh`, wheel/sdist, predecessor controls; cập nhật README, roadmap, `STATUS.md`, `STATUS.json` và hashes theo evidence.

Không có Git; không reset work không rõ ownership, không bật remote CI, live execution, provider, release hoặc tự cấp quyền dữ liệu. Đây là lát cắt thử nghiệm, không đóng M03/S03.

## Kết quả local

- Trước implementation, ba test `ingestion_delay` fail vì policy field chưa được hỗ trợ; hai control policy cũ pass. Sau khi thêm check, probe phát hiện `research_run` tiêu thụ records iterable trước khi sao chép policy, cho phép iterable đổi threshold; regression mới fail vì không raise. Đã sao chép các list field của policy trước khi tiêu thụ iterable trong cả hai đường `research_run` và evaluator. Một fixture test ban đầu dùng độ trễ 24 giờ thay vì một giờ và được sửa; không tính lần đó là regression product.
- Selector `pytest ... tests/test_research_simulation.py -k 'ingestion_delay or quality_policy or clock_policy'`: **7 passed, 66 deselected**. Bao gồm ngưỡng bằng/vượt 1µs, delay âm, UTC offset, tham số sai, thay threshold hai chiều trong iterable, public tool/session, manifest replay, future row và refusal trước write single/batch/backfill trên SQLite synthetic.
- `VIETQUANT_VERIFY_RL=1 ./verify.sh` offline exit **0**, **474 collected, 474 passed in 80.82s**, không skip; wheel/sdist allowlist **30/71**, clean-wheel CLI/tool, threshold và policy snapshot smoke, RL smoke pass. Gate **473** trước khi thêm regression/sửa policy là lịch sử, không chứng minh bytes hiện tại.
- Hai bản sao runner với một positive test pass bị smoke từ chối riêng khi cố ý bỏ qua `+1µs` và khi bỏ bản sao policy trước iterable; không chứng minh test body duy nhất bắt lỗi. **19** ca legacy synthetic giữa wheel tiền nhiệm và wheel hiện tại khớp exact exit/stdout/stderr. Sdist cài riêng offline với backend cache chạy console/module, acceptance/denial và policy snapshot. Đối chiếu bytes 2 wheel modules và 4 file sdist với source.
- Gate `/home/harry-riddle/.hermes/cache/scratch/vq-delay-final.zHE4sU9R/verify.log`; negative controls `mutant-threshold.log` và `mutant-snapshot.log` trong cùng thư mục. Không có independent review bytes mới. Policy opt-in chỉ xét clock do caller khai báo; không xác minh publication, rights, feed SLA hay milestone M03/S03.
