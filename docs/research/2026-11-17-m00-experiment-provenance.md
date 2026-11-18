# M00 — Experiment tracking, provenance và tái lập

> **Nghiên cứu từng phần; thiết kế chưa được phê duyệt; không có implementation VietQuant.** Tài liệu bổ sung [nghiên cứu Qlib/Zipline](2026-11-16-m00-reference-study-01.md), [kiến trúc M00](../DESIGN_M00_ARCHITECTURE.md) và [phương pháp nghiên cứu](../METHODOLOGY.md). Không cài hoặc chạy package MLflow/DVC; một probe chạy **hai method được trích nguyên văn bằng AST**, với IO/entity giả trong bộ nhớ. Không suy probe là hành vi của mọi backend hay release. Trạng thái M00/M01 tại [STATUS](../STATUS.md).

## 1. Câu hỏi và phương pháp

Một researcher cần phân biệt **thử nghiệm**, **run**, **data reference**, **pipeline/transform**, **metric history** và **artifact** thế nào để người khác có thể hiểu, so sánh và thử tái lập kết quả trong phạm vi quyền dữ liệu? Ghi log tự thân không chứng minh dữ liệu point-in-time, phương pháp hợp lệ, quyền chia sẻ hay tính tái lập.

Đợt này đặt trước trần **12 lượt truy cập ngoài**: hai lookup commit, hai lookup tree và tám lượt đọc file qua GitHub API; cả 12 thành công, không tìm kiếm, không fetch thêm. Các nghiên cứu trước có kế toán riêng. Repo `mlflow/mlflow` được đọc tại commit `968ebc59486a14e8d26ec72d8e0dd9fc0cbf59f9`; `iterative/dvc` tại commit `b59add99ee667f2b352cc1be337619f965fe3fea`. Đây là snapshot code, không nhất thiết là phiên bản release; không suy code đang deployed hoặc version compatibility. Cả hai root license được đọc là Apache License 2.0.[1][5] Root license không giải quyết rights của dữ liệu/model, toàn bộ code con hoặc dependency, và không phải legal review.

[Ledger URL và quote](evidence/2026-11-17-m00-experiment-provenance-ledger.json) kèm file này; quote xác nhận có đoạn trong file đã đọc, không tự chứng minh mọi dòng code được trích hay semantic claim. Tám file gồm hai root license và sáu module, chỉ đọc tĩnh một số đường gọi; chưa benchmark, xác minh policy server, tested concurrency, crash recovery, tính bảo trì hay security. Không có dữ liệu người dùng hoặc dataset nào được tải.

## 2. Quan sát có giới hạn tại revision đã pin

| Thành phần và vị trí đã đọc | Quan sát trực tiếp | Điều **chưa** suy ra |
|---|---|---|
| MLflow `RunData`, lines 14–46 | RunData giữ danh sách metric objects, ánh xạ metrics, params và tags; docstring của property `metrics` mô tả chọn timestamp mới nhất rồi giá trị lớn nhất khi hòa.[2] | Một mapping tóm tắt không đủ mang toàn bộ lịch sử step hay phương pháp selection. Không suy mọi store dùng cùng chính sách chỉ từ class này. |
| MLflow `FileStore`, lines 897–912, 955–994, 1106–1130 | Trong path file-store đã đọc, metric được append; phép tóm tắt chọn `max` theo tuple `(step, timestamp, value)`, và có đường lấy metric history.[3] | Selection này không phải PIT của market data, không là phép chọn mô hình hợp lệ mặc định. Không tuyên bố hành vi của SQL/remote backend hay atomicity của file append. |
| MLflow tracking client, lines 104–110, 334–389, 595–615, 660–677 | `get_run` mô tả metric ở step lớn nhất; `log_metric` mặc định timestamp hệ thống, step 0, và có synchronous/asynchronous path; `log_inputs` chuyển dataset input cho store; `log_artifact` chuyển file/dir đến artifact repository tương ứng URI.[4] | Thời gian metric được tính không tự là availability của input. Tracking URI hoặc artifact repository có thể liên quan remote; đường log không tự chứng minh quyền egress hay chống lộ metadata. Chưa chạy test IO thực. |
| MLflow `FileStore`, lines 1154–1190 | `_log_run_param` đọc file hiện có và `_validate_new_param_value` từ chối giá trị mới khác; sau đó ghi value.[3] | Đây là invariant ứng viên trong code path, không là bằng chứng race-free/atomic hoặc immutability của mọi tag, artifact và backend. |
| DVC `reproduce.py`, lines 38–120 và 158–205 | Hàm lập thứ tự duyệt graph, `_reproduce_stage` gọi `stage.reproduce` và dump khi có kết quả không phải dry-run; trong vòng xử lý lỗi, mode `ignore` khác các mode trả lỗi ở cuối.[6] | Graph hoặc exit code không chứng minh các dependency đã khai báo đầy đủ, output đúng hay seed/môi trường và rights đã được cố định. Không kết luận các mode an toàn tương đương. |
| DVC `experiments/save.py`, lines 16–48 | Hàm mô tả lưu trạng thái workspace như experiment; đường gọi truyền tùy chọn `include_untracked` tới executor và gọi `cleanup()` trong `finally`.[7] | Không mặc định tất cả untracked/dependency đều được capture, hoặc cleanup luôn thành công nếu tiến trình bị kill. Chưa đọc executor, chưa chạy DVC. |
| DVC `dvcfile.py`, lines 394–453 | `Lockfile._load` trả mapping rỗng khi thiếu file sau kiểm tra liên quan Git-ignore; `dump_stages` dùng serializer, cập nhật `stages`, và track file khi có thay đổi.[8] | Code đoạn này không chứng minh mọi input/output được hashing chính xác, metadata có thể chia sẻ, hay `lock` là transaction chống crash. |

### Bất đồng cần kiểm tra trước khi tích hợp

Trong cùng revision MLflow, docstring của `RunData.metrics` mô tả timestamp trước, trong khi client mô tả step lớn nhất và `FileStore._get_metric_from_file` chọn theo `(step, timestamp, value)`.[2][3][4] Một phép tính Python trên tuples tổng hợp `(step=2,time=100,value=1)` và `(step=1,time=200,value=9)` chọn tuple thứ nhất theo thứ tự đó; đây chỉ kiểm tra tuple, **không chạy MLflow**. Không dùng một câu docstring làm oracle cho mọi store; nếu cân nhắc adapter, cần kiểm thử phiên bản/backend/call-path cụ thể với history và ties.

Ngoài ra code `FileStore._log_run_metric` ghi `timestamp value step dataset_name dataset_digest` khi có dataset, nhưng `_get_metric_from_line` trong đoạn đọc đặt `step = 0` trừ khi line có đúng ba field.[3] [Probe local](probes/m00_mlflow_metric_static_probe.py) parse AST file đã pin, compile nguyên hai function body và thay `append_to`, đường dẫn cùng `Metric` bằng fake trong bộ nhớ: với step đầu vào 7, trường hợp ba field đọc lại 7, trường hợp năm field đọc lại 0. Script yêu cầu source ngoài theo SHA-256 `56d66fc727213512b30632ce6b166549446cebed2c296ff5a0564a9d43b31411`, từ chối file khác; source không được bundle. Đây là hành vi **hai function cô lập**, không phải test package/actual FileStore IO hay bằng chứng mọi metric dataset đều sai. Chưa kiểm đủ lifecycle/call-sites để công bố upstream bug. Nếu cân nhắc integration, cần chạy package ở exact revision với backend thật, log hai metric khác step có/không dataset và đọc history/summary; báo outcome quan sát, không sửa số cho khớp giả định.

## 3. Phương án ứng viên, không phải quyết định

1. **Tracking backend có sẵn:** khai thác run/metric/artifact API, nhưng phải đối chiếu selection semantics, identity và egress policy theo phiên bản/backend; không coi service logging là authorization hoặc PIT.
2. **Pipeline/version backend có sẵn:** khai báo DAG, references và reproducible commands, nhưng phải kiểm khai báo thiếu dependency, state ẩn, rights và recovery; không suy manifest hash là integrity/authenticity hay quyền phân phối.
3. **Manifest cục bộ hẹp + adapter tùy chọn:** giữ cùng ngữ nghĩa logical cho library/app/AI, backend là lựa chọn; nếu quyền cấm ghi raw thì ghi tối thiểu metadata được phép hoặc `not_recorded`, và không hứa tái tạo raw bytes. Chi phí maintain schema, replay và compatibility vẫn chưa đo.

Ba hướng có thể kết hợp, không nhất thiết loại trừ nhau. Chưa chọn MLflow, DVC, database, transport, public schema hay stack cho M02 trở đi; Python/uv hiện chỉ phục vụ M01 foundation. Khi đánh giá một implementation thật, phải công bố version, backend/config, dữ liệu được phép, test path và giới hạn; benchmark cần protocol và số đo thật.

## 4. Nội dung logical của run record đề xuất

Đây là **danh sách câu hỏi**, không phải schema hay API đã duyệt:

- **Mục đích:** hypothesis, exploratory/confirmatory, trial ID, trial parent/selection và lý do kết quả được chọn; phân biệt trials thực chạy, thất bại và không hoàn tất.
- **Input và quyền:** source/adapter/profile version, reference/snapshot có thể nhận dạng trong phạm vi quyền, acquisition/availability precision, quality/unknown, raw/adjusted và policy. Quyền read/cache/transform/export/AI egress/redistribution được xét theo thao tác; hash, log, URL và metadata cũng có thể bị hạn chế.
- **Phương pháp:** universe-as-of, features/labels, split boundaries và horizon, purge/embargo khi cần; transform fit window và state, baseline, giả định execution/fee/liquidity, seed/RNG, clock và event ordering khi workflow cần.
- **Kết quả và lifecycle:** trạng thái tạo/chạy/thành công/thất bại/hủy, summary, metric history với step/timestamp nghĩa rõ, warnings/limitations, output digest/reference được phép và version code/environment. Phải phân biệt entry được queue, ghi thành công, đồng bộ hay thất bại; chưa chọn transaction protocol.
- **Tái lập:** quy định trước exact equality hay tolerance theo từng output, dùng cùng điều kiện input/config/initial state/code/environment/RNG; nếu dữ liệu hoặc môi trường không còn được phép truy cập thì ghi `unavailable` và giới hạn, không bịa reproducibility. Seed một mình không đủ.

Không mặc định ai có quyền sửa/xóa record, retention, lineage graph, concurrent writes, artifact directory, hay model loading. Secret và dữ liệu hạn chế không được đưa vào fixtures/logs. Cần quyết định riêng cho crash consistency, quyền thu hồi, redaction, execution isolation và các surface công khai.

## 5. Ca đối chứng và oracle đề xuất — chưa thực thi sản phẩm

| Ca | Đầu vào/biến đổi tổng hợp | Oracle cần có về sau | Liên hệ work package |
|---|---|---|---|
| T1 — metric history/tie | Cùng key có step/time trái thứ tự và tie; có/không có dataset association. | Trả đủ history; chọn summary đúng contract/version đã khai báo, không âm thầm thay step; test backend thật riêng. | M05-T01, M05-T04 |
| T2 — future mutation | Giữ run/config tới thời điểm quyết định; chỉ thay revision công bố sau, hoặc thêm future rows. | Observation, transform fit, quyết định và trace trước cutoff không đổi qua public research/simulation/RL path; mutant fit scaler trên tương lai phải bị phát hiện. | M03-T02, M05-T03, M08-T01 |
| T3 — trial selection | Một candidate train tốt nhưng validation kém; candidate khác tốt trên validation; thêm final holdout. | Record lựa chọn theo protocol trước, ghi đủ các trials/failed; không chọn bằng final holdout. | M05-T01, M05-T03, M08-T04 |
| T4 — idempotent/crash | Crash trước/sau persist state, result và checkpoint; retry cùng run identity. | Theo protocol được duyệt, không báo hoàn tất khi output chưa bền vững và không mất/nhân đôi commit đã xác nhận; fault injection từng ranh giới. | M03-T05, M05-T01 |
| T5 — quyền/egress | Input do user cung cấp được phép đọc nhưng quyền cache/export/AI chưa được xác nhận. | Positive control read theo quyền, spy các sink cho thấy 0 write/egress bị cấm; log/reference cũng theo policy. | M03-T06, M10-T03, M11-T01 |
| T6 — unavailable | Snapshot hoặc môi trường/version không còn; hoặc metadata chỉ ghi digest mà không có quyền giữ raw. | Trả missing/unavailable, không sinh lại data, không báo run có thể tái lập. | M03-T04, M05-T01 |

Đây là yêu cầu thiết kế để review, không có oracle product runtime hay feed thực. Chưa kiểm equality/tolerance của VietQuant, chưa chạy experiment, chưa kết luận market impact hay hiệu quả model.

## 6. Việc còn mở

- Kiểm tra động nghi vấn metric 5-field bằng package đầy đủ trên exact revision và từng backend nếu dự án quyết định đánh giá integration; probe function cô lập không đủ công bố bug upstream.
- Chọn policy missing/provenance, quyền theo thao tác, durability, replay và review ADR khi có workflow cụ thể; không mặc định use case đầu là phạm vi cuối của sản phẩm.
- Đánh giá version pin, dependency/license và egress trước khi tích hợp; lựa chọn source/venue/first dataset và quyền vẫn do owner quyết định khi cần.
- Review độc lập thiết kế và spec/plan theo [M00](../MILESTONE_PROGRAM.md); M02–M12 chưa được mở. M00/M01 vẫn `in_progress`; remote CI tạm dừng theo yêu cầu owner.

## Sources

[1] https://github.com/mlflow/mlflow/blob/968ebc59486a14e8d26ec72d8e0dd9fc0cbf59f9/LICENSE.txt
    > "Apache License Version 2.0, January 2004"
[2] https://github.com/mlflow/mlflow/blob/968ebc59486a14e8d26ec72d8e0dd9fc0cbf59f9/mlflow/entities/run_data.py
    > "For each metric key, the metric value with the latest timestamp is returned. In case there
        are multiple values with the same latest timestamp, the maximum of these values is returned."
[3] https://github.com/mlflow/mlflow/blob/968ebc59486a14e8d26ec72d8e0dd9fc0cbf59f9/mlflow/store/tracking/file_store.py
    > "return max(metric_objs, key=lambda m: (m.step, m.timestamp, m.value))"
    > "When logging a parameter with a key that already exists, this function is used to
        enforce immutability by verifying that the specified parameter value matches the existing
        value."
    > "step = int(metric_parts[2]) if len(metric_parts) == 3 else 0"
    > "f"{metric.timestamp} {metric.value} {metric.step} {metric.dataset_name} ""
[4] https://github.com/mlflow/mlflow/blob/968ebc59486a14e8d26ec72d8e0dd9fc0cbf59f9/mlflow/tracking/_tracking_service/client.py
    > "the most recently logged value at the largest step for each metric."
    > "Write a local file or directory to the remote ``artifact_uri``."
    > "timestamp: Time when this metric was calculated. Defaults to the current system time."
[5] https://github.com/iterative/dvc/blob/b59add99ee667f2b352cc1be337619f965fe3fea/LICENSE
    > "Apache License Version 2.0, January 2004"
[6] https://github.com/iterative/dvc/blob/b59add99ee667f2b352cc1be337619f965fe3fea/dvc/repo/reproduce.py
    > "When you _reproduce a stage_, you want to _evaluate the descendants_
    to know if it make sense to _recompute_ it. A post-ordered search
    will give us an order list of the nodes we want."
    > "if on_error != "ignore" and failed:
        _raise_error(None, *failed)"
[7] https://github.com/iterative/dvc/blob/b59add99ee667f2b352cc1be337619f965fe3fea/dvc/repo/experiments/save.py
    > "Save the current workspace status as an experiment."
[8] https://github.com/iterative/dvc/blob/b59add99ee667f2b352cc1be337619f965fe3fea/dvc/dvcfile.py
    > "stage_data = serialize.to_lockfile(stage, **kwargs)"
