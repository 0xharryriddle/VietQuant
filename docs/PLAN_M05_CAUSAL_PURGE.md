# M05-T03/M09-T04 — Causal rolling kết hợp label purge

## Hiện trạng

Trước lát cắt này `research_run` đã có `causal_window` và `label_ends` nhưng từ chối tổ hợp. Label purge loại decision dùng trong train/validation theo horizon inclusive; causal rolling dùng **mean của observations**, không dùng label, và trước đây đi qua mọi decision theo thứ tự, kể cả gap và test trước. Nếu chỉ chạy rolling trên các partition sau purge, history sẽ bị rút ngắn/dồn và kết quả causal đổi theo label horizon; không được ngầm thay đổi ý nghĩa của rolling.

## Contract lát cắt

- Khi bật cả hai, tính rolling trên **toàn bộ decision gốc theo thời gian** (kể cả train/validation bị purge, gap và test trước), vì input của rolling là decision mean, không phải nhãn. Ở mỗi decision dùng đúng N mean trước, không gồm mean hiện tại. `fit_start`/`fit_end` có thể chỉ tới decision bị purge; đây là feature-history, không phải dùng label đó để train hay chọn model.
- Chỉ trả causal scores và summaries cho các decision còn trong train/validation/gap/test. Các decision bị purge tiếp tục nằm trong `purged`/`purged_validation` để audit, không có score riêng trong partitions. Horizon, decisions và resolved manifest giữ toàn bộ input theo thứ tự để replay. Hai boundary label purge và refusal khi train/validation rỗng không thay đổi.
- Kiểm warmup N+1 trên số decision **gốc**, không phải số rows sau purge. Nếu không chọn một trong hai option, giữ hành vi hiện có; `normalize_mean` vẫn xung đột với `causal_window`. Chỉ kiểm timestamp offset và horizon do caller khai báo; không suy feature/leakage isolation, xác minh publication, data rights hay độc lập holdout.

## Thực hiện và verification

1. Dùng regression RED cho cả library và public path; positive control causal-only/purge-only trước sửa.
2. Trong `src/vq_research.py`, giữ original decision partitions trước purge; tính summaries theo cùng phép số hiện có và tính rolling trên history gốc, sau đó lọc output về đúng partition được giữ. Không đổi helper `_causal_rolling_mean` hay API không chọn purge.
3. Kiểm oracle: combined scores tại decision còn lại phải bằng causal-only theo cùng input, trong khi membership phải bằng purge-only. Bao gồm history đi qua decision bị purge, gaps, previous test, future mutation, warmup theo input gốc, missing/zero variance và refusal; test CLI, tool/session, snapshot/group, manifest replay và DB không đổi.
4. Cập nhật README và smoke wheel trong `verify.sh`; giữ negative control causal+`normalize_mean`, malformed horizon, non-mutation và so sánh trường hợp legacy với wheel tiền nhiệm. Chạy `VIETQUANT_VERIFY_RL=1 ./verify.sh` offline, kiểm sdist khi có thể và cập nhật roadmap/status/hashes theo bằng chứng thật.

Workspace không có Git. Không reset thay đổi không rõ ownership; không bật remote CI, live execution, tích hợp nguồn thật hay release. Đây là plan kỹ thuật, không phải phê duyệt subsystem hoặc tuyên bố milestone hoàn tất.

## Kết quả local

- Trước sửa, selector `causal_label_purge` có **3 fail** do option bị từ chối; hai control causal-only và validation-purge-only **2 pass**. Sau sửa, selector causal/purge/layout có **14 pass, 79 deselected**. Một assertion future mutation ban đầu so cả decision xảy ra sau observation đã đổi; được sửa để chỉ yêu cầu các decision trước publication giữ nguyên.
- Oracle Fraction/UTC tự viết kiểm **49** split nhận, **10** train rỗng, **21** validation rỗng; đối chiếu **294** score, trong đó **170** history chạm decision bị purge. Dùng tolerance tương đối `1e-24` cho fixture số nhỏ sau khi ngưỡng tuyệt đối `1e-28` quá chặt trước phép làm tròn mean 34 chữ số; sai số tương đối lớn nhất quan sát **7.98e-31**. Đây không phải independent review hay general numerical proof.
- `VIETQUANT_VERIFY_RL=1 ./verify.sh` offline exit **0**, thu thập **470**, **470 passed in 79.62s**, không skip; wheel/sdist path allowlist **30/71**, clean-wheel CLI/tool/manifest replay và RL smoke pass. Sdist cài riêng với build backend từ cache chạy console/module, replay và refusal normalize. **11** ca legacy synthetic giữa installed wheels khớp exact exit/stdout/stderr; tổ hợp mới thay đổi từ refusal sang thành công có chủ đích.
- Runner thực trong bản sao cô lập bị smoke chặn khi history bị cố ý rút ngắn; positive test pass. Mutant đầu tiên bị Ruff format chặn trước smoke; chỉ mutant thứ hai chứng minh smoke sensitivity. Log gate: `/home/harry-riddle/.hermes/cache/scratch/vq-causal-purge.lQfDGg9g/verify.log`; mutant: `/home/harry-riddle/.hermes/cache/scratch/vq-causal-purge.lQfDGg9g/mutant-v2.log`.
- Không có independent review bytes mới. Tất cả clock, horizon và rights vẫn do caller khai báo; rolling feature history có thể chứa observation từ row có label đã purge, nên không chứng minh feature/selection isolation hay performance. M05/M09/S05/S09 vẫn mở.
