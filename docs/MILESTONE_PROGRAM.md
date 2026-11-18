# VietQuant Research Kit: chương trình phát triển theo milestone

> **ROADMAP M00–M12 ĐƯỢC CHẤP THUẬN Ở MỨC Ý CHÍNH; CÁC LÁT CẮT M00–M10 ĐANG TIẾN HÀNH.** Chủ dự án yêu cầu tiếp tục implementation, không tự coi spec/plan, prerequisite hay release đã được duyệt. [OWNER_INTENT](OWNER_INTENT.md) ghi tầm nhìn; [STATUS](STATUS.md) ghi thực tế. Không milestone implementation nào hoàn tất. Cập nhật: 2026-11-18.
>
> Đây là chương trình roadmap hiện hành thay cho thứ tự tranche lịch sử ở [ROADMAP](ROADMAP.md). Phương án kiến trúc, công nghệ, nguồn, phụ thuộc chi tiết, phạm vi release và design vẫn có thể được điều chỉnh khi nghiên cứu/review. [STATUS](STATUS.md) và [STATUS.json](STATUS.json) ghi trạng thái thực tế; roadmap không tự cấp quyền implementation.

## 1. Đích sản phẩm và giới hạn của từ “hoàn chỉnh”

Xây kit mã nguồn mở cho researcher và builder có thể chọn market, asset class, dataset, tần suất và tác vụ; dùng qua core, library/framework/dependency, application chạy sẵn hoặc AI; có historical/synthetic simulation, khả năng phục vụ workflow real-time và môi trường RL. Kiến trúc phải duy trì và mở rộng được; các layer liên hệ qua contract nhưng không bắt mọi workflow chạy qua simulator.

Tầm nhìn hỗ trợ “tất cả những gì có thể” là **mở**: không thể liệt kê hay kiểm thử mọi market, dataset, phương pháp và phiên bản tương lai. Bản release mục tiêu của chương trình này chỉ được gọi hoàn chỉnh đối với **manifest phạm vi release** nêu rõ từng surface, capability, adapter/profile, dữ liệu và môi trường có bằng chứng. Thêm một tổ hợp mới phải đi qua lifecycle thiết kế, quyền, implementation, test, docs và release, không coi là tự động tương thích.

Release mục tiêu phải hoàn tất **M01–M11** và các gate M12 cho phạm vi đã công bố; không thể đóng một mốc bằng cách chuyển capability sang `unknown` rồi vẫn nói mốc đó hoàn tất. `unknown`/`unsupported` được báo cho tổ hợp bên ngoài phạm vi hoặc là blocker khi tổ hợp thuộc tiêu chí bắt buộc của milestone. Chỉ chủ dự án có thể duyệt thay đổi phạm vi release; điều này không xóa tầm nhìn.

Live execution bằng tiền thật, tư vấn đầu tư cá nhân hóa và cam kết lợi nhuận không nằm trong phạm vi đã được phê duyệt. Simulation, replay, live feed và paper không đồng nghĩa quyền đặt lệnh thật. Thay đổi boundary đó cần yêu cầu, spec, review và phê duyệt riêng.

## 2. Baseline, bằng chứng và lựa chọn

- **Đã quan sát khi bắt đầu:** workspace chỉ có `docs/`; không có `.git`, mã sản phẩm, build manifest hay bộ test. Có 15 FR và 7 NFR tại [REQUIREMENTS](REQUIREMENTS.md). Tạo kế hoạch không làm thay đổi điều này.
- **Nguồn nội bộ:** [research đa market](research/2026-11-16-multi-market-research-agenda.md) là một agenda từng phần; [nghiên cứu cổ phiếu Việt Nam](research/2026-11-16-vietquant-research-kit-build.md) là case lịch sử, không phải giới hạn sản phẩm. Nghiên cứu cũ vượt ngân sách và evidence gate nguồn số 22 của ledger lịch sử còn fail; không đổi thành pass.
- **Tham khảo đã đọc, chưa được chọn:** Gymnasium Env mô tả `step`/`reset`, observation, reward và hai trạng thái kết thúc.[1] Arrow mô tả định dạng cột dùng trong bộ nhớ, metadata và vận chuyển dữ liệu.[2] Bản MCP tools được xem mô tả discovery và schema công cụ.[3] MLflow Tracking mô tả runs và metadata của thí nghiệm.[4] Python packaging mô tả cơ chế entry points để khám phá thành phần.[5] Đây là đầu vào cho M00, không phải lựa chọn dependency, nhận định license hoặc compatibility. Các URL dạng `latest`/`stable` phải được chốt lại bằng phiên bản/revision khi chọn.
- **Đã dùng scientific skills:** experimental-design và scientific-critical-thinking cho các failure mode/tiêu chí, không phải test đã chạy; hft-backtesting là skill lĩnh vực được dùng thêm. Kassis, T., Agarwal, V., He, Y., Patel, D. & Brueckner, A. M. (2026), *Scientific Agent Skills: A Library of Procedural Knowledge for Research Agents*; bản ghi được đọc ngày 2026-11-16 nêu v2.[6]
- **Chưa biết:** nhu cầu cộng đồng, stack, license, provider/data rights, cụ thể market/slice, AI model/protocol, storage, hiệu năng và design đã được duyệt.

| Phương án nghiên cứu | Được | Đánh đổi |
|---|---|---|
| Tự xây nguyên khối | Kiểm soát mọi thứ | Bảo trì và nghiên cứu lớn; không mặc định mọi thành phần cần viết lại. |
| Dùng một framework cố định làm lõi | Tận dụng tích hợp sẵn | Dễ khóa semantics/API vào lựa chọn chưa chứng minh phù hợp mọi domain. |
| **Đề xuất: core contracts hẹp + profile/adapter versioned + backend chọn theo bằng chứng** | Tách phần chung và chuyên biệt; có thể dùng lại engine phù hợp | Phải trả chi phí thiết kế contract, compatibility và conformance; khả năng thay thế cần được kiểm thử thực tế. |

M00 phải so sánh các phương án bằng nguồn gốc, revision, license, maintainability và các fixture đối chứng trước khi chọn. Không có kết quả spike để tuyên bố engine nào thắng.

## 3. Dependency graph và milestone

**M00–M10 đang có lát cắt bắt đầu**, từ CSV decision-time tới fill tape, stream replay, episode và local JSON tool; xem `STATUS.json` cho từng work package. Chúng đều hẹp và thử nghiệm, không hoàn tất dependency hoặc subsystem gate. Observation replay khác với hypothetical fill tape; cả hai không xác minh execution thực. M11/M12 chưa bắt đầu implementation.

**Tranche Lab (2026-11-18):** theo chỉ đạo owner "build như quant desk chuyên nghiệp", lớp [VietQuant Lab](ARCHITECTURE_LAB.md) bổ sung xương sống còn thiếu cho các work package đang mở:

| Work package | Đóng góp của Lab |
|---|---|
| M02-T01 | `vq_domain`: `Instrument`, `Bar`, `Order`, `Fill`, `OrderUpdate`; thời gian ns UTC |
| M05-T02/T04/T05 | `vq_analytics`: metric hiệu năng, PSR/DSR, bootstrap CI, factor IC/quantile; sweep có Deflated Sharpe |
| M06-T01–T05 | `vq_engine`/`vq_portfolio`/`vq_execution`/`vq_strategy`: engine event-driven đa tài sản, ledger long/short, cost/impact, Strategy API |
| M07-T01/T03 | `vq_book`/`vq_flow`/`vq_micro`: LOB L3, order-flow Hawkes, maker Avellaneda–Stoikov, live replay SSE loopback (synthetic, không phải feed thật) |
| M08-T01/T05 | `vq_mm_env`: môi trường RL market-making + wrapper Gymnasium, baseline policy |
| M09-T02/T03 | `vietquant lab …` CLI và dashboard HTML tự chứa (chart, liquidity heatmap, order book 3D) |
| M10-T01 | JSON tool `lab_backtest` (chỉ synthetic) và `lab_orderbook` (giới hạn thời lượng) |

Lab vẫn chạy trên dữ liệu synthetic/caller-supplied; không đóng milestone, không thay gate S02–S12, không có feed thật, paper hay live execution.

| ID | Mục tiêu | Dependency hoàn tất tối thiểu |
|---|---|---|
| M00 | Research, quyết định, specs và implementation plans | Owner intent đã ghi nhận |
| M01 | Build, CI, tests và OSS foundation | Được owner trực tiếp cho bắt đầu song song M00; gate hoàn tất/duyệt thiết kế chi tiết M01 vẫn còn mở |
| M02 | Core contracts, extension và compatibility | M01 |
| M03 | Data interoperability, PIT và provenance | M02 |
| M04 | Market profiles và domain semantics | M02; M03 cho integration data |
| M05 | Research, statistics, models và reports | M03; M04 nếu workflow cần market semantics |
| M06 | Historical/synthetic simulation và accounting | M03, M04 |
| M07 | Streaming, shadow và paper simulation | M03, M04, M06, M11-T07: nguồn feed thực được xét quyền và qualified |
| M08 | RL environment và evaluation | M05, M06; M07 nếu claim live-feed |
| M09 | Library/framework experience và applications | M02 cùng các capability mà từng workflow dùng |
| M10 | AI-compatible interface và evaluation | M02 cùng capability/security mà AI được phép gọi |
| M11 | Real data, adapters và qualification từng profile | M03; M04 khi cần; rights từng nguồn |
| M12 | Target release và bàn giao vận hành | M01–M11; rights, security và release approvals |

Ví dụ: M03 và thiết kế interface M04 có thể chạy song song sau M02; M05/M06, M09/M10 và discovery M11 có thể chạy song song sau prerequisites liên quan. M11-T07 xác nhận nguồn feed thực và quyền của nó trước khi M07 dùng feed; M11-T07 không phụ thuộc M07. Các nhánh capability động của M09/M10 phải được ánh xạ sang producer cụ thể và kiểm tra chu trình khi workflow được chọn. Một app không dùng RL không cần đợi M08 để thử nội bộ; release mục tiêu M12 vẫn cần M08 như cam kết chương trình.

## 4. Definition of done theo loại milestone

**Chung cho tất cả:** scope, input, output, dependencies, người chịu trách nhiệm/phê duyệt và acceptance có thể kiểm chứng; ghi nguồn, giới hạn, kết quả review/kiểm tra thực tế; cập nhật roadmap, `STATUS.md`, `STATUS.json` cùng blocker. Checklist hoặc file tồn tại không thay thế evidence; gate bắt buộc chưa đạt thì không gắn `DONE`.

**M00 là research/design:** hoàn tất khi dossier, ma trận, kiến trúc chương trình và spec + implementation plan cho M01 được review; owner phê duyệt bằng decision record nêu chính xác phiên bản/digest và phạm vi đã duyệt. Owner đã trực tiếp cho phép bắt đầu M01 trước khi gate đó hoàn tất; không suy thành phê duyệt chi tiết hay M00 đã đóng. Không đòi code sản phẩm hay E2E runtime để đóng M00. Phần review, approval và authorization cho các subsystem còn lại được tách thành các gate riêng `S02`–`S12`, gắn lần lượt M02–M12; chúng không bị đóng khi M00 đóng.

**S02–S12: gate review/approval cho subsystem tương ứng.** Owner yêu cầu triển khai tiếp tất cả phase; các lát cắt M02–M10 được bắt đầu dù prerequisite và gate còn mở. Đây là quyền bắt đầu implementation, không phải phê duyệt spec/plan/digest hay đóng dependency. Gate S02–S12 vẫn mở; không suy quyền dữ liệu, live execution, CI hay release. `Snn` phụ thuộc M00 cùng các milestone dữ liệu/contract được `Mnn` tiêu thụ theo bảng ở phần 3. Riêng `S11` xét từng work package; `M11-T07` chỉ cần M03/M04 và không đợi M07. Feed thực cho M07 vẫn cần evidence M11-T07; chưa có `Snn` nào được phê duyệt.

**M01–M12 là milestone có phần mềm/release:** (1) capability được triển khai qua đường sử dụng thực, không tính stub, mock-only path hay output dựng sẵn; (2) có positive/negative, unit/contract/integration và property/fuzz, failure/recovery, security, accessibility hoặc performance nếu phù hợp; runner chứng minh có test discover/execute, báo skips/xfails và không cho gate rỗng xanh; (3) có ít nhất một E2E qua public entrypoint của capability với oracle/reviewer/CI độc lập phù hợp, phân biệt synthetic, dữ liệu thực có quyền và vận hành; (4) evidence ghi revision/snapshot, environment, input, command, cwd, exit code và số test nếu tool cung cấp; (5) review docs, compatibility, quyền, security, failure handling và rollback/disable fail-closed. M01 đã có nền tảng kiểm thử/build cục bộ ban đầu; xem [STATUS](STATUS.md) để biết phạm vi và các gate chưa đạt.

## 5. Milestone tasks và acceptance

Các `Mxx-Txx` là **work packages**; cần phân rã thành task triển khai có file create/modify, signatures, lệnh thật, fixtures, evidence và rollback. Khi chưa có stack, viết những chi tiết đó như thể đã biết sẽ là bịa đặt. Acceptance dưới đây là mục tiêu; một số lát cắt đã có test như [STATUS](STATUS.md) ghi, chưa suy toàn bộ acceptance được đáp ứng.

### M00 — Research, architecture và quyết định

**Đầu ra:** dossier, phương án, specs theo subsystem, traceability và implementation plans có thể review.

**Tiến độ research:** đã đọc tĩnh các module Qlib/Zipline, Gymnasium, ABIDES và paper JAX-LOB trong [phạm vi/phiên bản ghi tại từng tài liệu](research/2026-11-16-m00-event-driven-simulation.md). M00-T03 đã bắt đầu đề xuất đối chứng event/clock/simulation, chưa phải thiết kế được duyệt hay test đã chạy.

M00-T04 đã bắt đầu bằng [nghiên cứu AI tool/plugin và threat model sơ bộ](research/2026-11-16-m00-ai-plugin-security.md). Các controls trong nghiên cứu là đề xuất, chưa xác minh; model, transport, sandbox và owner review còn mở.

M00-T02 có thêm [nghiên cứu experiment tracking/provenance](research/2026-11-17-m00-experiment-provenance.md) trên sáu module và hai root license MLflow/DVC tại commit cố định. Một probe cô lập hai method MLflow bằng fake IO; chưa chạy package/backend, chưa chọn dependency và không coi design là approved.

M00-T02/T03 có thêm [nghiên cứu điểm khả dụng/revision và stream recovery](research/2026-11-16-m00-point-in-time-events.md), với hai nguồn có semantics đối chứng và acceptance cases tổng hợp. Probe số chỉ kiểm tra một phần ví dụ, không phải product integration, quyền dữ liệu hay spec được duyệt.

M00-T06 đã có [dự thảo spec M01](SPEC_M01_FOUNDATION.md) đối chiếu contract với package, test và các gate còn mở; đặc tả và plan vẫn cần review/owner approval, không đóng M00/M01.

M00-T03 có [phương án kiến trúc đa market](DESIGN_M00_ARCHITECTURE.md) tổng hợp research và ba ca equity/perpetual/vĩ mô. Đây là draft cần review, không phải quyết định stack, bằng chứng product test hay quyền mở M02–M12.

- **M00-T01:** Đối chiếu owner intent, FR/NFR, workflows, dataset/market families, thiết lập manifest release hữu hạn mà không thu hẹp tầm nhìn.
- **M00-T02:** Khảo sát reference implementations tại revision/license xác minh; so sánh data, simulation, RL, AI, plugin, experiment tracking, bảo mật và chi phí bảo trì; nêu `unknown` thay vì chọn bằng tên dự án.
- **M00-T03:** Thiết kế core/profile/adapter, capability, errors, lifecycle, clock, identity, versioning, data flow và hai domain đối chứng; đưa dataset không có instrument vào review.
- **M00-T04:** Threat model, data rights, AI permissions, plugin trust, retention và mode isolation; xác định reviewer và open decisions.
- **M00-T05:** ADR cho stack/storage/provenance, application surfaces, first slices, evaluation và release scope; liệt kê alternatives, evidence và quyết định owner cần duyệt theo từng lúc.
- **M00-T06:** Trong M00 hoàn thành spec/plan chi tiết cho M01; lập register các gate `S02`–`S12` cho subsystem còn lại, gồm lệnh, file, test oracle, rollback và execution authorization. Các gate vẫn mở; các lát cắt M02/M03 đã được bắt đầu theo chỉ đạo tiếp tục implementation, không tuyên bố gate đã xong khi đóng M00.

**Judge/gate:** reviewer đối chiếu từng yêu cầu tới task/test; xét phản ví dụ missing capability, revision tương lai, dataset không có instrument và sai quyền. Spec và plan M01 còn cần review/phê duyệt phạm vi và phiên bản/digest; quyền bắt đầu M01 đã được owner cấp trực tiếp, không chờ hai phê duyệt đó. Review không đồng nghĩa approval. M00 không cần product runtime; các gate `S02`–`S12` vẫn mở sau M00.

### M01 — Build, test và OSS foundation

**Đầu ra:** package/build, runner, CI và onboarding chạy được trên stack được duyệt.

- **M01-T01:** Thiết lập layout, lock/dependency, build và clean-install từ artifact thực; pin toolchain theo quyết định.
- **M01-T02:** Tạo `AGENTS.md` theo quy ước dự án, `CLAUDE.md` một dòng trỏ về nó, `verify.sh` phản chiếu CI thực; không tự khởi tạo Git hay push.
- **M01-T03:** Unit/contract/integration/package test discovery; zero-test, test bị cố tình làm sai và failure exit phải làm gate fail; ghi skips.
- **M01-T04:** Secret/dependency/license checks, vulnerability reporting và build/release policy; license cần quyết định riêng.
- **M01-T05:** Onboarding/contribution docs, environment fingerprint, clean install và rollback an toàn.

**Tạm dừng GitHub CI/CD:** theo yêu cầu owner, GitHub Actions cấp repository được tắt và đã đọc lại `enabled: false`; cấu hình được giữ tại `.github/workflows-disabled/ci.yml`, không nằm trong thư mục workflow hoạt động. `./verify.sh` vẫn chạy cục bộ và từ chối scratch root trong source tree trước khi gọi `uv`; xem [STATUS](STATUS.md) để biết kết quả. M01 chưa hoàn tất: gate CI remote không bị xóa và không được tính pass trong thời gian tạm dừng; không tự bật lại Actions/workflow khi chưa có chỉ đạo mới.

M01-T01/T03 có thêm smoke module và console trên wheel cài sạch, cùng negative controls cho module error/output mismatch; đây là một kiểm tra local, không thay thế review, security hay remote CI.

M01-T03 đang kiểm thử guard yêu cầu ít nhất một test pass hoàn tất setup/call/teardown; hai finding review về teardown subtest và `--runxfail` đã sửa, có regression tests và [review lại độc lập phạm vi hẹp](reviews/2026-11-17-m01-execution-guard-review.md) trên pytest 9.2.0. Guard không chứng minh mỗi nhóm test bắt buộc đều chạy; pytest 8 và plugin khác chưa được review/kiểm thử trong đợt này.

M01-T01/T04 đã sửa path-alias của archive checker với tests synthetic cho wheel/sdist và kiểm tra lại artifact thật. Phạm vi là admission của path, không phải security audit hay xác nhận release.

**Judge/gate:** chạy build/install, `verify.sh` và CI được tạo; kiểm tra negative/zero-test; inspect artifact. Nền tảng ban đầu đã chạy cục bộ; không gọi CI remote, security, license hay M01 hoàn tất khi chưa có evidence tương ứng.

### M02 — Core contracts và extensibility

**Đầu ra:** core/library contract và extension mẫu từ consumer bên ngoài.

**Đang thực hiện M02-T01/T02:** `ResourceRef` là identity versioned, namespaced do caller khai báo; [capability assessment thử nghiệm](PLAN_M02_FIRST_SLICE.md) tổng hợp declaration thành supported/unsupported/unknown. Không là locator, authorization, compatibility guarantee hay market support. [Review độc lập](reviews/2026-11-17-m02-first-slice-review.md) phát hiện hai lỗi đã sửa và test local; chưa có re-review độc lập của bản sửa hoặc identity mới. M02 và S02 còn mở.

**M02-T02/T03 tiếp tục:** registry adapter temporal opt-in nhận declaration bounded, interface version khớp chính xác và các capability do caller khai báo; `assess` không gọi loader và `load` từ chối unknown/unsupported trước loader. Test hai fixture synthetic đến research, refusal và so sánh registry cũ trên wheel cài sạch; sdist được cài riêng offline từ cache. Đây không phải discovery, kiểm chứng capability, authorization hay sandbox; registry cũ vẫn hoạt động riêng. Xem [plan](PLAN_M02_DECLARED_TEMPORAL_ADAPTER.md); lifecycle, compatibility policy và S02 còn mở.

**M02-T05 tiếp tục:** package ví dụ có build metadata và wheel riêng tại `examples/declared_temporal_adapter/`, đăng ký hai adapter CSV synthetic macro/price qua registry đã negotiation rồi chạy research. Tests kiểm revision tương lai không đổi quyết định trước đó, từ chối schema/capability/duplicate; `verify.sh` cài riêng wheel core và ví dụ rồi chạy module ngoài source. Sdist core cũng chứa source ví dụ để build lại. Đây không phải adapter nguồn thực, plugin sandbox hay compatibility policy; xem [plan](PLAN_M02_EXTERNAL_ADAPTER.md). M02/S02 tiếp tục mở.

**M02-T05 cooperative cancellation:** `NegotiatedTemporalAdapterRegistry.load` nhận `threading.Event` tùy chọn, kiểm trước/sau các điểm gọi loader/iterator và trả `AdapterLoadCancelled` nếu quan sát event; không trả partial rows. Test dùng thread thực xác nhận không ngắt `next` đang block, chỉ kết thúc sau khi `next` trả; cũng kiểm error propagation, pre-cancel, retry và wheel/sdist. Không có timeout/preemption, rollback side effect, cleanup iterator cưỡng bức hay sandbox; caller phải giữ event set và event có thể đến sau checkpoint cuối. Xem [plan](PLAN_M02_ADAPTER_CANCELLATION.md); M02/S02 vẫn mở.

- **M02-T01:** Định nghĩa versioned identity, schema, data/artifact references, structured results/errors và lifecycle; không bắt mọi record là OHLCV hay gắn instrument.
- **M02-T02:** Capability negotiation cho dataset/profile/engine/task/rights với `supported`, `unsupported`, `unknown`, lý do và policy downgrade tường minh.
- **M02-T03:** Plugin discovery/composition/version negotiation; phân biệt plugin trusted cùng process với cơ chế sandbox thực.
- **M02-T04:** Public API stability, migration/deprecation và compatibility tests theo chính sách được chọn.
- **M02-T05:** Viết extension package mẫu không sửa core, xử lý duplicate/incompatible registration, init error, cancellation.

**Judge/gate:** hai fixtures domain khác nhau và consumer ngoài core; thiếu capability, sai schema/units/version hoặc plugin lỗi phải từ chối/cảnh báo theo contract; chỉ claim isolation khi kiểm thử OS boundary thật.

### M03 — Data interoperability, point-in-time và provenance

**Đầu ra:** ingestion/mapping/quality/snapshot có thể dùng qua library.

**Đang thực hiện một phần M03-T01/T02:** `load_observations_csv` đọc format local hẹp, `vietquant asof` chọn revision theo `available_at <= cutoff` và trả JSON; đã test từ wheel với fixture tổng hợp. Sau review temporal, timestamp chuỗi có hơn sáu chữ số phần thập phân bị từ chối, không cắt xuống microsecond; dữ liệu dưới microsecond chưa được hỗ trợ. Không xác minh availability thực, source, quyền, provenance, units hay toàn bộ event/publication/ingestion semantics; chưa có adapter provider. M03 và S03 còn mở; xem [STATUS](STATUS.md).

**Bổ sung M03-T03/T04/T05:** temporal CSV mapping/quality, tùy chọn diagnostic khoảng giá trị inclusive và so presence với danh sách period do caller chọn, và opt-in SQLite snapshot gắn bytes, series, mapping; duplicate input trả cùng ID và có thể nghiên cứu lại từ snapshot. Quality nhìn toàn bộ input; ngưỡng/danh sách không tự chứng minh completeness hay domain rules. Không có xác nhận quyền, encryption, backup, expiry, qualification recovery tổng quát hay distributed storage. Snapshot không cấp quyền tái phân phối.

**M03-T03 tiếp tục:** policy JSON opt-in chọn checks empty, duplicate, late ingestion, range và expected period. `quality` báo assessment; `research`, `store-research` từ chối run khi vi phạm; `store-put` có thể kiểm trước insert. Caller khai báo policy lại cho mỗi lệnh; snapshot không lưu policy. Kiểm tra nhìn toàn bộ input, kể cả future, không quarantine, không xác nhận completeness, rights hay PIT.

**M03-T03 kiểm thứ tự clock:** policy opt-in có thêm `availability_order` và `early_ingestion`; check đầu so mỗi record với record liền trước của cùng series trong thứ tự input, check sau so `ingested_at < available_at`. Hai phép so sánh dùng instant UTC, cho phép bằng nhau, và trả số thứ tự record cùng diagnostics khi được chọn. Từng file batch/backfill được kiểm riêng; research từ snapshot group kiểm thứ tự union theo thứ tự group. Library, CLI, tool, manifest và refusal trước insert đã được kiểm bằng dữ liệu tổng hợp; đảo group có thể đổi assessment. Đây là kiểm tra theo giả định caller, không suy domain calendar, corruption, quyền hay clock chính xác; các quan hệ bị cảnh báo có thể hợp lệ, quality/quarantine và gate M03 còn mở.

**M03-T03 ngưỡng ingestion delay:** policy opt-in `ingestion_delay` nhận ngưỡng microseconds do caller chọn; chỉ delay lớn hơn ngưỡng bị từ chối. Library, CLI/tool/session, manifest và các đường lưu được kiểm trên fixture synthetic; policy được snapshot trước khi research tiêu thụ iterable. Đây không xác minh clock, publication hay feed SLA, không thay thế quarantine hay đóng M03/S03. Chi tiết và evidence tại [plan](PLAN_M03_INGESTION_DELAY.md).

**M03-T05 tiếp tục:** `store-put-batch`/`store_temporal_batch` validate tối đa 16 CSV local cùng series/mapping/policy rồi insert các envelope trong một SQLite transaction. Duplicate trong batch và retry trả ID ổn định; lỗi validation/capacity/insert từ chối cả batch. Test local dùng SIGKILL sau insert đầu tiên và sau commit trước response, mở lại SQLite và retry cùng input; đây chỉ là hai ranh giới process-death được kiểm trên Linux. Lệnh batch riêng lẻ không merge revision hay tự theo dõi tiến độ nhiều chunk; mất điện, lỗi đĩa và distributed storage chưa được qualify, gate M03 vẫn mở.

**M03-T05 bổ sung local resumable import:** `store-backfill` và library nhận manifest ghim thứ tự digest, series/mapping/policy cùng toàn bộ CSV caller; `--inspect` đọc, mỗi lần ghi một chunk atomic. Progress là membership được đối chiếu lại, không phải durable job cursor; snapshot trùng từ workflow khác được tái dùng, request đổi là một run khác. Test local dừng process sau insert trước commit và sau commit trước response, rồi mở lại và tiếp tục cùng manifest. Không có transaction xuyên chunks, merge revision hay nguồn thực; mất điện, lỗi đĩa, distributed storage và các acceptance còn lại vẫn mở.

**M03-T02/T04, M05-T01 tiếp tục:** `store-research-run` có thể đọc nhóm 2–16 snapshot cùng series/mapping và phân tích union trong memory, ghim thứ tự IDs trong manifest và kiểm conflict toàn input trước research. Library và local tool nhận envelope bytes/base64; store không bị sửa. Đây không phải persisted merged dataset, automatic deduplication, xác thực publication/rights hay bảo đảm nghiên cứu không leakage; các gate M03/M05 vẫn mở.

- **M03-T01:** Adapter protocol và import cho các format được chọn; version mapping, units, identity, missing/invalid/unsupported/lossy riêng biệt; gắn trạng thái raw/adjusted và adjustment policy/version cho price series.
- **M03-T02:** Event/effective, publication/availability, ingestion, revision và as-of query; thiếu bằng chứng availability không được tự tuyên bố PIT.
- **M03-T03:** Quality report và policy reject/quarantine/warn cho cấu trúc, miền giá trị, độ đầy đủ, uniqueness, thứ tự thời gian, bất thường, missing, duplicate, schema drift, timezone và corrections.
- **M03-T04:** Versioned snapshot/reference, provenance/lineage, quyền lưu/chia sẻ và giới hạn tái lập khi user không được giữ raw data.
- **M03-T05:** Idempotent import/backfill, atomic publication, checkpoint/restart, partial failure, bounded storage và recovery.
- **M03-T06:** Tách quyền dữ liệu user tự cung cấp khỏi quyền dự án tích hợp/phân phối; trước mỗi thao tác dự án download/cache/biến đổi/export/provider/distribution, quyền tương ứng chưa xác nhận thì từ chối và không tạo side effect. Dữ liệu user tự cung cấp theo khai báo và trách nhiệm của user, không tự cấp quyền tái phân phối cho dự án.

**Judge/gate:** oracle hai revision as-of; thay tương lai không đổi quá khứ; rerun/recovery không duplicate hoặc xóa revision; negative fixtures vi phạm miền giá trị, completeness, uniqueness, thứ tự, bất thường, unit, timestamp và corrections phải tạo error/warning theo policy. Chưa rõ quyền phải từ chối thao tác, không chỉ cảnh báo; test cả download/cache/export và chứng minh không có side effect. Synthetic fixtures không chứng minh quyền hay data thật.

### M04 — Market profiles và domain model

**Đầu ra:** profile contract có version, kèm hai profile tổng hợp để kiểm tra ngữ nghĩa khác nhau.

**Đã bắt đầu M04-T01/T02/T04:** profile coverage/session hoặc continuous do caller khai báo, ngoài coverage là unknown; fill tape và episode từ chối fill ngoài session hoặc lệch tick/lot; backtest báo refusal và giữ vị thế khi fill không hợp lệ; Gymnasium mask action. Thiếu increment được cảnh báo; valuation mark không chịu check tick/session. Không có venue thật, automatic calendar, actions hay settlement.

- **M04-T01:** Calendar/session/clock, timezone, identity/lifecycle theo domain; hỗ trợ loại dữ liệu không có instrument.
- **M04-T02:** Định nghĩa precision/units, settlement, funding, corporate actions, expiry và accounting theo profile; giữ provenance raw/adjusted và policy/version, không biến rule riêng thành default toàn cục.
- **M04-T03:** Hai profile đối chứng: cổ phiếu có revisions/actions và market liên tục spot hoặc perpetual có event/funding phù hợp fixture tổng hợp.
- **M04-T04:** Định nghĩa unsupported/unknown cho calendar, identity, rule và khoảng hiệu lực; gắn profile version vào report.
- **M04-T05:** Viết profile conformance suite và hướng dẫn thêm domain; qualification venue thực thuộc M11.

**Judge/gate:** fixtures rename, missing/suspension, entitlement/receivable, split/dividend và continuous-market theo oracle; so cùng sự kiện split trên raw và adjusted series, kiểm tra trộn hai series không chú thích và double adjustment phải bị từ chối hoặc cảnh báo theo policy. Thiếu lịch hoặc áp rule cổ phiếu sai market phải fail/unknown. Fixture không chứng minh quy định một venue thật.

### M05 — Research, statistics và reports

**Đầu ra:** workflow phân tích tái lập, dùng độc lập hoặc kết hợp simulation.

**Bắt đầu M05-T03/T04/T05:** `describe`, `split`, `replay` cùng decision-time research và walk-forward purge nhãn inclusive đã có lát cắt thử nghiệm. `research`/`store-research` có train/validation/test theo decision và hai gap tùy chọn; `--normalize-mean` fit standard score trên train rồi áp dụng các partition. Giá trị train đã biến đổi không phải feature causal online, row-gap không tự purge label. Backtest moving-average có buy-and-hold benchmark giả định; `sensitivity` so các tổ hợp fee/slippage do caller chọn trên cùng tape và nêu số fill/refusal. Các case không độc lập, chênh lệch không chứng minh causal attribution; model-selection correction và evidence nguồn thực còn thiếu. Snapshot revision tại một cutoff có thể chứa thông tin chưa có ở kỳ trước; split/gap không tự loại lookahead. Xem [STATUS](STATUS.md).

**M05-T03/T04 tiếp tục:** `select-backtest`/`select-csv`/`store-select` thử các window trên train, chọn P&L cao nhất và chạy một candidate trên test tách theo thời gian, có gap tùy chọn; hai tape khởi tạo flat với cùng cash. Hòa chọn candidate đầu, tối đa 32 candidate. Selection một lần này không tự purge nhãn, warm-start vị thế, bảo đảm statistical independence hay correction multiple testing; test có thể bị sử dụng lại bởi caller. Toàn input kể cả gap/test được validate trước selection. Temporal CSV/snapshot chỉ chọn quote tại `--at`, không tự dùng quote xen giữa.

**Bổ sung rolling:** `walk-forward`, `walk-forward-csv` và `store-walk-forward` chạy selection trên từng rolling train, test window không chồng nhau và một trailing holdout chọn lại trên train liền trước. State/cash reset ở từng run, kết quả không compounded; training sau có thể dùng test trước. Caller có thể nhìn lại holdout hoặc đổi request; không có multiple-testing correction hay tự purge nhãn.

**JSON tool snapshot-group:** ba method backtest/selection/walk-forward nhận ordered snapshot IDs và canonical base64 envelopes từ caller, kiểm digest, mapping, series và conflict trên toàn input trước khi gọi cùng engine. Tool không mở store; IDs là content identity, không xác thực nguồn/quyền, và JSON request có giới hạn nhỏ hơn tổng envelope cho phép trong store. Không đóng M03/M05/M06/M09/M10.

**M05-T01 tiếp tục:** `research-run` thực thi manifest versioned cho temporal CSV local, kiểm SHA-256 của bytes trước khi chạy và trả request đã điền defaults để caller có thể chạy lại. Có library và local JSON tool tương ứng; ví dụ và negative controls dùng dữ liệu tổng hợp. Đây chỉ là nhận diện input/config cho workflow hẹp, không pin môi trường, xác thực nguồn/quyền, xác nhận preregistration hay bao phủ trials và mọi loại research. M05-T01 và gate M05 vẫn mở.

**M03-T04/M05-T01 tiếp tục:** `store-research-run` đọc snapshot bằng ID trong manifest, kiểm tra digest, envelope canonical, series và mapping trước khi chạy; library và tool có cùng đường xử lý envelope. Report trả request đã resolve để chạy lại; quality policy vẫn do caller khai báo trong manifest, không tự lưu vào snapshot. Không xác thực nguồn/quyền, không pin environment và không đóng gate M03/M05.

**M05-T03 tiếp tục:** opt-in `causal_window` trong library, research manifest CSV/snapshot và JSON tool tính standard score từ đúng N decision mean trước current, giữ lịch sử xuyên gaps/partitions. Mean thiếu, warmup hoặc zero variance báo null với lý do; mean đã làm tròn 34 chữ số và arithmetic không hỗ trợ bị từ chối. Đây là rolling online, không freeze train, không tự purge label, kiểm chứng clocks hay đóng gate M05.

**M05-T03/M09-T04 causal CLI:** `research` và `store-research` nhận `--causal-window` và dùng cùng `research_run`; không cần tạo manifest chỉ để chạy rolling. Hai đường trực tiếp được so với library và tool trên fixture tổng hợp; input sai, window vượt giới hạn hoặc kết hợp `--normalize-mean` bị từ chối. Kiểm future mutation, wheel/sdist và chi tiết kết quả tại [STATUS](STATUS.md); đây không đóng M05/M09 hay subsystem gate. [Plan](PLAN_M05_CAUSAL_CLI.md).

**M05-T03/M09-T04 label purge:** `research_run`, manifest, JSON tool và hai CLI trực tiếp nhận opt-in horizon inclusive của caller cho mỗi decision. Không validation, train có `label_end >= test_start` được ghi trong `purged` trước fit; manifest giữ toàn bộ decision để replay. Đường ban đầu và evidence tại [plan](PLAN_M05_RESEARCH_PURGE.md); horizon, clocks, quyền và feature independence vẫn chưa được xác minh.

**M05/M09 conflict diagnostics:** review độc lập trên bytes trước remediation xác nhận các đường snapshot/manifest/tool từ chối option xung đột nhưng không nêu nguyên nhân; bản sửa trả thông báo hoặc mã cố định, không lặp input. Kiểm thử và giới hạn tại [plan remediation](PLAN_M10_SESSION_IO_REMEDIATION.md); chưa có independent re-review bản sửa.

**M05-T03/M09-T04 validation purge:** khi có validation, train bị purge theo validation start gốc và validation bị purge theo test start, endpoint equality bị loại; các decision bị loại nằm riêng trong `purged` và `purged_validation`. Train/validation rỗng bị từ chối, normalization chỉ fit train còn lại, resolved manifest giữ toàn bộ input để replay. Test synthetic, oracle và wheel/sdist local tại [plan](PLAN_M05_VALIDATION_PURGE.md). Không chứng minh label/feature isolation, selection independence hay hoàn tất M05/M09.

**M05-T03/M09-T04 causal + purge:** hai option đã kết hợp qua library/CLI/manifest/tool; rolling history dùng mọi decision gốc kể cả rows bị purge và gaps, score chỉ xuất cho decision được giữ. Train-only normalization vẫn xung đột với causal rolling. Test, oracle và giới hạn tại [plan](PLAN_M05_CAUSAL_PURGE.md); không xác minh labels, features, quyền hay independence.

**Review input Unicode:** CLI kiểm tra JSON trước dispatch, từ chối surrogate đơn lẻ; simulator và các field research chính cũng kiểm tra tại library boundary. Output JSON dùng escape ASCII để có thể parse giữ Unicode hợp lệ ngay cả khi stdout là ASCII. Đây là kiểm chứng input/output local, không chứng minh toàn bộ failure I/O hay security boundary.

- **M05-T01:** Protocol/run manifest cho câu hỏi/hypothesis, loại exploratory/confirmatory, universe-as-of, dataset, transforms, trial, config, seed và môi trường.
- **M05-T02:** Extension points cho descriptive, cross-market, event/fundamental, factor/signal, portfolio/risk và dữ liệu tài liệu theo capability.
- **M05-T03:** Time splits, walk-forward, feature/label, fitted transforms và purge/embargo khi horizon yêu cầu; tách model selection/final test.
- **M05-T04:** Baselines, metrics, uncertainty và sensitivity; ghi trial selection, multiple-testing risk và kết quả âm tính. Benchmark áp dụng cùng kỳ, universe, dữ liệu và cost policy khi có thể; nếu khác phải nêu không so sánh trực tiếp.
- **M05-T05:** Reports có provenance, data quality, assumptions, limitations, warnings và chi phí chưa mô hình; không biến backtest thành hứa lợi nhuận.
- **M05-T06:** Model/ML extension contract, không claim mọi phương pháp đã hỗ trợ.

**Judge/gate:** independent numerical/split oracle, future mutation, scaler fit trên test, horizon overlap, zero variance và insufficient data; qua public research path, event effective trước nhưng publication/revision sau decision time không được ảnh hưởng quyết định trước đó; thiếu availability không claim PIT. Kiểm tra loại exploratory/confirmatory, kỳ/universe/cost của benchmark; rerun theo equality/tolerance đặt trước và report bias limitations.

### M06 — Historical/synthetic simulation và accounting

**Đầu ra:** event/clock, order, execution model và ledger cho profile được công bố; không gửi lệnh thật.

**Đã bắt đầu M06-T01–T05:** hypothetical fill tape có submit/partial fill/cancel, gross FIFO realized P&L, cost basis và optional mark cho unrealized/equity; phí được trừ riêng. Moving-average long/flat dùng quote tape hoặc temporal CSV/snapshot, quyết định được áp dụng ở quote kế tiếp với fill giả định, fixed fee và optional adverse absolute slippage; benchmark dùng cùng giả định, mark không áp slippage. Signal so sánh tổng chính xác, mean report làm tròn; episode/sensitivity giới hạn ước lượng workload session profile. CSV path chọn revision qua ba clock do caller khai báo, yêu cầu observation effective đúng decision time, không forward-fill. Chưa có spread, matching, market impact, settlement, full accounting hay xác nhận PIT/nguồn/liquidity độc lập.

Trong temporal backtest và selection, quote kế tiếp nghĩa là thời điểm `--at` kế tiếp trong tape, không phải mọi quote trong input; các quote xen giữa bị bỏ qua. CSV kiểm duplicate nhìn thấy tại từng decision, còn snapshot từ chối duplicate revision/availability trên toàn input. Hai khác biệt này được công bố trong report và không chứng minh execution hay nguồn dữ liệu.

**M03-T04, M05-T03/T04, M06-T05 tiếp tục:** ba CLI `store-backtest`, `store-select`, `store-walk-forward` nhận thêm nhóm snapshot có thứ tự qua `--also-snapshot`. Các envelope cùng identity/mapping được đọc nhất quán, kiểm digest và conflict toàn input trước khi tạo tape; report ghi IDs, không lưu union. Fixture tổng hợp kiểm revision đến muộn và future-value isolation, cùng refusal khi thiếu/hỏng/xung đột; không chứng minh clocks, rights, khả năng khớp lệnh, model-selection independence hay dữ liệu thực. Các work package và gate vẫn mở.

**M06-T02 tiếp tục:** `simulate` cho phép `expires_at` tùy chọn trên submit; timer exclusive do caller khai báo được xử lý trước mọi event cùng instant và theo thứ tự submit nếu trùng. Clock chỉ tiến qua event/mark trong tape, không dùng wall clock, tự suy session-close hay venue time-in-force. Trace phân biệt expiry do simulator sinh; fill/cancel sau deadline bị từ chối và phần chưa khớp không ảnh hưởng ledger. Đây là slice hypothetical, không có matching, reserve hay full risk; M06-T02 và gate M06 vẫn mở.

- **M06-T01:** Scheduler/clock, decision → submit → eligibility → fill → ledger, ordering/tie và latency assumptions versioned.
- **M06-T02:** Order submit/reject/cancel/expiry/partial fill, risk/available cash, tick/lot/session theo profile.
- **M06-T03:** Cash/position/receivable/settlement, realized/unrealized P&L và fee; duplicate event không được ghi hai lần.
- **M06-T04:** Mô hình fee/tax/spread/slippage/liquidity/funding/impact khi có; phần chưa mô hình phải hiện rõ.
- **M06-T05:** Historical tape, synthetic scenario và reactive simulation là mode riêng; report resolution/fidelity; không coi bar/forward-fill là fill.
- **M06-T06:** Kiểm thử missing/stale/suspended, late/duplicate, same timestamp, closures, partial/no liquidity và deterministic replay theo môi trường.

**Judge/gate:** independent event/ledger oracle, conservation và future mutation; qua public simulation path, event effective trước nhưng publication/revision sau decision time không được xuất hiện trong quyết định quá khứ; thiếu availability không claim PIT. Case minh họa: ban đầu `1.000`, mua khớp 2 tại `100`, phí `1`, hủy phần dư, cash `799`; đây là phép số học tổng hợp đã kiểm tra, không phải product test hay venue rule. Fixed replay không chứng minh market impact thực.

### M07 — Streaming, shadow và paper simulation

**Đầu ra:** stream processing và paper mode có giới hạn; release mục tiêu phải chứng minh một feed thực, đúng source/version/mode/workflow đã được cấp quyền qua M11-T07.

**Đã bắt đầu M07-T01/T02/T03:** numeric stream replay local có sequence/gap/stale và yêu cầu snapshot mới; `stream-episode` nối chuỗi replacement giả lập vào episode và dừng trước gap/stale đầu tiên, không tự tiếp tục sau snapshot. Clock/quote/fill là giả định của caller. Chưa có order book, feed thực được qualified, durable restart đã qualification trên storage đích hay paper mode.

**M07-T01/T02 tiếp tục:** `stream-chunk`/`replay_numeric_stream_chunk` và JSON tool `stream_chunk` xử lý từng chunk replacement offline với checkpoint do caller giữ. Checkpoint ghi source, sequence cuối, receive time, event-time high-water và trạng thái đồng bộ; state được kiểm cấu trúc, không xác thực. Test so từng ranh giới chunk với one-shot, kiểm gap/stale/quarantine, duplicate, malformed input và chuyển checkpoint giữa hai process CLI; wheel/sdist cài sạch cũng chạy fixture tổng hợp. Không tự persist checkpoint hay phối hợp commit downstream, không chống giả/rollback và không chứng minh crash durability, exactly-once, network recovery hoặc feed thật. M07 và gate S07 vẫn mở.

**M07-T02 journal local opt-in:** `stream-journal-init/append/show/get` cùng library lưu request, replay result và checkpoint trong một SQLite transaction, với retry theo chunk ID và canonical request. Replay lại toàn bộ lịch sử bounded trước read/append; test synthetic kiểm corruption, capacity, hai process tranh cùng ID và SIGKILL trước/sau commit. Sdist cài riêng và wheel cài sạch được chạy offline. Khác với API checkpoint caller-held ở trên, journal có lưu local có chủ đích, nhưng không xác thực nguồn, chống rollback, commit cùng consumer, chứng minh power-loss hay network recovery. Xem [plan](PLAN_M07_LOCAL_STREAM_JOURNAL.md); M07 và S07 vẫn mở.

- **M07-T01:** Event/receive/process time, sequence, watermark, staleness, out-of-order và duplicate theo feed profile.
- **M07-T02:** Snapshot/delta, gap detection, stop/quarantine/resync, bounded queue/backpressure và checkpoint/restart.
- **M07-T03:** Nối simulator với feed giả lập và feed thực được M11-T07 qualified; trước khi nhận feed đối chiếu quyền theo đúng source/version/profile/mode/workflow và thao tác với bằng chứng M11-T07, thiếu hoặc không khớp thì từ chối trước side effect. Phân biệt observed latency với modeled latency. Feed thật là gate của M07; M11-T07 không phụ thuộc paper execution.
- **M07-T04:** Tách replay/paced playback/shadow/paper và broker capability; chặn fail-closed mọi live-order capability trong các mode phát hành khi chưa có phê duyệt live execution, kể cả nếu môi trường có credentials/config live hoặc plugin cố gọi. Plugin trusted in-process không phải sandbox hay ranh giới an toàn chống code tùy ý; claim isolation chỉ áp dụng tới các đường được kiểm soát/kiểm thử, và chạy plugin đáng tin cậy thuộc quyền user.
- **M07-T05:** Đặt workload/environment/measurement protocol cho latency, throughput, drift, deadline misses, backlog, tài nguyên trước performance claims.

**Judge/gate:** inject duplicate, gap, late/stale, overload và crash/restart; so state/recovery. Negative E2E riêng qua từng public replay, paced playback, shadow và paper path với credentials/config giả lập, direct dispatch và plugin qua API được kiểm soát phải từ chối live-order trước side effect; broker spy zero live calls ở từng mode. Trên feed thực đã qualified, kiểm tra tổ hợp source/version/profile/mode/workflow và thao tác được phép khớp evidence quyền của M11-T07 trước khi nhận feed; lưu clock và trace nhận feed → paper decision → simulated result. Quyền thiếu hoặc lệch tổ hợp phải bị chặn, synthetic-only không đóng M07. Không claim plugin cùng process là sandbox, production latency hay live readiness.

### M08 — RL environment và evaluation

**Đầu ra:** simulator-to-RL bridge và ít nhất một framework/version được chọn.

**Đã bắt đầu M08-T01–T05:** episode prototype trên quote/fill giả định, Gymnasium 1.3.0 adapter tùy chọn và tabular-Q train/validation/test tách thời gian. Validation tùy chọn chọn checkpoint Q trong memory theo economic P&L; chọn episode sớm nhất khi hòa, sau đó đánh giá test. Khi không có validation, dùng checkpoint cuối và cảnh báo. Đã kiểm scalar/vector một phạm vi; chưa có normalization freeze cho RL, full compatibility matrix, live feed hay bằng chứng hiệu quả policy.

**M08-T04 tiếp tục:** `train-q --seeds` và `train_evaluate_many` chạy tối đa 32 seed xác định với Q-table/RNG riêng và budget tổng; mọi checkpoint được freeze trước test, báo đầy đủ từng trial và min/max/count. Các seed dùng cùng tape nên khoảng min/max không phải statistical confidence interval hay market uncertainty; không tự ngăn caller chọn seed sau khi xem test. Chưa có independent datasets, pinned environment hoặc RL normalization freeze; gate M08 vẫn mở.

**Review profile/RL:** action arithmetic vượt precision được mask riêng thay vì làm fail hold; Gym khôi phục core state khi lỗi phát sinh trong lúc dựng output `step`/`reset`. Training report thêm warnings theo từng tape khi thiếu session/coverage/tick/lot. Đây là phạm vi sửa local và không đóng gate RL.

**Review training đến muộn:** quantity, fee, initial cash và slippage của các tape phải qua cùng validation số như simulator rồi so theo giá trị Decimal, không so biểu diễn chuỗi. Instrument/currency vẫn so nguyên văn; giá trị sai hoặc không bằng nhau bị từ chối. Đây là sửa compatibility hẹp, không đóng M08-T04.

- **M08-T01:** Observation/action space, information boundary, invalid actions/masks, `reset`, seed, `terminated`, `truncated`, `info` và final observation.
- **M08-T02:** Reward/valuation/shaping theo ledger, fees và clock; báo riêng P&L/return từ ledger, base reward và shaping; xử lý NAV/reward không xác định và tránh double-count phí.
- **M08-T03:** Adapter framework/version; scalar/vector/autoreset, worker isolation và compatibility; giữ hoặc ánh xạ termination/truncation và final observation theo contract framework đã chọn.
- **M08-T04:** Train/validation/final test, normalization freeze, independent trials/seeds, checkpoint selection, baseline và provenance.
- **M08-T05:** Chạy episode và smoke train/eval với fixture được phép; tách khả năng chạy khỏi bằng chứng policy hiệu quả.

**Judge/gate:** future mutation không đổi observation/info/action quá khứ; reward/fee và economic P&L so với oracle độc lập; kiểm tra reset, hai stop flags từng trường hợp và đồng thời, final observation trước autoreset qua scalar/vector adapter, API checker có negative control. Claim RL live-feed cần chính evidence source/version/mode/workflow thực của M07; không suy smoke/API pass thành alpha hay sim-to-real.

### M09 — Library/framework và bundled applications

**Đầu ra:** public developer experience và application chạy từ release artifact.

**Đã bắt đầu M09-T01–T04:** CLI/library local với research, snapshot, folds, backtest, fill tape, stream và episode; wheel được chạy ở venv sạch. Chưa có release artifact hoặc onboarding thực với builder độc lập.

**Tách module theo trách nhiệm, đang thực hiện:** core identity/capability/observation, CSV/adapter, quality, decision research, snapshot codec/group và batch/backfill storage orchestration, research manifest, temporal-backtest bridge, local tool dispatch và CLI parser được tách khỏi `vietquant.py`; sáu lệnh strategy chuyển sang `vq_cli_strategy.py`, sáu lệnh snapshot store sang `vq_cli_store.py`, tám lệnh CSV/manifest research sang `vq_cli_research.py`, helpers dùng chung ở `vq_cli_common.py`. Market profile, hypothetical fill-tape ledger và quote episode lần lượt ở `vq_market.py`, `vq_ledger.py` và `vq_episode.py`; `vq_simulation` vẫn re-export các tên trước đây. CLI simulation/training/tool còn trong `vietquant.py`, stream replay ở `vq_simulation.py`. Hai wheel trước/sau tranche research cho exit/stdout/stderr giống nhau trên 24 ca tổng hợp, gồm refusal; global binding khác nên không khẳng định tương thích mọi monkeypatch. Tiếp tục tách theo dependency thực và giữ behavioral verification thay vì chỉ chia theo số dòng. Refactor không đóng M02/M03/M04/M05/M06/M08/M09/M10 hay phê duyệt API stability.

- **M09-T01:** Public API/config/composition, stability labels và extension examples.
- **M09-T02:** Ít nhất một application end-to-end từ dữ liệu được phép tới report, sử dụng capability public.
- **M09-T03:** Với CLI/notebook/web nếu được chọn, định nghĩa input/output/errors, reproducible example, installer và behavior không phụ thuộc state ẩn.
- **M09-T04:** Application/library parity cho validation, rights, provenance, result và failure; accessibility tương ứng UI phát hành.
- **M09-T05:** Thử onboarding và external builder workflow ở môi trường sạch; ghi feedback thay vì giả định đã validation.

**Judge/gate:** cài artifact, chạy app và consumer ngoài core với cùng config; kết quả, warning và denial phù hợp contract; e2e/onboarding và accessibility thực cho từng surface được công bố.

### M10 — AI-compatible interface và evaluation

**Đầu ra:** ít nhất một AI client/interface dùng capability được phép, không bắt buộc một provider.

**Đã bắt đầu M10-T01:** local JSON tool dispatch đóng tập method; chưa có authentication, approval, provider, MCP, AI client, egress policy hay evaluation. Caller phải bảo đảm quyền khi chuyển data.

**M10-T01 local tool session:** `tool-session` và `LocalToolSession` cho host chọn allowlist, số attempt và giới hạn JSON line trước khi gọi dispatcher local; discovery chỉ liệt kê method session cho phép, lỗi không phản hồi payload. Test thực thi synthetic research/simulation, từ chối method và kiểm budget khi nhiều thread gọi; wheel/sdist chạy discovery → từ chối → replay qua console/module. Đây chỉ là ràng buộc trên đường session, không phải authentication, authorization chống caller cùng process, sandbox, timeout hay egress policy; output thành công có thể chứa input. [Plan](PLAN_M10_LOCAL_TOOL_SESSION.md); M10-T01/M10/S10 tiếp tục mở.

**M10-T01 framing:** review read-only và probe độc lập tái hiện read-ahead làm mất frame hợp lệ trước byte UTF-8 sai, decode theo locale gây đổi dữ liệu, và CRLF bị tính vào giới hạn. Đường session đã chuyển sang UTF-8 có xử lý lỗi theo frame, giữ nguyên giới hạn ký tự và caller-owned streams; verification trên bytes sửa được ghi tại [STATUS](STATUS.md), không suy security/M10 hoàn tất.

**M10-T01 I/O remediation:** review tiếp theo trên bytes trước sửa tái hiện pipe nonblocking bị coi là EOF, short write làm response cắt và lỗi cleanup che output error. Adapter hiện từ chối would-block, ghi tiếp short write và giữ exception; CLI báo lỗi cố định, nguồn sau lỗi không được tái dùng. Xem [plan](PLAN_M10_SESSION_IO_REMEDIATION.md); kiểm thử local không chứng minh delivery, sandbox hay M10 hoàn tất.

**M10-T01 serialization diagnostics:** review đến muộn được đối chiếu với source hiện tại; lỗi UTF-8 thuộc bytes cũ đã được xử lý trước đó, còn lỗi serialize result được tái hiện và sửa để trả `operation_failed` thay vì đổ lỗi cho request. Attempt vẫn tiêu hao; lỗi không chứng minh operation chưa có side effect. Test local và phạm vi review tại [plan](PLAN_M10_SERIALIZATION_FAILURE.md); bytes mới chưa có independent re-review, M10/S10 vẫn mở.

**M10-T01 stdout CLI:** `tool-session` xuất JSONL ASCII-escaped tương thích UTF-8 độc lập `PYTHONIOENCODING`; library nhận text writer vẫn do caller quản lý. Đây là thay đổi có chủ đích cho consumer từng đọc stdout UTF-16/UTF-32. Test và phạm vi tại [plan](PLAN_M10_SESSION_STDOUT.md), không chứng minh delivery hay sandbox; M10/S10 vẫn mở.

- **M10-T01:** Capability discovery, schema/version, structured errors, permissions cho read/simulate/export/network, timeout/budget và audit.
- **M10-T02:** Approval ràng principal, nội dung action, data version, scope, expiry; thay request hoặc replay approval phải bị từ chối.
- **M10-T03:** Tách untrusted document/tool output khỏi instruction; thiết kế controls chống prompt injection, arbitrary execution và secret/data exfiltration theo threat model. Báo phạm vi, kết quả adversarial tests và residual risks; không tuyên bố miễn nhiễm.
- **M10-T04:** Khi cung cấp factual extraction, claim có source/version/vị trí; thiếu citation hợp lệ thì không xuất bản dưới dạng factual extraction, abstain khi không đủ bằng chứng. Phân biệt output sinh với claim đã được reviewer kiểm chứng; phải có human-review, feedback/correction và incident flow trước khi AI output được dùng trong research workflow.
- **M10-T05:** Corpus evaluation được phép cho success/missing/ambiguous/contradictory/injection, denial và citation sai dù trông đúng format hoặc trỏ tới nguồn không hỗ trợ claim; định nghĩa split, metrics, thresholds và reviewer trước đo. Giữ final test set tách biệt, khóa khỏi prompt tuning, model/threshold selection và không dùng lại khi phát triển; ghi version và quyền truy cập.
- **M10-T06:** Provider/transport adapter được chọn; trước egress xác định provider, loại dữ liệu, mục đích, retention/deletion, training-use và opt-out; quyền nguồn và consent phải bao phủ các điều kiện đó. Thiếu quyền/consent hoặc policy không phù hợp thì chặn, không có egress; live-order capability chưa duyệt bị từ chối ngay cả khi tồn tại credentials/config.

**Judge/gate:** allow/deny/schema/timeout, altered/expired/replayed approval, prompt injection/exfiltration, redaction và no-egress khi provider policy/quyền/consent không đủ; factual extraction thiếu citation hợp lệ hoặc citation trông hợp lệ nhưng không hỗ trợ claim không được publish như factual extraction; output chưa review không được gắn đã xác minh; thử review/correction/incident flow. Kiểm tra và ghi bằng chứng final test set tách khỏi prompt tuning/model selection; test corpus độc lập và báo residual risk. Live-order qua AI path bị từ chối kể cả với credentials/config giả lập. Một client/model không chứng minh mọi provider.

### M11 — Real-data interoperability và qualification

**Đầu ra:** ít nhất một workflow với nguồn/dataset thực được phép; matrix cho từng tổ hợp được công bố.

- **M11-T01:** Xác nhận quyền truy cập, cache, biến đổi, benchmark, AI, chia sẻ và xóa từng nguồn/fixture trước mỗi thao tác của dự án; thiếu quyền tương ứng thì từ chối trước side effect. Dữ liệu user tự cung cấp không tự cấp cho dự án quyền phân phối.
- **M11-T02:** Xác minh schema, units, time, coverage, revision và domain rules; ghi source/version/review date và giới hạn.
- **M11-T03:** Xây adapter thực và integration test có kiểm soát; không tự đưa dữ liệu hạn chế vào Git/CI/release.
- **M11-T04:** Conformance/quality và đối chiếu mẫu với oracle độc lập được phép; không đủ availability thì không claim PIT.
- **M11-T05:** Công bố matrix source/version/profile/coverage/task/mode/rights/test/known limits; `unknown` không tự thành `supported`.
- **M11-T06:** Lifecycle thêm dataset/profile: rights → contract → code → conformance/real-input test → docs → release review.
- **M11-T07:** Trước M07, chọn và qualify một live/delayed feed thực; evidence quyền phải gắn tuple source/version/profile/mode/workflow cùng từng thao tác receive/cache/processing/export, thời hạn và điều kiện nguồn cho phép. Ghi schema, sequence/recovery và clock; evidence nguồn thực ở bước này không phụ thuộc simulator/paper, không tự chứng minh độ đúng paper execution.

**Judge/gate:** phân biệt synthetic và real-data evidence; workflow thực có quyền; missing rights phải từ chối thao tác download/cache/export/distribution trước side effect, không chỉ báo; sai unit, revision thiếu hoặc restricted artifact được xử lý theo policy. M11-T07 phải có evidence quyền cho đúng source/version/profile/mode/workflow và từng thao tác; thử mode/workflow ngoài phạm vi bị từ chối. Không suy nó chứng minh paper execution hoặc mọi dataset.

### M12 — Target OSS release và bàn giao vận hành

**Đầu ra:** release candidate và bản phát hành mục tiêu từ source xác định, với manifest capability được review.

- **M12-T01:** Reconcile M01–M11, FR/NFR và manifest; không tính experimental/mock/skip là supported.
- **M12-T02:** License code và data/model/dependency riêng; support, deprecation, migration, contribution, disclosure và reviewer ownership.
- **M12-T03:** Build artifact, dependency inventory/SBOM và provenance; bắt buộc digest của từng release artifact, gắn digest với manifest, test receipts và approval. Chọn nguồn digest đáng tin cậy; signature/attestation bổ sung theo policy. Inspect dữ liệu, secret và PII.
- **M12-T04:** Chạy full CI, clean-install e2e, compatibility, test-discovery và security trên bytes release; ghi skips/failures.
- **M12-T05:** Thử artifact sửa bytes phải bị từ chối hoặc release blocked khi không xác minh được digest, secret và PII canary trên log/report/artifact, upgrade/migration và rollback/disable fail-closed; giữ evidence.
- **M12-T06:** Công bố docs, matrix, limitations và support; release/commit/push chỉ khi có quyền tương ứng.
- **M12-T07:** Bàn giao support/maintenance có owner, lịch review và quy trình dependency/security updates và regressions cho các profile đã công bố. Kết thúc M12 khi release và bàn giao hữu hạn đạt gate; maintenance là nghĩa vụ liên tục theo dõi riêng, không tuyên bố đã hoàn thành mãi mãi.
- **M12-T08:** Chạy một first usable slice do owner chọn: cài artifact phát hành đúng digest → public application được đóng gói → dữ liệu thực có quyền → kết quả/report; ghi exact artifact digest, source/profile/version/mode/workflow, evidence quyền và giới hạn. Kiểm tra library parity riêng với cùng input/config theo M09-T04; không dùng library-only E2E làm bằng chứng app hoạt động. Không suy một lát cắt chứng minh mọi adapter hay surface.

**Judge/gate:** reviewer đối chiếu artifact digest cuối với manifest, test receipts, approval, rights, security, first-slice E2E, recovery và bàn giao support; bytes đổi sau gate thì chạy lại các gate liên quan và xin lại approval tương ứng. Thiếu test, dữ liệu, approval hay reviewer bắt buộc là `BLOCKED/PARTIAL`, không bù bằng mock.

## 6. Truy vết 15 FR tới task và tình huống kiểm thử

| Yêu cầu | Work package | Verification scenario |
|---|---|---|
| FR-01 rights | M03-T06, M11-T01, M12-T02 | Deny export thiếu quyền; tách data user và data dự án |
| FR-02 normalization | M03-T01–T03, M04-T02 | Sai units/timezone/lossy mapping không bị ẩn |
| FR-03 quality | M03-T03, M11-T04 | Test cấu trúc, miền giá trị, completeness, uniqueness, thứ tự thời gian, bất thường và corrections; error/warning đúng policy |
| FR-04 provenance | M03-T04, M05-T01, M11-T05 | Trace report → run → input/version/transform theo quyền |
| FR-05 universe | M04-T01, M05-T01 | As-of membership/identity; thiếu history báo giới hạn |
| FR-06 corporate actions | M03-T01, M04-T02–T04, M06-T03 | Oracle split/dividend/receivable; raw/adjusted không chú thích và double adjustment bị phát hiện |
| FR-07 backtest config | M06-T01–T06 | Signal/order/fill và cost assumptions được kiểm tra |
| FR-08 reproducibility | M03-T04, M05-T01/T03, M08-T04 | Cùng input/config/environment tái chạy theo tolerance đã đặt |
| FR-09 reports | M05-T05, M09-T02/T04 | Source/assumptions/limits/warnings không bị app bỏ |
| FR-10 AI compatibility | M10-T01–T06 | Discovery/permissions, citation/abstain và injection tests |
| FR-11 core/extensions | M02-T01–T05, M09-T01 | Consumer ngoài thêm adapter không sửa core; incompatible bị chặn |
| FR-12 application | M09-T02–T05, M12-T08 | Clean-install e2e qua app với dữ liệu thực có quyền; app/library parity bao gồm denial |
| FR-13 simulation/real-time | M06-T01–T06, M07-T01–T05, M11-T07 | Clock/fill, stale/gap/recovery; feed thật có quyền đúng tuple và zero live calls ở từng mode kể cả config sai |
| FR-14 RL | M08-T01–T05 | Episode/reward oracle, stop flags và future mutation |
| FR-15 dataset compatibility | M03-T01/T06, M11-T02–T07 | Adapter/feed matrix version/rights/supported/unknown và conformance |

Các NFR gốc: reproducibility → M03-T04/M05-T01/M08-T04; auditability → M03-T04/M10-T01; data safety → M03-T06/M10-T03/M11-T01/M12-T03/T05 (PII và secret canaries trên log/report/artifact); portability → M01-T01/T05/M09-T05; clarity → M05-T05/M11-T05; maintainability → M02-T04/M12-T02; kỷ luật performance claims → M07-T05/M12-T04. Các mũi tên là **plan coverage**, không phải evidence test hay bảo đảm ledger đã chứa mọi yêu cầu có thể có.

**Quy ước tham chiếu:** trong cùng một ô, `M05-T01/T03` nghĩa là `M05-T01` và `M05-T03`; `M03-T01–T03` là dải `M03-T01` đến `M03-T03` bao gồm hai đầu. Tất cả tham chiếu đều phải trỏ tới work package đã định nghĩa trong phần 5.

Tầm nhìn owner: core → M02; data → M03/M11; market/task → M04/M05/M11; simulation real-time → M06/M07; RL → M08; library/framework/application → M02/M09; AI → M10; maintainability/scalability → M01/M02/M07/M12; open-source → M01/M12. Kết quả của từng yêu cầu vẫn cần xét theo gate tương ứng.

## 7. Quyết định, blockers và sequencing

| ID | Cần quyết định / bằng chứng | Phần vẫn có thể nghiên cứu hoặc thiết kế |
|---|---|---|
| D-01, D-02 | Workflow thực, first verification slices, manifest release | Dossier/fixture hợp pháp, không khóa tầm nhìn |
| D-03, D-04, D-12 | Quyền từng nguồn/fixture, license code, reviewers data/security/release | Offline contract/mechanism với dữ liệu hợp pháp; không claim quyền tái phân phối |
| D-05, D-06, D-14 | Market semantics, cost, simulation/RL mode | So sánh options và synthetic profiles, chưa claim venue thực |
| D-07, D-08, D-13, D-15 | Runtime, storage, provenance, public/plugin API và parity | Nghiên cứu, dự thảo spec; không bịa file/API/command |
| D-09, D-10, D-11 | Retention/remote, AI protocol/provider, permissions/evaluation thresholds | Offline safety mechanisms/fixtures; không claim provider hay model evaluation |

Dữ liệu/quyền thiếu chỉ chặn integration/claim tương ứng, không tự chặn toàn bộ nghiên cứu hoặc thiết kế. Các câu hỏi trên không yêu cầu chủ dự án trả lời tất cả ngay lập tức.

| Rủi ro | Task và kiểm soát |
|---|---|
| Scope mở bị tuyên bố hoàn chỉnh vô điều kiện | M00-T01, M11-T05/T06, M12-T01: manifest hữu hạn, lifecycle mở rộng |
| Domain rule bị ép vào core | M02-T01/T05, M04-T03: contract và domain đối chứng |
| Leakage/survivorship/overfitting | M03-T02, M05-T03/T04, M08-T04: future mutation/split và review phương pháp |
| Bar/replay bị coi là fill hay live trading | M06-T04–T06, M07-T04: trace/fidelity/mode isolation |
| AI/plugin vượt quyền hoặc rò dữ liệu | M02-T03, M10-T02/T03, M12-T05: trust/denial/adversarial tests |
| Data license/source không rõ | M03-T06, M11-T01/T05, M12-T02: quyền theo thao tác và nguồn |
| Test rỗng/mock bị báo pass | M01-T03, M12-T04/T05: discovery counts và negative controls |
| Real-time/scalability bị hứa không đo | M07-T05, M12-T04: workload, môi trường và phép đo thực |

## 8. Cách thực thi và cập nhật

1. Chủ dự án đã chấp thuận cấu trúc/ý chính M00–M12; tiếp tục review chi tiết roadmap và dependencies trong quá trình M00, không suy chấp thuận stack hay code.
2. Tiếp tục M00 và triển khai theo chỉ đạo mới nhất, có plan cho từng lát cắt; review spec/plan theo risk và giữ `S02`–`S12` ở trạng thái thực. Lát cắt M02-T02 đã bắt đầu không đồng nghĩa owner phê duyệt toàn bộ M02 hoặc prerequisite đã hoàn tất.
3. Build và test cùng từng milestone; mọi tranche cập nhật [STATUS](STATUS.md), [STATUS.json](STATUS.json), roadmap và docs bằng bằng chứng được đo. Không dồn toàn bộ test/security đến cuối; M12 chạy lại release gates trên bytes cuối.
4. Không khởi tạo Git, commit, push, phát hành hoặc đưa dữ liệu ra ngoài chỉ vì một roadmap đã được tạo; các hành động đó cần quyền tương ứng.

## Sources

[1] https://gymnasium.farama.org/api/env
[2] https://arrow.apache.org/docs/format/Columnar.html
[3] https://modelcontextprotocol.io/specification/2025-06-18/server/tools
[4] https://mlflow.org/docs/latest/ml/tracking
[5] https://packaging.python.org/en/latest/specifications/entry-points
[6] https://arxiv.org/abs/2609.00065
