# M00 — Phương án kiến trúc đa market để review

> **DỰ THẢO / CHƯA PHÊ DUYỆT.** Tài liệu tổng hợp nghiên cứu thành phương án để phản biện, không phải spec hay public API được duyệt. Sau chỉ đạo bắt đầu implementation, lát cắt thử nghiệm M02-T02 đã bắt đầu; phần còn lại của thiết kế chưa được triển khai. [Chương trình milestone](MILESTONE_PROGRAM.md) và [trạng thái](STATUS.md) giữ authority về gate và tiến độ.

## 1. Bài toán, phạm vi và evidence

Researcher/builder cần chọn dataset, market và workflow; dùng library/framework, ứng dụng hoặc AI khi phù hợp. Simulation có thể nhận historical, synthetic hoặc streaming input và cung cấp môi trường RL. Không phải mọi workflow cần market instrument, simulator hay AI. Mục tiêu nhiều market/dataset là **hướng mở**; mỗi phạm vi hỗ trợ và release phải được kiểm chứng hữu hạn, không suy ra từ thiết kế.

Các nghiên cứu đã có chỉ là đầu vào từng phần, không phải lựa chọn dependency hay bằng chứng tích hợp:

- [Qlib/Zipline](research/2026-11-16-m00-reference-study-01.md): xử lý dữ liệu, clock và adjustment tại các commit đã đọc; không chứng minh availability lịch sử hoặc tính tổng quát của một engine.
- [PIT và stream recovery](research/2026-11-16-m00-point-in-time-events.md): đối chiếu vintage ngày, identity và feed-specific recovery; các ví dụ không phải test adapter sản phẩm.
- [Replay/reactive simulation](research/2026-11-16-m00-event-driven-simulation.md): tách fixed input, simulated state và phản ứng của model; không suy market impact thật.
- [RL lifecycle](research/2026-11-16-m00-rl-environment-study.md): xem `terminated`, `truncated`, reset và final observation theo revision tham khảo; chưa chọn framework.
- [AI/plugin](research/2026-11-16-m00-ai-plugin-security.md): tách discovery, quyền, egress và code execution; chưa triển khai controls hay chọn transport.

Nguồn gốc, revision, điều khoản và giới hạn của từng reference nằm trong chính các nghiên cứu trên. Tranche tổng hợp này không fetch nguồn ngoài. Chưa có market, data adapter, research engine, simulator, RL hoặc AI interface trong sản phẩm; Python/uv chỉ là foundation M01 tạm thời.

## 2. Phương án và trade-off

| Phương án | Lợi ích giả thuyết | Phản ví dụ/chi phí cần chứng minh | Trạng thái |
|---|---|---|---|
| Một framework cố định làm toàn bộ core | Dễ tái dùng workflow sẵn có. | Data không có instrument, feed revision/gap, app/library parity và RL có thể không khớp semantics của framework; cần đánh giá version/license và chi phí extension. | Chưa loại hay chọn. |
| Tự xây toàn bộ engine | Chủ động kiểm soát mô hình. | Tăng chi phí maintain, conformance và kiểm chứng từng venue; chưa ước lượng nguồn lực hoặc lợi ích. | Chưa loại hay chọn. |
| **Core contract hẹp + adapter/profile + engine theo capability** | Cho phép các lớp chuyên biệt và nhiều workflow dùng cùng thông tin về scope/quyền. | Có nguy cơ contract quá chung hoặc adapter làm mất semantics; cần hai domain đối chứng, dataset không instrument, consumer ngoài core, đo overhead và kiểm thử parity trước khi quyết định. | **Ứng viên đề xuất**, không phải ADR đã duyệt. |

Không chọn storage, runtime core, engine, wire format, plugin loader, model, transport hay deployment. Một sơ đồ logic không tự quyết định một process/service hay bắt mọi thứ qua một dispatcher vật lý.

## 3. Ranh giới logic đề xuất

```text
              user: library / application / optional AI client
                                  │
                   request + scope + declared intent
                                  ▼
       capability / policy / provenance boundary (logic, chưa chốt process)
             │                  │                       │
             ▼                  ▼                       ▼
      data access         research workflows     simulation / RL bridge
    + adapter/profile    + transform/selection    + clock / ledger
             │                  │                       │
             └────────────► result + limitations ◄─────┘
                                  │
                permitted local result / report / export
```

- **Core contract ứng viên:** identity có namespace/version; references tới dataset/artifact; capability negotiation; structured result/error; context của run, provenance và lifecycle. Không ép mọi observation là OHLCV hoặc mọi record có instrument; không chứa công thức fee, funding, settlement hay calendar của một venue.
- **Adapter nguồn/dataset:** diễn giải schema/units/time/identity theo source và version; trả thông tin mapping, lossiness, quality, availability và rights evidence. Parser không tự cấp quyền. Một source có thể hỗ trợ chuỗi quan sát nhưng không có order book.
- **Domain profile:** calendar/session, instrument lifecycle, precision, corporate actions, funding, settlement và accounting là tập semantics theo profile/version **khi cần**; không suy profile chung cho mọi market. Dữ liệu vĩ mô có thể không cần profile có instrument.
- **Research:** dùng capability dữ liệu trực tiếp; ghi time split, transform fit window, universe, config và benchmark; không bắt buộc có simulator. Không để bước preprocessing fit trên validation/final test.
- **Simulation:** phối hợp clock/order, execution model, ledger và data input theo mode. Input lịch sử bất biến không có nghĩa simulated fill bất biến khi action thay đổi. Latency quan sát và latency mô hình phải tách riêng; không coi bar, missing hoặc forward-fill là bằng chứng thanh khoản.
- **RL bridge:** map observation/action/reward/reset/termination theo simulator, domain và framework/version cụ thể. Giữ thông tin kết thúc và final observation theo adapter thực; reward shaping phải tách khỏi economic P&L và đối chiếu ledger.
- **App/library/AI:** các public path do dự án kiểm soát dùng cùng policy/provenance/error semantics cho capability tương đương. AI là client tùy chọn; tool schema hay lời model không tự cấp quyền. Test cả đường public, direct dispatch và plugin qua API được kiểm soát. Code plugin trusted cùng process có thể thực hiện I/O tùy ý, **không phải sandbox**, nên không hứa chặn nó bằng policy trong cùng process. Isolation chỉ được claim sau khi chọn và test OS boundary tương ứng.

Dependency cụ thể, transport, compatibility matrix và cơ chế thực thi còn phải định nghĩa trong từng spec. Sơ đồ không chứng minh extensibility, an toàn hoặc performance.

## 4. Capability, quyền và trạng thái thông tin

Khả năng kỹ thuật và quyền là **hai trục khác nhau**. Một request gắn phạm vi tối thiểu theo source/version, dataset/profile, operation, mode, workflow, principal và thời điểm/điều kiện quyền khi có. Giá trị/định dạng cụ thể chưa được chốt.

| Capability kỹ thuật | Quyền cho operation | Kết quả ứng viên trước side effect |
|---|---|---|
| `supported` cho đúng scope | Quyền được xác nhận cho đúng operation và điều kiện | Cho phép tiếp tục tới validation và thực hiện theo policy; success vẫn phụ thuộc input/runtime. |
| `unsupported` | Bất kỳ | Trả unsupported có lý do; không tự thay engine/giảm semantics. |
| `unknown` hoặc scope/version không khớp | Bất kỳ | Không claim supported; từ chối hoặc yêu cầu qualification trước thao tác cần capability đó. |
| `supported` | Quyền thiếu, hết hạn, bị thu hồi hoặc không khớp | Từ chối trước download/cache/export/AI egress/distribution tương ứng; không chỉ cảnh báo. |

Đây là policy ứng viên cho **các operation do dự án thực hiện**; xác định authority, chứng cứ và xử lý user-supplied input cần spec riêng. Quyền user cung cấp dữ liệu không tự chuyển thành quyền dự án tái phân phối. `read`, `cache`, `transform`, `export`, `AI egress`, `training` và `redistribution` cần được xét riêng; metadata/hash/log cũng có thể bị hạn chế. Policy phải kiểm tra ở nơi thực hiện effect, không chỉ ở UI hay lời gọi model. Contract deny cần được chứng minh bằng spy/kiểm tra sink có zero side effect, cùng positive control được cấp đúng quyền.

## 5. Dataset, clock và provenance

Các trường dưới đây là khái niệm thiết kế, **không phải schema**:

1. `event/effective` thể hiện kỳ hoặc instant mà observation nói tới; `availability/publication` mô tả lúc thông tin có thể được biết theo evidence nguồn và actor; `observed/ingest` là khi hệ thống nhận. Giữ granularity, timezone/clock basis, uncertainty và revision/lineage hoặc `unknown`.
2. As-of phải xét availability của phiên bản, không chỉ event date. Availability chỉ ở cấp ngày không tự chứng minh thứ tự intraday; thiếu evidence thì không claim PIT. Biên equality và policy bảo thủ cần được đặc tả theo nguồn, không mặc định ngày thành midnight.
3. Identity, session/partition và sequence có namespace/phạm vi của nguồn. Snapshot/delta, duplicate, gap, recovery và depth coverage phải theo profile đã xác nhận; không áp một feed's update-ID/delete rule lên mọi nguồn.
4. Run/report liên kết snapshot/reference được phép, nguồn/schema/profile version, transform và fit window, clock/order, config/model, software/environment, RNG, quality và cảnh báo. Nếu quyền không cho giữ raw data, không hứa có thể tái tạo raw bytes; checksum không chứng minh quyền hay tính đúng.

Khi snapshot/checkpoint không thể publish atomically, spec tương ứng phải mô tả recovery, idempotency và crash points; không suy exactly-once từ retry hoặc một lần chạy thành công.

## 6. Ba ca đối chứng thiết kế

Các số dưới đây là **fixture tổng hợp do thiết kế tự đặt**, không phải dữ liệu hay quy định của venue. Chưa có product tests cho các ca này.

### A — Equity và corporate action

Giả sử cash ban đầu `1.000`, mua khớp `2` shares tại `100`, phí tổng `1`, phần lệnh còn lại bị hủy; cash còn `799`. Với mark `100` và không có tài sản/nghĩa vụ khác, NAV giả định `999`. Một split giả định 2-for-1 biến `2` thành `4` shares và mark `100` thành `50`; cash vẫn `799`, NAV vẫn `999`. Đây là oracle minh họa đã đối chiếu bằng `Decimal`, không là venue rule hay ledger test.

- Profile phải khai báo session, instrument identity, raw/adjusted, phí và policy split; mô hình tự tạo assumption khác phải thể hiện trong report.
- Negative: event/revision công bố sau quyết định không đổi observation/decision trước đó; adjusted series mà lại áp split không được âm thầm double-adjust; thiếu availability không claim PIT.

### B — Perpetual market liên tục

Giả sử một perpetual fixture có multiplier `1` quote-unit/price-unit/contract, long `2` contracts, mark `100`, funding rate `+0,01`; policy giả định long trả khi rate dương. Một lần funding debit là `2 × 100 × 0,01 = 2` quote units. Với collateral ban đầu `1.000`, không fee/P&L/chi phí khác và mark không đổi, equity giả định `998`. Đây chỉ là model fixture đã tính bằng `Decimal`, **không** mô tả công thức funding hay margin của sàn cụ thể.

- Profile cần định nghĩa contract multiplier, notional, funding sign/time, margin/settlement và fee nếu dùng; thiếu thông tin cần `unknown`/unsupported, không mượn policy equity.
- Negative: duplicate funding event không ghi ledger hai lần; thiếu order-book depth không thành bằng chứng fill chắc chắn; event gap phải làm state/recovery hiển thị không đầy đủ.

### C — Chuỗi vĩ mô không có instrument

Quan sát kỳ `2024-12` có `v1=100` khả dụng lúc `2025-01-05T10:00Z`, `v2=103` khả dụng lúc `2025-01-07T10:00Z`; giả định fixture chọn biên `availability <= decision`. As-of ngày 6 trả `v1`; as-of sau ngày 7 trả `v2`. Nếu nguồn chỉ cho **ngày**, không tự suy 10:00 là sau công bố. Chọn task phân tích vĩ mô phải không yêu cầu instrument; task cần gửi order phải từ chối capability thiếu. [Probe số của ví dụ](research/probes/m00_point_in_time_oracles.py) đã chạy độc lập nhưng không chạy VietQuant.

### Các trường hợp chéo cần review/test sau này

- **Identity:** locate giả trùng giữa hai session có thể chỉ hai instrument khác; system event không instrument vẫn hợp lệ.
- **PIT:** future mutation đi qua public research, simulation và RL observation/**info**, không chỉ as-of query đơn lẻ; không fit transform bằng test data.
- **Mode:** historical replay, paced playback, shadow, paper và reactive mô tả input/clock/effect khác nhau. Khi chưa có quyền live execution, public path, direct dispatch và plugin qua API được kiểm soát phải từ chối live order kể cả có dummy live config; test broker spy zero calls cho từng mode. Arbitrary in-process code nằm ngoài claim isolation.
- **Rights/parity:** cùng input/config bị từ chối trước effect qua mọi path dự án kiểm soát khi quyền cache/export/AI không đủ; positive control có quyền thực hiện đúng operation. App không lén bỏ warnings/provenance so với library; AI không thể tự duyệt quyền.
- **RL:** đối chiếu base reward, shaping và P&L với ledger độc lập; kiểm tra `terminated`, `truncated` và final observation ở từng wrapper/version được chọn. Không suy API checker pass thành learning efficacy.

## 7. Truy vết yêu cầu và các gate

Mapping sau chỉ đặt **nghĩa vụ thiết kế**; task và acceptance authoritative nằm ở [MILESTONE_PROGRAM](MILESTONE_PROGRAM.md). Không có ô nào là test/pass thực tế.

| Yêu cầu | Boundary/ca thiết kế | Work package sở hữu |
|---|---|---|
| FR-01 | Quyền theo operation, nguồn và principal; negative rights/parity | M03-T06, M11-T01 |
| FR-02 | Adapter, units, time và lossiness ở A/B/C | M03-T01, M04-T02 |
| FR-03 | Quality, duplicate, gap, correction | M03-T03, M11-T04 |
| FR-04 | Snapshot/reference, version và run lineage theo quyền | M03-T04, M05-T01 |
| FR-05 | Universe/identity as-of; thiếu lịch sử báo giới hạn | M04-T01, M05-T01 |
| FR-06 | A: split, raw/adjusted, double adjustment | M03-T01, M04-T02, M06-T03 |
| FR-07 | A/B: clock, fills và cost assumptions | M06-T01, M06-T04 |
| FR-08 | Snapshot/config/transform/environment/RNG và tolerance | M03-T04, M05-T01, M08-T04 |
| FR-09 | Report nguồn, assumptions, warnings và limitations | M05-T05, M09-T04 |
| FR-10 | AI client, source-bound claims/abstention và quyền | M10-T01, M10-T04, M10-T06 |
| FR-11 | Core/version/capability và extension consumer | M02-T01, M02-T02, M02-T05 |
| FR-12 | App dùng public capability; parity bao gồm denial | M09-T02, M09-T04, M12-T08 |
| FR-13 | Historical/reactive/feed/mode và zero live calls | M06-T05, M07-T03, M07-T04, M11-T07 |
| FR-14 | RL lifecycle, reward và observation | M08-T01, M08-T02, M08-T03 |
| FR-15 | Adapter qualification theo exact source/profile/scope | M03-T01, M11-T05, M11-T06 |

`M11-T07` qualify feed thực và quyền trước phần M07 dùng feed đó; synthetic-only không đóng M07. `M09/M10` phải ánh xạ dependency theo capability thực trước khi chọn workflow; các cạnh động và cycle vẫn chưa được giải quyết. M00 cần review và owner approval spec/plan M01 theo gate đã ghi; `S02–S12` chưa được phê duyệt. Lát cắt M02-T02 đã bắt đầu theo chỉ đạo mới của owner, không đợi đóng S02.

## 8. Cần giải quyết trước khi build các subsystem sau

- Review candidate với đối chứng ở §6 và traceability ở §7; xác định owner/reviewer, phân loại finding và phê duyệt phạm vi/revision thực tế theo program. Lát cắt M02-T02 bắt đầu theo chỉ đạo implementation mới, không là approval thiết kế tổng thể.
- Chọn first workflow và data/profile được quyền, không biến lựa chọn đầu tiên thành giới hạn tầm nhìn. Xác định license code riêng với data/model/dependency.
- Định nghĩa các API/schema, version, storage/retention, principal/quyền, trust boundary, lifecycle, test oracle và rollback cho từng subsystem trước khi xin execution authorization.
- Đánh giá reproducibility, latency và workload bằng protocol phù hợp sau khi có implementation; hiện **không có benchmark** hay compatibility claim.

M00/M01/M02 vẫn `in_progress`. Không có live trading, real-data qualification, remote CI, security audit hoặc open-source release được ngầm phê duyệt ở đây.
