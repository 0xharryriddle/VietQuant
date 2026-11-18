# VietQuant Research Kit: kiến trúc và lộ trình xây dựng

> **ĐÍNH CHÍNH PHẠM VI:** Chủ dự án sau đó xác nhận định hướng open-source đa thị trường/đa tác vụ, library/framework/application, AI-compatible, simulation và RL. Các mục chỉ giới hạn sản phẩm ở cổ phiếu Việt Nam, yêu cầu một sàn EOD là hướng chính, hoặc trì hoãn library/application/AI trong tài liệu dưới đây chỉ là **giả định lịch sử cho một case**, không còn là phạm vi sản phẩm. Xem [định hướng chủ dự án](../OWNER_INTENT.md). Giữ nguyên nguồn, kết quả và giới hạn của nghiên cứu gốc; không suy bằng chứng từ case cổ phiếu sang các thị trường khác.

> **Trạng thái: nghiên cứu kỹ thuật từng phần; chưa phải kiến trúc được phê duyệt hay implementation.** Tại thời điểm nghiên cứu ban đầu repo chỉ có tài liệu; hiện trạng được cập nhật tại [STATUS](../STATUS.md). Tài liệu này không xác nhận nhu cầu thị trường hoặc quyền dùng/tái phân phối dữ liệu.

## Mục tiêu đọc

Sau tài liệu này, người đọc có thể:

- Phân biệt phần lõi VietQuant cần tự định nghĩa cho thị trường Việt Nam với phần có thể học từ Qlib và Zipline Reloaded.
- Chọn thứ tự build có thể kiểm tra, giữ quyền dữ liệu và độ đúng phương pháp làm các gate đầu tiên.
- Nhận diện quyết định còn cần chủ dự án chốt trước khi có adapter dữ liệu hoặc backtest production-like.

## Phạm vi và giới hạn

**Phạm vi đang giả định:** bộ công cụ nghiên cứu/backtest cổ phiếu Việt Nam, ưu tiên nghiên cứu lặp lại được và audit được. Đây là diễn giải từ tài liệu dự án hiện có, không phải xác nhận phân khúc người dùng, nhu cầu hay hình thức giao diện.

**Bao gồm:** kiến trúc dữ liệu, provenance, market semantics, baseline backtest, quản lý thí nghiệm, phương án AI trong quy trình nghiên cứu và thứ tự tranche. **Không bao gồm:** chọn vendor, đánh giá pháp lý cuối cùng, live trading, lời khuyên đầu tư, khuyến nghị alpha, benchmark hiệu năng hay kết quả backtest. Tài liệu cũ để AI sau MVP là một **đề xuất chưa được duyệt**, không phải quyết định loại AI khỏi sản phẩm.

**Bằng chứng cục bộ:** hiện trạng repo và các đề xuất nền được ghi trong `docs/STATUS.md`, `docs/PRODUCT.md`, `docs/ARCHITECTURE.md`, `docs/DATA_GOVERNANCE.md`, `docs/METHODOLOGY.md`, `docs/ROADMAP.md` và `docs/OPEN_DECISIONS.md`. Không có code/runtime nào để kiểm thử trong tranche này.

## Vấn đề - nghiên cứu khó tái lập nếu data contract và giả định giao dịch không tường minh

Nếu phiên bản dữ liệu, universe, thời điểm biết thông tin, corporate actions hay chi phí thay đổi giữa các lần chạy, kết quả lịch sử khó đối chiếu; engine chạy được không chứng minh kết quả nghiên cứu hợp lệ. Đây là rủi ro thiết kế hợp lý để xử lý, nhưng mức độ đau đớn và người dùng sẵn sàng sử dụng kit vẫn là giả thuyết chưa được phỏng vấn/xác nhận.

Qlib cho thấy ranh giới data-handler có thể tách loader, preprocessing và interface fetch, đồng thời không buộc mọi data handler dùng cùng biểu diễn nội bộ.[6] Qlib v0.9.8 có experiment recorder, executor và kiểu order.[5][23][24] Lớp position có định nghĩa trì hoãn tiền mặt, nhưng phần này chưa chứng minh Qlib mô phỏng đúng thanh toán tại Việt Nam.[25] Release v0.9.8 hạn chế tải artifact thực thi theo mặc định, một bài học phù hợp với kit nhận dữ liệu do người dùng tạo.[4] Zipline Reloaded có DataPortal kết hợp asset lookup, trading calendar, bar readers và adjustment reader.[7] Các quan sát kỹ thuật này không chứng minh có người cần hay sẽ dùng sản phẩm.

```text
Nguồn + quyền + thời điểm biết dữ liệu
                 │
                 ▼
       Import / source adapter
                 │
                 ▼
 Chuẩn hóa + kiểm tra chất lượng
                 │
                 ▼
 Dataset snapshot + lineage + policy version
                 │
                 ▼
 Nghiên cứu → decision/order → execution model
                 │
                 ▼
 Báo cáo + run manifest + giới hạn
```

Đây là luồng mục tiêu được đề xuất, chưa tồn tại trong repo.

## Phương án - không chọn engine trước khi chứng minh contract Việt Nam

| Hướng | Cái được | Trade-off / giới hạn | Đánh giá sơ bộ |
|---|---|---|---|
| Tự viết toàn bộ data, research và backtest stack | Kiểm soát tối đa semantics, API và hành vi | Phạm vi lớn; dễ tái tạo lỗi đã được xử lý ở engine trưởng thành; tốn công bảo trì | Không khuyến nghị làm nguyên khối |
| Dùng Qlib làm khung research, thêm adapter và rule Việt Nam | Có data-handler, workflow/recorder và cấu trúc decision/execution để khảo sát trực tiếp | Là framework rộng; handler/backtest, artifacts và giả định thị trường cần thẩm định; bản thân Qlib không chứng minh tương thích HOSE | Ứng viên cho spike, chưa chọn làm dependency lõi |
| Dùng Zipline Reloaded làm backtest engine | Calendar/asset/data portal/adjustment được tách thành cơ chế rõ; header file đã đọc ghi Apache-2.0 | License toàn repo tại pin cần đọc lại; mô hình lịch, asset lifecycle và corporate actions cần Việt Nam hóa; integration scope có thể vượt MVP | Ứng viên cho spike nếu daily event-driven simulation là nhu cầu ưu tiên |

**Khuyến nghị hiện tại:** xây trước một lõi miền Việt Nam mỏng, có hợp đồng và fixture kiểm thử; nghiên cứu Qlib/Zipline như ứng viên có thể sử dụng thông qua adapter. Chưa có bằng chứng về chi phí chuyển đổi hay khả năng thay thế chúng cho nhau. Chưa quyết định import trực tiếp, fork hay tự viết engine. Sau khi data contract và một case thị trường đã chốt, chạy spike so sánh hai backend trên cùng fixture. Như vậy không khóa sớm vào engine trong khi các semantics dữ liệu còn mở.

Qlib v0.9.8 được phát hành ngày 2026-10-08; commit tag đầy đủ là `54355232463878d2eebb91fe0ee5fa7fa1f5976c`.[4][22] File `LICENSE` của tag ghi MIT.[17] Zipline Reloaded được đọc tại commit `b3dfc1b6cda4409506e94913b622a8c2e5e56b75`; header của file `data_portal.py` ghi Apache-2.0, còn license toàn repo tại commit đó chưa được đọc riêng.[7] README của commit mô tả hệ thống backtest theo sự kiện.[18] Các quan sát này không quyết định license cho VietQuant.

### Giới hạn - cơ chế gốc không đồng nghĩa với Việt Nam-ready

- **Qlib:** `DataHandlerABC` tách data loader, xử lý và giao diện fetch; `Recorder` mô tả trạng thái run và ghi thí nghiệm.[5][6] `Order` mô tả `amount` là lượng đã điều chỉnh và có `deal_amount`, trong khi phần position được đọc chỉ mô tả trì hoãn cash theo bước thực thi.[24][25] Vì thế adapter cần quy định chính xác đơn vị, adjustment và khả năng bán/nhận tiền; chưa thể suy Qlib tự xử lý đầy đủ ngày thanh toán Việt Nam.
- **Zipline:** `DataPortal` nhận calendar, asset finder, reader và adjustment reader. Trong nhánh history cho trường `price`, code forward-fill một số giá rồi đưa các giá sau `asset.end_date` về missing; các minute bar missing ở helper tương ứng được mô tả là NaN.[7] Vì thế không được suy mọi trường hoặc mọi dữ liệu thiếu đều được xử lý giống nhau; cần kiểm thử suspension, không giao dịch và stale price theo contract của VietQuant.
- **Chưa được đo:** chưa cài/chạy hai engine, chưa so sánh output, dependency hay thời gian tích hợp. Các trade-off trong bảng là nhận định thiết kế, không phải kết quả benchmark. README Qlib tại tag vẫn chứa dòng gọi hardening là “unreleased”, trong khi release notes v0.9.8 liệt kê thay đổi này; trạng thái phân phối package và khả năng tương thích phải được kiểm tra riêng trước khi pin dependency.[4][16]

## Giải pháp - lõi dữ liệu trước, backtest sau

Các thành phần nên có ranh giới độc lập:

- **Source registry và quyền:** ghi provider, dataset/scope, điều khoản và ngày rà soát, thao tác được phép (đọc, lưu, cache, biến đổi, báo cáo, chia sẻ), attribution và điều kiện xóa. Trạng thái chưa rõ quyền phải chặn adapter/phân phối theo mặc định.
- **Instrument master theo thời gian:** định danh nội bộ ổn định; mã, sàn, ngày niêm yết/ngừng giao dịch/đổi mã có khoảng hiệu lực và provenance. Không giả định ticker là định danh vĩnh viễn.
- **Market data:** bars giữ đơn vị, timezone/session, source revision, thời điểm hiệu lực và thời điểm quan sát/nhận dữ liệu. Phân biệt raw series với adjusted view; không ghi đè lịch sử âm thầm khi backfill/correction.
- **Corporate-action ledger:** sự kiện dạng dữ liệu có nguồn và policy version; phân biệt ngày công bố, ngày ex-right/ex-dividend, record date, ngày thanh toán/hiệu lực, tỷ lệ và loại quyền. Quy tắc tính adjusted series không được hard-code trước khi đối chiếu với nguồn và mục đích nghiên cứu.
- **Quality report:** lỗi chặn, cảnh báo và missingness phải đi theo snapshot/run; checksum chỉ nhận diện thay đổi nội dung, không chứng minh nguồn hoặc quyền.
- **Research run:** input snapshot, universe, thời điểm thông tin, strategy/config, phiên bản code/môi trường, giả định chi phí, output và warning nằm trong manifest. Dùng định dạng dữ liệu thụ động cho artifact trao đổi; không tự động unpickle artifact không tin cậy.
- **Backtest MVP:** event/decision và execution giả định tách biệt. Báo cáo fill/partial fill, cash/position và chi phí chưa mô hình hóa; không giả lập khớp lệnh vượt khả năng dữ liệu.

### Hợp đồng - các bản ghi tối thiểu để triển khai thử

Bảng dưới là **field đề xuất**, chưa phải schema hay API đang tồn tại. Phiên bản chính xác, kiểu dữ liệu, mã lỗi và hình thức lưu phải được quyết định trong spec trước khi code.

| Bản ghi | Khóa và nội dung tối thiểu | Điều kiện bắt buộc / xử lý thiếu |
|---|---|---|
| Instrument | `instrument_id`, `venue`, `symbol`, khoảng hiệu lực của symbol, loại công cụ, trạng thái, `source_id` | Một symbol có thể thay theo thời gian; chặn join mơ hồ hoặc chồng khoảng hiệu lực trong cùng phạm vi. Ngừng niêm yết không đồng nghĩa tự xóa lịch sử. |
| Session | `venue`, `session_date`, múi giờ, trạng thái giao dịch, version của lịch và nguồn | Không tự coi mọi ngày thường đều là phiên; vắng lịch phiên cần báo lỗi thay vì tự tạo phiên. Quy định phiên/lịch sử theo sàn còn chưa được xác nhận đầy đủ. |
| Bar | `instrument_id`, session, OHLCV, đơn vị giá/khối lượng, raw/adjusted, nguồn, revision, thời điểm nhận | Không âm thầm đổi đơn vị hoặc fill missing. Phân biệt phiên nghỉ, ngừng giao dịch, không khớp và bản ghi bị thiếu; OHLCV đơn độc không chứng minh khớp được lệnh giả lập. |
| Event quyền | `event_id`, instrument, loại quyền, thông tin công bố, ex-date, record date, pay/effective date nếu có, tỷ lệ/giá trị, nguồn, revision | Giữ thông tin nào đã biết và thời điểm biết; event thiếu điều kiện tính thì chặn hoặc gắn hạn chế theo loại nghiên cứu, không bịa công thức. |
| Snapshot | mã snapshot, source/dataset revision, phạm vi và as-of, version normalize/policy, checksum nếu được phép, quality report, ràng buộc chia sẻ | Cùng tên snapshot không được âm thầm đổi nội dung; nếu quyền không cho lưu hoặc chia sẻ dữ liệu, manifest chỉ lưu metadata/reference được phép và nêu giới hạn tái lập. |
| Run | snapshot IDs, mã chiến lược, config, universe-as-of, thời gian signal/decision/fill, rule version, chi phí, seed/môi trường, trial identity và cảnh báo | Cùng input được quyền truy cập và cấu hình có thể tái chạy trong môi trường đã pin, với equality hoặc tolerance được đặt **trước**. Failure/abstention phải có trạng thái và lý do. |

**Điểm thời gian khác nhau:** `effective_at` nói dữ kiện áp dụng khi nào; `available_at` là thời điểm dữ kiện hoặc phiên bản được công bố/biết một cách có căn cứ; `ingested_at` là lúc kit nhận dữ liệu. Tệp lịch sử tải hôm nay không tự chứng minh giá trị của nó đã được biết tại ngày quá khứ. Nếu không có lịch sử sửa đổi hoặc bằng chứng `available_at`, phải gắn nhãn không xác minh được point-in-time; không phát ra khẳng định “không look-ahead”.

### Ca thử - bất biến và kết quả kỳ vọng

Các ca sau là **fixture tổng hợp**, không phải dữ liệu hay quy tắc giao dịch Việt Nam. Số được chọn để dễ kiểm tra kế toán; không lấy các giá trị làm mặc định về thuế, phí, giá tham chiếu hay thời hạn thanh toán.

| Case | Input/hành động | Oracle cần kiểm tra | Lỗi phải bị phát hiện |
|---|---|---|---|
| C1 — thời điểm tín hiệu | Sau khi bar của phiên `t` đóng, tạo signal; giả định order chỉ có thể được xử lý ở phiên hợp lệ tiếp theo | Không có fill trước khi signal khả dụng; báo rõ giá fill là giả định, không phải chứng cứ thị trường đã khớp | Chỉ thay dữ liệu sau `t` mà quyết định tại `t` thay đổi; tự fill bằng giá đóng đã dùng tạo signal |
| C2 — cổ tức tiền | Trước ex-date giữ 10 cổ phiếu, giá 100; fixture giả định quyền 5/cổ phiếu, giá tham chiếu minh họa sau ex là 95, chưa phí/thuế | Giá trị trước = 1.000; sau ex: cổ phiếu 950 + khoản phải thu 50 = 1.000. Đến ngày trả trong fixture chuyển khoản phải thu sang tiền đúng một lần | Bỏ quyền, ghi tiền hai lần hoặc vừa dùng total-return-adjusted series vừa cộng cổ tức |
| C3 — chia tách | Fixture giả định 10 cổ phiếu giá 100 được chia 2:1; giá mô hình hóa 50 | Số lượng thành 20, giá trị 1.000 trước/sau trong mô hình không phí | Chỉ đổi giá mà không đổi số lượng, hoặc xử lý event hai lần |
| C4 — sửa dữ liệu | Hai revision cùng instrument/session có giá trị khác nhau; revision mới xuất hiện sau thời điểm quyết định mô phỏng | Snapshot cũ không đổi; query theo `available_at` chỉ dùng revision được chứng minh đã khả dụng, hoặc dừng nếu không có bằng chứng | Dùng bản sửa như thể đã biết trong quá khứ; ghi đè snapshot và vẫn giữ cùng danh tính |
| C5 — mã/hủy niêm yết | Một instrument đổi symbol; instrument khác rời universe trong kỳ | Join đúng theo instrument và khoảng hiệu lực; lịch sử của mã rời vẫn có thể được biểu thị | Dùng ticker hiện tại làm danh tính duy nhất hoặc loại công cụ đã rời khỏi toàn bộ lịch sử |
| C6 — missing/suspension | Một phiên không có bar và một phiên có trạng thái ngừng giao dịch | Phải phân biệt nguyên nhân và báo không thể xác định nếu nguồn thiếu trạng thái; không tự coi stale price là giá có thể fill | Forward-fill thành lệnh đã khớp hoặc coi vắng dữ liệu là thị trường đóng |

Các phép tính C2/C3 đã được kiểm lại bằng Python `decimal`: cả giá trị trước và sau đều bằng `1000` trong mô hình tổng hợp. C2 phân biệt **giá trị tài sản kinh tế** (bao gồm khoản phải thu) với **tiền có thể sử dụng**; không mặc định cổ tức dùng được trước ngày trả. Chưa chạy các case trên product code vì product code chưa tồn tại.

### Quyết định - protocol spike engine sau khi được duyệt

Đầu vào là cùng một tập fixture C1–C6 đã có oracle, cùng calendar giả lập, chi phí, universe và thứ tự sự kiện. Chạy từng adapter với phiên bản dependency được pin; ghi trace `input → signal → order → fill → cash/position → report` và so sánh từng sự kiện, không chỉ tổng return. Nếu engine không hỗ trợ một case, ghi `unsupported` cùng lý do; không loại case đó khỏi mẫu so sánh. Kết quả bao gồm: pass/fail/unsupported theo từng case, hành vi mặc định phải vô hiệu hóa, phạm vi custom code, license nghĩa vụ, khả năng tái lập và dependencies. Chỉ lựa chọn backend khi owner chấp nhận trade-off; chưa chạy spike trong nghiên cứu này.

### Phương án - tổ chức mã và runtime ban đầu

Một **ứng viên**, chưa được duyệt: Python package chạy local với library là giao diện lõi; CLI nhỏ cho import/validate/run là giao diện thuận tiện, notebook gọi library thay vì chứa logic riêng. Python đáng xem vì hai tham khảo được khảo sát đều có code Python; chưa có đo lường để nói đây là stack tối ưu. Cấu trúc sau chỉ là tên miền chức năng, không khẳng định file đã tồn tại:

```text
vietquant/
  contracts/       instrument, session, bar, event, policy, error
  sources/         source registry + reader của input đã có quyền
  quality/         kiểm tra schema, thời gian, đơn vị và missingness
  snapshots/       manifest, version, policy và truy xuất snapshot
  research/        universe-as-of, signal, evaluation protocol
  execution/       decision, fill assumption, cash/position, costs
  reports/         trace, metrics, assumptions, warning, run manifest
  cli/             lớp mỏng gọi library; không quyết định semantics
tests/             fixture tổng hợp và test hợp đồng độc lập engine
```

Không cần chọn Parquet/DuckDB hay một database ở thời điểm này. Cần so sánh một phương án file-local với SQLite theo kích thước dữ liệu thực, portability và quyền lưu; cả hai chỉ là ứng viên. Dữ liệu chia sẻ nên ở dạng thụ động, không mặc định thực thi pickle/script hoặc gửi nội dung sang cloud. Cần một dependency lock và lệnh kiểm tra duy nhất phản ánh các gate sẽ chốt trong CI, nhưng hiện chưa có manifest, CI hay lệnh chạy. Tái lập phải chỉ rõ so sánh **nội dung logic** hay **byte-for-byte**, vì metadata và môi trường có thể khác dù kết quả số tương đương.

## Phương án - AI là giao diện nghiên cứu, không là nguồn chân lý

Vì giả thuyết sản phẩm hướng AI-native cần được xem xét, không nên tự chốt “AI sau MVP” chỉ từ tài liệu ban đầu. **Đề xuất cần owner duyệt:** đặt một trợ lý nghiên cứu vào lát cắt đầu tiên bên cạnh lõi dữ liệu xác định được, thay vì xây chatbot tài chính tổng quát. Đây là giả thuyết sản phẩm chưa có bằng chứng người dùng; Qlib có liên kết RD-Agent trong README nhưng vòng này chưa đọc code, chưa đánh giá và không khẳng định tương thích với VietQuant.[16]

**Việc trợ lý làm:** nhận câu hỏi nghiên cứu do người dùng đặt, yêu cầu thông tin còn thiếu, đề xuất một research protocol có cấu trúc và chỉ ra dữ liệu/giả định cần thiết; sau khi người dùng duyệt, gọi các thao tác đọc/kiểm tra/chạy mô phỏng đã được giới hạn. Kết quả hiển thị hypothesis, nguồn hỗ trợ, nguồn thiếu, timestamp, trial đã chạy và caveat. Người dùng xem, sửa hoặc bác đề xuất; AI không đưa khuyến nghị mua/bán hay ra lệnh giao dịch.

```text
Câu hỏi của người nghiên cứu
  → AI đề xuất protocol có cấu trúc và nêu dữ kiện thiếu
  → validator xác định quyền, schema, thời điểm và phạm vi
  → người dùng duyệt protocol / lần chạy
  → hàm dữ liệu + mô phỏng xác định được thực thi trong giới hạn
  → kết quả + nguồn + trace + cảnh báo để người dùng kiểm tra
```

**Ranh giới kiểm soát đề xuất:**

- Một provider client quản lý model ID chính xác khi đánh giá, secrets, timeout, retries và version prompt; model/provider chưa được chọn. Không gửi dữ liệu người dùng hay tài liệu có bản quyền sang provider nếu chưa có quyền và đồng ý phù hợp.
- Output của model qua schema có version, validator và tối đa một lần sửa có giới hạn; sai schema hoặc thiếu nguồn thì fail/abstain, không parse văn xuôi bằng regex để lén tiếp tục.
- Văn bản truy xuất và input người dùng là dữ liệu không tin cậy, không phải chỉ thị. Citation phải gắn đúng tài liệu/phiên bản/vị trí, thời điểm công bố và quyền lưu; thiếu hoặc mâu thuẫn thì nêu rõ, không biến absence thành bằng chứng sự kiện không tồn tại.
- AI chỉ được đề xuất tác vụ từ danh sách capability được duyệt; không tùy ý chạy shell, Python hoặc giao dịch. Bất kỳ sandbox thực thi code tương lai nào cần thiết kế và kiểm chứng riêng; timeout/token/tool/cost budget áp cho cả run và các nhánh.
- Tách bước **đề xuất → duyệt → chạy**; approval cho một protocol không cho quyền lộ dữ liệu sang nhà cung cấp khác hoặc chạy một protocol đã bị sửa.

**Đánh giá trước khi tuyên bố hữu ích:** tạo tập câu hỏi và tài liệu được phép sử dụng, có ground truth được reviewer gán và tách khỏi tập điều chỉnh prompt. So sánh cùng bộ task với baseline không AI hoặc workflow hiện tại nếu tiếp cận được; đo tách biệt khả năng tìm đúng nguồn, claim có nguồn, protocol hợp lệ, đúng abstention, tỷ lệ phải sửa và chi phí/thời gian thực tế. Bộ case phải có nguồn mâu thuẫn, tài liệu scan lỗi, dữ liệu chưa công bố tại thời điểm mô phỏng, prompt injection và yêu cầu khuyến nghị cá nhân hóa. Chọn ngưỡng trước khi chạy; chưa có dataset, baseline, model, ngưỡng hay kết quả thực nghiệm.

## Hướng dẫn - thứ tự tranche có gate kiểm chứng

| Tranche đề xuất | Kết quả cần làm | Gate để đi tiếp |
|---|---|---|
| 0. Chốt phạm vi | Chủ dự án chốt người dùng/flow ưu tiên, thị trường/sàn, tần suất, horizon, license phần mềm và cách phân phối artifact | Có quyết định ghi trong `OPEN_DECISIONS.md`; giả thuyết user được kiểm tra riêng, không suy từ research kỹ thuật |
| 1. Data contract và policy | Schema tối thiểu cho instrument, daily bar, trading calendar, source revision và corporate-action event; registry quyền; ranh giới raw/adjusted | Mọi trường có semantics, timezone/units, source/observed/effective time, missing/correction rules; review nguồn và quyền trước adapter |
| 2. Core data + fixtures | Import cục bộ từ tệp mà người vận hành có quyền; normalization, validator, snapshot/manifest và quality report | Synthetic/golden tests cho duplicate, missing session, correction, đổi mã, suspension/delisting và sự kiện quyền; lỗi thiếu semantics phải fail closed |
| 3. Baseline nghiên cứu | Oracle/reference nhỏ trên fixture, không tự viết full engine; tách signal time, order time, execution assumption và fee model | Cùng input/config trong môi trường đã khóa tái tạo kết quả theo equality/tolerance định nghĩa trước; report nêu mọi phí/ràng buộc chưa mô hình |
| 4. Engine decision | Spike Qlib vs Zipline Reloaded bằng cùng dataset, calendar, corporate-action cases và execution assumptions | Chọn theo độ đúng fixture, độ phức tạp dependency, khả năng thay provider và khả năng audit; không theo số stars hoặc demo |
| 5. UX và nguồn thật | Chọn CLI/notebook/library theo workflow đã xác nhận; xét vendor và data access | Nguồn cụ thể có hợp đồng/điều khoản được review, quyền lưu/cache/xuất rõ, correction semantics được kiểm tra; không đóng gói dữ liệu mặc định |
| Nhánh AI-native | Thiết kế song song với data contract; quyết định có đưa AI vào MVP sau khi owner duyệt use case | Không triển khai/công bố AI trước khi có quyền, eval corpus, citation checks, abstention, human review và threat model phù hợp |

Không cần bắt đầu bằng UI lớn, distributed storage, cloud service, training model riêng hay data marketplace. Một AI client hẹp có thể là giao diện của lát cắt đầu tiên nếu owner chọn hướng AI-native, nhưng không thay các blocker: ai cần công cụ, dữ liệu nào được phép, và semantics nào làm kết quả đáng tin.

## Ràng buộc - dữ liệu và quy tắc thị trường Việt Nam cần lưu riêng

VSDC đăng lại thông tin của Ủy ban Chứng khoán về record date, danh sách người có quyền, và phân bổ theo tỷ lệ do tổ chức đăng ký công bố. Bài này nêu ex-dividend date là ngày làm việc liền trước record date, giao dịch mua trong ex-date không nhận quyền, và giá tham chiếu có thể được điều chỉnh theo hướng dẫn áp dụng.[29] Đây là tài liệu giải thích tại thời điểm công bố, không thay thế việc đối chiếu quy định và ngoại lệ có hiệu lực cho từng sự kiện. Đề xuất: giữ event, các ngày có ý nghĩa khác nhau, tỷ lệ/amount, source, thời điểm công bố/nhận biết và policy dùng khi tạo series; không chỉ lưu một cột “adjusted price”.

Biểu phí HOSE phân biệt gói market-data/display và non-display, tần suất realtime/delayed/end-of-day, cùng Webservice/API; đây là bằng chứng dữ liệu thị trường là dịch vụ có điều kiện thương mại, không phải bằng chứng một bộ dữ liệu cụ thể được phép tái phân phối trong open-source kit.[21] Chưa xác nhận tính hiệu lực hiện hành hay mức phí áp dụng của biểu giá này. Kết luận thực dụng: chọn adapter/vendor là decision gate riêng; không crawler, scrape, publish raw data hay dùng dữ liệu của fixture/benchmark khi chưa được cấp quyền.

## Pitfall - backtest tái chạy được chưa chắc có giá trị suy luận

Bài nghiên cứu về Probability of Backtest Overfitting định nghĩa rủi ro selection khi cấu hình tốt nhất trong mẫu không còn tốt ngoài mẫu; đề xuất CSCV để đánh giá xác suất overfit và nêu rằng holdout tiêu chuẩn không tính số lần thử cấu hình trước khi chọn.[28] Do đó run manifest cần ghi số trial và quá trình chọn lựa, không chỉ strategy cuối cùng. Walk-forward và kiểm tra selection/overfitting trả lời các câu hỏi khác nhau; chọn protocol cần gắn với estimand và horizon, không coi một metric hay một lần split là chứng nhận chung.

Với scope còn chưa chốt, acceptance ban đầu nên là tính đúng của data/time semantics và traceability, không phải Sharpe, lợi nhuận hay benchmark hơn đối thủ. Các kiểm tra phương pháp cần có kiểm soát chống look-ahead, universe theo lịch sử hoặc disclosure rõ khi thiếu delisted/membership history, sensitivity theo chi phí và thời điểm fill, cùng split thời gian không rò label. Không dùng số liệu nghiên cứu thị trường khác để dự báo độ lớn bias tại Việt Nam.

## Giới hạn - điều chưa được chứng minh

- Không có phỏng vấn, khảo sát, phân tích người dùng hoặc bằng chứng willingness-to-use; product-market fit chưa được nghiên cứu.
- Chưa xác định HOSE, HNX hay UPCoM, daily/minute, universe và lịch sử cần hỗ trợ.
- Chưa đọc điều khoản hợp đồng của vendor nào hoặc xác nhận quyền phân tích, lưu trữ, derived data, chia sẻ hay tái phân phối.
- Tài liệu VSDC và biểu giá HOSE được dùng để định hướng các field và gate; chúng không phải bộ đặc tả đầy đủ cho tất cả corporate actions, order constraints, tax/fee hay execution. Hai tài liệu quy tắc chỉ số HOSE mới xuất hiện ở kết quả tìm kiếm, chưa được đọc nội dung gốc và chưa làm căn cứ cho kết luận.
- Chưa chạy benchmark code, adapter hay backtest; không có kết quả thực nghiệm/hiệu năng để khẳng định.
- Qlib và Zipline là hai tham khảo được đọc trực tiếp, không phải khảo sát bão hòa toàn bộ ecosystem. Tìm kiếm hỗ trợ OMH `omh_search` báo `backend_unavailable`; nghiên cứu tiếp tục bằng công cụ tìm/đọc thủ công. Đếm theo từng lần search và từng trang được yêu cầu trong batch: **16 search + 17 lượt đọc = 33 attempts**, trong đó một lượt đọc thất bại; ngân sách ban đầu là tối đa 5 query và 18 search/read attempts. Sau khi tuyên bố dừng vẫn phát sinh 4 search và 2 lượt đọc. Việc vượt giới hạn là lỗi thực hiện, không phải bằng chứng về độ bao phủ; nghiên cứu là **partial**, không exhaustive/saturated.
- Paper về Scientific Agent Skills được dùng để ghi nhận phương pháp hỗ trợ nghiên cứu; thông tin tác giả trong citation lấy từ bản ghi arXiv đã cache ngày 2026-11-16, chưa tái kiểm tra trạng thái tạp chí hay phiên bản mới nhất sau khi dừng mạng.[30]

## Quyết định - plan feed cho chủ dự án

**Drivers:** semantics theo thời gian, quyền nguồn, khả năng tái lập, scope nhỏ, artifact an toàn.

**Phương án khả thi:**

- Chọn một daily-eod scope đơn sàn như ứng viên MVP sau khi chủ dự án quyết định; dùng local licensed input và synthetic fixtures ban đầu.
- Xây data/provenance/corporate-action contract độc lập trước khi chọn engine; sau đó spike Qlib/Zipline trên cùng fixture.
- Giữ report/run manifest deterministic, không đưa data gốc vào repo hoặc artifact mặc định.

**Ứng viên chưa chọn:** Qlib làm framework trực tiếp; Zipline Reloaded làm engine; tự viết engine hoàn chỉnh. Nghiên cứu hiện chưa xác nhận fit/chi phí tích hợp đủ để chọn một hướng.

**Không đề xuất cho MVP:** live trading, live data feed, UI nhiều dạng, cloud service bắt buộc, training model riêng và claims về alpha/lợi nhuận. **AI vẫn là lựa chọn mở:** đề xuất ưu tiên một trợ lý nghiên cứu hẹp có kiểm soát; tài liệu cũ xếp AI sau MVP chưa được duyệt và cần chủ dự án quyết định.

**Blockers để chủ dự án quyết định:** (D-01) người dùng/flow; (D-02) venue/frequency/history; (D-03) vendor và quyền; (D-04) software license; (D-05) raw/adjusted/corporate-action semantics; (D-06) fee/tax/execution; (D-07) snapshot/provenance; (D-08) runtime/UX/storage. Research không tự đóng bất kỳ quyết định nào.

## Phụ lục A — Thuật ngữ

- **Point-in-time data:** phiên bản thông tin mà một người dùng giả định có thể biết tại thời điểm quyết định, khác với giá trị được hiệu chỉnh/cập nhật về sau.
- **Corporate action:** sự kiện như cổ tức, chia/gộp, quyền mua hay phân bổ quyền có thể ảnh hưởng sở hữu, giá hoặc return.
- **Provenance:** thông tin nguồn gốc, phiên bản, biến đổi và giới hạn quyền gắn với dữ liệu/kết quả.
- **Look-ahead bias:** dùng dữ liệu chưa có sẵn tại thời điểm mô phỏng quyết định.
- **Survivorship bias:** kết quả bị ảnh hưởng khi universe chỉ giữ lại công cụ còn tồn tại/được quan sát về sau.
- **Backtest overfitting:** rủi ro quá khớp khi chọn cấu hình theo kết quả trong mẫu; cấu hình được chọn có thể xếp hạng kém ngoài mẫu.

## Phụ lục B — Nhầm lẫn cần tránh

- Mã nguồn mở không làm dữ liệu thị trường trong ví dụ trở thành dữ liệu tự do tái phân phối.
- Cùng code/config không đảm bảo cùng dữ liệu; manifest phải nhận diện snapshot và policy version.
- Adjusted series không tự động là point-in-time series.
- Một test xanh hoặc một Sharpe cao không chứng minh không leakage, không survivorship bias hay giao dịch được ngoài đời.
- Dùng engine tham khảo không đồng nghĩa kế thừa đúng quy tắc HOSE.
- Nghiên cứu kỹ thuật này không phải xác nhận nhu cầu khách hàng.

## Phụ lục C — Nguồn

Kassis, T., Agarwal, V., He, Y., Patel, D., & Brueckner, A. M. (2026), *Scientific Agent Skills: A Library of Procedural Knowledge for Research Agents*, arXiv:2609.00065.[30] Skill `scientific-critical-thinking` và `statistical-analysis` thuộc bộ này đã được dùng để phân biệt quan sát, giả định và giới hạn phương pháp.

Các URL bên dưới được đăng ký trong ledger của phiên; nguồn mã và trang HOSE/VSDC được đọc ngày 2026-11-16. Bản ghi paper Scientific Agent Skills là cache trước đó cùng ngày. Mã JSON API ở [22] đã được đọc trực tiếp và đối chiếu pin nhưng chưa có quote trong ledger vì phản hồi minified không thỏa điều kiện tối thiểu ba từ của công cụ trích dẫn.

## Sources

[4] https://github.com/microsoft/qlib/releases/tag/v0.9.8
[5] https://github.com/microsoft/qlib/blob/v0.9.8/qlib/workflow/recorder.py
[6] https://github.com/microsoft/qlib/blob/v0.9.8/qlib/data/dataset/handler.py
[7] https://github.com/stefan-jansen/zipline-reloaded/blob/b3dfc1b6cda4409506e94913b622a8c2e5e56b75/src/zipline/data/data_portal.py
[16] https://github.com/microsoft/qlib/blob/v0.9.8/README.md
[17] https://github.com/microsoft/qlib/blob/v0.9.8/LICENSE
[18] https://github.com/stefan-jansen/zipline-reloaded/blob/b3dfc1b6cda4409506e94913b622a8c2e5e56b75/README.md
[21] https://staticfile.hsx.vn/Uploads/UploadDocuments/2406141/Bieu%20gia%20dich%20vu%20cung%20cap%20tin.pdf
[22] https://api.github.com/repos/microsoft/qlib/git/ref/tags/v0.9.8
[23] https://github.com/microsoft/qlib/blob/v0.9.8/qlib/backtest/executor.py
[24] https://github.com/microsoft/qlib/blob/v0.9.8/qlib/backtest/decision.py
[25] https://github.com/microsoft/qlib/blob/v0.9.8/qlib/backtest/position.py
[28] https://davidhbailey.com/dhbpapers/backtest-prob.pdf
[29] https://vsdc.vn/en/ad/195688
[30] https://arxiv.org/abs/2609.00065 — Scientific Agent Skills: A Library of Procedural Knowledge for Research Agents (cached arXiv record)
