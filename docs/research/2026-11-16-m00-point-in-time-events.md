# M00 — Point-in-time, revision và stream recovery

> **Trạng thái:** nghiên cứu từng phần và các contract/test **ứng viên** cho M00-T02/T03, bổ sung [event-driven simulation](2026-11-16-m00-event-driven-simulation.md), [data governance](../DATA_GOVERNANCE.md) và [methodology](../METHODOLOGY.md). Đây không phải thiết kế được duyệt, test sản phẩm, bằng chứng PIT trên dữ liệu thực hay chọn provider/dependency.

## Phạm vi và evidence

Đối chiếu ba loại tài liệu gốc: FRED/ALFRED real-time và vintage, một bản Nasdaq TotalView-ITCH 5.0, và hướng dẫn Binance Spot depth stream tại commit `e5f8489162e79fa1da6d0ea3ded3ce810b3637a0`. Đã đọc tài liệu, không gọi data API, không tải dataset, không cài hoặc chạy adapter/simulator. FRED và Nasdaq là tài liệu theo URL có thể thay đổi; Binance được pin revision tài liệu, **không** chứng minh runtime, điều khoản dịch vụ hay quyền dữ liệu. Nasdaq PDF ghi bản đặc tả 5.0 và revision log cập nhật đến 28/04/2023 trong bản đọc; cần xác định lại hiệu lực trước integration.[3]

Tổng lượt truy cập ngoài của tranche: một lần `git ls-remote`, một lần đọc metadata cây repository, năm lần đọc tài liệu, tổng bảy, trong giới hạn chín; không search. Một lượt REST Binance cho kết quả trích xuất bị cắt trước mục order book: **không dùng để chứng minh claim**. Ledger chứa URL đã đọc, gồm cả nguồn không trích dẫn; quote được kiểm bằng văn bản truy xuất. [Evidence ledger](evidence/2026-11-16-m00-point-in-time-events-ledger.json).

## 1. Hai lớp thời gian không đồng nhất

Theo FRED, real-time period cho biết khoảng khi thông tin được xem là đúng/được biết, và giá trị observation có thể được revision; trên gần như mọi URL, mặc định là **ngày hiện tại**.[1] Các tham số `realtime_start`/`realtime_end` được biểu diễn bằng ngày `YYYY-MM-DD`, hai đầu đóng theo định nghĩa trên trang này.[1] Vintage date mô tả ngày có dữ liệu mới hoặc giá trị đổi; danh sách đó loại trừ lần release không đổi giá trị.[2] Không suy từ vintage date rằng nguồn cung cấp chính xác giờ/phút, rằng mọi thời điểm trong ngày đã biết giá trị mới, hay mọi release đều được liệt kê.

Ngược lại, Nasdaq ITCH mô tả timestamp theo nanosecond tính từ midnight và stock locate có thể được gán khác giữa các ngày.[3] Những đặc điểm này thuộc **nguồn và phiên bản tham khảo**; không tạo một ID hay clock chung cho tất cả các dataset. Việc biểu diễn nanosecond không chứng minh độ chính xác đồng hồ hoặc thời điểm một user cụ thể nhận được event.

### Mô hình thời gian đề xuất để review

| Khái niệm | Ngữ nghĩa cần xác định | Ranh giới claim |
|---|---|---|
| `event/effective` | Khoảng/ngày/instant mà quan sát hoặc sự kiện nói tới, theo domain; có thể là kỳ thay vì instant. | Không mặc định là thời điểm công bố. |
| `publication/availability` | Khi thông tin thực sự có thể được đối tượng nghiên cứu truy cập, theo nguồn/đường truy cập; lưu granularity, timezone và basis hoặc `unknown`. | Ngày vintage không tự là timestamp intraday chính xác; công bố và nhận dữ liệu thực tế cũng có thể khác nhau. |
| `ingestion/observed` | Khi hệ thống được phép tiếp nhận/ghi nhận thông tin; phụ thuộc kết nối và clock của người dùng. | Không thay thế bằng thời gian event hoặc giả định là public release. |
| `revision` | Liên kết phiên bản mới, phiên bản bị thay đổi và nguồn của sự sửa đổi. | Không âm thầm ghi đè phiên bản đã dùng trong run trước. |
| `as-of` | Mốc quyết định và quy tắc chọn phiên bản theo evidence availability, độ phân giải, subject/scope và policy đã nêu. | Không gắn nhãn PIT nếu evidence thiếu hoặc quá thô cho mốc quyết định. |

Ví dụ, với availability chỉ có **ngày**, quyết định lúc 10:00 cùng ngày không đủ bằng chứng ordering trong ngày. Một implementation tương lai phải fail/`unknown` cho claim intraday hoặc áp policy bảo thủ được công bố và hợp lệ cho nguồn; không tự chuyển ngày thành nửa đêm. Ngay cả policy bảo thủ cũng không biến thiếu bằng chứng thành quan sát thực. Với nguồn có timestamp cụ thể, cần nêu quy tắc equality ở biên và uncertainty/clock basis, không suy chỉ từ precision chuỗi.

## 2. Snapshot/delta: thuật toán gắn theo nguồn, không phổ quát

Tài liệu Binance Spot pinned mô tả buffer stream rồi lấy snapshot; bỏ buffered events có `u <= lastUpdateId`, chọn event đầu thỏa điều kiện nêu trong tài liệu và áp lần lượt.[4] Với event tiếp theo, nếu `U` lớn hơn update ID local cộng một, tài liệu yêu cầu bỏ local book và bắt đầu lại; quantity bằng zero loại bỏ price level.[4] Snapshot có giới hạn độ sâu; các level ngoài snapshot ban đầu có thể không biết cho đến khi chúng thay đổi.[4] Do đó book đã đồng bộ không tự có nghĩa **full depth**.

Đây là semantics của một tài liệu feed cụ thể. Không áp các field `U`, `u`, delete-by-zero hoặc điều kiện snapshot của nó lên ITCH, nguồn khác hay dữ liệu vĩ mô. ITCH cho biết sequencing thường được xử lý ở protocol tầng cao hơn; chỉ đọc payload ITCH không chứng minh đã phát hiện gap hay recovery transport.[3] Locate code còn cần scope theo feed/day; dùng code trần như instrument ID dài hạn có thể ghép sai.[3]

### State và authority ứng viên

- Định danh scope tối thiểu phải theo producer/profile, session/partition, schema/version, clock và recovery generation nếu nguồn định nghĩa; sequence có thể không toàn cục. Không bịa partition hoặc identity khi nguồn không cung cấp.
- Phân biệt **snapshot đang xây**, **đã đồng bộ trong phạm vi biết được**, **gap/invalid**, **quarantine** và **recovery**. Khi mất continuity, không cho consumer dùng state đó dưới nhãn đầy đủ hoặc an toàn; policy read-only degraded, nếu có, phải nêu staleness/coverage.
- Publication phải gắn snapshot và checkpoint nhất quán; duplicate/retry không nhân effect; khi không có transaction giữa state và checkpoint, dùng recovery protocol được đặc tả và kiểm chứng. Không claim exactly-once chỉ từ idempotency.
- Atomicity, retention và raw snapshot phụ thuộc quyền. Nếu quyền không cho lưu raw hoặc expires/revoked, dừng thao tác không được phép; tái lập có thể chỉ là metadata/reference nếu được phép, không hứa tái tạo raw data.

## 3. Corpus acceptance đề xuất — chưa chạy trên sản phẩm

Các input sau **tổng hợp**, không lấy từ FRED, Binance hay Nasdaq; đây là oracle dự kiến cho contract, không phải code hoặc kết quả thị trường. Thứ tự `<=` và timestamp UTC trong fixture là lựa chọn giả định để có thể review, không phải quyết định production.

| ID và input | Kết quả dự kiến có thể kiểm thử | Ref |
|---|---|---|
| P1: một quan sát kỳ `2024-12` có bản `v1=100` khả dụng `2025-01-05T10:00:00Z`, bản sửa `v2=103` khả dụng `2025-01-07T10:00:00Z`. Policy fixture cho phép `availability <= decision`. | Query ở `2025-01-06T10:00:00Z` trả v1; `2025-01-08T10:00:00Z` trả v2. Query đúng biên `2025-01-07T10:00:00Z` trả v2 theo policy fixture; giữ cả hai phiên bản và lineage. | M03-T02/T04 |
| P2: sửa/append v2 hoặc thêm v3 với availability sau mốc P1 đầu. | Observation, `info` và trace quyết định đầu không đổi khi chạy lại cùng inputs/config và policy; report lần sau trỏ revision khác nếu hợp lệ. Kiểm tra cả bước transform/caching, không chỉ raw query. | M03-T02, M05, M08 |
| P3: chỉ biết ngày `2025-01-07`, không có giờ/zone/nguồn clock; decision ở `2025-01-07T10:00:00Z`. | Không claim intraday PIT hoặc bịa midnight; trả `unknown`/từ chối trừ khi đã có policy bảo thủ được công bố và bằng chứng phù hợp. Một case timestamp đầy đủ phải thành công để chứng minh path hoạt động. | M03-T02 |
| P4: cùng stock locate giả định `7` xuất hiện hai ngày khác nhau, mapping của từng ngày khác nhau; một system event không có instrument. | Không nối hai record thành cùng instrument chỉ dựa locate; event không instrument vẫn biểu diễn được. Thiếu mapping cần `unknown`/error theo policy. | M02-T01, M04-T01 |
| P5: snapshot fixture `lastUpdateId=100`; buffer `[99,101]`, sau đó `[102,103]`, rồi `[105,105]` (thiếu `104`). | Trên adapter giả lập **theo profile của fixture**, áp hai range đầu, rồi phát hiện gap trước khi publish state mới; quarantine/discard và recovery. Snapshot mới chỉ được publish sau khi chứng minh liên kết với stream theo profile; không tự suy event bị thiếu. | M03-T03/T05, M07-T02 |
| P6: có một update quantity bằng `0` cho level đã có; replay duplicate và restart sau commit. | Với profile fixture chọn delete-by-zero, level bị xóa một lần, restart/duplicate không nhân effect và không làm checkpoint vượt state. Với profile không có semantics này, không áp quy tắc fixture mặc định. | M03-T03/T05 |
| P7: nguồn hạn chế depth, snapshot chưa có một level sâu và chưa nhận update cho level đó. | Trả depth coverage/unknown thay vì khẳng định volume ở level là 0 hoặc full book. Nếu workflow yêu cầu depth ngoài coverage thì reject hoặc nêu degraded có scope. | M03-T01/T03, M07 |
| P8: event correction/trade break đến sau thời điểm quyết định; một consumer dùng trade statistics, một consumer dựng book. | Bảo toàn lịch sử và phản ánh correction trong view/trace sau khi thông tin khả dụng; tác động đến mỗi consumer theo semantics profile, không đồng nhất mọi loại correction. | M03-T02/T03, M05 |
| P9: quyền `read` có nhưng `cache`, `export` hoặc `AI egress` chưa được cấp. | Các thao tác đó fail trước side effect: spy của từng sink ghi zero calls; control được cấp đúng quyền làm sink thực hiện đúng một lần. Đừng suy quyền dự án phân phối từ input user. | M03-T06, M10, M11 |

Một [probe số độc lập](probes/m00_point_in_time_oracles.py) kiểm tra ba cutoff và ba phép thêm future revision của P1/P2, cùng ví dụ gap và control liên tục P5. Probe chỉ tính trên các giá trị fixture, **không** thực hiện publish, test storage, chạy code sản phẩm hay chứng minh Binance/PIT integration.

Khi chuyển thành spec/test, xác định timestamp uncertainty và identity keys cụ thể, import/refusal semantics, fixture independent oracle, failure/restart points và rights state cho từng ingress; đừng chạy synthetic rồi mô tả là real-feed qualification. Hệ thống chưa có các adapter hay tests này.

## 4. Còn phải quyết định

Phạm vi retention và authorization store; precision cùng conversion policy ở từng nguồn; snapshot/delta continuity và recovery generation; timezone/calendar/date rollover; adjustment/lossiness; identity mapping và event không instrument; cách xử lý late/correction và equality; downstream được phép nhìn state degraded; quyền dữ liệu thật; reviewer/oracle độc lập và tiêu chuẩn qualification. Đặc biệt FRED/API spec không thay thế điều khoản từng nguồn underlying; chưa xác nhận quyền cache, tái phân phối hoặc AI.

M00-T02/T03 tiếp tục `in_progress`; M03/M07 và live feed chưa được mở hay implement. Chưa chạy benchmark, live data, engine, PIT tests hoặc recovery tests. Citation verification chỉ kiểm tra ID/quote mapping, không bảo đảm mọi claim có source phù hợp.

## Sources

[1] https://fred.stlouisfed.org/docs/api/fred/realtime_period.html
    > "The real-time period marks when facts were true or when information was known until it changed."
    > "On almost all URLs, the default real-time period is today."
    > "Variables realtime_start and realtime_end are optional YYYY-MM-DD formatted dates that default to today's date."
    > "The real-time period set by realtime_start and realtime_end is a (closed, closed) period."
[2] https://fred.stlouisfed.org/docs/api/fred/series_vintagedates.html
    > "Get the dates in history when a series' data values were revised or new data values were released."
    > "Vintage dates are the release dates for a series excluding release dates when the data for the series did not change."
[3] https://www.nasdaqtrader.com/content/technicalsupport/specifications/dataproducts/NQTVITCHspecification.pdf
    > "The TotalView ITCH feed is made up of a series of sequenced messages."
    > "The messages that make up the TotalView ITCH protocol are typically delivered using a higher level protocol that takes care of sequencing and delivery guarantees."
    > "The locate codes are dynamically assigned each day, starting with a value of 1, and communicated via the Stock Directory message."
    > "Firms that use the ITCH feed to create time---and---sales displays or calculate market statistics should be prepared to process the broken trade message."
    > "April 28, 2023: Nasdaq TotalView-ITCH Version 5.0"
    > "locate code will not change intraday; however, there should be no expectation that the assignment will be the same across multiple days."
[4] https://raw.githubusercontent.com/binance/binance-spot-api-docs/e5f8489162e79fa1da6d0ea3ded3ce810b3637a0/web-socket-streams.md
    > "Buffer the events received from the stream. Note the `U` of the first event you received."
    > "In the buffered events, discard any event where `u` is <= `lastUpdateId` of the snapshot."
    > "If the event first update ID (`U`) is greater than the update ID of your local order book + 1,"
    > "If the quantity is zero, remove the price level from the order book."
    > "each side maximum), you won't learn the quantities for the levels outside of the initial snapshot"
    > "the first buffered event should now have `lastUpdateId` within its `[U;u]` range."
