# VietQuant — hướng nghiên cứu kiến trúc đa thị trường

> **Trạng thái:** tài liệu định hướng nghiên cứu và các giả thuyết kiến trúc, chưa phải spec được phê duyệt, implementation plan, API contract hay kết quả chạy. Phạm vi của chủ dự án được ghi tại [OWNER_INTENT](../OWNER_INTENT.md). Nghiên cứu cổ phiếu Việt Nam trước đó là [một trường hợp tham khảo](2026-11-16-vietquant-research-kit-build.md), không phải giới hạn sản phẩm.

## Câu hỏi nghiên cứu

Làm thế nào thiết kế một research kit mã nguồn mở cho researcher và builder có thể dùng như library/framework/dependency, application chạy sẵn hoặc qua AI, mở rộng nhiều market, dataset và workflow; đồng thời kết nối nghiên cứu, simulation và RL mà không ép các thị trường có ngữ nghĩa khác nhau vào cùng một mô hình sai?

**Đầu ra cần đạt trong nghiên cứu:** các phương án ranh giới và extension points, so sánh trade-off, danh sách bất biến và tình huống phân biệt phương án, nguồn tham khảo được pin và đọc trực tiếp, rồi khuyến nghị để chủ dự án review. Đây chưa phải đánh giá đầy đủ các hệ sinh thái. Chủ dự án chưa chọn ngôn ngữ, backend, giao thức AI hay environment RL cụ thể.

## Các cách người dùng tiếp cận

| Người dùng muốn | Kỳ vọng từ sản phẩm | Câu hỏi phải nghiên cứu |
|---|---|---|
| Researcher dùng application | Có workflow chạy được, chọn dataset/market và đọc kết quả cùng giả định | Application gọi cùng dịch vụ lõi nào? Kết quả có tái lập và chia sẻ được không? |
| Builder dùng library/dependency | Tự thay dataset, transform, strategy, simulator, model, agent hoặc report | Public API/contract ổn định đến mức nào? Plugin nào được load và version ra sao? |
| Builder xây application riêng | Ghép các thành phần theo mục đích, không phụ thuộc UI đi kèm | Composition, lifecycle, discovery và lỗi/incompatibility được biểu diễn thế nào? |
| Người dùng AI | Dùng AI khám phá capability, hỏi dữ liệu, chuẩn bị hoặc chạy workflow phù hợp quyền | Capability discovery/structured result/error và authorization boundary nên dùng cách nào? |
| Người nghiên cứu RL | Dùng simulator làm environment, tự chọn observation, action, reward và thuật toán | Ranh giới reset/step, trạng thái, thời gian và đánh giá được xác định/kiểm thử thế nào? |

**Không giả định** người dùng phải chấp nhận một pipeline cố định hoặc có một model AI; cũng không coi application đi kèm là bản demo phụ không được kiểm thử.

## Bản đồ layer để nghiên cứu

Đây là bản đồ khái niệm để đặt câu hỏi, **không phải cấu trúc package hay dependency graph đã chốt**:

```text
Researcher / Builder / AI client / Application bên ngoài
                    │
      ┌─────────────┴──────────────┐
      │ Giao diện và integration    │  library, app, CLI/notebook, AI
      └─────────────┬──────────────┘
                    │
      Workflow nghiên cứu / thí nghiệm / evaluation
                    │
       Phân tích · mô phỏng · RL environment
                    │
      Hợp đồng lõi + data/event/clock + metadata
          ┌─────────┼──────────┐
    Dataset adapter │    Simulation/market profile
                    │
       Storage, compute, model/provider: thay được khi phù hợp
```

Các mũi tên biểu diễn **mối liên hệ đang cần thiết kế**, không khẳng định toàn bộ workflows đều phải đi qua simulator. Một workflow đọc tài liệu, một phép phân tích thống kê và một RL episode có thể chỉ cần các capability liên quan. Application, user code và AI phải cùng nhìn thấy chính sách dữ liệu, khả năng hỗ trợ và lỗi theo ngữ nghĩa nhất quán; không có nghĩa chúng phải cùng chạy trong một process.

### Ứng viên ranh giới

- **Core:** nghiên cứu phần tối thiểu dùng chung: định danh và loại capability, thời gian/availability, artifact/data reference, lỗi có cấu trúc, provenance, lifecycle và composition. Không ép mọi bản ghi thành OHLCV hoặc yêu cầu `instrument_id` cho dữ liệu không thuộc một công cụ; không đặt công thức cổ tức, funding hay order-book behavior vào hợp đồng phổ quát khi chưa chứng minh chúng dùng chung.
- **Domain profile:** chứa semantics chuyên biệt cho loại thị trường/tài sản và thời kỳ áp dụng. Profile có thể kết hợp nhiều capability, thay vì một enum “market” giả định mọi venue giống nhau.
- **Dataset adapter:** đọc dữ liệu user/nguồn có quyền, mô tả schema, chất lượng, thời gian, restrictions và capabilities. Dữ liệu không khớp phải thể hiện `unsupported`, missing hoặc thông tin bị mất; không tạo giá trị đoán để vừa schema.
- **Research và model:** phép biến đổi, hypothesis, experiment, evaluation và strategy là các thành phần có thể dùng riêng hoặc ghép lại; phân biệt state, fitted parameters, split và nguồn dữ liệu.
- **Simulation và RL bridge:** phân tách event scheduling, action, execution assumptions, portfolio/accounting và observation/reward; RL adapter không tự thay thế các policy của simulator.
- **Interfaces và applications:** library, application, AI interface, CLI/notebook là các cách gọi hoặc phối hợp capability. Sản phẩm phải có khả năng tùy biến mà không buộc chọn một application duy nhất.

Thiết kế cụ thể, các giao diện và thứ tự dependency còn mở. Chưa chọn microservices, plugin ABI, package hay message bus.

### Tương thích theo capability, không theo tên adapter

**Đề xuất để đánh giá:** trước một tác vụ, đối chiếu yêu cầu của tác vụ với mô tả có version của dataset/adapter, domain profile, engine và phạm vi quyền: loại dữ liệu, khoảng thời gian, đơn vị, độ phân giải, availability/revision, lịch/clock, streaming hoặc replay, và execution model nếu tác vụ cần. Kết quả nên phân biệt `supported`, `unsupported` và `unknown`, kèm lý do. Thiếu điều kiện bắt buộc phải dừng; hạ cấp chỉ xảy ra khi user chấp nhận rõ và report ghi lại. Đây là thiết kế ứng viên, chưa có implementation.

Ví dụ về sự khác nhau giữa **giá trị có thể tải** và **giá trị từng khả dụng**: tài liệu SEC đã cache mô tả endpoint `xbrl/frames` chọn fact được nộp gần nhất phù hợp với kỳ; dùng trực tiếp kết quả đó như dữ liệu người dùng đã biết trong quá khứ có nguy cơ rò bản cập nhật về sau.[4] Đây là lý do cần khảo sát revision/availability cho từng nguồn; tài liệu SEC không xác nhận quyền hay tính point-in-time của một dataset VietQuant cụ thể.

## Những câu hỏi research quan trọng

| Trục | Câu hỏi cần khảo sát | Failure mode cần loại |
|---|---|---|
| Core và composition | Phần tối thiểu bất biến là gì, phần nào phải để domain-specific? Mở rộng code và thay backend không phá ai? | Core thành bộ schema khổng lồ hoặc ngược lại chỉ là trừu tượng không kết nối được workflow. |
| Dataset interoperability | Phát hiện schema/khả năng; mapping có version; batch, streaming, corrections và unsupported fields biểu diễn ra sao? | Hứa “mọi dataset” rồi silently cast, mất đơn vị hoặc bịa field. |
| Thời gian và provenance | Phân biệt event/effective, publication/availability, ingestion, revision và clock simulator thế nào? | Dùng revision ở tương lai hoặc công bố sau ngày quyết định như dữ liệu point-in-time. |
| Market/profile | Quy tắc asset lifecycle, sessions, settlement, funding, contract expiry, corporate actions và data granularity được gắn ở đâu? | Lấy logic của cổ phiếu áp sang crypto hoặc derivatives. |
| Simulation fidelity | Historical replay, synthetic simulation, streaming paper simulation và real-time execution có shared boundary nào? | Hiểu giá bar là lệnh chắc chắn được fill; dùng dữ liệu/latency mô phỏng để khẳng định giao dịch thật. |
| RL environment | Quan sát hợp lệ tại thời điểm action, action space, reward, reset, seed, terminal và truncation thế nào? | Rò dữ liệu tương lai, gộp terminal/truncation, khởi tạo trạng thái sai hoặc train/test leakage. |
| AI compatibility | Discovery capability, output schema, version, budgets, quyền và hạn chế dữ liệu được đưa qua giao diện nào? | Cho prompt gọi code tùy ý, gửi dữ liệu ra ngoài không có quyền hoặc coi AI output là sự thật. |
| Library và applications | Public extension points, backwards compatibility và parity giữa app và library được kiểm tra thế nào? | App bỏ qua validation hoặc chỉ có API bên trong không hỗ trợ custom builder. |
| Scale và vận hành | Đo batch/streaming, lưu trữ, memory, độ trễ, parallelism và tính quyết định ra sao? | Gọi scalable/real-time mà không có workload, môi trường và kết quả đo. |
| Security và quyền dữ liệu | Plugin/data/model không tin cậy và secrets/remote calls được cách ly, review và opt-in thế nào? | Trust arbitrary plugin/checkpoint; nhầm mã nguồn mở với quyền phân phối dataset. |

## Hai ca phân biệt để kiểm chứng thiết kế

Đây là **đề xuất thử nghiệm tư duy**, không phải hai thị trường owner đã chọn để build trước. Giá trị là buộc cùng kiến trúc xử lý các semantics khác nhau; số lượng market được sản phẩm hướng tới không bị giới hạn bởi hai ca này.

- **Case A — cổ phiếu với công bố và corporate action:** dữ liệu bar, thay đổi danh tính, báo cáo công bố và sự kiện quyền; cố ý có bản sửa sau thời điểm giả lập và một ngày chưa biết đầy đủ. Kiểm tra không rò revision, không mất nguồn, và nêu rõ event chưa xử lý. Các fixture C1–C6 trong nghiên cứu cũ có thể dùng làm đầu vào thảo luận, chưa có test runtime.
- **Case B — spot/perpetual có dữ liệu sự kiện/streaming:** tách price/trade event khỏi trạng thái order book và funding; lần thử có out-of-order/missing event và một simulation action ở giữa hai quan sát. Kiểm tra công bố được dữ liệu/capability thiếu, thời gian nhận biết và giả định khớp. Đây là ca tổng hợp để thiết kế, không khẳng định đã có nguồn hay rule chuẩn cho mọi venue.

Ví dụ oracle số học cho **một biến thể Case B**, giả định phí cố định một đơn vị tiền báo giá: bắt đầu có `1.000`; lệnh mua tối đa 3 đơn vị ở giá `100`, book tổng hợp chỉ có thể bán 2; mô hình khớp 2 và hủy 1 còn lại. Tiền sau giao dịch là `799`, nắm giữ thêm 2 đơn vị. Phép tính đã được đối chiếu bằng `Decimal`; đây không phải quy định một venue hay test product code. Lặp event fill phải không ghi trùng; khi thiếu sequence phải thông báo gap và dừng hoặc resync theo policy được khai báo.

**Các đối chứng chéo cần nghiên cứu:** application và library dùng cùng dữ liệu/thiết lập phải trả về kết quả tương thích theo contract đã công bố; thêm một dataset adapter không phải sửa core; core từ chối một yêu cầu có capability không hỗ trợ; một RL episode tái tạo được khi các điều kiện reproducibility đã chốt, không chỉ vì seed trùng. Chưa có test nào được chạy.

## Ranh giới simulation, streaming và RL

- **Historical replay** chạy trên dữ liệu lịch sử có trật tự/độ phân giải xác định; **synthetic simulation** dùng kịch bản/giả định tạo ra; **paper/streaming simulation** nhận feed đang đến nhưng không đặt lệnh thật. Đây là các chế độ khác nhau cần thể hiện trong metadata và báo cáo. Theo phân tích JAX-LOB, dòng lệnh lịch sử được replay vẫn giữ nguyên khi agent can thiệp, trong khi agent-based simulation có thể phản ứng với can thiệp nhưng phụ thuộc mô hình hành vi.[2] Không suy counterfactual/market impact thực từ replay cố định.
- **Live execution** là hành động ngoài hệ thống, có rủi ro và quyền riêng; owner yêu cầu simulation phục vụ tác vụ real-time nhưng chưa yêu cầu hay phê duyệt kết nối đặt lệnh thật. Không diễn giải “simulation cho real-time trading” thành giao dịch bằng vốn thật.
- Với **RL**, cần nghiên cứu hợp đồng cho `observation`, `action`, `reward`, `reset`, `terminated`, `truncated`, `info`, seed và lifecycle; cần xác minh tương thích từng framework/version được chọn trước khi công bố. Kiểm tra hình dạng API không chứng minh reward đúng, không leakage hay agent học hiệu quả.
- Trong paper ABIDES-Gym, kernel mô phỏng có thể tạm dừng để trả state và tiếp tục sau khi nhận action; môi trường con mới xác định timestep, state và reward.[1] Đó là một ranh giới đáng khảo sát, không chứng minh phù hợp mọi simulator hoặc API RL hiện tại. Paper FinRL-Meta cũng nêu rủi ro dữ liệu và khoảng cách simulation-to-reality; kết quả backtest tốt không tự chứng minh hiệu quả thực.[3]
- Cần tách train/validation/test theo thời gian và phạm vi dữ liệu, ghi seed/config/phiên bản, biểu diễn cả chi phí/lệnh không khớp và đánh giá với baseline phù hợp. Các tiêu chí/thuật toán cụ thể chưa chốt.

**Các kiểm tra phân biệt cần có khi triển khai:** thay dữ liệu sau thời điểm quyết định thì observation/action trước đó không được đổi; kiểm tra `info` cũng không rò tương lai; replay/paper không được gửi lệnh qua adapter live; duplicate fill không cộng phí hai lần; missing hoặc stale feed phải làm lộ trạng thái không đủ dữ liệu. Với adapter RL, kiểm tra riêng reset cách ly, không trộn `terminated` với `truncated`, final observation trước autoreset và reward đối chiếu ledger. Những kiểm tra này là **đề xuất**, không phải test đã chạy.

## Data compatibility: mục tiêu rộng, claim hẹp

Mục tiêu của owner là hỗ trợ được nhiều dataset nhất có thể. Đề xuất công bố theo **ma trận có chứng cứ** thay vì hứa hỗ trợ toàn bộ: nguồn/định dạng/version → domain/coverage → batch/stream → fields/units/time semantics → quyền → adapter version → checks đã chạy → known missing/lossy/unsupported. User có thể cung cấp dữ liệu riêng theo quyền của họ; tính parse được không tự chứng minh point-in-time, quyền chia sẻ hay phù hợp với backtest.

Để mở rộng một dataset mới, cần nghiên cứu cơ chế khai báo metadata, schema mapping, valid/available/ingest time, identity mapping, capability và kiểm thử hợp đồng. Chưa chọn định dạng trung gian hay cách distribute plugin; không bắt user thay đổi mục đích nghiên cứu để vừa một schema cổ phiếu.

## Nguồn tham khảo và khoảng trống

- [Nghiên cứu cũ](2026-11-16-vietquant-research-kit-build.md) có các nguồn Qlib/Zipline đã pin và tài liệu HOSE/VSDC cho **case cổ phiếu Việt Nam**. Bằng chứng đó không đủ để chốt thiết kế multi-market hay RL.
- Các paper ABIDES-Gym, JAX-LOB, FinRL-Meta và tài liệu SEC được đọc từ bản cache cùng ngày, không thực hiện retrieval mạng mới trong vòng này. Chúng là bằng chứng về những gì tài liệu nguồn mô tả, không phải benchmark, xác nhận quyền, code review đầy đủ hay khả năng tương thích của VietQuant.
- Scientific Agent Skills đã được dùng để xem xét phân biệt observation/action, `terminated`/`truncated` và giới hạn của kiểm tra API. Những ghi chú skill là hướng dẫn quy trình, chưa thay thế việc đọc source gốc ở đúng revision; chưa có integration hay benchmark được chạy trong repo.
- Kassis, T., Agarwal, V., He, Y., Patel, D. & Brueckner, A. M. (2026), *Scientific Agent Skills: A Library of Procedural Knowledge for Research Agents*, [arXiv:2609.00065](https://arxiv.org/abs/2609.00065). Tác giả và metadata lấy từ bản ghi được cache cùng ngày trong nghiên cứu trước; chưa kiểm tra lại phiên bản mới nhất trong vòng này.
- Cần một vòng nghiên cứu riêng so sánh các reference cho: research/data contracts; event-driven market simulation; dataset interoperability; Gymnasium/RL environment; agent/tool interface; packaging/plugin compatibility. Tên ứng viên, ref/commit, license, code evidence và trade-off phải được kiểm chứng khi vòng đó thực sự được thực hiện, không được ghi như kết quả có sẵn.
- Chưa có nguồn/dataset thực nào được chọn hay được xác nhận quyền. Chưa có kiến trúc được phê duyệt, API, code, test suite, kết quả RL, simulation hoặc benchmark.

## Sources

[1] https://arxiv.org/html/2110.14771v1
[2] https://arxiv.org/html/2308.13289v1
[3] https://arxiv.org/html/2304.13174
[4] https://sec.gov/edgar/sec-api-documentation
