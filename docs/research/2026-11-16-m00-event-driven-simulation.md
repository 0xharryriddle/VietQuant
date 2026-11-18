# M00 — Event-driven simulation: replay, phản ứng và ranh giới dữ liệu

> **Trạng thái:** khảo sát tĩnh từng phần cho M00-T02/T03; không phải thiết kế hay dependency được duyệt. Bổ sung [agenda đa market](2026-11-16-multi-market-research-agenda.md) và [nghiên cứu RL](2026-11-16-m00-rl-environment-study.md). Chưa tích hợp hoặc chạy simulator.

## Câu hỏi và phạm vi

Một kit đa market nên phân biệt **đầu vào lịch sử được replay**, **trạng thái mô phỏng có thể thay đổi**, và **hành vi của các tác nhân có thể phản ứng** như thế nào? Câu hỏi này nhằm thiết kế và kiểm tra đúng tuyên bố về simulation/RL, không phải tìm engine thắng cuộc.

Ngày 2026-11-16 đã đọc `LICENSE`, `README.md`, kernel, market environment, exchange agent và order book của `jpmorganchase/abides-jpmc-public` tại commit `f9cbe51342b7dedd9587e4e069040d68a5c6477f`. Giới hạn của đợt này là tối đa chín lượt truy cập ngoài; thực tế có một `git ls-remote` để xác định commit và sáu lượt đọc file, tất cả thành công; không tìm kiếm. Paper JAX-LOB được đối chiếu từ bản cache đã lấy trong vòng trước, không tính thành một lượt network mới. Chỉ đọc tĩnh các đoạn được nêu, không chạy ABIDES/JAX-LOB, không đánh giá toàn repo hoặc đo hiệu năng.

## Quan sát từ mã nguồn và paper

1. Root license tại commit ABIDES đã đọc ghi BSD 3-Clause; đây chỉ là phạm vi file license của repo, không xác nhận quyền dataset, dependency hay mọi thành phần bên ngoài.[1]
2. README mô tả ABIDES là simulator multi-agent discrete-event với mô hình message latency và phân chia Core, Markets, Gym.[2] `Kernel` khởi tạo priority queue cho thông điệp và `runner` xử lý từng message theo delivery timestamp; nếu agent đang bận theo thời gian mô phỏng, nhánh tương ứng có thể đưa event trở lại hàng đợi.[3]
3. Trong `Kernel.runner`, nếu `agent_actions` được cung cấp, action được áp lên experimental agent trước khi tiếp tục queue; khi `wakeup` trả một giá trị, runner trả trạng thái cho caller. Điều này là cơ chế pause/resume ở đường đã đọc, không tự chứng minh RL wrapper tương thích Gymnasium mới.[3] Market environment được đọc có tham số wakeup generator và buffer, và kế thừa lớp core environment; chưa đọc đầy đủ implementation lớp cha trong đợt này.[4]
4. `ExchangeAgent.receive_message` chuyển các loại order tới order book; `OrderBook.handle_limit_order` mô tả partial match theo từng phần ở mức giá tốt nhất và có các kiểm tra symbol/quantity/price cụ thể của implementation đó.[5][6] Đây là quy tắc mô phỏng của reference, không phải quy tắc phổ quát của mọi venue.
5. Paper JAX-LOB phân biệt historical replay, nơi dòng lệnh lịch sử không đổi theo can thiệp, với strategic agents có thể tạo dòng lệnh phản ứng.[7] Dòng input lịch sử cố định **không** có nghĩa book/fill mô phỏng cũng bắt buộc bất biến: action vẫn có thể thay đổi state/fill theo execution model. Ngược lại, phản ứng của tác nhân mô phỏng vẫn là phản ứng theo model, không tự chứng minh causal impact ngoài thị trường.

## Đầu vào cho thiết kế VietQuant — đề xuất chưa duyệt

| Ranh giới | Mô tả cần có trong một run | Không được suy diễn |
|---|---|---|
| **Event và availability** | Loại, schema/version, nguồn/snapshot, event/effective time, availability hoặc `unknown`, ingest time, thứ tự/sequence khi có. Giữ metadata theo domain thay vì bắt tất cả là OHLCV hoặc có instrument. | Event time là lúc user có thể biết thông tin; `unknown` là đã point-in-time. |
| **Clock và ordering** | Clock mô phỏng và clock nguồn; tie policy, timezone/session nếu có; policy cho late, duplicate, gap, correction và recovery. | Timestamp bằng nhau có một thứ tự phổ quát; ngày/giờ máy tính là thời gian giao dịch. |
| **Input lịch sử cố định** | Snapshot, ordering, độ phân giải, sửa đổi, hành động agent được chèn ở đâu; chính sách khi input và state mô phỏng không còn đồng nhất. | Replay tái tạo được thế giới phản ứng với mọi action hoặc suy được market impact thực. |
| **Synthetic/reactive** | Quy tắc và state của agent, xử lý messages, latency model, seed và phiên bản/config mô hình. | Agent-based đồng nghĩa hành vi thực tế hay counterfactual causal đúng. |
| **Execution/accounting** | Profile, unit/tick/lot, điều kiện match/fill, queue, costs và ledger/oracle độc lập; thiếu liquidity phải được báo. | Giá bar hay forward-fill cho phép fill chắc chắn; một quy tắc US-equity là universal. |
| **RL/public interface** | Observation và `info` tại thời điểm action, reward breakdown, trạng thái kết thúc, wrapper/version và final observation. | Một seed, API checker hay result dương chứng minh không leakage hoặc policy hiệu quả. |
| **Rights và side effect** | Quyền theo nguồn/phiên bản và thao tác; mode replay/paper/shadow không được gửi lệnh thật qua các đường được kiểm soát. | Quyền đọc cho phép cache/tái phân phối/gửi AI; plugin in-process là sandbox. |

Không quy định mọi workflow phải đi qua một engine hay chọn ABIDES/JAX-LOB. Cần kiểm tra engine, adapter và profile theo **capability và case**; `unknown`, `unsupported`, giả định, giá trị được suy diễn và lossiness phải nhìn thấy được.

## Ca đối chứng khi sau này xây dựng

Các mục dưới đây là **yêu cầu kiểm thử đề xuất**, chưa có test VietQuant:

- **Replay vs reactive:** cùng snapshot, thời gian, cấu hình và seed; thay một action. Kiểm tra input lịch sử vẫn theo snapshot, đồng thời cho phép state/fill thay đổi theo model. Với agent-based, ghi rõ hành vi tác nhân có thể phản ứng và không gán đó là causal effect ngoài đời.
- **Thứ tự và độ trễ:** hai event cùng timestamp nhưng khác sequence; kiểm tra thứ tự theo policy của profile. Thiếu sequence/gap phải có kết quả xác định theo policy, không tự sắp thứ tự ID rồi coi là quy tắc venue.
- **PIT:** sửa sự kiện/chỉnh sửa chỉ được công bố sau một quyết định; observation, `info`, quyết định và trace trước thời điểm khả dụng phải không đổi. Nếu thời điểm khả dụng không có chứng cứ, không claim PIT.
- **Missing liquidity:** thiếu bid/ask, volume hoặc order-level data thì không khẳng định fill xác định; chỉ cho phép giả định/cảnh báo rõ hoặc từ chối theo contract.
- **Quyền và mode:** với nguồn không cho phép export/gửi AI, từ chối trước side effect; replay/paper/shadow phải không thể đi qua đường gửi live-order công khai và các dispatch/plugin được kiểm soát.
- **Reproducibility:** tái tạo run từ input/version, initial state, clock/order policy, config, code, environment và RNG đã ghi; xác định equality/tolerance. Seed trùng không đủ.

## Chưa biết và bước nghiên cứu tiếp

Cần đọc thêm lịch/identifier và corrections của nguồn dữ liệu thực, một simulator reactive khác, các chiến lược/adapter, cách lưu trace, budget throughput, và sự khác nhau giữa RL wrappers theo version. Chưa có data license thực, benchmark, user validation, market adapter, simulator hay test sản phẩm; không lấy một case đối chứng làm giới hạn tầm nhìn.

Ledger được lưu tại [event-simulation ledger](evidence/2026-11-16-m00-event-simulation-ledger.json). Citation check chỉ xác minh mapping và quote, không kiểm chứng mọi claim hay compatibility.

## Sources

[1] https://raw.githubusercontent.com/jpmorganchase/abides-jpmc-public/f9cbe51342b7dedd9587e4e069040d68a5c6477f/LICENSE
    > "Redistribution and use in source and binary forms, with or without modification, are permitted provided that the following conditions are met:"
[2] https://raw.githubusercontent.com/jpmorganchase/abides-jpmc-public/f9cbe51342b7dedd9587e4e069040d68a5c6477f/README.md
    > "Agents exclusively communicate through an advanced messaging system that supports latency models."
[3] https://raw.githubusercontent.com/jpmorganchase/abides-jpmc-public/f9cbe51342b7dedd9587e4e069040d68a5c6477f/abides-core/abides_core/kernel.py
    > "self.messages: queue.PriorityQueue[(int, str, Message)] = queue.PriorityQueue()"
[4] https://raw.githubusercontent.com/jpmorganchase/abides-jpmc-public/f9cbe51342b7dedd9587e4e069040d68a5c6477f/abides-gym/abides_gym/envs/markets_environment.py
    > "wakeup_interval_generator: generator used to compute delta time wakeup for the gym experimental agent"
[5] https://raw.githubusercontent.com/jpmorganchase/abides-jpmc-public/f9cbe51342b7dedd9587e4e069040d68a5c6477f/abides-markets/abides_markets/agents/exchange_agent.py
    > "# Hand the order to the order book for processing.
                self.order_books[message.order.symbol].handle_limit_order(
                    deepcopy(message.order)
                )"
[6] https://raw.githubusercontent.com/jpmorganchase/abides-jpmc-public/f9cbe51342b7dedd9587e4e069040d68a5c6477f/abides-markets/abides_markets/order_book.py
    > "Handles partial matches piecewise, consuming all possible shares at the best price before moving on, without regard to order size "fit" or minimizing number of transactions."
[7] https://arxiv.org/html/2308.13289v1
    > "The implementation of strategic agents results in a dynamically reactive order flow based on outside intervention (e.g. a RL agent), whereas replayed historical order flow will remain unchanged."
