# VietQuant Research Kit

VietQuant hướng tới research kit mã nguồn mở, có thể mở rộng cho researcher và builder: nhiều market, dataset và workflow; library/framework, application, AI compatibility, simulation và RL.

**Trạng thái:** các lát cắt M00–M10 đang tiến hành. Ngoài CSV/revision, kit có research theo decision time, snapshot local, backtest moving-average giả định, stream replay, Gymnasium adapter tùy chọn, tabular-Q experiment và JSON tool cục bộ. Các phần này đều thử nghiệm, **không hoàn tất milestone**; chưa có provider/dữ liệu thực được qualify, paper/live trading hay AI client/provider. Chưa chọn license; không phát hành như open source cho đến khi license được quyết định.

## Bắt đầu với nền tảng phát triển

Cần Python 3.11 trở lên và `uv`. Các lựa chọn toolchain là tạm thời trong khi M00 tiếp tục.

```bash
uv sync --locked --group dev
uv run vietquant doctor --json
./verify.sh
```

`doctor` chỉ hiển thị thông tin runtime cục bộ. Không có kết nối market hay hoạt động giao dịch. Xem [hướng dẫn đóng góp](docs/CONTRIBUTING.md), [roadmap](docs/MILESTONE_PROGRAM.md), [trạng thái](docs/STATUS.md) và [trạng thái machine-readable](docs/STATUS.json).

Source nằm trực tiếp trong `src/`: `vq_core` định nghĩa identity/capability/observation, `vq_data` đọc CSV và adapter tin cậy, `vq_quality` kiểm quality, `vq_research` xử lý decision-time selection, research run và folds; `vq_market` quản lý profile/rules do caller khai báo, `vq_ledger` xử lý hypothetical fill tape và FIFO accounting, `vq_episode` cung cấp quote episode offline, `vq_snapshot` kiểm snapshot envelope và group, `vq_temporal_store` điều phối batch/backfill trên SQLite local, `vq_manifest` chạy request research ghim input, `vq_temporal_backtest` nối temporal data với backtest, `vq_tool` dispatch JSON local. `vq_cli_parser` định nghĩa CLI options; `vq_cli_research`, `vq_cli_store` và `vq_cli_strategy` xử lý các nhóm lệnh tương ứng. `vietquant` và `vq_simulation` giữ các import hiện có; việc tách vẫn chưa xong: CLI simulation, training và tool còn trong `vietquant.py`, stream replay vẫn ở `vq_simulation.py`. Module cụ thể và API đều đang thử nghiệm, chưa có cam kết stability; global binding của handler đã chuyển khác, không khẳng định mọi monkeypatch vào `vietquant` giữ hiệu lực.

Các lệnh xuất JSON mã hóa ký tự ngoài ASCII bằng escape chuẩn JSON; sau khi parse, tiếng Việt và Unicode hợp lệ giữ nguyên giá trị. JSON chứa surrogate đơn lẻ bị từ chối trước xử lý. Trường hợp stdout bị đóng hoặc lỗi I/O khác không thuộc kiểm chứng Unicode này.

## VietQuant Lab: backtest đa tài sản, order book và dashboard

Lớp Lab ([kiến trúc](docs/ARCHITECTURE_LAB.md)) bổ sung xương sống của một quant desk, chỉ dùng stdlib và chạy offline:

- **Backtest event-driven đa tài sản** (`vq_engine`, `vq_strategy`, `vq_portfolio`, `vq_execution`). Lệnh đặt sau close bar *t* chỉ khớp ở open bar *t+1*. Hỗ trợ limit order, participation cap, commission/thuế bán, slippage cố định hoặc square-root impact, leverage/short. Có 5 strategy tham chiếu và API `Strategy`/`Context` để tự viết strategy.
- **Analytics** (`vq_analytics`): Sharpe/Sortino/Calmar, drawdown, VaR/CVaR, beta/alpha, Probabilistic và Deflated Sharpe (Bailey–López de Prado), bootstrap CI, IC/quantile cho factor, round-trip.
- **Limit order book L3 và mô phỏng order flow** (`vq_book`, `vq_flow`, `vq_micro`): matching price-time priority, flow Poisson/Hawkes kiểu Cont–Stoikov–Talreja, market maker Avellaneda–Stoikov, OFI, microprice, Kyle λ. Có môi trường RL market-making (`vq_mm_env`) với wrapper Gymnasium tùy chọn.
- **Dashboard tự chứa** (`vq_viz`): candlestick, equity/drawdown, heatmap lợi nhuận tháng, tương quan, sweep tham số, liquidity heatmap kiểu Bookmap, **order book 3D WebGL**, DOM ladder, depth chart, playback và live streaming qua SSE trên `127.0.0.1`.

```bash
uv run vietquant lab demo --out /tmp/vq-lab --open              # 2 backtest + 1 order book dashboard
uv run vietquant lab backtest examples/lab/backtest_momentum.json --html /tmp/momentum.html
uv run vietquant lab backtest examples/lab/backtest_csv.json      # dữ liệu OHLCV từ CSV
uv run vietquant lab book examples/lab/orderbook.json --html /tmp/book.html
uv run vietquant lab live --open                                  # order book live tại http://127.0.0.1:8765/
uv run vietquant lab strategies                                   # danh mục strategy và tham số
uv run vietquant lab synth --symbols AAA,BBB --periods 504 --out /tmp/bars.csv
```

![Backtest dashboard](docs/assets/lab-backtest.webp)
![Order book dashboard: 3D surface, DOM ladder, liquidity heatmap](docs/assets/lab-orderbook.webp)
![Live order book qua SSE](docs/assets/lab-live.webp)

Mọi dữ liệu mẫu là **synthetic**. Kết quả là mô phỏng: không chứng minh hiệu quả giao dịch, quy tắc sàn hay chất lượng khớp lệnh, và không có live execution. Chi phí trong ví dụ CSV chỉ là giả định minh họa. JSON tool cục bộ có thêm `lab_backtest` (chỉ nhận dữ liệu synthetic) và `lab_orderbook` (tối đa 600 giây mô phỏng).

## Truy vấn revision từ CSV local

Chạy ví dụ hoàn toàn tổng hợp đi kèm repo:

```bash
uv run --locked --no-sync vietquant asof examples/synthetic_observations.csv \
  --kind series --namespace synthetic --name CPI --version v1 \
  --at 2025-01-06T00:00:00Z
```

Lệnh trả JSON ra stdout: kỳ `2024-11` và `2024-12` đều có revision `r1`; bản `r2` của tháng 12 chưa khả dụng tại cutoff. Với `--at 2025-01-08T00:00:00Z`, tháng 12 chọn `r2`. Đây là dữ liệu bịa để kiểm thử, không phải số CPI thật.

Có thể thay đường dẫn bằng CSV do người dùng cung cấp. Các cột bắt buộc chính xác là `kind,namespace,name,version,period,revision,available_at,value`; thứ tự cột có thể thay đổi. Các timestamp dạng chuỗi cần ISO datetime với offset và tối đa **6 chữ số thập phân** ở phần giây, kể cả offset; timestamp chính xác hơn bị từ chối thay vì âm thầm cắt. Giá trị `value` là số `Decimal` hữu hạn, JSON trả value dạng chuỗi để giữ độ chính xác. Lệnh đọc tối đa 16.777.216 ký tự và 100.000 dòng dữ liệu; lỗi format hoặc duplicate nhìn thấy trả nonzero, không in kết quả một phần. CLI không ghi đè file input. Library có `load_observations_csv(stream, max_rows=...)`; giới hạn ký tự chỉ áp dụng cho CLI, caller của library tự quản lý stream và kích thước.

Không có network, cache dataset hay xuất file trong workflow này; kết quả cố ý in ra stdout, nên user chịu trách nhiệm nơi chuyển hướng/lưu output. Caller tự xác nhận quyền dùng dữ liệu và độ tin cậy của `available_at`; lệnh không xác minh nguồn, provenance, đơn vị hay tính đúng point-in-time ngoài phép lọc theo timestamp đã khai báo.

## Research snapshot và replay

Từ cùng CSV, `describe` tính count, min/max, mean, first/last và thay đổi tuyệt đối/tương đối, kèm từng revision được chọn và warnings:

```bash
uv run --locked --no-sync vietquant describe examples/synthetic_observations.csv \
  --kind series --namespace synthetic --name CPI --version v1 \
  --at 2025-01-08T00:00:00Z --unit index
```

`split` chia snapshot theo thứ tự kỳ thành train/test; `--gap` là số dòng loại ra giữa hai tập:

```bash
uv run --locked --no-sync vietquant split examples/synthetic_observations.csv \
  --kind series --namespace synthetic --name CPI --version v1 \
  --at 2025-01-08T00:00:00Z --test-size 1
```

`replay` dựng nhiều snapshot tại các cutoff tăng dần:

```bash
uv run --locked --no-sync vietquant replay examples/synthetic_observations.csv \
  --kind series --namespace synthetic --name CPI --version v1 \
  --at 2025-01-06T00:00:00Z --at 2025-01-08T00:00:00Z
```

`describe`/`split` yêu cầu period ISO `YYYY-MM` hoặc `YYYY-MM-DD`, cùng loại trong một chuỗi; đơn vị do caller khai báo, không được xác minh. Thống kê dùng `Decimal` precision 34, làm tròn half-even; baseline bằng 0 có relative change `null`. Đây là **một snapshot chung**, không tái tạo dữ liệu được biết tại từng thời điểm quyết định; split theo thứ tự và gap theo số dòng không tự loại leakage, label overlap hoặc fitted transform. `replay` chỉ dựng observation, tối đa 100 cutoff/100.000 dòng output, không mô phỏng lệnh, fill hay market impact. Các lệnh kiểm toàn bộ CSV trước khi xử lý, nên một dòng tương lai sai vẫn làm lệnh fail.

## Research theo từng thời điểm quyết định

```bash
uv run --locked --no-sync vietquant research examples/synthetic_temporal.csv \
  --kind series --namespace synthetic --name CPI --version v1 \
  --at 2025-01-06T00:00:00Z --at 2025-01-08T00:00:00Z \
  --test-size 1 --unit index --study-kind exploratory
uv run --locked --no-sync vietquant quality examples/synthetic_temporal.csv \
  --kind series --namespace synthetic --name CPI --version v1
```

CSV cần `period,revision,effective_at,available_at,ingested_at,value`; có thể map tên cột bằng `--column available_at=published_at`. Mỗi observation chỉ được chọn khi **cả ba clock** không sau thời điểm quyết định; train/gap/test chia theo số decision. Report chứa selections, mean theo từng decision, study kind/hypothesis, quality và warnings. `quality` đếm duplicate revision/availability và ingestion trễ. Tùy chọn `--min-value` và `--max-value` đi cùng nhau để liệt kê records nằm ngoài khoảng Decimal inclusive do caller chọn; `row` đếm records từ 1, không phải số dòng vật lý CSV. Có thể lặp `--expect-period <id>` để so presence với danh sách period do caller cung cấp; report liệt kê missing và unexpected, không tự sinh lịch hay chuẩn hóa identifier. Đây là diagnostics trên toàn bộ input, kể cả future revisions, không tự chứng minh completeness, unit hay market rules.

Input được validate toàn bộ; báo cáo quality nhìn cả tương lai và **không được dùng làm decision feature lịch sử**. Availability, effective/ingestion time, đơn vị và quyền là khai báo của caller, không phải bằng chứng độc lập. Gap không thay thế purge label hay train-only preprocessing; giá trị mean không kiểm tra khả năng so sánh. Tham số `--input-digest` tùy chọn in SHA-256 của bytes input; hash có thể lộ việc hai dataset giống nhau. Không tự ghi cache; output có dữ liệu nên người dùng tự kiểm soát nơi nhận.

Để mô tả và chạy lại cùng một yêu cầu research trên **đúng bytes CSV**, dùng manifest JSON:

```bash
uv run --locked --no-sync vietquant research-run \
  examples/synthetic_research_manifest.json examples/synthetic_temporal.csv
```

Manifest `vietquant.research-run.v1` khai báo `input.kind="temporal_csv"`, `input.sha256` là SHA-256 dạng lowercase của bytes CSV, `series`, danh sách `decisions` và `test_size`. Có thể thêm `columns`, `gap`, `validation_size`, `validation_gap`, `study_kind`, `hypothesis`, `unit`, `normalize_mean` và `quality_policy` như trong research; trường lạ, JSON trùng key, digest sai hoặc policy từ chối sẽ làm lệnh exit 2, không in report. CLI giới hạn manifest 65.536 ký tự, CSV 8 MiB và 2–100 decision; CSV UTF-8 có thể có BOM. Report gồm `run_request` đã điền defaults, mapping và decision UTC: có thể tự lưu object này làm manifest cho lần chạy sau, với cùng CSV bytes. Library dùng `research_from_manifest(manifest, raw_bytes)`; JSON tool dùng method `research_from_manifest` với `params.manifest` và `params.csv` là chuỗi UTF-8, byte representation là UTF-8 encode của chuỗi đó.

Manifest cũng có thể trỏ tới một snapshot đã lưu: đặt `input` thành `{"kind":"temporal_snapshot","sha256":"<snapshot_id>"}` và chạy `vietquant store-research-run <database> <manifest.json>`. Hash này là ID của **envelope** chứa bytes CSV, series và mapping, không phải hash riêng CSV. Lệnh mở store đã tồn tại để đọc, kiểm digest và canonical envelope; series trong manifest phải khớp snapshot. Nếu khai báo `columns`, mapping đã resolve cũng phải khớp. Report trả `run_request` đầy đủ, có thể lưu và chạy lại với cùng store/snapshot. Library nhận manifest cùng bytes envelope; JSON tool nhận `params.manifest` và `params.snapshot_base64` mã hóa canonical base64 của envelope, không tự mở database. CLI tool có giới hạn request 16 MiB, có thể thấp hơn giới hạn envelope do base64 làm tăng kích thước.

Để nghiên cứu các snapshot đã nhập từ ví dụ backfill ở dưới, sau khi cả hai chunk hoàn tất:

```bash
vietquant store-research-run <database> examples/synthetic_group_research_manifest.json
```

Manifest dùng `input.kind="temporal_snapshot_group"` và `sha256s` là danh sách có thứ tự **2–16 snapshot ID duy nhất**. CLI đọc cả nhóm trong một SQLite read transaction, kiểm hash/canonical envelope; các snapshot phải cùng series và mapping, tối đa 32 MiB envelope và tổng 100.000 observations. `research_from_manifest(manifest, list_of_envelope_bytes)` nhận bytes theo thứ tự đó; JSON tool nhận `params.snapshots_base64` là danh sách base64 canonical và không tự mở database. Tool vẫn có giới hạn request 16 MiB gồm cả JSON/base64, nên có thể không nhận được nhóm lớn mà CLI/library nhận được.

Nhóm được hợp nhất **trong memory cho một report**, không tạo snapshot hay sửa store. Duplicate revision theo `(series, period, revision)` hoặc duplicate availability theo `(series, period, instant UTC)` bị từ chối trên **toàn nhóm**, kể cả row tương lai; không tự deduplicate hay chọn bên thắng. Quality policy tùy chọn cũng xét toàn nhóm. Mỗi decision chỉ chọn revision khi effective, availability và ingestion đều đã tới hạn theo khai báo; điều này không xác minh publication, quyền dữ liệu hay label leakage. Report lưu ordered IDs và `run_request` để chạy lại; thứ tự ID là một phần request, không chứng minh thứ tự thị trường hay provenance.

Để dùng rolling standard score theo các decision trước đó, có thể chạy fixture tổng hợp:

```bash
uv run --locked --no-sync vietquant research-run \
  examples/synthetic_causal_manifest.json examples/synthetic_temporal_prices.csv
```

Manifest hỗ trợ `"causal_window": 2` tới `99`; JSON tool `research` và `research_run(..., causal_window=2)` nhận cùng tùy chọn. Tại từng decision, transform dùng đúng N **decision mean trước đó**, loại mean hiện tại khỏi cửa sổ fit. Lịch sử tiếp tục qua train, validation gap, validation, gap và test, bao gồm decision test trước đó: đây là **online rolling**, không phải transform frozen trên train. Với ít lịch sử, mean vắng hoặc variance bằng zero, `value` là `null` kèm `reason`; không điền 0 hay bỏ qua decision thiếu. Report ghi fit start/end, mean và population standard deviation. Không kết hợp với `normalize_mean`; phải có ít nhất N+1 decision. Mean đầu vào đã làm tròn Decimal 34 chữ số, nên các mean khác nhau có thể trùng sau làm tròn; phép tính cần precision không hỗ trợ bị từ chối. Clock/availability vẫn là khai báo, quality policy có thể xét cả tương lai và split không tự purge label; không suy toàn workflow leakage-free hoặc dùng được cho RL từ transform này.

Digest có thể tiết lộ hai dataset giống nhau, **không phải chữ ký, bằng chứng provenance hay quyền dữ liệu**. Manifest, hypothesis, diagnostics và report có thể nhạy cảm; kit không tự lưu hay bảo vệ output. So khớp digest chỉ nhận diện input, không pin môi trường hay bảo đảm kết quả giống nhau giữa các phiên bản/phần mềm; report nêu package version thực tế. Snapshot vẫn không lưu quality policy; nếu muốn thực thi policy khi replay cần đưa policy vào manifest. Chưa có run tracking, xác minh nguồn hoặc đăng ký trước một confirmatory study.

Có thể chủ động yêu cầu từ chối input bằng policy JSON do caller chọn:

```bash
uv run --locked --no-sync vietquant quality examples/synthetic_temporal.csv \
  --kind series --namespace synthetic --name CPI --version v1 \
  --quality-policy examples/synthetic_quality_policy.json
uv run --locked --no-sync vietquant research examples/synthetic_temporal.csv \
  --kind series --namespace synthetic --name CPI --version v1 \
  --at 2025-01-06T00:00:00Z --at 2025-01-08T00:00:00Z --test-size 1 \
  --quality-policy examples/synthetic_quality_policy.json
```

`reject_on` nhận danh sách khác rỗng gồm `empty`, `duplicate_revision`, `duplicate_availability`, `late_ingestion`, `early_ingestion`, `availability_order`, `ingestion_delay`, `out_of_range`, `missing_period`, `unexpected_period`. `out_of_range` yêu cầu cả `minimum`/`maximum` Decimal string inclusive; hai kiểm tra period yêu cầu `expected_periods` list. Tên check lạ, lặp, cấu hình thiếu/thừa bị từ chối. `quality` trả JSON assessment và exit 2 khi policy không đạt; không kết hợp policy với `--min-value`, `--max-value` hay `--expect-period`. `research`/`store-research` từ chối toàn run trước khi tạo report khi policy không đạt; library dùng `evaluate_temporal_quality_policy` hoặc `research_run(..., quality_policy=...)`, local JSON tool có method `quality_policy` và option `quality_policy` của `research`. `store-put ... --quality-policy <file>` kiểm **trước khi insert**; snapshot vẫn từ chối duplicate toàn input ngay cả khi policy không yêu cầu. Không truyền policy giữ hành vi cũ.

Policy xét toàn input, bao gồm dữ liệu tương lai, nên sửa một future row có thể khiến cả run bị từ chối dù selection lịch sử không đổi. `late_ingestion` có thể hợp lệ và chỉ bị từ chối nếu caller chọn; sự hiện diện của period không chứng minh completeness. Policy là kiểm tra opt-in theo khai báo, không chứng minh quyền, nguồn, units hay PIT, không tự quarantine, không phải điều kiện truy cập/bảo mật. Policy không được lưu kèm snapshot: cần cung cấp lại khi `store-research`; output quality và policy có thể chứa metadata nhạy cảm.

Hai check clock opt-in dùng `{"reject_on":["availability_order","early_ingestion"]}`. `availability_order` phát hiện mỗi dòng có `available_at` lùi so với **dòng ngay trước của cùng series trong thứ tự input**; các series xen kẽ được xét riêng. `early_ingestion` phát hiện `ingested_at < available_at` trên từng dòng. So sánh theo instant UTC; bằng nhau không vi phạm. Kết quả `quality` chỉ thêm diagnostics cho checks được chọn: `violation_count`, danh sách số thứ tự observation từ 1; `availability_order` còn trả `previous_row` và series. Dòng là thứ tự record sau parse, không phải số dòng CSV vật lý. Cả hai quan hệ có thể hợp lệ trong thực tế; đây là policy do caller chọn, không tự suy calendar, thứ tự period/revision, tính đúng clock hay corruption. Với snapshot group, thứ tự là thứ tự envelopes rồi thứ tự record trong từng envelope: đảo group có thể đổi kết quả policy. Batch/backfill kiểm **từng CSV riêng**, không kiểm ordering xuyên files; diagnostics xét toàn input và có thể làm run quá khứ bị từ chối vì row tương lai.

Để từ chối ingestion quá ngưỡng thay vì từ chối mọi delay dương, chọn policy ví dụ `{"reject_on":["ingestion_delay"],"max_ingestion_delay_us":3600000000}`. Ngưỡng là integer microseconds trong khoảng `0`–`1000000000000000`, bắt buộc đi cùng check; so chính xác hai UTC instants, delay bằng ngưỡng được chấp nhận, lớn hơn bị từ chối. `quality.ingestion_delay` liệt kê `row`, `delay_us` và tổng vi phạm. Delay âm không bị check này từ chối; chọn thêm `early_ingestion` nếu cần. Check vẫn xét toàn input, kể cả future; clock và ngưỡng là khai báo của caller, không chứng minh latency feed hay tính đúng publication.

`research` và `store-research` có thể thêm `--validation-size N --validation-gap G`: thứ tự là train → validation_gap → validation → gap → test, trong đó `--gap` là khoảng trước test; thiếu validation thì `--validation-gap` phải bằng 0. Chỉ split theo số decision không tự purge nhãn; opt-in `--label-end` được mô tả bên dưới. Tùy chọn `--normalize-mean` fit population standard score cho mean tại từng decision **chỉ trên train**, rồi áp dụng cùng tham số cho mọi partition. Cần ít nhất hai decision train, mean tại mọi decision còn lại và variance train khác 0; trường hợp không đủ bị từ chối. Report ghi khoảng thời gian fit, tham số và giá trị đã chuẩn hóa. Không dùng các giá trị train đã chuẩn hóa như feature causal online: thống kê fit nhìn toàn bộ train, kể cả phần sau mỗi decision train. Caller chọn gap, horizon nếu cần purge, và chịu trách nhiệm giữ test độc lập. JSON tool nhận `validation_size`, `validation_gap` và `normalize_mean` tương ứng.

Hai lệnh trực tiếp cũng nhận `--causal-window N` để tính rolling standard score từ **N decision mean trước** thời điểm hiện tại; chọn số nguyên 2–99 và cung cấp ít nhất một decision sau cửa sổ. Ví dụ dùng fixture tổng hợp:

```bash
uv run --locked --no-sync vietquant research examples/synthetic_temporal_prices.csv \
  --kind series --namespace synthetic --name CPI --version v1 \
  --at 2025-01-01T10:00:00Z --at 2025-01-02T10:00:00Z \
  --at 2025-01-03T10:00:00Z --at 2025-01-04T10:00:00Z \
  --at 2025-01-05T10:00:00Z --at 2025-01-06T10:00:00Z \
  --at 2025-01-07T10:00:00Z --test-size 2 --gap 1 \
  --validation-size 1 --validation-gap 1 --causal-window 2
```

`store-research <database> <snapshot_id>` dùng cùng các `--at`, split và `--causal-window`; library, manifest và JSON tool dùng `causal_window`. Không kết hợp với `--normalize-mean`. Lịch sử đi qua validation/test gaps và các decision test trước, nên không phải transform đóng băng trên train. Warmup, thiếu mean hoặc variance bằng 0 được báo lý do thay vì điền số; mean đã làm tròn 34 chữ số. Chỉ số này không chứng minh availability, unit, quyền dữ liệu hay label/model-selection isolation.

Nếu caller có nhãn với thời điểm kết thúc đã biết, `research` và `store-research` nhận `--label-end` lặp một lần cho **mỗi** `--at`, theo cùng thứ tự. Mỗi endpoint cần UTC offset, không trước decision và được coi là inclusive. Ví dụ synthetic sau có bảy decision, hai label train chạm/vượt test start và bị loại:

```bash
uv run --locked --no-sync vietquant research examples/synthetic_temporal_prices.csv \
  --kind series --namespace synthetic --name CPI --version v1 \
  --at 2025-01-01T10:00:00Z --at 2025-01-02T10:00:00Z \
  --at 2025-01-03T10:00:00Z --at 2025-01-04T10:00:00Z \
  --at 2025-01-05T10:00:00Z --at 2025-01-06T10:00:00Z \
  --at 2025-01-07T10:00:00Z --test-size 2 --gap 1 --normalize-mean \
  --label-end 2025-01-01T10:00:00Z --label-end 2025-01-06T10:00:00Z \
  --label-end 2025-01-03T10:00:00Z --label-end 2025-01-07T10:00:00Z \
  --label-end 2025-01-05T10:00:00Z --label-end 2025-01-06T10:00:00Z \
  --label-end 2025-01-07T10:00:00Z
```

Library `research_run(..., label_ends=[...])` nhận các `datetime` có timezone; manifest và local JSON tool `research` nhận `label_ends` là mảng timestamp. Nếu có validation, train có endpoint **chạm hoặc vượt validation start** được chuyển vào `purged`, còn validation có endpoint **chạm hoặc vượt test start** được chuyển vào `purged_validation`. Hai partition bị loại giữ đầy đủ decision theo thứ tự; hai gap vẫn riêng và không được dùng để fit hoặc validation. Nếu không có validation, train vẫn purge theo test start và không thêm `purged_validation`. Manifest replay giữ toàn bộ decision và endpoint ban đầu đã chuẩn hóa UTC. Train hoặc validation rỗng sau purge bị từ chối; normalization cần ít nhất hai mean train còn lại và variance khác 0. Khi không chọn purge, behavior trước đó được giữ. Horizon do caller khai báo, không được xác minh; purge không loại leakage từ features, không chứng minh độc lập của test và không chống tái sử dụng holdout. Dataset quality vẫn đọc toàn input, kể cả tương lai; normalized train không phải causal online.

Có thể dùng `label_ends` cùng `causal_window`: purge quyết định label nào được giữ làm train/validation, còn rolling feature vẫn tính trên **toàn bộ chuỗi decision gốc** theo thứ tự, kể cả decision bị purge, gap và decision test trước. Report chỉ trả score cho decision còn trong các partition; `fit_start`/`fit_end` có thể chỉ tới decision bị purge vì các mean này là feature history, không phải label được dùng để train. Manifest replay vẫn giữ toàn bộ decision. Tổ hợp này không bảo đảm feature, label hay holdout độc lập; caller phải kiểm chứng availability và semantics feature riêng.

`causal_window` không kết hợp với `normalize_mean`; khi có thêm `label_ends`, CLI báo xung đột cố định, `tool` và `tool-session` trả `unsupported_research_options` không lặp request hay exception. Không suy mọi lỗi research khác đều được phân loại chi tiết.

`vietquant folds examples/synthetic_folds.json` tạo rolling walk-forward folds từ các decision và thời điểm kết thúc label do caller cung cấp. Training label có `label_end >= test_start` bị purge theo quy ước inclusive. Các training window sau vẫn có thể chứa test window trước; cần holdout cuối riêng, và hàm không tự fit preprocessing hay chứng minh không leakage.

## Snapshot local có chủ đích

Để lưu CSV do bạn cung cấp, trước hết chọn một đường dẫn SQLite **chưa tồn tại** trong thư mục riêng và tạo store bằng `vietquant store-init <database> --retain-local`. Sau đó dùng `vietquant store-put <database> <csv> --retain-local` cùng bốn tùy chọn series như lệnh `research` ở trên; lệnh trả `snapshot_id`. Dùng `vietquant store-research <database> <snapshot_id> --at ... --at ... --test-size 1` để chạy lại research từ dữ liệu đã lưu. `store-show` xuất CSV và metadata ra stdout.

Snapshot gắn bytes CSV với series và mapping được khai báo; cùng input/identity/mapping trả cùng ID và lần import lại không ghi thêm. Store giới hạn 100 snapshot, mỗi CSV tối đa 8 MiB; SQLite file tạo với quyền `0600`. Cờ `--retain-local` thể hiện **ý định lưu của caller, không phải bằng chứng quyền dữ liệu**. File không mã hóa, không tự xóa/expiry hay backup; digest có thể tiết lộ equality. Snapshot chứa dữ liệu user, đừng dùng dữ liệu nhạy cảm khi thư mục/thiết bị hoặc output không phù hợp. Không claim crash recovery hoặc concurrency qua network filesystem.

Để đưa nhiều CSV local vào một transaction:

```bash
vietquant store-put-batch <database> <csv-a> <csv-b> --retain-local \
  --kind series --namespace synthetic --name CPI --version v1
```

Một batch nhận 1–16 file, tối đa 8 MiB/file và 16 MiB tổng bytes CSV; tất cả dùng chung series, mapping `--column` và `--quality-policy` tùy chọn. Mọi input được đọc/validate trước khi ghi; một input lỗi hoặc policy từ chối khiến **không snapshot nào của batch được insert**. Các envelope hợp lệ được ghi trong một SQLite transaction; thiếu capacity hoặc lỗi insert cũng rollback. Output `items` theo thứ tự input, mỗi item có `snapshot_id`, `created` và quality; với duplicate trong batch, chỉ lần đầu thực sự insert có `created: true`, retry cùng input sau commit trả `false`. Library dùng `store_temporal_batch(path, [csv_bytes, ...], series, mapping, retain_local=True, quality_policy=...)`. Trên Linux, test dừng process sau insert đầu tiên và sau commit nhưng trước khi trả kết quả, rồi mở lại và retry; đây không kiểm chứng mất điện, lỗi đĩa hay mọi cấu hình storage. Các snapshot vẫn riêng biệt: batch không merge revision, không xác minh quyền hay tạo backup. Dữ liệu và digest vẫn nhạy cảm.

### Tiếp tục import theo manifest

Với store đã tạo và hai file tổng hợp đi kèm, chạy lệnh sau; manifest ghim đúng thứ tự SHA-256 của hai file, cùng series và `batch_size: 1`:

```bash
vietquant store-backfill <database> examples/synthetic_backfill_manifest.json \
  examples/synthetic_temporal.csv examples/synthetic_temporal_backfill.csv --inspect
vietquant store-backfill <database> examples/synthetic_backfill_manifest.json \
  examples/synthetic_temporal.csv examples/synthetic_temporal_backfill.csv --retain-local
```

`--inspect` chỉ đọc; mỗi lần `--retain-local` ghi tối đa một chunk bắt đầu từ snapshot đầu tiên còn thiếu. Chạy lại lệnh ghi cho tới khi `complete: true`; `next_index` là vị trí thiếu đầu tiên, đánh số từ 0 (bằng số file khi đã đủ). Cần truyền **toàn bộ cùng file**, đúng thứ tự, ở mỗi lần chạy. Manifest hỗ trợ 1–32 SHA-256 lowercase duy nhất, CSV tối đa 8 MiB/file và tổng 16 MiB, batch 1–16; optional `columns` và `quality_policy` dùng chung. Các file, hash, mapping và policy đều được validate trước khi insert; lỗi từ chối trước chunk hiện tại, nhưng **không hoàn tác các chunk đã commit trước đó**. Library dùng `store_temporal_backfill(path, manifest, list_of_csv_bytes, retain_local=True)` hoặc `inspect_only=True`.

Không có cursor hoặc manifest lưu trong DB: progress được dựng lại bằng cách đối chiếu snapshot envelope đầy đủ; snapshot tồn tại từ workflow khác cũng được tính, thay manifest là một request mới. `manifest_id` xác định request đã resolve, không xác thực nguồn/quyền và không ngăn sửa request. Hai writer có thể làm report tiến độ cũ ngay sau khi trả; retry vẫn kiểm lại membership. Không merge các CSV thành dataset chung, không truy xuất nguồn thực, không backup, và chưa qualify mất điện, lỗi đĩa hay network filesystem.

### Journal cho numeric stream offline

Tạo một journal riêng tại đường dẫn chưa tồn tại bằng `vietquant stream-journal-init <database> --retain-local`. Một chunk là JSON chứa đúng `source` và `events` như `examples/synthetic_stream.json` (không có `checkpoint`). Ghi bằng `vietquant stream-journal-append <database> <chunk-id> <chunk.json> --retain-local`. Mỗi lần ghi yêu cầu intent lưu riêng. Tiếp tục bằng chunk mới cùng source và ID khác; `vietquant stream-journal-show <database>` trả trạng thái, còn `vietquant stream-journal-get <database> <chunk-id>` đọc kết quả đã commit. Library có `create_stream_journal`, `append_stream_journal`, `inspect_stream_journal`, `get_stream_journal_chunk`; JSON tool vẫn không mở path hay ghi journal.

Mỗi journal chỉ có một stream, tối đa 32 chunk; mỗi request tối đa 2 MiB, result 4 MiB và tổng request+result 16 MiB. Chunk có 1–10.000 events. Mọi lần đọc hoặc ghi kiểm tra lại lịch sử bounded và replay; một SQLite transaction ghi request, kết quả và checkpoint. Cùng ID với cùng request JSON sau canonicalization trả `created: false` cùng result, kể cả sau chunk khác; cùng ID với input khác bị từ chối. Các writer được SQLite serialize, không cam kết thứ tự đến; input cũ hoặc sequence trùng bị từ chối. Nếu response mất, đọc lại bằng ID hoặc retry đúng request. Trước khi dùng dữ liệu thật, caller phải tự xác định quyền lưu; file không mã hóa/expiry, kết quả có thể chứa dữ liệu nhạy cảm, các file SQLite phụ có thể còn lại sau crash. Tạo file mới với mode `0600`, không ghi đè file hiện hữu; không bảo vệ khỏi kẻ thao tác đồng thời thư mục.

Việc replay lịch sử có thể phát hiện sai lệch so với implementation hiện tại, không xác thực nguồn, ngăn sửa lại toàn bộ database hay khôi phục một bản cũ. Format/API thử nghiệm chưa cam kết tương thích version, backup hoặc migration. SQLite transaction không bao gồm consumer hoặc tác động downstream: không có exactly-once ngoài DB. Test process-death không chứng minh mất điện, lỗi đĩa, network filesystem, multi-host, feed thực hay paper/live trading.

## Extension và profile thử nghiệm

`examples/custom_temporal_adapter.py` đăng ký một callable adapter bên ngoài core với `TemporalAdapterRegistry`, map cột rồi chạy `research_run`. Registry chỉ nhận đúng tên/version được đăng ký, từ chối duplicate và kiểm tra kiểu/series đầu ra; code adapter chạy cùng process, **không phải sandbox**. API chưa có stability/compatibility policy.

Ngoài registry cũ không thay đổi contract, `NegotiatedTemporalAdapterRegistry` cho phép đăng ký `TemporalAdapterDeclaration(name, adapter_version, interface_version, capabilities)` và loader trusted. `interface_version` phải bằng `TEMPORAL_ADAPTER_INTERFACE` (`vietquant.temporal-observation.v1`), so chính xác; `capabilities` là tuple tối đa 64 cặp `(tên, Capability)` với tên không trùng. `assess(name, version, required)` trả assessment theo thứ tự yêu cầu mà không gọi loader. `load(..., required=[...])` chỉ gọi loader khi mọi requirement được khai báo `supported`; `unknown`, thiếu declaration hoặc `unsupported` ném `AdapterNegotiationError` chứa `assessment`. Tối đa 64 requirement, không tự downgrade hay đoán tương thích giữa version. Loader được chọn trước khi iterable requirements được đọc; output vẫn giới hạn và kiểm kiểu/series như registry cũ.

Kết quả chỉ so sánh **khai báo do caller cung cấp**, không chứng minh loader thực sự có capability, data rights hay tính đúng. Không có automatic discovery, lifecycle, thread-safety hoặc API stability được cam kết. Check không áp dụng cho `TemporalAdapterRegistry` cũ. Một callable/iterable trusted có thể chạy code và I/O tùy ý, kể cả trước hoặc trong kiểm tra; đây không phải permission gate hay sandbox.

`NegotiatedTemporalAdapterRegistry.load` có thể nhận `cancel=<threading.Event>` do caller giữ. Khi event đã set tại một checkpoint hợp tác, hàm ném `AdapterLoadCancelled` và không trả partial rows; event đã set trước lần gọi được kiểm trước khi đọc requirements hoặc gọi loader. Cần giữ event set đến khi call kết thúc. Cancellation **không ngắt** requirements iterator, loader, `iter`, `next` hoặc I/O đang block; sau khi chúng trả về mới có thể quan sát event. Lỗi từ callback vẫn propagate; cancel sau checkpoint cuối có thể không được thấy. Stream/iterator vẫn thuộc caller hoặc loader, registry không gọi `close` và không rollback side effect. Đây không phải timeout, preemption hay sandbox; API registry cũ và đường không truyền `cancel` không đổi.

Package mẫu độc lập ở `examples/declared_temporal_adapter/` có metadata riêng và hai mapping CSV synthetic khác nhau cho macro/price. Sau khi cài VietQuant và package mẫu vào môi trường riêng, chạy `python -I -m vq_example_adapters` để xem revision trước/sau publication theo clock giả định; `verify.sh` build và cài **hai wheel riêng** để chạy ví dụ ngoài source tree. Lệnh ví dụ tại repo dùng `uv pip install --python <venv>/bin/python --no-deps examples/declared_temporal_adapter` sau khi đã cài VietQuant; build backend cần sẵn hoặc được cài theo policy môi trường. Dependency pin chính xác chỉ áp dụng bản dev của ví dụ, không chứng minh compatibility của version khác. Giá synthetic không xác nhận raw/adjusted, venue, nguồn hay fillability; code adapter là trusted, không được sandbox, và mẫu không cấp quyền dữ liệu.

`vq_simulation.MarketProfile` nhận coverage và các khoảng session có offset từ caller, chuẩn hóa về UTC; `sessions: null` nghĩa là liên tục trong coverage, không phải mọi thời điểm. Ngoài coverage là `unknown`. Profile có thể khai báo `tick_size` và `lot_size` dưới dạng chuỗi Decimal dương: quantity của submit/fill phải là bội số của lot, giá fill phải là bội số của tick; mark định giá không được kiểm tra theo tick. Với fill tape và episode, lệnh giả định vi phạm bị từ chối. Với backtest, fill bị từ chối thành hold có lý do; benchmark bị đánh dấu unavailable nếu fill ban đầu không hợp lệ. Gymnasium mask và `info.refusal` phản ánh từ chối. Không khai báo profile/increment thì report cảnh báo không kiểm điều kiện tương ứng. Các giả định không xác minh venue thật; chưa mô hình settlement, funding, corporate actions hay lịch tự sinh.

## Simulation, stream và episode offline

```bash
uv run --locked --no-sync vietquant simulate examples/synthetic_scenario.json
uv run --locked --no-sync vietquant simulate examples/synthetic_expiry.json
uv run --locked --no-sync vietquant stream-replay examples/synthetic_stream.json
uv run --locked --no-sync vietquant stream-chunk examples/synthetic_stream.json
uv run --locked --no-sync vietquant stream-episode examples/synthetic_stream_episode.json
uv run --locked --no-sync vietquant episode examples/synthetic_episode.json
```

- `simulate` đọc tape `submit`/`fill`/`cancel` với fill, giá, phí và thời gian **do caller giả định**. Ledger long-only một instrument kiểm tra số dư/vị thế, partial fill và thứ tự; báo gross realized P&L theo FIFO, cost basis và tổng phí. Mark tùy chọn (các trường `at`, `effective_at`, `available_at`, `ingested_at`, `price`) cho gross unrealized, equity và economic P&L sau phí; vị thế mở không có mark thì các số đó là `null`. Phí được trừ riêng, không phân bổ vào lots. Không có order matching, cash reservation, market impact, settlement hay tax accounting; mark không chứng minh giá thực thi.

Trong `simulate`, `submit` có thể khai báo `expires_at` với offset, phải sau `at`. Đây là **exclusive deadline giả định**: trước bất kỳ caller event nào đúng thời điểm đó, simulator chuyển phần còn lại của lệnh đang mở thành `expired`; fill/cancel tại hoặc sau deadline bị từ chối. Nhiều expiry cùng instant được xử lý theo thứ tự submit; cancel hoặc fill hoàn tất trước deadline không sinh expiry. Clock chỉ tiến tới caller event tiếp theo hoặc `mark.at`, không chạy theo wall clock và không tự tiến sau cuối tape: nếu chưa tới deadline, lệnh vẫn `open`. Expiry được xử lý cả ngoài profile session/coverage do nó là timer do caller khai báo, không phải venue event. Trace có entry `type="expire"`, `source="simulator"`, `event_id`/`sequence` là `null` và `remaining` là lượng chưa khớp; không thay đổi cash, position hay fees. Đây không phải quy tắc time-in-force của sàn.

- `stream-replay` dùng một sequence và value replacement tổng hợp; sau gap/stale, value bị ẩn tới snapshot hợp lệ. Không kết nối feed thực, order book, paper mode hay tự recovery qua network.
- `stream-chunk` và `replay_numeric_stream_chunk(request)` xử lý 1–10.000 events mỗi lần. Bắt đầu với object có `source` và `events`, không truyền `checkpoint`; để tiếp tục, thêm `checkpoint` nguyên vẹn từ kết quả trước cùng `source` và các events mới. JSON tool có method `stream_chunk` nhận cùng object trong `params`. Sequence, receive time, event-time high-water và trạng thái quarantine được chuyển qua ranh giới chunk; một snapshot hợp lệ có thể đồng bộ lại theo quy tắc của stream giả lập. Chạy lại cùng chunk với **checkpoint đầu vào** cho cùng kết quả; dùng checkpoint đầu ra với cùng events bị từ chối. Không có thay đổi dữ liệu/ghi checkpoint tự động. Checkpoint chỉ được kiểm tra cấu trúc, không được xác thực nguồn hoặc chống sửa/rollback; người dùng phải tự lưu và phối hợp checkpoint với kết quả downstream một cách atomic. Đảo hoặc giả checkpoint hợp lệ có thể tạo kết quả sai; đây không chứng minh recovery sau crash, exactly-once, quyền dữ liệu hay feed thực.
- `stream-episode` nối replacement stream local với fixed actions và ledger episode. Chỉ dùng đoạn liên tục trước gap/stale đầu tiên; quote cuối tin cậy chỉ dùng mark, không tự bán hay tiếp tục sau snapshot recovery. Episode bị ngắt bởi gap/stale báo `truncated`; kết thúc tape bình thường báo `terminated`. Giả định `event_at` là effective, `received_at` là availability/ingestion, và replacement value là quote; các giả định này không được xác minh. Output có trusted events, sequence, halt và episode; toàn bộ input vẫn được validate trước khi chạy. Nếu chưa có hai quote tin cậy, `episode` là `null`. Đây không phải feed thật, paper/live trading hay đo latency.
- `episode` chạy actions cố định trên quote giả định, immediate fill, phí cố định và reward là thay đổi marked equity. `vq_simulation.QuoteTapeEnvironment` cung cấp `reset`/`step`, tách `terminated`/`truncated`; không phải market model hay chứng minh lợi nhuận. Scenario có thể khai báo `"slippage": "0.5"` là độ lệch giá bất lợi tuyệt đối trên mỗi đơn vị; mặc định bằng `"0"`.

Các output chỉ phản ánh mô hình và input do caller đưa; không dùng như bằng chứng thanh khoản hay tính khả thi giao dịch. `simulate` không chứng minh decision được tạo từ dữ liệu point-in-time; tính causal của data pipeline và simulation phải được kiểm riêng. Không có đường gửi lệnh thật.

## Backtest moving-average giả định

`vietquant backtest examples/synthetic_backtest.json` chạy chiến lược long/flat với fast/slow moving averages, quantity và phí cố định. Quyết định từ quote hiện tại chỉ có thể khớp giả định ở quote kế tiếp **trong tape do caller chọn**, không nhất thiết là quote kế tiếp trong nguồn; quote cuối chỉ mark, không khớp lệnh. Report bao gồm trace, P&L, drawdown tuyệt đối và buy-and-hold benchmark; benchmark mua tại quote đầu, vị thế cuối được mark chứ không bán. Scenario `backtest`/`episode` và các tape `train-q` nhận `slippage` là Decimal string không âm (mặc định `"0"`); với CSV/snapshot dùng `--slippage 0.5`. Buy giả định ở `quote + slippage`, sell ở `quote - slippage`; giá không dương hoặc lệch tick bị từ chối. Benchmark và strategy dùng cùng giả định; mark vẫn dùng quote. `slippage_cost` đã nằm trong fill price và P&L, không trừ lần nữa. Đây không phải spread hay cost đo trên thị trường.

Tín hiệu so sánh các tổng Decimal bằng cross-multiplication chính xác trong miền được hỗ trợ; hai giá trị mean hiển thị được làm tròn 34 chữ số nên có thể trông bằng nhau dù tín hiệu khác. Episode, sensitivity và training giới hạn cả workload ước lượng để xử lý session profile; request quá giới hạn bị từ chối, không cắt bớt session.

Để so các giả định chi phí trên **cùng tape giả định**, chạy:

```bash
uv run --locked --no-sync vietquant sensitivity examples/synthetic_backtest.json \
  --cost 1:0 --cost 1:0.5 --cost 2:0.5
```

Mỗi `--cost` là `fee:slippage`, ghi đè cả hai giá trị của scenario; tối đa 16 case và có giới hạn workload. Report ghi P&L, delta so case đầu, phí/slippage, số fill/refusal, benchmark và assumptions. Cùng workflow có library `vq_backtest.cost_sensitivity` và local JSON tool `cost_sensitivity`. Phí khác nhau có thể đổi số fill, nên delta không tự là causal attribution; cùng tape không phải independent trials hay bằng chứng strategy có hiệu quả.

Để chọn bộ moving-average windows trên train và đánh giá **một** bộ được chọn trên holdout về sau:

```bash
uv run --locked --no-sync vietquant select-backtest examples/synthetic_selection.json
uv run --locked --no-sync vietquant select-csv examples/synthetic_selection_prices.csv \
  --kind series --namespace synthetic --name CPI --version v1 \
  $(for day in $(seq -w 1 15); do printf '%s ' --at "2025-01-${day}T10:00:00Z"; done) \
  --candidate 1:2 --candidate 1:3 --candidate 2:3 --test-size 7 --gap 1 \
  --initial-cash 1000 --currency SYNTH --instrument example:asset --quantity 2 --fee 1
```

`select-backtest` nhận JSON gồm `scenario`, `candidates`, `test_size` và `gap` tùy chọn. `select-csv`/`store-select` dựng tape từ các `--at` và cùng quy tắc revision của temporal backtest; `store-select <database> <snapshot_id>` dùng cùng options chọn window nhưng không cần identity hay mapping. Library tương ứng là `vq_backtest.select_backtest`, `vietquant.select_temporal_backtest`; JSON tool hỗ trợ `select_backtest` và `select_temporal_backtest`. Mỗi candidate chạy trên train, chọn economic P&L cao nhất; hòa chọn candidate xuất hiện trước. Test chỉ chạy bộ được chọn. Hai tape bắt đầu **flat với cùng vốn**, không chuyển vị thế hay warm-up từ train sang test; tối thiểu `slow_window + 2` quote cho cả hai, tối đa 32 candidate và có giới hạn workload. Toàn input kể cả gap/test được validate trước khi chọn, nên dòng tương lai sai có thể từ chối toàn run. Gap không chứng minh độc lập, không purge label và không hiệu chỉnh multiple testing; lặp lại chọn/đọc test có thể làm mất vai trò holdout.

`uv run --locked --no-sync vietquant walk-forward examples/synthetic_walk_forward.json` thực hiện nhiều rolling fold và giữ một trailing holdout. Mỗi fold chọn window trên train riêng rồi chỉ đánh giá candidate đã chọn trên test; các test window không chồng nhau. Cuối cùng chọn lại window trên training window ngay trước holdout, cách một `gap` tùy chọn. JSON gồm `scenario`, `candidates`, `train_size`, `test_size`, `holdout_size`, `gap` và `step_size` tùy chọn. `walk-forward-csv` và `store-walk-forward` dùng cùng options như `select-csv`/`store-select`, thêm `--train-size`, `--holdout-size`, và `--step-size` tùy chọn. Library `walk_forward_backtest`/`walk_forward_temporal_backtest` và JSON tool cùng tên cũng hỗ trợ workflow này.

Mỗi fold và holdout khởi tạo flat, P&L **không được ghép thành equity curve liên tục**; training sau và final training có thể chứa test của fold trước. Holdout không tham gia chọn window trong một run, nhưng caller có thể tái sử dụng nó khi thay request; không có enforcement chống lặp. Output không hiệu chỉnh multiple testing, không purge label, không chứng minh PIT hay độc lập, và không phải bằng chứng lợi nhuận.

Có thể nối temporal CSV từ caller vào cùng mô hình:

```bash
uv run --locked --no-sync vietquant backtest-csv examples/synthetic_temporal_prices.csv \
  --kind series --namespace synthetic --name CPI --version v1 \
  --at 2025-01-01T10:00:00Z --at 2025-01-02T10:00:00Z \
  --at 2025-01-03T10:00:00Z --at 2025-01-04T10:00:00Z \
  --at 2025-01-05T10:00:00Z --at 2025-01-06T10:00:00Z \
  --at 2025-01-07T10:00:00Z --initial-cash 1000 --currency SYNTH \
  --instrument example:asset --quantity 2 --fee 1 --fast-window 1 --slow-window 3 \
  --profile examples/synthetic_profile.json
```

Với snapshot đã lưu từ cùng CSV, `vietquant store-backtest <database> <snapshot_id>` nhận cùng các tùy chọn `--at`, vốn, instrument, quantity, fee, window, slippage và profile JSON tùy chọn; identity/mapping lấy từ snapshot. `backtest` và `episode` nhận profile ngay trong scenario JSON; `train-q` nhận profile trong từng tape, với cùng name/version/tick/lot nhưng coverage/session có thể khác. Mỗi thời điểm phải có đúng một revision đã khả dụng/ingest với `effective_at` đúng bằng thời điểm đó; thiếu hoặc mơ hồ bị từ chối, không forward-fill. Tape chỉ gồm các thời điểm `--at`: dòng xen giữa bị bỏ qua, kể cả khi nó là quote tiếp theo trong CSV. Các revision đã chọn giữ nguyên trong lịch sử chiến lược, không tính lại khi revision cũ xuất hiện muộn. CSV trực tiếp từ chối duplicate đã nhìn thấy ở mỗi decision; `store-put` từ chối duplicate revision/availability trên **toàn bộ** input, kể cả tương lai, nên hai đường không nhận cùng mọi input. Cả hai validate cấu trúc toàn input trước khi chạy. Clock và ý nghĩa price là khai báo của caller: timestamp trùng không chứng minh quote có thể giao dịch. Không mô hình spread, thanh khoản, impact, funding, thuế, settlement hoặc corporate actions. `backtest-csv` đơn lẻ không có train/test; output không phải khuyến nghị đầu tư.

Để backtest các snapshot đã lưu riêng, truyền thêm ID theo thứ tự mong muốn; có thể lặp `--also-snapshot` với `store-backtest`, `store-select` và `store-walk-forward`:

```bash
vietquant store-backtest <database> <snapshot-a-id> --also-snapshot <snapshot-b-id> \
  $(for day in $(seq -w 1 15); do printf '%s ' --at "2025-01-${day}T10:00:00Z"; done) \
  --initial-cash 1000 --currency SYNTH --instrument example:asset --quantity 2 \
  --fee 1 --fast-window 1 --slow-window 3
```

Nhóm gồm **2–16 ID khác nhau**, tối đa 32 MiB envelope và 100.000 observations, cùng series/mapping; store được đọc trong một SQLite read transaction và từng digest/envelope được xác thực trước khi chạy. Report giữ thứ tự `snapshot_ids`; caller cần giữ cả IDs lẫn options để chạy lại. Đảo thứ tự có thể đổi provenance trong report, không phải tự tạo dataset mới. Nhóm chỉ là union tạm trong memory, không lưu merged lineage. Conflict revision hoặc availability bị từ chối trên **toàn nhóm**, kể cả row tương lai ngoài các `--at`; toàn input vẫn được validate. Hash không xác minh nguồn, quyền, availability thực, fillability hay hiệu quả chiến lược.

JSON tool có ba method tương ứng: `backtest_snapshot_group`, `select_snapshot_group`, `walk_forward_snapshot_group`. `params` bắt buộc có `snapshot_ids` (2–16 lowercase SHA-256 duy nhất), `snapshots_base64` canonical cùng số lượng và thứ tự, `decisions`, `initial_cash`, `currency`, `instrument`, `quantity`, `fee`. Backtest cần `fast_window`, `slow_window`; selection cần `candidates`, `test_size` và có thể có `gap`; walk-forward thêm `train_size`, `holdout_size` và có thể có `step_size`. Cả ba nhận `profile`/`slippage` tùy chọn. Tool kiểm hash từng envelope, series/mapping, giới hạn và conflict trước khi chạy; report có `input.snapshot_ids`, mapping và warnings. Tool **không mở store**; caller cung cấp bytes envelope, có thể chứa dữ liệu nhạy cảm. Tổng base64 không vượt 16 MiB; CLI `tool` còn giới hạn **toàn request** 16 MiB ký tự, vì vậy capacity thực nhỏ hơn 32 MiB của store. Thử ba workflow với fixture hoàn toàn tổng hợp:

```bash
uv run --locked --no-sync python examples/synthetic_snapshot_group_request.py | uv run --locked --no-sync vietquant tool
uv run --locked --no-sync python examples/synthetic_snapshot_group_request.py --method select_snapshot_group | uv run --locked --no-sync vietquant tool
uv run --locked --no-sync python examples/synthetic_snapshot_group_request.py --method walk_forward_snapshot_group | uv run --locked --no-sync vietquant tool
```

## Gymnasium và tabular-Q tùy chọn

```bash
uv sync --locked --group dev --extra rl
uv run --locked --no-sync vietquant train-q examples/synthetic_training.json
uv run --locked --no-sync vietquant train-q examples/synthetic_training.json --seeds 7,0,1
```

`vq_gymnasium.QuoteGymEnv` là adapter Gymnasium 1.3.0 cho quote episode offline, với action mask và `terminated`/`truncated`; observation/reward dùng float64, accounting trong `info` giữ chuỗi Decimal. `train-q` huấn luyện Q-table nhỏ trên tape train; ví dụ khai báo thêm validation và test theo thứ tự thời gian, cùng instrument và giả định vốn/fee. Sau mỗi episode, nó chọn checkpoint có economic P&L cao nhất trên validation (hòa chọn episode sớm nhất), rồi đánh giá checkpoint đã chọn một lần trên test. Checkpoint chỉ ở memory. Report ghi instrument, currency, vốn, quantity, fee, khoảng input, thời điểm observation cuối và cờ dừng; nếu `max_steps` gây truncation, P&L tính tại thời điểm dừng chứ không phải cuối tape. Nếu bỏ validation, test dùng checkpoint cuối và có warning. Đây là smoke experiment, không có SB3, live feed hay bằng chứng strategy có hiệu quả; validation được dùng lặp lại để chọn checkpoint, còn việc tái sử dụng test để chọn tham số vẫn gây selection bias.

`--seeds` chạy từ 1 đến 32 seed số nguyên 32-bit không trùng, ghi đè `seed` trong JSON (nếu có). Library tương ứng là `vq_training.train_evaluate_many(..., seeds=[7, 0, 1])`. Mỗi seed khởi tạo Q-table/RNG riêng, chọn checkpoint riêng trên validation; toàn bộ policy được freeze **trước** khi đánh giá từng policy trên cùng test tape. Report giữ mọi trial theo thứ tự input, thêm min/max và số kết quả dương/zero/âm; không chọn seed tốt nhất trên test. Workload tổng trên tất cả trial và session profile bị giới hạn trước khi train. Các trial chia sẻ cùng dữ liệu, vì vậy khoảng min–max chỉ mô tả **seed sensitivity trên tape đó**, không phải confidence interval hay uncertainty của thị trường. Caller vẫn có thể gây selection bias nếu dùng kết quả test để chọn seed hoặc thay thử nghiệm rồi xem lại. Report có thể chứa dữ liệu nhạy cảm; việc lưu/chia sẻ output do caller quyết định.

Trên các tape train/validation/test, `quantity`, `fee`, `initial_cash` và `slippage` được so sánh theo giá trị Decimal chính xác sau khi validate riêng từng tape; ví dụ `2`, `2.0` và `2.000` được coi là bằng nhau. Giá trị không hợp lệ hoặc thực sự khác nhau vẫn bị từ chối; `instrument` và `currency` vẫn phải khớp chính xác. Report giữ cách biểu diễn của tape train.

`train-q` ghi warnings cho từng tape train/validation/test khi thiếu profile, session coverage hoặc tick/lot increment. Nếu phép tính để xác định khả năng mua/bán vượt precision Decimal hỗ trợ, action đó bị mask và request tương ứng trở thành hold với `refusal="arithmetic_exceeds_supported_precision"`; không làm tròn để quyết định. Adapter khôi phục state nếu phát sinh lỗi trong lúc dựng output của `step`/`reset`; đây là hành vi local đã test, không phải giao dịch atomic với hệ thống ngoài.

## JSON tool cục bộ

```bash
printf '%s\n' '{"method":"capabilities","params":{}}' | uv run --locked --no-sync vietquant tool
```

`tool` nhận một JSON request trên stdin và trả một JSON response; gọi `capabilities` để lấy danh sách method hiện tại. Method lạ bị từ chối. Đây là một giao diện local để client có thể tự tích hợp, **không phải** MCP server, AI agent/provider, sandbox, cơ chế authentication/approval hay egress policy. Đầu vào và output có thể chứa dữ liệu; caller chịu trách nhiệm quyền, consent và mọi thao tác chuyển cho bên thứ ba.

Client local có thể mở một process để gọi nhiều lần, với policy do host chọn rõ trước khi đọc stdin:

```bash
printf '%s\n' '{"method":"capabilities","params":{}}' '{"method":"submit_order","params":{}}' |
  uv run --locked --no-sync vietquant tool-session --allow capabilities --max-attempts 2
```

Mỗi dòng là một request JSON UTF-8 và nhận một response JSON với `ok`, `remaining`, `result` hoặc `error.code`. Ví dụ trên liệt kê đúng method được cho phép rồi từ chối `submit_order`; mỗi dòng, kể cả lỗi, tốn một attempt. Khi hết budget process kết thúc; library `LocalToolSession.handle_line` trả `budget_exhausted` nếu gọi tiếp. Host có thể lặp `--allow METHOD`, chọn `--max-attempts` từ 1 đến 1000 và giới hạn ký tự input/output bằng `--max-request-chars`/`--max-response-chars` từ 128 đến 16.777.216. Giới hạn input tính theo ký tự Unicode, output theo JSON ASCII-escaped; LF hoặc CRLF phân khung không tính. Kết thúc input không có newline vẫn xử lý frame cuối. Frame chứa UTF-8 sai hoặc quá dài bị từ chối và process đóng sau response lỗi; response của các frame trước vẫn được phát trước đó. Output quá dài bị từ chối sau khi tính toán; không phải giới hạn memory/CPU cứng.

Stdin/source cần là binary stream hỗ trợ `readinto` hoặc `readinto1`. Khi đọc nonblocking trả would-block, CLI dừng với exit 2 thay vì coi đó là EOF; library phát `BlockingIOError`, không dispatch prefix chưa hoàn tất. Không tái sử dụng source sau lỗi hoặc khi session dừng: decoder có thể đã đọc trước. Writer trả short count được ghi tiếp; zero/invalid count hoặc lỗi ghi được báo, nhưng operation và budget đã dùng không rollback. Write/flush thành công không chứng minh bên nhận đã nhận đủ; chưa xử lý broken-pipe hay retry/timeout tổng quát.

Riêng CLI `tool-session` xuất stdout dưới dạng JSONL ASCII-escaped, tương thích UTF-8 bất kể `PYTHONIOENCODING`. Trước thay đổi này môi trường UTF-16/UTF-32 có thể đổi encoding stdout; consumer từng cố ý đọc encoding đó cần chuyển sang UTF-8. Library `run_tool_session` vẫn nhận text writer do caller quản lý, không thay encoding của writer.

Nếu tool đã trả result nhưng result không serialize được thành JSON hợp lệ, session trả mã cố định `operation_failed` thay vì coi đó là request sai; một attempt đã được tiêu thụ. Mã này không chứng minh operation chưa có side effect và không cấp bảo đảm retry an toàn. Session có thể xử lý dòng tiếp theo nếu còn budget; kết quả thành công vẫn là dữ liệu chưa được redacted và không tin cậy.

Allowlist và budget chỉ áp dụng cho các call **đi qua session này**. Chúng không xác thực caller, không sandbox Python, không ngăn host dùng trực tiếp API khác, không cấp quyền dữ liệu, approval, network hay egress; không có timeout/preemption, budget chia sẻ qua process hoặc persistence. Session giữ lock trong lúc chạy tool nên thao tác bị block có thể chặn call khác. Errors không chứa payload hoặc exception; kết quả thành công vẫn có thể chứa toàn bộ dữ liệu do caller đưa vào. Không cung cấp AI model/client, MCP, feed thực hay giao dịch thật.

## Capability assessment thử nghiệm

```python
from vietquant import Capability, CapabilityStatus, assess_capabilities

declared = {"observations": Capability(CapabilityStatus.SUPPORTED)}
result = assess_capabilities(["observations", "depth"], declared)
print(result.status.value)  # unknown: depth chưa được khai báo
```

Kết quả chỉ tổng hợp **declaration do caller cung cấp**, không kiểm chứng dataset, market, provider, version, compatibility hay quyền sử dụng; không cấp phép thực hiện operation. API có thể thay đổi trước khi có spec và policy ổn định.

## Revision theo thời điểm — thử nghiệm

```python
from datetime import UTC, datetime
from decimal import Decimal
from vietquant import Observation, ResourceRef, latest_observations

series = ResourceRef("series", "synthetic", "CPI", "v1")
first = Observation(series, "2024-12", "r1", datetime(2025, 1, 5, tzinfo=UTC), Decimal("100"))
revised = Observation(series, "2024-12", "r2", datetime(2025, 1, 7, tzinfo=UTC), Decimal("103"))
visible = latest_observations([first, revised], series, datetime(2025, 1, 6, tzinfo=UTC))
assert visible == (first,)
```

Hàm chọn bản mới nhất có `available_at <= cutoff` cho mỗi `period`, chỉ trong iterable do caller đưa vào. `period` được sắp xếp theo chuỗi, không phải calendar; revision hoặc thời điểm khả dụng trùng trong tập **đã nhìn thấy** bị từ chối. Caller tự khai báo `available_at`: hàm không xác minh nguồn, đơn vị, availability, quyền dữ liệu hay tính hợp lệ của kết quả nghiên cứu; không có lưu trữ hoặc tải dữ liệu. Xem [STATUS](docs/STATUS.md) cho test và giới hạn.
