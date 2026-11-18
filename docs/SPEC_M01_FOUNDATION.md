# M01 — Đặc tả foundation để review

> **Trạng thái: DỰ THẢO, CHƯA REVIEW/PHÊ DUYỆT.** Đây là đầu ra M00-T06, không phải tuyên bố M00/M01 hoàn tất. Owner trực tiếp cho phép **bắt đầu** M01 song song M00, không phê duyệt nguyên văn spec hoặc plan này. Gate CI remote, lựa chọn license và review/security còn mở. Xem [owner intent](OWNER_INTENT.md), [program](MILESTONE_PROGRAM.md), [plan M01](PLAN_M01_FOUNDATION.md) và [status](STATUS.md).

## 1. Mục tiêu và ranh giới

M01 tạo một developer foundation Python có thể cài, chạy CLI local, kiểm thử và build artifact; cùng một `verify.sh` là lệnh kiểm tra cục bộ và là lệnh mà workflow được lưu tham chiếu. Python/uv và layout hiện tại là lựa chọn **tạm thời**, không quyết định stack dài hạn cho core hay engine. Chỉ claim môi trường đã chạy; `requires-python >=3.11` là metadata, không tự chứng minh tương thích mọi Python 3.11+ hoặc hệ điều hành.

Ngoài phạm vi M01: data adapters, research/backtest engine, market profiles, live feed, simulator, RL, AI/provider, live-order, release/publish; không tự `git init`, commit hoặc push. Một CLI doctor không phải application research và không hoàn tất FR-01–FR-15. Quyền dùng dữ liệu, phần mềm và tái phân phối là các gate riêng.

**Từ ngữ:** `QUAN SÁT` là hành vi/kiểm tra đã có evidence; `ĐỀ XUẤT` là contract hoặc test cần review; `MỞ` là quyết định/evidence còn thiếu. Các điều kiện dưới đây là tiêu chí ứng viên, không phải approval hay quyền bật GitHub Actions.

## 2. Contract và evidence theo work package

| ID | Contract/điều kiện để đóng sau review | Hiện trạng quan sát và giới hạn |
|---|---|---|
| M01-T01 | Package metadata rõ, build wheel/sdist vào scratch ngoài source; wheel cài trong venv mới và CLI chạy ngoài source. Lập inventory artifact và kiểm tra archive, phân biệt install từ wheel với sdist. | `pyproject.toml` dùng Hatchling, version `0.0.0.dev0`, runtime dependencies rỗng. `verify.sh` build wheel/sdist, kiểm archive và cài wheel `--no-index --no-deps`; lần trước đã thử cài sdist offline với backend từ cache, không chứng minh máy chưa có cache. |
| M01-T02 | Một lệnh local có kết quả fail-closed với test/lint/build thất bại; khi được owner cho bật CI, workflow phải gọi lệnh đã review và có run thực. Scratch root phải tồn tại, không nằm trong source tree sau phân giải symlink, và được kiểm tra trước khi gọi `uv`. | `verify.sh` có preflight, sync lock, Ruff, pytest, build/inspect và clean-install; CI remote **tạm dừng**, workflow lưu tại `.github/workflows-disabled/ci.yml`. Đây không phải remote CI pass. Path preflight không phải sandbox hay biện pháp chống filesystem race. |
| M01-T03 | Test tối thiểu phải discover/execute khác 0; có success, malformed input và failure propagation. Chạy kiểm tra cố tình fail và zero-test trên bản sao cô lập của **phiên bản runner hiện tại**, không chỉ dựa kết quả lịch sử. Ghi collected/passed/failed/skipped. | `VIETQUANT_VERIFY_RL=1 ./verify.sh` gần nhất exit 0, thu thập **488**, **488 passed**, không skip. Runner controls dùng bản sao runner và guard trực tiếp. [Review lại độc lập hẹp](reviews/2026-11-17-m01-execution-guard-review.md) chỉ áp dụng bytes runner/test trước đó; không tuyên bố property/fuzz/security suites đã có. |
| M01-T04 | Xác định license phần mềm; kiểm tra license/secret/dependency vulnerability theo phạm vi phát hành, policy điều tra finding, dependency/lock/build provenance và kênh security. Kiểm tra thật với positive control; không ghi secret/PII vào log. | Archive path allowlist và một CLI canary tồn tại, không phải secret scan toàn repo. Audit Linux/Python trước đó phát hiện 0 advisory trong 10 dependency được xét, có positive control; chưa bao phủ Windows, hash, license pháp lý hay future advisories. Chưa chọn license. |
| M01-T05 | Onboarding nêu exact toolchain được hỗ trợ/thử, prerequisites và rollback không phá dữ liệu; smoke từ artifact qua public entrypoint và có thể chỉ ra artifact đã dùng. | `README.md`/`docs/CONTRIBUTING.md` hướng dẫn foundation; wheel clean-install và `doctor` đã chạy trên Linux/Python 3.11.14. Git đã được khởi tạo theo yêu cầu owner; rollback bằng commit và compatibility matrix đa nền tảng chưa được kiểm. |

## 3. Giao diện CLI và failure boundary

**Đề xuất contract có thể review**, dựa trên code hiện tại `src/vietquant.py`:

1. Console command `vietquant --version` và `python -m vietquant --version` trình bày version distribution cài đặt; `vietquant doctor` in package version, Python implementation/version, OS và machine. `doctor --json` trả object có `package.name`, `package.version`, `python.implementation`, `python.version`, `system.os`, `system.machine`; các giá trị này là mô tả môi trường, không phải capability, security hay connectivity check.
2. Input không hợp lệ, subcommand thiếu hoặc option không biết phải trả non-zero và thông báo usage; test hiện tại quan sát exit 2 cho ba trường hợp. Không nêu guarantee về mọi lỗi ngoài các trường hợp được kiểm.
3. Không gửi market data, gọi broker/AI hay thực hiện giao dịch. Code doctor không có đường network/provider được xây dựng; **chưa có network-denial test** chứng minh mọi đường ngoài ý muốn. Một canary environment không hiện ra stdout/stderr trong test riêng, không chứng minh toàn bộ thông tin nhạy cảm được redacted.
4. Cả executable của wheel và `python -m` cần được kiểm tra ở môi trường sạch, ngoài source tree; không dùng editable source làm bằng chứng installed artifact. `verify.sh` hiện chạy console `doctor --json`, module `--version` và `doctor --json` từ clean wheel, so version với metadata và hai JSON với nhau. Không suy các smoke check này bao phủ mọi lệnh hay môi trường.

### Acceptance commands và negative controls

Các lệnh sau phải chạy ở root workspace trên môi trường đã công bố; `TMPDIR` hoặc `RUNNER_TEMP` phải trỏ tới thư mục scratch hiện hữu ngoài source tree. `verify.sh` giữ thư mục build để review, không tự xóa.

| Mục | Lệnh/ca cần chạy | Oracle; trạng thái hiện tại |
|---|---|---|
| Lock | `uv lock --check` | Exit 0, không cập nhật lock; đã chạy local, không chứng minh reproducible build bytes hay license. |
| Test discovery | `uv run --locked --no-sync pytest --collect-only -q` | Lần `VIETQUANT_VERIFY_RL=1 ./verify.sh` gần nhất thu thập 488 test trên môi trường local; con số là snapshot, không hardcode là bất biến. |
| Gate local | `./verify.sh` | Exit 0, test khác 0, không bỏ qua failure; log Ruff, pytest, archive và CLI clean-install. Xem [STATUS](STATUS.md) cho lần đo gần nhất; không suy remote CI. |
| CLI malformed | `uv run --locked --no-sync pytest tests/test_cli.py` | Doctor/version success; missing/invalid subcommand hoặc option exit 2; canary environment không xuất hiện trong stdout/stderr theo test. |
| Archive controls | `uv run --locked --no-sync pytest tests/test_artifacts.py` | 70 ca trong full suite pass: canonical wheel/sdist, thiếu module hoặc file ví dụ, aliases `//`/`.` với add/replace, duplicate nguyên văn, file ngoài allowlist, symlink sdist, traversal, NUL wheel và local/central name mismatch; đây là path checks, không quét nội dung hay chứng minh archive không có secrets. |
| Scratch preflight | `uv run --locked --no-sync pytest tests/test_verify_preflight.py` | Root, subdir, symlink vào source, missing/unset bị từ chối trước `uv`; path external cho phép tới `uv` và truyền đúng failure. Không claim ngăn mọi symlink race hay mount alias. |
| Runner failure | Chạy `tests/test_verify_execution_guard.py` trên các bản sao runner local với fixture test pass, mixed, fail, empty, skip-only, xfail-only, xpass-only, collect-only, subtest và `--runxfail`; một control gọi guard qua CLI. | 17/17 test đạt với cache offline; [review lại độc lập](reviews/2026-11-17-m01-execution-guard-review.md) trên pytest 9.2.0, không chứng minh mọi suite bắt buộc hay pytest 8 đã chạy. |
| Offline install | Build và kiểm wheel, sau đó cài wheel `--no-index --no-deps` vào venv mới; chạy executable từ scratch. | `verify.sh` thực hiện đường này. Test sdist riêng chỉ được gọi offline nếu build backend cũng có sẵn trong môi trường; cần phân biệt cache và máy không cache. |
| Remote CI | Chỉ sau chỉ đạo owner, review và khôi phục Actions + workflow rồi quan sát run cụ thể. | **MỞ / tạm dừng theo owner**. Workflow YAML hay local pass không thay thế run thực. |

Phép thử nào có side effect bên ngoài workspace phải dùng input tổng hợp và scratch riêng; ghi command/cwd/exit, môi trường và artifact. Bất kỳ test bị skip/xfail hoặc không collect phải được ghi lại; không nới gate để tạo pass.

## 4. Build và artifact boundary

`tools/check_artifacts.py` hiện yêu cầu chính xác một wheel và một sdist, từ chối duplicate paths; wheel chỉ cho phép các file package + dist-info được liệt kê, sdist yêu cầu một root VietQuant và chỉ regular files trong tập dự kiến. Các kiểm tra này là **allowlist đường dẫn**, không xác minh chữ ký, byte reproducibility, nội dung không chứa bí mật, an toàn của dependency hay quyền phát hành. Thay source tree hợp lệ cần cập nhật allowlist có chủ đích cùng test chèn/thiếu file.

`tests/test_verify_preflight.py` và `tests/test_verify_execution_guard.py` không nằm trong sdist vì `verify.sh` không được đóng gói; đó là lựa chọn hiện tại, không phải bằng chứng test runner chạy từ sdist. Xem `pyproject.toml` và test thực để review các mặt trái trước release. Đã sửa lỗi sdist nhận tên alias chứa `//` hoặc `.` và kiểm thử cả wheel/sdist; không suy đây là bảo đảm extract an toàn trên mọi nền tảng hay kiểm tra mọi loại metadata.

## 5. Security, failure và rollback

| Rủi ro/điều kiện | Hành vi hiện tại hoặc contract đề xuất | Bằng chứng còn thiếu |
|---|---|---|
| Scratch trỏ vào source tree | Từ chối trước `uv` trên các path và symlink mà test bao phủ. | Mount alias, race, filesystem hostile và các OS khác chưa kiểm; không gọi sandbox. |
| Secrets hoặc dữ liệu hạn chế trong artifact/log | Chưa có cơ chế scan toàn diện; ignore rules và path allowlist không bảo đảm nội dung sạch. | Policy secret scan, positive control, scope file/bytes và cách báo không lộ giá trị; review trước release. |
| Dependency advisory/license | Audit đã chạy chỉ là snapshot scope Linux. | Quét các environment phát hành, policy pin/hash và review license của package/dependencies. License do owner quyết định. |
| Build/install thất bại | `set -euo pipefail` dừng script; fail phải thấy exit khác 0. | Test fail và zero-test đã thử trên bản runner hiện tại; failure ở từng bước build/install vẫn cần spy/test hợp lệ. |
| Tạm dừng hoặc rollback | Giữ file workflow ngoài `.github/workflows`, Actions repository đang bị tắt; không tự bật. Giữ scratch có đường dẫn in ra, không xóa rộng hay ghi đè dữ liệu. | Khi được phép khôi phục, review lại config, quyền, CI run và artifact; không coi có file là rollback đã kiểm. |

Không mô tả `doctor` hoặc dependency scan như security audit. Không gắn license vào code hoặc public release trước quyết định riêng của owner.

## 6. Các phần chưa hoàn tất và điều kiện review

- Đặc tả này và [plan M01](PLAN_M01_FOUNDATION.md) cần reviewer đối chiếu từng contract với code/test và từng work package; reviewer độc lập, kết quả và phạm vi còn chưa có. Review không tự là owner approval.
- Trước khi đóng M00/M01, ghi decision record cho **đúng phiên bản/digest** của spec/plan và scope được owner duyệt; không suy approval từ việc được yêu cầu bắt đầu.
- Sau review, phân rã phần còn thiếu thành task cụ thể: secret scan và positive control; license/security/dependency policy; CI remote khi và chỉ khi owner yêu cầu khôi phục. Installed-wheel `python -m` đã được đưa vào gate local; negative/zero trên bản sao runner hiện tại đã chạy, nhưng không thay thế các gate khác.
- Kiến trúc/dữ liệu/simulation/AI vẫn cần nghiên cứu, đối chứng và đặc tả riêng. Các lát cắt M02–M10 đã bắt đầu, M11–M12 chưa triển khai. Chưa có nguồn dữ liệu được chọn/qualified hoặc quyền distribution xác nhận.
- Cần độc lập kiểm tra những thay đổi sau review trên bytes cuối; mọi sửa đổi làm cũ kết quả review/hash tương ứng. Không đánh dấu một milestone `done` khi bất kỳ gate bắt buộc còn mở.
