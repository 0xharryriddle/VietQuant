# M01 — Kế hoạch nền tảng triển khai ban đầu

> **Quyền thực thi:** ngày 2026-11-16 chủ dự án trực tiếp yêu cầu “Bắt đầu M00 và M01”. Đây là quyền bắt đầu M01 song song với M00, không phải phê duyệt nguyên văn spec/plan, đóng M00 hay duyệt release. Ngày 2026-11-17 owner yêu cầu bắt đầu implementation theo roadmap; lát cắt M02-T02 đã bắt đầu riêng, xem [plan M02](PLAN_M02_FIRST_SLICE.md). Kế hoạch M01 vẫn tạm thời và chưa đóng các gate còn lại.

> [Đặc tả M01](SPEC_M01_FOUNDATION.md) là dự thảo bổ sung, cần review và phê duyệt riêng theo gate; không biến plan này thành đã được duyệt.

## Kết quả, ranh giới và lý do

Xây một nền tảng Python nhỏ, chạy cục bộ: package installable, test runner, một lệnh kiểm tra thông tin môi trường, build wheel/source distribution, kiểm tra install wheel trong venv sạch, và workflow CI gọi cùng `verify.sh`. M00 vẫn phải khảo sát kiến trúc rộng và stack; Python ở đây là **lựa chọn ban đầu cho nền tảng developer**, không có nghĩa toàn bộ core/engine bắt buộc là Python. Hai framework Qlib/Zipline đã đọc là các tham khảo Python, không phải bằng chứng Python tối ưu hay lý do chọn engine.

Không kết nối dữ liệu, gửi dữ liệu ra provider/AI, triển khai strategy, simulation, RL, live execution hoặc tự cấp license. Không `git init`, commit, push hay xuất bản package. Chưa chọn license nên chưa phát hành mã nguồn mở; workflow CI chỉ là cấu hình cho đến khi được chạy trên remote.

## Phân rã tranche M01

| Work package | Việc thực hiện tranche này | Kết quả/giới hạn cần quan sát |
|---|---|---|
| M01-T01 | `pyproject.toml`, lock của `uv`, `src/vietquant.py`; build wheel và sdist vào scratch. | Wheel đã clean-install không dùng index; sdist đã cài riêng offline với backend lấy từ cache. Xem giới hạn môi trường tại `STATUS.md`. |
| M01-T02 | `AGENTS.md`, một dòng `CLAUDE.md`, `verify.sh`, `.github/workflows-disabled/ci.yml`, `.gitignore`. | GitHub Actions cấp repository đã tắt theo owner; cấu hình giữ nguyên để khôi phục khi được yêu cầu. Scratch trong source tree bị từ chối; gate remote CI vẫn mở. |
| M01-T03 | Pytest và ruff; tests chạy public CLI và package. | Runner có test thực; separately test empty discovery exit 5 và deliberately failing test exit khác 0 trong scratch. |
| M01-T04 | Chưa chọn OSS license; `.gitignore` hạn chế secrets/build state; audit dependency theo môi trường Linux hiện tại. | Một audit dependency theo danh sách pinned Linux không phát hiện advisory, với positive control; không thay thế secret scan, license review hay audit nền tảng khác. |
| M01-T05 | README và contribution hướng dẫn đúng lệnh đã chạy; fingerprint và install thử bằng wheel trong môi trường độc lập. | Nêu toolchain thực, các giới hạn và cách khôi phục khi cần; không mặc định có Git. |

## File và verification dự kiến

Các file foundation gồm `pyproject.toml`, `uv.lock`, `.python-version`, `src/vietquant.py`, `tests/`, `tools/`, `verify.sh`, `AGENTS.md`, `CLAUDE.md`, `.gitignore`, `README.md`; cấu hình workflow hiện được giữ tại `.github/workflows-disabled/ci.yml`. Layout package cũ đã được đổi theo chỉ đạo owner; cập nhật `docs/STATUS.md`, `docs/STATUS.json`, `docs/MILESTONE_PROGRAM.md`, `docs/CONTRIBUTING.md`, `docs/OWNER_INTENT.md` và index.

### Lát cắt M01: kiểm tra module từ clean wheel

- **Mục tiêu:** đưa smoke `python -m vietquant --version` và `doctor --json` từ venv cài wheel vào `verify.sh`; đối chiếu version với metadata distribution và JSON với console script trong cùng venv.
- **Modify:** `verify.sh` và `tests/test_verify_preflight.py`. Tests điều khiển runner thật với `uv`/venv giả để ép lỗi và output không khớp; đây không phải bằng chứng clean install. `./verify.sh` chạy wheel thật để kiểm tra integration.
- **Verification:** chạy các test mới RED trước khi sửa runner, sau đó GREEN; thử lỗi và sai output ở từng module command; chạy Ruff và `./verify.sh` thật, ghi số test từ output.
- **Giới hạn:** không mở thêm subsystem, không bật remote CI, không nhận smoke làm security audit. Nếu thay đổi không đạt, giữ failure hiển thị và sửa hoặc rollback đúng hai file thay đổi; không nới acceptance cho xanh.
- **Kết quả local lịch sử trước lát cắt guard:** `./verify.sh` chạy 23/23 test và so console/module từ wheel cài trong venv sạch; năm tình huống lỗi/sai output được ép qua fake tool trong test. Phiên bản runner khi đó trên ba bản sao: bình thường 23 pass/exit 0, test cố tình fail exit 1, zero-test exit 5. Fake tool chỉ kiểm đường điều khiển/failure, không phải clean-install thật; wheel thật được chạy riêng trong cùng `verify.sh`.

### Lát cắt M01 đang thực hiện: ngăn gate chỉ skip/xfail

- **Phát hiện:** pytest mặc định trả exit 0 khi mọi test bị skip, xfail hoặc xpass; đã tái hiện cả ba qua `verify.sh` trên bản sao offline, runner vẫn in pass. Zero-discovery exit 5 không ngăn các trường hợp này.
- **Contract cục bộ:** runner chỉ in pass khi ít nhất một test **thực sự pass** qua cả setup/call/teardown, không là xfail/xpass; skip/xfail trong suite hỗn hợp phải hiển thị, không tự đóng mọi coverage gate. Collection-only phải fail. Giữ exit pytest khác 0 nguyên vẹn; không biến skipped thành passed.
- **Modify:** `verify.sh`, `tools/check_artifacts.py`, `pyproject.toml`; thêm `tools/pytest_execution_guard.py` và `tests/test_verify_execution_guard.py`. Tích hợp guard vào runner, không bật CI remote hay chọn policy release.
- **Verification:** chạy RED/GREEN trên runner thật trong bản sao scratch, gồm pass, skip-only, xfail-only, xpass-only, mixed, failure, empty và collect-only; sau đó `./verify.sh` trên source, lint, build/clean wheel và kiểm cấu trúc. Các bản sao dùng fixture tổng hợp/cache; không chứng minh mọi đường test quan trọng đã chạy.
- **Kết quả local lịch sử trước remediation:** 8/8 control trên bản sao runner khi đó đạt; `UV_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 ./verify.sh` exit 0, thu thập và chạy 31/31 test, build wheel + sdist, cài wheel sạch. Sau đó review phát hiện hai false-green; xem kết quả dưới đây.
- **Review độc lập nhận sau đó:** phát hiện report của subtest trong teardown có thể ghi đè call report bị skip/xfail, và `--runxfail` có thể biến `pytest.xfail()` thành no-op. Hai finding cần tái hiện trên phiên bản hiện tại và sửa trước khi tin guard; 51 test pass trước đó không bác bỏ false-green.
- **Remediation:** thêm fixture qua `verify.sh` thực trong bản sao scratch cho subtest thành công ở teardown với call skip/xfail và control call pass; kiểm `--runxfail` qua env, pytest config và CLI guard. Chặn cấu hình làm mất semantics xfail; chỉ đếm report test chính, giữ pytest exit khác 0. Verify RED/GREEN, sau đó `./verify.sh`; không claim sandbox hay đảm bảo mọi test tier được chạy.
- **Kết quả local:** trước sửa, selector 6 ca ghi nhận 5 failure và 1 control pass; sau sửa selector này 6/6 pass, bộ guard mở rộng 17/17 pass. `UV_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 ./verify.sh` exit 0 với 60/60 test, build wheel/sdist và clean-install wheel. [Review lại độc lập phạm vi hẹp](reviews/2026-11-17-m01-execution-guard-review.md) không tái hiện hai lỗi trên pytest 9.2.0; không phải review toàn M01. Guard chỉ chấp nhận report đúng kiểu `pytest.TestReport`; plugin dùng subclass khác có thể bị từ chối dù test thành công.

### Lát cắt M01: archive path alias

- **Phạm vi:** sửa path admission của cả sdist và wheel trong `tools/check_artifacts.py`, kèm regression tests tại `tests/test_artifacts.py`; không thay đổi release policy, không extract archive không tin cậy.
- **Oracle:** tạo các archive tổng hợp đủ thành phần được phép; canonical path hợp lệ được nhận. Thay hoặc thêm tên chứa `//`, `./` ở giữa hoặc đầu để tạo alias cùng normalized path phải bị từ chối; kiểm thêm duplicate nguyên văn, traversal và non-regular sdist. Không suy từ phép kiểm này rằng archive được ký, sạch secret hoặc an toàn toàn diện để extract.
- **Verification:** chạy RED trên checker hiện tại, sau đó GREEN cho test tập trung và `./verify.sh` để kiểm artifact được build thật; cập nhật status và giới hạn theo kết quả thực.
- **Kết quả local:** trước sửa, 8 biến thể sdist alias được chấp nhận sai, 14 ca khác pass; sau sửa, bộ archive đạt 23/23 ca, gồm 16 biến thể alias cho wheel/sdist, hai archive canonical và duplicate nguyên văn của cả hai format. `./verify.sh` exit 0 với 51/51 test, wheel/sdist thật vượt allowlist và wheel được clean-install. Phép kiểm này không xác minh nội dung hay khả năng extract an toàn trên mọi nền tảng.

Cổng thực tế được xác định theo lệnh đã chạy: `uv sync --locked --group dev`, `./verify.sh`, build/install smoke bằng artifact được tạo, cộng runner negative/zero tests trong thư mục scratch. `verify.sh` chạy cục bộ; cấu hình CI đang tạm dừng vẫn tham chiếu lệnh đó. Nếu công cụ hoặc network không khả dụng thì phải báo lỗi, không hạ gate hoặc sử dụng output giả. Nội dung quyền dữ liệu và dữ liệu thật không được đưa vào tests.

## Rollback và rủi ro

Các file tạo mới có thể được review và bỏ riêng theo danh sách trên; không xóa docs cũ hay metadata của người dùng. Khi chưa có Git thì không có rollback bằng commit và mọi file phải được giữ nguyên cho owner review. License, phiên bản Python/stack dài hạn, chữ ký phát hành, dữ liệu, release và remote CI còn mở; M01 chỉ được đóng khi tất cả tiêu chí thực tế và các gate phù hợp được thỏa, không đóng vì smoke test xanh.
