# Review độc lập M02 — capability và wheel checker

> Review read-only `deleg_baaf8669` trên phiên bản **trước sửa**; không phải phê duyệt M02, release, data rights, live execution hay review lại bytes sau sửa. Parent tái hiện các finding trên source hiện tại, sửa và chạy test như dưới đây.

## Finding và kết quả xử lý

| ID | Quan sát trên phiên bản reviewer | Xử lý và bằng chứng local | Giới hạn |
|---|---|---|---|
| P2 — mapping tạo default | `assess_capabilities` duyệt `declared.items()` nhưng sau đó gọi `declared.get(name, missing)`; custom `Mapping` ủy quyền `defaultdict.__getitem__` tự thêm tên thiếu và trả `supported`. Điều này vi phạm contract missing → `unknown` và có thể thay đổi input. | Parent thêm test thực với mapping tự tạo default và một mapping trả giá trị khác ở lần đọc thứ hai; cả hai **fail trước sửa**, sau sửa pass. Hàm dùng bản sao nội bộ của items đã validate thay vì lookup lại mapping gốc. Consumer từ wheel cài sạch xác nhận input không đổi với fixture defaulting đã thử. | Code của mapping do caller tự cung cấp vẫn có thể side effect khi chính nó được iterate/read; đây không phải sandbox hay quyền dữ liệu. Không nói đã kiểm mọi implementation `Mapping`. |
| P3 — tên wheel có NUL / header không khớp | `ZipFile.namelist()` dùng tên đã cắt tại NUL; checker nhận wheel có tên central/local `vietquant/cli.py\x00BAD` như path cho phép. Reviewer xác nhận `uv pip install` từ chối wheel lỗi, nên không có bằng chứng runner thực báo pass cho mẫu đó. | Parent tạo bốn biến thể raw ZIP header: NUL ở cả hai, chỉ central, chỉ local, và local/central khác nhau. Cả bốn **fail trước sửa**, sau sửa bị checker từ chối. Checker đối chiếu `orig_filename`/`filename` và mở từng member để `zipfile` so tên local/central, không extract hoặc đọc body. Wheel canonical synthetic được nhận; wheel thực có NUL của reviewer bị từ chối. | Kiểm path/header này không chứng minh nội dung, chữ ký, an toàn extraction, mọi biến thể archive hay release readiness. |

## Định danh và verification

- Review cũ: capability SHA-256 `46963b6a118e81230281313e531591e039812bbfdadd8f845effac86ee753dd3`, checker `0177ee17a39d4130b8ca99181910696091070da80ce87e7ced7560f13a9363bb`. Parent kiểm tra hai hash cùng các file test/runner tương ứng trước khi tái hiện; chúng khớp snapshot reviewer.
- Bản đã sửa: capability SHA-256 `996db010e4372884eed9ea65a6e93381bcb522cbae981dea210603c1c52fc0c2`, checker `272b5fb52acfdd2c75946f30cb2c7b61e33561b968f0a1316793120c158682a1`. Không suy review cũ áp dụng cho hai hash mới.
- RED: selector sáu case mới trả **6 failed**, exit 1. GREEN: cùng selector **6 passed**, exit 0; bộ capability **39 passed**, archive **27 passed**.
- Ba mutant trong bản sao scratch bị test từ chối: lookup mapping gốc; bỏ kiểm central name; bỏ mở local header. Baseline selector **6 passed**, các mutant lần lượt **2 / 1 / 2 failed**. Đây là mutation hạn chế, không chứng minh toàn bộ contract.
- `env -u PYTEST_ADDOPTS -u PYTHONOPTIMIZE RUNNER_TEMP=<scratch> UV_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 ./verify.sh`: **104 collected/104 passed**, Ruff, wheel/sdist và clean-install/CLI/capability smoke pass trên Linux, Python 3.11.14, pytest 9.2.0. Không phải CI remote hay test mọi platform.
- Test public API từ wheel đã cài, chạy ngoài source: custom defaulting mapping giữ input, capability thiếu `unknown`, capability hiện có `supported`. Ví dụ này là synthetic, không dùng dữ liệu market.

## Còn mở

- Review đầu đã hoàn tất với hai finding; **chưa có independent re-review** của bản sửa. Không dùng review cũ để khẳng định không còn defect.
- Reviewer cũng tái hiện pytest selection lọc bỏ cả file test capability trong khi `verify.sh` vẫn pass nhờ test khác: đây là giới hạn đã biết của guard, chưa được khắc phục và không phải kiểm chứng toàn bộ test tier.
- M02-T02 mới là declaration assessment, không chứng minh capability thực, version/scope, nguồn/dataset hay authorization. S02 và M00/M01/M02 vẫn mở; CI GitHub vẫn tạm dừng theo yêu cầu owner.
