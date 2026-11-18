# M02 — Lát cắt đầu tiên: capability assessment

> **Đang triển khai; API thử nghiệm, chưa ổn định.** Ngày 2026-11-17 owner yêu cầu “I want to start the implementation phases now to catch up with progress plan”. Ghi đây là chỉ đạo trực tiếp bắt đầu implementation theo roadmap và cho phép bắt đầu lát cắt M02 song song M00/M01 còn mở; không phải phê duyệt nguyên văn tài liệu, hoàn tất M00/M01, mở quyền dữ liệu, live trading hay release. Gate review/approval cho thiết kế M02 tổng thể vẫn mở; xem [chương trình milestone](MILESTONE_PROGRAM.md) và [trạng thái](STATUS.md).

## Mục tiêu và ranh giới

Triển khai phần nhỏ của M02-T02: một consumer Python so sánh các tên capability **được yêu cầu** với declaration do caller cung cấp, nhận từng trạng thái và kết quả tổng hợp. Lõi độc lập với market, dataset và instrument; có thể dùng cho cả chuỗi vĩ mô không instrument lẫn dataset giá trong fixtures tổng hợp. Không có registry, loading plugin, provider, network, storage, permission engine, AI, trading, simulator hay dataset thật. Các tên trong ví dụ chỉ là nhãn fixture, không tuyên bố capability sản phẩm.

Capability là **declaration**, không phải bằng chứng rằng capability thực sự hoạt động, không xác định ngữ nghĩa/version/độ bao phủ source và không thay thế authorization. Code không thực thi operation hay cấp quyền. M03/M10/M11 vẫn cần kiểm tra quyền độc lập tại boundary effectful khi chúng được xây dựng.

## Contract thử nghiệm

- `CapabilityStatus`: ba enum values `supported`, `unsupported`, `unknown`.
- `Capability(status, reason)`: declaration bất biến; status phải là enum, `reason` là string; `unsupported` và `unknown` cần lý do không rỗng. Không tự chuyển string thành enum, không tự suy quyền.
- `assess_capabilities(required, declared)`: `required` là iterable không rỗng gồm tên string không rỗng, không whitespace ở đầu/cuối, không trùng; string đơn không phải iterable tên hợp lệ. `declared` là mapping tên hợp lệ → `Capability`; fail rõ trên invalid input, không tự sửa mapping hoặc chuẩn hóa tên. Tên so sánh chính xác và phân biệt hoa/thường. Code `Mapping` do caller cung cấp vẫn có thể tự thực hiện side effect khi bị iterate/read; đây không phải sandbox.
- Kết quả immutable chứa tuple các finding theo thứ tự yêu cầu; mỗi finding mang tên, trạng thái và lý do. Tên thiếu trong declaration được trả `unknown` với lý do `not declared`, không xem là supported. Declaration không được yêu cầu không biến thành kết quả.
- Kết quả tổng hợp: nếu có ít nhất một `unsupported` thì `unsupported`; nếu không có `unsupported` nhưng có `unknown` thì `unknown`; chỉ `supported` khi **tất cả** capability được yêu cầu là `supported`. Input rỗng bị từ chối, tránh success rỗng.
- Tương thích, format wire, schema/version, inventory data/market và trust của declaration chưa được quyết định; API chưa là public stable contract hay security boundary.

## Files và thứ tự

1. Thêm `tests/test_capabilities.py` cho success và negative: missing, explicit unknown, unsupported, mixed precedence, duplicate, empty, invalid type/name, immutable output và không mutation input; hai fixtures macro/price chỉ giả lập.
2. Source capability hiện nằm trong `src/vq_core.py` theo layout flat `src/`; facade `vietquant` re-export các tên cũ, không thêm dependency. `src/vietquant/capabilities.py` là path lịch sử, không còn là API hiện tại.
3. Cập nhật `tools/check_artifacts.py` và `tests/test_artifacts.py` cho file code/test mới, giữ allowlist chính xác; bổ sung smoke qua `verify.sh` cho consumer của wheel cài sạch. Các test runner bản sao cần copy đúng module mới.
4. Kiểm targeted, Ruff và `UV_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 ./verify.sh`; chạy consumer từ wheel ngoài source tree. Cập nhật README, roadmap, status và limitations theo output thật.

## Verification và rollback

- Test hành vi observable, kể cả các negative/positive controls; giữ pytest discovery khác 0. Kiểm tra wheel và sdist thật, không chỉ synthetic archive.
- `./verify.sh` vẫn chạy local; không bật GitHub Actions. CI remote, review/approval M02 tổng thể, license và security gates vẫn mở.
- Không có Git trong workspace. Rollback chỉ bằng review và sửa/xóa **đúng các file/hunk của lát cắt**, sau khi xác định ownership; không xóa scratch hoặc thay đổi không liên quan. Nếu failure, báo nguyên nhân/kết quả thay vì nới allowlist hay dựng output pass.

### Kết quả local trước review độc lập

- `tests/test_capabilities.py`: **37/37** pass; `tests/test_capabilities.py tests/test_artifacts.py tests/test_verify_preflight.py`: **74/74** pass. `./verify.sh` exit 0: **98/98** test, Ruff, wheel/sdist (8/13 paths), wheel cài sạch và external consumer pass. Chỉ là Linux/Python 3.11.14/pytest 9.2.0 với cache offline.
- Bốn mutation trong bản sao scratch bị test từ chối: missing → supported, unsupported → supported, unknown → supported, bỏ cả hai duplicate guards. Khi chỉ bỏ guard duplicate đầu, test vẫn pass vì guard tại assessment object tiếp tục chặn; không coi đó là mutation kill độc lập.
- Kết quả review sau đó: [hai finding](reviews/2026-11-17-m02-first-slice-review.md) về defaulting mapping và NUL wheel đã tái hiện, sửa local; sáu regression **6 fail trước / 6 pass sau**, 3/3 mutation tests bị chặn. Full `./verify.sh` **104/104**, wheel clean-install và consumer pass. Chưa có independent re-review của bản sửa; không suy test pass thành stable API, rights check hoặc M02 hoàn tất.
