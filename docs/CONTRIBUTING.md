# Hướng dẫn đóng góp

> Các lát cắt M00–M10 đang tiến hành; có CLI local thử nghiệm cho research và simulation với dữ liệu/giả định của caller. Chưa có provider/feed thực, live execution, Gymnasium adapter hay AI provider; chưa chọn license phần mềm, chưa phát hành hoặc nhận định quyền sử dụng lại.

## Cài và kiểm tra cục bộ

Đã chạy trên Linux, Python 3.11.14 và `uv` 0.9.26. `.python-version` chọn Python 3.11; các phiên bản/hệ điều hành khác chưa được kiểm thử trong tranche này.

```bash
uv sync --locked --group dev
uv run --locked --no-sync vietquant doctor --json
./verify.sh
```

`verify.sh` chạy sync từ lock, Ruff lint/format check, pytest, build wheel + sdist và cài wheel trong virtual environment riêng. Nó chạy doctor, consumer capability/identity/revision, `asof`, snapshot/research, folds, simulation, stream/episode và local tool từ wheel cài sạch, cùng external adapter. Script cần `uv`, Python và thư mục scratch hiện hữu qua `TMPDIR` hoặc `RUNNER_TEMP`; scratch phải ở ngoài source tree (kể cả khi trỏ qua symlink), được kiểm tra trước khi gọi `uv`. Script in đường dẫn scratch và không tự xóa để có thể xem evidence. Chỉ xóa đúng thư mục scratch của lần chạy khi đã xác định không còn cần. Dung lượng lưu trữ phụ thuộc số lần chạy; môi trường CI ephemeral tự quản lý thư mục runner. Kiểm tra đường dẫn tránh đặt output nhầm chỗ, không phải sandbox chống filesystem race hoặc code không tin cậy.

Runner dùng `tools/pytest_execution_guard.py` và từ chối kết quả pytest exit 0 nếu không có ít nhất một test thường hoàn tất pass cả setup/call/teardown. Guard từ chối `--runxfail`, kể cả khi option đến từ pytest config hoặc môi trường; chỉ đếm report đúng kiểu `pytest.TestReport` nên subclass report của plugin không được tính, có thể gây từ chối bảo thủ. Skip/xfail/xpass vẫn được báo theo pytest; một test pass không chứng minh mọi test hoặc từng nhóm bắt buộc đã chạy, nhất là khi có pytest options lọc. Kiểm tra test selection và skips khi đánh giá gate; guard không phải sandbox.

GitHub CI/CD **đang tạm dừng theo yêu cầu owner**: Actions cấp repository đã được tắt; cấu hình workflow vẫn ở `.github/workflows-disabled/ci.yml`, ngoài thư mục GitHub nhận diện. Không tự khôi phục hai phần này khi chưa có chỉ đạo mới. Nếu owner yêu cầu bật lại, review quyền Actions (trước khi tắt `allowed_actions: all`), xem lại workflow/actions, khôi phục cấu hình phù hợp và chỉ coi remote CI đạt sau khi quan sát run thực tế. `./verify.sh` vẫn chạy local; không gọi kết quả local là remote CI. `uv.lock` khóa dependency của môi trường phát triển và build đang dùng; không tự coi lock là vulnerability/secret/license scan hay chứng nhận release.

## Trước khi đóng góp

1. Đọc [trạng thái](STATUS.md), [sản phẩm](PRODUCT.md), [yêu cầu](REQUIREMENTS.md), [chương trình milestone](MILESTONE_PROGRAM.md) và [quyết định mở](OPEN_DECISIONS.md).
2. Xác định thay đổi là tài liệu, proposal hay implementation; không mô tả kế hoạch như tính năng đã tồn tại.
3. Với dữ liệu: xác nhận quyền truy cập, lưu, biến đổi, đính kèm, gửi cho AI hoặc phân phối trước từng thao tác. Không đưa dữ liệu hạn chế hay secret vào repo, issue, test, log hoặc build.
4. Với research/backtest: ghi nguồn, thời điểm khả dụng, universe, corporate actions, chi phí, giả định, cách đánh giá và giới hạn.
5. Mỗi tranche cập nhật `STATUS.md`, `STATUS.json` và roadmap với lệnh/kết quả thực tế; không tự khởi tạo Git, commit, push hay phát hành chỉ vì có workflow.

## Nguyên tắc

- Viết tiếng Việt làm ngôn ngữ chính; giữ thuật ngữ kỹ thuật English khi rõ nghĩa hơn.
- Phân biệt `đề xuất`, `giả định`, `chưa xác minh` và `đã quan sát`; không tạo nguồn, người dùng, số liệu, benchmark hay kết quả tưởng tượng.
- Không thêm lời khuyên đầu tư, live-order execution hay hứa hẹn lợi nhuận/alpha.
- Không dùng in-process plugin như bằng chứng sandbox; không coi dữ liệu được phép đọc là được phép gửi cho AI hay tái phân phối.
- Khi thay đổi decision, ghi trạng thái, rationale, hệ quả, người duyệt và điều kiện xem xét lại.
- M01 còn thiếu lựa chọn license, secret/dependency vulnerability/license checks toàn diện và remote CI; xem [STATUS](STATUS.md). Chạy một CLI smoke test không hoàn tất toàn milestone.
