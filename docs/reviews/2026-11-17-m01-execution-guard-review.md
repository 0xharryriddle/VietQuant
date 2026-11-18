# Review M01 — pytest execution guard sau remediation

> **Phạm vi hẹp / không phải phê duyệt milestone.** Review read-only sau khi sửa hai false-green được phát hiện trước đó. Không đánh giá toàn bộ spec/plan M01, security, release, mọi plugin hay mọi phiên bản pytest. Kết quả không cấp quyền bật GitHub Actions hoặc triển khai M02–M12.

## Đối tượng và định danh bytes

Các SHA-256 do reviewer ghi khi review; parent tính lại trên workspace trước khi tích hợp kết quả và đều khớp. Workspace không có Git metadata, nên đây là định danh file, không phải commit.

| File | SHA-256 |
|---|---|
| `tools/pytest_execution_guard.py` | `5d7de1e90c0f1f5368900b0ce0b753037c4a3704d75ea9d800aae2cd5f7bfef2` |
| `tests/test_verify_execution_guard.py` | `6885bbb19ba494af1ff72216147f36688e6399b7322df420df7d40d941c58912` |
| `verify.sh` | `6a09fa43c223f3344492216badbc2a6cacdd0201a79e615f28d3ae54db905138` |
| `pyproject.toml` | `0374146ef48f6e53063ffa807be64bcf852ca2407b8d0f2b829bff0713db068e` |

## Kết quả

- Reviewer độc lập không tái hiện hai lỗi cũ trên Python 3.11.14/pytest 9.2.0: subtest pass trong teardown không biến call skip/xfail thành một test pass; `--runxfail` qua environment, config và CLI bị từ chối. Không phát hiện thêm lỗi cụ thể trong phạm vi review.
- Reviewer chạy 17/17 test tại `tests/test_verify_execution_guard.py` với offline cache và pytest cache tắt; thêm probe độc lập 9/9 trường hợp cho exit/message mong đợi. Probe này gọi **guard trực tiếp**, không thay thế smoke qua `verify.sh`. Transcript: `/home/harry-riddle/.hermes/cache/delegation/live/deleg_7f61aaf5/task-0.log`; probe scratch: `/home/harry-riddle/.hermes/cache/scratch/guard-review-suite.k6xAxi5E/probe.py` (scratch có thể hết hạn).
- Parent đọc lại test/guard, đối chiếu hash và chạy lại `PYTHONDONTWRITEBYTECODE=1 UV_OFFLINE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 uv run --locked --no-sync pytest -p no:cacheprovider -q tests/test_verify_execution_guard.py`: **17 passed**, exit 0. Không chạy lại script probe của reviewer vì nó tạo directory cố định không idempotent; kết quả 9/9 là quan sát của reviewer trong transcript, không phải lần chạy mới của parent.
- Gate toàn bộ gần nhất trước khi ghi review: `UV_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 ./verify.sh`, **60 collected/60 passed**, Ruff, wheel/sdist build và wheel clean-install pass. Gate này không thử tất cả plugin, OS, hay Python versions.

## Giới hạn và việc còn mở

1. Guard đếm report có kiểu chính xác `pytest.TestReport`; report subclass do plugin phát có thể không được tính. Đây là chọn lựa fail-closed, chưa chứng minh tương thích plugin khác.
2. Một test pass không chứng minh mọi test tier bắt buộc đã chạy: `PYTEST_ADDOPTS` vẫn có thể lọc selection. Guard không là sandbox chống pytest config/plugin/test độc hại.
3. Chưa kiểm pytest 8 hoặc các phiên bản/hệ điều hành khác. Bộ test subtest dùng `subtests` fixture của môi trường pytest 9.2.0; đây không phải bằng chứng tương thích cho dải dependency khai báo rộng hơn.
4. Review không xác nhận đầy đủ test tiers, security/secret/license checks, remote CI hay M01 hoàn tất. M00/M01 vẫn `in_progress`.
