# M10-T01 — Phân biệt lỗi serialize result và lỗi request

## Bối cảnh

Review session đến muộn trên `src/vq_tool_session.py` SHA-256 `812ca68c377f8c4a5f83abe1b654d8c4778d7601f70e2bb710c7f87471211587`, không phải source hiện tại. Finding UTF-8 framing đã được xử lý ở các lát cắt sau; các giới hạn resource, quyền và dữ liệu không tin cậy vẫn áp dụng. Reproducer trên source hiện tại cho thấy dispatcher trả object không serialize hoặc NaN đều bị session phân loại `invalid_or_unsupported_request`, dù dispatch đã trả kết quả.

## Contract lát cắt

- Lỗi request/dispatcher vốn được phân loại là `invalid_or_unsupported_request`, kể cả `_UnsupportedResearchOptions` đặc thù, giữ hành vi hiện có.
- Khi dispatcher đã trả result nhưng session không thể serialize response JSON (object không hỗ trợ, NaN/Infinity, cấu trúc vòng hoặc recursion), trả `operation_failed` cố định, không chứa input/result/exception. Attempt đã bị tiêu thụ và session có thể xử lý frame tiếp theo nếu còn budget.
- Không thay đổi method `tool` một request, parser, quyền, timeout, transport hoặc ý nghĩa `response_too_large`. Việc phân loại không chứng minh một operation đã hay chưa có side effect; không tự retry hay hứa rollback/delivery.
- Kiểm tra bằng test injection tại điểm dispatcher, control request từ chối thật, success tiếp theo và JSONL library; wheel smoke, runner negative control, predecessor selected compatibility và `./verify.sh`. Dữ liệu đều synthetic; không có provider/network.
- Đồng bộ README, roadmap, `docs/STATUS.md`, `docs/STATUS.json` và hashes sau khi kiểm; giữ M10/S10 mở. Không bật CI, live execution, release, Git init, commit hoặc push.

## Phân xử review đến muộn

- **UTF-8 framing:** finding trên bytes `812ca68...` được xử lý ở tranche trước; bytes mới khác hash. Selector framing/I/O hiện tại **6 passed, 33 deselected** và toàn bộ session trước sửa lần này **39 passed**. Đây không phải independent re-review bytes mới.
- **Phân loại serialization:** tái hiện object/NaN bị gọi nhầm `invalid_or_unsupported_request`. Hai test mới trước sửa **2 failed, 39 deselected**, ba control cũ **3 passed**; sau sửa session và preflight **58 passed**. Session phân loại lỗi serialize result là `operation_failed`; request sai vẫn giữ mã cũ, attempt đã dùng và call tiếp có thể thành công. Đây là thay đổi mã lỗi có chủ đích, không chứng minh operation không có side effect.
- **Resource/permissions/data:** response cap thực hiện sau computation và serialization, không là memory/CPU/time cap. Allowlist/budget chỉ ràng buộc session, không auth/sandbox/egress hay data rights; successful result có thể chứa dữ liệu không tin cậy và nhạy cảm. Giới hạn đã ghi ở README/plan session, các security gate thực vẫn mở.
- **Budget/correlation:** session dừng khi hết attempt và có thể đọc trước các frame sau; protocol hiện không có request ID hay bảo đảm delivery/retry. Không tuyên bố multiplexing hoặc exactly-once; xem `README.md` và plan I/O.

## Verification local

- `env -u PYTEST_ADDOPTS -u PYTHONOPTIMIZE UV_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 uv run --locked --no-sync pytest -o addopts='' -p no:cacheprovider -q tests/test_tool_session.py tests/test_verify_preflight.py`: **58 passed**.
- `VIETQUANT_VERIFY_RL=1 ./verify.sh` offline exit **0**, thu thập **476**, **476 passed in 81.38s**, không skip; Ruff, wheel/sdist **30/71**, clean-wheel session và RL smoke pass. Log `/home/harry-riddle/.hermes/cache/scratch/vq-session-serialization.bWIbv7BG/verify.log`.
- Một mutant trên bản sao runner bị clean-wheel smoke chặn sau một positive test; **9** ca legacy session/tool giữa hai wheel khớp exit/stdout/stderr. Sdist được cài riêng offline từ cache, kiểm lỗi serialize bằng injection và CLI console/module với valid frame + invalid UTF-8. Wheel 2 module và sdist 3 file chọn lọc khớp source.
- Không có independent review trên bytes sau sửa; M10-T01/M10/S10, quyền dữ liệu, auth, timeout, egress và AI evaluation vẫn mở.
