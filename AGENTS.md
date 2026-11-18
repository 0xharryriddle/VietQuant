# VietQuant — quy tắc làm việc

- Đọc `docs/OWNER_INTENT.md`, `docs/MILESTONE_PROGRAM.md`, `docs/STATUS.md` và `docs/STATUS.json` trước khi thay đổi phạm vi hoặc triển khai milestone.
- Tầm nhìn là research kit mở rộng đa market/dataset/workflow cho researcher và builder; một fixture hoặc market đầu tiên không giới hạn sản phẩm.
- Owner yêu cầu bắt đầu M00/M01 và tiếp tục implementation theo roadmap; các lát cắt M02/M03 đang thực hiện, chưa hoàn tất milestone. Đặt source trực tiếp trong `src/`, chỉ chia module khi cần. Không suy phê duyệt spec chi tiết, giao dịch thật, phát hành, Git init, commit hay push; xem `docs/OWNER_INTENT.md` và status.
- GitHub CI/CD đang tạm dừng theo yêu cầu owner: GitHub Actions ở cấp repository đã tắt, cấu hình giữ ở `.github/workflows-disabled/ci.yml`. Không tự bật lại Actions hay workflow; `./verify.sh` vẫn chạy cục bộ.
- Tách dữ liệu do user cung cấp, quyền sử dụng tích hợp, cache, chuyển cho AI và tái phân phối. Không đưa secret, PII hay dữ liệu hạn chế vào code, tests, log hoặc docs.
- Không công bố capability, tương thích, benchmark hoặc test chưa thực sự được kiểm tra. Simulation/paper không phải live execution; plugin trong process không tự là sandbox.
- Mỗi tranche cập nhật roadmap, `docs/STATUS.md`, `docs/STATUS.json` và blocker với evidence từ lệnh thật. Chạy `./verify.sh` trước khi báo các thay đổi phần mềm đã được xác minh.
- Giữ test có discovery khác 0; dùng test dương và âm, tách sản phẩm thật khỏi fixture/mô phỏng. Không tự xóa hoặc ghi đè thay đổi không liên quan.
- Viết tài liệu và cập nhật cho owner bằng tiếng Việt, dùng thuật ngữ kỹ thuật English khi thích hợp.
