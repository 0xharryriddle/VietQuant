# Phương pháp nghiên cứu và backtest

> Các nguyên tắc dưới đây là đề xuất. Chưa có engine, strategy, dữ liệu, benchmark hay kết quả backtest nào trong repo.

Các ví dụ cổ phiếu là một domain profile, không giới hạn phương pháp của kit. Chủ dự án hướng đến nhiều loại tác vụ, market và dataset; simulation streaming và RL cần protocol phù hợp riêng. Xem [research agenda](research/2026-11-16-multi-market-research-agenda.md).

## Thiết kế thí nghiệm

Mỗi nghiên cứu nên mô tả câu hỏi, giả thuyết, universe, thời gian, tần suất dữ liệu, nguồn/snapshot, các phép biến đổi, phương pháp so sánh và điều kiện bác bỏ. Phân biệt giả thuyết được đặt trước với phân tích khám phá sau khi xem dữ liệu. Thông tin thiếu phải được ghi nhận thay vì thay bằng lựa chọn thuận tiện.

[Nghiên cứu M00 experiment tracking](research/2026-11-17-m00-experiment-provenance.md) đối chiếu metric history, pipeline và quyền dữ liệu; các run-record fields và test cases là đề xuất, không phải cơ chế đã có.

## Chống sai lệch thời gian

- Mỗi quan sát dùng trong quyết định mô phỏng phải khả dụng tại thời điểm giả định quyết định.
- Quy định rõ timestamp của tín hiệu, độ trễ dữ liệu và thời điểm thực thi giả định.
- Với financial statement/news/corporate event, cần thời điểm công bố/nhận biết, không chỉ kỳ báo cáo hoặc ngày hiệu lực.
- Không dùng dữ liệu đã hiệu chỉnh về sau như thể người tham gia biết trước, trừ khi nghiên cứu rõ mục tiêu đó và gắn nhãn.
- Tách dữ liệu feature/label theo thời gian; thiết kế split/purging/embargo tùy vào horizon và cấu trúc vấn đề.

Các cơ chế cụ thể cần định nghĩa khi loại dữ liệu và tần suất đã được quyết định.

Đối với nguồn chỉ cung cấp ngày vintage, không được suy ra thứ tự intraday; xem [research point-in-time](research/2026-11-16-m00-point-in-time-events.md) để review các trường hợp `unknown` và future revision trước khi thiết kế phép kiểm sản phẩm.

## Universe và survivorship bias

Ghi universe, quy tắc bao gồm/loại trừ, thời điểm thành viên được xác định và xử lý chứng khoán ngừng giao dịch/đổi mã. Nếu không có lịch sử membership đáng tin cậy, phải nêu đây là giới hạn; không dùng danh sách hiện tại để ngầm đại diện cho lịch sử.

## Corporate actions và return

Mô tả rõ series đầu vào (raw/adjusted), sự kiện được áp dụng, nguồn, policy version và ảnh hưởng tới giá, số lượng hoặc return. Không trộn dữ liệu đã điều chỉnh với raw mà không có quy tắc rõ. Xác minh ý nghĩa điều chỉnh với từng nguồn; không suy đoán công thức hoặc trường dữ liệu khi chưa có đặc tả.

## Mô hình thực thi và chi phí

Backtest cần ghi rõ signal timing, order timing, giá/khả năng khớp, giới hạn thanh khoản/quy mô, phí môi giới, thuế/phí giao dịch và slippage/market impact nếu có mô hình. Không đặt giá trị mặc định chưa được xác minh. Khi một loại chi phí hoặc ràng buộc không được mô phỏng, báo cáo phải nêu rõ và kết quả không được hiểu là khả năng giao dịch thực tế.

## Thiết kế đánh giá

- Tách development/model selection khỏi đánh giá cuối cùng theo thời gian.
- Hạn chế repeated tuning trên cùng holdout; ghi số vòng/quy trình thử nghiệm khi có thể.
- So sánh với benchmark được định nghĩa phù hợp và cùng giả định chi phí/universe.
- Báo cáo phân phối/khoảng bất định khi phương pháp và dữ liệu cho phép; không chỉ chọn một con số thuận lợi.
- Đánh giá độ nhạy theo chi phí, thời điểm, universe và các giả định chính.
- Tránh chọn mẫu hoặc thời kỳ chỉ vì kết quả đẹp; ghi lại thay đổi và kết quả âm tính.
- Mọi lựa chọn thống kê cần phù hợp cấu trúc phụ thuộc thời gian, tần suất và số quan sát; chưa chốt estimator hay ngưỡng nào.

## Báo cáo tối thiểu đề xuất

1. Câu hỏi nghiên cứu, phạm vi và tính chất exploratory/confirmatory.
2. Nguồn, dataset/snapshot, thời điểm, provenance và kiểm tra chất lượng.
3. Universe, corporate actions, quy tắc missing data và biến đổi.
4. Signal/execution timing, phí, thuế, slippage và giả định thanh khoản.
5. Thời gian train/validation/test, benchmark và quy trình lựa chọn mô hình.
6. Kết quả, phân tích độ nhạy, khoảng bất định nếu có, các thử nghiệm không thành công.
7. Giới hạn và bias chưa xử lý; tuyên bố không phải khuyến nghị hoặc bảo đảm lợi nhuận.
8. Tham chiếu artifact/cấu hình đủ để tái lập trong phạm vi quyền dữ liệu.

## Acceptance criteria đề xuất

- Một reviewer độc lập có thể xác định dữ liệu/phiên bản, thời điểm thông tin, universe, corporate-action policy, chi phí, splits và tham số.
- Có kiểm tra phát hiện leakage/survivorship phù hợp với dữ liệu thực có; không chỉ khẳng định đã tránh.
- Chạy cùng dữ liệu và cấu hình trong môi trường mục tiêu tái tạo output theo tiêu chí deterministic/tolerance được định nghĩa trước.
- Báo cáo từ chối hoặc gắn cảnh báo khi input cần thiết thiếu/không hợp lệ.
- Kết quả không được gọi là alpha, khuyến nghị hay dự báo nếu chưa có đánh giá độc lập đủ căn cứ; dự án không hứa các kết quả đó.

Các tiêu chí này chưa có implementation/test. Xem [yêu cầu](REQUIREMENTS.md), [dữ liệu](DATA_GOVERNANCE.md) và [trạng thái](STATUS.md).