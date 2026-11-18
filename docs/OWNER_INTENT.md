# Định hướng VietQuant Research Kit do chủ dự án cung cấp

> **Nguồn:** câu trả lời trực tiếp của chủ dự án trong hội thoại, 2026-11-16. Tài liệu ghi nhận định hướng sản phẩm, không phải đặc tả kiến trúc đã duyệt, bằng chứng về nhu cầu cộng đồng, hay implementation. Khi bất đồng, yêu cầu trực tiếp mới nhất của chủ dự án có ưu tiên cao nhất.

## Mục tiêu và người dùng

VietQuant Research Kit là dự án **mã nguồn mở** hướng đến researcher và builder. Kit cần linh hoạt, dễ mở rộng và cho phép họ lựa chọn thị trường, dataset, phương pháp và mục đích nghiên cứu của riêng mình. Phạm vi dài hạn là tất cả loại công việc nghiên cứu và thị trường mà kit có thể được mở rộng để phục vụ; không giới hạn thành công cụ backtest cổ phiếu Việt Nam.

“Mục đích mã nguồn mở” là định hướng được chủ dự án xác nhận. License cụ thể và quyền sử dụng, biến đổi hoặc phân phối từng dataset chưa được xác nhận; không suy quyền dữ liệu từ license phần mềm.

## Hình thức sử dụng được yêu cầu

- **Core:** nền tảng chung, quan trọng nhất, cho các thành phần và layer liên hệ với nhau một cách nhất quán.
- **Library/dependency và framework:** public protocol/phương thức để builder dùng lại, mở rộng, viết code và application riêng.
- **Application:** các phần đi kèm mà người dùng có thể chạy trực tiếp, không buộc họ phải tự xây toàn bộ ứng dụng.
- **AI-compatible:** người dùng có thể dùng AI tương tác với kit. Việc này không tự xác định model/provider, không mặc định yêu cầu model riêng, và không có nghĩa chỉ có chat hoặc AI agent mới sử dụng được kit.
- **Simulation và RL:** kit có thể hỗ trợ simulation cho tác vụ cần real-time trading và cung cấp environment cho reinforcement learning (RL). Điều này không mặc định cho phép đặt lệnh thật hoặc xác nhận một execution provider; simulation, paper/live feed và live execution cần được phân biệt rõ trong nghiên cứu tiếp theo.

Các layer có quan hệ sâu sắc; yêu cầu là thiết kế có hệ thống, maintainable và scalable, không phải gom mọi thứ vào core hoặc chia thành dịch vụ chỉ để có nhiều layer. Ranh giới và dependency thực tế còn phải nghiên cứu, đề xuất và được review.

## Thị trường, tác vụ và dataset

1. Thị trường và tác vụ do **user lựa chọn theo mục đích**; sản phẩm hướng tới khả năng mở rộng đa thị trường, đa loại tài sản và đa tác vụ nghiên cứu.
2. Kit cần hỗ trợ dữ liệu và mở rộng tương thích với **nhiều dataset nhất có thể**. Đây là mục tiêu định hướng, không phải bằng chứng rằng mọi dataset đều được hỗ trợ hay có thể chuyển đổi tự động mà không mất ngữ nghĩa.
3. Dataset, loại dữ liệu, tần suất và điều kiện sử dụng phụ thuộc vào trường hợp của từng user. Core không được biến quy tắc riêng của một sàn hay loại tài sản thành giả định phổ quát.
4. Khi công bố hỗ trợ một adapter/profile cụ thể, cần có phạm vi được mô tả và kiểm chứng riêng: nguồn/phiên bản, schema và đơn vị, thời gian, semantics, quyền và các capability còn thiếu. Chưa có adapter hay compatibility matrix được triển khai.
5. Ngân sách, stack, deployment, thứ tự chi tiết và các trade-off implementation sẽ được xem xét trong quá trình research/design/build, không tự coi như đã được quyết định.

## Phân biệt phạm vi tầm nhìn và bằng chứng đầu tiên

Tầm nhìn là mở rộng rộng rãi; mỗi lần triển khai/kiểm chứng vẫn cần một **lát cắt cụ thể** gồm dữ liệu được phép, mục tiêu, profile thị trường, workflow và acceptance test. Một lát cắt đầu không loại các thị trường hoặc tác vụ khác khỏi mục tiêu; nó chỉ giới hạn điều có thể chứng minh tại lần đó. Thứ tự lát cắt chưa được chủ dự án phê duyệt.

Tài liệu nghiên cứu cũ về cổ phiếu Việt Nam được giữ như **nghiên cứu trường hợp**, không phải phạm vi tối cao của dự án. Các kết luận về HOSE/VSDC, Qlib hay Zipline không tự động chứng minh tính đúng cho crypto, derivatives, các dataset khác hoặc RL.

## Điều chưa được xác nhận

- License phần mềm, phạm vi quyền của từng nguồn và cách phân phối dữ liệu/fixture.
- Ngôn ngữ/stack dài hạn, storage, runtime, public API, plugin boundary và cách versioning; layout source hiện tại được owner chỉ đạo đặt trực tiếp trong `src/`.
- Công nghệ AI, model/provider, mức tự chủ và policy cấp quyền cho AI/tool.
- Semantics simulation, mức fidelity, loại real-time feed, môi trường RL và yêu cầu live execution ngoài simulation.
- Trình tự market/task/dataset đầu tiên, acceptance criteria chi tiết và implementation plan.
- Nhu cầu thực tế, khả năng dùng được và adoption của cộng đồng: owner đã xác nhận **đối tượng hướng tới**, chưa có user research độc lập.

## Ranh giới phê duyệt

Sau khi nhận bản tóm tắt M00–M12, ngày 2026-11-16 chủ dự án trả lời: **“Tốt, tôi accept, bắt đầu M00 đúng ko?”** Ghi nhận chấp thuận **cấu trúc và ý chính roadmap đã trình**, đồng thời bắt đầu M00 research/design. Không suy đây là phê duyệt từng câu, revision hay bytes của `MILESTONE_PROGRAM.md`.

Chấp thuận đó và các thông điệp trước không đồng nghĩa phê duyệt một thiết kế chi tiết, spec, kế hoạch implementation, chi phí, nhà cung cấp hay triển khai giao dịch thật. Các quyết định kỹ thuật vẫn là đề xuất cho tới khi được duyệt; trạng thái và gate thực thi được theo dõi tại [STATUS](STATUS.md) và [chương trình milestone](MILESTONE_PROGRAM.md).

Ngày 2026-11-16, chủ dự án trực tiếp yêu cầu **“Bắt đầu M00 và M01”**. Yêu cầu này cấp quyền bắt đầu implementation M01 song song với research M00, dù spec/plan chi tiết chưa được chủ dự án duyệt. Nó không phải phê duyệt nguyên văn một spec/plan, không đóng M00, không mở implementation M02–M12, và không cấp quyền giao dịch thật, phát hành, khởi tạo Git, commit hay push.

Ngày 2026-11-16, chủ dự án yêu cầu **“tạm thời tắt CI/CD workflow của github”**. Workflow cục bộ được giữ ngoài `.github/workflows/` để có thể phục hồi. Khi kiểm tra lại, GitHub Actions ở cấp repository vẫn bật dù không có workflow; đã tắt và đọc lại `enabled: false`. Không tự bật lại Actions hay workflow khi chưa có chỉ đạo mới. `./verify.sh` vẫn là lệnh kiểm thử cục bộ và các gate remote còn mở, không được tính pass.

Ngày 2026-11-17, chủ dự án yêu cầu **“I want to start the implementation phases now to catch up with progress plan”**. Đây là chỉ đạo trực tiếp bắt đầu implementation theo roadmap; lát cắt M02-T02 được bắt đầu song song khi M00/M01 còn mở. Không suy thành phê duyệt nguyên văn spec/plan hay gate S02, hoàn tất các prerequisite, quyền tích hợp/phân phối dữ liệu, live execution, bật CI, phát hành, Git init, commit hoặc push. Các bước tiếp tục theo dependency, với từng lát cắt ghi phạm vi và test; xem [plan đầu M02](PLAN_M02_FIRST_SLICE.md).

Chủ dự án tiếp tục yêu cầu **“để source code vào thẳng src/ thay vì src/vietquant, chỉ chia modules nếu cần thiết. Tại sao lại dừng thay vì implement tiếp?”** Khi đó source được đặt trong `src/vietquant.py`; tiếp tục implementation theo roadmap thay vì dừng chỉ vì một review không chặn. Lát cắt identity M02-T01 và lựa chọn revision in-memory M03-T02 đã bắt đầu; không suy M02/M03, dependency hoặc S02/S03 đã hoàn tất, hay có quyền dùng nguồn dữ liệu thực. Sau đó owner nêu rõ ý định tách code thành nhiều module; các module hiện vẫn nằm trực tiếp dưới `src/`, xem [STATUS](STATUS.md) cho tiến độ và giới hạn.

Ngày 2026-11-17, chủ dự án yêu cầu **“i want implement all next implementation tasks completely. I want elegances. I want focus on implementing without asking me or interupting anytime. When done, present me an overview report”**. Đây là chỉ đạo tiếp tục các implementation phases theo roadmap, tự xử lý lựa chọn kỹ thuật trong phạm vi đã cho phép. Không suy thành quyền dữ liệu, live execution, bật CI/CD, release, Git init, commit/push, hoặc hoàn tất các gate khi thiếu evidence. Tình trạng thực của từng lát cắt được ghi tại [STATUS](STATUS.md).

Ngày 2026-11-18, owner trực tiếp yêu cầu khởi tạo Git, nối `origin` tới `https://github.com/0xharryriddle/VietQuant.git`, commit và push các thay đổi lên `main`. Chỉ đạo mới cấp quyền cho các thao tác Git đó; không cấp quyền bật CI/CD, release/publish, dữ liệu hạn chế, live execution hay tự chọn license. Kết quả thực tế được kiểm tra riêng, không suy từ yêu cầu.
