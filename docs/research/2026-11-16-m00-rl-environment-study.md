# M00 — Khảo sát ban đầu ranh giới RL environment

> **Trạng thái:** nghiên cứu từng phần. Chưa chọn Gymnasium làm dependency, chưa xây environment RL hay kiểm chứng compatibility. Bổ sung [agenda đa market](2026-11-16-multi-market-research-agenda.md) và [nghiên cứu tham khảo đầu tiên](2026-11-16-m00-reference-study-01.md).

## Câu hỏi và phạm vi

Một interface RL cần phân biệt trạng thái kết thúc và reset thế nào, và vì sao adapter cần kiểm tra observation cuối khi vectorized environment tự reset? Đợt này đọc tĩnh root license và hai module Gymnasium tại commit `68c3f95def1b9d91922db5363a28dc1d4a83a960` lấy từ HEAD khi khảo sát ngày 2026-11-16. Tổng lượt truy xuất: một `git ls-remote` để xác định ref và ba lượt đọc file; không search. Đây là một snapshot code, không khẳng định là version phát hành hay một khảo sát hết các wrapper.

## Quan sát và giới hạn

- Root license ở commit khảo sát là MIT; việc này không xác định license của mọi dependency hoặc dữ liệu.[1]
- `Env.step` trả observation, reward, hai biến `terminated`/`truncated` và `info`; tài liệu tại code phân biệt terminal state trong MDP với truncation từ điều kiện bên ngoài MDP.[2] Việc interface biểu diễn hai biến không chứng minh environment RL của VietQuant đúng hay không leakage.
- `Env.reset` nhận `seed`, `options`; docstring lưu ý `seed=None` không reset lại RNG đã có. Nó cũng yêu cầu observation/info không bị thay đổi tại chỗ bởi lần gọi tiếp theo.[2] Tái lập thực tế còn phụ thuộc môi trường, dữ liệu, cấu hình, các nguồn randomness và implementation khác.
- Với `SyncVectorEnv` tại commit đã đọc, chế độ `SAME_STEP` lưu observation và info cuối vào `final_obs`/`final_info` trước khi reset; nhánh `NEXT_STEP` và `DISABLED` có hành vi riêng.[3] Không khái quát tên field này sang mọi phiên bản hoặc thư viện RL.

## Đề xuất contract/test cho M08, chưa thực hiện

1. Xác định observation, `info`, action, reward và clock theo từng simulator/domain, không để `info` rò thông tin tương lai.
2. Kiểm thử riêng `terminated`, `truncated`, cả hai cùng true nếu wrapper cụ thể cho phép; xác minh observation cuối trước reset theo mode/version thực tế.
3. Đối chiếu reward, phí và P&L với ledger độc lập; tách P&L kinh tế khỏi reward shaping.
4. Kiểm tra reset không lẫn state giữa episode; lặp lại với toàn bộ input/version/RNG phù hợp; seed đơn lẻ không chứng minh reproducibility.
5. Kiểm tra qua adapter và trainer thật được lựa chọn thay vì coi API checker là bằng chứng kết quả học hoặc độ trung thực thị trường.

**Chưa biết:** adapter được chọn, framework/version, concurrency, reward, policy và tập dữ liệu; chưa có kết quả huấn luyện, dữ liệu real-world, benchmark hay runtime execution. So sánh framework và khảo sát simulation phản ứng với agent vẫn chưa làm trong đợt này.

[Ledger nguồn và quote](evidence/2026-11-16-m00-rl-environment-ledger.json) lưu cùng tài liệu. Citation check là kiểm tra mapping và quote, không chứng minh đúng mọi claim hay compatibility.

## Sources

[1] https://raw.githubusercontent.com/Farama-Foundation/Gymnasium/68c3f95def1b9d91922db5363a28dc1d4a83a960/LICENSE
    > "The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software."
[2] https://raw.githubusercontent.com/Farama-Foundation/Gymnasium/68c3f95def1b9d91922db5363a28dc1d4a83a960/gymnasium/core.py
    > "truncated (bool): Whether the truncation condition outside the scope of the MDP is satisfied."
[3] https://raw.githubusercontent.com/Farama-Foundation/Gymnasium/68c3f95def1b9d91922db5363a28dc1d4a83a960/gymnasium/vector/sync_vector_env.py
    > "{"final_obs": self._env_obs[i], "final_info": env_info},"
