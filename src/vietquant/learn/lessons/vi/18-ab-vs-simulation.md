---
id: ab_vs_simulation
title: Kiểm tra thay đổi chiến lược: mô phỏng trước, A/B trực tiếp sau
summary: Khi nào mô phỏng lịch sử là đủ, điều gì chỉ thử nghiệm trực tiếp có đối chứng mới đo được, và một thử nghiệm trực tiếp cần bao nhiêu khối.
exercises: concept_ab_vs_sim, ab_welch_t, ab_blocks_needed
---
## Sau bài này bạn làm được gì

- Quyết định một câu hỏi trả lời được bằng mô phỏng hay cần thử nghiệm trực tiếp.
- Chạy thử nghiệm hai nhóm theo các khối ngẫu nhiên và tính thống kê t của Welch.
- Ước lượng số khối cần để phát hiện một hiệu ứng, và thấy vì sao thử nghiệm trực tiếp chậm.

## Bài này nằm ở đâu

Bài này khép Giai đoạn 6 và nối sang giai đoạn phương pháp nghiên cứu. Phần thư viện là
`vietquant.stats` (`bootstrap_ci` cho bootstrap theo khối, `distributions`), `vietquant.hft` (bộ
mô phỏng cấp tick và `divergence`, so mô phỏng với thực tế) và thử nghiệm A/B trực tiếp của bot
(gói `bot`). Lời khuyên là của Jeff Yan, từ một chuỗi bài
(https://threadreaderapp.com/thread/1658249121520832512.html, 15/5/2023); các câu trích là
nguyên văn.

## Mô phỏng trước

"The first order answer is 'if you can simulate it, do that.'" (câu trả lời bậc nhất là: nếu mô
phỏng được thì cứ mô phỏng). Với mô phỏng "You get answers immediately, with less noise" (có
đáp án ngay, ít nhiễu hơn); với "zeroth order effects like volume change, sims are a no-brainer"
(các hiệu ứng bậc không như thay đổi khối lượng, mô phỏng là lựa chọn hiển nhiên). Giới hạn của
nó: "it's nontrivial to calibrate and maintain simulation parameters so that the sign of pnl
changes reflect reality" (hiệu chỉnh và duy trì tham số mô phỏng để dấu của thay đổi lãi lỗ phản
ánh thực tế là không đơn giản), và "you can't simulate your market impact well" (bạn không mô
phỏng tốt được tác động thị trường của mình).

## A/B trực tiếp cho điều mô phỏng không thấy

Về thử nghiệm trực tiếp, ông nói "The answer you get is always real" (câu trả lời bạn nhận luôn là
thật) và "your result also includes your market impact" (kết quả gồm cả tác động thị trường của
bạn). Ông khẳng định "with proper experimental setup and sufficient market share, you can glean
causal insights not available in tick data" (thiết lập thử nghiệm đúng và đủ thị phần, bạn rút
được hiểu biết nhân quả không có trong dữ liệu tick). Điều kiện: "make sure the control and test
groups are as segregated as possible" (đảm bảo nhóm đối chứng và nhóm thử tách biệt tối đa), và
hãy chờ nhiễu: "When you do it right 'academically,' it can be extremely noisy" (làm đúng theo
kiểu học thuật thì vẫn có thể cực kỳ nhiễu). Ông viết: "Time slicing or universe slicing is
better, but both introduce a ton of noise" (chia theo thời gian hoặc theo tập mã thì tốt hơn,
nhưng cả hai đều thêm rất nhiều nhiễu).

Hãy lấy thử nghiệm hai nhóm trong đó mỗi khối thời gian được giao ngẫu nhiên cho thiết lập thử
hoặc đối chứng, và mỗi khối cho ra một mức lãi lỗ. Thống kê Welch là
`t = (mean_A - mean_B) / sqrt(s_A^2 / n_A + s_B^2 / n_B)`. Số khối mỗi nhóm cho kiểm định hai phía
mức 5% với lực kiểm định 80% là `2 (z_0,975 + z_0,80)^2 sigma^2 / delta^2`, với `sigma` là độ
lệch chuẩn lãi lỗ mỗi khối và `delta` là hiệu ứng cần phát hiện.

```python
import math
import random

from vietquant.ask.analyses import welch
from vietquant.numerics.special import normal_ppf


def experiment(rng, blocks, effect, sd=200.0):
    control = [rng.gauss(0.0, sd) for _ in range(blocks)]
    test = [rng.gauss(effect, sd) for _ in range(blocks)]
    return welch(test, control)[0]


rng = random.Random(9)
for blocks in (10, 40, 160, 640):
    hits = sum(abs(experiment(rng, blocks, 25.0)) > 1.96 for _ in range(400))
    print(f"{blocks:>4} khối mỗi nhóm: phát hiện {hits / 400:.0%}")
need = 2 * (normal_ppf(0.975) + normal_ppf(0.8)) ** 2 * 200**2 / 25**2
print(f"công thức: {math.ceil(need)} khối mỗi nhóm")
```

```output
  10 khối mỗi nhóm: phát hiện 8%
  40 khối mỗi nhóm: phát hiện 9%
 160 khối mỗi nhóm: phát hiện 20%
 640 khối mỗi nhóm: phát hiện 62%
công thức: 1005 khối mỗi nhóm
```

Một hiệu ứng thật 25 mỗi khối so với độ lệch chuẩn 200 mỗi khối được phát hiện trong chưa đầy một
trên mười lần thử với 40 khối mỗi nhóm, và khoảng 60% số lần thử với 640 khối. Đó là nghĩa của
"cực kỳ nhiễu": một thử nghiệm trực tiếp vài trăm khối không thấy được hiệu ứng nhỏ. Có hai lưu
ý. Các khối cùng một thị trường tương quan với nhau, nên số khối hiệu dụng nhỏ hơn số đếm; hãy
dùng chia theo thời gian hoặc theo tập mã và bootstrap theo khối, và đừng cộng các khối của hai
tài sản tương quan như thể chúng độc lập. Và một thử nghiệm bị dừng ngay khi lần đầu trông có ý
nghĩa thì không còn là kiểm định mức 5%.

## Rút ra điều gì

- Hỏi trước xem mô phỏng có trả lời được câu hỏi không, và tin nó cho các hiệu ứng bậc không như
  khối lượng.
- Dùng thử nghiệm trực tiếp cho các hiệu ứng gồm dấu chân của chính bạn, và lên kế hoạch cỡ của
  nó trước khi bắt đầu.
- Đăng ký trước chỉ số đo, các nhóm và quy tắc dừng; nếu không, một thử nghiệm chỉ là một cách khác
  để quá khớp. Quy tắc của Yan cho ý tưởng nghiên cứu vẫn đúng: "Your hypotheses should be based
  on simple priors, or you will just overfit to noise" (giả thuyết nên dựa trên tiên nghiệm đơn
  giản, nếu không bạn chỉ quá khớp với nhiễu; https://threadreaderapp.com/thread/1639081513630461952.html).
- Hiệu chỉnh bộ mô phỏng bằng kết quả trực tiếp: `vietquant hft divergence` là phép kiểm tra đó.

Làm bài tập: `vietquant learn exercise ab_vs_simulation`.
