---
id: portfolio
title: Xây dựng danh mục
summary: Trọng số bằng nhau, nghịch đảo biến động, phương sai tối thiểu và cân bằng rủi ro trên cùng một ma trận hiệp phương sai.
exercises: portfolio_volatility, risk_contribution, min_variance_weight, risk_parity_weight, vol_target_size
---
## Sau bài này bạn làm được gì

- Tính độ biến động của danh mục và phần rủi ro đến từ mỗi tài sản.
- So sánh các trọng số bằng nhau, nghịch đảo biến động, phương sai tối thiểu và cân bằng rủi ro.
- Định cỡ vị thế theo mức biến động mục tiêu, và hiểu vì sao Kelly đầy đủ nguy hiểm.

## Rủi ro danh mục

Với trọng số `w` và ma trận hiệp phương sai `Σ`, phương sai danh mục là `wᵀΣw`. **Đóng góp rủi ro**
của tài sản `i` là `w_i (Σw)_i / σ_p` (phân rã Euler): các đóng góp cộng lại bằng độ biến động của
danh mục, nên mỗi phần là một tỷ lệ của tổng.

Ba tài sản có độ biến động 10%, 20% và 30%, tương quan vừa phải:

```python
from vietquant.portfolio import (
    equal_weight,
    inverse_volatility,
    minimum_variance,
    portfolio_volatility,
    risk_contributions,
    risk_parity,
)

vol = [0.10, 0.20, 0.30]
rho = [[1, 0.3, 0.2], [0.3, 1, 0.4], [0.2, 0.4, 1]]
cov = [[vol[i] * vol[j] * rho[i][j] for j in range(3)] for i in range(3)]
names = ["A", "B", "C"]

for label, alloc in (
    ("trọng số bằng nhau", equal_weight(names)),
    ("nghịch đảo biến động", inverse_volatility(cov, names=names)),
    ("phương sai tối thiểu", minimum_variance(cov, names=names)),
    ("cân bằng rủi ro", risk_parity(cov, names=names)),
):
    w = list(alloc.weights)
    shares = risk_contributions(w, cov)
    print(
        f"{label:<22} trọng số {[round(x, 2) for x in w]}  biến động {portfolio_volatility(w, cov):.1%}"
        f"  phần rủi ro {[round(x, 2) for x in shares]}"
    )
```

```output
trọng số bằng nhau     trọng số [0.33, 0.33, 0.33]  biến động 15.3%  phần rủi ro [0.1, 0.33, 0.57]
nghịch đảo biến động   trọng số [0.55, 0.27, 0.18]  biến động 12.0%  phần rủi ro [0.31, 0.35, 0.33]
phương sai tối thiểu   trọng số [0.89, 0.09, 0.02]  biến động 9.8%  phần rủi ro [0.89, 0.09, 0.02]
cân bằng rủi ro        trọng số [0.56, 0.26, 0.18]  biến động 11.8%  phần rủi ro [0.33, 0.33, 0.33]
```

Trọng số bằng nhau dồn phần lớn rủi ro vào tài sản biến động nhất. Nghịch đảo biến động và cân
bằng rủi ro dàn rủi ro gần như đều; phương sai tối thiểu làm tổng rủi ro nhỏ nhất và dồn vào tài
sản êm nhất. Không phương pháp nào dùng lợi suất kỳ vọng, vốn là đầu vào nhiễu nhất.

## Định cỡ vị thế

**Biến động mục tiêu** định cỡ vị thế bằng `vốn × mục tiêu / σ_tài sản`. Với 600 triệu đồng, độ
biến động tài sản 40% và mục tiêu 8%: `600 triệu × 0,08 / 0,40 = 120 triệu` đồng.

**Kelly** là đòn bẩy tối ưu về tăng trưởng, bằng `μ / σ²` cho một tài sản. Vì `μ` và `σ` được ước
lượng có sai số, người làm nghề dùng một phần của nó (`c·μ/σ²` với `c ≤ 0,5`), và riêng sai số ước
lượng cũng có thể làm Kelly đầy đủ thua lỗ.

## Những cái bẫy

- Hiệp phương sai ước lượng từ khoảng ngắn rất nhiễu; các ước lượng co (shrinkage) sinh ra vì lý do
  đó (`vietquant.portfolio.ledoit_wolf`).
- Tương quan tăng lên khi khủng hoảng, nên đa dạng hóa giảm đúng lúc cần nó.
- Ràng buộc đáng nhớ ở Việt Nam: lô 100 cổ phiếu, không bán khống cổ phiếu, phải chờ T+2 mới bán
  được cổ phiếu vừa mua.

Làm bài tập: `vietquant learn exercise portfolio`.
