# Recipes

Recipes are **76 classic research questions as data**: calendar effects, trend, momentum and reversal,
volatility and portfolio construction, costs, factors, regimes, look-ahead audits and Vietnam market rules and
price-band behaviour. Each one has a bilingual title and question and runs through the same engine as
[`vietquant ask`](ask.md) on seeded synthetic data, in about a second, and produces a sealed
[Research Card](research-cards.md). The question text of a recipe is also a valid `ask` question.

```bash
vietquant recipes list
vietquant recipes list --category vietnam --lang vi
vietquant recipes show vn-limit-up-continuation
vietquant recipes run january-effect --lang vi --card january.html
vietquant recipes run sma-20-50 --seed 11 --days 1008 --json
```

```console
$ vietquant recipes list --category vietnam
vn-t2-reversal              vietnam      Does short-term reversal work under HOSE T+2 settlement and the price band?
vn-limit-up-continuation    vietnam      Does a HOSE limit-up close continue the next day?
vn-trend-after-limit-up     vietnam      Does the trend continue for a week after a HOSE limit-up?
vn-limit-down-continuation  vietnam      Does the selling continue the next day after a HOSE limit-down close?
vn-hnx-limit-up             vietnam      Does a HNX limit-up close continue the next day?
vn-price-band-rule          vietnam      What is the daily price band on HOSE?
vn-settlement-rule          vietnam      What is the settlement cycle on HOSE?
vn-hnx-lot-size             vietnam      What is the lot size on HNX?
vn30f-rules                 vietnam      What is the lot size of VN30F futures?
us-settlement-rule          vietnam      What is the settlement cycle for US equities?
vn-fee-rules                vietnam      What are the trading fees and taxes on HOSE?
vn-sell-tax                 vietnam      Does the 20/50 SMA crossover survive the sell tax on HOSE?
```

```console
$ vietquant recipes show vn-limit-up-continuation
vn-limit-up-continuation (vietnam): HOSE limit-up continuation
question:   Does a HOSE limit-up close continue the next day?
hypothesis: After a stock closes limit-up (vn.hose), its next 1-day return is higher than that of the other names on the same day (continuation). Synthetic data only. This does not answer the question for any real security, sector or market named in it.
rule:       A hit is a close-to-close move of at least 98% of the venue's price band. Each event day is one observation: the forward return of the names that hit minus that of the other names on the same day. Reject unless the one-sided p-value of its mean (Bartlett error over the horizon) is below 0.05; fewer than 10 event days is inconclusive.
budget:     0 trial(s)
run:        vietquant recipes run vn-limit-up-continuation --lang en
```

`recipes run ID` accepts `--lang vi|en`, `--seed N` (default 7), `--days N`, `--market ID`, `--pack DIR --root DIR` (your own [data pack](data-packs.md) instead of synthetic data), `--max-trials N`, `--card OUT`
and `--json`. From Python: `vietquant.recipes.RECIPES`, `list_recipes(category)`, `run_recipe(id, lang="en", seed=7)`
which returns an `AskResult` (`card`, `plan`, `transcript`, `outputs`).

`--market` must be a registered market id (`vietquant markets` lists them). In `recipes run`, only recipes whose
steps depend on the market take it: backtests, price-band and cost recipes. A calendar, autocorrelation, sizing or
factor recipe on synthetic bars applies no market rules, so `recipes run` refuses `--market` for it instead of
recording a market that changed nothing (`Recipe.uses_market()` tells which); the Vietnam rule recipes name their
market themselves. `vietquant ask`, `run_recipe`, the MCP tools and `card reproduce` keep a valid market as given.

Synthetic data has no seasonality, momentum or limit-hit continuation built in, so most recipes end in `not_supported`.
That is the point: they show how a rejection rule treats noise, and how a result only counts once every trial is counted.
Swap in your own data with `vietquant ask "<the recipe question>" --csv FILE --root DIR`.

Categories: `seasonality` (9), `trend` (10), `momentum` (3), `reversal` (4), `regime` (4), `statistics` (2), `volatility` (3), `portfolio` (11), `risk` (4), `costs` (4), `factor` (6), `vietnam` (12), `audit` (4).

## All recipes

The table is generated from `vietquant.recipes.recipes_table()`, and a test checks it against `RECIPES`.

| ID | Category | Question (English) | Câu hỏi (Tiếng Việt) |
| --- | --- | --- | --- |
| `january-effect` | seasonality | Is there a January effect: are January returns higher than other months? | Có hiệu ứng tháng 1 không: lợi suất tháng 1 có cao hơn các tháng khác? |
| `day-of-week` | seasonality | Does the day of the week matter for returns? | Ngày trong tuần có ảnh hưởng đến lợi suất không? |
| `monday-effect` | seasonality | Are Monday returns higher than on other days? | Lợi suất thứ Hai có cao hơn các ngày còn lại không? |
| `friday-effect` | seasonality | Are Friday returns higher than on other days? | Lợi suất thứ Sáu có cao hơn các ngày còn lại không? |
| `turn-of-month` | seasonality | Are returns higher around the turn of the month? | Lợi suất quanh thời điểm chuyển tháng có cao hơn không? |
| `month-of-year` | seasonality | Does the month of the year matter for returns? | Tháng trong năm có ảnh hưởng đến lợi suất không? |
| `sell-in-may` | seasonality | Sell in May: are November-April returns higher than May-October? | Sell in May: lợi suất tháng 11 đến tháng 4 có cao hơn tháng 5 đến tháng 10 không? |
| `quarter-end` | seasonality | Are quarter-end months stronger than the rest of the year? | Các tháng cuối quý có lợi suất cao hơn phần còn lại của năm không? |
| `december-effect` | seasonality | Is December stronger than other months? | Lợi suất tháng 12 có cao hơn các tháng khác không? |
| `sma-20-50` | trend | Does the 20/50 SMA crossover work? | Chiến lược giao cắt SMA 20/50 có hiệu quả không? |
| `sma-50-200` | trend | Does the 50/200 SMA golden cross work? | Giao cắt vàng SMA 50/200 có hiệu quả không? |
| `sma-10-30` | trend | Does the 10/30 SMA crossover work? | Chiến lược giao cắt SMA 10/30 có hiệu quả không? |
| `sma-5-20` | trend | Does the 5/20 SMA crossover work? | Chiến lược giao cắt SMA 5/20 có hiệu quả không? |
| `ema-12-26` | trend | Does the 12/26 EMA crossover work? | Chiến lược giao cắt EMA 12/26 có hiệu quả không? |
| `ema-20-50` | trend | Does the 20/50 EMA crossover work? | Chiến lược giao cắt EMA 20/50 có hiệu quả không? |
| `breakout-20` | trend | Does a 20-day momentum breakout work? | Chiến lược phá vỡ động lượng 20 ngày có hiệu quả không? |
| `breakout-55` | trend | Does a 55-day momentum breakout work? | Chiến lược phá vỡ động lượng 55 ngày có hiệu quả không? |
| `tsmom-12m` | trend | Does 12-month time-series momentum (tsmom) work? | Chiến lược tsmom động lượng chuỗi thời gian 12 tháng có hiệu quả không? |
| `trend-multi` | trend | Does multi-lookback trend following work? | Chiến lược theo xu hướng nhiều chu kỳ (trend following) có hiệu quả không? |
| `momentum-12-1` | momentum | Does 12-1 momentum work: do past winners keep winning? | Động lượng 12-1 có hiệu quả không: các mã thắng cuộc có tiếp tục thắng? |
| `momentum-6-1` | momentum | Does 6-1 momentum work: do past winners keep winning? | Động lượng 6-1 có hiệu quả không: các mã thắng cuộc có tiếp tục thắng? |
| `momentum-long-only` | momentum | Does a long-only momentum portfolio work? | Danh mục chỉ mua theo động lượng long-only momentum có hiệu quả không? |
| `reversal-1w` | reversal | Does short-term reversal work: do last week's losers rebound? | Đảo chiều ngắn hạn có hiệu quả không: các mã giảm tuần trước có hồi phục? |
| `reversal-1m` | reversal | Does one-month reversal work? | Đảo chiều một tháng có hiệu quả không? |
| `mean-reversion-20` | reversal | Does 20-day mean reversion work? | Chiến lược hồi quy về trung bình 20 ngày có hiệu quả không? |
| `pairs-mean-reversion` | reversal | Does 20-day pairs mean reversion on two stocks work? | Chiến lược pairs hồi quy về trung bình 20 ngày trên hai mã có hiệu quả không? |
| `momentum-crash` | regime | Does momentum crash in high-volatility markets? | Động lượng có sụp đổ khi thị trường biến động mạnh không (momentum crash)? |
| `trend-low-vol-regime` | regime | Does the SMA trend earn more in low-volatility regimes? | Chiến lược theo xu hướng SMA có sinh lời hơn khi biến động thấp không? |
| `trend-high-vol-regime` | regime | Does the SMA trend earn more in high-volatility regimes? | Chiến lược theo xu hướng SMA có sinh lời hơn khi biến động cao không? |
| `market-vol-regime` | regime | Are market returns higher on low-volatility days (volatility regime)? | Lợi suất thị trường có cao hơn vào những ngày biến động thấp không (chế độ biến động)? |
| `return-autocorrelation` | statistics | Are daily returns autocorrelated with the previous day's return? | Lợi suất ngày có tự tương quan với lợi suất hôm trước không? |
| `volatility-clustering` | statistics | Does volatility cluster: do large moves follow large moves? | Biến động có tụ lại không: những ngày biến động mạnh có kéo theo biến động mạnh? |
| `vol-targeting` | volatility | Does volatility targeting reduce portfolio volatility? | Đặt mục tiêu biến động (volatility targeting) có giảm biến động của danh mục không? |
| `drawdown-control` | volatility | Does volatility-based drawdown control cut the maximum drawdown? | Kiểm soát sụt giảm bằng điều chỉnh theo biến động có giảm mức sụt giảm tối đa không? |
| `low-vol-anomaly` | volatility | Does the low-volatility anomaly exist: do inverse-volatility portfolios beat equal weight? | Có dị biệt biến động thấp không: danh mục nghịch đảo biến động có Sharpe cao hơn tỷ trọng bằng nhau? |
| `risk-parity-vs-ew` | portfolio | Does risk parity beat equal weight? | Cân bằng rủi ro (risk parity) có tốt hơn tỷ trọng bằng nhau không? |
| `min-variance-vs-ew` | portfolio | Does a minimum-variance portfolio have lower volatility than equal weight? | Danh mục phương sai tối thiểu có độ biến động nhỏ hơn tỷ trọng bằng nhau không? |
| `hrp-vs-ew` | portfolio | Does hierarchical risk parity (HRP) beat equal weight? | HRP phân cấp rủi ro có tốt hơn tỷ trọng bằng nhau không? |
| `inverse-vol-vs-ew` | portfolio | Does inverse-volatility weighting beat equal weight? | Trọng số nghịch đảo biến động inverse-vol có tốt hơn tỷ trọng bằng nhau không? |
| `min-variance-vs-risk-parity` | portfolio | Does minimum variance beat risk parity? | Danh mục phương sai tối thiểu có tốt hơn cân bằng rủi ro (risk parity) không? |
| `rebalance-monthly-vs-quarterly` | portfolio | Does monthly rebalancing beat quarterly rebalancing? | Tái cân bằng hằng tháng có tốt hơn tái cân bằng hằng quý không? |
| `rebalance-weekly-vs-monthly` | portfolio | Does weekly rebalancing beat monthly rebalancing? | Tái cân bằng hằng tuần có tốt hơn tái cân bằng hằng tháng không? |
| `trend-vs-buy-hold` | portfolio | Does the SMA crossover have a higher Sharpe than buy and hold? | Chiến lược SMA có Sharpe cao hơn mua và giữ (buy and hold) không? |
| `trend-drawdown-vs-buy-hold` | portfolio | Does the SMA crossover have a smaller drawdown than buy and hold? | Chiến lược SMA có mức sụt giảm tối đa nhỏ hơn mua và giữ (buy and hold) không? |
| `trend-vs-momentum` | portfolio | Does the SMA trend beat cross-sectional momentum? | Chiến lược xu hướng SMA có tốt hơn động lượng chéo (momentum) không? |
| `momentum-vs-reversal` | portfolio | Does momentum beat reversal? | Động lượng (momentum) có tốt hơn đảo chiều (reversal) không? |
| `equal-weight-risk` | risk | What is the risk of an equal-weight portfolio: VaR and drawdown? | Rủi ro của danh mục tỷ trọng bằng nhau là bao nhiêu: VaR và sụt giảm? |
| `portfolio-risk-stress` | risk | What is the risk of a portfolio in a high-volatility market? | Rủi ro của danh mục khi thị trường biến động mạnh là bao nhiêu? |
| `kelly-fraction` | risk | What is the Kelly fraction of an equal-weight portfolio? | Phân số Kelly của danh mục tỷ trọng bằng nhau là bao nhiêu? |
| `kelly-volatile` | risk | How does Kelly position sizing behave when volatility is high? | Kích thước vị thế theo Kelly thay đổi thế nào khi biến động cao? |
| `sma-cost-25bps` | costs | Does the 20/50 SMA crossover survive 25 bps of costs? | Giao cắt SMA 20/50 có còn hiệu quả sau phí 25 bps mỗi lệnh không? |
| `momentum-cost-30bps` | costs | Does cross-sectional momentum survive 30 bps of costs? | Động lượng chéo (momentum) có còn hiệu quả sau phí 30 bps mỗi lệnh không? |
| `reversal-cost-20bps` | costs | Does short-term reversal survive transaction costs of 20 bps? | Đảo chiều ngắn hạn có còn hiệu quả sau phí 20 bps không? |
| `breakout-cost-15bps` | costs | Does a 20-day momentum breakout survive 15 bps of costs? | Chiến lược phá vỡ động lượng 20 ngày có còn hiệu quả sau phí 15 bps không? |
| `factor-momentum` | factor | Does the 6-month momentum factor predict next-week returns across stocks? | Yếu tố động lượng 6 tháng có dự báo lợi suất tuần sau trên các mã không? |
| `factor-reversal` | factor | Does the 5-day reversal factor predict next-week returns? | Yếu tố đảo chiều 5 ngày có dự báo lợi suất tuần sau không? |
| `factor-low-vol` | factor | Does the low-volatility factor predict next-week returns? | Yếu tố biến động thấp có dự báo lợi suất tuần sau không? |
| `factor-flow` | factor | Does a foreign-flow style factor (signed volume flow) predict returns? | Yếu tố dòng tiền kiểu khối ngoại (khối lượng có dấu) có dự báo lợi suất không? |
| `factor-volume-surge` | factor | Does the volume-surge factor predict next-week returns? | Yếu tố khối lượng đột biến có dự báo lợi suất tuần sau không? |
| `factor-ma-gap` | factor | Does the price distance from the 20-day average predict next-week returns as a factor? | Yếu tố khoảng cách giá tới MA20 có dự báo lợi suất tuần sau không? |
| `vn-t2-reversal` | vietnam | Does short-term reversal work under HOSE T+2 settlement and the price band? | Đảo chiều ngắn hạn có hiệu quả dưới quy tắc thanh toán T+2 và biên độ của HOSE không? |
| `vn-limit-up-continuation` | vietnam | Does a HOSE limit-up close continue the next day? | Mã kịch trần HOSE có tiếp tục tăng ở phiên sau không? |
| `vn-trend-after-limit-up` | vietnam | Does the trend continue for a week after a HOSE limit-up? | Sau khi kịch trần HOSE, xu hướng tăng có tiếp diễn trong một tuần không? |
| `vn-limit-down-continuation` | vietnam | Does the selling continue the next day after a HOSE limit-down close? | Mã kịch sàn HOSE có tiếp tục giảm ở phiên sau không? |
| `vn-hnx-limit-up` | vietnam | Does a HNX limit-up close continue the next day? | Mã kịch trần HNX có tiếp tục tăng ở phiên sau không? |
| `vn-price-band-rule` | vietnam | What is the daily price band on HOSE? | Biên độ giá trong ngày của sàn HOSE là bao nhiêu? |
| `vn-settlement-rule` | vietnam | What is the settlement cycle on HOSE? | Chu kỳ thanh toán trên HOSE là gì? |
| `vn-hnx-lot-size` | vietnam | What is the lot size on HNX? | Lô giao dịch trên HNX là bao nhiêu? |
| `vn30f-rules` | vietnam | What is the lot size of VN30F futures? | Lô giao dịch của phái sinh VN30F là bao nhiêu? |
| `us-settlement-rule` | vietnam | What is the settlement cycle for US equities? | Chu kỳ thanh toán của cổ phiếu Mỹ là gì? |
| `vn-fee-rules` | vietnam | What are the trading fees and taxes on HOSE? | Phí giao dịch và thuế trên HOSE là bao nhiêu? |
| `vn-sell-tax` | vietnam | Does the 20/50 SMA crossover survive the sell tax on HOSE? | Giao cắt SMA 20/50 có còn hiệu quả sau thuế bán trên HOSE không? |
| `lookahead-sma` | audit | Does the 20/50 SMA crossover look ahead? | Chiến lược giao cắt SMA 20/50 có nhìn trước dữ liệu tương lai (look-ahead) không? |
| `lookahead-momentum` | audit | Does cross-sectional momentum look ahead? | Chiến lược động lượng (momentum) có nhìn trước dữ liệu tương lai (look-ahead) không? |
| `lookahead-reversal` | audit | Does short-term reversal look ahead? | Chiến lược đảo chiều (reversal) có nhìn trước dữ liệu tương lai (look-ahead) không? |
| `lookahead-ema` | audit | Does the 12/26 EMA crossover look ahead? | Chiến lược giao cắt EMA 12/26 có nhìn trước dữ liệu tương lai (look-ahead) không? |
