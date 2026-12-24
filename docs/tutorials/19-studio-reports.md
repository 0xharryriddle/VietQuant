---
description: "Build verified bilingual market reports with Studio: a daily report, a myth check, an index history and an independent strategy review."
---

# 19. Publishable market reports with Studio

This tutorial builds the Studio reports (a daily market report, a myth check, an index history and an independent strategy review) on the synthetic demo dataset, then verifies them. Every output below is real output from these commands, and every number in it describes synthetic data, not the Vietnamese market. With your own SSI, DNSE or CSV data the same commands produce real reports; see [Studio](../studio.md) for the data sources, the legal design and the research behind the image formats.

Install the charts extra first (the text and checks work without it):

```bash
pip install \
  "vietquant @ git+https://github.com/0xharryriddle/VietQuant.git@main" \
  "vietquant-agents[studio] @ git+https://github.com/0xharryriddle/VietQuant.git@main#subdirectory=packages/vietquant-agents"
```

## 1. A dataset

```console
$ vietquant studio data demo --out data/demo
wrote data/demo: 60 symbols, 800 sessions (2023-01-03 to 2026-03-23), sha256 d1654928f63c
```

`data/demo` holds `panel.csv`, `indices.csv` and a hash manifest. With your keys in the environment, `vietquant studio data fetch --source ssi --index VN30 --start … --end … --out data/vn30` writes the same layout from SSI FastConnect Data.

## 2. The daily market report

```console
$ vietquant studio market data/demo --out out/market
wrote out/market (43 files)
  article.en.md
  article.vi.md
  caption.en.txt
  caption.vi.txt
  carousel/en/01-cover.jpg
  carousel/en/02-market_map.jpg
  carousel/en/03-contributions.jpg
  carousel/en/04-breadth.jpg
  carousel/en/05-above_ma.jpg
  carousel/en/06-foreign_flow.jpg
  carousel/en/07-sectors.jpg
  carousel/en/08-index_regime.jpg
  carousel/en/09-closing.jpg
  carousel/en/slides.json
  carousel/vi/01-cover.jpg
  carousel/vi/02-market_map.jpg
  carousel/vi/03-contributions.jpg
  carousel/vi/04-breadth.jpg
  carousel/vi/05-above_ma.jpg
  carousel/vi/06-foreign_flow.jpg
  carousel/vi/07-sectors.jpg
  carousel/vi/08-index_regime.jpg
  carousel/vi/09-closing.jpg
  carousel/vi/slides.json
  charts/above_ma.en.png
  charts/above_ma.vi.png
  charts/breadth.en.png
  charts/breadth.vi.png
  charts/contributions.en.png
  charts/contributions.vi.png
  charts/foreign_flow.en.png
  charts/foreign_flow.vi.png
  charts/index_regime.en.png
  charts/index_regime.vi.png
  charts/market_map.en.png
  charts/market_map.vi.png
  charts/sectors.en.png
  charts/sectors.vi.png
  charts/summary.en.png
  charts/summary.vi.png
  facts.json
  thread.en.txt
  thread.vi.txt
```

The report is for the last session in the data (`--date` picks an earlier one; nothing after that day is read). The first posts of `thread.vi.txt`, the X thread:

```text
[1/9] 222/280
[Dữ liệu mô phỏng] Thị trường kiểu Việt Nam, phiên 23/03/2026: VNINDEX đóng cửa 1.083,55 điểm (+1,00% trong ngày, +2,12% sau 5 phiên, +2,72% sau 20 phiên). Số liệu chi tiết bên dưới. [ảnh: summary (vi)] (1/9)
-----
[2/9] 203/280
Độ rộng: 38 mã tăng, 15 mã giảm, 7 mã đứng giá (63,3% số mã tăng). Đóng cửa ở giá trần: HOSE 1, HNX 0, UPCOM 0. Giá sàn: HOSE 0, HNX 0, UPCOM 0. [ảnh: breadth (vi)] [ảnh: market_map (vi)] (2/9)
-----
[3/9] 182/280
Điểm đóng góp (ước tính) vào VNINDEX +10,69 điểm: kéo lên AYZ (+8,09), QOF (+2,69), EHS (+1,15); kéo xuống DCI (-1,94), ECX (-1,58), XZL (-1,44). [ảnh: contributions (vi)] (3/9)
```

Each post is headed with its position and its X weighted length (Vietnamese letters with diacritics count 2), so what you paste fits. `[ảnh: breadth (vi)]` stands for `charts/breadth.vi.png`, the PNG to attach; delete the marker when you post. It is not written `breadth.vi` because X would turn that into a link (`.vi` is a web domain). Because the source is synthetic, the first post starts with "[Dữ liệu mô phỏng]". Index points contributed are estimated from the previous day's capitalisation and scaled to the index's actual change, so they are labelled as estimates everywhere.

### The TikTok carousel

`carousel/vi/` holds the same report as nine 1080×1920 slides, numbered in posting order: a cover with the index move, the market map, points contributed, breadth, trend, foreign flow, sectors, the regime and a closing slide with the method and the disclaimer. Every chart title states its finding, and nothing but a faint brand line sits in the bottom quarter, where TikTok draws its caption bar. `caption.vi.txt` is the post text: the title on the first line, then the description:

```text
[Dữ liệu mô phỏng] VNINDEX +1,00%: 38 mã tăng, 15 mã giảm

[Dữ liệu mô phỏng] Phiên 23/03/2026: VNINDEX đóng cửa 1.083,55 điểm (+1,00%).
38 mã tăng, 15 mã giảm, 7 mã đứng giá.
1 mã đóng cửa giá trần, 0 mã giá sàn.
Giá trị khớp lệnh 2.313,4 tỷ đồng.
Khối ngoại ròng +9,9 tỷ đồng.
Mã đóng góp điểm nhiều nhất (ước tính): AYZ (+8,09 điểm).
Chỉ là thống kê mô tả từ dữ liệu giao dịch. Lưu lại để so sánh với phiên sau.

Thống kê từ dữ liệu quá khứ, không phải khuyến nghị đầu tư.

#chungkhoan #dulieu #VNINDEX
```

<img src="../assets/studio/market_map.vi.jpg" alt="Carousel slide: a market map of the demo stocks sized by matched value and coloured by the day's return, synthetic data" width="40%">

## 3. Verify before you publish

```console
$ vietquant studio verify out/market
OK out/market: hashes, numbers and wording verified
```

`verify` re-hashes every file and re-checks every post, caption and carousel slide: post lengths, the TikTok title and description limits, the slide size, that each number is in `facts.json`, the advisory-phrase lint and the disclaimer. Append "Nên mua ngay." to a post and it exits 1 with a `FAIL` line naming the post.

## 4. A myth check

```console
$ vietquant studio myths
ceiling_follow_through   A stock that closes at the ceiling keeps rising the next session
floor_rebound            A stock that closes at the floor will rebound
foreign_buy_streak       Foreign net buying for 3 sessions in a row lifts the price
golden_cross             A golden cross (MA50 crossing above MA200) signals an uptrend
rsi_oversold             RSI14 below 30 (oversold) means the price will rebound
volume_breakout          Breaking a 20-session high on double the average volume runs further
$ vietquant studio myth data/demo ceiling_follow_through --out out/myth
wrote out/myth (35 files)
  article.en.md
  article.vi.md
  caption.en.txt
  caption.vi.txt
  carousel/en/01-cover.jpg
  carousel/en/02-design.jpg
  carousel/en/03-random.jpg
  carousel/en/04-equity.jpg
  carousel/en/05-yearly.jpg
  carousel/en/06-verdict.jpg
  carousel/en/07-closing.jpg
  carousel/en/slides.json
  carousel/vi/01-cover.jpg
  carousel/vi/02-design.jpg
  carousel/vi/03-random.jpg
  carousel/vi/04-equity.jpg
  carousel/vi/05-yearly.jpg
  carousel/vi/06-verdict.jpg
  carousel/vi/07-closing.jpg
  carousel/vi/slides.json
  charts/equity.en.png
  charts/equity.vi.png
  charts/random.en.png
  charts/random.vi.png
  charts/summary.en.png
  charts/summary.vi.png
  charts/trades.en.png
  charts/trades.vi.png
  charts/yearly.en.png
  charts/yearly.vi.png
  daily.csv
  facts.json
  thread.en.txt
  thread.vi.txt
  trades.csv
$ vietquant studio verify out/myth
OK out/myth: hashes, numbers and wording verified
```

The trade model enters at the next open, counts an open at the ceiling as unfilled, holds at least three sessions because shares settle T+2 (five here), rolls an exit that closes at the floor, and charges commission and sale tax. The core of `thread.en.txt`:

```text
[4/10] 161/280
Full costs: 0.15% to buy, 0.25% to sell (tax included). 640 signals: 620 filled (96.9%), 0 unfilled (open at ceiling), 20 dropped (too close to data end). (4/10)
-----
[5/10] 135/280
Mean net return per trade -0.33%, median -0.40%, hit rate 43.1%. 95% confidence interval: -1.48% to +0.72%. [image: trades (en)] (5/10)
-----
[6/10] 185/280
Versus random entries on the same days, same number of trades (500 draws): random mean -0.41%. Gap +0.08%, permutation p-value 0.723, date-clustered t -1.66. [image: random (en)] (6/10)
-----
[7/10] 159/280
And the literal claim, next close versus the signal day's close? Mean -0.03%, 43.8% of signals rose. Not tradable: T+2 does not let you sell right away. (7/10)
```

The comparison that matters is post 6: the signal's trades against random entries on the same days. A negative mean alone says little when the whole market fell over the same windows. The carousel opens on that contrast: a "belief versus data" cover with the claim on top and the measured result below.

<img src="../assets/studio/random.en.png" alt="Mean return of random same-day entries with the signal's mean marked, synthetic data" width="80%">

Testing several beliefs at once needs a multiple-testing correction. `run_myths` adds Benjamini–Hochberg q-values and counts every myth as a trial in the deflated Sharpe ratio:

```python
from vietquant.studio.panel import MarketDataset
from vietquant.studio.myth import run_myths

dataset = MarketDataset.load("data/demo")
for result in run_myths(dataset, n_random=500, seed=0):
    s = result.stats
    print(f"{result.myth.name:<24} fills={s['fills']:>4} mean={s['mean_net']:+.4f} "
          f"p={s['p_value']:.3f} q={s['q_value']:.3f} {s['verdict']}")
```

```text
ceiling_follow_through   fills= 620 mean=-0.0033 p=0.723 q=0.723 no_evidence
floor_rebound            fills= 598 mean=-0.0036 p=0.104 q=0.599 no_evidence
golden_cross             fills= 118 mean=+0.0064 p=0.499 q=0.599 no_evidence
rsi_oversold             fills=3296 mean=-0.0037 p=0.363 q=0.599 no_evidence
foreign_buy_streak       fills=7415 mean=-0.0047 p=0.275 q=0.599 no_evidence
volume_breakout          fills= 988 mean=-0.0061 p=0.403 q=0.599 no_evidence
```

The demo universe is a random walk with no planted edge, so "no evidence" for all six is the correct answer here: it is a check that the test does not invent effects. On real data the verdicts may differ.

## 5. An index in history

Bilello-style context posts put today's move next to every comparable episode in the index's past:

```console
$ vietquant studio history data/demo --out out/history
wrote out/history (33 files)
  article.en.md
  article.vi.md
  caption.en.txt
  caption.vi.txt
  carousel/en/01-cover.jpg
  carousel/en/02-index.jpg
  carousel/en/03-drawdowns.jpg
  carousel/en/04-moves.jpg
  carousel/en/05-quilt.jpg
  carousel/en/06-yearly.jpg
  carousel/en/07-closing.jpg
  carousel/en/slides.json
  carousel/vi/01-cover.jpg
  carousel/vi/02-index.jpg
  carousel/vi/03-drawdowns.jpg
  carousel/vi/04-moves.jpg
  carousel/vi/05-quilt.jpg
  carousel/vi/06-yearly.jpg
  carousel/vi/07-closing.jpg
  carousel/vi/slides.json
  charts/big_moves.en.png
  charts/big_moves.vi.png
  charts/drawdowns.en.png
  charts/drawdowns.vi.png
  charts/index.en.png
  charts/index.vi.png
  charts/quilt.en.png
  charts/quilt.vi.png
  charts/yearly.en.png
  charts/yearly.vi.png
  facts.json
  thread.en.txt
  thread.vi.txt
```

A drawdown episode runs from a closing peak to the lowest close before the index regains that peak; `--threshold 0.10` lists the episodes of 10% or more, and an episode still open at the as-of day is marked "not recovered". From `thread.en.txt`:

```text
[2/6] 145/280
Deepest: -55.7%, peak 3 Jan 2023, trough 10 May 2024 (334 sessions). The latest (-55.7%) has not regained its old peak. [image: index (en)] (2/6)
-----
[3/6] 169/280
Over 800 sessions: 50.3% closed higher, average +0.01% a session, median +0.03%. Worst day -5.12% (11 Dec 2025), best +5.36% (20 Nov 2024). [image: big_moves (en)] (3/6)
-----
[4/6] 118/280
By month: 47.4% of 38 months closed higher. Best Jan 2026 (+21.4%), worst May 2024 (-15.2%). [image: quilt (en)] (4/6)
```

The synthetic index is far more volatile than the real VN-Index, which is why its single drawdown is so deep; run the same command on a fetched dataset for the real history. The monthly-returns calendar, as a carousel slide:

<img src="../assets/studio/quilt.en.jpg" alt="Carousel slide: monthly returns of the synthetic index by year, red to green, synthetic data" width="40%">

## 6. An independent strategy review

The review takes a trade log or a daily return series. Here the myth's own daily signal portfolio (`daily.csv`) plays the part of a strategy someone wants reviewed, with the six myths above counted as the trials behind it:

```console
$ awk -F, 'NR==1{print "date,return,benchmark";next}{print $1","$3","$4}' out/myth/daily.csv > signal_returns.csv
$ vietquant studio audit --returns signal_returns.csv --data data/demo --n-trials 6 --client "Demo" --out out/review
wrote out/review (13 files)
  article.en.md
  article.vi.md
  charts/card.en.png
  charts/card.vi.png
  charts/drawdown.en.png
  charts/drawdown.vi.png
  charts/equity.en.png
  charts/equity.vi.png
  charts/sharpe_year.en.png
  charts/sharpe_year.vi.png
  facts.json
  thread.en.txt
  thread.vi.txt
$ vietquant studio verify out/review
OK out/review: hashes, numbers and wording verified
```

From `article.en.md`:

```text
> Sharpe -0.08, PSR 44.54%, DSR 7.53% (declared trials: 6); maximum drawdown -56.92%.
```

The article continues with performance against the benchmark, significance, Sharpe by year and by regime, findings, and the method. Given a trade log and `--data`, it also checks each trade against the panel for lot size, price band, T+2 and short sales, and adds cost sensitivity.

## 7. Optional LLM polish

```bash
export VIETQUANT_LLM_BASE_URL=https://api.example.com/v1
export VIETQUANT_LLM_API_KEY=...
export VIETQUANT_LLM_MODEL=...
vietquant studio market data/demo --out out/market-llm --llm
```

The rewrite must pass the same checks as the templates. A rewrite that changes a number or adds advice is discarded, and the template text is kept with a note in `facts.json`. This step was not run for this tutorial.
