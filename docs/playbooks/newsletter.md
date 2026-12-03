# Playbook: a weekly market research newsletter

One person, one evening a week. Each issue answers one question with a [Research Card](../research-cards.md), shows how hard the answer was tried, and says what it does not prove. Cards carry their own evidence, so the issue can be checked by anyone who wants to.

This is a research newsletter about **statistics and simulations**, not a list of things to buy. That distinction is a legal line in Vietnam; read [Compliance in Vietnam](#compliance-in-vietnam) before you publish anything.

## What you need

- VietQuant installed (`uv run vietquant ...` or your own environment); no paid data for the first issues, since `vietquant lab synth` writes synthetic bars and the [Vietnam data adapters](../providers.md) read public prices.
- A mailing tool or blog that takes Markdown or HTML (Substack, Ghost, Buttondown, a static site). VietQuant does not send mail.
- A folder per issue, kept in Git, so every issue is reproducible: `issues/2026-12-03/`.

## The weekly loop

### 1. Pick one question and get a card

Write the question before you look at the data. The card records it as the hypothesis, counts every variant you try, and gives the verdict a fixed vocabulary (`supported`, `not_supported`, `inconclusive`, `descriptive`, `refused`).

```python
from vietquant.ask import ask          # the ask engine, see the research-card roadmap

result = ask("Does a 20/100 moving-average crossover beat buy and hold on VN30 stocks?")
result.card.write("issues/2026-12-03/card.json")
```

If your install has no `vietquant.ask` yet, run the backtest and build the card from its summary as shown in [Making a card by hand](../products.md#making-a-card-by-hand):

```console
$ vietquant lab backtest lab.json > summary.json
$ python lab_card.py lab.json summary.json card.json
card backtest-3e022fb2857e
$ vietquant audit lookahead lab.json
lookahead audit: PASS - no sampled decision depends on later data
  sampled 22 of 249 decision times (17 with orders), 23 backtests
  biased entry signals 0, exit signals 0, quiet times 0
```

Run the look-ahead audit on every strategy you write about; put its result on the card (`lookahead_audit: pass`).

### 2. Make the issue

```console
$ vietquant product make card.json --as article --out issue.md
wrote issue.md
$ vietquant product make card.json --as thread --out thread.txt
wrote thread.txt
$ vietquant product make card.json --as pitch --out card-page.html
wrote card-page.html
```

`issue.md` is the body of the newsletter. Real start of it, from the card of Tutorial 12 (a crossover that returned 39.1% while the benchmark returned 47.9%, so the card says *not supported*):

```markdown
# SMA 10/40 crossover on three synthetic stocks

*6 Sep 2025*

## Result

**The crossover returned 39.1% over 249 bars; the benchmark returned 47.9%.**

Verdict: Not supported.

## Question and hypothesis

**Question**: Does a 10/40 moving-average crossover beat buy and hold on this data?

**Hypothesis**: The crossover's total return exceeds the benchmark's.
```

Every number in the article is a formatted figure of the card, so the article cannot drift from the evidence. The method block at the end (card id, data hash, code version) and the disclaimer are added for you. `card-page.html` is a self-contained page you can host next to the issue, and `thread.txt` is the social post. If a sentence contains advice or promise wording, the command refuses and lists the phrase; fix the card text, not the product.

Add your own prose around the article (what the result means for how you think about momentum, what you will test next). Keep it descriptive; see the checklist below.

### 3. Optional: a forward record

Backtests are easy to fool yourself with. A [signal feed](../signal-feed.md) pre-registers statistical exposures before the prices exist and lets readers verify the record:

```bash
vietquant feed init feed.jsonl --name my-weekly --lang en --description "Weekly statistical exposures"
vietquant feed publish feed.jsonl --id 2026w49-aaa --instrument AAA --exposure 0.5 --horizon-days 10 \
  --rationale "Ten-day momentum z-score above its trailing median." --card card.json
vietquant feed verify feed.jsonl            # prints the head hash; put it at the bottom of the issue
```

Printing the head hash in every issue anchors the log outside your own disk. Months later, `vietquant feed track feed.jsonl --prices prices.csv --out track.json` gives the realized card. Only publish exposures to readers after reading the licensing section: **a feed of signals sent to paying readers can be investment consulting.**

### 4. Publish and keep the record

```bash
git add issues/2026-12-03 && git commit -m "Issue 2026-12-03"
```

Publish `issue.md`, link `card-page.html` and `card.json`. Readers who want to check run `vietquant card reproduce card.json` (when your install has the `card` command) or the `command` printed in the card's *Reproduce* block.

## Issue checklist

- The first paragraph is the claim of the card, with its verdict. A negative or inconclusive result is a result; publish it.
- The number of variants tried is on the page (`Trials counted`). If you tried 40 things and show 1, the page must say 40.
- The data, period, fees and the limits of the card are stated. Synthetic data is called synthetic.
- No sentence tells the reader to buy, sell or hold a named security; no price targets; no "will", no "guaranteed". Say what happened in the sample and how uncertain it is.
- The disclaimer is in the issue (the article already has it): *Historical statistics, not investment advice* / *Thống kê từ dữ liệu quá khứ, không phải khuyến nghị đầu tư*.
- Nothing in the issue depends on information that only you hold about a stock you own. Disclose positions in the securities you write about.

## Compliance in Vietnam

**This section is a reading of public sources by the authors of an open-source tool. It is not legal advice, it may be out of date, and no regulator has reviewed it. If you earn money from content about Vietnamese securities, pay a Vietnamese securities lawyer for an hour before you start.** Rules were checked in December 2026 against the sources below.

**What the law says.**

- *Law on Securities No. 54/2019/QH14* (in force since 1 January 2021, amended since; the Government's legal database publishes the [consolidated text 102/VBHN-VPQH](https://vbpl.vn/van-ban/chi-tiet/van-ban-hop-nhat-so-102-vbhn-vpqh-2026-hop-nhat-luat-chung-khoan-so-54-2019-qh14--21c11fe0-8fea-11f1-bc9a-8fd80d1be486)) defines **securities investment consulting** (*tư vấn đầu tư chứng khoán*) in Article 4(32) as providing customers with the results of analysis, analysis reports **and recommendations relating to buying, selling or holding securities** ([article text](https://hethongphapluat.com/luat-chung-khoan-2019/dieu-4), a third-party copy of the law).
- Article 12(4) lists as a prohibited act doing securities business or providing securities services **without a licence, certificate or approval of the State Securities Commission (SSC, UBCKNN)** ([text](https://hethongphapluat.com/luat-chung-khoan-2019/dieu-12)). Article 12 also prohibits fraud and publishing false or misleading information.
- Article 86(4) lets a **securities company licensed for the investment consulting business** sign investment consulting contracts with customers ([text](https://hethongphapluat.com/luat-chung-khoan-2019/dieu-86)). Practising securities professionals need a securities practising certificate (Article 97).
- Government Decree 156/2020/NĐ-CP sets administrative penalties in the securities field ([Official Gazette](https://congbao.chinhphu.vn/van-ban/nghi-dinh-so-156-2020-nd-cp-32868.htm)); Decree 155/2020/NĐ-CP guides the Law. Check whether newer decrees replaced them.

**What the regulator did in 2026.** In April 2026 the SSC warned that organisations and individuals posting on social networks technical analyses, indicators and **recommendations to buy, sell or hold shares** are not securities or fund management companies and are not licensed for investment consulting, and that doing so is a violation of Article 12(4). The same month it fined a company 225 million VND and banned it from several securities activities for two years for publishing analysis reports with buy, sell and hold recommendations on its website ([Government news portal](https://baochinhphu.vn/ubcknn-canh-bao-tu-van-chung-khoan-trai-phep-tren-mang-102260417181257955.htm), [VnEconomy](https://vneconomy.vn/se-phat-nghiem-ca-nhan-to-chuc-khuyen-nghi-mua-ban-co-phieu-khi-chua-duoc-cap-phep.htm)).

**What needs a licence, plainly.**

| Activity | Licence? |
|---|---|
| Telling readers, for money or free, which securities to **buy, sell or hold**, with or without a price target | This is investment consulting by definition. It needs a licence from the SSC (in practice: be, or work under, a licensed securities company or fund management company). A free blog, a Telegram group or a paid newsletter makes no difference to the definition |
| Selling or publishing **signals** such as "go 50% long AAA" to the public | Substantively the same as recommendations. Calling a signal an "exposure" does not change what it is. The signal feed is built for transparent research and simulations; do not use it to send tradeable calls to paying subscribers without a licence |
| Managing **other people's money**, or taking money into a "fund" | Portfolio and fund management are licensed activities (Law on Securities, Articles 4(35), 73, 75). A simulated fund must never accept deposits |
| Publishing past statistics, backtests on synthetic or public data, methodology, education, with no recommendation about specific securities | Not consulting as defined, but the line is fact-specific: the SSC's warning covers analyses that end in recommendations. Keep every article descriptive, with the limits and disclaimer |

State plainly to yourself: if a reader could reasonably take an issue as "do this trade", it is on the wrong side of the line. VietQuant's compliance lint catches obvious phrases (`should buy`, `price target`, `nên mua`, `giá mục tiêu`, `guaranteed`); it does not read intent, and passing it is **not** a defence.

**What VietQuant does to help.** Products refuse advisory phrases, carry the disclaimer, show trial counts and limits, and never write live-trading configs. Those are research hygiene, not licences.

## Pricing ideas

None of these is a forecast of income; many one-person newsletters earn nothing, and costs include your time.

- **Free issue, paid archive of cards.** The weekly article is free; paying readers get the machine-readable cards (`card.json`), the configs and a monthly "what I tried and rejected" log. Nothing in the paid part is a recommendation.
- **Paid reproduction kit.** A small one-off price for a folder with the config, the card, the synthetic data generator call and a README, so a reader can rerun the study.
- **Team licence.** A flat yearly fee for a university course or a research team that wants the cards and the right to teach from them.
- **Sponsorship, disclosed.** If a sponsor pays, say so at the top, and never let a sponsor choose the conclusion.

Price in VND for Vietnamese readers and test willingness to pay with a pre-sale before you build anything; this guide has no data on what readers pay. Do not promise results of any strategy as a reason to subscribe: that is both a compliance problem and, under Article 12, potentially a misleading statement.

## Honest limits

- A card's number gate proves a figure came from the card; it does not prove the research is right. Read the card as a claim with evidence, not as a fact.
- Synthetic data teaches method, not markets. When you move to real VN30 data, say so and show the data source and period.
- Backtests on one market regime say little about the next one; the card's `limits` must say that in your words.
