# Learn: a ten-lesson course

`vietquant learn` is a short course in quantitative research with VietQuant and the Vietnamese market, in **Vietnamese (the default) and English**. Each lesson is a concise Markdown page with commands you can run and an exercise set whose numbers are seeded from your student id and graded by VietQuant's own verifier. Everything is local and offline, and the data is synthetic.

| # | Lesson id | Topic |
|---|---|---|
| 1 | `returns` | Returns and compounding |
| 2 | `risk_drawdown` | Risk and drawdown |
| 3 | `sharpe` | The Sharpe ratio and its pitfalls |
| 4 | `lookahead_survivorship` | Look-ahead and survivorship bias |
| 5 | `multiple_testing` | Multiple testing and the deflated Sharpe ratio |
| 6 | `costs_vn_rules` | Costs and Vietnamese market rules (bands, ticks, T+2, fees from `vietquant.markets`) |
| 7 | `backtest_card` | Backtesting with VietQuant and reading a Research Card |
| 8 | `portfolio` | Portfolio construction |
| 9 | `options_basics` | Options basics (and VN30 futures) |
| 10 | `product_compliance` | From research to product, and compliance |

## Use

```bash
vietquant learn list                       # lessons with your progress (Vietnamese)
vietquant learn lesson sharpe --lang en    # print a lesson as Markdown; id or number
vietquant learn exercise returns --student ann
vietquant learn exercise returns 1 --student ann --solution   # worked steps; not counted
vietquant learn submit returns 1 --student ann --answer "12,15%"
vietquant learn submit returns 2 --student ann --answer=-3.2%   # a leading minus needs =
vietquant learn submit returns 3 --student ann --answer-file answer.txt
vietquant learn progress --student ann
```

All commands take `--lang vi|en` and `--dir DIR`; the ones that need a student take `--student` (default `me`). `submit` exits 0 when the answer is correct and 1 otherwise; invalid input exits 2.

## Exercises and grading

- An exercise is one generator of `vietquant.training.tasks` (`vietquant training list` shows them all). Its seed is `sha256(student 0x00 lesson 0x00 number 0x00 generator)` modulo 2³¹, so a student always gets the same questions, different students get different numbers, and the Vietnamese and English versions of a question share the numbers.
- A response is graded by `vietquant.training.verify`: numbers within a stated tolerance (either language's decimal convention, `%`, scale words), choices, JSON objects (partial credit per key) and dates. If the text has no `Final answer:` or `Đáp án:` line, the whole text is read as the final answer.
- A wrong answer shows what was read and why it failed, never the solution. A correct one prints the worked steps.
- `--solution` prints the steps and marks the exercise *revealed*: it no longer counts as done.

## Progress

One file, `progress.json`, in the directory you give with `--dir`, or in `~/.vietquant/learn` when you give none. For each student, lesson and exercise it stores the number of attempts, the best score, and whether the exercise was answered correctly or revealed. There are no timestamps, so equal histories give equal bytes. The file is written atomically, and a damaged file is reported, not reset.

## The lessons are tested

The code blocks in the lessons are executed by the test-suite, in order, in a temporary directory, as a student would run them. A block fenced as `output` right after a code block states what it prints and is compared exactly. Vietnamese lessons are checked to be NFC with full diacritics, and both languages are screened with `compliance_issues` (prose outside code blocks). Lessons ship as package data under `vietquant/learn/lessons/{vi,en}/NN-slug.md`, with a front matter of `id`, `title`, `summary` and `exercises` (a comma-separated list of generator names).

## Honest limits

The exercises check arithmetic and concepts, not judgement. The lessons teach method and the Vietnamese rules built into VietQuant as of late 2026, and simulation results are not live execution. This is education, not investment, tax or legal advice.
