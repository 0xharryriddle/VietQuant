---
id: product_compliance
title: From research to product, and compliance
summary: Turn a result into something others can check, and know what you may and may not say.
exercises: management_fee, performance_fee, concept_vn_selling
---
## What you will be able to do

- Package a result as a checkable record rather than a promise.
- Screen text for advisory or promise wording.
- Compute management and performance fees, and know the limits of what this course can say.

## From a backtest to something others can use

A result becomes a product only when someone other than you can check it. The path used in this
course:

1. **Counted trials** and a deflated Sharpe (lesson 5).
2. **A lockbox** opened once on a frozen configuration.
3. **A Research Card** with the question, hypothesis, limits and the command that reruns it
   (lesson 7), published in a registry where others can reproduce it (`docs/registry.md`).
4. **Honest costs** (lesson 6) and a simulation labelled as a simulation.

What users should see is a statistic with its context: "on this data, over this period, the rule
had this Sharpe; 12 variants were tried; here is what it ignores". Not a forecast.

## Screening your own text

`vietquant.studio.textcheck.compliance_issues` flags phrases that read as advice or as a promise,
in Vietnamese and English. It is a filter for obvious problems, not legal review.

```python
from vietquant.studio.textcheck import DISCLAIMER, compliance_issues

bad = "Buy now: guaranteed 30% returns"
good = "The backtest returned 12% over five years; past results do not predict the future."
print("flagged:", compliance_issues(bad, "en"))
print("clean:", compliance_issues(good, "en"))
print(DISCLAIMER["en"])
```

```output
flagged: ["forbidden phrase (en): 'buy now'", "forbidden phrase (en): 'guaranteed'"]
clean: []
Historical statistics, not investment advice.
```

Describe what happened and how uncertain it is. Do not tell a reader what to buy, sell or hold,
and do not promise a return.

## Fees

Fee products are arithmetic you can check. A management fee accrues on assets for the days it
covers (ACT/365 in the exercises); a performance fee applies to gains above the high-water mark
and any hurdle. Both are generated and graded in the exercises below.

## Limits of this course

In Vietnam, giving investment advice and managing money for others are licensed activities under
the securities law, and exchange data has redistribution terms. This course is education about
method, not legal, tax or investment advice; ask a qualified lawyer before offering a product.
Simulation and paper results are not live execution.

Do the exercises: `vietquant learn exercise product_compliance`.
