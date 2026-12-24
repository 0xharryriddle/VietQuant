/*
 * VietQuant Lab dashboard. Vanilla ES2020, canvas 2D charts, raw WebGL for the 3D book.
 * Self-contained: no network, no frameworks. Payload schemas: vietquant/viz/dashboard.py validate_payload.
 *
 * Sections: util/format, scales, Sync + Chart base, TimeChart (+ layer painters), BarChart,
 * MatrixChart, order-book grid + panels (ladder, depth), Surface3D (WebGL), tables/KPIs,
 * backtest app, order-book app (static + live), bootstrap.
 * All timestamps are epoch milliseconds (UTC). Non-finite numbers are gaps, never zeros.
 */
(() => {
'use strict';

// ======================================================================================
// localisation: the English text built below is translated in place when the page language is
// Vietnamese (document.documentElement.lang === 'vi', set by the app). Any other language, or none
// (standalone pages written by the CLI), keeps the English output untouched. Only labels and prose
// change: numbers are always the ones computed.
// ======================================================================================
/** English text -> Vietnamese. `{n}` stands for a computed value; keep whitespace identical to the source. */
const VI = {
  "More metrics": "Th\u00eam ch\u1ec9 s\u1ed1",
  " The study winner\u2019s deflated Sharpe is ": " Sharpe gi\u1ea3m ph\u00e1t c\u1ee7a l\u1ea7n th\u1eed t\u1ed1t nh\u1ea5t trong nghi\u00ean c\u1ee9u l\u00e0 ",
  "No comparable study winner.": "Kh\u00f4ng x\u00e1c \u0111\u1ecbnh \u0111\u01b0\u1ee3c l\u1ea7n th\u1eed t\u1ed1t nh\u1ea5t tr\u00ean c\u00f9ng c\u01a1 s\u1edf.",
  "The holdout was contaminated.": "T\u1eadp gi\u1eef l\u1ea1i \u0111\u00e3 b\u1ecb nhi\u1ec5m.",
  "Trials used holdout data.": "C\u00f3 l\u1ea7n th\u1eed d\u00f9ng d\u1eef li\u1ec7u gi\u1eef l\u1ea1i.",
  "Trials were added after the holdout was opened.": "C\u00f3 l\u1ea7n th\u1eed \u0111\u01b0\u1ee3c th\u00eam sau khi m\u1edf t\u1eadp gi\u1eef l\u1ea1i.",
  "The holdout data changed.": "D\u1eef li\u1ec7u gi\u1eef l\u1ea1i \u0111\u00e3 thay \u0111\u1ed5i.",
  "Another study opened this holdout, or one it cannot be told apart from.": "Nghi\u00ean c\u1ee9u kh\u00e1c \u0111\u00e3 m\u1edf t\u1eadp gi\u1eef l\u1ea1i n\u00e0y, ho\u1eb7c m\u1ed9t t\u1eadp kh\u00f4ng ph\u00e2n bi\u1ec7t \u0111\u01b0\u1ee3c v\u1edbi n\u00f3.",
  "An older record of another study's holdout overlaps these dates without naming its symbols.": "B\u1ea3n ghi c\u0169 v\u1ec1 t\u1eadp gi\u1eef l\u1ea1i c\u1ee7a m\u1ed9t nghi\u00ean c\u1ee9u kh\u00e1c tr\u00f9ng kho\u1ea3ng th\u1eddi gian n\u00e0y nh\u01b0ng kh\u00f4ng ghi m\u00e3.",
  "A holdout run did not finish successfully.": "C\u00f3 l\u1ea7n ki\u1ec3m tra tr\u00ean t\u1eadp gi\u1eef l\u1ea1i kh\u00f4ng ho\u00e0n t\u1ea5t.",
  "The holdout was sealed after trials began.": "T\u1eadp gi\u1eef l\u1ea1i \u0111\u01b0\u1ee3c ni\u00eam phong sau khi b\u1eaft \u0111\u1ea7u th\u1eed.",
  "Trial records are missing or out of sequence.": "Nh\u1eadt k\u00fd th\u1eed nghi\u1ec7m thi\u1ebfu b\u1ea3n ghi ho\u1eb7c sai th\u1ee9 t\u1ef1.",
  "Return frequencies or risk-free assumptions differ.": "T\u1ea7n su\u1ea5t l\u1ee3i su\u1ea5t ho\u1eb7c gi\u1ea3 \u0111\u1ecbnh l\u00e3i su\u1ea5t phi r\u1ee7i ro kh\u00e1c nhau.",
  "No holdout was sealed.": "Ch\u01b0a ni\u00eam phong t\u1eadp gi\u1eef l\u1ea1i.",
  "The seal time relative to the trials is unknown.": "Kh\u00f4ng r\u00f5 t\u1eadp gi\u1eef l\u1ea1i \u0111\u01b0\u1ee3c ni\u00eam phong tr\u01b0\u1edbc hay sau c\u00e1c l\u1ea7n th\u1eed.",
  "Some trials have no timestamps.": "C\u00f3 l\u1ea7n th\u1eed thi\u1ebfu m\u1ed1c th\u1eddi gian.",
  "The return convention is unknown.": "Ch\u01b0a r\u00f5 quy \u01b0\u1edbc t\u00ednh l\u1ee3i su\u1ea5t.",
  "Not all trials share a time grid.": "C\u00e1c l\u1ea7n th\u1eed kh\u00f4ng c\u00f9ng tr\u1ee5c th\u1eddi gian.",
  "Not enough comparable observations.": "Kh\u00f4ng \u0111\u1ee7 quan s\u00e1t c\u00f3 th\u1ec3 so s\u00e1nh.",
  "Some configurations were repeated.": "C\u00f3 c\u1ea5u h\u00ecnh \u0111\u01b0\u1ee3c th\u1eed nhi\u1ec1u l\u1ea7n.",
  "PBO exceeds 50%.": "PBO v\u01b0\u1ee3t 50%.",
  "PBO could not be estimated.": "Kh\u00f4ng \u01b0\u1edbc t\u00ednh \u0111\u01b0\u1ee3c PBO.",
  "The trials' Sharpe ratios vary less than unskilled trials with the same correlations would; they look like a selected subset.": "Sharpe c\u1ee7a c\u00e1c l\u1ea7n th\u1eed dao \u0111\u1ed9ng \u00edt h\u01a1n m\u1ee9c c\u1ee7a c\u00e1c l\u1ea7n th\u1eed kh\u00f4ng c\u00f3 k\u1ef9 n\u0103ng v\u1edbi c\u00f9ng t\u01b0\u01a1ng quan; ch\u00fang gi\u1ed1ng m\u1ed9t t\u1eadp con \u0111\u00e3 \u0111\u01b0\u1ee3c ch\u1ecdn l\u1ecdc.",
  "Some trials were already recorded in another study, so too few trials are counted here.": "C\u00f3 l\u1ea7n th\u1eed \u0111\u00e3 \u0111\u01b0\u1ee3c ghi trong nghi\u00ean c\u1ee9u kh\u00e1c, n\u00ean s\u1ed1 l\u1ea7n th\u1eed \u1edf \u0111\u00e2y b\u1ecb \u0111\u1ebfm thi\u1ebfu.",
  "annualised at {0} periods/year": "quy n\u0103m theo {0} k\u1ef3/n\u0103m",
  "; equal-weight buy-and-hold without costs {0} ": "; mua v\u00e0 n\u1eafm gi\u1eef t\u1ef7 tr\u1ecdng \u0111\u1ec1u kh\u00f4ng ph\u00ed {0} ",
  "lost": "l\u1ed7", "gained": "l\u00e3i", "annualised": "quy n\u0103m", "synthetic": "t\u1ed5ng h\u1ee3p", "{0} instruments": "{0} c\u00f4ng c\u1ee5",
  " (Sharpe {0})": " (Sharpe {0})",
  " (calm)": " (y\u00ean t\u0129nh)",
  " (most severe kept)": " (gi\u1eef c\u00e1c m\u1ee5c nghi\u00eam tr\u1ecdng nh\u1ea5t)",
  " (paired p = ": " (p gh\u00e9p c\u1eb7p = ",
  " (turbulent)": " (bi\u1ebfn \u0111\u1ed9ng m\u1ea1nh)",
  " ({0} as maker)": " ({0} d\u01b0\u1edbi d\u1ea1ng maker)",
  " ({0} group)": " (nh\u00f3m {0})",
  "interval = percentile bootstrap over events": "kho\u1ea3ng = bootstrap ph\u00e2n v\u1ecb tr\u00ean c\u00e1c s\u1ef1 ki\u1ec7n",
  "{0} \u00b7 interval = percentile bootstrap over events": "{0} \u00b7 kho\u1ea3ng = bootstrap ph\u00e2n v\u1ecb tr\u00ean c\u00e1c s\u1ef1 ki\u1ec7n",
  "one bar per offset \u00b7 t-statistics in the tooltip": "m\u1ed7i \u0111\u1ed9 l\u1ec7ch m\u1ed9t n\u1ebfn \u00b7 th\u1ed1ng k\u00ea t n\u1eb1m trong ch\u00fa th\u00edch",
  "{0} \u00b7 one bar per offset \u00b7 t-statistics in the tooltip": "{0} \u00b7 m\u1ed7i \u0111\u1ed9 l\u1ec7ch m\u1ed9t n\u1ebfn \u00b7 th\u1ed1ng k\u00ea t n\u1eb1m trong ch\u00fa th\u00edch",
  "{0} events \u00b7 mean {1} (line) \u00b7 {2} positive": "{0} s\u1ef1 ki\u1ec7n \u00b7 trung b\u00ecnh {1} (\u0111\u01b0\u1eddng) \u00b7 {2} d\u01b0\u01a1ng",
  " UTC": " UTC",
  " after ": " sau ",
  " and a Bonferroni p of ": " v\u00e0 p Bonferroni ",
  " assets.": " t\u00e0i s\u1ea3n.",
  " bars": " n\u1ebfn",
  " bars on average against an indicator lag of ": " n\u1ebfn trung b\u00ecnh so v\u1edbi \u0111\u1ed9 tr\u1ec5 ch\u1ec9 b\u00e1o ",
  " bars sorted into ": " n\u1ebfn \u0111\u01b0\u1ee3c x\u1ebfp v\u00e0o ",
  " bars.": " n\u1ebfn.",
  " before hysteresis); a regime lasts ": " tr\u01b0\u1edbc khi l\u1ecdc tr\u1ec5); m\u1ed9t ch\u1ebf \u0111\u1ed9 k\u00e9o d\u00e0i ",
  " bps": " bps",
  " configurations scored ": " c\u1ea5u h\u00ecnh \u0111\u1ea1t ",
  " episodes each": " t\u1eadp m\u1ed7i t\u00e1c t\u1eed",
  " events": " s\u1ef1 ki\u1ec7n",
  " filled and ": " \u0111\u00e3 kh\u1edbp v\u00e0 ",
  " fills": " l\u1ec7nh kh\u1edbp",
  " folds returned ": " fold cho l\u1ee3i su\u1ea5t ",
  " for the best baseline{0}; the difference of ": " c\u1ee7a \u0111\u01b0\u1eddng c\u01a1 s\u1edf t\u1ed1t nh\u1ea5t{0}; m\u1ee9c ch\u00eanh l\u1ec7ch ",
  " for {0}; it beat the reference in ": " c\u1ee7a {0}; v\u01b0\u1ee3t tham chi\u1ebfu trong ",
  " has the highest Sharpe ratio (": " c\u00f3 t\u1ef7 s\u1ed1 Sharpe cao nh\u1ea5t (",
  " has the lowest in-sample volatility (": " c\u00f3 bi\u1ebfn \u0111\u1ed9ng trong m\u1eabu th\u1ea5p nh\u1ea5t (",
  " is not significant": " kh\u00f4ng c\u00f3 \u00fd ngh\u0129a",
  " is significant": " c\u00f3 \u00fd ngh\u0129a",
  " is untested: one path each, no p-value.": " ch\u01b0a \u0111\u01b0\u1ee3c ki\u1ec3m \u0111\u1ecbnh: m\u1ed7i b\u00ean m\u1ed9t \u0111\u01b0\u1eddng, kh\u00f4ng c\u00f3 p-value.",
  "untested, one path each": "ch\u01b0a ki\u1ec3m \u0111\u1ecbnh, m\u1ed7i b\u00ean m\u1ed9t \u0111\u01b0\u1eddng",
  " learners": " t\u00e1c t\u1eed h\u1ecdc",
  " logged episodes; the best online policy returned ": " t\u1eadp \u0111\u00e3 ghi; ch\u00ednh s\u00e1ch tr\u1ef1c tuy\u1ebfn t\u1ed1t nh\u1ea5t \u0111\u1ea1t ",
  " mean turnover.": ".",
  " of folds.": " s\u1ed1 fold.",
  " of its orders executed at least in part.": " s\u1ed1 l\u1ec7nh c\u1ee7a n\u00f3 \u0111\u01b0\u1ee3c kh\u1edbp \u00edt nh\u1ea5t m\u1ed9t ph\u1ea7n.",
  " of market time; ": " th\u1eddi gian th\u1ecb tr\u01b0\u1eddng; ",
  " on {0} with {1}.": " tr\u00ean {0} v\u1edbi {1}.",
  " orders, ": " l\u1ec7nh, ",
  " out of sample": " ngo\u00e0i m\u1eabu",
  " over ": " trong ",
  " over {0} bars": " tr\u00ean {0} n\u1ebfn",
  " over {0} dates at the {1}-period horizon (t = ": " tr\u00ean {0} ng\u00e0y \u1edf k\u1ef3 h\u1ea1n {1} k\u1ef3 (t = ",
  " per episode over ": " m\u1ed7i t\u1eadp tr\u00ean ",
  " per period, with ": " m\u1ed7i k\u1ef3, v\u1edbi v\u00f2ng quay trung b\u00ecnh ",
  " per test episode against ": " m\u1ed7i t\u1eadp ki\u1ec3m tra so v\u1edbi ",
  " percentile": " ph\u00e2n v\u1ecb",
  " regimes with ": " ch\u1ebf \u0111\u1ed9 v\u1edbi ",
  " rejected": " b\u1ecb t\u1eeb ch\u1ed1i",
  " rolling folds, the agent returned ": " fold cu\u1ed1n chi\u1ebfu, t\u00e1c t\u1eed \u0111\u1ea1t ",
  " stitched out of sample against ": " gh\u00e9p n\u1ed1i ngo\u00e0i m\u1eabu so v\u1edbi ",
  " switches (": " l\u1ea7n chuy\u1ec3n (",
  " the bottom by ": " nh\u00f3m th\u1ea5p nh\u1ea5t ",
  " the lowest volatility (": " c\u00f3 bi\u1ebfn \u0111\u1ed9ng th\u1ea5p nh\u1ea5t (",
  " the most even weights (effective N ": " c\u00f3 t\u1ef7 tr\u1ecdng \u0111\u1ec1u nh\u1ea5t (N hi\u1ec7u d\u1ee5ng ",
  " ticks": " tick",
  " trades moved ": " giao d\u1ecbch \u0111\u00e3 chuy\u1ec3n ",
  " trained for ": " \u0111\u01b0\u1ee3c hu\u1ea5n luy\u1ec7n ",
  " trained together": " \u0111\u01b0\u1ee3c hu\u1ea5n luy\u1ec7n c\u00f9ng nhau",
  " trials scored ": " l\u1ea7n th\u1eed \u0111\u1ea1t ",
  " units at a mean spread of ": " \u0111\u01a1n v\u1ecb v\u1edbi ch\u00eanh l\u1ec7ch gi\u00e1 mua b\u00e1n trung b\u00ecnh ",
  " \u00b7 penalty {0}": " \u00b7 h\u00ecnh ph\u1ea1t {0}",
  ") across ": ") tr\u00ean ",
  ") and ": ") v\u00e0 ",
  "); the top quantile ": "); nh\u00f3m ph\u00e2n v\u1ecb cao nh\u1ea5t ",
  ", at or above the 0.95 threshold of the numerical verdict": ", t\u1eeb ng\u01b0\u1ee1ng 0,95 c\u1ee7a k\u1ebft lu\u1eadn s\u1ed1 tr\u1edf l\u00ean",
  ", below the 0.95 threshold of the numerical verdict": ", d\u01b0\u1edbi ng\u01b0\u1ee1ng 0,95 c\u1ee7a k\u1ebft lu\u1eadn s\u1ed1",
  " Eligibility: ": " M\u1ee9c \u0111\u1ee7 \u0111i\u1ec1u ki\u1ec7n: ",
  ", the average cumulative abnormal return was ": ", l\u1ee3i su\u1ea5t b\u1ea5t th\u01b0\u1eddng l\u0169y k\u1ebf trung b\u00ecnh l\u00e0 ",
  ", with a deflated Sharpe of ": ", v\u1edbi Sharpe gi\u1ea3m ph\u00e1t ",
  ". Offline estimates ": ". C\u00e1c \u01b0\u1edbc l\u01b0\u1ee3ng ngo\u1ea1i tuy\u1ebfn ",
  "; corrected for selection it is ": "; sau khi hi\u1ec7u ch\u1ec9nh ch\u1ecdn l\u1ecdc l\u00e0 ",
  "; the benchmark {0} ": "; ch\u1ec9 s\u1ed1 tham chi\u1ebfu {0} ",
  "; the chosen set ranked at the {0} of its fold\u2019s candidates on average.": "; b\u1ed9 \u0111\u01b0\u1ee3c ch\u1ecdn x\u1ebfp \u1edf m\u1ee9c {0} trong c\u00e1c \u1ee9ng vi\u00ean c\u1ee7a fold, t\u00ednh trung b\u00ecnh.",
  "; the kill switch armed.": "; c\u00f4ng t\u1eafc ng\u1eaft \u0111\u00e3 k\u00edch ho\u1ea1t.",
  "; the market ended with a mean spread of ": "; th\u1ecb tr\u01b0\u1eddng k\u1ebft th\u00fac v\u1edbi ch\u00eanh l\u1ec7ch gi\u00e1 mua b\u00e1n trung b\u00ecnh ",
  "; the market maker made ": "; nh\u00e0 t\u1ea1o l\u1eadp th\u1ecb tr\u01b0\u1eddng \u0111\u1ea1t ",
  "; the probability of backtest overfitting is {0}.": "; x\u00e1c su\u1ea5t overfitting c\u1ee7a backtest l\u00e0 {0}.",
  "< lag": "< \u0111\u1ed9 tr\u1ec5",
  "ACF": "ACF",
  "ACF of returns": "ACF c\u1ee7a l\u1ee3i su\u1ea5t",
  "ACF of |returns|": "ACF c\u1ee7a |l\u1ee3i su\u1ea5t|",
  "ACF(1) returns": "ACF(1) l\u1ee3i su\u1ea5t",
  "ACF(1) |returns|": "ACF(1) |l\u1ee3i su\u1ea5t|",
  "Absolute returns": "L\u1ee3i su\u1ea5t tuy\u1ec7t \u0111\u1ed1i",
  "Acknowledgement latency": "\u0110\u1ed9 tr\u1ec5 x\u00e1c nh\u1eadn",
  "Across {0} assets, ": "Tr\u00ean {0} t\u00e0i s\u1ea3n, ",
  "Action distribution": "Ph\u00e2n ph\u1ed1i h\u00e0nh \u0111\u1ed9ng",
  "Agent": "T\u00e1c t\u1eed",
  "Agent action": "H\u00e0nh \u0111\u1ed9ng c\u1ee7a t\u00e1c t\u1eed",
  "Agent ask": "Gi\u00e1 b\u00e1n c\u1ee7a t\u00e1c t\u1eed",
  "Agent beats": "T\u00e1c t\u1eed v\u01b0\u1ee3t",
  "Agent bid": "Gi\u00e1 mua c\u1ee7a t\u00e1c t\u1eed",
  "Agent minus best baseline": "T\u00e1c t\u1eed tr\u1eeb \u0111\u01b0\u1eddng c\u01a1 s\u1edf t\u1ed1t nh\u1ea5t",
  "Agent test return": "L\u1ee3i su\u1ea5t ki\u1ec3m tra c\u1ee7a t\u00e1c t\u1eed",
  "Agent {0}{1}": "T\u00e1c t\u1eed {0}{1}",
  "Agent \u2212 policy": "T\u00e1c t\u1eed \u2212 ch\u00ednh s\u00e1ch",
  "Aggressor": "B\u00ean ch\u1ee7 \u0111\u1ed9ng",
  "All evaluations": "M\u1ecdi l\u1ea7n \u0111\u00e1nh gi\u00e1",
  "All kinds": "M\u1ecdi lo\u1ea1i",
  "All series": "M\u1ecdi chu\u1ed7i",
  "All severities": "M\u1ecdi m\u1ee9c \u0111\u1ed9",
  "All trials": "M\u1ecdi l\u1ea7n th\u1eed",
  "Allocation": "Ph\u00e2n b\u1ed5",
  "Allocations": "C\u00e1c ph\u00e2n b\u1ed5",
  "Allocations are fitted in sample on the supplied returns: they are not forecasts. Risk contributions are Euler contributions to portfolio volatility. A frontier of CVaR or another scenario measure uses the historical scenarios of the same sample, in per-period units; the volatility frontier is annualised.": "C\u00e1c ph\u00e2n b\u1ed5 \u0111\u01b0\u1ee3c kh\u1edbp trong m\u1eabu tr\u00ean l\u1ee3i su\u1ea5t \u0111\u00e3 cung c\u1ea5p: kh\u00f4ng ph\u1ea3i d\u1ef1 b\u00e1o. \u0110\u00f3ng g\u00f3p r\u1ee7i ro l\u00e0 \u0111\u00f3ng g\u00f3p Euler v\u00e0o bi\u1ebfn \u0111\u1ed9ng danh m\u1ee5c. \u0110\u01b0\u1eddng bi\u00ean theo CVaR ho\u1eb7c th\u01b0\u1edbc \u0111o k\u1ecbch b\u1ea3n kh\u00e1c d\u00f9ng c\u00e1c k\u1ecbch b\u1ea3n l\u1ecbch s\u1eed c\u1ee7a c\u00f9ng m\u1eabu, theo \u0111\u01a1n v\u1ecb m\u1ed7i k\u1ef3; \u0111\u01b0\u1eddng bi\u00ean bi\u1ebfn \u0111\u1ed9ng \u0111\u01b0\u1ee3c quy n\u0103m.",
  "Allocations are fitted in sample on the supplied returns: they are not forecasts. Risk numbers use the historical scenarios of the same sample.": "C\u00e1c ph\u00e2n b\u1ed5 \u0111\u01b0\u1ee3c kh\u1edbp trong m\u1eabu tr\u00ean l\u1ee3i su\u1ea5t \u0111\u00e3 cung c\u1ea5p: kh\u00f4ng ph\u1ea3i d\u1ef1 b\u00e1o. C\u00e1c s\u1ed1 \u0111o r\u1ee7i ro d\u00f9ng k\u1ecbch b\u1ea3n l\u1ecbch s\u1eed c\u1ee7a c\u00f9ng m\u1eabu.",
  "Alpha": "Alpha",
  "Alpha (ann.)": "Alpha (n\u0103m)",
  "Alpha and beta of the factor portfolio": "Alpha v\u00e0 beta c\u1ee7a danh m\u1ee5c nh\u00e2n t\u1ed1",
  "Alpha p": "Alpha p",
  "Alpha t": "Alpha t",
  "Always open": "Lu\u00f4n m\u1edf",
  "Ann. ret": "LS n\u0103m",
  "Ann. return": "L\u1ee3i su\u1ea5t n\u0103m",
  "Ann. vol": "Bi\u1ebfn \u0111\u1ed9ng n\u0103m",
  "Annual returns": "L\u1ee3i su\u1ea5t theo n\u0103m",
  "Annualised Sharpe ratio of the best trial in the study.": "T\u1ef7 s\u1ed1 Sharpe quy n\u0103m c\u1ee7a l\u1ea7n th\u1eed t\u1ed1t nh\u1ea5t trong nghi\u00ean c\u1ee9u.",
  "Any \"discovery\", BH": "B\u1ea5t k\u1ef3 \u201cph\u00e1t hi\u1ec7n\u201d n\u00e0o, theo BH",
  "Any \"discovery\", raw": "B\u1ea5t k\u1ef3 \u201cph\u00e1t hi\u1ec7n\u201d n\u00e0o, th\u00f4",
  "Apr": "Th4",
  "Asset": "T\u00e0i s\u1ea3n",
  "Asset tree": "C\u00e2y t\u00e0i s\u1ea3n",
  "Assets": "T\u00e0i s\u1ea3n",
  "Aug": "Th8",
  "Autocorrelation: direction vs volatility clustering (whole sample, descriptive)": "T\u1ef1 t\u01b0\u01a1ng quan: h\u01b0\u1edbng \u0111i so v\u1edbi t\u1ee5 c\u1ee5m bi\u1ebfn \u0111\u1ed9ng (to\u00e0n m\u1eabu, m\u00f4 t\u1ea3)",
  "Autocorrelation: returns vs absolute returns": "T\u1ef1 t\u01b0\u01a1ng quan: l\u1ee3i su\u1ea5t so v\u1edbi l\u1ee3i su\u1ea5t tuy\u1ec7t \u0111\u1ed1i",
  "Average AR": "AR trung b\u00ecnh",
  "Average abnormal return": "L\u1ee3i su\u1ea5t b\u1ea5t th\u01b0\u1eddng trung b\u00ecnh",
  "Average abnormal return by bar": "L\u1ee3i su\u1ea5t b\u1ea5t th\u01b0\u1eddng trung b\u00ecnh theo n\u1ebfn",
  "Average amount by which the best in-sample resample overstates that config on held-out episodes.": "M\u1ee9c trung b\u00ecnh m\u00e0 m\u1eabu bootstrap trong m\u1eabu t\u1ed1t nh\u1ea5t \u0111\u00e1nh gi\u00e1 qu\u00e1 cao c\u1ea5u h\u00ecnh \u0111\u00f3 tr\u00ean c\u00e1c t\u1eadp gi\u1eef l\u1ea1i.",
  "BH significant": "c\u00f3 \u00fd ngh\u0129a theo BH",
  "Back-tracked": "Truy ng\u01b0\u1ee3c",
  "Bad OHLC": "OHLC sai",
  "Bar": "N\u1ebfn",
  "Bars": "N\u1ebfn",
  "Baselines beaten (of {0})": "\u0110\u01b0\u1eddng c\u01a1 s\u1edf b\u1ecb v\u01b0\u1ee3t (tr\u00ean {0})",
  "Beats random": "V\u01b0\u1ee3t ng\u1eabu nhi\u00ean",
  "Behaviour episode returns": "L\u1ee3i su\u1ea5t c\u00e1c t\u1eadp h\u00e0nh vi",
  "Behaviour mean return": "L\u1ee3i su\u1ea5t trung b\u00ecnh c\u1ee7a h\u00e0nh vi",
  "Behaviour policy": "Ch\u00ednh s\u00e1ch h\u00e0nh vi",
  "Behaviour policy returned ": "Ch\u00ednh s\u00e1ch h\u00e0nh vi \u0111\u1ea1t ",
  "Benchmark": "Ch\u1ec9 s\u1ed1 tham chi\u1ebfu",
  "Best Sharpe": "Sharpe t\u1ed1t nh\u1ea5t",
  "Best baseline ({0})": "\u0110\u01b0\u1eddng c\u01a1 s\u1edf t\u1ed1t nh\u1ea5t ({0})",
  "Best configuration": "C\u1ea5u h\u00ecnh t\u1ed1t nh\u1ea5t",
  "Best of ": "T\u1ed1t nh\u1ea5t trong ",
  "Best online policy": "Ch\u00ednh s\u00e1ch tr\u1ef1c tuy\u1ebfn t\u1ed1t nh\u1ea5t",
  "Best online value": "Gi\u00e1 tr\u1ecb tr\u1ef1c tuy\u1ebfn t\u1ed1t nh\u1ea5t",
  "Best score": "\u0110i\u1ec3m t\u1ed1t nh\u1ea5t",
  "Best score minus the bootstrap optimism: a more honest estimate of what to expect. Empty when the score is not the mean episode return.": "\u0110i\u1ec3m t\u1ed1t nh\u1ea5t tr\u1eeb \u0111i m\u1ee9c l\u1ea1c quan bootstrap: \u01b0\u1edbc l\u01b0\u1ee3ng trung th\u1ef1c h\u01a1n v\u1ec1 \u0111i\u1ec1u c\u00f3 th\u1ec3 k\u1ef3 v\u1ecdng. \u0110\u1ec3 tr\u1ed1ng khi \u0111i\u1ec3m kh\u00f4ng ph\u1ea3i l\u1ee3i su\u1ea5t trung b\u00ecnh m\u1ed7i t\u1eadp.",
  "Best score minus the bootstrap optimism: a more honest estimate of what to expect. Empty here: {0}.": "\u0110i\u1ec3m t\u1ed1t nh\u1ea5t tr\u1eeb \u0111i m\u1ee9c l\u1ea1c quan bootstrap: \u01b0\u1edbc l\u01b0\u1ee3ng trung th\u1ef1c h\u01a1n v\u1ec1 \u0111i\u1ec1u c\u00f3 th\u1ec3 k\u1ef3 v\u1ecdng. \u1ede \u0111\u00e2y \u0111\u1ec3 tr\u1ed1ng: {0}.",
  "the score is not the mean episode return, so the bootstrap optimism (in return units) cannot be subtracted from it": "\u0111i\u1ec3m kh\u00f4ng ph\u1ea3i l\u1ee3i su\u1ea5t trung b\u00ecnh m\u1ed7i t\u1eadp, n\u00ean kh\u00f4ng th\u1ec3 tr\u1eeb m\u1ee9c l\u1ea1c quan bootstrap (theo \u0111\u01a1n v\u1ecb l\u1ee3i su\u1ea5t) kh\u1ecfi n\u00f3",
  "Best sharpe": "Sharpe t\u1ed1t nh\u1ea5t",
  "Best trial Sharpe": "Sharpe c\u1ee7a l\u1ea7n th\u1eed t\u1ed1t nh\u1ea5t",
  "Best {0}": "{0} t\u1ed1t nh\u1ea5t",
  "Beta": "Beta",
  "Beta t": "Beta t",
  "Bonferroni p": "p Bonferroni",
  "Bonferroni p-value": "Gi\u00e1 tr\u1ecb p Bonferroni",
  "Bootstrap optimism": "L\u1ea1c quan bootstrap",
  "Bracket": "Nh\u00f3m",
  "Break": "Ngh\u1ec9",
  "Budget": "Ng\u00e2n s\u00e1ch",
  "Buy": "Mua",
  "Buy volume": "Kh\u1ed1i l\u01b0\u1ee3ng mua",
  "By bar": "Theo n\u1ebfn",
  "CAGR": "CAGR",
  "CAR": "CAR",
  "CAR at bar {0}": "CAR t\u1ea1i n\u1ebfn {0}",
  "CAR at offset {0}": "CAR t\u1ea1i \u0111\u1ed9 l\u1ec7ch {0}",
  "CAR over the window": "CAR trong c\u1eeda s\u1ed5",
  "CAR p-value at offset {0}": "Gi\u00e1 tr\u1ecb p c\u1ee7a CAR t\u1ea1i \u0111\u1ed9 l\u1ec7ch {0}",
  "CAR t": "CAR t",
  "CAR t-statistic at offset {0}": "Th\u1ed1ng k\u00ea t c\u1ee7a CAR t\u1ea1i \u0111\u1ed9 l\u1ec7ch {0}",
  "CI high": "CI cao",
  "CI low": "CI th\u1ea5p",
  "CVaR 95%": "CVaR 95%",
  "Cached": "\u0110\u00e3 l\u01b0u \u0111\u1ec7m",
  "Calmar": "Calmar",
  "Cancel races lost": "H\u1ee7y thua cu\u1ed9c \u0111ua",
  "Cancel rejects": "H\u1ee7y b\u1ecb t\u1eeb ch\u1ed1i",
  "Candidates": "\u1ee8ng vi\u00ean",
  "Chosen parameter by fold": "Tham s\u1ed1 \u0111\u01b0\u1ee3c ch\u1ecdn theo fold",
  "Chosen parameters": "Tham s\u1ed1 \u0111\u01b0\u1ee3c ch\u1ecdn",
  "Closed": "\u0110\u00f3ng c\u1eeda",
  "Closing auction": "Kh\u1edbp l\u1ec7nh \u0111\u00f3ng c\u1eeda",
  "Closures": "Ng\u00e0y ngh\u1ec9",
  "Closures and shortened days": "Ng\u00e0y ngh\u1ec9 v\u00e0 ng\u00e0y r\u00fat ng\u1eafn",
  "Cluster ({0})": "C\u1ee5m ({0})",
  "Clusters cut": "S\u1ed1 c\u1ee5m c\u1eaft",
  "Colour by": "T\u00f4 m\u00e0u theo",
  "Columns": "C\u1ed9t",
  "Commission": "Ph\u00ed m\u00f4i gi\u1edbi",
  "Compare these returns with the full-period numbers; a strategy that only works outside stress has hidden tail risk.": "H\u00e3y so s\u00e1nh c\u00e1c l\u1ee3i su\u1ea5t n\u00e0y v\u1edbi s\u1ed1 li\u1ec7u c\u1ea3 giai \u0111o\u1ea1n; chi\u1ebfn l\u01b0\u1ee3c ch\u1ec9 hi\u1ec7u qu\u1ea3 ngo\u00e0i giai \u0111o\u1ea1n c\u0103ng th\u1eb3ng th\u00ec c\u00f3 r\u1ee7i ro \u0111u\u00f4i b\u1ecb che gi\u1ea5u.",
  "Compare with": "So s\u00e1nh v\u1edbi",
  "Comparison": "So s\u00e1nh",
  "Comparison table": "B\u1ea3ng so s\u00e1nh",
  "Config": "C\u1ea5u h\u00ecnh",
  "Configurations": "C\u1ea5u h\u00ecnh",
  "Cont.": "Li\u00ean t\u1ee5c",
  "Continuous": "Li\u00ean t\u1ee5c",
  "Continuous action, {0} dimension(s):": "H\u00e0nh \u0111\u1ed9ng li\u00ean t\u1ee5c, {0} chi\u1ec1u:",
  "Converged": "H\u1ed9i t\u1ee5",
  "Corrected score": "\u0110i\u1ec3m \u0111\u00e3 hi\u1ec7u ch\u1ec9nh",
  "Correlation": "T\u01b0\u01a1ng quan",
  "Costs": "Chi ph\u00ed",
  "Count": "S\u1ed1 l\u01b0\u1ee3ng",
  "Coverage": "\u0110\u1ed9 ph\u1ee7",
  "Cumulative": "L\u0169y k\u1ebf",
  "Cumulative IC": "IC l\u0169y k\u1ebf",
  "Cumulative abnormal return": "L\u1ee3i su\u1ea5t b\u1ea5t th\u01b0\u1eddng l\u0169y k\u1ebf",
  "Cumulative depth": "\u0110\u1ed9 s\u00e2u l\u0169y k\u1ebf",
  "Cumulative fees": "Ph\u00ed l\u0169y k\u1ebf",
  "Cumulative return by quantile": "L\u1ee3i su\u1ea5t l\u0169y k\u1ebf theo nh\u00f3m ph\u00e2n v\u1ecb",
  "Cumulative reward": "Ph\u1ea7n th\u01b0\u1edfng l\u0169y k\u1ebf",
  "Daily price band": "Bi\u00ean \u0111\u1ed9 gi\u00e1 ng\u00e0y",
  "Daily price band around the reference price": "Bi\u00ean \u0111\u1ed9 gi\u00e1 ng\u00e0y quanh gi\u00e1 tham chi\u1ebfu",
  "Data snooping": "S\u0103n d\u1eef li\u1ec7u",
  "Date": "Ng\u00e0y",
  "Dates": "Ng\u00e0y",
  "Dates > 0": "S\u1ed1 ng\u00e0y > 0",
  "Day": "Th\u1ee9",
  "Dec": "Th12",
  "Decision lag": "\u0110\u1ed9 tr\u1ec5 quy\u1ebft \u0111\u1ecbnh",
  "Deflated Sharpe": "Sharpe gi\u1ea3m ph\u00e1t",
  "Depth": "\u0110\u1ed9 s\u00e2u",
  "Depth imbalance (5 lvl)": "M\u1ea5t c\u00e2n b\u1eb1ng \u0111\u1ed9 s\u00e2u (5 m\u1ee9c)",
  "Detail": "Chi ti\u1ebft",
  "Diagnostic": "Ch\u1ea9n \u0111o\u00e1n",
  "Diff vs {0}": "Ch\u00eanh l\u1ec7ch so v\u1edbi {0}",
  "Dim": "Chi\u1ec1u",
  "Discrete actions ({0}):": "H\u00e0nh \u0111\u1ed9ng r\u1eddi r\u1ea1c ({0}):",
  "Dollar-neutral factor portfolio": "Danh m\u1ee5c nh\u00e2n t\u1ed1 trung h\u00f2a \u0111\u00f4 la",
  "Drawdown": "S\u1ee5t gi\u1ea3m",
  "Duplicates": "Tr\u00f9ng",
  "ESS": "ESS",
  "ESS / episodes; low means a few episodes dominate": "ESS / s\u1ed1 t\u1eadp; th\u1ea5p ngh\u0129a l\u00e0 v\u00e0i t\u1eadp chi ph\u1ed1i",
  "ESS fraction": "T\u1ef7 l\u1ec7 ESS",
  "Early close": "\u0110\u00f3ng c\u1eeda s\u1edbm",
  "Early closes": "Ng\u00e0y \u0111\u00f3ng c\u1eeda s\u1edbm",
  "Effective N": "N hi\u1ec7u d\u1ee5ng",
  "Effective sample size": "C\u1ee1 m\u1eabu hi\u1ec7u d\u1ee5ng",
  "Efficient frontier": "\u0110\u01b0\u1eddng bi\u00ean hi\u1ec7u qu\u1ea3",
  "Efficient frontier ends at {0} expected return, the highest the constraints allow.": "\u0110\u01b0\u1eddng bi\u00ean hi\u1ec7u qu\u1ea3 k\u1ebft th\u00fac \u1edf l\u1ee3i su\u1ea5t k\u1ef3 v\u1ecdng {0}, m\u1ee9c cao nh\u1ea5t m\u00e0 c\u00e1c r\u00e0ng bu\u1ed9c cho ph\u00e9p.",
  "Efficient frontier: {0} of {1} points could not be computed: {2}": "\u0110\u01b0\u1eddng bi\u00ean hi\u1ec7u qu\u1ea3: kh\u00f4ng t\u00ednh \u0111\u01b0\u1ee3c {0} tr\u00ean {1} \u0111i\u1ec3m: {2}",
  "End": "K\u1ebft th\u00fac",
  "Ended at ": "K\u1ebft th\u00fac \u1edf ",
  "Entry": "V\u00e0o l\u1ec7nh",
  "Entry latency": "\u0110\u1ed9 tr\u1ec5 \u0111\u01b0a l\u1ec7nh v\u00e0o",
  "Environment": "M\u00f4i tr\u01b0\u1eddng",
  "Episodes": "S\u1ed1 t\u1eadp",
  "Equity": "V\u1ed1n",
  "Equity: four uses": "V\u1ed1n: b\u1ed1n c\u00e1ch d\u00f9ng",
  "Error": "L\u1ed7i",
  "Errors": "L\u1ed7i",
  "Estimate": "\u01af\u1edbc l\u01b0\u1ee3ng",
  "Estimated policy value": "Gi\u00e1 tr\u1ecb ch\u00ednh s\u00e1ch \u01b0\u1edbc l\u01b0\u1ee3ng",
  "Estimates": "\u01af\u1edbc l\u01b0\u1ee3ng",
  "Estimates table": "B\u1ea3ng \u01b0\u1edbc l\u01b0\u1ee3ng",
  "Evaluated": "\u0110\u00e3 \u0111\u00e1nh gi\u00e1",
  "Evaluations": "L\u1ea7n \u0111\u00e1nh gi\u00e1",
  "Event CAR distribution": "Ph\u00e2n ph\u1ed1i CAR c\u1ee7a s\u1ef1 ki\u1ec7n",
  "Event time (UTC)": "Th\u1eddi \u0111i\u1ec3m s\u1ef1 ki\u1ec7n (UTC)",
  "Events": "S\u1ef1 ki\u1ec7n",
  "Events processed": "S\u1ef1 ki\u1ec7n \u0111\u00e3 x\u1eed l\u00fd",
  "Events skipped": "S\u1ef1 ki\u1ec7n b\u1ecb b\u1ecf qua",
  "Events used": "S\u1ef1 ki\u1ec7n \u0111\u01b0\u1ee3c d\u00f9ng",
  "Excess kurtosis": "\u0110\u1ed9 nh\u1ecdn v\u01b0\u1ee3t",
  "Exit": "Tho\u00e1t l\u1ec7nh",
  "Expected best by luck": "\u0110i\u1ec3m t\u1ed1t nh\u1ea5t k\u1ef3 v\u1ecdng do may m\u1eafn",
  "Mean score of the configurations plus the expected maximum of this many equally skilled ones: a best score near it is what selection among equals produces.": "\u0110i\u1ec3m trung b\u00ecnh c\u1ee7a c\u00e1c c\u1ea5u h\u00ecnh c\u1ed9ng v\u1edbi m\u1ee9c t\u1ed1i \u0111a k\u1ef3 v\u1ecdng c\u1ee7a t\u1eebng \u1ea5y c\u1ea5u h\u00ecnh c\u00f3 k\u1ef9 n\u0103ng ngang nhau: \u0111i\u1ec3m t\u1ed1t nh\u1ea5t g\u1ea7n m\u1ee9c n\u00e0y l\u00e0 \u0111i\u1ec1u vi\u1ec7c ch\u1ecdn gi\u1eefa c\u00e1c c\u1ea5u h\u00ecnh ngang nhau t\u1ea1o ra.",
  "Expected return": "L\u1ee3i su\u1ea5t k\u1ef3 v\u1ecdng",
  "Exposure": "M\u1ee9c ph\u01a1i nhi\u1ec5m",
  "Factor exposures": "M\u1ee9c ph\u01a1i nhi\u1ec5m nh\u00e2n t\u1ed1",
  "Factor risk decomposition": "Ph\u00e2n r\u00e3 r\u1ee7i ro theo nh\u00e2n t\u1ed1",
  "Feb": "Th2",
  "Fee": "Ph\u00ed",
  "Fees": "Ph\u00ed",
  "Fees (negative = rebate)": "Ph\u00ed (\u00e2m = ho\u00e0n ph\u00ed)",
  "Fees paid": "Ph\u00ed \u0111\u00e3 tr\u1ea3",
  "Fill ratio over time": "T\u1ef7 l\u1ec7 kh\u1edbp theo th\u1eddi gian",
  "Filled": "\u0110\u00e3 kh\u1edbp",
  "Fills": "L\u1ec7nh kh\u1edbp",
  "Fills on price": "L\u1ec7nh kh\u1edbp tr\u00ean gi\u00e1",
  "Filter": "B\u1ed9 l\u1ecdc",
  "Final equity": "V\u1ed1n cu\u1ed1i k\u1ef3",
  "First": "\u0110\u1ea7u",
  "Fitting diagnostics": "Ch\u1ea9n \u0111o\u00e1n kh\u1edbp m\u00f4 h\u00ecnh",
  "Fold": "Fold",
  "Fold return vs ref.": "L\u1ee3i su\u1ea5t fold so v\u1edbi tham chi\u1ebfu",
  "Folds": "Fold",
  "Folds beating ref.": "Fold v\u01b0\u1ee3t tham chi\u1ebfu",
  "Folds where it changed": "S\u1ed1 fold c\u00f3 thay \u0111\u1ed5i",
  "Follow": "Theo d\u00f5i",
  "Four uses of regimes: filter, size, adapt, allocate (returns-level, regime lagged)": "B\u1ed1n c\u00e1ch d\u00f9ng ch\u1ebf \u0111\u1ed9: l\u1ecdc, \u0111\u1ecbnh c\u1ee1, th\u00edch \u1ee9ng, ph\u00e2n b\u1ed5 (\u1edf m\u1ee9c l\u1ee3i su\u1ea5t, ch\u1ebf \u0111\u1ed9 tr\u1ec5 m\u1ed9t phi\u00ean)",
  "Frames per second": "Khung h\u00ecnh m\u1ed7i gi\u00e2y",
  "Frames received": "Khung h\u00ecnh \u0111\u00e3 nh\u1eadn",
  "Frequency": "T\u1ea7n su\u1ea5t",
  "Fri": "T6",
  "Gained ": "L\u00e3i ",
  "Gross": "G\u1ed9p",
  "Group": "Nh\u00f3m",
  "Groups": "Nh\u00f3m",
  "HMM parameters": "Tham s\u1ed1 HMM",
  "HMM state probabilities": "X\u00e1c su\u1ea5t tr\u1ea1ng th\u00e1i HMM",
  "HMM transition matrix": "Ma tr\u1eadn chuy\u1ec3n tr\u1ea1ng th\u00e1i HMM",
  "Held": "N\u1eafm gi\u1eef",
  "Hit rate": "T\u1ef7 l\u1ec7 tr\u00fang",
  "Holding period": "Th\u1eddi gian n\u1eafm gi\u1eef",
  "Holding period (days)": "Th\u1eddi gian n\u1eafm gi\u1eef (ng\u00e0y)",
  "Holdout": "Gi\u1eef l\u1ea1i (holdout)",
  "Holdout Sharpe": "Sharpe holdout",
  "Horizon": "K\u1ef3 h\u1ea1n",
  "Hysteresis + min duration": "L\u1ecdc tr\u1ec5 + th\u1eddi l\u01b0\u1ee3ng t\u1ed1i thi\u1ec3u",
  "IC by group": "IC theo nh\u00f3m",
  "IC by horizon": "IC theo k\u1ef3 h\u1ea1n",
  "IC decay by horizon": "IC suy gi\u1ea3m theo k\u1ef3 h\u1ea1n",
  "IC distribution": "Ph\u00e2n ph\u1ed1i IC",
  "IC information ratio": "T\u1ef7 s\u1ed1 th\u00f4ng tin c\u1ee7a IC",
  "IC information ratio, 1-period": "T\u1ef7 s\u1ed1 th\u00f4ng tin IC, 1 k\u1ef3",
  "IC information ratio, {0}-period": "T\u1ef7 s\u1ed1 th\u00f4ng tin IC, {0} k\u1ef3",
  "IC summary": "T\u00f3m t\u1eaft IC",
  "IC t-statistic, 1-period": "Th\u1ed1ng k\u00ea t c\u1ee7a IC, 1 k\u1ef3",
  "IC t-statistic, {0}-period": "Th\u1ed1ng k\u00ea t c\u1ee7a IC, {0} k\u1ef3",
  "IS Sharpe": "Sharpe trong m\u1eabu",
  "Imbalance": "M\u1ea5t c\u00e2n b\u1eb1ng",
  "Importance": "M\u1ee9c quan tr\u1ecdng",
  "In sample, ": "Trong m\u1eabu, ",
  "Indicator correlation": "T\u01b0\u01a1ng quan gi\u1eefa c\u00e1c ch\u1ec9 b\u00e1o",
  "Indicators: causal percentiles and thresholds": "Ch\u1ec9 b\u00e1o: ph\u00e2n v\u1ecb nh\u00e2n qu\u1ea3 v\u00e0 ng\u01b0\u1ee1ng",
  "Individual false positives": "D\u01b0\u01a1ng t\u00ednh gi\u1ea3 t\u1eebng kho\u1ea3ng",
  "Info": "Th\u00f4ng tin",
  "Information coefficient": "H\u1ec7 s\u1ed1 th\u00f4ng tin",
  "Information coefficients are rank correlations between the factor and the forward return across names, computed per date. Quantile returns average the per-date bucket means; they ignore costs, capacity and VN price limits, and the forward returns of horizon h overlap, so neighbouring dates are not independent.": "H\u1ec7 s\u1ed1 th\u00f4ng tin l\u00e0 t\u01b0\u01a1ng quan h\u1ea1ng gi\u1eefa nh\u00e2n t\u1ed1 v\u00e0 l\u1ee3i su\u1ea5t t\u01b0\u01a1ng lai tr\u00ean c\u00e1c m\u00e3, t\u00ednh theo t\u1eebng ng\u00e0y. L\u1ee3i su\u1ea5t theo nh\u00f3m ph\u00e2n v\u1ecb l\u1ea5y trung b\u00ecnh c\u00e1c trung b\u00ecnh nh\u00f3m m\u1ed7i ng\u00e0y; ch\u00fang b\u1ecf qua chi ph\u00ed, s\u1ee9c ch\u1ee9a v\u00e0 bi\u00ean \u0111\u1ed9 gi\u00e1 c\u1ee7a Vi\u1ec7t Nam, v\u00e0 l\u1ee3i su\u1ea5t t\u01b0\u01a1ng lai c\u1ee7a k\u1ef3 h\u1ea1n h ch\u1ed3ng l\u1ea5n nhau, n\u00ean c\u00e1c ng\u00e0y li\u1ec1n k\u1ec1 kh\u00f4ng \u0111\u1ed9c l\u1eadp.",
  "Information ratio": "T\u1ef7 s\u1ed1 th\u00f4ng tin",
  "Instrument": "C\u00f4ng c\u1ee5",
  "Interval, high": "Kho\u1ea3ng, cao",
  "Interval, low": "Kho\u1ea3ng, th\u1ea5p",
  "Invalid": "Kh\u00f4ng h\u1ee3p l\u1ec7",
  "Inventory": "T\u1ed3n kho",
  "Inventory / MTM": "T\u1ed3n kho / MTM",
  "Issues": "V\u1ea5n \u0111\u1ec1",
  "Issues by kind": "V\u1ea5n \u0111\u1ec1 theo lo\u1ea1i",
  "Jan": "Th1",
  "Jul": "Th7",
  "Jump model regimes": "Ch\u1ebf \u0111\u1ed9 theo m\u00f4 h\u00ecnh nh\u1ea3y",
  "Jump model states": "Tr\u1ea1ng th\u00e1i m\u00f4 h\u00ecnh nh\u1ea3y",
  "Jump model transitions": "Chuy\u1ec3n tr\u1ea1ng th\u00e1i c\u1ee7a m\u00f4 h\u00ecnh nh\u1ea3y",
  "Jun": "Th6",
  "Key": "Kh\u00f3a",
  "Key figures": "S\u1ed1 li\u1ec7u ch\u00ednh",
  "Kill switch": "C\u00f4ng t\u1eafc ng\u1eaft",
  "Kind": "Lo\u1ea1i",
  "Kyle R\u00b2": "R\u00b2 Kyle",
  "Kyle \u03bb": "\u03bb Kyle",
  "Largest single weight": "T\u1ef7 tr\u1ecdng \u0111\u01a1n l\u1ebb l\u1edbn nh\u1ea5t",
  "Largest weight": "T\u1ef7 tr\u1ecdng l\u1edbn nh\u1ea5t",
  "Last": "Cu\u1ed1i",
  "Learning curve": "\u0110\u01b0\u1eddng h\u1ecdc",
  "Learning dynamics": "\u0110\u1ed9ng l\u1ef1c h\u1ecdc t\u1eadp",
  "Length": "\u0110\u1ed9 d\u00e0i",
  "Limit": "Gi\u00e1 gi\u1edbi h\u1ea1n",
  "Liquidity": "Thanh kho\u1ea3n",
  "Liquidity heatmap": "B\u1ea3n \u0111\u1ed3 nhi\u1ec7t thanh kho\u1ea3n",
  "Live order book": "S\u1ed5 l\u1ec7nh tr\u1ef1c ti\u1ebfp",
  "Ljung\u2013Box p = {0} \u00b7 orange = outside 95% band": "Ljung\u2013Box p = {0} \u00b7 cam = ngo\u00e0i d\u1ea3i 95%",
  "Log scale": "Thang log",
  "Logged dataset and fitting": "D\u1eef li\u1ec7u \u0111\u00e3 ghi v\u00e0 vi\u1ec7c kh\u1edbp m\u00f4 h\u00ecnh",
  "Logged episodes": "T\u1eadp \u0111\u00e3 ghi",
  "Look-ahead": "Nh\u00ecn tr\u01b0\u1edbc",
  "Look-ahead comparison": "So s\u00e1nh nh\u00ecn tr\u01b0\u1edbc",
  "Look-ahead table": "B\u1ea3ng nh\u00ecn tr\u01b0\u1edbc",
  "Look-ahead traps: why the causal version matters": "B\u1eaby nh\u00ecn tr\u01b0\u1edbc: v\u00ec sao phi\u00ean b\u1ea3n nh\u00e2n qu\u1ea3 quan tr\u1ecdng",
  "Lost ": "L\u1ed7 ",
  "Lot size": "L\u00f4 giao d\u1ecbch",
  "Lowest volatility": "Bi\u1ebfn \u0111\u1ed9ng th\u1ea5p nh\u1ea5t",
  "MAE": "MAE",
  "MAE (R, adverse)": "MAE (R, b\u1ea5t l\u1ee3i)",
  "MAE vs MFE": "MAE so v\u1edbi MFE",
  "MFE": "MFE",
  "Maker P&L": "L\u00e3i l\u1ed7 maker",
  "Maker P&L decomposition": "Ph\u00e2n r\u00e3 l\u00e3i l\u1ed7 c\u1ee7a nh\u00e0 t\u1ea1o l\u1eadp",
  "Maker fills": "L\u1ec7nh kh\u1edbp maker",
  "Maker inventory": "T\u1ed3n kho maker",
  "Mar": "Th3",
  "Max DD": "S\u1ee5t gi\u1ea3m t\u1ed1i \u0111a",
  "Max DD length": "\u0110\u1ed9 d\u00e0i s\u1ee5t gi\u1ea3m t\u1ed1i \u0111a",
  "Max drawdown": "S\u1ee5t gi\u1ea3m t\u1ed1i \u0111a",
  "Max drawdown per fold": "S\u1ee5t gi\u1ea3m t\u1ed1i \u0111a m\u1ed7i fold",
  "May": "Th5",
  "Mean ": "Trung b\u00ecnh ",
  "Mean CAR": "CAR trung b\u00ecnh",
  "Mean IC": "IC trung b\u00ecnh",
  "Mean IC, 1-period": "IC trung b\u00ecnh, 1 k\u1ef3",
  "Mean IC, {0}-period": "IC trung b\u00ecnh, {0} k\u1ef3",
  "Mean R \u00b7 {0} \u00d7 {1}": "R trung b\u00ecnh \u00b7 {0} \u00d7 {1}",
  "Mean Sharpe": "Sharpe trung b\u00ecnh",
  "Mean corr.": "T\u01b0\u01a1ng quan TB",
  "Mean entry latency": "\u0110\u1ed9 tr\u1ec5 \u0111\u01b0a l\u1ec7nh v\u00e0o trung b\u00ecnh",
  "Mean fold return": "L\u1ee3i su\u1ea5t fold trung b\u00ecnh",
  "Mean max DD": "S\u1ee5t gi\u1ea3m t\u1ed1i \u0111a trung b\u00ecnh",
  "Mean queue ahead (lots)": "H\u00e0ng \u0111\u1ee3i ph\u00eda tr\u01b0\u1edbc trung b\u00ecnh (l\u00f4)",
  "Mean response latency": "\u0110\u1ed9 tr\u1ec5 ph\u1ea3n h\u1ed3i trung b\u00ecnh",
  "Mean return": "L\u1ee3i su\u1ea5t trung b\u00ecnh",
  "Mean return by factor quantile": "L\u1ee3i su\u1ea5t trung b\u00ecnh theo nh\u00f3m ph\u00e2n v\u1ecb nh\u00e2n t\u1ed1",
  "Mean return per date": "L\u1ee3i su\u1ea5t trung b\u00ecnh m\u1ed7i ng\u00e0y",
  "Mean score": "\u0110i\u1ec3m trung b\u00ecnh",
  "Mean score by parameter": "\u0110i\u1ec3m trung b\u00ecnh theo tham s\u1ed1",
  "Mean spell": "\u0110\u1ed9 d\u00e0i \u0111\u1ee3t trung b\u00ecnh",
  "Mean spell (bars)": "\u0110\u1ed9 d\u00e0i \u0111\u1ee3t trung b\u00ecnh (n\u1ebfn)",
  "Mean spread": "Ch\u00eanh l\u1ec7ch TB",
  "Mean test return": "L\u1ee3i su\u1ea5t ki\u1ec3m tra trung b\u00ecnh",
  "Mean turnover": "V\u00f2ng quay trung b\u00ecnh",
  "Mean turnover by quantile": "V\u00f2ng quay trung b\u00ecnh theo nh\u00f3m ph\u00e2n v\u1ecb",
  "Median wait to fill": "Th\u1eddi gian ch\u1edd kh\u1edbp trung v\u1ecb",
  "Merge at distance {0}": "H\u1ee3p nh\u1ea5t \u1edf kho\u1ea3ng c\u00e1ch {0}",
  "Message": "Th\u00f4ng \u0111i\u1ec7p",
  "Method": "Ph\u01b0\u01a1ng ph\u00e1p",
  "Metric": "Ch\u1ec9 s\u1ed1",
  "Microprice": "Microprice",
  "Mid": "Gi\u00e1 gi\u1eefa",
  "Min volatility": "Bi\u1ebfn \u0111\u1ed9ng t\u1ed1i thi\u1ec3u",
  "Missing": "Thi\u1ebfu",
  "Mon": "T2",
  "Monthly mean IC": "IC trung b\u00ecnh theo th\u00e1ng",
  "Monthly returns": "L\u1ee3i su\u1ea5t theo th\u00e1ng",
  "Name": "T\u00ean",
  "Net": "R\u00f2ng",
  "No estimator reported an effective sample size.": "Kh\u00f4ng b\u1ed9 \u01b0\u1edbc l\u01b0\u1ee3ng n\u00e0o b\u00e1o c\u00e1o c\u1ee1 m\u1eabu hi\u1ec7u d\u1ee5ng.",
  "No issues found.": "Kh\u00f4ng c\u00f3 v\u1ea5n \u0111\u1ec1 n\u00e0o.",
  "No rows": "Kh\u00f4ng c\u00f3 d\u00f2ng n\u00e0o",
  "Normal": "Chu\u1ea9n",
  "Normal quantile": "Ph\u00e2n v\u1ecb chu\u1ea9n",
  "Note": "L\u01b0u \u00fd",
  "Notes": "Ghi ch\u00fa",
  "Notional": "Gi\u00e1 tr\u1ecb danh ngh\u0129a",
  "Nov": "Th11",
  "OFI": "OFI",
  "OOS Sharpe": "Sharpe ngo\u00e0i m\u1eabu",
  "OOS from": "Ngo\u00e0i m\u1eabu t\u1eeb",
  "OPE ranks like online": "OPE x\u1ebfp h\u1ea1ng gi\u1ed1ng tr\u1ef1c tuy\u1ebfn",
  "Objective": "M\u1ee5c ti\u00eau",
  "Objective by trial": "M\u1ee5c ti\u00eau theo l\u1ea7n th\u1eed",
  "Observation ({0}): {1}": "Quan s\u00e1t ({0}): {1}",
  "Observations": "Quan s\u00e1t",
  "Oct": "Th10",
  "Odd lots": "L\u00f4 l\u1ebb",
  "Off-policy estimates against the online truth": "\u01af\u1edbc l\u01b0\u1ee3ng ngo\u1ea1i ch\u00ednh s\u00e1ch so v\u1edbi gi\u00e1 tr\u1ecb th\u1ef1c tr\u1ef1c tuy\u1ebfn",
  "Off-policy estimators (IS, WIS, PDIS, DR, FQE) re-weight or model logged behaviour data to value other policies; their variance grows with the mismatch between behaviour and target policy, which the effective sample size exposes. The online truth is measured on fresh simulated episodes and is only available because this is a simulator. {0}": "C\u00e1c b\u1ed9 \u01b0\u1edbc l\u01b0\u1ee3ng ngo\u1ea1i ch\u00ednh s\u00e1ch (IS, WIS, PDIS, DR, FQE) \u0111\u00e1nh tr\u1ecdng s\u1ed1 l\u1ea1i ho\u1eb7c m\u00f4 h\u00ecnh h\u00f3a d\u1eef li\u1ec7u h\u00e0nh vi \u0111\u00e3 ghi \u0111\u1ec3 \u0111\u1ecbnh gi\u00e1 c\u00e1c ch\u00ednh s\u00e1ch kh\u00e1c; ph\u01b0\u01a1ng sai c\u1ee7a ch\u00fang t\u0103ng theo m\u1ee9c l\u1ec7ch gi\u1eefa ch\u00ednh s\u00e1ch h\u00e0nh vi v\u00e0 ch\u00ednh s\u00e1ch \u0111\u00edch, \u0111i\u1ec1u m\u00e0 c\u1ee1 m\u1eabu hi\u1ec7u d\u1ee5ng ph\u1ea3n \u00e1nh. Gi\u00e1 tr\u1ecb th\u1ef1c tr\u1ef1c tuy\u1ebfn \u0111\u01b0\u1ee3c \u0111o tr\u00ean c\u00e1c t\u1eadp m\u00f4 ph\u1ecfng m\u1edbi v\u00e0 ch\u1ec9 c\u00f3 \u0111\u01b0\u1ee3c v\u00ec \u0111\u00e2y l\u00e0 tr\u00ecnh m\u00f4 ph\u1ecfng. {0}",
  "One test episode: every policy on the same seed ": "M\u1ed9t t\u1eadp ki\u1ec3m tra: m\u1ecdi ch\u00ednh s\u00e1ch tr\u00ean c\u00f9ng seed ",
  "Open": "M\u1edf",
  "Opening auction": "Kh\u1edbp l\u1ec7nh m\u1edf c\u1eeda",
  "Optimiser": "B\u1ed9 t\u1ed1i \u01b0u",
  "Optimiser weights are fitted in sample on the supplied returns: they are not forecasts. Expected returns are sample means; volatility and returns are annualised.": "T\u1ef7 tr\u1ecdng c\u1ee7a b\u1ed9 t\u1ed1i \u01b0u \u0111\u01b0\u1ee3c kh\u1edbp trong m\u1eabu tr\u00ean l\u1ee3i su\u1ea5t \u0111\u00e3 cung c\u1ea5p: kh\u00f4ng ph\u1ea3i d\u1ef1 b\u00e1o. L\u1ee3i su\u1ea5t k\u1ef3 v\u1ecdng l\u00e0 trung b\u00ecnh m\u1eabu; bi\u1ebfn \u0111\u1ed9ng v\u00e0 l\u1ee3i su\u1ea5t \u0111\u01b0\u1ee3c quy n\u0103m.",
  "Order": "L\u1ec7nh",
  "Order book in 3-D": "S\u1ed5 l\u1ec7nh 3D",
  "Order events by state": "S\u1ef1 ki\u1ec7n l\u1ec7nh theo tr\u1ea1ng th\u00e1i",
  "Order types": "Lo\u1ea1i l\u1ec7nh",
  "Order-flow imbalance": "M\u1ea5t c\u00e2n b\u1eb1ng d\u00f2ng l\u1ec7nh",
  "Orders": "L\u1ec7nh",
  "Orders by final state": "L\u1ec7nh theo tr\u1ea1ng th\u00e1i cu\u1ed1i",
  "Orders submitted": "L\u1ec7nh \u0111\u00e3 g\u1eedi",
  "Orders with a fill": "L\u1ec7nh c\u00f3 kh\u1edbp",
  "Orders, latency and queue": "L\u1ec7nh, \u0111\u1ed9 tr\u1ec5 v\u00e0 h\u00e0ng \u0111\u1ee3i",
  "Other": "Kh\u00e1c",
  "Out of sample: each fold is tested on bars the agent never trained on": "Ngo\u00e0i m\u1eabu: m\u1ed7i fold \u0111\u01b0\u1ee3c ki\u1ec3m tra tr\u00ean c\u00e1c n\u1ebfn m\u00e0 t\u00e1c t\u1eed ch\u01b0a t\u1eebng hu\u1ea5n luy\u1ec7n",
  "Out of sample: same test episodes for every policy": "Ngo\u00e0i m\u1eabu: c\u00f9ng c\u00e1c t\u1eadp ki\u1ec3m tra cho m\u1ecdi ch\u00ednh s\u00e1ch",
  "Out-of-sample Sharpe": "Sharpe ngo\u00e0i m\u1eabu",
  "Out-of-sample max drawdown": "S\u1ee5t gi\u1ea3m t\u1ed1i \u0111a ngo\u00e0i m\u1eabu",
  "Out-of-sample return": "L\u1ee3i su\u1ea5t ngo\u00e0i m\u1eabu",
  "Outliers": "Ngo\u1ea1i l\u1ec7",
  "Over bars {0} to {1} around ": "Tr\u00ean c\u00e1c n\u1ebfn {0} \u0111\u1ebfn {1} quanh ",
  "P&L contribution by symbol": "\u0110\u00f3ng g\u00f3p l\u00e3i l\u1ed7 theo m\u00e3",
  "P(next regime | current regime)": "P(ch\u1ebf \u0111\u1ed9 k\u1ebf ti\u1ebfp | ch\u1ebf \u0111\u1ed9 hi\u1ec7n t\u1ea1i)",
  "P(stay)": "P(\u1edf l\u1ea1i)",
  "P(to | from)": "P(\u0111\u1ebfn | t\u1eeb)",
  "P(true Sharpe > 0) {0}; not deflated.": "P(Sharpe th\u1eadt > 0) {0}; ch\u01b0a gi\u1ea3m ph\u00e1t.",
  "PSR (SR > 0)": "PSR (SR > 0)",
  "PSR deflated for the number of configurations tried; below about 0.95 the result is not distinguishable from luck.{0}": "PSR \u0111\u01b0\u1ee3c gi\u1ea3m ph\u00e1t theo s\u1ed1 c\u1ea5u h\u00ecnh \u0111\u00e3 th\u1eed; d\u01b0\u1edbi kho\u1ea3ng 0,95 th\u00ec k\u1ebft qu\u1ea3 kh\u00f4ng ph\u00e2n bi\u1ec7t \u0111\u01b0\u1ee3c v\u1edbi may m\u1eafn.{0}",
  "Computed on raw returns: not meaningful for cost-type objectives with negative returns.": "T\u00ednh tr\u00ean l\u1ee3i su\u1ea5t th\u00f4: kh\u00f4ng c\u00f3 \u00fd ngh\u0129a v\u1edbi m\u1ee5c ti\u00eau d\u1ea1ng chi ph\u00ed c\u00f3 l\u1ee3i su\u1ea5t \u00e2m.",
  "Paired p-value": "Gi\u00e1 tr\u1ecb p gh\u00e9p c\u1eb7p",
  "Paired p-value against the reference policy, multiplied by the number of configurations.": "Gi\u00e1 tr\u1ecb p gh\u00e9p c\u1eb7p so v\u1edbi ch\u00ednh s\u00e1ch tham chi\u1ebfu, nh\u00e2n v\u1edbi s\u1ed1 c\u1ea5u h\u00ecnh.",
  "Parallel coordinates": "T\u1ecda \u0111\u1ed9 song song",
  "Parameter": "Tham s\u1ed1",
  "Parameter importance": "M\u1ee9c quan tr\u1ecdng c\u1ee7a tham s\u1ed1",
  "Parameter stability": "\u0110\u1ed9 \u1ed5n \u0111\u1ecbnh tham s\u1ed1",
  "Parameters": "Tham s\u1ed1",
  "Parameters were chosen by searching the same history the scores are measured on: the best score is optimistic. Read the deflated Sharpe, the probability of backtest overfitting and the walk-forward result before trusting it.": "Tham s\u1ed1 \u0111\u01b0\u1ee3c ch\u1ecdn b\u1eb1ng c\u00e1ch t\u00ecm ki\u1ebfm tr\u00ean ch\u00ednh ph\u1ea7n l\u1ecbch s\u1eed d\u00f9ng \u0111\u1ec3 \u0111o \u0111i\u1ec3m: \u0111i\u1ec3m t\u1ed1t nh\u1ea5t l\u00e0 l\u1ea1c quan. H\u00e3y \u0111\u1ecdc Sharpe gi\u1ea3m ph\u00e1t, x\u00e1c su\u1ea5t overfitting c\u1ee7a backtest v\u00e0 k\u1ebft qu\u1ea3 walk-forward tr\u01b0\u1edbc khi tin n\u00f3.",
  "Pause": "T\u1ea1m d\u1eebng",
  "Peak": "\u0110\u1ec9nh",
  "Peak position": "V\u1ecb th\u1ebf \u0111\u1ec9nh",
  "Pearson": "Pearson",
  "Pearson, complete pairs": "Pearson, c\u00e1c c\u1eb7p \u0111\u1ea7y \u0111\u1ee7",
  "Per-episode Sharpe ratio {0}.": "T\u1ef7 s\u1ed1 Sharpe m\u1ed7i t\u1eadp {0}.",
  "Per-episode test returns": "L\u1ee3i su\u1ea5t ki\u1ec3m tra t\u1eebng t\u1eadp",
  "Per-period Sharpe the best of that many unskilled trials would reach.": "Sharpe theo k\u1ef3 m\u00e0 l\u1ea7n th\u1eed t\u1ed1t nh\u1ea5t trong ch\u1eebng \u1ea5y l\u1ea7n th\u1eed kh\u00f4ng c\u00f3 k\u1ef9 n\u0103ng s\u1ebd \u0111\u1ea1t.",
  "Per-symbol quality": "Ch\u1ea5t l\u01b0\u1ee3ng theo m\u00e3",
  "Percentile": "Ph\u00e2n v\u1ecb",
  "Performance by regime: returns earned under the regime known at the previous close": "Hi\u1ec7u qu\u1ea3 theo ch\u1ebf \u0111\u1ed9: l\u1ee3i su\u1ea5t ki\u1ebfm \u0111\u01b0\u1ee3c d\u01b0\u1edbi ch\u1ebf \u0111\u1ed9 \u0111\u00e3 bi\u1ebft t\u1ea1i phi\u00ean \u0111\u00f3ng c\u1eeda tr\u01b0\u1edbc",
  "Persistence: do regimes outlast the indicator lag?": "\u0110\u1ed9 b\u1ec1n: c\u00e1c ch\u1ebf \u0111\u1ed9 c\u00f3 k\u00e9o d\u00e0i h\u01a1n \u0111\u1ed9 tr\u1ec5 ch\u1ec9 b\u00e1o kh\u00f4ng?",
  "Picking the best of many noisy scores is optimistic by construction. Parameter importance counts one-parameter effects only: two parameters that matter together can both look unimportant. The deflated Sharpe compares the winner with the best of as many unskilled trials as the study recorded; walk-forward scores are the honest ones, because no test bar influenced the choice.": "Ch\u1ecdn \u0111i\u1ec3m t\u1ed1t nh\u1ea5t trong nhi\u1ec1u \u0111i\u1ec3m nhi\u1ec5u v\u1ed1n \u0111\u00e3 l\u1ea1c quan. M\u1ee9c quan tr\u1ecdng c\u1ee7a tham s\u1ed1 ch\u1ec9 \u0111\u1ebfm hi\u1ec7u \u1ee9ng t\u1eebng tham s\u1ed1 ri\u00eang l\u1ebb: hai tham s\u1ed1 quan tr\u1ecdng khi \u0111i c\u00f9ng nhau c\u00f3 th\u1ec3 \u0111\u1ec1u tr\u00f4ng kh\u00f4ng quan tr\u1ecdng. Sharpe gi\u1ea3m ph\u00e1t so s\u00e1nh b\u00ean th\u1eafng v\u1edbi l\u1ea7n th\u1eed t\u1ed1t nh\u1ea5t trong ch\u1eebng \u1ea5y l\u1ea7n th\u1eed kh\u00f4ng c\u00f3 k\u1ef9 n\u0103ng nh\u01b0 nghi\u00ean c\u1ee9u \u0111\u00e3 ghi; \u0111i\u1ec3m walk-forward l\u00e0 \u0111i\u1ec3m trung th\u1ef1c, v\u00ec kh\u00f4ng n\u1ebfn ki\u1ec3m tra n\u00e0o \u1ea3nh h\u01b0\u1edfng \u0111\u1ebfn l\u1ef1a ch\u1ecdn.",
  "Picking the maximum of many noisy scores is optimistic by construction: the more configurations you try, the larger the part of the winner\u2019s score that is luck. The report compares the winner with what {0} equally skilled configurations would produce (expected best by luck), measures the optimism by bootstrap, and deflates the Sharpe ratio and the p-value for the number of trials. Scores at different budgets (hyperband rungs) are not directly comparable. Treat a corrected score far below the best score, a DSR below 0.95 or a large Bonferroni p-value as a sign the search found noise.": "Ch\u1ecdn gi\u00e1 tr\u1ecb l\u1edbn nh\u1ea5t trong nhi\u1ec1u \u0111i\u1ec3m nhi\u1ec5u v\u1ed1n \u0111\u00e3 l\u1ea1c quan: c\u00e0ng th\u1eed nhi\u1ec1u c\u1ea5u h\u00ecnh th\u00ec ph\u1ea7n \u0111i\u1ec3m c\u1ee7a b\u00ean th\u1eafng do may m\u1eafn c\u00e0ng l\u1edbn. B\u00e1o c\u00e1o so s\u00e1nh b\u00ean th\u1eafng v\u1edbi k\u1ebft qu\u1ea3 m\u00e0 {0} c\u1ea5u h\u00ecnh c\u00f3 k\u1ef9 n\u0103ng ngang nhau s\u1ebd t\u1ea1o ra (\u0111i\u1ec3m t\u1ed1t nh\u1ea5t k\u1ef3 v\u1ecdng do may m\u1eafn), \u0111o m\u1ee9c l\u1ea1c quan b\u1eb1ng bootstrap, v\u00e0 gi\u1ea3m ph\u00e1t t\u1ef7 s\u1ed1 Sharpe c\u00f9ng gi\u00e1 tr\u1ecb p theo s\u1ed1 l\u1ea7n th\u1eed. \u0110i\u1ec3m \u1edf c\u00e1c ng\u00e2n s\u00e1ch kh\u00e1c nhau (b\u1eadc hyperband) kh\u00f4ng so s\u00e1nh tr\u1ef1c ti\u1ebfp \u0111\u01b0\u1ee3c. H\u00e3y xem \u0111i\u1ec3m \u0111\u00e3 hi\u1ec7u ch\u1ec9nh th\u1ea5p h\u01a1n nhi\u1ec1u \u0111i\u1ec3m t\u1ed1t nh\u1ea5t, DSR d\u01b0\u1edbi 0,95 ho\u1eb7c gi\u00e1 tr\u1ecb p Bonferroni l\u1edbn l\u00e0 d\u1ea5u hi\u1ec7u vi\u1ec7c t\u00ecm ki\u1ebfm ch\u1ec9 b\u1eaft \u0111\u01b0\u1ee3c nhi\u1ec5u.",
  "Play": "Ph\u00e1t",
  "PnL": "L\u00e3i l\u1ed7",
  "Policies": "Ch\u00ednh s\u00e1ch",
  "Policies compared": "Ch\u00ednh s\u00e1ch \u0111\u01b0\u1ee3c so s\u00e1nh",
  "Policy": "Ch\u00ednh s\u00e1ch",
  "Portfolios": "Danh m\u1ee5c",
  "Position": "V\u1ecb th\u1ebf",
  "Positions": "V\u1ecb th\u1ebf",
  "Positions are rebuilt from fills starting flat; quantities and prices are shown as floating-point numbers for plotting, the runtime itself accounts in exact decimals.": "V\u1ecb th\u1ebf \u0111\u01b0\u1ee3c d\u1ef1ng l\u1ea1i t\u1eeb c\u00e1c l\u1ec7nh kh\u1edbp, b\u1eaft \u0111\u1ea7u t\u1eeb tr\u1ea1ng th\u00e1i ph\u1eb3ng; s\u1ed1 l\u01b0\u1ee3ng v\u00e0 gi\u00e1 hi\u1ec3n th\u1ecb d\u1ea1ng s\u1ed1 th\u1ef1c \u0111\u1ec3 v\u1ebd bi\u1ec3u \u0111\u1ed3, c\u00f2n runtime t\u1ef1 h\u1ea1ch to\u00e1n b\u1eb1ng s\u1ed1 th\u1eadp ph\u00e2n ch\u00ednh x\u00e1c.",
  "Post": "Sau",
  "Post-close": "Sau gi\u1edd \u0111\u00f3ng c\u1eeda",
  "Pre": "Tr\u01b0\u1edbc",
  "Pre-open": "Tr\u01b0\u1edbc gi\u1edd m\u1edf c\u1eeda",
  "Price": "Gi\u00e1",
  "Price and fills": "Gi\u00e1 v\u00e0 l\u1ec7nh kh\u1edbp",
  "Price and regimes": "Gi\u00e1 v\u00e0 ch\u1ebf \u0111\u1ed9",
  "Price ladder": "B\u1eadc gi\u00e1",
  "Price, volume and issues": "Gi\u00e1, kh\u1ed1i l\u01b0\u1ee3ng v\u00e0 v\u1ea5n \u0111\u1ec1",
  "Prob. Sharpe > 0": "X\u00e1c su\u1ea5t Sharpe > 0",
  "Prob. of overfitting": "X\u00e1c su\u1ea5t overfitting",
  "Probability of overfitting": "X\u00e1c su\u1ea5t overfitting",
  "Probability that the best trial\u2019s true Sharpe beats the best of {0} unskilled trials; below about 0.95 it is not distinguishable from luck.": "X\u00e1c su\u1ea5t \u0111\u1ec3 Sharpe th\u1eadt c\u1ee7a l\u1ea7n th\u1eed t\u1ed1t nh\u1ea5t v\u01b0\u1ee3t l\u1ea7n th\u1eed t\u1ed1t nh\u1ea5t trong {0} l\u1ea7n th\u1eed kh\u00f4ng c\u00f3 k\u1ef9 n\u0103ng; d\u01b0\u1edbi kho\u1ea3ng 0,95 th\u00ec kh\u00f4ng ph\u00e2n bi\u1ec7t \u0111\u01b0\u1ee3c v\u1edbi may m\u1eafn.",
  "Profit and loss": "L\u00e3i v\u00e0 l\u1ed7",
  "Profit factor": "H\u1ec7 s\u1ed1 l\u1ee3i nhu\u1eadn",
  "QQ plot vs normal": "Bi\u1ec3u \u0111\u1ed3 QQ so v\u1edbi ph\u00e2n ph\u1ed1i chu\u1ea9n",
  "Quality score": "\u0110i\u1ec3m ch\u1ea5t l\u01b0\u1ee3ng",
  "Quantile": "Ph\u00e2n v\u1ecb",
  "Quantile mean returns": "L\u1ee3i su\u1ea5t trung b\u00ecnh theo nh\u00f3m",
  "Quantity": "S\u1ed1 l\u01b0\u1ee3ng",
  "Queue ahead on arrival": "H\u00e0ng \u0111\u1ee3i ph\u00eda tr\u01b0\u1edbc khi \u0111\u1ebfn",
  "Q{0} minus Q1 \u00b7 Newey-West standard error with horizon \u2212 1 lags": "Q{0} tr\u1eeb Q1 \u00b7 sai s\u1ed1 chu\u1ea9n Newey-West v\u1edbi \u0111\u1ed9 tr\u1ec5 k\u1ef3 h\u1ea1n \u2212 1",
  "Q{0} minus Q1, per {1}-period return": "Q{0} tr\u1eeb Q1, tr\u00ean l\u1ee3i su\u1ea5t {1} k\u1ef3",
  "R by indicator bin": "R theo t\u1eebng kho\u1ea3ng ch\u1ec9 b\u00e1o",
  "R-multiple vs indicator": "B\u1ed9i s\u1ed1 R so v\u1edbi ch\u1ec9 b\u00e1o",
  "Random filters": "B\u1ed9 l\u1ecdc ng\u1eabu nhi\u00ean",
  "Random p-value": "Gi\u00e1 tr\u1ecb p ng\u1eabu nhi\u00ean",
  "Random-filter benchmark": "Chu\u1ea9n so s\u00e1nh b\u1ed9 l\u1ecdc ng\u1eabu nhi\u00ean",
  "Range": "Kho\u1ea3ng",
  "Rank IC averaged ": "IC h\u1ea1ng trung b\u00ecnh ",
  "Rank IC by date": "IC h\u1ea1ng theo ng\u00e0y",
  "Rank autocorrelation": "T\u1ef1 t\u01b0\u01a1ng quan h\u1ea1ng",
  "Rank correlations and quantile returns are measured on the supplied panel: they are not tradable returns (no costs, no capacity, no price-limit constraints).": "T\u01b0\u01a1ng quan h\u1ea1ng v\u00e0 l\u1ee3i su\u1ea5t theo nh\u00f3m ph\u00e2n v\u1ecb \u0111\u01b0\u1ee3c \u0111o tr\u00ean b\u1ea3ng d\u1eef li\u1ec7u \u0111\u00e3 cung c\u1ea5p: \u0111\u00e2y kh\u00f4ng ph\u1ea3i l\u1ee3i su\u1ea5t giao d\u1ecbch \u0111\u01b0\u1ee3c (kh\u00f4ng c\u00f3 chi ph\u00ed, s\u1ee9c ch\u1ee9a hay r\u00e0ng bu\u1ed9c bi\u00ean \u0111\u1ed9 gi\u00e1).",
  "Raw discoveries / trial": "Ph\u00e1t hi\u1ec7n th\u00f4 / l\u1ea7n th\u1eed",
  "Reading": "Di\u1ec5n gi\u1ea3i",
  "Realized volatility (session)": "Bi\u1ebfn \u0111\u1ed9ng th\u1ef1c hi\u1ec7n (phi\u00ean)",
  "Reason": "L\u00fd do",
  "Recovered": "Ph\u1ee5c h\u1ed3i",
  "Reference return": "L\u1ee3i su\u1ea5t tham chi\u1ebfu",
  "Reference {0} {1} trades on a {2} tick; buy limits round down and sell limits round up to the grid.": "Gi\u00e1 tham chi\u1ebfu {0} {1} giao d\u1ecbch v\u1edbi b\u01b0\u1edbc gi\u00e1 {2}; l\u1ec7nh mua gi\u1edbi h\u1ea1n l\u00e0m tr\u00f2n xu\u1ed1ng v\u00e0 l\u1ec7nh b\u00e1n gi\u1edbi h\u1ea1n l\u00e0m tr\u00f2n l\u00ean theo l\u01b0\u1edbi gi\u00e1.",
  "Regime": "Ch\u1ebf \u0111\u1ed9",
  "Regular": "Th\u01b0\u1eddng",
  "Rejected": "B\u1ecb t\u1eeb ch\u1ed1i",
  "Replay speed": "T\u1ed1c \u0111\u1ed9 ph\u00e1t l\u1ea1i",
  "Reset view": "\u0110\u1eb7t l\u1ea1i g\u00f3c nh\u00ecn",
  "Resting orders": "L\u1ec7nh \u0111ang ch\u1edd",
  "Resting orders that filled": "L\u1ec7nh ch\u1edd \u0111\u00e3 kh\u1edbp",
  "Retrained on ": "Hu\u1ea5n luy\u1ec7n l\u1ea1i tr\u00ean ",
  "Return": "L\u1ee3i su\u1ea5t",
  "Return correlation": "T\u01b0\u01a1ng quan l\u1ee3i su\u1ea5t",
  "Return distribution": "Ph\u00e2n ph\u1ed1i l\u1ee3i su\u1ea5t",
  "Return distribution vs normal": "Ph\u00e2n ph\u1ed1i l\u1ee3i su\u1ea5t so v\u1edbi ph\u00e2n ph\u1ed1i chu\u1ea9n",
  "Return kurtosis": "\u0110\u1ed9 nh\u1ecdn l\u1ee3i su\u1ea5t",
  "Return on initial cash": "L\u1ee3i su\u1ea5t tr\u00ean ti\u1ec1n m\u1eb7t ban \u0111\u1ea7u",
  "Return per fold": "L\u1ee3i su\u1ea5t m\u1ed7i fold",
  "Returns": "L\u1ee3i su\u1ea5t",
  "Risk and operational events": "S\u1ef1 ki\u1ec7n r\u1ee7i ro v\u00e0 v\u1eadn h\u00e0nh",
  "Risk and return": "R\u1ee7i ro v\u00e0 l\u1ee3i su\u1ea5t",
  "Risk contributions": "\u0110\u00f3ng g\u00f3p r\u1ee7i ro",
  "Risk measure": "Th\u01b0\u1edbc \u0111o r\u1ee7i ro",
  "Risk share": "T\u1ef7 l\u1ec7 r\u1ee7i ro",
  "Rolling Sharpe": "Sharpe cu\u1ed1n chi\u1ebfu",
  "Rolling beta to benchmark": "Beta cu\u1ed1n chi\u1ebfu so v\u1edbi ch\u1ec9 s\u1ed1 tham chi\u1ebfu",
  "Rolling correlation to benchmark": "T\u01b0\u01a1ng quan cu\u1ed1n chi\u1ebfu v\u1edbi ch\u1ec9 s\u1ed1 tham chi\u1ebfu",
  "Rolling volatility": "Bi\u1ebfn \u0111\u1ed9ng cu\u1ed1n chi\u1ebfu",
  "Rotate": "Xoay",
  "Round trips": "V\u00f2ng giao d\u1ecbch",
  "Rows": "D\u00f2ng",
  "Run statistics": "Th\u1ed1ng k\u00ea l\u1ea7n ch\u1ea1y",
  "Rung": "B\u1eadc",
  "Sample": "M\u1eabu",
  "Sampler": "B\u1ed9 l\u1ea5y m\u1eabu",
  "Sat": "T7",
  "Scan many bins and something always looks significant. Benjamini\u2013Hochberg keeps the false-discovery rate near its nominal level.": "Qu\u00e9t \u0111\u1ee7 nhi\u1ec1u kho\u1ea3ng th\u00ec l\u00fac n\u00e0o c\u0169ng c\u00f3 c\u00e1i tr\u00f4ng c\u00f3 \u00fd ngh\u0129a. Benjamini\u2013Hochberg gi\u1eef t\u1ef7 l\u1ec7 ph\u00e1t hi\u1ec7n sai g\u1ea7n m\u1ee9c danh ngh\u0129a.",
  "Score": "\u0110i\u1ec3m",
  "Score by budget": "\u0110i\u1ec3m theo ng\u00e2n s\u00e1ch",
  "Score distribution": "Ph\u00e2n ph\u1ed1i \u0111i\u1ec3m",
  "Score vs budget": "\u0110i\u1ec3m so v\u1edbi ng\u00e2n s\u00e1ch",
  "Seconds": "Gi\u00e2y",
  "Selection bias: how much of the winning score is luck?": "Thi\u00ean l\u1ec7ch ch\u1ecdn l\u1ecdc: bao nhi\u00eau ph\u1ea7n \u0111i\u1ec3m th\u1eafng l\u00e0 do may m\u1eafn?",
  "Selection percentile": "Ph\u00e2n v\u1ecb ch\u1ecdn l\u1ecdc",
  "Selection percentile by fold": "Ph\u00e2n v\u1ecb ch\u1ecdn l\u1ecdc theo fold",
  "Selection-bias report": "B\u00e1o c\u00e1o thi\u00ean l\u1ec7ch ch\u1ecdn l\u1ecdc",
  "Sell": "B\u00e1n",
  "Sell before settlement": "B\u00e1n tr\u01b0\u1edbc khi thanh to\u00e1n",
  "Sell tax": "Thu\u1ebf b\u00e1n",
  "Sell volume": "Kh\u1ed1i l\u01b0\u1ee3ng b\u00e1n",
  "Sep": "Th9",
  "Series": "Chu\u1ed7i",
  "Session phases": "C\u00e1c pha phi\u00ean",
  "Session phases through the trading day": "C\u00e1c pha phi\u00ean trong ng\u00e0y giao d\u1ecbch",
  "Settlement (T+n)": "Thanh to\u00e1n (T+n)",
  "Severity": "M\u1ee9c \u0111\u1ed9",
  "Share": "T\u1ef7 tr\u1ecdng",
  "Share of dates with IC > 0, 1-period": "T\u1ef7 l\u1ec7 ng\u00e0y c\u00f3 IC > 0, 1 k\u1ef3",
  "Share of dates with IC > 0, {0}-period": "T\u1ef7 l\u1ec7 ng\u00e0y c\u00f3 IC > 0, {0} k\u1ef3",
  "Share of train/test splits where the in-sample winner lands below the median out of sample (CSCV).": "T\u1ef7 l\u1ec7 c\u00e1c l\u1ea7n chia hu\u1ea5n luy\u1ec7n/ki\u1ec3m tra m\u00e0 b\u00ean th\u1eafng trong m\u1eabu r\u01a1i xu\u1ed1ng d\u01b0\u1edbi trung v\u1ecb ngo\u00e0i m\u1eabu (CSCV).",
  "Sharpe": "Sharpe",
  "Sharpe and exposure": "Sharpe v\u00e0 m\u1ee9c ph\u01a1i nhi\u1ec5m",
  "Sharpe per fold": "Sharpe m\u1ed7i fold",
  "Sharpe {0} \u2026 {1}": "Sharpe {0} \u2026 {1}",
  "Short selling": "B\u00e1n kh\u1ed1ng",
  "Show 3-D view": "Hi\u1ec7n d\u1ea1ng 3D",
  "Show agent actions": "Hi\u1ec7n h\u00e0nh \u0111\u1ed9ng c\u1ee7a t\u00e1c t\u1eed",
  "Show equity": "Hi\u1ec7n v\u1ed1n",
  "Side": "Chi\u1ec1u",
  "Sign": "D\u1ea5u",
  "Significant needs a deflated Sharpe of at least 0.95.": "C\u00f3 \u00fd ngh\u0129a c\u1ea7n Sharpe gi\u1ea3m ph\u00e1t \u00edt nh\u1ea5t 0,95.",
  "Simulated fills on recorded or synthetic events. Queue position, latency and market impact follow the chosen models; the result is not evidence of live execution quality.": "L\u1ec7nh kh\u1edbp m\u00f4 ph\u1ecfng tr\u00ean s\u1ef1 ki\u1ec7n \u0111\u00e3 ghi ho\u1eb7c t\u1ed5ng h\u1ee3p. V\u1ecb tr\u00ed h\u00e0ng \u0111\u1ee3i, \u0111\u1ed9 tr\u1ec5 v\u00e0 t\u00e1c \u0111\u1ed9ng th\u1ecb tr\u01b0\u1eddng theo c\u00e1c m\u00f4 h\u00ecnh \u0111\u00e3 ch\u1ecdn; k\u1ebft qu\u1ea3 kh\u00f4ng ph\u1ea3i b\u1eb1ng ch\u1ee9ng v\u1ec1 ch\u1ea5t l\u01b0\u1ee3ng kh\u1edbp l\u1ec7nh th\u1ef1c.",
  "Simulated fills: queue position, latency and the exchange\u2019s partial-fill behaviour come from the chosen models, and your own orders do not move the replayed book. Equity is marked at the mid price; sizes and prices are floats for plotting, the backtester accounts in integer ticks and lots.": "L\u1ec7nh kh\u1edbp m\u00f4 ph\u1ecfng: v\u1ecb tr\u00ed h\u00e0ng \u0111\u1ee3i, \u0111\u1ed9 tr\u1ec5 v\u00e0 c\u00e1ch kh\u1edbp m\u1ed9t ph\u1ea7n c\u1ee7a s\u00e0n \u0111\u1ebfn t\u1eeb c\u00e1c m\u00f4 h\u00ecnh \u0111\u00e3 ch\u1ecdn, v\u00e0 l\u1ec7nh c\u1ee7a ch\u00ednh b\u1ea1n kh\u00f4ng l\u00e0m d\u1ecbch chuy\u1ec3n s\u1ed5 l\u1ec7nh ph\u00e1t l\u1ea1i. V\u1ed1n \u0111\u01b0\u1ee3c \u0111\u00e1nh gi\u00e1 theo gi\u00e1 gi\u1eefa; kh\u1ed1i l\u01b0\u1ee3ng v\u00e0 gi\u00e1 l\u00e0 s\u1ed1 th\u1ef1c \u0111\u1ec3 v\u1ebd bi\u1ec3u \u0111\u1ed3, c\u00f2n backtester h\u1ea1ch to\u00e1n b\u1eb1ng tick v\u00e0 l\u00f4 nguy\u00ean.",
  "Simulated results on caller-supplied or synthetic data; not evidence of tradable performance, venue rules or execution quality.": "K\u1ebft qu\u1ea3 m\u00f4 ph\u1ecfng tr\u00ean d\u1eef li\u1ec7u do ng\u01b0\u1eddi d\u00f9ng cung c\u1ea5p ho\u1eb7c d\u1eef li\u1ec7u t\u1ed5ng h\u1ee3p; kh\u00f4ng ph\u1ea3i b\u1eb1ng ch\u1ee9ng v\u1ec1 hi\u1ec7u qu\u1ea3 giao d\u1ecbch th\u1ef1c, quy t\u1eafc c\u1ee7a s\u00e0n hay ch\u1ea5t l\u01b0\u1ee3ng kh\u1edbp l\u1ec7nh.",
  "Simulation on synthetic or caller-supplied data: not evidence of tradable performance. Folds are chronological with an embargo between training and test bars; the agent is retrained per fold unless the config says otherwise. With few folds the paired test has little power: read a p-value as a rough guide, not as proof.": "M\u00f4 ph\u1ecfng tr\u00ean d\u1eef li\u1ec7u t\u1ed5ng h\u1ee3p ho\u1eb7c do ng\u01b0\u1eddi d\u00f9ng cung c\u1ea5p: kh\u00f4ng ph\u1ea3i b\u1eb1ng ch\u1ee9ng v\u1ec1 hi\u1ec7u qu\u1ea3 giao d\u1ecbch th\u1ef1c. C\u00e1c fold theo th\u1ee9 t\u1ef1 th\u1eddi gian, c\u00f3 kho\u1ea3ng c\u00e1ch ng\u0103n gi\u1eefa n\u1ebfn hu\u1ea5n luy\u1ec7n v\u00e0 n\u1ebfn ki\u1ec3m tra; t\u00e1c t\u1eed \u0111\u01b0\u1ee3c hu\u1ea5n luy\u1ec7n l\u1ea1i \u1edf m\u1ed7i fold tr\u1eeb khi c\u1ea5u h\u00ecnh n\u00f3i kh\u00e1c. V\u1edbi \u00edt fold, ki\u1ec3m \u0111\u1ecbnh gh\u00e9p c\u1eb7p c\u00f3 r\u1ea5t \u00edt s\u1ee9c m\u1ea1nh: h\u00e3y \u0111\u1ecdc gi\u00e1 tr\u1ecb p nh\u01b0 ch\u1ec9 d\u1eabn s\u01a1 b\u1ed9, kh\u00f4ng ph\u1ea3i b\u1eb1ng ch\u1ee9ng.",
  "Simulation on synthetic or caller-supplied data: not evidence of tradable performance. p-values are two-sided paired bootstrap tests on episode returns; \"beats\" needs a positive mean difference and p < 0.05.": "M\u00f4 ph\u1ecfng tr\u00ean d\u1eef li\u1ec7u t\u1ed5ng h\u1ee3p ho\u1eb7c do ng\u01b0\u1eddi d\u00f9ng cung c\u1ea5p: kh\u00f4ng ph\u1ea3i b\u1eb1ng ch\u1ee9ng v\u1ec1 hi\u1ec7u qu\u1ea3 giao d\u1ecbch th\u1ef1c. Gi\u00e1 tr\u1ecb p l\u00e0 ki\u1ec3m \u0111\u1ecbnh bootstrap gh\u00e9p c\u1eb7p hai ph\u00eda tr\u00ean l\u1ee3i su\u1ea5t t\u1eebng t\u1eadp; \u201cv\u01b0\u1ee3t\u201d c\u1ea7n ch\u00eanh l\u1ec7ch trung b\u00ecnh d\u01b0\u01a1ng v\u00e0 p < 0,05.",
  "Simulation on the in-process agent-based market: independent learners face a moving target, so single-run curves are noisy and a drop in exploitability or a gain in return is a property of this synthetic market only.": "M\u00f4 ph\u1ecfng tr\u00ean th\u1ecb tr\u01b0\u1eddng \u0111a t\u00e1c t\u1eed ch\u1ea1y trong ti\u1ebfn tr\u00ecnh: c\u00e1c t\u00e1c t\u1eed h\u1ecdc \u0111\u1ed9c l\u1eadp \u0111\u1ed1i m\u1eb7t v\u1edbi m\u1ee5c ti\u00eau lu\u00f4n d\u1ecbch chuy\u1ec3n, n\u00ean \u0111\u01b0\u1eddng cong c\u1ee7a m\u1ed9t l\u1ea7n ch\u1ea1y c\u00f3 nhi\u1ec5u v\u00e0 m\u1ee9c gi\u1ea3m kh\u1ea3 n\u0103ng b\u1ecb khai th\u00e1c hay m\u1ee9c t\u0103ng l\u1ee3i su\u1ea5t ch\u1ec9 l\u00e0 \u0111\u1eb7c t\u00ednh c\u1ee7a th\u1ecb tr\u01b0\u1eddng t\u1ed5ng h\u1ee3p n\u00e0y.",
  "Single threshold": "Ng\u01b0\u1ee1ng \u0111\u01a1n",
  "Single-asset position taking": "N\u1eafm gi\u1eef v\u1ecb th\u1ebf m\u1ed9t t\u00e0i s\u1ea3n",
  "Single-asset position taking on OHLCV bars with costs and next-bar fills.": "N\u1eafm gi\u1eef v\u1ecb th\u1ebf m\u1ed9t t\u00e0i s\u1ea3n tr\u00ean n\u1ebfn OHLCV, c\u00f3 chi ph\u00ed v\u00e0 kh\u1edbp \u1edf n\u1ebfn k\u1ebf ti\u1ebfp.",
  "Size": "KL",
  "Size filled": "Kh\u1ed1i l\u01b0\u1ee3ng \u0111\u00e3 kh\u1edbp",
  "Size positions to the account's max_leverage, or raise it only if the broker really lends that much.": "H\u00e3y \u0111\u1ecbnh c\u1ee1 v\u1ecb th\u1ebf theo max_leverage c\u1ee7a t\u00e0i kho\u1ea3n, ho\u1eb7c ch\u1ec9 n\u00e2ng gi\u1edbi h\u1ea1n n\u00e0y n\u1ebfu nh\u00e0 m\u00f4i gi\u1edbi th\u1eadt s\u1ef1 cho vay ch\u1eebng \u0111\u00f3.",
  "Skew": "\u0110\u1ed9 l\u1ec7ch",
  "Skipped events": "S\u1ef1 ki\u1ec7n b\u1ecb b\u1ecf qua",
  "Smoothed": "L\u00e0m m\u01b0\u1ee3t",
  "Snapshots": "\u1ea2nh ch\u1ee5p",
  "Sortino": "Sortino",
  "Special": "\u0110\u1eb7c bi\u1ec7t",
  "Special schedule": "L\u1ecbch \u0111\u1eb7c bi\u1ec7t",
  "Spell durations": "Th\u1eddi l\u01b0\u1ee3ng c\u00e1c \u0111\u1ee3t",
  "Spells": "C\u00e1c \u0111\u1ee3t",
  "Spells < lag": "\u0110\u1ee3t < \u0111\u1ed9 tr\u1ec5",
  "Spread": "Ch\u00eanh l\u1ec7ch gi\u00e1 mua b\u00e1n",
  "Spread (ticks)": "Ch\u00eanh l\u1ec7ch gi\u00e1 mua b\u00e1n (tick)",
  "Spread across configs": "\u0110\u1ed9 ph\u00e2n t\u00e1n gi\u1eefa c\u00e1c c\u1ea5u h\u00ecnh",
  "Spread across events": "\u0110\u1ed9 ph\u00e2n t\u00e1n gi\u1eefa c\u00e1c s\u1ef1 ki\u1ec7n",
  "Spread capture": "Thu ch\u00eanh l\u1ec7ch",
  "Spread distribution": "Ph\u00e2n ph\u1ed1i ch\u00eanh l\u1ec7ch gi\u00e1 mua b\u00e1n",
  "Stability (1 = same every fold)": "\u0110\u1ed9 \u1ed5n \u0111\u1ecbnh (1 = gi\u1ed1ng nhau \u1edf m\u1ecdi fold)",
  "Stale": "C\u0169",
  "Standard deviation of final scores across configurations; wide spread makes luck look like skill.": "\u0110\u1ed9 l\u1ec7ch chu\u1ea9n c\u1ee7a \u0111i\u1ec3m cu\u1ed1i gi\u1eefa c\u00e1c c\u1ea5u h\u00ecnh; ph\u00e2n t\u00e1n r\u1ed9ng khi\u1ebfn may m\u1eafn tr\u00f4ng nh\u01b0 k\u1ef9 n\u0103ng.",
  "Start": "B\u1eaft \u0111\u1ea7u",
  "State": "Tr\u1ea1ng th\u00e1i",
  "Statistics": "Th\u1ed1ng k\u00ea",
  "Statistics and fills": "Th\u1ed1ng k\u00ea v\u00e0 l\u1ec7nh kh\u1edbp",
  "Status": "Tr\u1ea1ng th\u00e1i",
  "Std": "\u0110\u1ed9 l\u1ec7ch chu\u1ea9n",
  "Std error": "Sai s\u1ed1 chu\u1ea9n",
  "Step reward: log(1 + equity return) of each step, after costs. Episode return = sum of step rewards.": "Ph\u1ea7n th\u01b0\u1edfng m\u1ed7i b\u01b0\u1edbc: log(1 + l\u1ee3i su\u1ea5t v\u1ed1n) c\u1ee7a t\u1eebng b\u01b0\u1edbc, sau chi ph\u00ed. L\u1ee3i su\u1ea5t m\u1ed7i t\u1eadp = t\u1ed5ng ph\u1ea7n th\u01b0\u1edfng c\u00e1c b\u01b0\u1edbc.",
  "Stitched DD": "S\u1ee5t gi\u1ea3m gh\u00e9p n\u1ed1i",
  "Stitched Sharpe": "Sharpe gh\u00e9p n\u1ed1i",
  "Stitched out-of-sample equity": "\u0110\u01b0\u1eddng v\u1ed1n ngo\u00e0i m\u1eabu gh\u00e9p n\u1ed1i",
  "Stitched return": "L\u1ee3i su\u1ea5t gh\u00e9p n\u1ed1i",
  "Strategy": "Chi\u1ebfn l\u01b0\u1ee3c",
  "Study report": "B\u00e1o c\u00e1o nghi\u00ean c\u1ee9u",
  "Submitted (UTC)": "Th\u1eddi \u0111i\u1ec3m g\u1eedi (UTC)",
  "Summary": "T\u00f3m t\u1eaft",
  "Summary (other)": "T\u00f3m t\u1eaft (kh\u00e1c)",
  "Sun": "CN",
  "Sweep in 3-D: {0}": "Qu\u00e9t tham s\u1ed1 3D: {0}",
  "Sweep: {0}": "Qu\u00e9t tham s\u1ed1: {0}",
  "Switches": "S\u1ed1 l\u1ea7n chuy\u1ec3n",
  "Switches (raw)": "S\u1ed1 l\u1ea7n chuy\u1ec3n (th\u00f4)",
  "Symbol": "M\u00e3",
  "Symbols": "M\u00e3",
  "Tables": "B\u1ea3ng",
  "Tail index (Hill)": "Ch\u1ec9 s\u1ed1 \u0111u\u00f4i (Hill)",
  "Taker fills": "L\u1ec7nh kh\u1edbp taker",
  "Test episodes": "T\u1eadp ki\u1ec3m tra",
  "Test episodes are overlapping random windows of one test period (and one synthetic or historical path), so the confidence intervals and p-values are optimistic.": "C\u00e1c t\u1eadp ki\u1ec3m tra l\u00e0 nh\u1eefng c\u1eeda s\u1ed5 ng\u1eabu nhi\u00ean ch\u1ed3ng l\u1ea5n c\u1ee7a m\u1ed9t giai \u0111o\u1ea1n ki\u1ec3m tra (v\u00e0 m\u1ed9t \u0111\u01b0\u1eddng t\u1ed5ng h\u1ee3p ho\u1eb7c l\u1ecbch s\u1eed), n\u00ean kho\u1ea3ng tin c\u1eady v\u00e0 gi\u00e1 tr\u1ecb p l\u00e0 l\u1ea1c quan.",
  "Test return": "L\u1ee3i su\u1ea5t ki\u1ec3m tra",
  "Test score": "\u0110i\u1ec3m ki\u1ec3m tra",
  "Test window": "C\u1eeda s\u1ed5 ki\u1ec3m tra",
  "The abnormal return is the stock\u2019s return minus an expected return from the chosen model; the CAR adds those up from the first window bar. Standard errors and t-statistics are cross-sectional, so clustered events (many on one date) overstate the evidence. Daily price limits on HOSE and HNX truncate the reaction on day 0.": "L\u1ee3i su\u1ea5t b\u1ea5t th\u01b0\u1eddng l\u00e0 l\u1ee3i su\u1ea5t c\u1ed5 phi\u1ebfu tr\u1eeb l\u1ee3i su\u1ea5t k\u1ef3 v\u1ecdng t\u1eeb m\u00f4 h\u00ecnh \u0111\u00e3 ch\u1ecdn; CAR c\u1ed9ng d\u1ed3n ch\u00fang t\u1eeb n\u1ebfn \u0111\u1ea7u c\u1ee7a c\u1eeda s\u1ed5. Sai s\u1ed1 chu\u1ea9n v\u00e0 th\u1ed1ng k\u00ea t l\u00e0 c\u1eaft ngang, n\u00ean c\u00e1c s\u1ef1 ki\u1ec7n d\u1ed3n c\u1ee5m (nhi\u1ec1u s\u1ef1 ki\u1ec7n trong m\u1ed9t ng\u00e0y) l\u00e0m t\u0103ng b\u1eb1ng ch\u1ee9ng qu\u00e1 m\u1ee9c. Bi\u00ean \u0111\u1ed9 gi\u00e1 ng\u00e0y tr\u00ean HOSE v\u00e0 HNX c\u1eaft b\u1edbt ph\u1ea3n \u1ee9ng \u1edf ng\u00e0y 0.",
  "The agent does not beat {0} (mean difference {1}, paired p = {2}).": "T\u00e1c t\u1eed kh\u00f4ng v\u01b0\u1ee3t {0} (ch\u00eanh l\u1ec7ch trung b\u00ecnh {1}, p gh\u00e9p c\u1eb7p = {2}).",
  "The agent returned ": "T\u00e1c t\u1eed \u0111\u1ea1t ",
  "The agent's mean advantage over random ({0}) is not significant (paired p = {1}).": "L\u1ee3i th\u1ebf trung b\u00ecnh c\u1ee7a t\u00e1c t\u1eed so v\u1edbi ng\u1eabu nhi\u00ean ({0}) kh\u00f4ng c\u00f3 \u00fd ngh\u0129a (p gh\u00e9p c\u1eb7p = {1}).",
  "The best of ": "T\u1ed1t nh\u1ea5t trong ",
  "The doubly-robust estimate does not rank the policies like the online truth: do not trust offline evaluation of this data for policy selection.": "\u01af\u1edbc l\u01b0\u1ee3ng doubly-robust kh\u00f4ng x\u1ebfp h\u1ea1ng c\u00e1c ch\u00ednh s\u00e1ch gi\u1ed1ng gi\u00e1 tr\u1ecb th\u1ef1c tr\u1ef1c tuy\u1ebfn: \u0111\u1eebng tin \u0111\u00e1nh gi\u00e1 ngo\u1ea1i tuy\u1ebfn tr\u00ean d\u1eef li\u1ec7u n\u00e0y \u0111\u1ec3 ch\u1ecdn ch\u00ednh s\u00e1ch.",
  "The doubly-robust estimate ranks the policies the same way as the online truth.": "\u01af\u1edbc l\u01b0\u1ee3ng doubly-robust x\u1ebfp h\u1ea1ng c\u00e1c ch\u00ednh s\u00e1ch gi\u1ed1ng nh\u01b0 gi\u00e1 tr\u1ecb th\u1ef1c tr\u1ef1c tuy\u1ebfn.",
  "The filter was frozen on pre-holdout data. Re-testing a holdout until it looks good turns it into training data.": "B\u1ed9 l\u1ecdc \u0111\u00e3 \u0111\u01b0\u1ee3c c\u1ed1 \u0111\u1ecbnh tr\u00ean d\u1eef li\u1ec7u tr\u01b0\u1edbc holdout. Ki\u1ec3m tra l\u1ea1i holdout cho \u0111\u1ebfn khi tr\u00f4ng \u0111\u1eb9p s\u1ebd bi\u1ebfn n\u00f3 th\u00e0nh d\u1eef li\u1ec7u hu\u1ea5n luy\u1ec7n.",
  "The fitted agents reported no diagnostics.": "C\u00e1c t\u00e1c t\u1eed \u0111\u00e3 kh\u1edbp kh\u00f4ng b\u00e1o c\u00e1o ch\u1ea9n \u0111o\u00e1n n\u00e0o.",
  "The run covers {0} named stress window(s)": "L\u1ea7n ch\u1ea1y bao g\u1ed3m {0} giai \u0111o\u1ea1n c\u0103ng th\u1eb3ng c\u00f3 t\u00ean",
  "The strategy ended ": "Chi\u1ebfn l\u01b0\u1ee3c k\u1ebft th\u00fac ",
  "The surface is drawn only when you ask for it.": "B\u1ec1 m\u1eb7t ch\u1ec9 \u0111\u01b0\u1ee3c v\u1ebd khi b\u1ea1n y\u00eau c\u1ea7u.",
  "This venue has no daily price limit.": "S\u00e0n n\u00e0y kh\u00f4ng c\u00f3 bi\u00ean \u0111\u1ed9 gi\u00e1 ng\u00e0y.",
  "Threshold curve": "\u0110\u01b0\u1eddng ng\u01b0\u1ee1ng",
  "Thu": "T5",
  "Tick": "B\u01b0\u1edbc gi\u00e1",
  "Tick ladder": "B\u1eadc b\u01b0\u1edbc gi\u00e1",
  "Time": "Th\u1eddi gian",
  "Time (UTC)": "Th\u1eddi gian (UTC)",
  "Too few distinct scores to draw a distribution.": "C\u00f3 qu\u00e1 \u00edt \u0111i\u1ec3m kh\u00e1c nhau \u0111\u1ec3 v\u1ebd ph\u00e2n ph\u1ed1i.",
  "Top-minus-bottom return, 1-period": "L\u1ee3i su\u1ea5t nh\u00f3m tr\u00ean tr\u1eeb nh\u00f3m d\u01b0\u1edbi, 1 k\u1ef3",
  "Top-minus-bottom return, {0}-period": "L\u1ee3i su\u1ea5t nh\u00f3m tr\u00ean tr\u1eeb nh\u00f3m d\u01b0\u1edbi, {0} k\u1ef3",
  "Top-minus-bottom spread": "Ch\u00eanh l\u1ec7ch nh\u00f3m tr\u00ean tr\u1eeb nh\u00f3m d\u01b0\u1edbi",
  "Top-of-book imbalance": "M\u1ea5t c\u00e2n b\u1eb1ng \u0111\u1ec9nh s\u1ed5",
  "Total": "T\u1ed5ng",
  "Total budget": "T\u1ed5ng ng\u00e2n s\u00e1ch",
  "Total return": "T\u1ed5ng l\u1ee3i su\u1ea5t",
  "Total return n/a": "T\u1ed5ng l\u1ee3i su\u1ea5t kh\u00f4ng kh\u1ea3 d\u1ee5ng",
  "Trade analysis": "Ph\u00e2n t\u00edch giao d\u1ecbch",
  "Trade analysis: {0}, {1} trades": "Ph\u00e2n t\u00edch giao d\u1ecbch: {0}, {1} giao d\u1ecbch",
  "Trade tape": "B\u0103ng giao d\u1ecbch",
  "Traded / equity": "Giao d\u1ecbch / v\u1ed1n",
  "Traded size (lots)": "Kh\u1ed1i l\u01b0\u1ee3ng giao d\u1ecbch (l\u00f4)",
  "Trades": "Giao d\u1ecbch",
  "Trades in buffer": "Giao d\u1ecbch trong b\u1ed9 \u0111\u1ec7m",
  "Trading calendar {0}": "L\u1ecbch giao d\u1ecbch {0}",
  "Trading days": "Ng\u00e0y giao d\u1ecbch",
  "Train episodes": "T\u1eadp hu\u1ea5n luy\u1ec7n",
  "Train score": "\u0110i\u1ec3m hu\u1ea5n luy\u1ec7n",
  "Train window": "C\u1eeda s\u1ed5 hu\u1ea5n luy\u1ec7n",
  "Train, validation and test use disjoint simulated episode-seed ranges.": "Hu\u1ea5n luy\u1ec7n, ki\u1ec3m \u0111\u1ecbnh v\u00e0 ki\u1ec3m tra d\u00f9ng c\u00e1c d\u1ea3i seed t\u1eadp m\u00f4 ph\u1ecfng kh\u00f4ng giao nhau.",
  "Train: decisions up to {0} \u00b7 test: decisions from {1}. The agent never sees the test period while training.": "Hu\u1ea5n luy\u1ec7n: c\u00e1c quy\u1ebft \u0111\u1ecbnh \u0111\u1ebfn {0} \u00b7 ki\u1ec3m tra: c\u00e1c quy\u1ebft \u0111\u1ecbnh t\u1eeb {1}. T\u00e1c t\u1eed kh\u00f4ng bao gi\u1edd th\u1ea5y giai \u0111o\u1ea1n ki\u1ec3m tra khi hu\u1ea5n luy\u1ec7n.",
  "Transition matrix": "Ma tr\u1eadn chuy\u1ec3n",
  "Transitions": "L\u1ea7n chuy\u1ec3n",
  "Tree position": "V\u1ecb tr\u00ed tr\u00ean c\u00e2y",
  "Trial": "L\u1ea7n th\u1eed",
  "Trials": "L\u1ea7n th\u1eed",
  "Trials counted": "S\u1ed1 l\u1ea7n th\u1eed \u0111\u01b0\u1ee3c \u0111\u1ebfm",
  "Trough": "\u0110\u00e1y",
  "Tue": "T3",
  "Turnover": "V\u00f2ng quay",
  "Turnover and persistence": "V\u00f2ng quay v\u00e0 \u0111\u1ed9 b\u1ec1n",
  "Turnover over time": "V\u00f2ng quay theo th\u1eddi gian",
  "Turnover per fold": "V\u00f2ng quay m\u1ed7i fold",
  "Two-parameter slice": "L\u00e1t c\u1eaft hai tham s\u1ed1",
  "Type": "Lo\u1ea1i",
  "Underwater": "S\u1ee5t gi\u1ea3m so v\u1edbi \u0111\u1ec9nh",
  "Unfiltered Sharpe": "Sharpe ch\u01b0a l\u1ecdc",
  "VaR 95%": "VaR 95%",
  "Validation score of the chosen configuration, as measured by the search itself.": "\u0110i\u1ec3m ki\u1ec3m \u0111\u1ecbnh c\u1ee7a c\u1ea5u h\u00ecnh \u0111\u01b0\u1ee3c ch\u1ecdn, theo \u0111o l\u01b0\u1eddng c\u1ee7a ch\u00ednh b\u01b0\u1edbc t\u00ecm ki\u1ebfm.",
  "Validation: {0} filter on {1}, out of sample only": "Ki\u1ec3m \u0111\u1ecbnh: b\u1ed9 l\u1ecdc {0} tr\u00ean {1}, ch\u1ec9 ngo\u00e0i m\u1eabu",
  "Value": "Gi\u00e1 tr\u1ecb",
  "Var ": "Ph\u01b0\u01a1ng sai ",
  "Variant": "Bi\u1ebfn th\u1ec3",
  "Venue rules": "Quy t\u1eafc c\u1ee7a s\u00e0n",
  "Verdict": "K\u1ebft lu\u1eadn",
  "Volatility": "Bi\u1ebfn \u0111\u1ed9ng",
  "Volatility (annualised)": "Bi\u1ebfn \u0111\u1ed9ng (quy n\u0103m)",
  "Volume": "Kh\u1ed1i l\u01b0\u1ee3ng",
  "Volume profile": "H\u1ed3 s\u01a1 kh\u1ed1i l\u01b0\u1ee3ng",
  "Wait from resting to first fill": "Ch\u1edd t\u1eeb khi n\u1eb1m s\u1ed5 \u0111\u1ebfn l\u1ea7n kh\u1edbp \u0111\u1ea7u",
  "Waiting for stream\u2026": "\u0110ang ch\u1edd lu\u1ed3ng d\u1eef li\u1ec7u\u2026",
  "Walk-forward Sharpe": "Sharpe walk-forward",
  "Walk-forward folds": "C\u00e1c fold walk-forward",
  "Walk-forward over ": "Walk-forward tr\u00ean ",
  "Walk-forward: parameters chosen on the past, scored on the next window": "Walk-forward: tham s\u1ed1 ch\u1ecdn tr\u00ean qu\u00e1 kh\u1ee9, ch\u1ea5m \u0111i\u1ec3m tr\u00ean c\u1eeda s\u1ed5 k\u1ebf ti\u1ebfp",
  "Warnings": "C\u1ea3nh b\u00e1o",
  "WebGL is not available in this browser; the 3D surface is disabled.": "Tr\u00ecnh duy\u1ec7t n\u00e0y kh\u00f4ng c\u00f3 WebGL; b\u1ec1 m\u1eb7t 3D b\u1ecb t\u1eaft.",
  "Wed": "T4",
  "Weight": "T\u1ef7 tr\u1ecdng",
  "Weights": "T\u1ef7 tr\u1ecdng",
  "Weights by allocation": "T\u1ef7 tr\u1ecdng theo ph\u00e2n b\u1ed5",
  "Weights by optimiser": "T\u1ef7 tr\u1ecdng theo b\u1ed9 t\u1ed1i \u01b0u",
  "What drives the score": "\u0110i\u1ec1u g\u00ec quy\u1ebft \u0111\u1ecbnh \u0111i\u1ec3m",
  "Whipsaw table": "B\u1ea3ng \u0111\u1ea3o chi\u1ec1u li\u00ean t\u1ee5c",
  "Whipsaw \u00b7 regime switches": "\u0110\u1ea3o chi\u1ec1u li\u00ean t\u1ee5c \u00b7 s\u1ed1 l\u1ea7n chuy\u1ec3n ch\u1ebf \u0111\u1ed9",
  "Win rate": "T\u1ef7 l\u1ec7 th\u1eafng",
  "Winner Sharpe": "Sharpe c\u1ee7a b\u00ean th\u1eafng",
  "Without hysteresis": "Kh\u00f4ng c\u00f3 \u0111\u1ed9 tr\u1ec5 l\u1ecdc",
  "Worst drawdowns": "C\u00e1c \u0111\u1ee3t s\u1ee5t gi\u1ea3m l\u1edbn nh\u1ea5t",
  "Wrappers: ": "L\u1edbp bao: ",
  "Year": "N\u0103m",
  "Yes": "C\u00f3",
  "Zero vol": "KL b\u1eb1ng 0",
  "a factor that flips its extremes every date is expensive to trade": "nh\u00e2n t\u1ed1 \u0111\u1ea3o c\u1ef1c tr\u1ecb m\u1ed7i ng\u00e0y th\u00ec giao d\u1ecbch t\u1ed1n k\u00e9m",
  "a stable choice stays flat; a wandering one is fitting noise": "l\u1ef1a ch\u1ecdn \u1ed5n \u0111\u1ecbnh th\u00ec \u0111i ngang; l\u1ef1a ch\u1ecdn lang thang l\u00e0 \u0111ang kh\u1edbp nhi\u1ec5u",
  "absolute returns": "l\u1ee3i su\u1ea5t tuy\u1ec7t \u0111\u1ed1i",
  "account currency": "\u0111\u01a1n v\u1ecb ti\u1ec1n t\u1ec7 t\u00e0i kho\u1ea3n",
  "after bootstrap optimism": "sau l\u1ea1c quan bootstrap",
  "against the reference policy": "so v\u1edbi ch\u00ednh s\u00e1ch tham chi\u1ebfu",
  "agent action": "h\u00e0nh \u0111\u1ed9ng c\u1ee7a t\u00e1c t\u1eed",
  "all symbols \u00b7 \u03bc {0}  \u03c3 {1}  skew {2}": "m\u1ecdi m\u00e3 \u00b7 \u03bc {0}  \u03c3 {1}  \u0111\u1ed9 l\u1ec7ch {2}",
  "annualised return against {0} \u00b7 dashed = minimum-risk portfolios for each return target \u00b7 \u25c6 = allocations": "l\u1ee3i su\u1ea5t quy n\u0103m so v\u1edbi {0} \u00b7 n\u00e9t \u0111\u1ee9t = danh m\u1ee5c r\u1ee7i ro t\u1ed1i thi\u1ec3u cho t\u1eebng m\u1ee5c ti\u00eau l\u1ee3i su\u1ea5t \u00b7 \u25c6 = c\u00e1c ph\u00e2n b\u1ed5",
  "annualised volatility": "bi\u1ebfn \u0111\u1ed9ng quy n\u0103m",
  "annualised volatility from the same covariance": "bi\u1ebfn \u0111\u1ed9ng quy n\u0103m t\u1eeb c\u00f9ng hi\u1ec7p ph\u01b0\u01a1ng sai",
  "annualised with {0} periods \u00b7 risk-free {1}": "quy n\u0103m v\u1edbi {0} k\u1ef3 \u00b7 l\u00e3i su\u1ea5t phi r\u1ee7i ro {1}",
  "annualised with {0} periods": "quy n\u0103m v\u1edbi {0} k\u1ef3",
  "annualised with {0} periods \u00b7 {1} covariance": "quy n\u0103m v\u1edbi {0} k\u1ef3 \u00b7 hi\u1ec7p ph\u01b0\u01a1ng sai {1}",
  "annualised \u00b7 {0} covariance \u00b7 \u25c6 = optimiser portfolios, grey = single assets": "quy n\u0103m \u00b7 hi\u1ec7p ph\u01b0\u01a1ng sai {0} \u00b7 \u25c6 = danh m\u1ee5c c\u1ee7a b\u1ed9 t\u1ed1i \u01b0u, x\u00e1m = t\u1eebng t\u00e0i s\u1ea3n",
  "annualised, per test window": "quy n\u0103m, theo c\u1eeda s\u1ed5 ki\u1ec3m tra",
  "assets in dendrogram leaf order": "t\u00e0i s\u1ea3n theo th\u1ee9 t\u1ef1 l\u00e1 c\u1ee7a dendrogram",
  "assets in hierarchical-clustering (HRP) order": "t\u00e0i s\u1ea3n theo th\u1ee9 t\u1ef1 ph\u00e2n c\u1ee5m ph\u00e2n c\u1ea5p (HRP)",
  "average AR": "AR trung b\u00ecnh",
  "average cumulative abnormal return, {0}": "l\u1ee3i su\u1ea5t b\u1ea5t th\u01b0\u1eddng l\u0169y k\u1ebf trung b\u00ecnh, {0}",
  "average pairwise correlation": "t\u01b0\u01a1ng quan c\u1eb7p trung b\u00ecnh",
  "band = regime known at that close, scroll = zoom, drag = pan": "d\u1ea3i = ch\u1ebf \u0111\u1ed9 \u0111\u00e3 bi\u1ebft t\u1ea1i th\u1eddi \u0111i\u1ec3m \u0111\u00f3ng c\u1eeda, cu\u1ed9n = thu ph\u00f3ng, k\u00e9o = di chuy\u1ec3n",
  "bar {0}": "n\u1ebfn {0}",
  "bars = raw Sharpe, line = plateau-smoothed (in-sample)": "c\u1ed9t = Sharpe th\u00f4, \u0111\u01b0\u1eddng = l\u00e0m m\u01b0\u1ee3t v\u00f9ng ph\u1eb3ng (trong m\u1eabu)",
  "bars from the event (0 = first bar at or after it)": "s\u1ed1 n\u1ebfn k\u1ec3 t\u1eeb s\u1ef1 ki\u1ec7n (0 = n\u1ebfn \u0111\u1ea7u ti\u00ean t\u1ea1i ho\u1eb7c sau s\u1ef1 ki\u1ec7n)",
  "bars per spell": "n\u1ebfn m\u1ed7i \u0111\u1ee3t",
  "bars present of those expected": "s\u1ed1 n\u1ebfn c\u00f3 m\u1eb7t so v\u1edbi s\u1ed1 n\u1ebfn k\u1ef3 v\u1ecdng",
  "best baseline{0} {1}": "\u0111\u01b0\u1eddng c\u01a1 s\u1edf t\u1ed1t nh\u1ea5t{0} {1}",
  "best policy on fresh simulated episodes": "ch\u00ednh s\u00e1ch t\u1ed1t nh\u1ea5t tr\u00ean c\u00e1c t\u1eadp m\u00f4 ph\u1ecfng m\u1edbi",
  "best {0}": "t\u1ed1t nh\u1ea5t {0}",
  "box = quartiles \u00b7 line = median \u00b7 \u25c7 = mean \u00b7 dot = episode": "h\u1ed9p = t\u1ee9 ph\u00e2n v\u1ecb \u00b7 \u0111\u01b0\u1eddng = trung v\u1ecb \u00b7 \u25c7 = trung b\u00ecnh \u00b7 ch\u1ea5m = t\u1eadp",
  "box = quartiles \u00b7 \u25c7 = mean": "h\u1ed9p = t\u1ee9 ph\u00e2n v\u1ecb \u00b7 \u25c7 = trung b\u00ecnh",
  "budget (training episodes)": "ng\u00e2n s\u00e1ch (t\u1eadp hu\u1ea5n luy\u1ec7n)",
  "cash flow net of fees, open size marked to last close": "d\u00f2ng ti\u1ec1n sau ph\u00ed, kh\u1ed1i l\u01b0\u1ee3ng \u0111ang m\u1edf t\u00ednh theo gi\u00e1 \u0111\u00f3ng c\u1eeda g\u1ea7n nh\u1ea5t",
  "chosen q = {0}": "q \u0111\u00e3 ch\u1ecdn = {0}",
  "chosen {0}": "\u0111\u00e3 ch\u1ecdn {0}",
  "click a column to sort": "nh\u1ea5p m\u1ed9t c\u1ed9t \u0111\u1ec3 s\u1eafp x\u1ebfp",
  "click a header to sort": "nh\u1ea5p ti\u00eau \u0111\u1ec1 \u0111\u1ec3 s\u1eafp x\u1ebfp",
  "click a header to sort \u00b7 trials the engine rejected carry no score": "nh\u1ea5p ti\u00eau \u0111\u1ec1 \u0111\u1ec3 s\u1eafp x\u1ebfp \u00b7 c\u00e1c l\u1ea7n th\u1eed b\u1ecb b\u1ed9 m\u00e1y t\u1eeb ch\u1ed1i kh\u00f4ng c\u00f3 \u0111i\u1ec3m",
  "click a row to chart the symbol": "nh\u1ea5p m\u1ed9t d\u00f2ng \u0111\u1ec3 v\u1ebd bi\u1ec3u \u0111\u1ed3 m\u00e3 \u0111\u00f3",
  "click a row to zoom the equity curve": "nh\u1ea5p m\u1ed9t d\u00f2ng \u0111\u1ec3 ph\u00f3ng to \u0111\u01b0\u1eddng v\u1ed1n",
  "click header to sort": "nh\u1ea5p ti\u00eau \u0111\u1ec1 \u0111\u1ec3 s\u1eafp x\u1ebfp",
  "colour: bracket": "m\u00e0u: nh\u00f3m",
  "colour: rung": "m\u00e0u: b\u1eadc",
  "commissions and taxes; slippage is in the fill prices": "ph\u00ed m\u00f4i gi\u1edbi v\u00e0 thu\u1ebf; tr\u01b0\u1ee3t gi\u00e1 \u0111\u00e3 n\u1eb1m trong gi\u00e1 kh\u1edbp",
  "compared with": "so v\u1edbi",
  "correlation of today\u2019s cross-sectional ranks with those p dates ago \u00b7 near 1 = slow factor": "t\u01b0\u01a1ng quan gi\u1eefa h\u1ea1ng c\u1eaft ngang h\u00f4m nay v\u1edbi h\u1ea1ng p ng\u00e0y tr\u01b0\u1edbc \u00b7 g\u1ea7n 1 = nh\u00e2n t\u1ed1 ch\u1eadm",
  "could not be measured": "kh\u00f4ng \u0111o \u0111\u01b0\u1ee3c",
  "counts only trials recorded in the study, so the deflation is a floor": "ch\u1ec9 \u0111\u1ebfm c\u00e1c l\u1ea7n th\u1eed \u0111\u01b0\u1ee3c ghi trong nghi\u00ean c\u1ee9u, n\u00ean m\u1ee9c gi\u1ea3m ph\u00e1t l\u00e0 m\u1ee9c s\u00e0n",
  "cross-sectional t-statistic": "th\u1ed1ng k\u00ea t c\u1eaft ngang",
  "cut used by {0}": "\u0111i\u1ec3m c\u1eaft d\u00f9ng b\u1edfi {0}",
  "dashed = kill switch": "n\u00e9t \u0111\u1ee9t = c\u00f4ng t\u1eafc ng\u1eaft",
  "decision lag {0} bars": "\u0111\u1ed9 tr\u1ec5 quy\u1ebft \u0111\u1ecbnh {0} n\u1ebfn",
  "decision step": "b\u01b0\u1edbc quy\u1ebft \u0111\u1ecbnh",
  "decision step on the x axis": "b\u01b0\u1edbc quy\u1ebft \u0111\u1ecbnh tr\u00ean tr\u1ee5c x",
  "deepest peak-to-trough fall": "m\u1ee9c gi\u1ea3m s\u00e2u nh\u1ea5t t\u1eeb \u0111\u1ec9nh \u0111\u1ebfn \u0111\u00e1y",
  "deflated Sharpe; below 0.95 looks like luck": "Sharpe gi\u1ea3m ph\u00e1t; d\u01b0\u1edbi 0,95 tr\u00f4ng nh\u01b0 may m\u1eafn",
  "diamonds mark issues": "h\u00ecnh thoi \u0111\u00e1nh d\u1ea5u v\u1ea5n \u0111\u1ec1",
  "disconnected \u00b7 retry in {0}s": "\u0111\u00e3 ng\u1eaft k\u1ebft n\u1ed1i \u00b7 th\u1eed l\u1ea1i sau {0}s",
  "distribution of round-trip durations": "ph\u00e2n ph\u1ed1i th\u1eddi l\u01b0\u1ee3ng c\u1ee7a c\u00e1c v\u00f2ng giao d\u1ecbch",
  "do not rank the policies like the online truth": "kh\u00f4ng x\u1ebfp h\u1ea1ng c\u00e1c ch\u00ednh s\u00e1ch gi\u1ed1ng gi\u00e1 tr\u1ecb th\u1ef1c tr\u1ef1c tuy\u1ebfn",
  "dollar-neutral portfolio weighted by the demeaned factor, against the market return supplied": "danh m\u1ee5c trung h\u00f2a \u0111\u00f4 la, tr\u1ecdng s\u1ed1 theo nh\u00e2n t\u1ed1 \u0111\u00e3 tr\u1eeb trung b\u00ecnh, so v\u1edbi l\u1ee3i su\u1ea5t th\u1ecb tr\u01b0\u1eddng \u0111\u01b0\u1ee3c cung c\u1ea5p",
  "dot = estimate, whisker = 95% interval, diamond and dashed line = online truth": "ch\u1ea5m = \u01b0\u1edbc l\u01b0\u1ee3ng, r\u00e2u = kho\u1ea3ng 95%, h\u00ecnh thoi v\u00e0 n\u00e9t \u0111\u1ee9t = gi\u00e1 tr\u1ecb th\u1ef1c tr\u1ef1c tuy\u1ebfn",
  "doubly-robust estimate against the online truth": "\u01b0\u1edbc l\u01b0\u1ee3ng doubly-robust so v\u1edbi gi\u00e1 tr\u1ecb th\u1ef1c tr\u1ef1c tuy\u1ebfn",
  "down ": "gi\u1ea3m ",
  "early close": "\u0111\u00f3ng c\u1eeda s\u1edbm",
  "efficient frontier": "\u0111\u01b0\u1eddng bi\u00ean hi\u1ec7u qu\u1ea3",
  "either side of the reference price": "m\u1ed7i ph\u00eda c\u1ee7a gi\u00e1 tham chi\u1ebfu",
  "enter {0} / exit {1} \u00b7 ": "v\u00e0o {0} / tho\u00e1t {1} \u00b7 ",
  "episode return": "l\u1ee3i su\u1ea5t m\u1ed7i t\u1eadp",
  "evaluated offline and online": "\u0111\u01b0\u1ee3c \u0111\u00e1nh gi\u00e1 ngo\u1ea1i tuy\u1ebfn v\u00e0 tr\u1ef1c tuy\u1ebfn",
  "evaluated once, never tuned": "\u0111\u00e1nh gi\u00e1 m\u1ed9t l\u1ea7n, kh\u00f4ng tinh ch\u1ec9nh",
  "fill price": "gi\u00e1 kh\u1edbp",
  "filtered (causal) \u00b7 parameters fitted on the training window": "\u0111\u00e3 l\u1ecdc (nh\u00e2n qu\u1ea3) \u00b7 tham s\u1ed1 kh\u1edbp tr\u00ean c\u1eeda s\u1ed5 hu\u1ea5n luy\u1ec7n",
  "filtered OOS Sharpe {0}": "Sharpe ngo\u00e0i m\u1eabu sau l\u1ecdc {0}",
  "filtered \u00b7 parameters fitted on the whole sample (in-sample)": "\u0111\u00e3 l\u1ecdc \u00b7 tham s\u1ed1 kh\u1edbp tr\u00ean to\u00e0n b\u1ed9 m\u1eabu (trong m\u1eabu)",
  "fold {0}": "fold {0}",
  "from the backtester": "t\u1eeb backtester",
  "full-sample labels agree with causal on {0} of bars": "nh\u00e3n to\u00e0n m\u1eabu kh\u1edbp v\u1edbi nh\u00e3n nh\u00e2n qu\u1ea3 tr\u00ean {0} s\u1ed1 n\u1ebfn",
  "generated ": "t\u1ea1o l\u00fac ",
  "greedy evaluation on training data": "\u0111\u00e1nh gi\u00e1 tham lam tr\u00ean d\u1eef li\u1ec7u hu\u1ea5n luy\u1ec7n",
  "greedy, train data": "tham lam, d\u1eef li\u1ec7u hu\u1ea5n luy\u1ec7n",
  "gross exposure 1, no costs": "ph\u01a1i nhi\u1ec5m g\u1ed9p 1, kh\u00f4ng chi ph\u00ed",
  "growth of 1, gated by the regime of the previous close": "t\u0103ng tr\u01b0\u1edfng c\u1ee7a 1, \u0111\u01b0\u1ee3c ch\u1eb7n theo ch\u1ebf \u0111\u1ed9 c\u1ee7a phi\u00ean \u0111\u00f3ng c\u1eeda tr\u01b0\u1edbc",
  "higher is better": "c\u00e0ng cao c\u00e0ng t\u1ed1t",
  "hmm ": "hmm ",
  "holdout Sharpe {0}": "Sharpe gi\u1eef l\u1ea1i {0}",
  "in units of risk \u00b7 colour = regime at entry": "theo \u0111\u01a1n v\u1ecb r\u1ee7i ro \u00b7 m\u00e0u = ch\u1ebf \u0111\u1ed9 l\u00fac v\u00e0o l\u1ec7nh",
  "in-sample label frequencies \u00b7 row = from, column = to": "t\u1ea7n su\u1ea5t nh\u00e3n trong m\u1eabu \u00b7 h\u00e0ng = t\u1eeb, c\u1ed9t = \u0111\u1ebfn",
  "increments of equity, annualised": "ph\u1ea7n t\u0103ng v\u1ed1n, quy n\u0103m",
  "indicator lag \u2248 {0}": "\u0111\u1ed9 tr\u1ec5 ch\u1ec9 b\u00e1o \u2248 {0}",
  "indicator read at the bar before entry": "ch\u1ec9 b\u00e1o \u0111\u1ecdc t\u1ea1i n\u1ebfn tr\u01b0\u1edbc khi v\u00e0o l\u1ec7nh",
  "issue kind": "lo\u1ea1i v\u1ea5n \u0111\u1ec1",
  "kill switch armed": "c\u00f4ng t\u1eafc ng\u1eaft \u0111\u00e3 k\u00edch ho\u1ea1t",
  "kill switch idle": "c\u00f4ng t\u1eafc ng\u1eaft ch\u01b0a k\u00edch ho\u1ea1t",
  "lag {0}": "\u0111\u1ed9 tr\u1ec5 {0}",
  "lag \u2248 {0} bars": "\u0111\u1ed9 tr\u1ec5 \u2248 {0} n\u1ebfn",
  "lag-1 autocorrelation": "t\u1ef1 t\u01b0\u01a1ng quan \u0111\u1ed9 tr\u1ec5 1",
  "largest positions + other": "c\u00e1c v\u1ecb th\u1ebf l\u1edbn nh\u1ea5t + kh\u00e1c",
  "largest single weight in any allocation": "t\u1ef7 tr\u1ecdng \u0111\u01a1n l\u1ebb l\u1edbn nh\u1ea5t trong m\u1ecdi ph\u00e2n b\u1ed5",
  "last trade price": "gi\u00e1 giao d\u1ecbch g\u1ea7n nh\u1ea5t",
  "last {0} of {1} \u00b7 click a row to scrub": "{0} g\u1ea7n nh\u1ea5t trong {1} \u00b7 nh\u1ea5p m\u1ed9t d\u00f2ng \u0111\u1ec3 tua",
  "latest mid price": "gi\u00e1 gi\u1eefa m\u1edbi nh\u1ea5t",
  "limit and market": "gi\u1edbi h\u1ea1n v\u00e0 th\u1ecb tr\u01b0\u1eddng",
  "live stream \u00b7 ": "lu\u1ed3ng tr\u1ef1c ti\u1ebfp \u00b7 ",
  "lower is better": "c\u00e0ng th\u1ea5p c\u00e0ng t\u1ed1t",
  "mean (\u25c7)": "trung b\u00ecnh (\u25c7)",
  "mean CAR by bar from the event \u00b7 band = bootstrap interval over events \u00b7 dashed = event bar": "CAR trung b\u00ecnh theo n\u1ebfn k\u1ec3 t\u1eeb s\u1ef1 ki\u1ec7n \u00b7 d\u1ea3i = kho\u1ea3ng bootstrap tr\u00ean c\u00e1c s\u1ef1 ki\u1ec7n \u00b7 n\u00e9t \u0111\u1ee9t = n\u1ebfn s\u1ef1 ki\u1ec7n",
  "mean IC": "IC trung b\u00ecnh",
  "mean IC over its standard deviation": "IC trung b\u00ecnh chia cho \u0111\u1ed9 l\u1ec7ch chu\u1ea9n",
  "mean IC \u00b7 bar = 95% interval": "IC trung b\u00ecnh \u00b7 c\u1ed9t = kho\u1ea3ng 95%",
  "mean R": "R trung b\u00ecnh",
  "mean R with 95% bootstrap CI \u00b7 outlined = significant after Benjamini\u2013Hochberg": "R trung b\u00ecnh v\u1edbi kho\u1ea3ng tin c\u1eady bootstrap 95% \u00b7 vi\u1ec1n = c\u00f3 \u00fd ngh\u0129a sau hi\u1ec7u ch\u1ec9nh Benjamini\u2013Hochberg",
  "mean over {0} logged episodes": "trung b\u00ecnh tr\u00ean {0} t\u1eadp \u0111\u00e3 ghi",
  "mean rank IC vs forward-return horizon": "IC h\u1ea1ng trung b\u00ecnh so v\u1edbi k\u1ef3 h\u1ea1n l\u1ee3i su\u1ea5t t\u01b0\u01a1ng lai",
  "mean return": "l\u1ee3i su\u1ea5t trung b\u00ecnh",
  "mean score": "\u0111i\u1ec3m trung b\u00ecnh",
  "mean score per cell, trials at the top budget": "\u0111i\u1ec3m trung b\u00ecnh m\u1ed7i \u00f4, c\u00e1c l\u1ea7n th\u1eed \u1edf ng\u00e2n s\u00e1ch cao nh\u1ea5t",
  "mean turnover": "v\u00f2ng quay trung b\u00ecnh",
  "mean {0}": "trung b\u00ecnh {0}",
  "method: {0}": "ph\u01b0\u01a1ng ph\u00e1p: {0}",
  "min / max": "nh\u1ecf nh\u1ea5t / l\u1edbn nh\u1ea5t",
  "minimum order size": "kh\u1ed1i l\u01b0\u1ee3ng l\u1ec7nh t\u1ed1i thi\u1ec3u",
  "no book": "ch\u01b0a c\u00f3 s\u1ed5 l\u1ec7nh",
  "no data": "kh\u00f4ng c\u00f3 d\u1eef li\u1ec7u",
  "no dates with every quantile filled": "kh\u00f4ng c\u00f3 ng\u00e0y n\u00e0o m\u00e0 m\u1ecdi nh\u00f3m ph\u00e2n v\u1ecb \u0111\u1ec1u c\u00f3 d\u1eef li\u1ec7u",
  "no orders reached this stage": "kh\u00f4ng c\u00f3 l\u1ec7nh n\u00e0o \u0111\u1ebfn giai \u0111o\u1ea1n n\u00e0y",
  "normal with the same mean and sd": "ph\u00e2n ph\u1ed1i chu\u1ea9n c\u00f9ng trung b\u00ecnh v\u00e0 \u0111\u1ed9 l\u1ec7ch chu\u1ea9n",
  "of the winner": "c\u1ee7a b\u00ean th\u1eafng",
  "of the winner\u2019s per-episode excess return over the reference policy": "c\u1ee7a ph\u1ea7n l\u1ee3i su\u1ea5t v\u01b0\u1ee3t tr\u1ed9i m\u1ed7i t\u1eadp c\u1ee7a b\u00ean th\u1eafng so v\u1edbi ch\u00ednh s\u00e1ch tham chi\u1ebfu",
  "of the winner\u2019s raw per-episode returns; for cost-type objectives with negative returns these are not meaningful": "c\u1ee7a l\u1ee3i su\u1ea5t th\u00f4 m\u1ed7i t\u1eadp c\u1ee7a b\u00ean th\u1eafng; v\u1edbi m\u1ee5c ti\u00eau d\u1ea1ng chi ph\u00ed c\u00f3 l\u1ee3i su\u1ea5t \u00e2m th\u00ec c\u00e1c gi\u00e1 tr\u1ecb n\u00e0y kh\u00f4ng c\u00f3 \u00fd ngh\u0129a",
  "of {0} folds": "tr\u00ean {0} fold",
  "of {0} orders": "tr\u00ean {0} l\u1ec7nh",
  "on initial cash": "tr\u00ean ti\u1ec1n m\u1eb7t ban \u0111\u1ea7u",
  "on mean test return": "tr\u00ean l\u1ee3i su\u1ea5t ki\u1ec3m tra trung b\u00ecnh",
  "one dot per evaluation, dark = chosen trial": "m\u1ed7i ch\u1ea5m m\u1ed9t l\u1ea7n \u0111\u00e1nh gi\u00e1, \u0111\u1eadm = l\u1ea7n th\u1eed \u0111\u01b0\u1ee3c ch\u1ecdn",
  "one dot per trial \u00b7 line = best so far{0} \u00b7 highlighted = chosen": "m\u1ed7i ch\u1ea5m m\u1ed9t l\u1ea7n th\u1eed \u00b7 \u0111\u01b0\u1eddng = t\u1ed1t nh\u1ea5t cho \u0111\u1ebfn nay{0} \u00b7 n\u1ed5i b\u1eadt = \u0111\u01b0\u1ee3c ch\u1ecdn",
  "one line per trial at the top budget \u00b7 blue = higher score \u00b7 bold = chosen \u00b7 last axis = score": "m\u1ed7i \u0111\u01b0\u1eddng m\u1ed9t l\u1ea7n th\u1eed \u1edf ng\u00e2n s\u00e1ch cao nh\u1ea5t \u00b7 xanh = \u0111i\u1ec3m cao h\u01a1n \u00b7 \u0111\u1eadm = \u0111\u01b0\u1ee3c ch\u1ecdn \u00b7 tr\u1ee5c cu\u1ed1i = \u0111i\u1ec3m",
  "one-way traded notional per bar": "gi\u00e1 tr\u1ecb giao d\u1ecbch m\u1ed9t chi\u1ec1u tr\u00ean m\u1ed7i n\u1ebfn",
  "online labels (causal) \u00b7 centroids fitted on the training window": "nh\u00e3n tr\u1ef1c tuy\u1ebfn (nh\u00e2n qu\u1ea3) \u00b7 t\u00e2m c\u1ee5m kh\u1edbp tr\u00ean c\u1eeda s\u1ed5 hu\u1ea5n luy\u1ec7n",
  "online labels agree with the back-tracked path on {0} of bars": "nh\u00e3n tr\u1ef1c tuy\u1ebfn kh\u1edbp v\u1edbi \u0111\u01b0\u1eddng truy ng\u01b0\u1ee3c tr\u00ean {0} s\u1ed1 n\u1ebfn",
  "online labels \u00b7 centroids fitted on the whole sample (in-sample)": "nh\u00e3n tr\u1ef1c tuy\u1ebfn \u00b7 t\u00e2m c\u1ee5m kh\u1edbp tr\u00ean to\u00e0n b\u1ed9 m\u1eabu (trong m\u1eabu)",
  "online rows are the Monte-Carlo truth from fresh episodes": "c\u00e1c d\u00f2ng tr\u1ef1c tuy\u1ebfn l\u00e0 gi\u00e1 tr\u1ecb th\u1ef1c Monte-Carlo t\u1eeb c\u00e1c t\u1eadp m\u1edbi",
  "online truth": "gi\u00e1 tr\u1ecb th\u1ef1c tr\u1ef1c tuy\u1ebfn",
  "optional; the heatmap above shows the same data": "t\u00f9y ch\u1ecdn; b\u1ea3n \u0111\u1ed3 nhi\u1ec7t \u1edf tr\u00ean hi\u1ec3n th\u1ecb c\u00f9ng d\u1eef li\u1ec7u",
  "optional; the heatmap shows the same data": "t\u00f9y ch\u1ecdn; b\u1ea3n \u0111\u1ed3 nhi\u1ec7t \u0111\u00e3 hi\u1ec3n th\u1ecb c\u00f9ng d\u1eef li\u1ec7u",
  "orange = shorter than the decision lag ({0} bars)": "cam = ng\u1eafn h\u01a1n \u0111\u1ed9 tr\u1ec5 quy\u1ebft \u0111\u1ecbnh ({0} n\u1ebfn)",
  "orders with a fill": "l\u1ec7nh c\u00f3 kh\u1edbp",
  "other parameters vary at random": "c\u00e1c tham s\u1ed1 kh\u00e1c thay \u0111\u1ed5i ng\u1eabu nhi\u00ean",
  "out of 100": "tr\u00ean 100",
  "out of sample, annualised": "ngo\u00e0i m\u1eabu, quy n\u0103m",
  "out-of-sample equity": "v\u1ed1n ngo\u00e0i m\u1eabu",
  "outside band": "ngo\u00e0i bi\u00ean \u0111\u1ed9",
  "over the run": "trong su\u1ed1t l\u1ea7n ch\u1ea1y",
  "over the session": "trong c\u1ea3 phi\u00ean",
  "over {0} bars": "tr\u00ean {0} n\u1ebfn",
  "paired bootstrap on per-fold return differences \u00b7 reference {0}": "bootstrap gh\u00e9p c\u1eb7p tr\u00ean ch\u00eanh l\u1ec7ch l\u1ee3i su\u1ea5t t\u1eebng fold \u00b7 tham chi\u1ebfu {0}",
  "paired differences on identical episodes \u00b7 reference {0}": "ch\u00eanh l\u1ec7ch gh\u00e9p c\u1eb7p tr\u00ean c\u00e1c t\u1eadp gi\u1ed1ng nhau \u00b7 tham chi\u1ebfu {0}",
  "paired p = {0}": "p gh\u00e9p c\u1eb7p = {0}",
  "pairwise on common timestamps": "theo c\u1eb7p tr\u00ean c\u00e1c m\u1ed1c th\u1eddi gian chung",
  "peak to trough": "t\u1eeb \u0111\u1ec9nh \u0111\u1ebfn \u0111\u00e1y",
  "per training iteration": "theo t\u1eebng v\u00f2ng hu\u1ea5n luy\u1ec7n",
  "portfolio value; scroll = zoom, drag = pan, double-click = reset": "gi\u00e1 tr\u1ecb danh m\u1ee5c; cu\u1ed9n = thu ph\u00f3ng, k\u00e9o = di chuy\u1ec3n, nh\u1ea5p \u0111\u00fap = \u0111\u1eb7t l\u1ea1i",
  "present / expected bars per month": "s\u1ed1 n\u1ebfn c\u00f3 m\u1eb7t / k\u1ef3 v\u1ecdng theo th\u00e1ng",
  "price to minimum increment, lot {0}": "gi\u00e1 \u0111\u1ebfn b\u01b0\u1edbc nh\u1ea3y t\u1ed1i thi\u1ec3u, l\u00f4 {0}",
  "probability > 0: {0}": "x\u00e1c su\u1ea5t > 0: {0}",
  "probability of backtest overfitting": "x\u00e1c su\u1ea5t overfitting c\u1ee7a backtest",
  "q std {0} \u00b7 sign agreement {1} \u00b7 {2} changes": "\u0111\u1ed9 l\u1ec7ch chu\u1ea9n q {0} \u00b7 \u0111\u1ed3ng d\u1ea5u {1} \u00b7 {2} l\u1ea7n \u0111\u1ed5i",
  "quoted spread": "ch\u00eanh l\u1ec7ch gi\u00e1 mua b\u00e1n \u0111ang b\u00e1o",
  "random-filter p = {0}": "p c\u1ee7a b\u1ed9 l\u1ecdc ng\u1eabu nhi\u00ean = {0}",
  "rank correlation with forward return, {0}-period": "t\u01b0\u01a1ng quan h\u1ea1ng v\u1edbi l\u1ee3i su\u1ea5t t\u01b0\u01a1ng lai, {0} k\u1ef3",
  "rank of the chosen set among the fold\u2019s candidates on test data \u00b7 dashed = median": "th\u1ee9 h\u1ea1ng c\u1ee7a b\u1ed9 \u0111\u01b0\u1ee3c ch\u1ecdn trong c\u00e1c \u1ee9ng vi\u00ean c\u1ee7a fold tr\u00ean d\u1eef li\u1ec7u ki\u1ec3m tra \u00b7 n\u00e9t \u0111\u1ee9t = trung v\u1ecb",
  "rank the policies like the online truth": "x\u1ebfp h\u1ea1ng c\u00e1c ch\u00ednh s\u00e1ch gi\u1ed1ng gi\u00e1 tr\u1ecb th\u1ef1c tr\u1ef1c tuy\u1ebfn",
  "raw Sharpe": "Sharpe th\u00f4",
  "real {0}": "th\u1eadt {0}",
  "received since connecting": "\u0111\u00e3 nh\u1eadn k\u1ec3 t\u1eeb khi k\u1ebft n\u1ed1i",
  "recorded result of the single evaluation": "k\u1ebft qu\u1ea3 \u0111\u00e3 ghi c\u1ee7a l\u1ea7n \u0111\u00e1nh gi\u00e1 duy nh\u1ea5t",
  "reference {0}": "tham chi\u1ebfu {0}",
  "reference {0} {1}": "tham chi\u1ebfu {0} {1}",
  "regime performance": "hi\u1ec7u qu\u1ea3 theo ch\u1ebf \u0111\u1ed9",
  "return \u00b7 ": "l\u1ee3i su\u1ea5t \u00b7 ",
  "row = from, column = to": "h\u00e0ng = t\u1eeb, c\u1ed9t = \u0111\u1ebfn",
  "rows = {0}, columns = {1} \u00b7 blank = too few trades": "h\u00e0ng = {0}, c\u1ed9t = {1} \u00b7 \u0111\u1ec3 tr\u1ed1ng = qu\u00e1 \u00edt giao d\u1ecbch",
  "rule ": "quy t\u1eafc ",
  "same episode": "c\u00f9ng t\u1eadp",
  "same percentiles, with and without hysteresis": "c\u00f9ng ph\u00e2n v\u1ecb, c\u00f3 v\u00e0 kh\u00f4ng c\u00f3 l\u1ecdc tr\u1ec5",
  "scroll = zoom \u00b7 shift+scroll = price zoom \u00b7 drag = pan \u00b7 click = scrub \u00b7 dblclick = reset": "cu\u1ed9n = thu ph\u00f3ng \u00b7 shift+cu\u1ed9n = thu ph\u00f3ng gi\u00e1 \u00b7 k\u00e9o = di chuy\u1ec3n \u00b7 nh\u1ea5p = tua \u00b7 nh\u1ea5p \u0111\u00fap = \u0111\u1eb7t l\u1ea1i",
  "share below the previous peak": "m\u1ee9c th\u1ea5p h\u01a1n \u0111\u1ec9nh tr\u01b0\u1edbc \u0111\u00f3",
  "share of a quantile that changes each date": "t\u1ef7 l\u1ec7 c\u1ee7a m\u1ed9t nh\u00f3m ph\u00e2n v\u1ecb thay \u0111\u1ed5i m\u1ed7i ng\u00e0y",
  "share of a quantile\u2019s names that were not in it on the previous date": "t\u1ef7 l\u1ec7 m\u00e3 c\u1ee7a m\u1ed9t nh\u00f3m ph\u00e2n v\u1ecb kh\u00f4ng n\u1eb1m trong nh\u00f3m \u0111\u00f3 \u1edf ng\u00e0y tr\u01b0\u1edbc",
  "share of all test-episode decisions": "t\u1ef7 l\u1ec7 tr\u00ean m\u1ecdi quy\u1ebft \u0111\u1ecbnh c\u1ee7a c\u00e1c t\u1eadp ki\u1ec3m tra",
  "share of capital": "t\u1ef7 l\u1ec7 v\u1ed1n",
  "share of capital per asset": "t\u1ef7 l\u1ec7 v\u1ed1n theo t\u00e0i s\u1ea3n",
  "share of equity": "t\u1ef7 l\u1ec7 tr\u00ean v\u1ed1n",
  "share of model variance \u00b7 {0} observations": "t\u1ef7 l\u1ec7 ph\u01b0\u01a1ng sai c\u1ee7a m\u00f4 h\u00ecnh \u00b7 {0} quan s\u00e1t",
  "share of portfolio volatility \u00b7 dashed = equal risk ({0})": "t\u1ef7 l\u1ec7 bi\u1ebfn \u0111\u1ed9ng danh m\u1ee5c \u00b7 n\u00e9t \u0111\u1ee9t = r\u1ee7i ro b\u1eb1ng nhau ({0})",
  "share of score variance one parameter explains alone": "t\u1ef7 l\u1ec7 ph\u01b0\u01a1ng sai \u0111i\u1ec3m m\u00e0 ri\u00eang m\u1ed9t tham s\u1ed1 gi\u1ea3i th\u00edch",
  "share of snapshots by quoted spread in ticks": "t\u1ef7 l\u1ec7 \u1ea3nh ch\u1ee5p theo ch\u00eanh l\u1ec7ch b\u00e1o gi\u00e1 t\u00ednh b\u1eb1ng tick",
  "signed quantity, rebuilt from fills": "s\u1ed1 l\u01b0\u1ee3ng c\u00f3 d\u1ea5u, d\u1ef1ng l\u1ea1i t\u1eeb c\u00e1c l\u1ec7nh kh\u1edbp",
  "signed size in shares, sampled with the equity": "kh\u1ed1i l\u01b0\u1ee3ng c\u00f3 d\u1ea5u t\u00ednh b\u1eb1ng c\u1ed5 phi\u1ebfu, l\u1ea5y m\u1eabu c\u00f9ng v\u1edbi v\u1ed1n",
  "size filled": "kh\u1ed1i l\u01b0\u1ee3ng \u0111\u00e3 kh\u1edbp",
  "smoothed over {0} episodes": "l\u00e0m m\u01b0\u1ee3t tr\u00ean {0} t\u1eadp",
  "source: {0}": "ngu\u1ed3n: {0}",
  "spread capture vs inventory / mark-to-market": "thu ch\u00eanh l\u1ec7ch so v\u1edbi t\u1ed3n kho / \u0111\u00e1nh gi\u00e1 theo th\u1ecb tr\u01b0\u1eddng",
  "standardised returns; dashed = normal": "l\u1ee3i su\u1ea5t chu\u1ea9n h\u00f3a; n\u00e9t \u0111\u1ee9t = ph\u00e2n ph\u1ed1i chu\u1ea9n",
  "state {0}": "tr\u1ea1ng th\u00e1i {0}",
  "states ordered by training volatility": "c\u00e1c tr\u1ea1ng th\u00e1i x\u1ebfp theo bi\u1ebfn \u0111\u1ed9ng hu\u1ea5n luy\u1ec7n",
  "states ordered by variance of the first feature": "c\u00e1c tr\u1ea1ng th\u00e1i x\u1ebfp theo ph\u01b0\u01a1ng sai c\u1ee7a \u0111\u1eb7c tr\u01b0ng \u0111\u1ea7u ti\u00ean",
  "stitched out of sample": "gh\u00e9p n\u1ed1i ngo\u00e0i m\u1eabu",
  "sum of absolute position changes": "t\u1ed5ng thay \u0111\u1ed5i v\u1ecb th\u1ebf tuy\u1ec7t \u0111\u1ed1i",
  "t-test of mean IC = 0 across dates; forward returns of long horizons overlap, so read t with care": "ki\u1ec3m \u0111\u1ecbnh t c\u1ee7a IC trung b\u00ecnh = 0 tr\u00ean c\u00e1c ng\u00e0y; l\u1ee3i su\u1ea5t t\u01b0\u01a1ng lai c\u1ee7a k\u1ef3 h\u1ea1n d\u00e0i ch\u1ed3ng l\u1ea5n, n\u00ean h\u00e3y \u0111\u1ecdc t th\u1eadn tr\u1ecdng",
  "test windows compounded in order, start = 1": "c\u00e1c c\u1eeda s\u1ed5 ki\u1ec3m tra gh\u00e9p theo th\u1ee9 t\u1ef1, b\u1eaft \u0111\u1ea7u = 1",
  "test windows compounded in order, start = {0} \u00b7 ticks = fold starts": "c\u00e1c c\u1eeda s\u1ed5 ki\u1ec3m tra gh\u00e9p theo th\u1ee9 t\u1ef1, b\u1eaft \u0111\u1ea7u = {0} \u00b7 d\u1ea5u = \u0111i\u1ec3m b\u1eaft \u0111\u1ea7u fold",
  "tick changes at {0}": "b\u01b0\u1edbc gi\u00e1 \u0111\u1ed5i t\u1ea1i {0}",
  "tick {0}": "tick {0}",
  "ticks = rejected orders": "d\u1ea5u = l\u1ec7nh b\u1ecb t\u1eeb ch\u1ed1i",
  "time-series OLS betas per asset": "beta OLS chu\u1ed7i th\u1eddi gian theo t\u00e0i s\u1ea3n",
  "too few dates": "qu\u00e1 \u00edt ng\u00e0y",
  "too few events": "qu\u00e1 \u00edt s\u1ef1 ki\u1ec7n",
  "total return of each policy over each test window": "t\u1ed5ng l\u1ee3i su\u1ea5t c\u1ee7a t\u1eebng ch\u00ednh s\u00e1ch tr\u00ean m\u1ed7i c\u1eeda s\u1ed5 ki\u1ec3m tra",
  "total return over the test window": "t\u1ed5ng l\u1ee3i su\u1ea5t tr\u00ean c\u1eeda s\u1ed5 ki\u1ec3m tra",
  "trade date plus n days": "ng\u00e0y giao d\u1ecbch c\u1ed9ng n ng\u00e0y",
  "trade when high": "giao d\u1ecbch khi cao",
  "trade when low": "giao d\u1ecbch khi th\u1ea5p",
  "trade {0} \u00b7 {1}": "giao d\u1ecbch {0} \u00b7 {1}",
  "traded quantity by price and aggressor side": "kh\u1ed1i l\u01b0\u1ee3ng giao d\u1ecbch theo gi\u00e1 v\u00e0 b\u00ean ch\u1ee7 \u0111\u1ed9ng",
  "train score is the search objective; test score is the same objective out of sample": "\u0111i\u1ec3m hu\u1ea5n luy\u1ec7n l\u00e0 m\u1ee5c ti\u00eau t\u00ecm ki\u1ebfm; \u0111i\u1ec3m ki\u1ec3m tra l\u00e0 c\u00f9ng m\u1ee5c ti\u00eau \u0111\u00f3 ngo\u00e0i m\u1eabu",
  "training episode": "t\u1eadp hu\u1ea5n luy\u1ec7n",
  "training summary": "t\u00f3m t\u1eaft hu\u1ea5n luy\u1ec7n",
  "trial {0} \u00b7 config #{1}": "l\u1ea7n th\u1eed {0} \u00b7 c\u1ea5u h\u00ecnh #{1}",
  "trial {0}, higher is better": "l\u1ea7n th\u1eed {0}, c\u00e0ng cao c\u00e0ng t\u1ed1t",
  "trial {0}, {1}": "l\u1ea7n th\u1eed {0}, {1}",
  "trial {0}": "l\u1ea7n th\u1eed {0}",
  "trial {0}{1}": "l\u1ea7n th\u1eed {0}{1}",
  "two-sided p-value": "gi\u00e1 tr\u1ecb p hai ph\u00eda",
  "vs benchmark {0}": "so v\u1edbi ch\u1ec9 s\u1ed1 tham chi\u1ebfu {0}",
  "waiting for order book data\u2026": "\u0111ang ch\u1edd d\u1eef li\u1ec7u s\u1ed5 l\u1ec7nh\u2026",
  "were checked against the online truth": "\u0111\u00e3 \u0111\u01b0\u1ee3c \u0111\u1ed1i chi\u1ebfu v\u1edbi gi\u00e1 tr\u1ecb th\u1ef1c tr\u1ef1c tuy\u1ebfn",
  "{0} (rows) \u00d7 {1} (cols)": "{0} (h\u00e0ng) \u00d7 {1} (c\u1ed9t)",
  "{0} (rows) \u00d7 {1} (cols) \u00b7 deflated Sharpe of the best cell {2}, best of {3} runs": "{0} (h\u00e0ng) \u00d7 {1} (c\u1ed9t) \u00b7 Sharpe gi\u1ea3m ph\u00e1t c\u1ee7a \u00f4 t\u1ed1t nh\u1ea5t {2}, t\u1ed1t nh\u1ea5t trong {3} l\u1ea7n ch\u1ea1y",
  "{0} assets, {1} periods": "{0} t\u00e0i s\u1ea3n, {1} k\u1ef3",
  "{0} bars": "{0} n\u1ebfn",
  "{0} calendar": "l\u1ecbch {0}",
  "Data quality \u00b7 {0}": "Ch\u1ea5t l\u01b0\u1ee3ng d\u1eef li\u1ec7u \u00b7 {0}",
  "{0} bars long": "k\u00e9o d\u00e0i {0} n\u1ebfn",
  "{0} before hysteresis": "{0} tr\u01b0\u1edbc khi l\u1ecdc tr\u1ec5",
  "{0} bin {1}": "{0} kho\u1ea3ng {1}",
  "{0} bins \u00d7 {1} trials on pure noise": "{0} kho\u1ea3ng \u00d7 {1} l\u1ea7n th\u1eed tr\u00ean nhi\u1ec5u thu\u1ea7n t\u00fay",
  "{0} buckets of order send time \u00b7 share of orders that executed anything, and of ordered size": "{0} kho\u1ea3ng th\u1eddi gian g\u1eedi l\u1ec7nh \u00b7 t\u1ef7 l\u1ec7 l\u1ec7nh c\u00f3 kh\u1edbp b\u1ea5t k\u1ef3 ph\u1ea7n n\u00e0o, v\u00e0 t\u1ef7 l\u1ec7 kh\u1ed1i l\u01b0\u1ee3ng \u0111\u1eb7t",
  "{0} closures in {1}": "{0} ng\u00e0y ngh\u1ec9 trong {1}",
  "{0} configurations compared": "{0} c\u1ea5u h\u00ecnh \u0111\u01b0\u1ee3c so s\u00e1nh",
  "{0} distinct budget(s) \u00b7 click a header to sort": "{0} ng\u00e2n s\u00e1ch kh\u00e1c nhau \u00b7 nh\u1ea5p ti\u00eau \u0111\u1ec1 \u0111\u1ec3 s\u1eafp x\u1ebfp",
  "{0} distinct configurations recorded in study \u201c{1}\u201d.": "{0} c\u1ea5u h\u00ecnh kh\u00e1c nhau \u0111\u01b0\u1ee3c ghi trong nghi\u00ean c\u1ee9u \u201c{1}\u201d.",
  "{0} episodes \u00b7 bars = mean, whiskers = 95% bootstrap CI \u00b7 dashed = {1}": "{0} t\u1eadp \u00b7 c\u1ed9t = trung b\u00ecnh, r\u00e2u = kho\u1ea3ng tin c\u1eady bootstrap 95% \u00b7 n\u00e9t \u0111\u1ee9t = {1}",
  "{0} evaluations": "{0} l\u1ea7n \u0111\u00e1nh gi\u00e1",
  "{0} events used": "{0} s\u1ef1 ki\u1ec7n \u0111\u01b0\u1ee3c d\u00f9ng",
  "{0} fills, click a header to sort, click a row to locate": "{0} l\u1ec7nh kh\u1edbp, nh\u1ea5p ti\u00eau \u0111\u1ec1 \u0111\u1ec3 s\u1eafp x\u1ebfp, nh\u1ea5p m\u1ed9t d\u00f2ng \u0111\u1ec3 \u0111\u1ecbnh v\u1ecb",
  "{0} fills, inventory {1}": "{0} l\u1ec7nh kh\u1edbp, t\u1ed3n kho {1}",
  "{0} folds": "{0} fold",
  "{0} kill switch \u00b7 {1} rejected orders \u00b7 {2} other": "{0} c\u00f4ng t\u1eafc ng\u1eaft \u00b7 {1} l\u1ec7nh b\u1ecb t\u1eeb ch\u1ed1i \u00b7 {2} kh\u00e1c",
  "{0} logged episodes, line = mean": "{0} t\u1eadp \u0111\u00e3 ghi, \u0111\u01b0\u1eddng = trung b\u00ecnh",
  "{0} lots": "{0} l\u00f4",
  "{0} min": "{0} ph\u00fat",
  "{0} of ordered size": "{0} kh\u1ed1i l\u01b0\u1ee3ng \u0111\u00e3 \u0111\u1eb7t",
  "{0} of the per-period portfolio return": "{0} c\u1ee7a l\u1ee3i su\u1ea5t danh m\u1ee5c m\u1ed7i k\u1ef3",
  "{0} order(s) were rejected by the leverage limit": "{0} l\u1ec7nh b\u1ecb t\u1eeb ch\u1ed1i b\u1edfi gi\u1edbi h\u1ea1n \u0111\u00f2n b\u1ea9y",
  "{0} orders": "{0} l\u1ec7nh",
  "{0} orders logged": "{0} l\u1ec7nh \u0111\u00e3 ghi",
  "{0} orders \u00b7 median {1} \u00b7 p95 {2}": "{0} l\u1ec7nh \u00b7 trung v\u1ecb {1} \u00b7 p95 {2}",
  "{0}st percentile": "ph\u00e2n v\u1ecb {0}",
  "{0}nd percentile": "ph\u00e2n v\u1ecb {0}",
  "{0}rd percentile": "ph\u00e2n v\u1ecb {0}",
  "{0}th percentile": "ph\u00e2n v\u1ecb {0}",
  "{0} frequency": "t\u1ea7n su\u1ea5t {0}",
  "{0} periods": "{0} k\u1ef3",
  "{0} price units": "{0} \u0111\u01a1n v\u1ecb gi\u00e1",
  "{0} quotes on mid": "{0} b\u00e1o gi\u00e1 quanh gi\u00e1 gi\u1eefa",
  "{0} random filters with the same exposure \u00b7 real beats {1}% \u00b7 p = {2}": "{0} b\u1ed9 l\u1ecdc ng\u1eabu nhi\u00ean c\u00f9ng m\u1ee9c ph\u01a1i nhi\u1ec5m \u00b7 b\u1ed9 l\u1ecdc th\u1eadt v\u01b0\u1ee3t {1}% \u00b7 p = {2}",
  "{0} round trips, {1} wins, {2} losses": "{0} v\u00f2ng giao d\u1ecbch, {1} l\u00e3i, {2} l\u1ed7",
  "{0} row": "{0} d\u00f2ng",
  "{0} rows": "{0} d\u00f2ng",
  "{0} scored trials \u00b7 line = chosen": "{0} l\u1ea7n th\u1eed c\u00f3 \u0111i\u1ec3m \u00b7 \u0111\u01b0\u1eddng = \u0111\u01b0\u1ee3c ch\u1ecdn",
  "{0} search over {1} configurations and {2} evaluations.": "T\u00ecm ki\u1ebfm {0} tr\u00ean {1} c\u1ea5u h\u00ecnh v\u00e0 {2} l\u1ea7n \u0111\u00e1nh gi\u00e1.",
  "{0} skipped": "b\u1ecf qua {0}",
  "{0} symbols": "{0} m\u00e3",
  "{0} ticks up to the ceiling, {1} down to the floor.": "{0} tick l\u00ean gi\u00e1 tr\u1ea7n, {1} xu\u1ed1ng gi\u00e1 s\u00e0n.",
  "{0} time buckets \u00b7 each state transition counted once": "{0} kho\u1ea3ng th\u1eddi gian \u00b7 m\u1ed7i l\u1ea7n chuy\u1ec3n tr\u1ea1ng th\u00e1i ch\u1ec9 \u0111\u1ebfm m\u1ed9t l\u1ea7n",
  "{0} total": "{0} t\u1ed5ng c\u1ed9ng",
  "{0} trading days": "{0} ng\u00e0y giao d\u1ecbch",
  "{0} training episodes": "{0} t\u1eadp hu\u1ea5n luy\u1ec7n",
  "{0} units traded": "{0} \u0111\u01a1n v\u1ecb \u0111\u00e3 giao d\u1ecbch",
  "{0} warnings, {1} info": "{0} c\u1ea3nh b\u00e1o, {1} th\u00f4ng tin",
  "{0} \u00b7 vol {1}": "{0} \u00b7 bi\u1ebfn \u0111\u1ed9ng {1}",
  "{0} \u2264 price{1}": "{0} \u2264 gi\u00e1{1}",
  "{0}, annualised": "{0}, quy n\u0103m",
  "{0}, in sample": "{0}, trong m\u1eabu",
  "{0}, {1} evaluated": "{0}, \u0111\u00e3 \u0111\u00e1nh gi\u00e1 {1}",
  "{0}-date mean": "trung b\u00ecnh {0} ng\u00e0y",
  "{0}-period": "{0} k\u1ef3",
  "{0}-period forward return \u00b7 {1} dates \u00b7 line = {2}-date rolling mean": "l\u1ee3i su\u1ea5t t\u01b0\u01a1ng lai {0} k\u1ef3 \u00b7 {1} ng\u00e0y \u00b7 \u0111\u01b0\u1eddng = trung b\u00ecnh cu\u1ed1n chi\u1ebfu {2} ng\u00e0y",
  "{0}-period \u00b7 average of the daily ICs in each month": "{0} k\u1ef3 \u00b7 trung b\u00ecnh c\u1ee7a c\u00e1c IC h\u1eb1ng ng\u00e0y trong m\u1ed7i th\u00e1ng",
  "{0}-period \u00b7 mean IC within each group, with a 95% interval": "{0} k\u1ef3 \u00b7 IC trung b\u00ecnh trong t\u1eebng nh\u00f3m, v\u1edbi kho\u1ea3ng 95%",
  "{0}-period \u00b7 mean {1} (line) \u00b7 standard deviation {2}": "{0} k\u1ef3 \u00b7 trung b\u00ecnh {1} (\u0111\u01b0\u1eddng) \u00b7 \u0111\u1ed9 l\u1ec7ch chu\u1ea9n {2}",
  "{0}: information coefficient": "{0}: h\u1ec7 s\u1ed1 th\u00f4ng tin",
  "{0}d forward": "{0} ng\u00e0y t\u1edbi",
  "{0}{1} tick spread \u00b7 {2}%": "{0}{1} tick ch\u00eanh l\u1ec7ch \u00b7 {2}%",
  "{0}|online": "{0}|tr\u1ef1c tuy\u1ebfn",
  "{0}\u2013{1} bars": "{0}\u2013{1} n\u1ebfn",
  "|r| ACF lag 1": "ACF |r| \u0111\u1ed9 tr\u1ec5 1",
  "compounded on every date so overlapping returns count once \u00b7 {0} periods": "gh\u00e9p l\u00e3i v\u00e0o m\u1ed7i ng\u00e0y \u0111\u1ec3 c\u00e1c l\u1ee3i su\u1ea5t ch\u1ed3ng l\u1ea5n ch\u1ec9 \u0111\u01b0\u1ee3c t\u00ednh m\u1ed9t l\u1ea7n \u00b7 {0} k\u1ef3",
  "compounded on every {0}st date so overlapping returns count once \u00b7 {1} periods": "gh\u00e9p l\u00e3i c\u00e1ch {0} ng\u00e0y m\u1ed9t l\u1ea7n \u0111\u1ec3 c\u00e1c l\u1ee3i su\u1ea5t ch\u1ed3ng l\u1ea5n ch\u1ec9 \u0111\u01b0\u1ee3c t\u00ednh m\u1ed9t l\u1ea7n \u00b7 {1} k\u1ef3",
  "compounded on every {0}nd date so overlapping returns count once \u00b7 {1} periods": "gh\u00e9p l\u00e3i c\u00e1ch {0} ng\u00e0y m\u1ed9t l\u1ea7n \u0111\u1ec3 c\u00e1c l\u1ee3i su\u1ea5t ch\u1ed3ng l\u1ea5n ch\u1ec9 \u0111\u01b0\u1ee3c t\u00ednh m\u1ed9t l\u1ea7n \u00b7 {1} k\u1ef3",
  "compounded on every {0}rd date so overlapping returns count once \u00b7 {1} periods": "gh\u00e9p l\u00e3i c\u00e1ch {0} ng\u00e0y m\u1ed9t l\u1ea7n \u0111\u1ec3 c\u00e1c l\u1ee3i su\u1ea5t ch\u1ed3ng l\u1ea5n ch\u1ec9 \u0111\u01b0\u1ee3c t\u00ednh m\u1ed9t l\u1ea7n \u00b7 {1} k\u1ef3",
  "compounded on every {0}th date so overlapping returns count once \u00b7 {1} periods": "gh\u00e9p l\u00e3i c\u00e1ch {0} ng\u00e0y m\u1ed9t l\u1ea7n \u0111\u1ec3 c\u00e1c l\u1ee3i su\u1ea5t ch\u1ed3ng l\u1ea5n ch\u1ec9 \u0111\u01b0\u1ee3c t\u00ednh m\u1ed9t l\u1ea7n \u00b7 {1} k\u1ef3",
  "\u0394 vs causal": "\u0394 so v\u1edbi nh\u00e2n qu\u1ea3",
  "\u03bc {0}  \u03c3 {1}  skew {2}": "\u03bc {0}  \u03c3 {1}  \u0111\u1ed9 l\u1ec7ch {2}",
  "\u2026 and {0} more estimator warnings (see summary.warnings in the payload)": "\u2026 v\u00e0 {0} c\u1ea3nh b\u00e1o b\u1ed9 \u01b0\u1edbc l\u01b0\u1ee3ng kh\u00e1c (xem summary.warnings trong payload)",
  "\u25b2 buy \u00b7 \u25bc sell": "\u25b2 mua \u00b7 \u25bc b\u00e1n",
  "\u25b2 buy \u00b7 \u25bc sell \u00b7 line = mid price at the samples \u00b7 {0} fills": "\u25b2 mua \u00b7 \u25bc b\u00e1n \u00b7 \u0111\u01b0\u1eddng = gi\u00e1 gi\u1eefa t\u1ea1i c\u00e1c m\u1eabu \u00b7 {0} l\u1ec7nh kh\u1edbp",
  "\u25b2 buy \u25bc sell": "\u25b2 mua \u25bc b\u00e1n",
  "objective {0}": "m\u1ee5c ti\u00eau {0}",
  "{0} sampler": "b\u1ed9 l\u1ea5y m\u1eabu {0}",
  "seed {0}": "seed {0}",
  "{0} trials ({1} cached)": "{0} l\u1ea7n th\u1eed ({1} \u0111\u00e3 l\u01b0u \u0111\u1ec7m)",
  "{0} trials": "{0} l\u1ea7n th\u1eed",
  "sharpe": "sharpe",
  "total return": "t\u1ed5ng l\u1ee3i su\u1ea5t",
  "cagr": "cagr",
  "volatility": "bi\u1ebfn \u0111\u1ed9ng",
  "sortino": "sortino",
  "calmar": "calmar",
  "max drawdown": "s\u1ee5t gi\u1ea3m t\u1ed1i \u0111a",
  "max drawdown duration": "th\u1eddi gian s\u1ee5t gi\u1ea3m t\u1ed1i \u0111a",
  "var 95": "var 95",
  "cvar 95": "cvar 95",
  "skew": "\u0111\u1ed9 l\u1ec7ch",
  "kurtosis": "\u0111\u1ed9 nh\u1ecdn",
  "hit rate": "t\u1ef7 l\u1ec7 tr\u00fang",
  "worst period": "k\u1ef3 t\u1ec7 nh\u1ea5t",
  "yes": "c\u00f3",
  "trial": "l\u1ea7n th\u1eed",
  "score": "\u0111i\u1ec3m",
  "lagged": "tr\u1ec5",
  "{0} quantiles": "{0} nh\u00f3m ph\u00e2n v\u1ecb",
  "horizons {0}": "k\u1ef3 h\u1ea1n {0}",
  "{0} dates": "{0} ng\u00e0y",
  "t-statistic": "th\u1ed1ng k\u00ea t",
  "{0}-period forward return \u00b7 Q1 = lowest factor values \u00b7 Q{1} minus Q1 {2}": "l\u1ee3i su\u1ea5t t\u01b0\u01a1ng lai {0} k\u1ef3 \u00b7 Q1 = gi\u00e1 tr\u1ecb nh\u00e2n t\u1ed1 th\u1ea5p nh\u1ea5t \u00b7 Q{1} tr\u1eeb Q1 {2}",
  "min variance": "ph\u01b0\u01a1ng sai t\u1ed1i thi\u1ec3u",
  "equal weight": "t\u1ef7 tr\u1ecdng \u0111\u1ec1u",
  "{0} assets": "{0} t\u00e0i s\u1ea3n",
  "{0} covariance": "hi\u1ec7p ph\u01b0\u01a1ng sai {0}",
  "{0} linkage on correlation distance": "li\u00ean k\u1ebft {0} tr\u00ean kho\u1ea3ng c\u00e1ch t\u01b0\u01a1ng quan",
  "Look-ahead, for teaching only: these variants use information from the future. See the look-ahead comparison.": "Nh\u00ecn tr\u01b0\u1edbc, ch\u1ec9 \u0111\u1ec3 minh h\u1ecda: c\u00e1c bi\u1ebfn th\u1ec3 n\u00e0y d\u00f9ng th\u00f4ng tin t\u1eeb t\u01b0\u01a1ng lai. Xem ph\u1ea7n so s\u00e1nh nh\u00ecn tr\u01b0\u1edbc.",
  "Look-ahead, for teaching only: these variants use information from the future.": "Nh\u00ecn tr\u01b0\u1edbc, ch\u1ec9 \u0111\u1ec3 minh h\u1ecda: c\u00e1c bi\u1ebfn th\u1ec3 n\u00e0y d\u00f9ng th\u00f4ng tin t\u1eeb t\u01b0\u01a1ng lai.",
  "Sharpe walk-forward": "Sharpe walk-forward",
  "Trend Sharpe": "Sharpe xu h\u01b0\u1edbng",
  "Trend Sharpe, gated": "Sharpe xu h\u01b0\u1edbng, c\u00f3 ch\u1eb7n",
  "Reversion Sharpe": "Sharpe \u0111\u1ea3o chi\u1ec1u",
  "Reversion Sharpe, gated": "Sharpe \u0111\u1ea3o chi\u1ec1u, c\u00f3 ch\u1eb7n",
  "Mean ret": "LS trung b\u00ecnh",
  "Var ret": "Ph\u01b0\u01a1ng sai LS",
  "Mean vol": "Bi\u1ebfn \u0111\u1ed9ng TB",
  "Var vol": "Ph\u01b0\u01a1ng sai bi\u1ebfn \u0111\u1ed9ng",
  "online labels (causal) \u00b7 centroids fitted on the training window \u00b7 penalty {0}": "nh\u00e3n tr\u1ef1c tuy\u1ebfn (nh\u00e2n qu\u1ea3) \u00b7 t\u00e2m c\u1ee5m kh\u1edbp tr\u00ean c\u1eeda s\u1ed5 hu\u1ea5n luy\u1ec7n \u00b7 h\u00ecnh ph\u1ea1t {0}",
  "{0} (volatility)": "{0} (bi\u1ebfn \u0111\u1ed9ng)",
  "{0} (direction)": "{0} (h\u01b0\u1edbng \u0111i)",
  "realized vol": "bi\u1ebfn \u0111\u1ed9ng th\u1ef1c hi\u1ec7n",
  "efficiency ratio": "t\u1ef7 s\u1ed1 hi\u1ec7u qu\u1ea3",
  "atr pct": "atr %",
  "garch": "garch",
  "adx": "adx",
  "variance ratio": "t\u1ef7 s\u1ed1 ph\u01b0\u01a1ng sai",
  "hurst": "hurst",
  "regression r2": "r\u00b2 h\u1ed3i quy",
  "market": "th\u1ecb tr\u01b0\u1eddng",
  "trend quiet": "xu h\u01b0\u1edbng y\u00ean t\u0129nh",
  "trend volatile": "xu h\u01b0\u1edbng bi\u1ebfn \u0111\u1ed9ng",
  "range quiet": "\u0111i ngang y\u00ean t\u0129nh",
  "range volatile": "\u0111i ngang bi\u1ebfn \u0111\u1ed9ng",
  "trend": "xu h\u01b0\u1edbng",
  "reversion": "\u0111\u1ea3o chi\u1ec1u",
  "portfolio": "danh m\u1ee5c",
  "trend base": "xu h\u01b0\u1edbng c\u01a1 s\u1edf",
  "trend filter": "xu h\u01b0\u1edbng l\u1ecdc",
  "trend size": "xu h\u01b0\u1edbng \u0111\u1ecbnh c\u1ee1",
  "trend adapt": "xu h\u01b0\u1edbng th\u00edch \u1ee9ng",
  "reversion base": "\u0111\u1ea3o chi\u1ec1u c\u01a1 s\u1edf",
  "reversion filter": "\u0111\u1ea3o chi\u1ec1u l\u1ecdc",
  "reversion size": "\u0111\u1ea3o chi\u1ec1u \u0111\u1ecbnh c\u1ee1",
  "portfolio static": "danh m\u1ee5c t\u0129nh",
  "portfolio regime": "danh m\u1ee5c theo ch\u1ebf \u0111\u1ed9",
  "rule causal": "quy t\u1eafc nh\u00e2n qu\u1ea3",
  "rule full sample": "quy t\u1eafc to\u00e0n m\u1eabu",
  "rule same bar": "quy t\u1eafc c\u00f9ng n\u1ebfn",
  "hmm filtered": "hmm \u0111\u00e3 l\u1ecdc",
  "hmm smoothed": "hmm l\u00e0m m\u01b0\u1ee3t",
  "jump online": "m\u00f4 h\u00ecnh nh\u1ea3y tr\u1ef1c tuy\u1ebfn",
  "jump insample": "m\u00f4 h\u00ecnh nh\u1ea3y trong m\u1eabu",
  "vol": "bi\u1ebfn \u0111\u1ed9ng",
  "Sharpe holdout": "Sharpe holdout",
  "strategy": "chi\u1ebfn l\u01b0\u1ee3c",
  "indicator": "ch\u1ec9 b\u00e1o",
  "sign": "d\u1ea5u",
  "causal": "nh\u00e2n qu\u1ea3",
  "look-ahead": "nh\u00ecn tr\u01b0\u1edbc",
  "unfiltered": "ch\u01b0a l\u1ecdc",
  "filtered": "\u0111\u00e3 l\u1ecdc",
  "agent {0}": "t\u00e1c t\u1eed {0}",
  "Wrappers: {0}": "L\u1edbp bao: {0}",
  "One test episode: every policy on the same seed {0}": "M\u1ed9t t\u1eadp ki\u1ec3m tra: m\u1ecdi ch\u00ednh s\u00e1ch tr\u00ean c\u00f9ng seed {0}",
  "short": "b\u00e1n kh\u1ed1ng",
  "flat": "\u0111\u1ee9ng ngo\u00e0i",
  "long": "mua",
  "agent": "t\u00e1c t\u1eed",
  "random": "ng\u1eabu nhi\u00ean",
  "position": "v\u1ecb th\u1ebf",
  "baseline": "\u0111\u01b0\u1eddng c\u01a1 s\u1edf",
  "smoothed": "l\u00e0m m\u01b0\u1ee3t",
  "{0} snapshots @ {1}ms": "{0} \u1ea3nh ch\u1ee5p @ {1}ms",
  "Trade-sign autocorr": "T\u1ef1 t\u01b0\u01a1ng quan d\u1ea5u giao d\u1ecbch",
  "mid {0}  spread {1} ticks  imbalance {2}": "gi\u00e1 gi\u1eefa {0}  ch\u00eanh l\u1ec7ch {1} tick  m\u1ea5t c\u00e2n b\u1eb1ng {2}",
  "time": "th\u1eddi gian",
  "{0} events": "{0} s\u1ef1 ki\u1ec7n",
  "{0} s of market time": "{0} s th\u1eddi gian th\u1ecb tr\u01b0\u1eddng",
  "{0} equity samples": "{0} m\u1eabu v\u1ed1n",
  "equity at the end minus initial cash": "v\u1ed1n cu\u1ed1i k\u1ef3 tr\u1eeb ti\u1ec1n m\u1eb7t ban \u0111\u1ea7u",
  "peak to trough on the samples": "t\u1eeb \u0111\u1ec9nh \u0111\u1ebfn \u0111\u00e1y tr\u00ean c\u00e1c m\u1eabu",
  "cash + position \u00d7 mid at {0} samples": "ti\u1ec1n m\u1eb7t + v\u1ecb th\u1ebf \u00d7 gi\u00e1 gi\u1eefa t\u1ea1i {0} m\u1eabu",
  "maker": "maker",
  "canceled": "\u0111\u00e3 h\u1ee7y",
  "filled": "\u0111\u00e3 kh\u1edbp",
  "expired": "h\u1ebft h\u1ea1n",
  "new": "m\u1edbi",
  "equity": "v\u1ed1n",
  "mid price": "gi\u00e1 gi\u1eefa",
  "symbol": "m\u00e3",
  "ongoing": "\u0111ang di\u1ec5n ra",
  // data provenance (vietquant/viz/provenance.py) and the stamp of the provenance line
  "synthetic data, seed {0}": "d\u1eef li\u1ec7u t\u1ed5ng h\u1ee3p, seed {0}",
  "synthetic data": "d\u1eef li\u1ec7u t\u1ed5ng h\u1ee3p",
  "Synthetic data, seed {0}: generated by a random model, not recorded from a market. Symbol names are labels only.": "D\u1eef li\u1ec7u t\u1ed5ng h\u1ee3p, seed {0}: do m\u1ed9t m\u00f4 h\u00ecnh ng\u1eabu nhi\u00ean sinh ra, kh\u00f4ng ghi l\u1ea1i t\u1eeb th\u1ecb tr\u01b0\u1eddng. T\u00ean m\u00e3 ch\u1ec9 l\u00e0 nh\u00e3n.",
  "Synthetic data: generated by a random model, not recorded from a market. Symbol names are labels only.": "D\u1eef li\u1ec7u t\u1ed5ng h\u1ee3p: do m\u1ed9t m\u00f4 h\u00ecnh ng\u1eabu nhi\u00ean sinh ra, kh\u00f4ng ghi l\u1ea1i t\u1eeb th\u1ecb tr\u01b0\u1eddng. T\u00ean m\u00e3 ch\u1ec9 l\u00e0 nh\u00e3n.",
  "generated {0} UTC": "t\u1ea1o l\u00fac {0} UTC",
  // a sweep's deflated Sharpe belongs to its best cell, not to the run on screen
  "Sweep winner DSR": "DSR c\u1ee7a c\u1ea5u h\u00ecnh t\u1ed1t nh\u1ea5t khi qu\u00e9t",
  // a study's numerical verdict and its eligibility (vietquant/viz/builders_research.py)
  "Numerical verdict": "K\u1ebft lu\u1eadn s\u1ed1",
  "Eligibility": "M\u1ee9c \u0111\u1ee7 \u0111i\u1ec1u ki\u1ec7n",
  "blocked": "b\u1ecb ch\u1eb7n",
  "limited": "h\u1ea1n ch\u1ebf",
  "eligible within the recorded study": "\u0111\u1ee7 \u0111i\u1ec1u ki\u1ec7n trong nghi\u00ean c\u1ee9u \u0111\u00e3 ghi",
  "Numerical label only: significant needs a deflated Sharpe of at least 0.95. Read it with the eligibility below.": "Ch\u1ec9 l\u00e0 nh\u00e3n s\u1ed1: c\u00f3 \u00fd ngh\u0129a c\u1ea7n Sharpe gi\u1ea3m ph\u00e1t \u00edt nh\u1ea5t 0,95. H\u00e3y \u0111\u1ecdc c\u00f9ng m\u1ee9c \u0111\u1ee7 \u0111i\u1ec1u ki\u1ec7n b\u00ean d\u01b0\u1edbi.",
  "Do not rely on the verdict.": "Kh\u00f4ng d\u1ef1a v\u00e0o k\u1ebft lu\u1eadn n\u00e0y.",
  "Rely on the verdict only with its caveats.": "Ch\u1ec9 d\u1ef1a v\u00e0o k\u1ebft lu\u1eadn k\u00e8m c\u00e1c l\u01b0u \u00fd c\u1ee7a n\u00f3.",
  "The verdict holds for the trials recorded in this study only.": "K\u1ebft lu\u1eadn ch\u1ec9 \u0111\u00fang v\u1edbi c\u00e1c l\u1ea7n th\u1eed \u0111\u00e3 ghi trong nghi\u00ean c\u1ee9u n\u00e0y.",
  "This study report predates eligibility labels, so its verdict is read as limited.": "B\u00e1o c\u00e1o nghi\u00ean c\u1ee9u n\u00e0y c\u00f3 tr\u01b0\u1edbc nh\u00e3n m\u1ee9c \u0111\u1ee7 \u0111i\u1ec1u ki\u1ec7n, n\u00ean k\u1ebft lu\u1eadn \u0111\u01b0\u1ee3c \u0111\u1ecdc l\u00e0 h\u1ea1n ch\u1ebf.",
  // notes of a run: order rejections, the end of the data, what was not modelled
  "{0} order(s) rejected: {1}": "{0} l\u1ec7nh b\u1ecb t\u1eeb ch\u1ed1i: {1}",
  "quantity {0} is not a multiple of the lot size {1} under the rules in force on {2}": "kh\u1ed1i l\u01b0\u1ee3ng {0} kh\u00f4ng chia h\u1ebft cho l\u00f4 {1} theo quy t\u1eafc c\u00f3 hi\u1ec7u l\u1ef1c ng\u00e0y {2}",
  "quantity {0} is neither a board lot (multiple of {1}) nor an odd lot (1-{2})": "kh\u1ed1i l\u01b0\u1ee3ng {0} kh\u00f4ng ph\u1ea3i l\u00f4 ch\u1eb5n (b\u1ed9i s\u1ed1 c\u1ee7a {1}) c\u0169ng kh\u00f4ng ph\u1ea3i l\u00f4 l\u1ebb (1-{2})",
  "|position| {0} must be below the {1} limit of {2}": "|v\u1ecb th\u1ebf| {0} ph\u1ea3i nh\u1ecf h\u01a1n gi\u1edbi h\u1ea1n {2} ({1})",
  "selling {0} but only {1} shares are settled ({2}, {3}; {4})": "b\u00e1n {0} nh\u01b0ng ch\u1ec9 c\u00f3 {1} c\u1ed5 phi\u1ebfu \u0111\u00e3 v\u1ec1 ({2}, {3}; {4})",
  "selling {0} but only {1} shares are listed (bonus shares list on {2}, {3})": "b\u00e1n {0} nh\u01b0ng ch\u1ec9 c\u00f3 {1} c\u1ed5 phi\u1ebfu \u0111\u00e3 ni\u00eam y\u1ebft (c\u1ed5 phi\u1ebfu th\u01b0\u1edfng ni\u00eam y\u1ebft ng\u00e0y {2}, {3})",
  "next shares sellable from {0}, the first trading day after {1}": "s\u1ed1 c\u00f2n l\u1ea1i b\u00e1n \u0111\u01b0\u1ee3c t\u1eeb {0}, ng\u00e0y giao d\u1ecbch \u0111\u1ea7u ti\u00ean sau {1}",
  "next shares sellable from {0}": "s\u1ed1 c\u00f2n l\u1ea1i b\u00e1n \u0111\u01b0\u1ee3c t\u1eeb {0}",
  "next shares settle on {0}, but {1} takes no orders from then": "s\u1ed1 c\u00f2n l\u1ea1i v\u1ec1 ng\u00e0y {0}, nh\u01b0ng {1} kh\u00f4ng nh\u1eadn l\u1ec7nh t\u1eeb ng\u00e0y \u0111\u00f3",
  "quantity must be positive": "kh\u1ed1i l\u01b0\u1ee3ng ph\u1ea3i l\u1edbn h\u01a1n 0",
  "trigger price {0} is outside the daily band [{1}, {2}]": "gi\u00e1 k\u00edch ho\u1ea1t {0} n\u1eb1m ngo\u00e0i bi\u00ean \u0111\u1ed9 ng\u00e0y [{1}, {2}]",
  "trigger price {0} is not on the tick grid ({1})": "gi\u00e1 k\u00edch ho\u1ea1t {0} sai b\u01b0\u1edbc gi\u00e1 ({1})",
  "released order: {0}": "l\u1ec7nh v\u1eeba k\u00edch ho\u1ea1t: {0}",
  "{0} not listed on {1}": "{0} kh\u00f4ng ni\u00eam y\u1ebft v\u00e0o ng\u00e0y {1}",
  "{0} contract expired on {1}": "h\u1ee3p \u0111\u1ed3ng {0} \u0111\u00e3 \u0111\u00e1o h\u1ea1n ng\u00e0y {1}",
  "{0} takes no orders from {1}: {2}": "{0} kh\u00f4ng nh\u1eadn l\u1ec7nh t\u1eeb ng\u00e0y {1}: {2}",
  "Ended: {0} takes no orders from {1}: {2}.": "\u0110\u00e3 ng\u1eebng giao d\u1ecbch: {0} kh\u00f4ng nh\u1eadn l\u1ec7nh t\u1eeb ng\u00e0y {1}: {2}.",
  "no borrow available for {0}: short {1} exceeds the {2} shares located": "kh\u00f4ng vay \u0111\u01b0\u1ee3c {0}: b\u00e1n kh\u1ed1ng {1} v\u01b0\u1ee3t s\u1ed1 {2} c\u1ed5 phi\u1ebfu t\u00ecm \u0111\u01b0\u1ee3c \u0111\u1ec3 vay",
  "position limit: {0}": "gi\u1edbi h\u1ea1n v\u1ecb th\u1ebf: {0}",
  "foreign room {0} is below the quantity {1}": "room ngo\u1ea1i c\u00f2n {0}, \u00edt h\u01a1n kh\u1ed1i l\u01b0\u1ee3ng {1}",
  "foreign room needs whole-share quantities": "room ngo\u1ea1i ch\u1ec9 nh\u1eadn s\u1ed1 c\u1ed5 phi\u1ebfu nguy\u00ean",
  "insufficient settled cash (T+{0} sale proceeds are not yet available)": "kh\u00f4ng \u0111\u1ee7 ti\u1ec1n \u0111\u00e3 v\u1ec1 (ti\u1ec1n b\u00e1n T+{0} ch\u01b0a v\u1ec1)",
  "insufficient settled cash (T+{0} sale proceeds are not yet available) even with a cash advance": "kh\u00f4ng \u0111\u1ee7 ti\u1ec1n \u0111\u00e3 v\u1ec1 (ti\u1ec1n b\u00e1n T+{0} ch\u01b0a v\u1ec1), k\u1ec3 c\u1ea3 khi \u1ee9ng tr\u01b0\u1edbc ti\u1ec1n b\u00e1n",
  "post-only order would take liquidity (limit {0}, open {1})": "l\u1ec7nh post-only s\u1ebd l\u1ea5y thanh kho\u1ea3n (gi\u00e1 gi\u1edbi h\u1ea1n {0}, gi\u00e1 m\u1edf c\u1eeda {1})",
  "PLO orders are off: enable the PLO board (execution.plo)": "ch\u01b0a b\u1eadt l\u1ec7nh PLO (execution.plo)",
  "PLO orders need market rules with a post-close session": "l\u1ec7nh PLO c\u1ea7n quy t\u1eafc s\u00e0n c\u00f3 phi\u00ean sau \u0111\u00f3ng c\u1eeda",
  "PLO orders are board lots only (quantity {0}, lot {1})": "l\u1ec7nh PLO ch\u1ec9 nh\u1eadn l\u00f4 ch\u1eb5n (kh\u1ed1i l\u01b0\u1ee3ng {0}, l\u00f4 {1})",
  "negotiated orders are off: enable the negotiated board (execution.negotiated)": "ch\u01b0a b\u1eadt l\u1ec7nh th\u1ecfa thu\u1eadn (execution.negotiated)",
  "negotiated orders need market rules": "l\u1ec7nh th\u1ecfa thu\u1eadn c\u1ea7n quy t\u1eafc s\u00e0n",
  "negotiated orders are not allowed in a matching-only session": "phi\u00ean ch\u1ec9 kh\u1edbp l\u1ec7nh kh\u00f4ng nh\u1eadn l\u1ec7nh th\u1ecfa thu\u1eadn",
  "no negotiated minimum known for {0}: set execution.negotiated.min_quantity": "ch\u01b0a bi\u1ebft kh\u1ed1i l\u01b0\u1ee3ng th\u1ecfa thu\u1eadn t\u1ed1i thi\u1ec3u c\u1ee7a {0}: h\u00e3y \u0111\u1eb7t execution.negotiated.min_quantity",
  "negotiated quantity {0} is below the {1} minimum {2}": "kh\u1ed1i l\u01b0\u1ee3ng th\u1ecfa thu\u1eadn {0} th\u1ea5p h\u01a1n m\u1ee9c t\u1ed1i thi\u1ec3u {2} c\u1ee7a {1}",
  "negotiated price {0} is not on the {1} step": "gi\u00e1 th\u1ecfa thu\u1eadn {0} sai b\u01b0\u1edbc gi\u00e1 {1}",
  "basket legs must be plain market, limit, at_open or at_close orders": "c\u00e1c v\u1ebf c\u1ee7a r\u1ed5 l\u1ec7nh ph\u1ea3i l\u00e0 l\u1ec7nh th\u1ecb tr\u01b0\u1eddng, gi\u1edbi h\u1ea1n, at_open ho\u1eb7c at_close",
  "unknown parent order {0}": "kh\u00f4ng t\u00ecm th\u1ea5y l\u1ec7nh cha {0}",
  "HNX-listed shares are suspended on 2026-12-24 and 2026-12-25 between their last HNX session (2026-12-23) and their first HOSE session (2026-12-28); trade the stock on HOSE (for example HOSE:SHS with vn.hose), or use vietquant.markets.vn_history.hnx_to_hose() for a run across the date (market id \"vn.hnx->vn.hose\" in a lab, MCP or node config)": "c\u1ed5 phi\u1ebfu ni\u00eam y\u1ebft tr\u00ean HNX t\u1ea1m ng\u1eebng giao d\u1ecbch ng\u00e0y 24/12/2026 v\u00e0 25/12/2026, gi\u1eefa phi\u00ean cu\u1ed1i c\u00f9ng tr\u00ean HNX (23/12/2026) v\u00e0 phi\u00ean \u0111\u1ea7u ti\u00ean tr\u00ean HOSE (28/12/2026); h\u00e3y giao d\u1ecbch c\u1ed5 phi\u1ebfu tr\u00ean HOSE (v\u00ed d\u1ee5 HOSE:SHS v\u1edbi vn.hose), ho\u1eb7c d\u00f9ng vietquant.markets.vn_history.hnx_to_hose() cho m\u1ed9t l\u1ea7n ch\u1ea1y qua ng\u00e0y chuy\u1ec3n s\u00e0n (m\u00e3 th\u1ecb tr\u01b0\u1eddng \"vn.hnx->vn.hose\" trong c\u1ea5u h\u00ecnh lab, MCP ho\u1eb7c node)",
  "no share is listed on HNX any more: all 299 HNX-listed shares moved to HOSE after the last HNX session of 2026-12-23; trade the stock on HOSE (for example HOSE:SHS with vn.hose), or use vietquant.markets.vn_history.hnx_to_hose() for a run across the date (market id \"vn.hnx->vn.hose\" in a lab, MCP or node config)": "kh\u00f4ng c\u00f2n c\u1ed5 phi\u1ebfu n\u00e0o ni\u00eam y\u1ebft tr\u00ean HNX: to\u00e0n b\u1ed9 299 m\u00e3 c\u1ed5 phi\u1ebfu ni\u00eam y\u1ebft tr\u00ean HNX \u0111\u00e3 chuy\u1ec3n sang HOSE sau phi\u00ean cu\u1ed1i c\u00f9ng tr\u00ean HNX ng\u00e0y 23/12/2026; h\u00e3y giao d\u1ecbch c\u1ed5 phi\u1ebfu tr\u00ean HOSE (v\u00ed d\u1ee5 HOSE:SHS v\u1edbi vn.hose), ho\u1eb7c d\u00f9ng vietquant.markets.vn_history.hnx_to_hose() cho m\u1ed9t l\u1ea7n ch\u1ea1y qua ng\u00e0y chuy\u1ec3n s\u00e0n (m\u00e3 th\u1ecb tr\u01b0\u1eddng \"vn.hnx->vn.hose\" trong c\u1ea5u h\u00ecnh lab, MCP ho\u1eb7c node)",
  "the moving stock is suspended on 2026-12-24 and 2026-12-25, between its last HNX session and its first HOSE session": "c\u1ed5 phi\u1ebfu chuy\u1ec3n s\u00e0n t\u1ea1m ng\u1eebng giao d\u1ecbch ng\u00e0y 24/12/2026 v\u00e0 25/12/2026, gi\u1eefa phi\u00ean cu\u1ed1i c\u00f9ng tr\u00ean HNX v\u00e0 phi\u00ean \u0111\u1ea7u ti\u00ean tr\u00ean HOSE",
  "leverage limit exceeded": "v\u01b0\u1ee3t gi\u1edbi h\u1ea1n \u0111\u00f2n b\u1ea9y",
  "short selling disabled": "ch\u01b0a b\u1eadt b\u00e1n kh\u1ed1ng",
  "short selling not allowed on {0}": "{0} kh\u00f4ng cho b\u00e1n kh\u1ed1ng",
  "price {0} is outside the daily band [{1}, {2}]": "gi\u00e1 {0} n\u1eb1m ngo\u00e0i bi\u00ean \u0111\u1ed9 ng\u00e0y [{1}, {2}]",
  "price {0} is not on the tick grid ({1})": "gi\u00e1 {0} sai b\u01b0\u1edbc gi\u00e1 ({1})",
  "quantity {0} is not a multiple of the lot size {1}": "kh\u1ed1i l\u01b0\u1ee3ng {0} kh\u00f4ng chia h\u1ebft cho l\u00f4 {1}",
  "quantity {0} must be a whole number of shares": "kh\u1ed1i l\u01b0\u1ee3ng {0} ph\u1ea3i l\u00e0 s\u1ed1 c\u1ed5 phi\u1ebfu nguy\u00ean",
  "quantity {0} exceeds the venue maximum {1}": "kh\u1ed1i l\u01b0\u1ee3ng {0} v\u01b0\u1ee3t m\u1ee9c t\u1ed1i \u0111a {1} c\u1ee7a s\u00e0n",
  "odd-lot orders ({0} < {1}) are limit only on {2}": "l\u1ec7nh l\u00f4 l\u1ebb ({0} < {1}) tr\u00ean {2} ch\u1ec9 \u0111\u01b0\u1ee3c \u0111\u1eb7t gi\u00e1 gi\u1edbi h\u1ea1n",
  "order type {0} is not supported by {1}": "{1} kh\u00f4ng c\u00f3 lo\u1ea1i l\u1ec7nh {0}",
  "selling {0} but only {1} shares are settled and listed ({2})": "b\u00e1n {0} nh\u01b0ng ch\u1ec9 c\u00f3 {1} c\u1ed5 phi\u1ebfu \u0111\u00e3 v\u1ec1 v\u00e0 \u0111\u00e3 ni\u00eam y\u1ebft ({2})",
  "rejected by the venue (reject_prob)": "s\u00e0n t\u1eeb ch\u1ed1i (reject_prob)",
  "{0} order(s) unfilled at end of data": "{0} l\u1ec7nh ch\u01b0a kh\u1edbp khi h\u1ebft d\u1eef li\u1ec7u",
  "{0} margin call(s); {1} forced order(s) sent": "{0} l\u1ea7n g\u1ecdi k\u00fd qu\u1ef9; \u0111\u00e3 g\u1eedi {1} l\u1ec7nh gi\u1ea3i ch\u1ea5p",
  "{0} margin call(s) produced no liquidation order": "{0} l\u1ea7n g\u1ecdi k\u00fd qu\u1ef9 kh\u00f4ng t\u1ea1o ra l\u1ec7nh gi\u1ea3i ch\u1ea5p n\u00e0o",
  "{0} exit/conditional order(s) waited for settlement before they could sell": "{0} l\u1ec7nh tho\u00e1t ho\u1eb7c l\u1ec7nh \u0111i\u1ec1u ki\u1ec7n ph\u1ea3i ch\u1edd c\u1ed5 phi\u1ebfu v\u1ec1 m\u1edbi b\u00e1n \u0111\u01b0\u1ee3c",
  "equity exhausted at ts_ns={0}; simulation halted at that bar": "h\u1ebft v\u1ed1n t\u1ea1i ts_ns={0}; m\u00f4 ph\u1ecfng d\u1eebng \u1edf n\u1ebfn \u0111\u00f3",
  "{0}: final position uses a mark from {1}, before {2}. Check missing bars, suspensions and the delisting payoff.": "{0}: v\u1ecb th\u1ebf cu\u1ed1i k\u1ef3 \u0111\u01b0\u1ee3c \u0111\u1ecbnh gi\u00e1 theo ng\u00e0y {1}, tr\u01b0\u1edbc {2}. H\u00e3y ki\u1ec3m tra n\u1ebfn thi\u1ebfu, ng\u00e0y t\u1ea1m ng\u1eebng giao d\u1ecbch v\u00e0 gi\u00e1 tr\u1ecb khi h\u1ee7y ni\u00eam y\u1ebft.",
  "{0}: final position of {1} is valued at {2}, its last price, but cannot be traded: {3}": "{0}: v\u1ecb th\u1ebf cu\u1ed1i k\u1ef3 {1} \u0111\u01b0\u1ee3c t\u00ednh theo gi\u00e1 cu\u1ed1i c\u00f9ng {2} nh\u01b0ng kh\u00f4ng giao d\u1ecbch \u0111\u01b0\u1ee3c: {3}",
  "{0}: entry {1} filled up to {2} while its on_fill exits were held. Consider release=on_partial.": "{0}: l\u1ec7nh v\u00e0o {1} \u0111\u00e3 kh\u1edbp t\u1edbi {2} trong khi c\u00e1c l\u1ec7nh tho\u00e1t on_fill c\u00f2n ch\u1edd. C\u00e2n nh\u1eafc release=on_partial.",
  "{0} fill attempt(s) refused on bars with volume 0 ({1}); a halted instrument does not trade, set fill_zero_volume to fill them": "{0} l\u1ea7n kh\u1edbp b\u1ecb t\u1eeb ch\u1ed1i tr\u00ean n\u1ebfn c\u00f3 kh\u1ed1i l\u01b0\u1ee3ng 0 ({1}); m\u00e3 t\u1ea1m ng\u1eebng th\u00ec kh\u00f4ng giao d\u1ecbch, \u0111\u1eb7t fill_zero_volume n\u1ebfu v\u1eabn mu\u1ed1n kh\u1edbp",
  "no bar of {0} has shown volume so far: its zero-volume bars were filled as if volume were unknown; give the bars a volume, or set fill_zero_volume to silence this": "ch\u01b0a n\u1ebfn n\u00e0o c\u1ee7a {0} c\u00f3 kh\u1ed1i l\u01b0\u1ee3ng: c\u00e1c n\u1ebfn kh\u1ed1i l\u01b0\u1ee3ng 0 \u0111\u01b0\u1ee3c kh\u1edbp nh\u01b0 th\u1ec3 kh\u00f4ng bi\u1ebft kh\u1ed1i l\u01b0\u1ee3ng; h\u00e3y th\u00eam kh\u1ed1i l\u01b0\u1ee3ng cho n\u1ebfn, ho\u1eb7c \u0111\u1eb7t fill_zero_volume \u0111\u1ec3 t\u1eaft l\u01b0u \u00fd n\u00e0y",
  "Simulated fills exceeded reported bar volume ({0}). Check volume units and set max_participation before relying on these fills.": "Kh\u1ed1i l\u01b0\u1ee3ng kh\u1edbp m\u00f4 ph\u1ecfng v\u01b0\u1ee3t kh\u1ed1i l\u01b0\u1ee3ng c\u1ee7a n\u1ebfn ({0}). H\u00e3y ki\u1ec3m tra \u0111\u01a1n v\u1ecb kh\u1ed1i l\u01b0\u1ee3ng v\u00e0 \u0111\u1eb7t max_participation tr\u01b0\u1edbc khi tin c\u00e1c l\u1ec7nh kh\u1edbp n\u00e0y.",
  "{0} fill(s) at the day's price limit ({1}): a buy at the ceiling or a sell at the floor waits behind a queue that bars do not show, so these fills are optimistic; max_participation caps their size": "{0} l\u1ec7nh kh\u1edbp \u1edf gi\u00e1 tr\u1ea7n ho\u1eb7c gi\u00e1 s\u00e0n trong ng\u00e0y ({1}): mua gi\u00e1 tr\u1ea7n hay b\u00e1n gi\u00e1 s\u00e0n ph\u1ea3i ch\u1edd sau h\u00e0ng \u0111\u1ee3i m\u00e0 n\u1ebfn kh\u00f4ng cho th\u1ea5y, n\u00ean c\u00e1c l\u1ec7nh kh\u1edbp n\u00e0y l\u00e0 l\u1ea1c quan; max_participation gi\u1edbi h\u1ea1n kh\u1ed1i l\u01b0\u1ee3ng c\u1ee7a ch\u00fang",
  "{0}: price limits were taken from the last close, but the exchange centres them on the previous session's average matched price; an order or a bar near a limit can be judged wrongly by the gap between the two prices": "{0}: gi\u00e1 tr\u1ea7n v\u00e0 gi\u00e1 s\u00e0n \u0111\u01b0\u1ee3c t\u00ednh t\u1eeb gi\u00e1 \u0111\u00f3ng c\u1eeda g\u1ea7n nh\u1ea5t, trong khi s\u00e0n l\u1ea5y gi\u00e1 kh\u1edbp b\u00ecnh qu\u00e2n c\u1ee7a phi\u00ean tr\u01b0\u1edbc l\u00e0m tham chi\u1ebfu; l\u1ec7nh ho\u1eb7c n\u1ebfn g\u1ea7n tr\u1ea7n, s\u00e0n c\u00f3 th\u1ec3 b\u1ecb x\u00e9t sai m\u1ed9t kho\u1ea3ng b\u1eb1ng ch\u00eanh l\u1ec7ch gi\u1eefa hai gi\u00e1 n\u00e0y",
  "{0}: {1} daily bar(s) {2} on days that are not trade dates of {3} (first {4} = {5} local); the engine never fills them. Check the stamps and declare their label (session=\"utc_date\" for bars stamped 00:00 UTC of their trade date; vietquant.data.sessions.normalize_daily)": "{0}: {1} n\u1ebfn ng\u00e0y r\u01a1i v\u00e0o ng\u00e0y kh\u00f4ng giao d\u1ecbch c\u1ee7a {3} (\u0111\u1ea7u ti\u00ean {4} = {5} gi\u1edd \u0111\u1ecba ph\u01b0\u01a1ng); engine kh\u00f4ng bao gi\u1edd kh\u1edbp l\u1ec7nh tr\u00ean c\u00e1c n\u1ebfn n\u00e0y. H\u00e3y ki\u1ec3m tra d\u1ea5u th\u1eddi gian v\u00e0 khai b\u00e1o nh\u00e3n c\u1ee7a n\u1ebfn (session=\"utc_date\" n\u1ebfu n\u1ebfn \u0111\u00f3ng d\u1ea5u 00:00 UTC c\u1ee7a ng\u00e0y giao d\u1ecbch; vietquant.data.sessions.normalize_daily)",
  "Idle cash earned interest (financing.cash_apr) but no risk-free rate is set, so Sharpe, Sortino and the probabilistic Sharpe count that interest as excess return. Set analysis.risk_free to the cash rate.": "Ti\u1ec1n nh\u00e0n r\u1ed7i \u0111\u01b0\u1ee3c h\u01b0\u1edfng l\u00e3i (financing.cash_apr) nh\u01b0ng ch\u01b0a \u0111\u1eb7t l\u00e3i su\u1ea5t phi r\u1ee7i ro, n\u00ean Sharpe, Sortino v\u00e0 Sharpe x\u00e1c su\u1ea5t t\u00ednh ph\u1ea7n l\u00e3i \u0111\u00f3 l\u00e0 l\u1ee3i su\u1ea5t v\u01b0\u1ee3t tr\u1ed9i. H\u00e3y \u0111\u1eb7t analysis.risk_free b\u1eb1ng l\u00e3i su\u1ea5t c\u1ee7a ti\u1ec1n nh\u00e0n r\u1ed7i.",
  "No transaction fees were charged. Stress fees and slippage before comparing returns.": "Ch\u01b0a t\u00ednh ph\u00ed giao d\u1ecbch. H\u00e3y th\u1eed l\u1ea1i v\u1edbi ph\u00ed v\u00e0 tr\u01b0\u1ee3t gi\u00e1 tr\u01b0\u1edbc khi so s\u00e1nh l\u1ee3i su\u1ea5t.",
  "No dated universe supplied. Check membership and delistings for survivorship bias.": "Ch\u01b0a khai b\u00e1o danh m\u1ee5c m\u00e3 theo ng\u00e0y. H\u00e3y ki\u1ec3m tra m\u00e3 v\u00e0o, ra v\u00e0 h\u1ee7y ni\u00eam y\u1ebft \u0111\u1ec3 tr\u00e1nh thi\u00ean l\u1ec7ch s\u1ed1ng s\u00f3t.",
  "No venue rules for {0} instrument(s). Price bands, trading sessions and share settlement are not enforced for them.": "{0} m\u00e3 ch\u01b0a c\u00f3 quy t\u1eafc s\u00e0n. Bi\u00ean \u0111\u1ed9 gi\u00e1, phi\u00ean giao d\u1ecbch v\u00e0 ng\u00e0y c\u1ed5 phi\u1ebfu v\u1ec1 kh\u00f4ng \u0111\u01b0\u1ee3c \u00e1p d\u1ee5ng cho c\u00e1c m\u00e3 n\u00e0y.",
  "No slippage model. Fill prices do not include a slippage adjustment.": "Ch\u01b0a c\u00f3 m\u00f4 h\u00ecnh tr\u01b0\u1ee3t gi\u00e1. Gi\u00e1 kh\u1edbp ch\u01b0a g\u1ed3m ph\u1ea7n tr\u01b0\u1ee3t gi\u00e1.",
  "A leverage cap is not a maintenance margin or liquidation model.": "Gi\u1edbi h\u1ea1n \u0111\u00f2n b\u1ea9y kh\u00f4ng thay cho m\u00f4 h\u00ecnh k\u00fd qu\u1ef9 duy tr\u00ec hay gi\u1ea3i ch\u1ea5p.",
  "The {0} frontier ends at {1} expected return, the highest the constraints allow.": "\u0110\u01b0\u1eddng bi\u00ean {0} k\u1ebft th\u00fac \u1edf l\u1ee3i su\u1ea5t k\u1ef3 v\u1ecdng {1}, m\u1ee9c cao nh\u1ea5t m\u00e0 c\u00e1c r\u00e0ng bu\u1ed9c cho ph\u00e9p.",
  "The {0} frontier: {1} of {2} points could not be computed: {3}": "\u0110\u01b0\u1eddng bi\u00ean {0}: kh\u00f4ng t\u00ednh \u0111\u01b0\u1ee3c {1} tr\u00ean {2} \u0111i\u1ec3m: {3}",
  "The {0} frontier could not be computed: {1}": "Kh\u00f4ng t\u00ednh \u0111\u01b0\u1ee3c \u0111\u01b0\u1eddng bi\u00ean {0}: {1}",
  "The time limit stopped the search early: fewer trials were run.": "H\u1ebft th\u1eddi gian n\u00ean vi\u1ec7c t\u00ecm ki\u1ebfm d\u1eebng s\u1edbm: s\u1ed1 l\u1ea7n th\u1eed \u00edt h\u01a1n d\u1ef1 ki\u1ebfn.",
  "{0} parameter sets were rejected by the engine and are not study trials.": "{0} b\u1ed9 tham s\u1ed1 b\u1ecb engine t\u1eeb ch\u1ed1i v\u00e0 kh\u00f4ng t\u00ednh l\u00e0 l\u1ea7n th\u1eed c\u1ee7a nghi\u00ean c\u1ee9u.",
  "{0} of the rows with a factor value could not enter an IC.": "{0} s\u1ed1 d\u00f2ng c\u00f3 gi\u00e1 tr\u1ecb nh\u00e2n t\u1ed1 kh\u00f4ng \u0111\u01b0a v\u00e0o t\u00ednh IC \u0111\u01b0\u1ee3c.",
  "{0} events could not be measured ({1}).": "{0} s\u1ef1 ki\u1ec7n kh\u00f4ng \u0111o \u0111\u01b0\u1ee3c ({1}).",
  "Abnormal returns depend on the expected-return model and the event dates; confidence intervals resample whole events and assume they are independent.": "L\u1ee3i su\u1ea5t b\u1ea5t th\u01b0\u1eddng ph\u1ee5 thu\u1ed9c v\u00e0o m\u00f4 h\u00ecnh l\u1ee3i su\u1ea5t k\u1ef3 v\u1ecdng v\u00e0 ng\u00e0y s\u1ef1 ki\u1ec7n; kho\u1ea3ng tin c\u1eady l\u1ea5y m\u1eabu l\u1ea1i t\u1eebng s\u1ef1 ki\u1ec7n v\u00e0 gi\u1ea3 \u0111\u1ecbnh c\u00e1c s\u1ef1 ki\u1ec7n \u0111\u1ed9c l\u1eadp v\u1edbi nhau.",
  "Kill switch armed: {0}": "C\u00f4ng t\u1eafc ng\u1eaft \u0111\u00e3 k\u00edch ho\u1ea1t: {0}",
  "The dataset has quality errors; review the issues table.": "D\u1eef li\u1ec7u c\u00f3 l\u1ed7i ch\u1ea5t l\u01b0\u1ee3ng; h\u00e3y xem b\u1ea3ng v\u1ea5n \u0111\u1ec1.",
  "Showing the {0} most severe of {1} issues.": "Hi\u1ec3n th\u1ecb {0} v\u1ea5n \u0111\u1ec1 nghi\u00eam tr\u1ecdng nh\u1ea5t trong {1} v\u1ea5n \u0111\u1ec1.",
  "roll {0} -> {1} on {2} precedes the data": "l\u1ea7n chuy\u1ec3n h\u1ee3p \u0111\u1ed3ng {0} -> {1} ng\u00e0y {2} n\u1eb1m tr\u01b0\u1edbc d\u1eef li\u1ec7u",
  "{0}: listed on {1} until {2} and again from {3}, with no delist_value or successor in between; a position is carried across as the same security (give the earlier listing a delist_value if it ended)": "{0}: ni\u00eam y\u1ebft tr\u00ean {1} \u0111\u1ebfn {2} r\u1ed3i ni\u00eam y\u1ebft l\u1ea1i t\u1eeb {3}, kh\u00f4ng c\u00f3 delist_value hay m\u00e3 k\u1ebf th\u1eeba \u1edf gi\u1eefa; v\u1ecb th\u1ebf \u0111\u01b0\u1ee3c gi\u1eef ti\u1ebfp nh\u01b0 c\u00f9ng m\u1ed9t ch\u1ee9ng kho\u00e1n (h\u00e3y khai b\u00e1o delist_value cho l\u1ea7n ni\u00eam y\u1ebft tr\u01b0\u1edbc n\u1ebfu n\u00f3 \u0111\u00e3 k\u1ebft th\u00fac)",
  "{0}: the reference close is from {1}, not from the previous session {2} (no bar; a missing bar or a suspension), so the adjustment factor uses a stale close": "{0}: gi\u00e1 \u0111\u00f3ng c\u1eeda tham chi\u1ebfu l\u00e0 c\u1ee7a ng\u00e0y {1}, kh\u00f4ng ph\u1ea3i c\u1ee7a phi\u00ean tr\u01b0\u1edbc {2} (kh\u00f4ng c\u00f3 n\u1ebfn: thi\u1ebfu n\u1ebfn ho\u1eb7c t\u1ea1m ng\u1eebng giao d\u1ecbch), n\u00ean h\u1ec7 s\u1ed1 \u0111i\u1ec1u ch\u1ec9nh d\u00f9ng gi\u00e1 c\u0169",
  "{0} cash dividend {1}: no payment_date, so it is credited as cash on the ex-date": "c\u1ed5 t\u1ee9c ti\u1ec1n m\u1eb7t {0} ng\u00e0y {1}: kh\u00f4ng c\u00f3 payment_date n\u00ean \u0111\u01b0\u1ee3c ghi c\u00f3 v\u00e0o ng\u00e0y giao d\u1ecbch kh\u00f4ng h\u01b0\u1edfng quy\u1ec1n",
  "{0} delisted on {1}: closed {2} at {3} ({4})": "{0} h\u1ee7y ni\u00eam y\u1ebft ng\u00e0y {1}: \u0111\u00f3ng {2} \u1edf gi\u00e1 {3} ({4})",
  "{0} expired on {1}: closed {2} at {3} ({4}); income tax {5}": "{0} \u0111\u00e1o h\u1ea1n ng\u00e0y {1}: \u0111\u00f3ng {2} \u1edf gi\u00e1 {3} ({4}); thu\u1ebf thu nh\u1eadp {5}",
  "{0} expired on {1}: closed {2} at {3} ({4})": "{0} \u0111\u00e1o h\u1ea1n ng\u00e0y {1}: \u0111\u00f3ng {2} \u1edf gi\u00e1 {3} ({4})",
  "{0} rights {1}: {2} new shares lapsed, the listing ended on {3} before their payment on {4}": "quy\u1ec1n mua {0} ng\u00e0y {1}: {2} c\u1ed5 phi\u1ebfu m\u1edbi h\u1ebft hi\u1ec7u l\u1ef1c v\u00ec m\u00e3 ng\u1eebng ni\u00eam y\u1ebft ng\u00e0y {3}, tr\u01b0\u1edbc h\u1ea1n n\u1ed9p ti\u1ec1n {4}",
  "{0} rights {1}: cash covers {2} of {3} new shares; the rest lapsed": "quy\u1ec1n mua {0} ng\u00e0y {1}: ti\u1ec1n ch\u1ec9 \u0111\u1ee7 cho {2} trong {3} c\u1ed5 phi\u1ebfu m\u1edbi; ph\u1ea7n c\u00f2n l\u1ea1i h\u1ebft hi\u1ec7u l\u1ef1c",
  "{0} became {1} on {2}: {3} shares are now {4}": "{0} \u0111\u1ed5i th\u00e0nh {1} ng\u00e0y {2}: {3} c\u1ed5 phi\u1ebfu nay l\u00e0 {4}",
  // holidays of the Vietnamese exchanges (vietquant/markets/vn_calendar.py)
  "Tet": "T\u1ebft",
  "New Year": "T\u1ebft D\u01b0\u01a1ng l\u1ecbch",
  "New Year (compensation for Sunday 1 Jan)": "T\u1ebft D\u01b0\u01a1ng l\u1ecbch (ngh\u1ec9 b\u00f9 Ch\u1ee7 nh\u1eadt 1/1)",
  "New Year bridge day (Saturday 10 Jan is a non-trading make-up day)": "Ngh\u1ec9 T\u1ebft D\u01b0\u01a1ng l\u1ecbch (th\u1ee9 B\u1ea3y 10/1 l\u00e0m b\u00f9, kh\u00f4ng giao d\u1ecbch)",
  "Hung Kings": "Gi\u1ed7 T\u1ed5 H\u00f9ng V\u01b0\u01a1ng",
  "Hung Kings (compensation for Sunday 26 Apr)": "Gi\u1ed7 T\u1ed5 H\u00f9ng V\u01b0\u01a1ng (ngh\u1ec9 b\u00f9 Ch\u1ee7 nh\u1eadt 26/4)",
  "Reunification Day": "Ng\u00e0y Gi\u1ea3i ph\u00f3ng mi\u1ec1n Nam 30/4",
  "Reunification Day / Labour Day / Hung Kings (compensation)": "30/4, 1/5 v\u00e0 Gi\u1ed7 T\u1ed5 H\u00f9ng V\u01b0\u01a1ng (ngh\u1ec9 b\u00f9)",
  "Reunification/Labour bridge day": "Ngh\u1ec9 n\u1ed1i ng\u00e0y 30/4 v\u00e0 1/5",
  "Labour Day": "Qu\u1ed1c t\u1ebf Lao \u0111\u1ed9ng 1/5",
  "Labour Day (compensation for Saturday 1 May)": "Qu\u1ed1c t\u1ebf Lao \u0111\u1ed9ng (ngh\u1ec9 b\u00f9 th\u1ee9 B\u1ea3y 1/5)",
  "War Invalids and Martyrs Day": "Ng\u00e0y Th\u01b0\u01a1ng binh - Li\u1ec7t s\u0129 27/7",
  "National Day": "Qu\u1ed1c kh\u00e1nh",
  "National Day (adjacent day)": "Qu\u1ed1c kh\u00e1nh (ng\u00e0y li\u1ec1n k\u1ec1)",
  "National Day (compensation)": "Qu\u1ed1c kh\u00e1nh (ngh\u1ec9 b\u00f9)",
  "National Day (Saturday 22 Aug is a non-trading make-up day)": "Qu\u1ed1c kh\u00e1nh (th\u1ee9 B\u1ea3y 22/8 l\u00e0m b\u00f9, kh\u00f4ng giao d\u1ecbch)",
  "Vietnam Culture Day": "Ng\u00e0y V\u0103n h\u00f3a Vi\u1ec7t Nam 24/11",
  "{0} \u00b7 Closed: {1}": "{0} \u00b7 \u0110\u00f3ng c\u1eeda: {1}",
  "Venue rules are modelled from public exchange documents; broker commissions, taxes and margins are defaults to override. Check the exchange before trading.": "Quy t\u1eafc s\u00e0n \u0111\u01b0\u1ee3c m\u00f4 h\u00ecnh h\u00f3a t\u1eeb t\u00e0i li\u1ec7u c\u00f4ng khai c\u1ee7a s\u1edf; ph\u00ed m\u00f4i gi\u1edbi, thu\u1ebf v\u00e0 k\u00fd qu\u1ef9 l\u00e0 gi\u00e1 tr\u1ecb m\u1eb7c \u0111\u1ecbnh, h\u00e3y thay b\u1eb1ng s\u1ed1 c\u1ee7a b\u1ea1n. Ki\u1ec3m tra v\u1edbi s\u1edf tr\u01b0\u1edbc khi giao d\u1ecbch.",
  // data quality (vietquant/data/inspect.py)
  "timestamp already present; first row kept": "th\u1eddi \u0111i\u1ec3m \u0111\u00e3 c\u00f3; gi\u1eef d\u00f2ng \u0111\u1ea7u ti\u00ean",
  "timestamp precedes the previous row ({0})": "th\u1eddi \u0111i\u1ec3m s\u1edbm h\u01a1n d\u00f2ng tr\u01b0\u1edbc ({0})",
  "no UTC offset: read as UTC; the loader refuses it (pass tz=)": "kh\u00f4ng c\u00f3 \u0111\u1ed9 l\u1ec7ch UTC: \u0111\u01b0\u1ee3c \u0111\u1ecdc l\u00e0 UTC; b\u1ed9 n\u1ea1p d\u1eef li\u1ec7u s\u1ebd t\u1eeb ch\u1ed1i (h\u00e3y truy\u1ec1n tz=)",
  "not a number: {0}": "kh\u00f4ng ph\u1ea3i s\u1ed1: {0}",
  "missing or non-positive {0}": "thi\u1ebfu ho\u1eb7c kh\u00f4ng d\u01b0\u01a1ng: {0}",
  "inconsistent OHLC o={0} h={1} l={2} c={3}": "OHLC kh\u00f4ng nh\u1ea5t qu\u00e1n o={0} h={1} l={2} c={3}",
  "volume {0} is negative": "kh\u1ed1i l\u01b0\u1ee3ng {0} l\u00e0 s\u1ed1 \u00e2m",
  "volume is zero": "kh\u1ed1i l\u01b0\u1ee3ng b\u1eb1ng 0",
  "{0} missing session(s) between {1} and {2}": "thi\u1ebfu {0} phi\u00ean gi\u1eefa {1} v\u00e0 {2}",
  "{0} missing bar(s) between {1} and {2}": "thi\u1ebfu {0} n\u1ebfn gi\u1eefa {1} v\u00e0 {2}",
  "{0} missing bar(s) in the {1} session of {2} ({3} expected)": "thi\u1ebfu {0} n\u1ebfn trong phi\u00ean {1} c\u1ee7a {2} (c\u1ea7n c\u00f3 {3})",
  "{0} consecutive bars at close {1} until {2}": "{0} n\u1ebfn li\u00ean ti\u1ebfp c\u00f9ng gi\u00e1 \u0111\u00f3ng c\u1eeda {1} \u0111\u1ebfn {2}",
  "close-to-close move {0}": "bi\u1ebfn \u0111\u1ed9ng gi\u1eefa hai gi\u00e1 \u0111\u00f3ng c\u1eeda {0}",
  "close-to-close move {0}, robust z {1}": "bi\u1ebfn \u0111\u1ed9ng gi\u1eefa hai gi\u00e1 \u0111\u00f3ng c\u1eeda {0}, z v\u1eefng {1}",
  "dated {0} by its local date: not a trade date of {1}": "ng\u00e0y {0} theo ng\u00e0y \u0111\u1ecba ph\u01b0\u01a1ng: kh\u00f4ng ph\u1ea3i ng\u00e0y giao d\u1ecbch c\u1ee7a {1}",
  "dated {0} by label {1}: not a trade date of {2}": "ng\u00e0y {0} theo nh\u00e3n {1}: kh\u00f4ng ph\u1ea3i ng\u00e0y giao d\u1ecbch c\u1ee7a {2}",
  "{0} h after {1}: one daily series on two clocks (the bar engine refuses it)": "c\u00e1ch {1} {0} gi\u1edd: m\u1ed9t chu\u1ed7i ng\u00e0y theo hai c\u00e1ch \u0111\u00f3ng d\u1ea5u gi\u1edd (engine n\u1ebfn t\u1eeb ch\u1ed1i)",
  // reinforcement learning (vietquant/rl)
  "Multi-asset allocation: target weights, turnover costs, leverage limits.": "Ph\u00e2n b\u1ed5 nhi\u1ec1u t\u00e0i s\u1ea3n: t\u1ef7 tr\u1ecdng m\u1ee5c ti\u00eau, chi ph\u00ed v\u00f2ng quay, gi\u1edbi h\u1ea1n \u0111\u00f2n b\u1ea9y.",
  "Optimal execution of a parent order in the limit-order-book simulator.": "Th\u1ef1c thi t\u1ed1i \u01b0u m\u1ed9t l\u1ec7nh m\u1eb9 trong tr\u00ecnh m\u00f4 ph\u1ecfng s\u1ed5 l\u1ec7nh gi\u1edbi h\u1ea1n.",
  "Two-sided quoting in the limit-order-book simulator with inventory limits.": "B\u00e1o gi\u00e1 hai ph\u00eda trong tr\u00ecnh m\u00f4 ph\u1ecfng s\u1ed5 l\u1ec7nh gi\u1edbi h\u1ea1n, c\u00f3 gi\u1edbi h\u1ea1n t\u1ed3n kho.",
  "A market maker or trader among simulated noise, value, trend, maker and informed agents.": "M\u1ed9t nh\u00e0 t\u1ea1o l\u1eadp th\u1ecb tr\u01b0\u1eddng ho\u1eb7c nh\u00e0 giao d\u1ecbch gi\u1eefa c\u00e1c t\u00e1c t\u1eed m\u00f4 ph\u1ecfng: nhi\u1ec5u, gi\u00e1 tr\u1ecb, xu h\u01b0\u1edbng, t\u1ea1o l\u1eadp v\u00e0 c\u00f3 th\u00f4ng tin.",
  "Deep hedging of a short option book with costs under GBM, Heston or Merton dynamics.": "Ph\u00f2ng ng\u1eeba s\u00e2u m\u1ed9t danh m\u1ee5c quy\u1ec1n ch\u1ecdn b\u00e1n c\u00f3 chi ph\u00ed, theo \u0111\u1ed9ng l\u1ef1c GBM, Heston ho\u1eb7c Merton.",
  "American/Bermudan exercise as optimal stopping, with LSM and binomial baselines.": "Th\u1ef1c hi\u1ec7n quy\u1ec1n ch\u1ecdn ki\u1ec3u M\u1ef9/Bermuda nh\u01b0 b\u00e0i to\u00e1n d\u1eebng t\u1ed1i \u01b0u, v\u1edbi m\u1ed1c LSM v\u00e0 nh\u1ecb th\u1ee9c.",
  "Almgren-Chriss optimal liquidation: mean-variance, multi-asset, stochastic liquidity.": "Thanh l\u00fd t\u1ed1i \u01b0u Almgren-Chriss: trung b\u00ecnh \u2013 ph\u01b0\u01a1ng sai, nhi\u1ec1u t\u00e0i s\u1ea3n, thanh kho\u1ea3n ng\u1eabu nhi\u00ean.",
  "Smart order routing across venues with drifting hidden fill quality; regret vs oracle.": "\u0110\u1ecbnh tuy\u1ebfn l\u1ec7nh th\u00f4ng minh gi\u1eefa c\u00e1c s\u00e0n v\u1edbi ch\u1ea5t l\u01b0\u1ee3ng kh\u1edbp \u1ea9n thay \u0111\u1ed5i d\u1ea7n; so v\u1edbi ph\u01b0\u01a1ng \u00e1n bi\u1ebft tr\u01b0\u1edbc.",
  "Position taking through the event runtime (risk engine, OMS, simulated venue).": "M\u1edf v\u1ecb th\u1ebf qua m\u00f4i tr\u01b0\u1eddng s\u1ef1 ki\u1ec7n (b\u1ed9 m\u00e1y r\u1ee7i ro, OMS, s\u00e0n m\u00f4 ph\u1ecfng).",
  "Merton consumption-investment and goal-based wealth management (risky asset and cash).": "Ti\u00eau d\u00f9ng \u2013 \u0111\u1ea7u t\u01b0 Merton v\u00e0 qu\u1ea3n l\u00fd t\u00e0i s\u1ea3n theo m\u1ee5c ti\u00eau (t\u00e0i s\u1ea3n r\u1ee7i ro v\u00e0 ti\u1ec1n m\u1eb7t).",
  "Cointegrated-pair statistical arbitrage with a Kalman or rolling-OLS hedge ratio.": "Ch\u00eanh l\u1ec7ch gi\u00e1 th\u1ed1ng k\u00ea tr\u00ean c\u1eb7p \u0111\u1ed3ng t\u00edch h\u1ee3p, v\u1edbi t\u1ef7 l\u1ec7 ph\u00f2ng ng\u1eeba Kalman ho\u1eb7c OLS tr\u01b0\u1ee3t.",
  "Multi-asset statistical arbitrage on out-of-sample PCA factor residuals (OU baseline).": "Ch\u00eanh l\u1ec7ch gi\u00e1 th\u1ed1ng k\u00ea nhi\u1ec1u t\u00e0i s\u1ea3n tr\u00ean ph\u1ea7n d\u01b0 nh\u00e2n t\u1ed1 PCA ngo\u00e0i m\u1eabu (m\u1ed1c OU).",
  "Vietnamese stocks under HOSE/HNX/UPCoM rules: price bands, lots, T+2, sell tax, ATO/ATC.": "C\u1ed5 phi\u1ebfu Vi\u1ec7t Nam theo quy t\u1eafc HOSE/HNX/UPCoM: bi\u00ean gi\u00e1, l\u00f4, T+2, thu\u1ebf b\u00e1n, ATO/ATC.",
  "Pick one of several trading strategies each period (bandit); regret vs best in hindsight.": "Ch\u1ecdn m\u1ed9t trong nhi\u1ec1u chi\u1ebfn l\u01b0\u1ee3c m\u1ed7i k\u1ef3 (bandit); so v\u1edbi l\u1ef1a ch\u1ecdn t\u1ed1t nh\u1ea5t khi nh\u00ecn l\u1ea1i.",
  "Environment-defined step reward; episode return = sum of step rewards.": "Ph\u1ea7n th\u01b0\u1edfng m\u1ed7i b\u01b0\u1edbc do m\u00f4i tr\u01b0\u1eddng \u0111\u1ecbnh ngh\u0129a; l\u1ee3i su\u1ea5t t\u1eadp = t\u1ed5ng ph\u1ea7n th\u01b0\u1edfng c\u00e1c b\u01b0\u1edbc.",
  "Step reward: {0}. Episode return = sum of step rewards.": "Ph\u1ea7n th\u01b0\u1edfng m\u1ed7i b\u01b0\u1edbc: {0}. L\u1ee3i su\u1ea5t t\u1eadp = t\u1ed5ng ph\u1ea7n th\u01b0\u1edfng c\u00e1c b\u01b0\u1edbc.",
  "{0}, relative to an equal-weight benchmark": "{0}, so v\u1edbi danh m\u1ee5c tham chi\u1ebfu t\u1ef7 tr\u1ecdng \u0111\u1ec1u",
  "log(1 + equity return) of each step, after costs": "log(1 + l\u1ee3i su\u1ea5t v\u1ed1n) c\u1ee7a m\u1ed7i b\u01b0\u1edbc, sau chi ph\u00ed",
  "equity change of each step after costs, in initial-equity units": "thay \u0111\u1ed5i v\u1ed1n c\u1ee7a m\u1ed7i b\u01b0\u1edbc sau chi ph\u00ed, t\u00ednh theo v\u1ed1n ban \u0111\u1ea7u",
  "differential Sharpe ratio increment (Moody & Saffell, 2001)": "m\u1ee9c t\u0103ng c\u1ee7a Sharpe vi ph\u00e2n (Moody & Saffell, 2001)",
  "log return minus drawdown_penalty x drawdown change minus turnover_penalty x turnover": "l\u1ee3i su\u1ea5t log tr\u1eeb drawdown_penalty x thay \u0111\u1ed5i s\u1ee5t gi\u1ea3m tr\u1eeb turnover_penalty x v\u00f2ng quay",
  "change in mark-to-mid PnL minus inventory_penalty x (inventory / order_size)^2": "thay \u0111\u1ed5i l\u00e3i l\u1ed7 theo gi\u00e1 gi\u1eefa tr\u1eeb inventory_penalty x (t\u1ed3n kho / order_size)^2",
  "change in mark-to-mid PnL": "thay \u0111\u1ed5i l\u00e3i l\u1ed7 theo gi\u00e1 gi\u1eefa",
  "asymmetrically dampened PnL change (Spooner et al., 2018) minus inventory_penalty x (inventory / order_size)^2": "thay \u0111\u1ed5i l\u00e3i l\u1ed7 gi\u1ea3m ch\u1ea5n b\u1ea5t \u0111\u1ed1i x\u1ee9ng (Spooner v\u00e0 c\u1ed9ng s\u1ef1, 2018) tr\u1eeb inventory_penalty x (t\u1ed3n kho / order_size)^2",
  "environment reward": "ph\u1ea7n th\u01b0\u1edfng c\u1ee7a m\u00f4i tr\u01b0\u1eddng",
  "Step reward: minus the implementation shortfall of the step's fills in ticks per unit of the parent order, minus risk_aversion x (remaining / quantity)^2 / n_steps. Episode return = minus the total shortfall; leftovers are force-completed at the horizon.": "Ph\u1ea7n th\u01b0\u1edfng m\u1ed7i b\u01b0\u1edbc: \u00e2m c\u1ee7a m\u1ee9c h\u1ee5t th\u1ef1c thi (implementation shortfall) c\u1ee7a c\u00e1c l\u1ec7nh kh\u1edbp trong b\u01b0\u1edbc, t\u00ednh b\u1eb1ng tick tr\u00ean m\u1ed7i \u0111\u01a1n v\u1ecb l\u1ec7nh m\u1eb9, tr\u1eeb risk_aversion x (c\u00f2n l\u1ea1i / kh\u1ed1i l\u01b0\u1ee3ng)^2 / n_steps. L\u1ee3i su\u1ea5t t\u1eadp = \u00e2m c\u1ee7a t\u1ed5ng m\u1ee9c h\u1ee5t; ph\u1ea7n c\u00f2n l\u1ea1i b\u1ecb kh\u1edbp b\u1eaft bu\u1ed9c \u1edf cu\u1ed1i k\u1ef3.",
  "The agent's mean advantage over {0} ({1}) is not significant (paired p = {2}).": "L\u1ee3i th\u1ebf trung b\u00ecnh c\u1ee7a t\u00e1c t\u1eed so v\u1edbi {0} ({1}) kh\u00f4ng c\u00f3 \u00fd ngh\u0129a th\u1ed1ng k\u00ea (p gh\u00e9p c\u1eb7p = {2}).",
  "The agent's difference from {0} ({1}) is exact for the one path both replay, and untested.": "Ch\u00eanh l\u1ec7ch c\u1ee7a t\u00e1c t\u1eed so v\u1edbi {0} ({1}) l\u00e0 s\u1ed1 ch\u00ednh x\u00e1c cho m\u1ed9t \u0111\u01b0\u1eddng m\u00e0 c\u1ea3 hai c\u00f9ng ch\u1ea1y l\u1ea1i, v\u00e0 ch\u01b0a \u0111\u01b0\u1ee3c ki\u1ec3m \u0111\u1ecbnh.",
  "The {0} test episodes are identical for {1} (1 distinct path, e.g. one data window whatever the seed): no confidence interval, and no p-value between two such policies.": "{0} t\u1eadp ki\u1ec3m tra gi\u1ed1ng h\u1ec7t nhau v\u1edbi {1} (ch\u1ec9 m\u1ed9t \u0111\u01b0\u1eddng, v\u00ed d\u1ee5 m\u1ed9t c\u1eeda s\u1ed5 d\u1eef li\u1ec7u cho m\u1ecdi seed): kh\u00f4ng c\u00f3 kho\u1ea3ng tin c\u1eady v\u00e0 kh\u00f4ng c\u00f3 p-value gi\u1eefa hai ch\u00ednh s\u00e1ch nh\u01b0 v\u1eady.",
  "{0}/{1}: every logged trajectory has zero importance weight (the policy never follows the behaviour for a whole episode); no estimate": "{0}/{1}: m\u1ecdi qu\u1ef9 \u0111\u1ea1o \u0111\u00e3 ghi \u0111\u1ec1u c\u00f3 tr\u1ecdng s\u1ed1 b\u1eb1ng 0 (ch\u00ednh s\u00e1ch kh\u00f4ng l\u1ea7n n\u00e0o theo ch\u00ednh s\u00e1ch h\u00e0nh vi tr\u1ecdn m\u1ed9t t\u1eadp); kh\u00f4ng c\u00f3 \u01b0\u1edbc l\u01b0\u1ee3ng",
  "{0}/{1}: no logged trajectory has non-zero weight; the estimator is undefined (no estimate)": "{0}/{1}: kh\u00f4ng qu\u1ef9 \u0111\u1ea1o \u0111\u00e3 ghi n\u00e0o c\u00f3 tr\u1ecdng s\u1ed1 kh\u00e1c 0; b\u1ed9 \u01b0\u1edbc l\u01b0\u1ee3ng kh\u00f4ng x\u00e1c \u0111\u1ecbnh (kh\u00f4ng c\u00f3 \u01b0\u1edbc l\u01b0\u1ee3ng)",
  "{0}/{1}: effective sample size is {2} of the episodes (< {3}); the estimate rests on a few trajectories": "{0}/{1}: c\u1ee1 m\u1eabu hi\u1ec7u d\u1ee5ng ch\u1ec9 b\u1eb1ng {2} s\u1ed1 t\u1eadp (< {3}); \u01b0\u1edbc l\u01b0\u1ee3ng d\u1ef1a tr\u00ean v\u00e0i qu\u1ef9 \u0111\u1ea1o",
  "OPE ({0}) ranks the policies {1} but online evaluation ranks them {2}: do not trust the offline ranking": "OPE ({0}) x\u1ebfp h\u1ea1ng c\u00e1c ch\u00ednh s\u00e1ch {1} nh\u01b0ng \u0111\u00e1nh gi\u00e1 tr\u1ef1c tuy\u1ebfn x\u1ebfp {2}: \u0111\u1eebng tin th\u1ee9 h\u1ea1ng ngo\u1ea1i tuy\u1ebfn",
  "fixed-data environment: the logged data and every OPE estimate describe the in-period value (bars up to split.train_end); the online value is out-of-period (bars from split.test_start), so OPE and online need not agree": "m\u00f4i tr\u01b0\u1eddng d\u1eef li\u1ec7u c\u1ed1 \u0111\u1ecbnh: d\u1eef li\u1ec7u \u0111\u00e3 ghi v\u00e0 m\u1ecdi \u01b0\u1edbc l\u01b0\u1ee3ng OPE m\u00f4 t\u1ea3 gi\u00e1 tr\u1ecb trong k\u1ef3 (c\u00e1c n\u1ebfn \u0111\u1ebfn split.train_end); gi\u00e1 tr\u1ecb tr\u1ef1c tuy\u1ebfn l\u00e0 ngo\u00e0i k\u1ef3 (c\u00e1c n\u1ebfn t\u1eeb split.test_start), n\u00ean OPE v\u00e0 tr\u1ef1c tuy\u1ebfn kh\u00f4ng nh\u1ea5t thi\u1ebft kh\u1edbp nhau",
  "Simulation study on a synthetic environment: value estimates describe the simulator, not live markets, and are not investment advice.": "Nghi\u00ean c\u1ee9u m\u00f4 ph\u1ecfng tr\u00ean m\u00f4i tr\u01b0\u1eddng t\u1ed5ng h\u1ee3p: c\u00e1c \u01b0\u1edbc l\u01b0\u1ee3ng gi\u00e1 tr\u1ecb m\u00f4 t\u1ea3 tr\u00ecnh m\u00f4 ph\u1ecfng, kh\u00f4ng ph\u1ea3i th\u1ecb tr\u01b0\u1eddng th\u1eadt, v\u00e0 kh\u00f4ng ph\u1ea3i khuy\u1ebfn ngh\u1ecb \u0111\u1ea7u t\u01b0.",
  "hedge ratio": "t\u1ef7 l\u1ec7 ph\u00f2ng h\u1ed9",
  "std return": "\u0111\u1ed9 l\u1ec7ch chu\u1ea9n l\u1ee3i su\u1ea5t",
  "se return": "sai s\u1ed1 chu\u1ea9n l\u1ee3i su\u1ea5t",
  "diff mean": "ch\u00eanh l\u1ec7ch trung b\u00ecnh",
  "episodes per learner": "s\u1ed1 t\u1eadp m\u1ed7i t\u00e1c t\u1eed h\u1ecdc",
  "learned return.{0}": "l\u1ee3i su\u1ea5t \u0111\u00e3 h\u1ecdc.{0}",
  "return:{0}": "l\u1ee3i su\u1ea5t:{0}",
  "total": "t\u1ed5ng",
  "value": "gi\u00e1 tr\u1ecb",
  // studies (vietquant/research/study.py)
  "walk-forward over {0} folds": "walk-forward qua {0} fold",
  "Only recorded trials count. Completeness and independence are not verified.": "Ch\u1ec9 t\u00ednh c\u00e1c l\u1ea7n th\u1eed \u0111\u00e3 ghi. Ch\u01b0a ki\u1ec3m ch\u1ee9ng vi\u1ec7c ghi \u0111\u1ee7 v\u00e0 t\u00ednh \u0111\u1ed9c l\u1eadp.",
  "A trial sequence gap or count mismatch indicates missing ledger rows.": "S\u1ed1 th\u1ee9 t\u1ef1 ho\u1eb7c s\u1ed1 l\u01b0\u1ee3ng l\u1ea7n th\u1eed kh\u00f4ng kh\u1edbp: s\u1ed5 ghi b\u1ecb thi\u1ebfu d\u00f2ng.",
  "No pooled winner: incompatible or unknown clocks or risk-free bases.": "Kh\u00f4ng ch\u1ecdn \u0111\u01b0\u1ee3c l\u1ea7n th\u1eed t\u1ed1t nh\u1ea5t chung: t\u1ea7n su\u1ea5t ho\u1eb7c c\u01a1 s\u1edf phi r\u1ee7i ro kh\u00f4ng t\u01b0\u01a1ng th\u00edch hay ch\u01b0a r\u00f5.",
  "Raw returns use a zero hurdle; cash carry is not evidence of skill.": "L\u1ee3i su\u1ea5t th\u00f4 so v\u1edbi m\u1ee9c 0; ti\u1ec1n l\u00e3i c\u1ee7a ti\u1ec1n m\u1eb7t kh\u00f4ng ph\u1ea3i b\u1eb1ng ch\u1ee9ng v\u1ec1 k\u1ef9 n\u0103ng.",
  "Fewer than 2 trials: significance cannot be deflated.": "\u00cdt h\u01a1n 2 l\u1ea7n th\u1eed: kh\u00f4ng th\u1ec3 gi\u1ea3m ph\u00e1t m\u1ee9c \u00fd ngh\u0129a.",
  "The best trial has fewer than {0} observations.": "L\u1ea7n th\u1eed t\u1ed1t nh\u1ea5t c\u00f3 \u00edt h\u01a1n {0} quan s\u00e1t.",
  "The best per-period Sharpe {0} does not clear the expected maximum {1} of {2} unskilled trials with confidence {3} (deflated probability {4}).": "Sharpe m\u1ed7i k\u1ef3 t\u1ed1t nh\u1ea5t {0} kh\u00f4ng v\u01b0\u1ee3t m\u1ee9c t\u1ed1i \u0111a k\u1ef3 v\u1ecdng {1} c\u1ee7a {2} l\u1ea7n th\u1eed kh\u00f4ng c\u00f3 k\u1ef9 n\u0103ng \u1edf \u0111\u1ed9 tin c\u1eady {3} (x\u00e1c su\u1ea5t gi\u1ea3m ph\u00e1t {4}).",
  "After deflating for {0} trials the best Sharpe still clears the expected maximum {1} (probability {2}).": "Sau khi gi\u1ea3m ph\u00e1t theo {0} l\u1ea7n th\u1eed, Sharpe t\u1ed1t nh\u1ea5t v\u1eabn v\u01b0\u1ee3t m\u1ee9c t\u1ed1i \u0111a k\u1ef3 v\u1ecdng {1} (x\u00e1c su\u1ea5t {2}).",
  "Some configs were recorded more than once; every repeat still counts.": "M\u1ed9t s\u1ed1 c\u1ea5u h\u00ecnh \u0111\u01b0\u1ee3c ghi nhi\u1ec1u l\u1ea7n; m\u1ed7i l\u1ea7n l\u1eb7p v\u1eabn \u0111\u01b0\u1ee3c t\u00ednh.",
  "PBO {0} > 0.5: the in-sample winner usually ranks below the median out of sample.": "PBO {0} > 0,5: l\u1ea7n th\u1eed th\u1eafng trong m\u1eabu th\u01b0\u1eddng x\u1ebfp d\u01b0\u1edbi trung v\u1ecb ngo\u00e0i m\u1eabu.",
  "Trials on comparable bars were recorded with clocks of {0} periods a year; they are compared per period, and the best trial is annualised with {1}, the clock of its own bars.": "C\u00e1c l\u1ea7n th\u1eed tr\u00ean n\u1ebfn t\u01b0\u01a1ng \u0111\u01b0\u01a1ng \u0111\u01b0\u1ee3c ghi v\u1edbi {0} k\u1ef3 m\u1ed7i n\u0103m; ch\u00fang \u0111\u01b0\u1ee3c so theo t\u1eebng k\u1ef3, v\u00e0 l\u1ea7n th\u1eed t\u1ed1t nh\u1ea5t \u0111\u01b0\u1ee3c quy n\u0103m v\u1edbi {1}, t\u1ea7n su\u1ea5t c\u1ee7a ch\u00ednh c\u00e1c n\u1ebfn \u0111\u00f3.",
  "The best trial's lag-1 autocorrelation {0} exceeds 2/sqrt(T) = {1}: its returns hold fewer independent observations than periods. The lower deflated probability is judged: {2} with it, {3} for independent returns.": "T\u1ef1 t\u01b0\u01a1ng quan b\u1eadc 1 c\u1ee7a l\u1ea7n th\u1eed t\u1ed1t nh\u1ea5t {0} v\u01b0\u1ee3t 2/sqrt(T) = {1}: l\u1ee3i su\u1ea5t c\u00f3 \u00edt quan s\u00e1t \u0111\u1ed9c l\u1eadp h\u01a1n s\u1ed1 k\u1ef3. K\u1ebft lu\u1eadn d\u00f9ng x\u00e1c su\u1ea5t gi\u1ea3m ph\u00e1t th\u1ea5p h\u01a1n: {2} khi t\u00ednh t\u1ef1 t\u01b0\u01a1ng quan, {3} n\u1ebfu l\u1ee3i su\u1ea5t \u0111\u1ed9c l\u1eadp.",
  "The trials' Sharpe ratios vary less than unskilled trials with the same return correlations would (variance {0} against {1} expected, p = {2}): they look like a selected subset of a larger search. With the expected spread the deflated probability is {3}.": "Sharpe c\u1ee7a c\u00e1c l\u1ea7n th\u1eed bi\u1ebfn \u0111\u1ed9ng \u00edt h\u01a1n m\u1ee9c c\u1ee7a nh\u1eefng l\u1ea7n th\u1eed kh\u00f4ng c\u00f3 k\u1ef9 n\u0103ng c\u00f9ng t\u01b0\u01a1ng quan (ph\u01b0\u01a1ng sai {0} so v\u1edbi k\u1ef3 v\u1ecdng {1}, p = {2}): tr\u00f4ng nh\u01b0 m\u1ed9t ph\u1ea7n \u0111\u01b0\u1ee3c ch\u1ecdn t\u1eeb m\u1ed9t cu\u1ed9c t\u00ecm ki\u1ebfm l\u1edbn h\u01a1n. V\u1edbi \u0111\u1ed9 ph\u00e2n t\u00e1n k\u1ef3 v\u1ecdng, x\u00e1c su\u1ea5t gi\u1ea3m ph\u00e1t l\u00e0 {3}.",
  "{0} of {1} trials were recorded earlier with the same config, timestamps and data in other studies: {2}. That search is not counted here.": "{0} trong {1} l\u1ea7n th\u1eed \u0111\u00e3 \u0111\u01b0\u1ee3c ghi tr\u01b0\u1edbc \u0111\u00f3 v\u1edbi c\u00f9ng c\u1ea5u h\u00ecnh, th\u1eddi \u0111i\u1ec3m v\u00e0 d\u1eef li\u1ec7u trong nghi\u00ean c\u1ee9u kh\u00e1c: {2}. Cu\u1ed9c t\u00ecm ki\u1ebfm \u0111\u00f3 kh\u00f4ng \u0111\u01b0\u1ee3c t\u00ednh \u1edf \u0111\u00e2y.",
  "MinTRL: the best Sharpe is not positive; no track record is long enough.": "MinTRL: Sharpe t\u1ed1t nh\u1ea5t kh\u00f4ng d\u01b0\u01a1ng; kh\u00f4ng \u0111\u1ed9 d\u00e0i l\u1ecbch s\u1eed n\u00e0o l\u00e0 \u0111\u1ee7.",
  "MinTRL: the best trial has {0} observations but needs {1} for {2} confidence that its Sharpe is above zero (before deflating).": "MinTRL: l\u1ea7n th\u1eed t\u1ed1t nh\u1ea5t c\u00f3 {0} quan s\u00e1t nh\u01b0ng c\u1ea7n {1} \u0111\u1ec3 tin c\u1eady {2} r\u1eb1ng Sharpe l\u1edbn h\u01a1n 0 (tr\u01b0\u1edbc khi gi\u1ea3m ph\u00e1t).",
  "MinBTL: {0} trials need {1} years of data before an annualised Sharpe of {2} stops being expected from noise; the best trial has {3}.": "MinBTL: {0} l\u1ea7n th\u1eed c\u1ea7n {1} n\u0103m d\u1eef li\u1ec7u \u0111\u1ec3 m\u1ed9t Sharpe quy n\u0103m {2} kh\u00f4ng c\u00f2n l\u00e0 m\u1ee9c c\u00f3 th\u1ec3 \u0111\u1ebfn t\u1eeb nhi\u1ec5u; l\u1ea7n th\u1eed t\u1ed1t nh\u1ea5t c\u00f3 {3} n\u0103m.",
  "Haircut Sharpe (Harvey-Liu, BHY, {0} tests): annualised {1} becomes {2} ({3} haircut).": "Sharpe chi\u1ebft kh\u1ea5u (Harvey-Liu, BHY, {0} ph\u00e9p ki\u1ec3m \u0111\u1ecbnh): quy n\u0103m {1} c\u00f2n {2} (gi\u1ea3m {3}).",
  "SPA (Hansen) p = {0}: the best of {1} aligned trials is not significantly better than {2} after the search (Reality Check p = {3}).": "SPA (Hansen) p = {0}: l\u1ea7n th\u1eed t\u1ed1t nh\u1ea5t trong {1} l\u1ea7n th\u1eed c\u00f9ng k\u1ef3 kh\u00f4ng t\u1ed1t h\u01a1n {2} m\u1ed9t c\u00e1ch c\u00f3 \u00fd ngh\u0129a sau khi t\u00ecm ki\u1ebfm (Reality Check p = {3}).",
  "SPA (Hansen) p = {0}; Romano-Wolf StepM finds {1} of {2} aligned trials superior to {3} at the family-wise level {4}.": "SPA (Hansen) p = {0}; Romano-Wolf StepM t\u00ecm th\u1ea5y {1} trong {2} l\u1ea7n th\u1eed c\u00f9ng k\u1ef3 v\u01b0\u1ee3t {3} \u1edf m\u1ee9c sai l\u1ea7m to\u00e0n h\u1ecd {4}.",
  "SPA (Hansen) p = {0}; Romano-Wolf StepM finds {1} of {2} aligned trials superior to zero at the family-wise level {3}. Against zero, market exposure alone can pass: a long-only study needs a market benchmark (Study.report(benchmark=...)) to test excess return.": "SPA (Hansen) p = {0}; Romano-Wolf StepM t\u00ecm th\u1ea5y {1} trong {2} l\u1ea7n th\u1eed c\u00f9ng k\u1ef3 v\u01b0\u1ee3t m\u1ee9c 0 \u1edf m\u1ee9c sai l\u1ea7m to\u00e0n h\u1ecd {3}. So v\u1edbi 0, ch\u1ec9 c\u1ea7n n\u1eafm th\u1ecb tr\u01b0\u1eddng c\u0169ng c\u00f3 th\u1ec3 \u0111\u1ea1t: nghi\u00ean c\u1ee9u ch\u1ec9 mua c\u1ea7n ch\u1ec9 s\u1ed1 tham chi\u1ebfu (Study.report(benchmark=...)) \u0111\u1ec3 ki\u1ec3m \u0111\u1ecbnh l\u1ee3i su\u1ea5t v\u01b0\u1ee3t tr\u1ed9i.",
  "the benchmark": "ch\u1ec9 s\u1ed1 tham chi\u1ebfu",
  "zero": "m\u1ee9c 0",
  "No lockbox is sealed: nothing separates tuning data from the final test.": "Ch\u01b0a ni\u00eam phong lockbox: kh\u00f4ng c\u00f3 g\u00ec t\u00e1ch d\u1eef li\u1ec7u tinh ch\u1ec9nh kh\u1ecfi l\u1ea7n ki\u1ec3m tra cu\u1ed1i.",
  "CONTAMINATED: the lockbox was opened more than once; its result is no longer out-of-sample.": "\u0110\u00c3 NHI\u1ec4M: lockbox b\u1ecb m\u1edf h\u01a1n m\u1ed9t l\u1ea7n; k\u1ebft qu\u1ea3 c\u1ee7a n\u00f3 kh\u00f4ng c\u00f2n l\u00e0 ngo\u00e0i m\u1eabu.",
  "The lockbox data changed between research and opening (fingerprints differ).": "D\u1eef li\u1ec7u lockbox \u0111\u00e3 thay \u0111\u1ed5i gi\u1eefa l\u00fac nghi\u00ean c\u1ee9u v\u00e0 l\u00fac m\u1edf (d\u1ea5u v\u00e2n tay kh\u00e1c nhau).",
  "The lockbox period was also opened in another study on overlapping dates, so it is not fresh out-of-sample data ({0}).": "Kho\u1ea3ng th\u1eddi gian c\u1ee7a lockbox c\u0169ng \u0111\u00e3 \u0111\u01b0\u1ee3c m\u1edf trong m\u1ed9t nghi\u00ean c\u1ee9u kh\u00e1c c\u00f3 ng\u00e0y tr\u00f9ng, n\u00ean kh\u00f4ng c\u00f2n l\u00e0 d\u1eef li\u1ec7u ngo\u00e0i m\u1eabu m\u1edbi ({0}).",
  "A lockbox of {0} may overlap these dates, and one of the openings was recorded before symbols were stored. If both hold the same data, this lockbox is not fresh.": "Lockbox c\u1ee7a {0} c\u00f3 th\u1ec3 tr\u00f9ng c\u00e1c ng\u00e0y n\u00e0y, v\u00e0 m\u1ed9t l\u1ea7n m\u1edf \u0111\u01b0\u1ee3c ghi tr\u01b0\u1edbc khi danh s\u00e1ch m\u00e3 \u0111\u01b0\u1ee3c l\u01b0u. N\u1ebfu c\u1ea3 hai ch\u1ee9a c\u00f9ng d\u1eef li\u1ec7u th\u00ec lockbox n\u00e0y kh\u00f4ng c\u00f2n m\u1edbi.",
  "{0} trial(s) include returns at or after the lockbox start, so the lockbox was not unseen for them.": "{0} l\u1ea7n th\u1eed c\u00f3 l\u1ee3i su\u1ea5t t\u1eeb th\u1eddi \u0111i\u1ec3m b\u1eaft \u0111\u1ea7u lockbox tr\u1edf \u0111i, n\u00ean v\u1edbi ch\u00fang lockbox kh\u00f4ng c\u00f2n l\u00e0 d\u1eef li\u1ec7u ch\u01b0a th\u1ea5y.",
  "{0} trial(s) carry no timestamps, so whether they touched the lockbox period cannot be verified.": "{0} l\u1ea7n th\u1eed kh\u00f4ng c\u00f3 d\u1ea5u th\u1eddi gian, n\u00ean kh\u00f4ng th\u1ec3 ki\u1ec3m ch\u1ee9ng ch\u00fang c\u00f3 ch\u1ea1m v\u00e0o kho\u1ea3ng lockbox hay kh\u00f4ng.",
  "{0} trial(s) were recorded after the lockbox was first opened and may be informed by it.": "{0} l\u1ea7n th\u1eed \u0111\u01b0\u1ee3c ghi sau khi lockbox \u0111\u01b0\u1ee3c m\u1edf l\u1ea7n \u0111\u1ea7u v\u00e0 c\u00f3 th\u1ec3 \u0111\u00e3 ch\u1ecbu \u1ea3nh h\u01b0\u1edfng c\u1ee7a n\u00f3.",
  "In-sample optimisation on caller-supplied or synthetic returns: weights and Sharpe ratios are not forecasts or evidence of out-of-sample performance.": "T\u1ed1i \u01b0u trong m\u1eabu tr\u00ean l\u1ee3i su\u1ea5t do ng\u01b0\u1eddi d\u00f9ng cung c\u1ea5p ho\u1eb7c t\u1ed5ng h\u1ee3p: t\u1ef7 tr\u1ecdng v\u00e0 Sharpe kh\u00f4ng ph\u1ea3i d\u1ef1 b\u00e1o hay b\u1eb1ng ch\u1ee9ng v\u1ec1 hi\u1ec7u qu\u1ea3 ngo\u00e0i m\u1eabu.",
  // the runtime
  "{0} fills": "{0} l\u1ec7nh kh\u1edbp",
  "KILL SWITCH: {0}": "C\u00d4NG T\u1eaeC NG\u1eaeT: {0}",
  "kill switch active: {0}": "c\u00f4ng t\u1eafc ng\u1eaft \u0111ang b\u1eadt: {0}",
  "order {0} rejected: {1}": "l\u1ec7nh {0} b\u1ecb t\u1eeb ch\u1ed1i: {1}",
  "daily loss limit {0} breached (pnl {1})": "v\u01b0\u1ee3t gi\u1edbi h\u1ea1n l\u1ed7 ng\u00e0y {0} (l\u00e3i l\u1ed7 {1})",
  "daily loss limit {0} reached": "\u0111\u00e3 ch\u1ea1m gi\u1edbi h\u1ea1n l\u1ed7 ng\u00e0y {0}",
  // the order book and tick pages
  "{0} mid-price returns over {1}s \u00b7 excess kurtosis {2} \u00b7 bp": "{0} l\u1ee3i su\u1ea5t gi\u00e1 gi\u1eefa trong {1}s \u00b7 \u0111\u1ed9 nh\u1ecdn v\u01b0\u1ee3t {2} \u00b7 bp",
  "{0} mid-price returns over {1}s \u00b7 excess kurtosis {2} \u00b7 bp \u00b7 {3} beyond \u00b16\u03c3 not shown": "{0} l\u1ee3i su\u1ea5t gi\u00e1 gi\u1eefa trong {1}s \u00b7 \u0111\u1ed9 nh\u1ecdn v\u01b0\u1ee3t {2} \u00b7 bp \u00b7 {3} \u0111i\u1ec3m ngo\u00e0i \u00b16\u03c3 kh\u00f4ng hi\u1ec3n th\u1ecb",
  "lags {0} \u00b7 dashed = 95% white-noise band \u00b1{1}": "\u0111\u1ed9 tr\u1ec5 {0} \u00b7 n\u00e9t \u0111\u1ee9t = d\u1ea3i nhi\u1ec5u tr\u1eafng 95% \u00b1{1}",
  "lags {0} \u00b7 dashed = 95% white-noise band \u00b1{1} \u00b7 volatility clusters": "\u0111\u1ed9 tr\u1ec5 {0} \u00b7 n\u00e9t \u0111\u1ee9t = d\u1ea3i nhi\u1ec5u tr\u1eafng 95% \u00b1{1} \u00b7 bi\u1ebfn \u0111\u1ed9ng theo c\u1ee5m",
  "{0} \u00b7 equity at the end minus initial cash": "{0} \u00b7 v\u1ed1n cu\u1ed1i k\u1ef3 tr\u1eeb ti\u1ec1n m\u1eb7t ban \u0111\u1ea7u",
  "{0}, peak to trough on the samples": "{0}, t\u1eeb \u0111\u1ec9nh \u0111\u1ebfn \u0111\u00e1y tr\u00ean c\u00e1c m\u1eabu",
  "cash + position \u00d7 mid at {0} samples \u00b7 {1}": "ti\u1ec1n m\u1eb7t + v\u1ecb th\u1ebf \u00d7 gi\u00e1 gi\u1eefa t\u1ea1i {0} m\u1eabu \u00b7 {1}",
  "out of sample {0} to {1}": "ngo\u00e0i m\u1eabu t\u1eeb {0} \u0111\u1ebfn {1}",
  "{0} linkage on correlation distance \u00b7 colours = clusters of {1}": "li\u00ean k\u1ebft {0} tr\u00ean kho\u1ea3ng c\u00e1ch t\u01b0\u01a1ng quan \u00b7 m\u00e0u = c\u00e1c c\u1ee5m c\u1ee7a {1}",
  "enter {0} / exit {1} \u00b7 lag \u2248 {2} bars": "v\u00e0o {0} / ra {1} \u00b7 \u0111\u1ed9 tr\u1ec5 \u2248 {2} n\u1ebfn",
  "{0} \u00b7 dashed = kill switch \u00b7 ticks = rejected orders": "{0} \u00b7 n\u00e9t \u0111\u1ee9t = c\u00f4ng t\u1eafc ng\u1eaft \u00b7 v\u1ea1ch = l\u1ec7nh b\u1ecb t\u1eeb ch\u1ed1i",
  "window {0} to {1} bars": "c\u1eeda s\u1ed5 {0} \u0111\u1ebfn {1} n\u1ebfn",
  "{0} model": "m\u00f4 h\u00ecnh {0}",
  "{0} group": "{0} nh\u00f3m",
  "{0} groups": "{0} nh\u00f3m",
  "event": "s\u1ef1 ki\u1ec7n",
  "all events": "m\u1ecdi s\u1ef1 ki\u1ec7n",
  "closed": "\u0111\u00f3ng c\u1eeda",
  "special": "\u0111\u1eb7c bi\u1ec7t",
  "weekend": "cu\u1ed1i tu\u1ea7n",
  "Close": "\u0110\u00f3ng",
  "no": "kh\u00f4ng",
  "ceiling {0}": "tr\u1ea7n {0}",
  "floor {0}": "s\u00e0n {0}",
  "reference": "tham chi\u1ebfu",
  "calendar source: {0}": "ngu\u1ed3n l\u1ecbch: {0}",
  "official": "ch\u00ednh th\u1ee9c",
  "agent {0} vs reference {1}": "t\u00e1c t\u1eed {0} so v\u1edbi tham chi\u1ebfu {1}",
};
const VI_PATTERNS = [];
for (const [en, vi] of Object.entries(VI)) {
  if (!/\{\d+\}/.test(en)) continue;
  const parts = en.split(/\{\d+\}/);
  const source = parts.map((p) => p.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')).join('([\\s\\S]*?)');
  const order = [...en.matchAll(/\{(\d+)\}/g)].map((m) => Number(m[1]));
  VI_PATTERNS.push({ re: new RegExp('^' + source + '$'), vi, order, hint: parts.reduce((a, b) => (b.length > a.length ? b : a), ''), fixed: parts.join('').length, loose: parts.join('').length < 15 && /^[\w{]/.test(en) && !/[:\u00b7(]/.test(parts.join('')) });
}
VI_PATTERNS.sort((a, b) => b.fixed - a.fixed); // the most specific text wins: "{0} periods" matches almost anything
const isVi = () => document.documentElement.lang === 'vi';
const numberLocale = () => isVi() ? 'vi-VN' : 'en-US';
const decimalText = (s) => isVi() ? s.replace('.', ',') : s;
/** A number inside a sentence of the server with the Vietnamese decimal comma. "1.260" stays: it may already be a grouped 1,260. */
const commaNumber = (s) => s.replace(/^([\u2212+-]?)(0\.\d+|\d+\.(?:\d{1,2}|\d{4,}))(%?)$/, (_, sign, n, pct) => sign + n.replace('.', ',') + pct);
/** More words than a label has: a short, loose pattern such as "{0} bars" must not claim the end of a sentence. */
const wordy = (s) => s.trim().split(/\s+/).length > 4;
/** Texts of numbers and dates around one word; as table patterns they would match any sentence. */
const VI_NUMBERS = [
  [/^(\d[\d.,]*) of (\d[\d.,]*)$/, '$1 tr\u00ean $2'],
  [/^(\d+) in (\d{4})$/, '$1 trong n\u0103m $2'],
  [/^(\d{4}-\d\d(?:-\d\d)?) to (\d{4}-\d\d(?:-\d\d)?)$/, '$1 \u0111\u1ebfn $2'],
];
/** The Vietnamese text for an English label or sentence, or the input when there is none. */
function tr(s) {
  if (typeof s !== 'string' || s.length < 2 || s.length > 1500) return s;
  const hit = VI[s];
  if (hit !== undefined) return hit;
  const trimmed = s.trim();
  if (trimmed !== s && trimmed) {
    const t = VI[trimmed];
    if (t !== undefined) return s.slice(0, s.indexOf(trimmed)) + t + s.slice(s.indexOf(trimmed) + trimmed.length);
  }
  for (const p of VI_PATTERNS) {
    if (p.hint && !s.includes(p.hint)) continue;
    const m = p.re.exec(s);
    if (m && p.loose && m.slice(1).some(wordy)) continue;
    if (m) return p.vi.replace(/\{(\d+)\}/g, (_, i) => { const at = p.order.indexOf(Number(i)); return at < 0 ? '' : commaNumber(tr(m[at + 1])); });
  }
  for (const [re, vi] of VI_NUMBERS) if (re.test(s)) return s.replace(re, vi);
  return s;
}
const L10N_ATTRS = ['title', 'aria-label', 'placeholder', 'alt'];
const L10N_SKIP = new Set(['SCRIPT', 'STYLE', 'CANVAS', 'TEXTAREA']);
function trNode(node) {
  if (node.nodeType === 3) {
    const v = tr(node.data);
    if (v !== node.data) node.data = v;
  } else if (node.nodeType === 1 && !L10N_SKIP.has(node.tagName) && node.getAttribute('translate') !== 'no') {
    for (const a of L10N_ATTRS) {
      const cur = node.getAttribute(a);
      if (cur) { const v = tr(cur); if (v !== cur) node.setAttribute(a, v); }
    }
    for (let c = node.firstChild; c; c = c.nextSibling) trNode(c);
  }
}
/** Translate a rendered subtree now and whenever the dashboard changes it (hover tips, sorting, tabs). */
function localise(root) {
  if (!isVi()) return () => {};
  trNode(root);
  const watch = new MutationObserver((records) => {
    for (const r of records) {
      if (r.type === 'childList') r.addedNodes.forEach(trNode);
      else if (r.type === 'characterData') trNode(r.target);
      else if (r.type === 'attributes') { const v = tr(r.target.getAttribute(r.attributeName) || ''); if (v !== r.target.getAttribute(r.attributeName)) r.target.setAttribute(r.attributeName, v); }
    }
  });
  watch.observe(root, { childList: true, subtree: true, characterData: true, attributes: true, attributeFilter: L10N_ATTRS });
  return () => watch.disconnect();
}
/** Canvas text goes through the same table, so axis titles and legends follow the language too. */
(() => {
  const proto = window.CanvasRenderingContext2D && window.CanvasRenderingContext2D.prototype;
  if (!proto) return;
  for (const name of ['fillText', 'strokeText', 'measureText']) {
    const native = proto[name];
    proto[name] = function (text, ...rest) { return native.call(this, isVi() ? tr(String(text)) : text, ...rest); };
  }
})();

// ======================================================================================
// theme: every colour is read from the CSS custom properties at mount (docs/design.md)
// ======================================================================================
/** The light token values. Used only when a custom property is missing. */
const FALLBACK = {
  bg: '#f4f8f6', surface: '#fcfdfc', sunken: '#edf1ef', line: '#d9dedb', lineStrong: '#878e8b',
  text: '#19201d', text2: '#4a524e', text3: '#676e6a',
  accent: '#155aa7', accentSoft: '#e0ecfc', accentFg: '#ffffff',
  up: '#21763c', upSoft: '#e3f6e6', down: '#b6322b', downSoft: '#ffe9e5', warn: '#915c08', warnSoft: '#fdf1d8', bench: '#818885',
  c1: '#1666aa', c2: '#d27908', c3: '#178771', c4: '#a04c9a', c5: '#778a2d', c6: '#554a88', c7: '#ab3415',
};
const TOKEN = {
  bg: '--bg', surface: '--surface', sunken: '--sunken', line: '--line', lineStrong: '--line-strong',
  text: '--text', text2: '--text-2', text3: '--text-3', accent: '--accent', accentSoft: '--accent-soft', accentFg: '--accent-fg',
  up: '--up', upSoft: '--up-soft', down: '--down', downSoft: '--down-soft', warn: '--warn', warnSoft: '--warn-soft', bench: '--bench',
  c1: '--c1', c2: '--c2', c3: '--c3', c4: '--c4', c5: '--c5', c6: '--c6', c7: '--c7',
};
/** Live theme colours (filled by applyTheme): the token names plus ink (the subject series), grid and axis. */
const C = {};
const PALETTE = [];
const REGIME_COLORS = {}, STATE_COLORS = [], ORDER_COLORS = {}, PHASE_COLORS = {}, SEVERITY_COLOR = {};
let UI = '-apple-system, BlinkMacSystemFont, "Segoe UI", "Noto Sans", "Helvetica Neue", Arial, sans-serif';
let BID_LUT = null, ASK_LUT = null;

const hex = (h) => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16));
function rgbOf(c) {
  if (c[0] === '#') return hex(c);
  const m = /rgba?\(([^)]+)\)/.exec(c);
  return m ? m[1].split(',').slice(0, 3).map(Number) : hex(FALLBACK.text);
}
const hexF = (c) => rgbOf(c).map((v) => v / 255);
const alpha = (c, a) => { const [r, g, b] = rgbOf(c); return `rgba(${r},${g},${b},${a})`; };
const mixC = (a, b, t) => { const p = rgbOf(a), q = rgbOf(b); return p.map((v, i) => v + (q[i] - v) * t); };
const lum = ([r, g, b]) => {
  const f = (v) => { const s = v / 255; return s <= 0.03928 ? s / 12.92 : ((s + 0.055) / 1.055) ** 2.4; };
  return 0.2126 * f(r) + 0.7152 * f(g) + 0.0722 * f(b);
};
const contrast = (a, b) => { const [hi, lo] = [lum(a), lum(b)].sort((p, q) => q - p); return (hi + 0.05) / (lo + 0.05); };
/** Text colour that reads on a fill: --text or --surface, whichever contrasts more; black or white
 *  when neither reaches the 4.5:1 that docs/design.md asks of text (one of the two always does). */
function inkOn(color) {
  const bg = rgbOf(color);
  const ink = contrast(bg, rgbOf(C.text)) >= contrast(bg, rgbOf(C.surface)) ? C.text : C.surface;
  if (contrast(bg, rgbOf(ink)) >= 4.5) return ink;
  return contrast(bg, [0, 0, 0]) >= contrast(bg, [255, 255, 255]) ? '#000000' : '#ffffff';
}
const font = (px, weight) => `${weight ? weight + ' ' : ''}${px}px ${UI}`;

function applyTheme() {
  const cs = getComputedStyle(document.documentElement);
  const probe = document.createElement('canvas').getContext('2d');
  for (const key of Object.keys(TOKEN)) {
    const raw = cs.getPropertyValue(TOKEN[key]).trim();
    probe.fillStyle = FALLBACK[key];
    if (raw) probe.fillStyle = raw; // an invalid value leaves the fallback in place
    C[key] = probe.fillStyle;
  }
  C.ink = C.text; C.grid = C.line; C.axis = C.text3;
  const ui = cs.getPropertyValue('--font-ui').trim();
  if (ui) UI = ui;
  PALETTE.splice(0, PALETTE.length, C.c1, C.c2, C.c3, C.c4, C.c5, C.c6, C.c7);
  Object.assign(REGIME_COLORS, { trend_quiet: C.c3, trend_volatile: C.c1, range_quiet: C.bench, range_volatile: C.c2 });
  STATE_COLORS.splice(0, STATE_COLORS.length, C.c3, C.c1, C.c2, C.c7, C.c4, C.c6);
  Object.assign(ORDER_COLORS, { submitted: C.c6, accepted: C.c1, partially_filled: C.c3, filled: C.up, canceled: C.bench, rejected: C.down, expired: C.warn });
  Object.assign(PHASE_COLORS, { pre_open: C.c1, opening_auction: C.c6, continuous: C.c3, break: C.line, closing_auction: C.c2, post_close: C.c4, closed: C.sunken });
  Object.assign(SEVERITY_COLOR, { error: C.down, warning: C.warn, info: C.c1 });
  const ramp = (col) => [[0, mixC(C.surface, col, 0.12)], [0.5, mixC(C.surface, col, 0.5)], [1, mixC(C.surface, col, 0.9)]];
  BID_LUT = rampLut(ramp(C.up));
  ASK_LUT = rampLut(ramp(C.down));
}

const NA = 'n/a';
/** Real minus sign for negative numbers in displayed text. */
const minus = (s) => (typeof s === 'string' ? s.replace(/(^|[\s(\[,])-(?=[\d.])/g, '$1\u2212') : s);
/** `v.toFixed(d)` as the page language writes it: a decimal comma in Vietnamese and a real minus sign. */
const fixed = (v, d) => minus(decimalText(v.toFixed(d)));
const b = (t) => el('b', { text: minus(String(t)) });
const cap = (s) => String(s).charAt(0).toUpperCase() + String(s).slice(1);
const mv = (d, k) => { const m = (d.metrics || []).find((x) => x.key === k); return m ? m.value : NaN; };
const signedNum = (v) => (!isNum(v) ? NA : (v > 0 ? '+' : '') + fmtNum(v));
const signedPct = (v) => (!isNum(v) ? NA : (v > 0 ? '+' : '') + fmtPct(v));

// ======================================================================================
// util / format
// ======================================================================================
const DAY = 86400000;

const isNum = (v) => typeof v === 'number' && Number.isFinite(v);
const num = (v) => (isNum(v) ? v : NaN);
const clamp = (v, lo, hi) => (v < lo ? lo : v > hi ? hi : v);

function el(tag, attrs, ...kids) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v == null || v === false) continue;
    if (k === 'class') node.className = v;
    else if (k === 'text') node.textContent = v;
    else if (k.startsWith('on')) node.addEventListener(k.slice(2), v);
    else node.setAttribute(k, v === true ? '' : v);
  }
  for (const kid of kids) {
    if (kid == null || kid === false) continue;
    node.append(kid instanceof Node ? kid : document.createTextNode(String(kid)));
  }
  return node;
}

/** First index with a[i] >= x (a ascending). */
function bisectLeft(a, x) {
  let lo = 0, hi = a.length;
  while (lo < hi) { const m = (lo + hi) >> 1; if (a[m] < x) lo = m + 1; else hi = m; }
  return lo;
}
/** First index with a[i] > x. */
function bisectRight(a, x) {
  let lo = 0, hi = a.length;
  while (lo < hi) { const m = (lo + hi) >> 1; if (a[m] <= x) lo = m + 1; else hi = m; }
  return lo;
}
/** Index of the element nearest to x. Requires a non-empty ascending array. */
function nearest(a, x) {
  const i = bisectLeft(a, x);
  if (i <= 0) return 0;
  if (i >= a.length) return a.length - 1;
  return x - a[i - 1] <= a[i] - x ? i - 1 : i;
}
/** Visible inclusive index range for [v0, v1], widened by one sample so lines reach the edges. */
function visRange(x, v0, v1) {
  return [Math.max(0, bisectLeft(x, v0) - 1), Math.min(x.length - 1, bisectRight(x, v1))];
}

function decimalsOf(step) {
  for (let d = 0; d < 10; d++) {
    if (Math.abs(step * 10 ** d - Math.round(step * 10 ** d)) < 1e-9 * Math.max(1, 10 ** d)) return d;
  }
  return 10;
}
function fmtSI(v) {
  const a = Math.abs(v);
  if (a >= 1e12) return fixed(v / 1e12, 2) + 'T';
  if (a >= 1e9) return fixed(v / 1e9, 2) + 'B';
  if (a >= 1e6) return fixed(v / 1e6, 2) + 'M';
  if (a >= 1e4) return fixed(v / 1e3, 1) + 'K';
  return null;
}
/** Adaptive human number: thousands separators, 4 significant digits for small values. */
const fmtNum = (v, digits) => minus(rawNum(v, digits));
function rawNum(v, digits) {
  if (!isNum(v)) return NA;
  if (digits != null) return v.toLocaleString(numberLocale(), { minimumFractionDigits: digits, maximumFractionDigits: digits });
  const a = Math.abs(v);
  if (a === 0) return '0';
  if (a >= 1e5) return v.toLocaleString(numberLocale(), { maximumFractionDigits: 0 });
  if (a >= 100) return v.toLocaleString(numberLocale(), { maximumFractionDigits: 2 });
  if (a >= 1) return v.toLocaleString(numberLocale(), { maximumFractionDigits: 3 });
  return decimalText(v.toPrecision(3));
}
const fmtPct = (v, d = 2) => (isNum(v) ? fixed(v * 100, d) + '%' : NA);
/** Axis label whose precision follows the tick step. */
const fmtAxis = (v, step) => minus(rawAxis(v, step));
function rawAxis(v, step) {
  if (Math.abs(v) >= 1e6) return fmtSI(v);
  if (Math.abs(v) >= 1e4 && step >= 1000) return fmtSI(v);
  return v.toLocaleString(numberLocale(), { minimumFractionDigits: 0, maximumFractionDigits: clamp(decimalsOf(step), 0, 8) });
}

const METRIC_FORMATS = {
  pct: (v) => fmtPct(v),
  ratio: (v) => fixed(v, 2),
  num: (v) => fmtNum(v),
  int: (v) => minus(Math.round(v).toLocaleString(numberLocale())),
  money: (v) => minus(v.toLocaleString(numberLocale(), { maximumFractionDigits: Math.abs(v) >= 1000 ? 0 : 2 })),
  bps: (v) => fixed(v, 1) + ' bps',
  periods: (v) => Math.round(v).toLocaleString(numberLocale()) + ' bars',
};
function fmtMetric(v, format) {
  if (!isNum(v)) return NA;
  return (METRIC_FORMATS[format] || METRIC_FORMATS.num)(v);
}

const pad2 = (n) => String(n).padStart(2, '0');
function fmtDate(ms) {
  const d = new Date(ms);
  return `${d.getUTCFullYear()}-${pad2(d.getUTCMonth() + 1)}-${pad2(d.getUTCDate())}`;
}
function fmtClock(ms, withMs) {
  const d = new Date(ms);
  const s = `${pad2(d.getUTCHours())}:${pad2(d.getUTCMinutes())}:${pad2(d.getUTCSeconds())}`;
  return withMs ? `${s}.${String(d.getUTCMilliseconds()).padStart(3, '0')}` : s;
}
const fmtDateTime = (ms, withMs = false) => `${fmtDate(ms)} ${fmtClock(ms, withMs)}`;
/** True when every stamp falls at one time of day: daily data, such as bars at the 15:00 ICT close. */
function sameTimeOfDay(xs) {
  if (!xs || !xs.length) return false;
  const at = ((xs[0] % DAY) + DAY) % DAY;
  for (let i = 1; i < xs.length; i++) if (((xs[i] % DAY) + DAY) % DAY !== at) return false;
  return true;
}
/** A stamp as read on screen: the date for daily data, else the UTC date and clock, saying UTC. */
const fmtWhen = (ms, dateOnly, withMs = false) => (dateOnly ? fmtDate(ms) : `${fmtDateTime(ms, withMs)} UTC`);

// ======================================================================================
// scales + ticks
// ======================================================================================
function niceStep(span, count) {
  const raw = span / Math.max(1, count);
  const mag = 10 ** Math.floor(Math.log10(raw));
  const f = raw / mag;
  return (f < 1.5 ? 1 : f < 3 ? 2 : f < 7 ? 5 : 10) * mag;
}
function linearTicks(lo, hi, count) {
  if (!(hi > lo)) return { ticks: [lo], step: 1 };
  const step = niceStep(hi - lo, count);
  const ticks = [];
  for (let v = Math.ceil(lo / step - 1e-9) * step; v <= hi + step * 1e-9; v += step) ticks.push(Math.abs(v) < step * 1e-9 ? 0 : v);
  return { ticks, step };
}
/** Ticks at 1-2-5 (or 1-3, 1) multiples of powers of ten; a range too narrow to hold two of them
 *  (105k to 143k holds none) gets linear ticks instead, so the axis is never left unlabelled. */
function logTicks(lo, hi, count) {
  const ticks = [];
  const decades = Math.log10(hi / lo);
  const mults = decades > 4 ? [1] : decades > 1.5 ? [1, 3] : [1, 2, 5];
  for (let e = Math.floor(Math.log10(lo)); e <= Math.ceil(Math.log10(hi)); e++) {
    for (const m of mults) { const v = m * 10 ** e; if (v >= lo && v <= hi) ticks.push(v); }
  }
  return ticks.length >= 2 ? { ticks, step: lo } : linearTicks(lo, hi, count);
}

const TIME_STEPS = [1, 2, 5, 10, 20, 50, 100, 200, 500, 1e3, 2e3, 5e3, 1e4, 15e3, 3e4, 6e4, 12e4, 3e5,
  6e5, 9e5, 18e5, 36e5, 72e5, 108e5, 216e5, 432e5, DAY, 2 * DAY, 7 * DAY];
const MONTH_STEPS = [1, 3, 6, 12, 24, 60, 120, 240, 600];
/** UTC-aligned time ticks; `kind` selects the label format. */
function timeTicks(t0, t1, count) {
  const span = t1 - t0;
  const want = Math.max(2, count);
  const step = TIME_STEPS.find((s) => span / s <= want);
  const ticks = [];
  if (step !== undefined) {
    for (let t = Math.ceil(t0 / step) * step; t <= t1; t += step) ticks.push(t);
    return { ticks, kind: step < 1e3 ? 'ms' : step < 6e4 ? 's' : step < DAY ? 'm' : 'd', step };
  }
  const months = MONTH_STEPS.find((m) => span / (m * 30.44 * DAY) <= want) || 1200;
  const d0 = new Date(t0);
  let k = Math.ceil((d0.getUTCFullYear() * 12 + d0.getUTCMonth()) / months) * months;
  for (let t = Date.UTC(Math.floor(k / 12), k % 12, 1); t <= t1; k += months, t = Date.UTC(Math.floor(k / 12), k % 12, 1)) {
    if (t >= t0) ticks.push(t);
  }
  return { ticks, kind: months >= 12 ? 'year' : 'month', step: months * 30.44 * DAY };
}
/** A time-axis label; the first clock label of an axis names the zone (UTC) for the rest. */
function fmtTick(t, kind, first = false) {
  const zone = first ? ' UTC' : '';
  switch (kind) {
    case 'ms': return fmtClock(t, true) + zone;
    case 's': return fmtClock(t, false) + zone;
    case 'm': return fmtClock(t, false).slice(0, 5) + zone;
    case 'd': return fmtDate(t);
    case 'month': return fmtDate(t).slice(0, 7);
    default: return fmtDate(t).slice(0, 4);
  }
}

/** Linear or log scale mapping a data domain onto a pixel range. */
class Scale {
  constructor(log = false) { this.log = log; this.d0 = 0; this.d1 = 1; this.r0 = 0; this.r1 = 1; }
  domain(a, b) { this.d0 = a; this.d1 = b; return this; }
  range(a, b) { this.r0 = a; this.r1 = b; return this; }
  _f(v) { return this.log ? Math.log(v) : v; }
  px(v) {
    const a = this._f(this.d0), b = this._f(this.d1);
    return this.r0 + ((this._f(v) - a) / (b - a || 1)) * (this.r1 - this.r0);
  }
  inv(p) {
    const a = this._f(this.d0), b = this._f(this.d1);
    const u = a + ((p - this.r0) / (this.r1 - this.r0 || 1)) * (b - a);
    return this.log ? Math.exp(u) : u;
  }
}

// ======================================================================================
// Sync (shared view / cursor / scrub) and Chart base
// ======================================================================================
/** State shared by charts that must stay aligned on the time axis. */
class Sync {
  constructor() { this.view = null; this.cursor = null; this.scrub = null; this.subs = new Set(); this.onPick = null; }
  sub(chart) { this.subs.add(chart); }
  set(patch) { Object.assign(this, patch); for (const c of this.subs) c.invalidate(); }
}

/** A chart canvas: an image to assistive technology, named by its panel's title (translated with the page). */
function chartCanvas(host, cls) {
  const panelEl = host.closest('.vq-panel');
  const title = panelEl && panelEl.querySelector('.vq-ptitle');
  return el('canvas', { class: cls, role: 'img', 'aria-labelledby': title && title.id });
}

class Chart {
  constructor(host, opts = {}) {
    this.host = host;
    host.classList.add('chart');
    this.cv = chartCanvas(host);
    this.tipEl = el('div', { class: 'tip' });
    host.append(this.cv, this.tipEl);
    this.ctx = this.cv.getContext('2d');
    this.m = Object.assign({ l: 58, r: 14, t: 10, b: 24 }, opts.margin);
    this.mouse = null;
    this.w = 0; this.h = 0; this.dpr = 1; this._raf = 0;
    new ResizeObserver(() => this.resize()).observe(host);
    this.cv.addEventListener('pointermove', (e) => { this.mouse = this.pos(e); this.onMove(e); this.invalidate(); });
    this.cv.addEventListener('pointerleave', () => { this.mouse = null; this.hideTip(); this.onLeave(); this.invalidate(); });
    this.resize();
  }
  pos(e) { const r = this.cv.getBoundingClientRect(); return { x: e.clientX - r.left, y: e.clientY - r.top }; }
  get plot() {
    return { x: this.m.l, y: this.m.t, w: Math.max(1, this.w - this.m.l - this.m.r), h: Math.max(1, this.h - this.m.t - this.m.b) };
  }
  resize() {
    const w = this.host.clientWidth, h = this.host.clientHeight;
    if (!w || !h) return;
    this.dpr = Math.min(window.devicePixelRatio || 1, 3);
    this.w = w; this.h = h;
    this.cv.width = Math.round(w * this.dpr);
    this.cv.height = Math.round(h * this.dpr);
    this.invalidate();
  }
  invalidate() {
    if (this._raf) return;
    this._raf = requestAnimationFrame(() => { this._raf = 0; this.paint(); });
  }
  paint() {
    if (!this.w) return;
    const ctx = this.ctx;
    ctx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);
    ctx.clearRect(0, 0, this.w, this.h);
    ctx.fillStyle = C.surface;
    ctx.fillRect(0, 0, this.w, this.h);
    this.draw(ctx, this.plot);
  }
  showTip(x, y, header, rows) {
    const t = this.tipEl;
    t.replaceChildren(el('div', { class: 'h', text: header }),
      ...rows.map((r) => el('div', { class: 'r' }, el('span', null, r.c ? el('i', { style: `background:${r.c}` }) : null, r.l), el('b', { text: minus(String(r.v)) }))));
    t.style.display = 'block';
    const bw = t.offsetWidth, bh = t.offsetHeight;
    t.style.left = (x + 14 + bw > this.w ? Math.max(0, x - bw - 14) : x + 14) + 'px';
    t.style.top = clamp(y + 14, 0, Math.max(0, this.h - bh)) + 'px';
  }
  hideTip() { this.tipEl.style.display = 'none'; }
  onMove() {}
  onLeave() {}
  draw() {}
}

/** Draws horizontal grid lines + y labels (left), returns nothing. Pixel-snapped 1px lines. */
function drawYAxis(ctx, p, sy, ticks, step, fmt) {
  ctx.font = font(11);
  ctx.textAlign = 'right';
  ctx.textBaseline = 'middle';
  for (const v of ticks) {
    const y = Math.round(sy.px(v)) + 0.5;
    if (y < p.y - 1 || y > p.y + p.h + 1) continue;
    ctx.strokeStyle = C.grid;
    ctx.beginPath(); ctx.moveTo(p.x, y); ctx.lineTo(p.x + p.w, y); ctx.stroke();
    ctx.fillStyle = C.axis;
    ctx.fillText(minus(fmt ? fmt(v) : fmtAxis(v, step)), p.x - 6, y);
  }
}
/** The x axis baseline only: no box around the plot. */
function drawFrame(ctx, p) {
  ctx.strokeStyle = C.lineStrong;
  ctx.beginPath(); ctx.moveTo(p.x, Math.round(p.y + p.h) + 0.5); ctx.lineTo(p.x + p.w, Math.round(p.y + p.h) + 0.5); ctx.stroke();
}
function drawLabelBox(ctx, text, x, y, align, bounds) {
  ctx.font = font(11);
  const w = ctx.measureText(text).width + 8;
  let bx = align === 'right' ? x - w : align === 'center' ? x - w / 2 : x;
  bx = clamp(bx, bounds.x - (align === 'right' ? w : 0), bounds.x + bounds.w + 20 - w);
  ctx.fillStyle = C.accent;
  ctx.fillRect(bx, y - 8, w, 16);
  ctx.fillStyle = C.accentFg;
  ctx.textAlign = 'left';
  ctx.textBaseline = 'middle';
  ctx.fillText(text, bx + 4, y + 0.5);
}

// ======================================================================================
// TimeChart: shared time axis, layered painters, crosshair, wheel zoom, drag pan
// ======================================================================================
function spacingPx(x, c) {
  const [i0, i1] = visRange(x, c.v0, c.v1);
  let best = Infinity;
  for (let i = i0 + 1; i <= Math.min(i1, i0 + 60); i++) best = Math.min(best, Math.abs(c.sx.px(x[i]) - c.sx.px(x[i - 1])));
  return Number.isFinite(best) ? best : c.p.w;
}

/** Splits a series into polyline segments (flat [x0,y0,x1,y1,...]) broken at gaps. */
function segments(L, c) {
  const { x, y } = L, { sx, sy, p } = c;
  const [i0, i1] = visRange(x, c.v0, c.v1);
  const out = [];
  let cur = null;
  const push = (px, py) => { if (!cur) { cur = []; out.push(cur); } cur.push(px, py); };
  const valid = (v) => Number.isFinite(v) && !(sy.log && v <= 0);
  const n = i1 - i0 + 1;
  if (L.type === 'step') {
    let prev = NaN;
    for (let i = i0; i <= i1; i++) {
      if (!valid(y[i])) { cur = null; prev = NaN; continue; }
      const px = sx.px(x[i]);
      if (valid(prev)) push(px, sy.px(prev));
      push(px, sy.px(y[i]));
      prev = y[i];
    }
    return out;
  }
  if (n <= p.w * 2) {
    for (let i = i0; i <= i1; i++) { if (valid(y[i])) push(sx.px(x[i]), sy.px(y[i])); else cur = null; }
    return out;
  }
  // Dense series: keep min and max per pixel column so spikes survive decimation.
  let col = NaN, minV, minI, maxV, maxI;
  const flush = () => {
    if (Number.isNaN(col)) return;
    const a = [col + 0.5, sy.px(minV)], b = [col + 0.5, sy.px(maxV)];
    const [f, s] = minI <= maxI ? [a, b] : [b, a];
    push(f[0], f[1]);
    if (minI !== maxI) push(s[0], s[1]);
    col = NaN;
  };
  for (let i = i0; i <= i1; i++) {
    if (!valid(y[i])) { flush(); cur = null; continue; }
    const k = Math.floor(sx.px(x[i]));
    if (k !== col) { flush(); col = k; minV = maxV = y[i]; minI = maxI = i; continue; }
    if (y[i] < minV) { minV = y[i]; minI = i; }
    if (y[i] > maxV) { maxV = y[i]; maxI = i; }
  }
  flush();
  return out;
}

function strokeSegments(ctx, segs) {
  for (const s of segs) {
    ctx.beginPath();
    ctx.moveTo(s[0], s[1]);
    for (let i = 2; i < s.length; i += 2) ctx.lineTo(s[i], s[i + 1]);
    ctx.stroke();
  }
}

const PAINT = {
  line(ctx, L, c) {
    ctx.strokeStyle = L.color || C.ink;
    ctx.lineWidth = L.width || 1.4;
    ctx.lineJoin = 'round';
    ctx.setLineDash(L.dash || []);
    strokeSegments(ctx, segments(L, c));
    ctx.setLineDash([]);
  },
  step(ctx, L, c) { PAINT.line(ctx, L, c); },
  area(ctx, L, c) {
    const { p, sy } = c;
    const base = L.base != null && !sy.log ? clamp(sy.px(L.base), p.y, p.y + p.h) : p.y + p.h;
    const segs = segments(L, c);
    ctx.fillStyle = L.fill || alpha(L.color || C.ink, 0.12);
    for (const s of segs) {
      ctx.beginPath();
      ctx.moveTo(s[0], base);
      for (let i = 0; i < s.length; i += 2) ctx.lineTo(s[i], s[i + 1]);
      ctx.lineTo(s[s.length - 2], base);
      ctx.closePath();
      ctx.fill();
    }
    PAINT.line(ctx, L, c);
  },
  bars(ctx, L, c) {
    const { x, y } = L, { sx, sy, p } = c;
    const [i0, i1] = visRange(x, c.v0, c.v1);
    const y0 = sy.px(0);
    const sp = spacingPx(x, c);
    const bw = Math.max(1, sp * 0.8);
    const color = (v) => (v >= 0 ? L.pos || C.up : L.neg || C.down);
    if (sp >= 1.5) {
      for (let i = i0; i <= i1; i++) {
        if (!Number.isFinite(y[i])) continue;
        ctx.fillStyle = color(y[i]);
        const yy = sy.px(y[i]);
        ctx.fillRect(sx.px(x[i]) - bw / 2, Math.min(y0, yy), bw, Math.max(1, Math.abs(yy - y0)));
      }
    } else {
      // sub-pixel spacing: one min/max stroke per pixel column
      let col = NaN, lo = 0, hi = 0, dom = 0;
      const flush = () => {
        if (Number.isNaN(col)) return;
        ctx.fillStyle = color(dom);
        const a = sy.px(hi), b = sy.px(lo);
        ctx.fillRect(col, Math.min(a, b), 1, Math.max(1, Math.abs(b - a)));
        col = NaN;
      };
      for (let i = i0; i <= i1; i++) {
        if (!Number.isFinite(y[i])) continue;
        const k = Math.floor(sx.px(x[i]));
        if (k !== col) { flush(); col = k; lo = Math.min(0, y[i]); hi = Math.max(0, y[i]); dom = y[i]; continue; }
        lo = Math.min(lo, y[i]); hi = Math.max(hi, y[i]);
        if (Math.abs(y[i]) > Math.abs(dom)) dom = y[i];
      }
      flush();
    }
    ctx.fillStyle = C.lineStrong;
    if (y0 >= p.y && y0 <= p.y + p.h) ctx.fillRect(p.x, Math.round(y0), p.w, 1);
  },
  candles(ctx, L, c) {
    const { x, o, h, l, c: cl } = L, { sx, sy } = c;
    const [i0, i1] = visRange(x, c.v0, c.v1);
    const sp = spacingPx(x, c);
    const bw = Math.max(1, Math.floor(sp * 0.7));
    for (let i = i0; i <= i1; i++) {
      if (!Number.isFinite(cl[i])) continue;
      const col = cl[i] >= o[i] ? C.up : C.down;
      const px = Math.round(sx.px(x[i]));
      ctx.fillStyle = ctx.strokeStyle = col;
      ctx.beginPath();
      ctx.moveTo(px + 0.5, sy.px(h[i]));
      ctx.lineTo(px + 0.5, sy.px(l[i]));
      ctx.stroke();
      if (sp >= 2.5) {
        const yo = sy.px(o[i]), yc = sy.px(cl[i]);
        ctx.fillRect(px - Math.floor(bw / 2), Math.min(yo, yc), bw, Math.max(1, Math.abs(yc - yo)));
      }
    }
  },
  volbars(ctx, L, c) {
    const { x, v, dir } = L, { sx, p } = c;
    const [i0, i1] = visRange(x, c.v0, c.v1);
    let vmax = 0;
    for (let i = i0; i <= i1; i++) if (v[i] > vmax) vmax = v[i];
    if (!(vmax > 0)) return;
    const band = p.h * 0.2;
    const bw = Math.max(1, Math.floor(spacingPx(x, c) * 0.7));
    for (let i = i0; i <= i1; i++) {
      if (!(v[i] > 0)) continue;
      ctx.fillStyle = alpha(dir[i] >= 0 ? C.up : C.down, 0.3);
      const hh = Math.max(1, (v[i] / vmax) * band);
      ctx.fillRect(Math.round(sx.px(x[i])) - Math.floor(bw / 2), p.y + p.h - hh, bw, hh);
    }
  },
  markers(ctx, L, c) {
    const { x, y, side } = L, { sx, sy, p } = c;
    const [i0, i1] = visRange(x, c.v0, c.v1);
    for (let i = i0; i <= i1; i++) {
      const px = sx.px(x[i]), py = sy.px(y[i]);
      if (px < p.x || px > p.x + p.w || py < p.y || py > p.y + p.h) continue;
      const buy = side[i] === 'buy';
      ctx.fillStyle = buy ? C.up : C.down;
      ctx.strokeStyle = C.surface;
      ctx.lineWidth = 1;
      ctx.beginPath();
      if (buy) { ctx.moveTo(px, py + 1); ctx.lineTo(px - 5, py + 10); ctx.lineTo(px + 5, py + 10); }
      else { ctx.moveTo(px, py - 1); ctx.lineTo(px - 5, py - 10); ctx.lineTo(px + 5, py - 10); }
      ctx.closePath();
      ctx.fill(); ctx.stroke();
    }
  },
  bubbles(ctx, L, c) {
    const { x, y, q, side } = L, { sx, sy, p } = c;
    const [i0, i1] = visRange(x, c.v0, c.v1);
    if (L._qmax === undefined) L._qmax = Math.max(1e-12, ...Array.from(q, (v) => (v > 0 ? v : 0)));
    for (let i = i0; i <= i1; i++) {
      const px = sx.px(x[i]), py = sy.px(y[i]);
      if (px < p.x - 12 || px > p.x + p.w + 12 || py < p.y - 12 || py > p.y + p.h + 12) continue;
      const r = 2 + Math.sqrt(Math.max(0, q[i]) / L._qmax) * 10;
      ctx.beginPath();
      ctx.arc(px, py, r, 0, Math.PI * 2);
      ctx.fillStyle = alpha(side[i] === 'buy' ? C.up : C.down, 0.3);
      ctx.fill();
      ctx.strokeStyle = side[i] === 'buy' ? C.up : C.down;
      ctx.lineWidth = 1;
      ctx.stroke();
    }
  },
  stack(ctx, L, c) {
    const { x } = L, { sx, sy } = c;
    const b = stackBounds(L);
    const [i0, i1] = visRange(x, c.v0, c.v1);
    if (L.bars) {
      const bw = Math.max(1, spacingPx(x, c) * 0.78);
      L.series.forEach((s, k) => {
        ctx.fillStyle = alpha(s.color, 0.87);
        for (let i = i0; i <= i1; i++) {
          const top = sy.px(b.hi[k][i]), bot = sy.px(b.lo[k][i]);
          if (bot - top >= 0.3 || top - bot >= 0.3) ctx.fillRect(sx.px(x[i]) - bw / 2, Math.min(top, bot), bw, Math.max(1, Math.abs(bot - top)));
        }
      });
      return;
    }
    L.series.forEach((s, k) => {
      ctx.beginPath();
      for (let i = i0; i <= i1; i++) ctx[i === i0 ? 'moveTo' : 'lineTo'](sx.px(x[i]), sy.px(b.hi[k][i]));
      for (let i = i1; i >= i0; i--) ctx.lineTo(sx.px(x[i]), sy.px(b.lo[k][i]));
      ctx.closePath();
      ctx.fillStyle = alpha(s.color, 0.8);
      ctx.fill();
      ctx.strokeStyle = s.color;
      ctx.lineWidth = 0.8;
      ctx.stroke();
    });
  },
  hline(ctx, L, c) {
    const y = Math.round(c.sy.px(L.y)) + 0.5;
    if (y < c.p.y || y > c.p.y + c.p.h) return;
    ctx.strokeStyle = L.color || C.bench;
    ctx.setLineDash(L.dash || [4, 4]);
    ctx.beginPath(); ctx.moveTo(c.p.x, y); ctx.lineTo(c.p.x + c.p.w, y); ctx.stroke();
    ctx.setLineDash([]);
  },
  heat(ctx, L, c) {
    const g = L.grid;
    if (!g) return;
    if (L._src !== g) { L._img = renderHeatImage(g); L._src = g; }
    const { sx, sy, p } = c;
    const tEnd = (j) => (j + 1 < g.nCols ? g.t[j + 1] : g.tEnd);
    const c0 = clamp(bisectRight(g.t, c.v0) - 1, 0, g.nCols - 1);
    const c1 = clamp(bisectLeft(g.t, c.v1), c0, g.nCols - 1);
    const pLo = sy.inv(p.y + p.h), pHi = sy.inv(p.y);
    const r0 = clamp(Math.floor((pLo - g.pmin) / g.dp + 0.5), 0, g.nRows - 1);
    const r1 = clamp(Math.ceil((pHi - g.pmin) / g.dp - 0.5), r0, g.nRows - 1);
    const x0 = sx.px(g.t[c0]), x1 = sx.px(tEnd(c1));
    const y0 = sy.px(g.pmin + (r1 + 0.5) * g.dp), y1 = sy.px(g.pmin + (r0 - 0.5) * g.dp);
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(L._img, c0, g.nRows - 1 - r1, c1 - c0 + 1, r1 - r0 + 1, x0, y0, Math.max(1, x1 - x0), Math.max(1, y1 - y0));
  },
};

function stackBounds(L) {
  if (L._b) return L._b;
  const n = L.x.length;
  const lo = L.series.map(() => new Float64Array(n)), hi = L.series.map(() => new Float64Array(n));
  const pmax = new Float64Array(n), nmin = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    let pos = 0, neg = 0;
    L.series.forEach((s, k) => {
      const v = Number.isFinite(s.y[i]) ? s.y[i] : 0;
      if (v >= 0) { lo[k][i] = pos; pos += v; hi[k][i] = pos; } else { hi[k][i] = neg; neg += v; lo[k][i] = neg; }
    });
    pmax[i] = pos; nmin[i] = neg;
  }
  L._b = { lo, hi, pmax, nmin };
  return L._b;
}

function layerColor(L) { return L.color || (L.type === 'candles' ? C.up : C.ink); }

class TimeChart extends Chart {
  constructor(host, opts = {}) {
    super(host, Object.assign({}, opts, { margin: Object.assign({ l: 70 }, opts.margin) }));
    this.opts = Object.assign({ yLog: false, yFmt: null, legend: true, freeY: false, yPad: 0.06 }, opts);
    this.sync = opts.sync || new Sync();
    this.sync.sub(this);
    this.layers = [];
    this.yUser = null;
    this.drag = null;
    this._ext = null;
    this.cv.addEventListener('wheel', (e) => this.onWheel(e), { passive: false });
    this.cv.addEventListener('pointerdown', (e) => this.onDown(e));
    this.cv.addEventListener('pointerup', (e) => this.onUp(e));
    this.cv.addEventListener('dblclick', () => { this.yUser = null; this.sync.set({ view: null }); });
  }
  setLayers(layers) { this.layers = layers; this._ext = null; this.m.t = this.opts.legend && this.legendEntries().length ? 26 : 10; this.invalidate(); }
  /** Full x extent over layers (and a hint of the point count for the zoom floor). */
  extent() {
    if (this._ext) return this._ext;
    let lo = Infinity, hi = -Infinity, n = 1;
    for (const L of this.layers) {
      if (!L.x || !L.x.length) continue;
      lo = Math.min(lo, L.x[0]); hi = Math.max(hi, L.x[L.x.length - 1]); n = Math.max(n, L.x.length);
    }
    if (!(lo <= hi)) { lo = 0; hi = 1; }
    if (lo === hi) { lo -= 500; hi += 500; }
    const first = this.layers.find((L) => L.x && L.x.length);
    const dateOnly = !!first && sameTimeOfDay(first.x);
    this._ext = { lo, hi, n, dateOnly };
    return this._ext;
  }
  viewX() { const e = this.extent(); return this.sync.view || [e.lo, e.hi]; }
  yRange(v0, v1) {
    const log = this.opts.yLog;
    let lo = Infinity, hi = -Infinity;
    const take = (v) => { if (!Number.isFinite(v) || (log && v <= 0)) return; if (v < lo) lo = v; if (v > hi) hi = v; };
    for (const L of this.layers) {
      if (L.noscale || !L.x || !L.x.length || L.type === 'hline' || L.type === 'volbars') continue;
      const [i0, i1] = visRange(L.x, v0, v1);
      const b = L.type === 'stack' ? stackBounds(L) : null;
      for (let i = i0; i <= i1; i++) {
        switch (L.type) {
          case 'candles': take(L.l[i]); take(L.h[i]); break;
          case 'bars': take(L.y[i]); take(0); break;
          case 'stack': take(b.pmax[i]); take(b.nmin[i]); break;
          case 'area': take(L.y[i]); if (L.base != null) take(L.base); break;
          case 'heat': break;
          default: take(L.y[i]);
        }
      }
    }
    if (!(lo <= hi)) return log ? [1, 10] : [0, 1];
    if (this.opts.yMin != null) lo = this.opts.yMin;
    if (this.opts.yMax != null) hi = this.opts.yMax;
    if (log) return [lo * 0.97, hi * 1.03];
    let pad = (hi - lo) * this.opts.yPad;
    if (!(pad > 0)) pad = Math.abs(hi) * 0.05 || 1;
    lo -= pad; hi += pad;
    if (this.opts.minSpan && hi - lo < this.opts.minSpan) {
      const mid = (hi + lo) / 2;
      lo = mid - this.opts.minSpan / 2; hi = mid + this.opts.minSpan / 2;
    }
    return [lo, hi];
  }
  draw(ctx, p) {
    const [v0, v1] = this.viewX();
    const sx = new Scale().domain(v0, v1).range(p.x, p.x + p.w);
    const [y0, y1] = this.yUser || this.yRange(v0, v1);
    const sy = new Scale(this.opts.yLog).domain(y0, y1).range(p.y + p.h, p.y);
    this.sx = sx; this.sy = sy;
    const count = Math.max(2, p.h / 38);
    const yt = this.opts.yLog ? logTicks(y0, y1, count) : linearTicks(y0, y1, count);
    drawYAxis(ctx, p, sy, yt.ticks, yt.step, this.opts.yFmt || (this.opts.yLog ? (v) => fmtNum(v) : null));
    const tt = timeTicks(v0, v1, p.w / 96);
    ctx.font = font(11);
    ctx.textAlign = 'center';
    ctx.textBaseline = 'top';
    for (const [i, t] of tt.ticks.entries()) {
      const x = Math.round(sx.px(t)) + 0.5;
      ctx.strokeStyle = C.grid;
      ctx.beginPath(); ctx.moveTo(x, p.y); ctx.lineTo(x, p.y + p.h); ctx.stroke();
      ctx.fillStyle = C.axis;
      const label = fmtTick(t, tt.kind, i === 0), half = ctx.measureText(label).width / 2;
      ctx.fillText(label, Math.min(Math.max(x, half), this.w - half), p.y + p.h + 6); // keep edge labels whole
    }
    ctx.save();
    ctx.beginPath(); ctx.rect(p.x, p.y, p.w, p.h); ctx.clip();
    const cx = { sx, sy, p, v0, v1 };
    for (const L of this.layers) if (L.type === 'hline' || (L.x && L.x.length)) PAINT[L.type](ctx, L, cx);
    ctx.restore();
    drawFrame(ctx, p);
    this.drawGuides(ctx, p, sx, sy);
    if (this.opts.legend) this.drawLegend(ctx, p);
  }
  drawGuides(ctx, p, sx, sy) {
    const { scrub, cursor } = this.sync;
    if (scrub != null) {
      const x = Math.round(sx.px(scrub)) + 0.5;
      if (x >= p.x && x <= p.x + p.w) {
        ctx.strokeStyle = C.accent;
        ctx.beginPath(); ctx.moveTo(x, p.y); ctx.lineTo(x, p.y + p.h); ctx.stroke();
      }
    }
    const m = this.mouse;
    const inPlot = m && m.x >= p.x && m.x <= p.x + p.w && m.y >= p.y && m.y <= p.y + p.h;
    if (inPlot) {
      ctx.strokeStyle = alpha(C.accent, 0.5);
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.moveTo(Math.round(m.x) + 0.5, p.y); ctx.lineTo(Math.round(m.x) + 0.5, p.y + p.h);
      ctx.moveTo(p.x, Math.round(m.y) + 0.5); ctx.lineTo(p.x + p.w, Math.round(m.y) + 0.5);
      ctx.stroke();
      ctx.setLineDash([]);
      const yv = sy.inv(m.y);
      drawLabelBox(ctx, this.opts.yFmt ? this.opts.yFmt(yv) : fmtNum(yv), p.x - 2, m.y, 'right', p);
      const t = sx.inv(m.x);
      drawLabelBox(ctx, fmtWhen(t, this.extent().dateOnly, this.extent().n > 5000), m.x, p.y + p.h + 12, 'center', p);
      this.tooltip(m, t);
    } else if (cursor != null && !m) {
      const x = Math.round(sx.px(cursor)) + 0.5;
      if (x >= p.x && x <= p.x + p.w) {
        ctx.strokeStyle = alpha(C.accent, 0.35);
        ctx.setLineDash([3, 3]);
        ctx.beginPath(); ctx.moveTo(x, p.y); ctx.lineTo(x, p.y + p.h); ctx.stroke();
        ctx.setLineDash([]);
      }
    }
  }
  legendEntries() {
    const out = [];
    for (const L of this.layers) {
      if (L.type === 'stack') L.series.slice(0, 8).forEach((s) => out.push({ color: s.color, label: s.label }));
      else if (L.label && L.type !== 'ghost') out.push({ color: layerColor(L), label: L.label, line: L.type === 'line' || L.type === 'step' || L.type === 'area', dash: L.dash });
    }
    return out;
  }
  /** Legend in a strip above the plot, so it never covers data. */
  drawLegend(ctx, p) {
    ctx.font = font(11);
    ctx.textAlign = 'left';
    ctx.textBaseline = 'middle';
    let x = p.x;
    const y = p.y - 13;
    for (const e of this.legendEntries()) {
      const w = ctx.measureText(e.label).width;
      if (x + w + 24 > p.x + p.w) break;
      ctx.fillStyle = ctx.strokeStyle = e.color;
      if (e.line) {
        ctx.lineWidth = 2; ctx.setLineDash(e.dash || []);
        ctx.beginPath(); ctx.moveTo(x, y); ctx.lineTo(x + 14, y); ctx.stroke();
        ctx.setLineDash([]); ctx.lineWidth = 1;
        x += 18;
      } else { ctx.fillRect(x, y - 4, 8, 8); x += 12; }
      ctx.fillStyle = C.text2;
      ctx.fillText(e.label, x, y);
      x += w + 16;
    }
  }
  tooltip(m, t) {
    const rows = [];
    let stamp = null;
    for (const L of this.layers) {
      if (!L.x || !L.x.length || L.noTip) continue;
      const i = nearest(L.x, t);
      if (stamp == null && L.type !== 'heat' && L.type !== 'hline') stamp = L.x[i];
      const f = L.fmt || this.opts.yFmt || ((v) => fmtNum(v));
      if (L.type === 'candles') {
        const fv = (v) => f(v);
        rows.push({ l: 'O / H', v: `${fv(L.o[i])} / ${fv(L.h[i])}` }, { l: 'L / C', v: `${fv(L.l[i])} / ${fv(L.c[i])}` });
      } else if (L.type === 'volbars') {
        rows.push({ l: 'Volume', v: fmtSI(L.v[i]) || fmtNum(L.v[i]) });
      } else if (L.type === 'stack') {
        L.series.slice(0, 12).forEach((s) => rows.push({ c: s.color, l: s.label, v: L.fmt ? f(s.y[i]) : fmtPct(s.y[i], 1) }));
      } else if (L.label && L.y && L.type !== 'markers' && L.type !== 'bubbles') {
        rows.push({ c: layerColor(L), l: L.label, v: Number.isFinite(L.y[i]) ? f(L.y[i]) : NA });
      }
    }
    if (!rows.length || stamp == null) { this.hideTip(); return; }
    this.showTip(m.x, m.y, fmtWhen(stamp, this.extent().dateOnly, true), rows);
  }
  // ---- interaction ----
  onWheel(e) {
    e.preventDefault();
    const p = this.plot;
    const m = this.pos(e);
    const f = Math.exp(clamp(e.deltaY, -240, 240) * 0.0016);
    if (e.shiftKey && this.opts.freeY && this.sy) {
      const [a, b] = this.yUser || this.yRange(...this.viewX());
      const anchor = this.sy.inv(m.y);
      this.yUser = [anchor - (anchor - a) * f, anchor + (b - anchor) * f];
      this.invalidate();
      return;
    }
    const ext = this.extent();
    const [v0, v1] = this.viewX();
    const anchor = v0 + clamp((m.x - p.x) / p.w, 0, 1) * (v1 - v0);
    const floor = Math.max(1, ((ext.hi - ext.lo) / ext.n) * 4);
    const span = clamp((v1 - v0) * f, floor, ext.hi - ext.lo);
    if (span >= ext.hi - ext.lo) { this.sync.set({ view: null }); return; }
    const frac = (anchor - v0) / (v1 - v0);
    this.setView(anchor - frac * span, anchor + (1 - frac) * span);
  }
  setView(a, b) {
    const ext = this.extent();
    const span = b - a;
    const slack = span * 0.05;
    if (a < ext.lo - slack) { a = ext.lo - slack; b = a + span; }
    if (b > ext.hi + slack) { b = ext.hi + slack; a = b - span; }
    this.sync.set({ view: [a, b] });
  }
  onDown(e) {
    if (e.button !== 0) return;
    this.cv.setPointerCapture(e.pointerId);
    this.drag = { x: e.clientX, y: e.clientY, view: this.viewX(), yv: this.sy ? [this.sy.d0, this.sy.d1] : null, moved: false };
  }
  onMove(e) {
    const m = this.mouse, p = this.plot;
    if (m && this.sx) this.sync.cursor = this.sx.inv(m.x);
    for (const c of this.sync.subs) if (c !== this) c.invalidate();
    const d = this.drag;
    if (!d) return;
    const dx = e.clientX - d.x, dy = e.clientY - d.y;
    if (Math.abs(dx) + Math.abs(dy) > 3) d.moved = true;
    if (!d.moved) return;
    const span = d.view[1] - d.view[0];
    this.setView(d.view[0] - (dx / p.w) * span, d.view[1] - (dx / p.w) * span);
    if (this.opts.freeY && d.yv) {
      const ys = d.yv[1] - d.yv[0];
      this.yUser = [d.yv[0] + (dy / p.h) * ys, d.yv[1] + (dy / p.h) * ys];
    }
  }
  onUp(e) {
    const d = this.drag;
    this.drag = null;
    if (d && !d.moved && this.sync.onPick && this.sx) this.sync.onPick(this.sx.inv(this.pos(e).x));
  }
  onLeave() {
    if (this.sync.cursor != null) this.sync.set({ cursor: null });
  }
}

// ======================================================================================
// BarChart (numeric x with arbitrary bars) and MatrixChart (heatmap grid)
// ======================================================================================
/** Small colour-keyed legend in the top-left corner of a plot. */
function drawSwatches(ctx, p, entries) {
  ctx.font = font(11);
  ctx.textAlign = 'left';
  ctx.textBaseline = 'middle';
  let x = p.x;
  const y = p.y - 13;
  for (const [color, label] of entries) {
    ctx.fillStyle = color;
    ctx.fillRect(x, y - 4, 8, 8);
    ctx.fillStyle = C.text2;
    ctx.fillText(label, x + 12, y);
    x += ctx.measureText(label).width + 28;
  }
}

class BarChart extends Chart {
  /** bars: [{x0, x1, y, color, label}]; curve: [[x, y]] overlay; xLabels: category tick labels. */
  constructor(host, opts = {}) {
    super(host, Object.assign({}, opts, { margin: Object.assign({ t: opts.legend ? 26 : 10 }, opts.margin) }));
    this.opts = opts;
    this.bars = [];
    this.curve = null;
  }
  set(bars, curve) { this.bars = bars; this.curve = curve || null; this.m.t = this.opts.legend ? 26 : 10; this.invalidate(); }
  draw(ctx, p) {
    const bars = this.bars;
    if (!bars.length) return;
    const xs0 = Math.min(...bars.map((b) => b.x0)), xs1 = Math.max(...bars.map((b) => b.x1));
    let ymax = Math.max(0, ...bars.map((b) => (Number.isFinite(b.hi) ? Math.max(b.y, b.hi) : b.y)));
    let ymin = Math.min(0, ...bars.map((b) => (Number.isFinite(b.lo) ? Math.min(b.y, b.lo) : b.y)));
    for (const hl of this.opts.hlines || []) { ymax = Math.max(ymax, hl.y); ymin = Math.min(ymin, hl.y); }
    if (this.curve) for (const [, y] of this.curve) ymax = Math.max(ymax, y);
    if (ymax === ymin) ymax = ymin + 1;
    const padY = (ymax - ymin) * 0.08;
    const sx = new Scale().domain(xs0, xs1).range(p.x, p.x + p.w);
    const sy = new Scale().domain(ymin < 0 ? ymin - padY : 0, ymax + padY).range(p.y + p.h, p.y);
    this.sx = sx; this.sy = sy;
    const yt = linearTicks(sy.d0, sy.d1, Math.max(2, p.h / 36));
    drawYAxis(ctx, p, sy, yt.ticks, yt.step, this.opts.yFmt);
    ctx.font = font(11);
    ctx.textAlign = 'center';
    ctx.textBaseline = 'top';
    ctx.fillStyle = C.axis;
    if (this.opts.xTicks || this.opts.xLabels) {
      const ticks = this.opts.xTicks || bars.map((b, i) => [(b.x0 + b.x1) / 2, this.opts.xLabels[i]]);
      const widest = Math.max(1, ...ticks.map(([, l]) => ctx.measureText(l).width));
      const pitch = ticks.length > 1 ? Math.abs(sx.px(ticks[1][0]) - sx.px(ticks[0][0])) : p.w;
      const stride = Math.max(1, Math.ceil((widest + 8) / Math.max(1, pitch)));
      ticks.forEach(([x, l], i) => { if (i % stride === 0) ctx.fillText(l, sx.px(x), p.y + p.h + 6); });
    } else {
      const xt = linearTicks(xs0, xs1, Math.max(2, p.w / 80));
      for (const t of xt.ticks) {
        const x = Math.round(sx.px(t)) + 0.5;
        ctx.strokeStyle = C.grid;
        ctx.beginPath(); ctx.moveTo(x, p.y); ctx.lineTo(x, p.y + p.h); ctx.stroke();
        ctx.fillText(this.opts.xFmt ? this.opts.xFmt(t) : fmtAxis(t, xt.step), x, p.y + p.h + 6);
      }
    }
    const y0 = sy.px(0);
    this.hit = -1;
    const mx = this.mouse ? this.mouse.x : null;
    bars.forEach((b, i) => {
      const x0 = sx.px(b.x0) + 0.5, x1 = sx.px(b.x1) - 0.5;
      const hot = mx != null && mx >= x0 && mx <= x1;
      if (hot) this.hit = i;
      ctx.fillStyle = b.color || (b.y >= 0 ? C.up : C.down);
      ctx.globalAlpha = hot ? 1 : 0.78;
      const y = sy.px(b.y);
      ctx.fillRect(x0, Math.min(y, y0), Math.max(1, x1 - x0), Math.max(1, Math.abs(y - y0)));
      ctx.globalAlpha = 1;
      if (Number.isFinite(b.lo) && Number.isFinite(b.hi)) {
        const cx = Math.round((x0 + x1) / 2) + 0.5, cap = Math.max(2, Math.min(8, (x1 - x0) / 3));
        ctx.strokeStyle = C.ink;
        ctx.beginPath();
        ctx.moveTo(cx, sy.px(b.lo)); ctx.lineTo(cx, sy.px(b.hi));
        ctx.moveTo(cx - cap, sy.px(b.lo)); ctx.lineTo(cx + cap, sy.px(b.lo));
        ctx.moveTo(cx - cap, sy.px(b.hi)); ctx.lineTo(cx + cap, sy.px(b.hi));
        ctx.stroke();
      }
      if (b.outline) { ctx.strokeStyle = b.outline; ctx.lineWidth = 1.5; ctx.strokeRect(x0, Math.min(y, y0), Math.max(1, x1 - x0), Math.max(1, Math.abs(y - y0))); ctx.lineWidth = 1; }
    });
    ctx.strokeStyle = C.lineStrong;
    ctx.beginPath(); ctx.moveTo(p.x, Math.round(y0) + 0.5); ctx.lineTo(p.x + p.w, Math.round(y0) + 0.5); ctx.stroke();
    if (this.curve) {
      ctx.strokeStyle = C.ink;
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      this.curve.forEach(([x, y], i) => ctx[i ? 'lineTo' : 'moveTo'](sx.px(x), sy.px(y)));
      ctx.stroke();
      ctx.lineWidth = 1;
    }
    ctx.save();
    ctx.beginPath(); ctx.rect(p.x, p.y, p.w, p.h); ctx.clip();
    for (const hl of this.opts.hlines || []) {
      const yy = Math.round(sy.px(hl.y)) + 0.5;
      ctx.strokeStyle = hl.color || C.bench;
      ctx.setLineDash(hl.dash || [4, 3]);
      ctx.beginPath(); ctx.moveTo(p.x, yy); ctx.lineTo(p.x + p.w, yy); ctx.stroke();
    }
    for (const vl of this.opts.vlines || []) {
      const xx = Math.round(sx.px(vl.x)) + 0.5;
      ctx.strokeStyle = vl.color || C.ink;
      ctx.setLineDash(vl.dash || []);
      ctx.lineWidth = vl.width || 1.5;
      ctx.beginPath(); ctx.moveTo(xx, p.y); ctx.lineTo(xx, p.y + p.h); ctx.stroke();
      ctx.lineWidth = 1;
      if (vl.label) {
        ctx.setLineDash([]);
        ctx.font = font(11);
        ctx.textBaseline = 'top';
        ctx.fillStyle = vl.color || C.ink;
        const right = xx > p.x + p.w * 0.6;
        ctx.textAlign = right ? 'right' : 'left';
        ctx.fillText(vl.label, xx + (right ? -5 : 5), p.y + 20);
      }
    }
    ctx.setLineDash([]);
    ctx.restore();
    drawFrame(ctx, p);
    if (this.opts.legend) drawSwatches(ctx, p, this.opts.legend);
    if (this.hit >= 0 && this.mouse) {
      const b = bars[this.hit];
      this.showTip(this.mouse.x, this.mouse.y, b.label, b.rows || [{ l: b.series || this.opts.valueLabel || 'Value', v: this.opts.yFmt ? this.opts.yFmt(b.y) : fmtNum(b.y) }]);
    } else this.hideTip();
  }
}

function lerpColor(a, b, t) {
  return `rgb(${Math.round(a[0] + (b[0] - a[0]) * t)},${Math.round(a[1] + (b[1] - a[1]) * t)},${Math.round(a[2] + (b[2] - a[2]) * t)})`;
}

class MatrixChart extends Chart {
  /** values[row][col]; mode 'div' (symmetric around 0) or 'seq' (min..max). */
  constructor(host, opts) {
    super(host, Object.assign({ margin: { l: 60, r: 8, t: 22, b: 6 } }, opts));
    this.opts = Object.assign({ mode: 'div', fmt: (v) => fmtNum(v), pos: hex(C.up), neg: hex(C.down), lo: null, hi: null }, opts);
    this.hover = null;
  }
  set(rows, cols, values, extra = {}) {
    Object.assign(this, { rowLabels: rows, colLabels: cols, values, highlight: extra.highlight || null });
    const flat = values.flat().filter(Number.isFinite);
    this.vmax = Math.max(1e-12, this.opts.vmax ?? Math.max(0, ...flat.map(Math.abs)));
    this.vmin = flat.length ? Math.min(...flat) : 0;
    this.vhi = flat.length ? Math.max(...flat) : 1;
    this.invalidate();
  }
  color(v) {
    if (!Number.isFinite(v)) return null;
    if (this.opts.mode === 'seq') {
      const t = (v - this.vmin) / (this.vhi - this.vmin || 1);
      return lerpColor(hex(C.surface), hex(C.c1), 0.1 + 0.85 * t);
    }
    if (this.opts.mode === 'cov') {
      // complete coverage is a calm green; any shortfall turns red in proportion
      return v >= 0.999 ? lerpColor(hex(C.surface), hex(C.up), 0.5) : lerpColor(hex(C.surface), hex(C.down), 0.3 + 0.7 * (1 - clamp(v, 0, 1)));
    }
    const t = Math.min(1, Math.abs(v) / this.vmax) ** 0.8;
    return lerpColor(hex(C.surface), v >= 0 ? this.opts.pos : this.opts.neg, 0.85 * t);
  }
  geometry() {
    const p = this.plot, rows = this.rowLabels.length, cols = this.colLabels.length;
    return { p, cw: p.w / cols, ch: p.h / rows };
  }
  onMove() {
    const { p, cw, ch } = this.geometry();
    const m = this.mouse;
    const c = Math.floor((m.x - p.x) / cw), r = Math.floor((m.y - p.y) / ch);
    this.hover = c >= 0 && r >= 0 && c < this.colLabels.length && r < this.rowLabels.length ? [r, c] : null;
  }
  onLeave() { this.hover = null; }
  draw(ctx) {
    if (!this.values) return;
    const { p, cw, ch } = this.geometry();
    ctx.font = font(11);
    ctx.textBaseline = 'middle';
    ctx.textAlign = 'center';
    ctx.fillStyle = C.axis;
    const widest = Math.max(1, ...this.colLabels.map((l) => ctx.measureText(l).width));
    const cs = Math.max(1, Math.ceil((widest + 8) / cw)), rs = Math.max(1, Math.ceil(12 / ch));
    this.colLabels.forEach((l, c) => { if (c % cs === 0) ctx.fillText(l, p.x + (c + 0.5) * cw, p.y - 10); });
    ctx.textAlign = 'right';
    this.rowLabels.forEach((l, r) => { if (r % rs === 0) ctx.fillText(l, p.x - 6, p.y + (r + 0.5) * ch); });
    const showText = cw > 34 && ch > 12;
    this.values.forEach((row, r) => row.forEach((v, c) => {
      const x = p.x + c * cw, y = p.y + r * ch;
      const col = this.color(v);
      ctx.fillStyle = col || C.sunken;
      ctx.fillRect(x + 0.5, y + 0.5, Math.max(0.5, cw - 1), Math.max(0.5, ch - 1));
      if (showText && col) {
        ctx.fillStyle = inkOn(col);
        ctx.textAlign = 'center';
        ctx.fillText(minus(this.opts.fmt(v)), x + cw / 2, y + ch / 2 + 0.5);
      }
    }));
    if (this.highlight) {
      ctx.strokeStyle = C.ink;
      ctx.lineWidth = 1.5;
      ctx.strokeRect(p.x + this.highlight[1] * cw + 1, p.y + this.highlight[0] * ch + 1, cw - 2, ch - 2);
      ctx.lineWidth = 1;
    }
    const h = this.hover;
    if (h && this.mouse) {
      ctx.strokeStyle = C.accent;
      ctx.strokeRect(p.x + h[1] * cw + 0.5, p.y + h[0] * ch + 0.5, cw - 1, ch - 1);
      const v = this.values[h[0]][h[1]];
      const extra = this.opts.tipRows ? this.opts.tipRows(h[0], h[1]) : [];
      this.showTip(this.mouse.x, this.mouse.y, `${this.rowLabels[h[0]]} \u00d7 ${this.colLabels[h[1]]}`,
        [{ l: this.opts.valueLabel || 'Value', v: Number.isFinite(v) ? this.opts.fmt(v) : NA }, ...extra]);
    } else this.hideTip();
  }
}

// ======================================================================================
// ScatterChart (numeric x/y points), issue markers, generic virtual DataTable
// ======================================================================================
class ScatterChart extends Chart {
  /** pts: {x[], y[], color[]}; opts.tip(i) -> {h, rows}; opts.diag draws y = x; opts.xLabel names the x axis. */
  constructor(host, opts = {}) {
    super(host, Object.assign({ margin: { b: 36 } }, opts));
    this.opts = opts;
    this.pts = null;
  }
  set(pts, lines) { this.pts = pts; this.lines = lines || []; this.invalidate(); }
  draw(ctx, p) {
    const q = this.pts;
    if (!q || !q.x.length) return;
    const span = (a) => {
      let lo = Infinity, hi = -Infinity;
      for (const v of a) if (Number.isFinite(v)) { if (v < lo) lo = v; if (v > hi) hi = v; }
      if (!(lo <= hi)) { lo = 0; hi = 1; }
      const pad = (hi - lo) * 0.06 || Math.abs(hi) * 0.05 || 1;
      return [lo - pad, hi + pad];
    };
    const [x0, x1] = span(q.x), [y0, y1] = span(q.y);
    const sx = new Scale().domain(x0, x1).range(p.x, p.x + p.w);
    const sy = new Scale().domain(y0, y1).range(p.y + p.h, p.y);
    const yt = linearTicks(y0, y1, Math.max(2, p.h / 38));
    drawYAxis(ctx, p, sy, yt.ticks, yt.step, this.opts.yFmt);
    const xt = linearTicks(x0, x1, Math.max(2, p.w / 84));
    ctx.font = font(11);
    ctx.textAlign = 'center';
    ctx.textBaseline = 'top';
    for (const t of xt.ticks) {
      const x = Math.round(sx.px(t)) + 0.5;
      if (x < p.x || x > p.x + p.w) continue;
      ctx.strokeStyle = C.grid;
      ctx.beginPath(); ctx.moveTo(x, p.y); ctx.lineTo(x, p.y + p.h); ctx.stroke();
      ctx.fillStyle = C.axis;
      ctx.fillText(this.opts.xFmt ? this.opts.xFmt(t) : fmtAxis(t, xt.step), x, p.y + p.h + 6);
    }
    if (this.opts.xLabel) { ctx.fillStyle = C.axis; ctx.fillText(this.opts.xLabel, p.x + p.w / 2, p.y + p.h + 20); }
    ctx.save();
    ctx.beginPath(); ctx.rect(p.x, p.y, p.w, p.h); ctx.clip();
    ctx.strokeStyle = C.lineStrong;
    for (const [horizontal, v] of [[true, 0], [false, 0]]) {
      ctx.beginPath();
      if (horizontal) { const y = Math.round(sy.px(v)) + 0.5; ctx.moveTo(p.x, y); ctx.lineTo(p.x + p.w, y); }
      else { const x = Math.round(sx.px(v)) + 0.5; ctx.moveTo(x, p.y); ctx.lineTo(x, p.y + p.h); }
      ctx.stroke();
    }
    for (const L of this.lines || []) {
      ctx.strokeStyle = L.color || C.ink;
      ctx.lineWidth = L.width || 1.4;
      ctx.beginPath();
      let open = false, prev = 0;
      L.x.forEach((x, i) => {
        if (!Number.isFinite(x) || !Number.isFinite(L.y[i])) return;
        if (!open) ctx.moveTo(sx.px(x), sy.px(L.y[i]));
        else { if (L.step) ctx.lineTo(sx.px(x), sy.px(prev)); ctx.lineTo(sx.px(x), sy.px(L.y[i])); }
        open = true; prev = L.y[i];
      });
      ctx.stroke();
      ctx.lineWidth = 1;
    }
    if (this.opts.diag) {
      const lo = Math.max(x0, y0), hi = Math.min(x1, y1);
      ctx.strokeStyle = C.bench;
      ctx.setLineDash([5, 4]);
      ctx.beginPath(); ctx.moveTo(sx.px(lo), sy.px(lo)); ctx.lineTo(sx.px(hi), sy.px(hi)); ctx.stroke();
      ctx.setLineDash([]);
    }
    const m = this.mouse;
    let hit = -1, best = 12 * 12;
    const r = q.x.length > 1500 ? 2 : 3.2;
    for (let i = 0; i < q.x.length; i++) {
      if (!Number.isFinite(q.x[i]) || !Number.isFinite(q.y[i])) continue;
      const px = sx.px(q.x[i]), py = sy.px(q.y[i]);
      if (m) { const d = (px - m.x) ** 2 + (py - m.y) ** 2; if (d < best) { best = d; hit = i; } }
      ctx.fillStyle = (q.color ? q.color[i] : C.c1);
      ctx.globalAlpha = 0.7;
      ctx.beginPath(); ctx.arc(px, py, r, 0, Math.PI * 2); ctx.fill();
    }
    ctx.globalAlpha = 1;
    if (hit >= 0) {
      ctx.strokeStyle = C.ink;
      ctx.beginPath(); ctx.arc(sx.px(q.x[hit]), sy.px(q.y[hit]), r + 2, 0, Math.PI * 2); ctx.stroke();
    }
    ctx.restore();
    drawFrame(ctx, p);
    if (hit >= 0 && this.opts.tip) { const t = this.opts.tip(hit); this.showTip(m.x, m.y, t.h, t.rows); } else this.hideTip();
  }
}

/** Diamonds at (x, y) coloured per point; drawn on a TimeChart layer of type 'issues'. */
PAINT.issues = (ctx, L, c) => {
  const { sx, sy, p } = c;
  const [i0, i1] = visRange(L.x, c.v0, c.v1);
  for (let i = i0; i <= i1; i++) {
    const px = sx.px(L.x[i]), py = sy.px(L.y[i]);
    if (!Number.isFinite(py) || px < p.x - 6 || px > p.x + p.w + 6 || py < p.y - 6 || py > p.y + p.h + 6) continue;
    ctx.fillStyle = L.color[i];
    ctx.strokeStyle = C.surface;
    ctx.beginPath();
    ctx.moveTo(px, py - 5); ctx.lineTo(px + 4, py); ctx.lineTo(px, py + 5); ctx.lineTo(px - 4, py);
    ctx.closePath();
    ctx.fill(); ctx.stroke();
  }
};

/** Sortable table that renders only the visible rows. cols: [{k, l, f, cls}]; opts: {sortKey, asc, onPick}. */
class DataTable {
  constructor(host, cols, rows, opts = {}) {
    this.cols = cols;
    this.all = rows;
    this.rows = rows.slice();
    this.onPick = opts.onPick || null;
    this.sortKey = opts.sortKey || null;
    this.asc = opts.asc !== false;
    this.rh = 24;
    // one alignment per column, shared by its header and its body cells: numbers right, text left
    this.align = cols.map((c) => c.align || (rows.some((r) => typeof r[c.k] === 'number') ? 'r' : 'l'));
    this.wrap = el('div', { class: 'vq-table-wrap' });
    this.tbody = el('tbody');
    this.heads = cols.map((c, i) => el('th', { class: 'a-' + this.align[i], scope: 'col', 'aria-sort': 'none' },
      el('button', { type: 'button', class: 'th-in', onclick: () => this.sort(c.k) }, el('span', { text: c.l }), el('i', { class: 'dir', 'aria-hidden': 'true' }))));
    this.wrap.append(el('table', { class: 'vq' }, el('thead', null, el('tr', null, ...this.heads)), this.tbody));
    host.append(this.wrap);
    this.wrap.addEventListener('scroll', () => this.render());
    new ResizeObserver(() => this.render()).observe(this.wrap);
    this.resort();
  }
  setRows(rows) { this.all = rows; this.resort(); this.wrap.scrollTop = 0; }
  sort(key) {
    this.asc = this.sortKey === key ? !this.asc : true;
    this.sortKey = key;
    this.resort();
  }
  resort() {
    const key = this.sortKey, dir = this.asc ? 1 : -1;
    this.rows = this.all.slice();
    if (key) {
      const rank = (v) => (v == null ? 1 : 0);
      this.rows.sort((a, b) => rank(a[key]) - rank(b[key]) || (a[key] < b[key] ? -dir : a[key] > b[key] ? dir : 0));
    }
    this.heads.forEach((h, i) => {
      const on = this.cols[i].k === key;
      h.classList.toggle('sorted', on);
      h.setAttribute('aria-sort', on ? (this.asc ? 'ascending' : 'descending') : 'none');
      h.querySelector('.dir').textContent = on ? (this.asc ? '\u25b2' : '\u25bc') : '';
    });
    this.render();
  }
  render() {
    const RH = this.rh, n = this.rows.length;
    const start = Math.max(0, Math.floor(this.wrap.scrollTop / RH) - 6);
    const end = Math.min(n, start + Math.ceil((this.wrap.clientHeight || 300) / RH) + 12);
    const spacer = (h) => { const td = el('td'); td.colSpan = this.cols.length; td.style.height = h + 'px'; return el('tr', { class: 'spacer' }, td); };
    const rows = [];
    if (start > 0) rows.push(spacer(start * RH));
    for (let i = start; i < end; i++) {
      const r = this.rows[i];
      rows.push(el('tr', { class: this.onPick ? 'row' : '', onclick: this.onPick ? () => this.onPick(r) : null },
        ...this.cols.map((c, j) => {
          const text = minus(c.f(r[c.k], r));
          const value = j === 0 && this.onPick ? el('button', { type: 'button', class: 'row-pick', 'data-row': i, text }) : text;
          return el('td', { class: `a-${this.align[j]} ${c.cls ? c.cls(r) : ''}`.trim() }, value);
        })));
    }
    if (end < n) rows.push(spacer((n - end) * RH));
    if (!n) rows.push(el('tr', { class: 'spacer' }, el('td', { colspan: this.cols.length, class: 'none', text: 'No rows' })));
    const focused = this.tbody.contains(document.activeElement) ? document.activeElement.dataset.row : null;
    this.tbody.replaceChildren(...rows);
    if (focused != null) this.tbody.querySelector(`[data-row="${focused}"]`)?.focus({ preventScroll: true });
  }
}

// ======================================================================================
// order-book grid: dense (price rows x time columns) arrays shared by heatmap and 3D
// ======================================================================================
/**
 * Bins frames into a dense grid. Cells hold the max resting size seen in the bin, separately for
 * bids and asks. Row r is centred on price pmin + r*dp; column c starts at t[c].
 */
function buildGrid(frames, tick, maxRows, maxCols) {
  const n = frames.length;
  if (!n || !(tick > 0)) return null;
  let lo = Infinity, hi = -Infinity;
  for (const f of frames) {
    for (const side of [f.bids, f.asks]) {
      for (const lv of side) { const k = Math.round(lv[0] / tick); if (k < lo) lo = k; if (k > hi) hi = k; }
    }
  }
  if (!Number.isFinite(lo)) return null;
  const nTick = hi - lo + 1;
  const rowBin = Math.ceil(nTick / maxRows), nRows = Math.ceil(nTick / rowBin);
  const colBin = Math.ceil(n / maxCols), nCols = Math.ceil(n / colBin);
  const bid = new Float32Array(nRows * nCols), ask = new Float32Array(nRows * nCols);
  const t = new Float64Array(nCols), mid = new Float64Array(nCols).fill(NaN);
  for (let i = 0; i < n; i++) {
    const f = frames[i], c = Math.floor(i / colBin);
    if (i % colBin === 0) t[c] = f.t;
    if (isNum(f.mid)) mid[c] = f.mid;
    for (const [side, arr] of [[f.bids, bid], [f.asks, ask]]) {
      for (const lv of side) {
        const idx = Math.floor((Math.round(lv[0] / tick) - lo) / rowBin) * nCols + c;
        if (lv[1] > arr[idx]) arr[idx] = lv[1];
      }
    }
  }
  const dt = n > 1 ? (frames[n - 1].t - frames[0].t) / (n - 1) : 1;
  // 99th percentile of positive sizes (sampled) caps the colour / height scale against outliers
  const sample = [];
  const stride = Math.max(1, Math.floor((nRows * nCols) / 20000));
  for (let i = 0; i < nRows * nCols; i += stride) { const s = Math.max(bid[i], ask[i]); if (s > 0) sample.push(s); }
  sample.sort((a, b) => a - b);
  const cap = sample.length ? sample[Math.min(sample.length - 1, Math.floor(sample.length * 0.99))] : 1;
  return {
    nRows, nCols, rowBin, colBin, t, mid, bid, ask, cap,
    tEnd: frames[n - 1].t + Math.max(dt, 1e-3) * Math.max(1, Math.min(colBin, 1)),
    pmin: (lo + (rowBin - 1) / 2) * tick, dp: rowBin * tick,
  };
}

function rampLut(stops) {
  const lut = new Uint8ClampedArray(256 * 3);
  for (let i = 0; i < 256; i++) {
    const v = i / 255;
    let k = 0;
    while (k < stops.length - 2 && v > stops[k + 1][0]) k++;
    const [a, ca] = stops[k], [b, cb] = stops[k + 1];
    const u = clamp((v - a) / (b - a), 0, 1);
    for (let j = 0; j < 3; j++) lut[i * 3 + j] = ca[j] + (cb[j] - ca[j]) * u;
  }
  return lut;
}

/** Log-scaled intensity image, one pixel per cell, price increasing upward. */
function renderHeatImage(g) {
  const cv = document.createElement('canvas');
  cv.width = g.nCols; cv.height = g.nRows;
  const ctx = cv.getContext('2d');
  const img = ctx.createImageData(g.nCols, g.nRows);
  const k = 30 / g.cap, norm = Math.log1p(30);
  for (let r = 0; r < g.nRows; r++) {
    const row = (g.nRows - 1 - r) * g.nCols;
    for (let c = 0; c < g.nCols; c++) {
      const b = g.bid[r * g.nCols + c], a = g.ask[r * g.nCols + c];
      const s = Math.max(a, b);
      if (!(s > 0)) continue;
      const v = Math.round(clamp(Math.log1p(s * k) / norm, 0, 1) * 255);
      const lut = b >= a ? BID_LUT : ASK_LUT;
      const o = (row + c) * 4;
      img.data[o] = lut[v * 3]; img.data[o + 1] = lut[v * 3 + 1]; img.data[o + 2] = lut[v * 3 + 2];
      img.data[o + 3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);
  return cv;
}

/** Fractional column position of time t (linear between column start times). */
function colFloat(g, t) {
  const j = clamp(bisectRight(g.t, t) - 1, 0, g.nCols - 1);
  const t0 = g.t[j], t1 = j + 1 < g.nCols ? g.t[j + 1] : g.tEnd;
  return clamp(j + (t - t0) / (t1 - t0 || 1), 0, g.nCols - 1);
}

// ======================================================================================
// order-book model + derived columns
// ======================================================================================
class BookModel {
  constructor(instrument, cap = Infinity) {
    this.instrument = instrument;
    this.cap = cap;
    this.frames = [];
    this.trades = [];
    this.agent = null;
  }
  get tick() { return this.instrument.tick_size; }
  reset(instrument) { this.instrument = instrument; this.frames = []; this.trades = []; this.agent = null; }
  pushFrame(f) {
    this.frames.push(f);
    for (const tr of f.trades || []) this.trades.push(tr);
    if (f.agent) {
      const a = this.agent || (this.agent = { name: 'Agent', t: [], inventory: [], pnl: [], bid: [], ask: [], fills: [] });
      a.t.push(f.t); a.inventory.push(f.agent.inventory); a.pnl.push(f.agent.pnl);
      a.bid.push(f.agent.bid); a.ask.push(f.agent.ask);
    }
    if (this.frames.length > this.cap + 50) this.trim();
  }
  /** Drops the oldest frames (and trades/agent samples before them) down to `cap`. */
  trim() {
    this.frames.splice(0, this.frames.length - this.cap);
    const t0 = this.frames[0].t;
    this.trades = this.trades.slice(bisectLeft(this.trades.map((x) => x.t), t0));
    const a = this.agent;
    if (a) {
      const k = bisectLeft(a.t, t0);
      for (const key of ['t', 'inventory', 'pnl', 'bid', 'ask']) a[key].splice(0, k);
    }
  }
}

function deriveColumns(frames, tick) {
  const n = frames.length;
  const col = { t: new Array(n), mid: new Array(n), micro: new Array(n), spread: new Array(n), imb: new Array(n), ofi: new Array(n) };
  frames.forEach((f, i) => {
    col.t[i] = f.t; col.mid[i] = num(f.mid); col.micro[i] = num(f.microprice);
    col.spread[i] = num(f.spread) / tick; col.imb[i] = num(f.imbalance); col.ofi[i] = num(f.ofi);
  });
  return col;
}

// ======================================================================================
// DOM ladder and depth chart (state at the scrubbed frame)
// ======================================================================================
class Ladder extends Chart {
  constructor(host) { super(host, { margin: { l: 0, r: 0, t: 0, b: 0 } }); this.frame = null; this.tick = 0.01; }
  set(frame, tick) { this.frame = frame; this.tick = tick; this.invalidate(); }
  draw(ctx) {
    const f = this.frame, W = this.w, H = this.h;
    ctx.font = font(12);
    ctx.textBaseline = 'middle';
    const RH = 17, head = 22;
    ctx.fillStyle = C.axis;
    ctx.textAlign = 'right';
    ctx.fillText('Price', 78, 11);
    ctx.fillText('Size', 142, 11);
    ctx.textAlign = 'left';
    ctx.fillText('Depth', 154, 11);
    ctx.strokeStyle = C.lineStrong;
    ctx.beginPath(); ctx.moveTo(0, head - 0.5); ctx.lineTo(W, head - 0.5); ctx.stroke();
    if (!f || (!f.bids.length && !f.asks.length)) {
      ctx.fillStyle = C.axis; ctx.textAlign = 'center'; ctx.fillText('no book', W / 2, H / 2);
      return;
    }
    const tick = this.tick, dec = decimalsOf(tick);
    const cap = Math.max(3, Math.floor((H - head) / RH));
    const bestAsk = f.asks.length ? f.asks[0][0] : null, bestBid = f.bids.length ? f.bids[0][0] : null;
    const key = (p) => Math.round(p / tick);
    const sizes = new Map();
    for (const lv of f.asks) sizes.set(key(lv[0]), [lv[1], 'a']);
    for (const lv of f.bids) sizes.set(key(lv[0]), [lv[1], 'b']);
    // ladder spans (bestAsk + n-1 ticks) down to (bestBid - n+1 ticks); shrink n until it fits
    let top, bottom;
    const spreadRows = bestAsk != null && bestBid != null ? key(bestAsk) - key(bestBid) - 1 : 0;
    let n = Math.max(1, Math.floor((cap - spreadRows) / 2));
    if (bestAsk != null && bestBid != null) { top = key(bestAsk) + n - 1; bottom = key(bestBid) - n + 1; }
    else if (bestAsk != null) { top = key(bestAsk) + cap - 1; bottom = key(bestAsk); }
    else { top = key(bestBid); bottom = key(bestBid) - cap + 1; }
    let maxSize = 1e-12;
    for (let k = bottom; k <= top; k++) { const s = sizes.get(k); if (s && s[0] > maxSize) maxSize = s[0]; }
    const last = isNum(f.last_price) ? key(f.last_price) : null;
    let cum = 0;
    const cums = new Map();
    for (let k = key(bestAsk ?? top); k <= top; k++) { const s = sizes.get(k); if (s && s[1] === 'a') cum += s[0]; cums.set(k, cum); }
    cum = 0;
    for (let k = key(bestBid ?? bottom); k >= bottom; k--) { const s = sizes.get(k); if (s && s[1] === 'b') cum += s[0]; cums.set(k, cum); }
    const cmax = Math.max(1e-12, ...cums.values());
    let y = head;
    for (let k = top; k >= bottom && y + RH <= H + 1; k--, y += RH) {
      const s = sizes.get(k);
      const col = s ? (s[1] === 'a' ? C.down : C.up) : null;
      if (k === last) { ctx.fillStyle = C.ink; ctx.fillRect(0, y + 1, 3, RH - 2); }
      if (cums.has(k) && cums.get(k) > 0) {
        ctx.fillStyle = s && s[1] === 'a' ? alpha(C.down, 0.1) : alpha(C.up, 0.1);
        ctx.fillRect(154, y + 1, (cums.get(k) / cmax) * (W - 160), RH - 2);
      }
      if (s) {
        ctx.fillStyle = alpha(col, 0.35);
        ctx.fillRect(154, y + 3, Math.max(1, (s[0] / maxSize) * (W - 160)), RH - 6);
      }
      ctx.textAlign = 'right';
      ctx.fillStyle = col || C.axis;
      ctx.fillText(fixed((k * tick), dec), 78, y + RH / 2 + 0.5);
      ctx.fillStyle = s ? C.text : C.axis;
      ctx.fillText(s ? fmtNum(s[0]) : '', 142, y + RH / 2 + 0.5);
      ctx.fillStyle = C.grid;
      ctx.fillRect(0, y + RH - 1, W, 1);
    }
  }
}

class DepthChart extends Chart {
  constructor(host) {
    super(host, { margin: { l: 44, r: 10, t: 10, b: 22 } });
    this.frame = null; this.tick = 0.01;
  }
  set(frame, tick) { this.frame = frame; this.tick = tick; this.invalidate(); }
  cumulative(levels) {
    let c = 0;
    return levels.map(([p, q]) => [p, (c += q)]);
  }
  draw(ctx, p) {
    const f = this.frame;
    if (!f || (!f.bids.length && !f.asks.length)) return;
    const bids = this.cumulative(f.bids), asks = this.cumulative(f.asks);
    const all = bids.concat(asks);
    const x0 = Math.min(...all.map((l) => l[0])), x1 = Math.max(...all.map((l) => l[0]));
    const ymax = Math.max(...all.map((l) => l[1])) * 1.08;
    const sx = new Scale().domain(x0 - this.tick, x1 + this.tick).range(p.x, p.x + p.w);
    const sy = new Scale().domain(0, ymax).range(p.y + p.h, p.y);
    const yt = linearTicks(0, ymax, Math.max(2, p.h / 36));
    drawYAxis(ctx, p, sy, yt.ticks, yt.step);
    const xt = linearTicks(x0, x1, Math.max(2, p.w / 70));
    ctx.font = font(11); ctx.textAlign = 'center'; ctx.textBaseline = 'top'; ctx.fillStyle = C.axis;
    const dec = decimalsOf(this.tick);
    for (const t of xt.ticks) ctx.fillText(fixed(t, dec), sx.px(t), p.y + p.h + 6);
    const side = (levels, color) => {
      if (!levels.length) return;
      ctx.beginPath();
      ctx.moveTo(sx.px(levels[0][0]), sy.px(0));
      levels.forEach(([price, cum], i) => {
        ctx.lineTo(sx.px(price), sy.px(i ? levels[i - 1][1] : 0));
        ctx.lineTo(sx.px(price), sy.px(cum));
      });
      ctx.lineTo(sx.px(levels[levels.length - 1][0]), sy.px(0));
      ctx.closePath();
      ctx.fillStyle = alpha(color, 0.14); ctx.fill();
      ctx.strokeStyle = color; ctx.lineWidth = 1.3; ctx.stroke();
    };
    side(bids, C.up);
    side(asks, C.down);
    if (isNum(f.mid)) {
      ctx.strokeStyle = C.ink; ctx.setLineDash([3, 3]);
      ctx.beginPath(); ctx.moveTo(Math.round(sx.px(f.mid)) + 0.5, p.y); ctx.lineTo(Math.round(sx.px(f.mid)) + 0.5, p.y + p.h); ctx.stroke();
      ctx.setLineDash([]);
    }
    drawFrame(ctx, p);
    const m = this.mouse;
    if (m && m.x >= p.x && m.x <= p.x + p.w) {
      const price = sx.inv(m.x);
      const levels = price < (f.mid ?? price) ? bids : asks;
      if (levels.length) {
        const lv = levels.reduce((a, b) => (Math.abs(b[0] - price) < Math.abs(a[0] - price) ? b : a));
        this.showTip(m.x, m.y, `${fixed(lv[0], dec)}`, [{ l: 'Cumulative', v: fmtNum(lv[1]) }]);
        return;
      }
    }
    this.hideTip();
  }
}

// ======================================================================================
// Surface3D: WebGL order-book surface (x=time, z=price, y=resting size)
// ======================================================================================
const M4 = {
  persp(fovy, aspect, n, f) {
    const t = 1 / Math.tan(fovy / 2);
    return [t / aspect, 0, 0, 0, 0, t, 0, 0, 0, 0, (f + n) / (n - f), -1, 0, 0, (2 * f * n) / (n - f), 0];
  },
  lookAt(e, c, up) {
    const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
    const norm = (a) => { const l = Math.hypot(...a) || 1; return [a[0] / l, a[1] / l, a[2] / l]; };
    const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
    const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    const z = norm(sub(e, c)), x = norm(cross(up, z)), y = cross(z, x);
    return [x[0], y[0], z[0], 0, x[1], y[1], z[1], 0, x[2], y[2], z[2], 0, -dot(x, e), -dot(y, e), -dot(z, e), 1];
  },
  mul(a, b) {
    const o = new Array(16).fill(0);
    for (let c = 0; c < 4; c++) for (let r = 0; r < 4; r++) for (let k = 0; k < 4; k++) o[c * 4 + r] += a[k * 4 + r] * b[c * 4 + k];
    return o;
  },
};

const VS = `attribute vec3 aPos; attribute vec3 aNor; attribute vec3 aCol;
uniform mat4 uMVP; uniform float uHmax;
varying vec3 vCol; varying vec3 vNor; varying float vH; varying float vX;
void main(){ vCol=aCol; vNor=aNor; vH=aPos.y/uHmax; vX=aPos.x; gl_Position=uMVP*vec4(aPos,1.0); }`;
const FS = `precision mediump float;
varying vec3 vCol; varying vec3 vNor; varying float vH; varying float vX;
uniform vec3 uLight; uniform float uCursor; uniform float uCurW; uniform vec3 uCurCol;
void main(){
  vec3 n=normalize(vNor); float d=max(dot(n,normalize(uLight)),0.0);
  vec3 col=vCol*(0.62+0.5*d);
  float cd=(vX-uCursor)/uCurW; col=mix(col,uCurCol,0.4*exp(-cd*cd));
  gl_FragColor=vec4(col,1.0);
}`;
const WX = 2.0, WZ = 1.4, HMAX = 0.75;

class Surface3D {
  constructor(host) {
    this.host = host;
    host.classList.add('chart');
    this.cv = chartCanvas(host, 'gl');
    this.ov = el('canvas', { 'aria-hidden': 'true' });
    this.ov.style.pointerEvents = 'none';
    host.append(this.cv, this.ov);
    this.ctx = this.ov.getContext('2d');
    this.gl = this.cv.getContext('webgl', { antialias: true, alpha: false });
    this.grid = null; this.mesh = null; this.cursorT = null;
    this.yaw = -0.62; this.pitch = 0.5; this.dist = 3.3; this.auto = false;
    this.w = 0; this.h = 0; this.dpr = 1; this._raf = 0; this._last = 0;
    if (!this.gl) {
      host.append(el('div', { class: 'nogl', text: 'WebGL is not available in this browser; the 3D surface is disabled.' }));
      return;
    }
    this.initGL();
    new ResizeObserver(() => this.resize()).observe(host);
    let drag = null;
    this.cv.addEventListener('pointerdown', (e) => { this.cv.setPointerCapture(e.pointerId); drag = { x: e.clientX, y: e.clientY }; });
    this.cv.addEventListener('pointermove', (e) => {
      if (!drag) return;
      this.yaw -= (e.clientX - drag.x) * 0.008;
      this.pitch = clamp(this.pitch + (e.clientY - drag.y) * 0.006, 0.08, 1.45);
      drag = { x: e.clientX, y: e.clientY };
      this.invalidate();
    });
    this.cv.addEventListener('pointerup', () => { drag = null; });
    this.cv.addEventListener('wheel', (e) => {
      e.preventDefault();
      this.dist = clamp(this.dist * Math.exp(clamp(e.deltaY, -240, 240) * 0.0012), 1.6, 8);
      this.invalidate();
    }, { passive: false });
    this.cv.addEventListener('dblclick', () => this.resetView());
    this.resize();
  }
  resetView() { this.yaw = -0.62; this.pitch = 0.5; this.dist = 3.3; this.invalidate(); }
  setAuto(on) { this.auto = on; this._last = 0; this.invalidate(); }
  initGL() {
    const gl = this.gl;
    const sh = (type, src) => {
      const s = gl.createShader(type);
      gl.shaderSource(s, src); gl.compileShader(s);
      if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
      return s;
    };
    const prog = gl.createProgram();
    gl.attachShader(prog, sh(gl.VERTEX_SHADER, VS));
    gl.attachShader(prog, sh(gl.FRAGMENT_SHADER, FS));
    gl.linkProgram(prog);
    if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(prog));
    this.prog = prog;
    this.loc = {
      aPos: gl.getAttribLocation(prog, 'aPos'), aNor: gl.getAttribLocation(prog, 'aNor'), aCol: gl.getAttribLocation(prog, 'aCol'),
      uMVP: gl.getUniformLocation(prog, 'uMVP'), uHmax: gl.getUniformLocation(prog, 'uHmax'),
      uLight: gl.getUniformLocation(prog, 'uLight'), uCursor: gl.getUniformLocation(prog, 'uCursor'),
      uCurW: gl.getUniformLocation(prog, 'uCurW'), uCurCol: gl.getUniformLocation(prog, 'uCurCol'),
    };
    this.vbo = gl.createBuffer();
    this.ibo = gl.createBuffer();
  }
  resize() {
    const w = this.host.clientWidth, h = this.host.clientHeight;
    if (!w || !h) return;
    this.dpr = Math.min(window.devicePixelRatio || 1, 2);
    this.w = w; this.h = h;
    for (const c of [this.cv, this.ov]) { c.width = Math.round(w * this.dpr); c.height = Math.round(h * this.dpr); }
    this.invalidate();
  }
  invalidate() {
    if (this._raf || !this.gl) return;
    this._raf = requestAnimationFrame((now) => {
      this._raf = 0;
      if (this.auto) {
        if (this._last) this.yaw += ((now - this._last) / 1000) * 0.28;
        this._last = now;
      }
      this.render();
      if (this.auto) this.invalidate();
    });
  }
  setGrid(g) {
    this.grid = g;
    if (!this.gl) return;
    this.mesh = g && g.nCols > 1 && g.nRows > 1 ? this.upload(g) : null;
    this.invalidate();
  }
  setCursor(t) { this.cursorT = t; this.invalidate(); }
  /** Heights are sqrt-compressed against the p99 size so a few huge orders do not flatten the book. */
  height(s, cap) { return Math.sqrt(Math.min(1, s / cap)) * HMAX; }
  upload(g) {
    const { nCols, nRows } = g;
    const S = hexF(C.surface), E = hexF(C.sunken), Up = hexF(C.up), Dn = hexF(C.down), T = hexF(C.text);
    const mix3 = (a, b, t) => a.map((v, k) => v + (b[k] - v) * t);
    const H = new Float32Array(nCols * nRows);
    const side = new Int8Array(nCols * nRows);
    for (let i = 0; i < H.length; i++) {
      const b = g.bid[i], a = g.ask[i];
      H[i] = this.height(Math.max(a, b), g.cap);
      side[i] = b > a ? 1 : a > b ? -1 : 0;
    }
    const dx = WX / (nCols - 1), dz = WZ / (nRows - 1);
    const verts = new Float32Array(nCols * nRows * 9);
    const at = (r, c) => H[clamp(r, 0, nRows - 1) * nCols + clamp(c, 0, nCols - 1)];
    for (let r = 0; r < nRows; r++) {
      for (let c = 0; c < nCols; c++) {
        const i = r * nCols + c, o = i * 9, h = H[i], u = h / HMAX;
        const nx = -(at(r, c + 1) - at(r, c - 1)) / (2 * dx), nz = -(at(r + 1, c) - at(r - 1, c)) / (2 * dz);
        const nl = Math.hypot(nx, 1, nz);
        let rgb;
        if (side[i] === 1) rgb = mix3(mix3(S, Up, 0.35), mix3(Up, T, 0.3), u);
        else if (side[i] === -1) rgb = mix3(mix3(S, Dn, 0.35), mix3(Dn, T, 0.3), u);
        else rgb = E;
        verts.set([c * dx - WX / 2, h, r * dz - WZ / 2, nx / nl, 1 / nl, nz / nl, ...rgb], o);
      }
    }
    const idx = new Uint16Array((nCols - 1) * (nRows - 1) * 6);
    let k = 0;
    for (let r = 0; r < nRows - 1; r++) {
      for (let c = 0; c < nCols - 1; c++) {
        const a = r * nCols + c, b = a + 1, d = a + nCols, e = d + 1;
        idx.set([a, d, b, b, d, e], k);
        k += 6;
      }
    }
    const gl = this.gl;
    gl.bindBuffer(gl.ARRAY_BUFFER, this.vbo);
    gl.bufferData(gl.ARRAY_BUFFER, verts, gl.DYNAMIC_DRAW);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.ibo);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, idx, gl.DYNAMIC_DRAW);
    return { count: idx.length };
  }
  matrix() {
    const cp = Math.cos(this.pitch);
    const target = [0, 0.22, 0];
    const eye = [target[0] + this.dist * cp * Math.sin(this.yaw), target[1] + this.dist * Math.sin(this.pitch), target[2] + this.dist * cp * Math.cos(this.yaw)];
    const view = M4.lookAt(eye, target, [0, 1, 0]);
    return M4.mul(M4.persp(0.8, this.w / this.h, 0.1, 60), view);
  }
  xOf(c, g) { return (c / (g.nCols - 1) - 0.5) * WX; }
  zOf(price, g) { return ((price - g.pmin) / g.dp / (g.nRows - 1) - 0.5) * WZ; }
  render() {
    const gl = this.gl;
    if (!this.w) return;
    gl.viewport(0, 0, this.cv.width, this.cv.height);
    const sc = hexF(C.surface);
    gl.clearColor(sc[0], sc[1], sc[2], 1);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    const ctx = this.ctx;
    ctx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);
    ctx.clearRect(0, 0, this.w, this.h);
    if (!this.mesh) {
      ctx.fillStyle = C.axis; ctx.font = font(12); ctx.textAlign = 'center';
      ctx.fillText('waiting for order book data\u2026', this.w / 2, this.h / 2);
      return;
    }
    const g = this.grid, mvp = this.matrix();
    gl.enable(gl.DEPTH_TEST);
    gl.useProgram(this.prog);
    gl.uniformMatrix4fv(this.loc.uMVP, false, new Float32Array(mvp));
    gl.uniform1f(this.loc.uHmax, HMAX);
    gl.uniform3f(this.loc.uLight, -0.45, 0.8, 0.35);
    const cx = this.cursorT != null ? this.xOf(colFloat(g, this.cursorT), g) : -99;
    gl.uniform1f(this.loc.uCursor, cx);
    gl.uniform1f(this.loc.uCurW, (WX / g.nCols) * 2.5);
    gl.uniform3f(this.loc.uCurCol, ...hexF(C.accent));
    gl.bindBuffer(gl.ARRAY_BUFFER, this.vbo);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.ibo);
    for (const [name, off] of [['aPos', 0], ['aNor', 12], ['aCol', 24]]) {
      gl.enableVertexAttribArray(this.loc[name]);
      gl.vertexAttribPointer(this.loc[name], 3, gl.FLOAT, false, 36, off);
    }
    gl.drawElements(gl.TRIANGLES, this.mesh.count, gl.UNSIGNED_SHORT, 0);
    this.drawOverlay(mvp, g);
  }
  project(m, x, y, z) {
    const cw = m[0] * x + m[4] * y + m[8] * z + m[12], ch = m[1] * x + m[5] * y + m[9] * z + m[13];
    const w = m[3] * x + m[7] * y + m[11] * z + m[15];
    if (w <= 1e-6) return null;
    return [(cw / w * 0.5 + 0.5) * this.w, (1 - (ch / w * 0.5 + 0.5)) * this.h];
  }
  /** 2D overlay: floor grid, axes + labels, mid-price polyline and the scrub cursor. */
  drawOverlay(mvp, g) {
    const ctx = this.ctx;
    const P = (x, y, z) => this.project(mvp, x, y, z);
    const line = (pts, color, width = 1, dash = []) => {
      ctx.strokeStyle = color; ctx.lineWidth = width; ctx.setLineDash(dash);
      ctx.beginPath();
      let pen = false;
      for (const q of pts) { if (!q) { pen = false; continue; } if (pen) ctx.lineTo(q[0], q[1]); else { ctx.moveTo(q[0], q[1]); pen = true; } }
      ctx.stroke(); ctx.setLineDash([]);
    };
    const hw = WX / 2, hz = WZ / 2;
    const pLo = g.pmin - g.dp / 2, pHi = g.pmin + (g.nRows - 0.5) * g.dp;
    const pt = linearTicks(pLo, pHi, 6), dec = clamp(decimalsOf(pt.step), 0, 8);
    const tt = timeTicks(g.t[0], g.tEnd, 5);
    // floor grid
    for (const p of pt.ticks) { const z = this.zOf(p, g); line([P(-hw, 0, z), P(hw, 0, z)], alpha(C.axis, 0.2)); }
    const tx = tt.ticks.map((t) => [t, this.xOf(colFloat(g, t), g)]);
    for (const [, x] of tx) line([P(x, 0, -hz), P(x, 0, hz)], alpha(C.axis, 0.2));
    line([P(-hw, 0, -hz), P(hw, 0, -hz), P(hw, 0, hz), P(-hw, 0, hz), P(-hw, 0, -hz)], alpha(C.axis, 0.5));
    // axis side selection: price labels on the screen-right edge, time labels on the near edge
    const right = (P(hw, 0, 0) || [0])[0] >= (P(-hw, 0, 0) || [0])[0] ? 1 : -1;
    const near = (P(0, 0, hz) || [0, 0])[1] >= (P(0, 0, -hz) || [0, 0])[1] ? 1 : -1;
    ctx.font = font(11); ctx.fillStyle = C.axis; ctx.textBaseline = 'middle';
    for (const p of pt.ticks) {
      const q = P(right * (hw + 0.06), 0, this.zOf(p, g));
      if (q) { ctx.textAlign = right > 0 ? 'left' : 'right'; ctx.fillText(fixed(p, dec), q[0], q[1]); }
    }
    ctx.textAlign = 'center';
    for (const [i, [t, x]] of tx.entries()) {
      const q = P(x, 0, near * (hz + 0.07));
      if (q) ctx.fillText(fmtTick(t, tt.kind, i === 0), q[0], q[1]);
    }
    const qp = P(right * (hw + 0.06), 0, -near * hz), qt = P(0, 0, near * (hz + 0.2));
    ctx.fillStyle = C.text2;
    if (qp) { ctx.textAlign = right > 0 ? 'left' : 'right'; ctx.fillText('Price', qp[0], qp[1] - 14); }
    if (qt) { ctx.textAlign = 'center'; ctx.fillText('Time', qt[0], qt[1]); }
    // size axis (vertical) on the far-left corner
    const ax = -right * hw, az = -near * hz;
    line([P(ax, 0, az), P(ax, HMAX, az)], alpha(C.axis, 0.7));
    ctx.fillStyle = C.axis; ctx.textAlign = right > 0 ? 'right' : 'left';
    for (const s of linearTicks(0, g.cap, 3).ticks) {
      const h = this.height(s, g.cap);
      const a = P(ax, h, az), b = P(ax - right * 0.03, h, az);
      if (a && b) { line([a, b], alpha(C.axis, 0.7)); ctx.fillText(fmtNum(s), b[0] - right * 4, b[1]); }
    }
    const qs = P(ax, HMAX + 0.08, az);
    if (qs) { ctx.fillStyle = C.text2; ctx.textAlign = 'center'; ctx.fillText('Size', qs[0], qs[1]); }
    // mid-price path along the floor
    const mid = [];
    for (let c = 0; c < g.nCols; c++) mid.push(Number.isFinite(g.mid[c]) ? P(this.xOf(c, g), 0.004, this.zOf(g.mid[c], g)) : null);
    line(mid, C.ink, 1.6);
    if (this.cursorT != null) {
      const x = this.xOf(colFloat(g, this.cursorT), g);
      line([P(x, 0.002, -hz), P(x, 0.002, hz)], C.accent, 1);
    }
  }
}

/**
 * SweepSurface: the same WebGL surface for a parameter-sweep matrix (x = first parameter,
 * z = second, height = metric). Reuses the shaders, camera and controls of Surface3D.
 */
class SweepSurface extends Surface3D {
  /** g: {nCols, nRows, matrix[row][col], xs[], ys[], xParam, yParam, metric, best} */
  constructor(host) { super(host); this.dist = 2.7; }
  resetView() { super.resetView(); this.dist = 2.7; }
  static prepare(w) {
    const matrix = w.matrix.map((r) => r.map(num));
    const flat = matrix.flat().filter(Number.isFinite);
    const vmin = flat.length ? Math.min(...flat) : 0, vmax = flat.length ? Math.max(...flat) : 1;
    let best = null;
    matrix.forEach((r, i) => r.forEach((v, j) => { if (Number.isFinite(v) && (!best || v > matrix[best[0]][best[1]])) best = [i, j]; }));
    return { nCols: w.x_values.length, nRows: w.y_values.length, matrix, vmin, vmax, xs: w.x_values.map(String), ys: w.y_values.map(String), xParam: w.x_param, yParam: w.y_param, metric: w.metric, best };
  }
  hOf(v, g) { return Number.isFinite(v) ? 0.02 + ((v - g.vmin) / (g.vmax - g.vmin || 1)) * (HMAX - 0.02) : 0; }
  upload(g) {
    const { nCols, nRows } = g;
    const H = new Float32Array(nCols * nRows);
    for (let r = 0; r < nRows; r++) for (let c = 0; c < nCols; c++) H[r * nCols + c] = this.hOf(g.matrix[r][c], g);
    const dx = WX / (nCols - 1), dz = WZ / (nRows - 1);
    const at = (r, c) => H[clamp(r, 0, nRows - 1) * nCols + clamp(c, 0, nCols - 1)];
    const verts = new Float32Array(nCols * nRows * 9);
    const lerp3 = (a, b, t) => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t];
    const S = hexF(C.surface), A = hexF(C.c1), E = hexF(C.sunken), T = hexF(C.text);
    for (let r = 0; r < nRows; r++) {
      for (let c = 0; c < nCols; c++) {
        const i = r * nCols + c, h = H[i], u = h / HMAX;
        const nx = -(at(r, c + 1) - at(r, c - 1)) / (2 * dx), nz = -(at(r + 1, c) - at(r - 1, c)) / (2 * dz);
        const nl = Math.hypot(nx, 1, nz);
        const rgb = Number.isFinite(g.matrix[r][c])
          ? lerp3(lerp3(S, A, 0.3), lerp3(A, T, 0.3), u)
          : E;
        verts.set([c * dx - WX / 2, h, r * dz - WZ / 2, nx / nl, 1 / nl, nz / nl, ...rgb], i * 9);
      }
    }
    const idx = new Uint16Array((nCols - 1) * (nRows - 1) * 6);
    let k = 0;
    for (let r = 0; r < nRows - 1; r++) {
      for (let c = 0; c < nCols - 1; c++) {
        const a = r * nCols + c, b = a + 1, d = a + nCols, e = d + 1;
        idx.set([a, d, b, b, d, e], k);
        k += 6;
      }
    }
    const gl = this.gl;
    gl.bindBuffer(gl.ARRAY_BUFFER, this.vbo);
    gl.bufferData(gl.ARRAY_BUFFER, verts, gl.DYNAMIC_DRAW);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, this.ibo);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, idx, gl.DYNAMIC_DRAW);
    return { count: idx.length };
  }
  drawOverlay(mvp, g) {
    const ctx = this.ctx;
    const P = (x, y, z) => this.project(mvp, x, y, z);
    const line = (pts, color, width = 1) => {
      ctx.strokeStyle = color; ctx.lineWidth = width;
      ctx.beginPath();
      let pen = false;
      for (const q of pts) { if (!q) { pen = false; continue; } if (pen) ctx.lineTo(q[0], q[1]); else { ctx.moveTo(q[0], q[1]); pen = true; } }
      ctx.stroke();
    };
    const hw = WX / 2, hz = WZ / 2;
    const xAt = (c) => (c / (g.nCols - 1) - 0.5) * WX, zAt = (r) => (r / (g.nRows - 1) - 0.5) * WZ;
    for (let c = 0; c < g.nCols; c++) line([P(xAt(c), 0, -hz), P(xAt(c), 0, hz)], alpha(C.axis, 0.2));
    for (let r = 0; r < g.nRows; r++) line([P(-hw, 0, zAt(r)), P(hw, 0, zAt(r))], alpha(C.axis, 0.2));
    line([P(-hw, 0, -hz), P(hw, 0, -hz), P(hw, 0, hz), P(-hw, 0, hz), P(-hw, 0, -hz)], alpha(C.axis, 0.5));
    const right = (P(hw, 0, 0) || [0])[0] >= (P(-hw, 0, 0) || [0])[0] ? 1 : -1;
    const near = (P(0, 0, hz) || [0, 0])[1] >= (P(0, 0, -hz) || [0, 0])[1] ? 1 : -1;
    ctx.font = font(11); ctx.fillStyle = C.axis; ctx.textBaseline = 'middle';
    const cs = Math.max(1, Math.ceil(g.nCols / 8)), rs = Math.max(1, Math.ceil(g.nRows / 8));
    ctx.textAlign = 'center';
    for (let c = 0; c < g.nCols; c += cs) { const q = P(xAt(c), 0, near * (hz + 0.07)); if (q) ctx.fillText(g.xs[c], q[0], q[1]); }
    ctx.textAlign = right > 0 ? 'left' : 'right';
    for (let r = 0; r < g.nRows; r += rs) { const q = P(right * (hw + 0.06), 0, zAt(r)); if (q) ctx.fillText(g.ys[r], q[0], q[1]); }
    ctx.fillStyle = C.text2;
    const qx = P(0, 0, near * (hz + 0.2)), qy = P(right * (hw + 0.3), 0, 0);
    if (qx) { ctx.textAlign = 'center'; ctx.fillText(g.xParam, qx[0], qx[1]); }
    if (qy) { ctx.textAlign = 'center'; ctx.fillText(g.yParam, qy[0] + right * 22, qy[1]); }
    const ax = -right * hw, az = -near * hz;
    line([P(ax, 0, az), P(ax, HMAX, az)], alpha(C.axis, 0.7));
    ctx.fillStyle = C.axis; ctx.textAlign = right > 0 ? 'right' : 'left';
    for (const v of linearTicks(g.vmin, g.vmax, 3).ticks) {
      if (v < g.vmin || v > g.vmax) continue;
      const h = this.hOf(v, g), a = P(ax, h, az), b = P(ax - right * 0.03, h, az);
      if (a && b) { line([a, b], alpha(C.axis, 0.7)); ctx.fillText(fmtNum(v), b[0] - right * 4, b[1]); }
    }
    const ql = P(ax, HMAX + 0.08, az);
    if (ql) { ctx.fillStyle = C.text2; ctx.textAlign = 'center'; ctx.fillText(g.metric, ql[0], ql[1]); }
    if (g.best) {
      const [r, c] = g.best, h = this.hOf(g.matrix[r][c], g);
      const top = P(xAt(c), h, zAt(r)), base = P(xAt(c), 0, zAt(r));
      line([base, top], alpha(C.ink, 0.7));
      if (top) {
        ctx.fillStyle = C.ink; ctx.beginPath(); ctx.arc(top[0], top[1], 3.5, 0, Math.PI * 2); ctx.fill();
        ctx.textAlign = 'center'; ctx.fillText(`best ${fmtNum(g.matrix[r][c], 3)}`, top[0], top[1] - 11);
      }
    }
  }
}

// ======================================================================================
// panels, KPIs, header
// ======================================================================================
let panelCount = 0;
/** A panel whose content is longer than its row (a fact card) scrolls. While it does it is a group in
 *  the tab order named by the panel title, so the keyboard can scroll it (WCAG 2.1.1). */
function markScroller(host, titleId) {
  const cs = getComputedStyle(host);
  const scrolls = (/auto|scroll/.test(cs.overflowY) && host.scrollHeight > host.clientHeight + 1) || (/auto|scroll/.test(cs.overflowX) && host.scrollWidth > host.clientWidth + 1);
  if (scrolls) { host.tabIndex = 0; host.setAttribute('role', 'group'); host.setAttribute('aria-labelledby', titleId); }
  else { host.removeAttribute('tabindex'); host.removeAttribute('role'); host.removeAttribute('aria-labelledby'); }
}
function panel(title, span, height, extra) {
  const hint = extra && extra.hint ? el('span', { class: 'hint', text: extra.hint }) : null;
  const id = `vq-panel-${++panelCount}`;
  const header = el('header', null, el('h2', { id, class: 'vq-ptitle', text: title }), el('span', { class: 'grow' }), hint, ...((extra && extra.actions) || []));
  const body = el('div', { class: 'body ' + (height || '') });
  const root = el('section', { class: `vq-panel ${span}` }, header, body);
  const host = el('div');
  host.style.cssText = 'width:100%;height:100%';
  body.append(host);
  new ResizeObserver(() => markScroller(host, id)).observe(host);
  return { root, body, host, header };
}

const POSITIVE_GOOD = /return|sharpe|sortino|calmar|alpha|pnl|cagr|profit|win|information/i;
const toneOf = (v, key = '') => (!isNum(v) ? '' : v < 0 ? 'neg' : v > 0 && POSITIVE_GOOD.test(key) ? 'pos' : '');
const signedMetric = (v, format) => (isNum(v) && v > 0 && ['pct', 'ratio', 'num', 'bps', 'money'].includes(format) ? '+' : '') + fmtMetric(v, format);

/** Rows [label, value, tone?, key?] as a two-column definition list on hairline rules. */
function dlList(rows, refs) {
  return el('dl', { class: 'vq-dl' }, ...rows.map(([label, value, tone, key]) => {
    const dd = el('dd', { class: tone || '', text: minus(value) });
    if (key && refs) refs[key] = dd;
    return el('div', null, el('dt', { text: label }), dd);
  }));
}
function dlBox(host, rows) { host.append(dlList(rows)); }

/** At most four headline figures, each with context underneath, over a definition list of the rest. */
function kpiBlock(heads, rest = []) {
  const refs = {};
  const root = el('section', { class: 'vq-kpis', 'aria-label': 'Key figures' });
  if (heads.length) {
    root.append(el('div', { class: 'vq-heads' }, ...heads.slice(0, 4).map((h) => {
      const v = el('div', { class: 'v' + (h.tone ? ' ' + h.tone : ''), text: minus(h.value) });
      if (h.key) refs[h.key] = v;
      return el('div', { class: 'vq-kpi' }, el('div', { class: 'l', text: h.label }), v, h.ctx ? el('div', { class: 'c', text: minus(h.ctx) }) : null);
    })));
  }
  if (rest.length) {
    const list = dlList(rest, refs);
    root.append(heads.length && rest.length > 4
      ? el('details', null, el('summary', { text: 'More metrics' }), list)
      : list);
  }
  root.refs = refs;
  return root;
}
/** heads: [{key, ctx(m, byKey), signed, tone, also, label}] or [{custom: {label, value, ctx, tone}}]; unused metrics go to the list. */
function kpiFromMetrics(metrics, heads, extra = []) {
  const by = Object.fromEntries(metrics.map((m) => [m.key, m]));
  const used = new Set();
  const shown = [];
  for (const h of heads) {
    if (h.custom) { shown.push(h.custom); continue; }
    const m = by[h.key];
    if (!m) continue;
    if (shown.length === 4) break;
    used.add(h.key);
    (h.also || []).forEach((k) => used.add(k));
    const tone = typeof h.tone === 'function' ? h.tone(m) : h.signed ? toneOf(m.value, 'return') : '';
    shown.push({ label: h.label || m.label, value: h.signed ? signedMetric(m.value, m.format) : fmtMetric(m.value, m.format), tone, ctx: h.ctx ? h.ctx(m, by) : '' });
  }
  const rest = metrics.filter((m) => !used.has(m.key)).map((m) => [m.label, fmtMetric(m.value, m.format), '']);
  return kpiBlock(shown, [...extra, ...rest]);
}

function toggleButton(label, onChange, initial = false) {
  const b = el('button', { text: label });
  let on = initial;
  const sync = () => { b.classList.toggle('on', on); b.setAttribute('aria-pressed', String(on)); };
  b.addEventListener('click', () => { on = !on; sync(); onChange(on); });
  sync();
  return b;
}

function fillsTable(host, fills, onPick) {
  const cols = [
    { k: 't', l: 'Time (UTC)', f: (v) => fmtDateTime(v) }, { k: 'symbol', l: 'Symbol', f: (v) => v },
    { k: 'side', l: 'Side', f: cap, cls: (r) => r.side }, { k: 'qty', l: 'Quantity', f: (v) => fmtNum(v) },
    { k: 'price', l: 'Price', f: (v) => fmtNum(v, 4) }, { k: 'notional', l: 'Notional', f: (v) => fmtNum(v, 2) },
    { k: 'fee', l: 'Fee', f: (v) => fmtNum(v, 4) },
  ];
  return new DataTable(host, cols, fills.map((f) => ({ ...f, notional: f.qty * f.price })), { sortKey: 't', onPick });
}

function fmtStamp(s) {
  const ms = Date.parse(s);
  return 'generated ' + (Number.isNaN(ms) ? s : fmtDateTime(ms) + ' UTC');
}
/**
 * The data source of `data_provenance` as a provenance item ("synthetic data, seed 11", "csv:bars.csv"),
 * and the bare label older subtitles carry for it, which the item replaces. Mirrors vietquant/viz/provenance.py.
 * A payload without the field (an older export) gets nothing: a seed is never assumed.
 */
function dataItem(p) {
  if (!p || typeof p !== 'object' || typeof p.source !== 'string') return null;
  const seeded = Number.isInteger(p.seed);
  const named = typeof p.name === 'string' && p.name !== '';
  const legacy = p.source === 'synthetic' ? 'synthetic' : p.source === 'plugin' ? (named ? `source:${p.name}` : null)
    : p.source === 'sql' ? (named ? `sql:${p.name}` : 'sql') : named ? `${p.source}:${p.name}` : null;
  const label = p.source === 'synthetic' ? (seeded ? `synthetic data, seed ${p.seed}` : 'synthetic data') : legacy || p.source;
  return { label, legacy };
}
/** Title, then the run statement (one plain sentence), then provenance items, per docs/design.md. */
function header(payload, { statement, right } = {}) {
  let items = payload.subtitle ? String(payload.subtitle).split(/\s+\u00b7\s+/).filter(Boolean) : [];
  const data = dataItem(payload.data_provenance);
  if (data) {
    items = items.map((s) => (s === data.legacy ? data.label : s));
    if (!items.includes(data.label)) items.push(data.label);
  }
  if (payload.generated_at) items.push(fmtStamp(payload.generated_at));
  return el('header', { class: 'vq-head' },
    el('div', { class: 'vq-head-row' }, el('h1', { class: 'vq-title', translate: 'no', text: payload.title || 'VietQuant Lab' }), right || null),
    statement ? el('p', { class: 'vq-statement' }, ...statement.map((part) => (typeof part === 'string' ? minus(part) : part))) : null,
    items.length ? el('ul', { class: 'vq-prov' }, ...items.map((t) => el('li', { text: t }))) : null);
}
function warningsBanner(warnings) {
  return warnings && warnings.length
    ? el('div', { class: 'vq-warn', role: 'note' }, el('strong', { text: 'Note' }), el('div', { class: 'items' }, ...warnings.map((w) => el('p', { text: minus(w) }))))
    : null;
}
/**
 * The notes as a full-width grid row under the first `rows` rows of panels, so the run statement and the main
 * chart share the first screen (docs/design.md, Audit). They stay first in the document: a screen reader meets
 * them before the charts. A section heading that opens the grid takes a row of its own: the notes go under its
 * panels, not between the heading and them. Builders add the notes before their panels, so that is decided once
 * the builder has returned.
 */
function notesRow(grid, warnings, rows = 1) {
  const notes = warningsBanner(warnings);
  if (!notes) return;
  notes.style.gridRow = String(rows + 1);
  grid.prepend(notes);
  queueMicrotask(() => {
    const first = notes.nextElementSibling;
    if (first && first.classList.contains('vq-sec')) notes.style.gridRow = String(rows + 2);
  });
}

// ======================================================================================
// backtest app
// ======================================================================================
const arr = (a) => (a ? a.map(num) : null);
const MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];
const hasData = (a) => !!a && a.some(Number.isFinite);

function seriesPanel(title, span, height, layers, opts, hint) {
  const p = panel(title, span, height, { hint });
  const chart = new TimeChart(p.host, opts);
  chart.setLayers(layers);
  return { p, chart };
}

function histogram(returns) {
  const n = returns.length;
  const mean = returns.reduce((a, b) => a + b, 0) / n;
  const sd = Math.sqrt(returns.reduce((a, b) => a + (b - mean) ** 2, 0) / Math.max(1, n - 1));
  const lo = Math.min(...returns), hi = Math.max(...returns);
  const bins = clamp(Math.ceil(Math.log2(n) + 1) * 2, 12, 60);
  const w = (hi - lo) / bins || 1e-9;
  const counts = new Array(bins).fill(0);
  for (const r of returns) counts[Math.min(bins - 1, Math.floor((r - lo) / w))]++;
  const bars = counts.map((y, i) => ({
    x0: lo + i * w, x1: lo + (i + 1) * w, y, color: lo + (i + 0.5) * w >= 0 ? C.up : C.down,
    label: `${fmtPct(lo + i * w)} \u2026 ${fmtPct(lo + (i + 1) * w)}`,
  }));
  const curve = [];
  if (sd > 0) {
    for (let i = 0; i <= 80; i++) {
      const x = lo + ((hi - lo) * i) / 80;
      curve.push([x, ((n * w) / (sd * Math.sqrt(2 * Math.PI))) * Math.exp(-0.5 * ((x - mean) / sd) ** 2)]);
    }
  }
  const m3 = returns.reduce((a, b) => a + (b - mean) ** 3, 0) / n;
  return { bars, curve, mean, sd, skew: sd > 0 ? m3 / (sd ** 3 * ((n - 1) / n) ** 1.5) : 0 };
}

function monthlyMatrix(monthly) {
  const years = [...new Set(monthly.map((m) => m.year))].sort((a, b) => a - b);
  const grid = years.map(() => new Array(13).fill(NaN));
  const comp = years.map(() => 1);
  const seen = years.map(() => false);
  for (const m of monthly) {
    const r = years.indexOf(m.year);
    if (!isNum(m.value)) continue;
    grid[r][m.month - 1] = m.value;
    comp[r] *= 1 + m.value;
    seen[r] = true;
  }
  years.forEach((_, r) => { if (seen[r]) grid[r][12] = comp[r] - 1; });
  return { years: years.map(String), grid };
}

/** Equal-width histogram bars for any numeric sample. */
function binBars(values, bins, colorOf, labelOf) {
  let lo = Infinity, hi = -Infinity;
  for (const v of values) { if (v < lo) lo = v; if (v > hi) hi = v; }
  const w = (hi - lo) / bins || 1;
  const counts = new Array(bins).fill(0);
  for (const v of values) counts[Math.min(bins - 1, Math.floor((v - lo) / w))]++;
  return counts.map((y, i) => ({ x0: lo + i * w, x1: lo + (i + 1) * w, y, color: colorOf(lo + (i + 0.5) * w), label: labelOf(lo + i * w, lo + (i + 1) * w) }));
}
const fmtMoney = (v) => minus((v < 0 ? '-' : '') + (fmtSI(Math.abs(v)) || Math.abs(v).toLocaleString(numberLocale(), { maximumFractionDigits: 2 })));
const fmtDays = (v) => `${v < 10 ? fixed(v, 1) : Math.round(v)}d`;

function buildBacktest(root, d) {
  const s = d.series;
  const t = s.t;
  const bench = s.benchmark ? s.benchmark.filter(isNum) : [];
  const br = bench.length > 1 && bench[0] > 0 ? bench[bench.length - 1] / bench[0] - 1 : NaN;
  const tr = mv(d, 'total_return');
  const nBars = t.length.toLocaleString(numberLocale());
  root.append(header(d, { statement: [isNum(tr) ? (tr < 0 ? 'Lost ' : 'Gained ') : 'Total return n/a', ...(isNum(tr) ? [b(fmtPct(Math.abs(tr)))] : []), ` over ${nBars} bars`,
    ...(isNum(br) ? [`; ${d.benchmark_method === 'equal_weight_no_costs' ? 'equal-weight buy-and-hold without costs' : 'the benchmark'} ${br < 0 ? 'lost' : 'gained'} `, b(fmtPct(Math.abs(br)))] : []), '.'] }));
  root.append(kpiFromMetrics(d.metrics, [
    { key: 'total_return', signed: true, ctx: () => (isNum(br) ? `vs benchmark ${signedPct(br)}` : `over ${nBars} bars`) },
    { key: 'cagr', signed: true, ctx: () => d.periods_per_year ? `annualised at ${d.periods_per_year} periods/year` : 'annualised' },
    { key: 'sharpe', ctx: (m, by) => (by.psr ? `probability > 0: ${fmtPct(by.psr.value, 0)}` : 'annualised'), also: ['psr'] },
    { key: 'max_drawdown', ctx: (m, by) => (by.max_drawdown_duration ? `${fmtMetric(by.max_drawdown_duration.value, 'int')} bars long` : 'peak to trough'), also: ['max_drawdown_duration'] },
  ]));
  const grid = el('div', { class: 'vq-grid' });
  root.append(grid);
  const sync = new Sync();
  const pctFmt = (v) => fmtPct(v, 1);
  const add = (p) => { grid.append(p.root); return p; };
  /** A time panel on the shared axis: zoom, pan and the crosshair follow every other one. */
  const timePanel = (title, span, height, layers, opts, hint) => {
    const r = seriesPanel(title, span, height, layers, Object.assign({ sync }, opts), hint);
    grid.append(r.p.root);
    return r;
  };

  // equity vs benchmark, with the underwater curve right under it on the same x axis
  const eq = [{ type: 'line', x: t, y: arr(s.equity), color: C.ink, label: 'Strategy', width: 1.6 }];
  if (hasData(s.benchmark)) eq.push({ type: 'line', x: t, y: arr(s.benchmark), color: C.bench, dash: [5, 4], label: 'Benchmark', width: 1.3 });
  const ep = timePanel('Equity', 's12', 'h-lg', eq, {}, 'portfolio value; scroll = zoom, drag = pan, double-click = reset');
  ep.p.header.append(toggleButton('Log scale', (on) => { ep.chart.opts.yLog = on; ep.chart.invalidate(); }));
  timePanel('Underwater', 's12', 'h-sm', [
    { type: 'area', x: t, y: arr(s.drawdown), color: C.down, base: 0, fill: alpha(C.down, 0.1), label: 'Drawdown', fmt: pctFmt },
  ], { yFmt: pctFmt }, 'share below the previous peak');
  notesRow(grid, d.warnings, 2); // under the equity curve and its drawdown
  if (d.drawdowns && d.drawdowns.length) {
    const p = add(panel('Worst drawdowns', 's6', 'h-md', { hint: 'click a row to zoom the equity curve' }));
    const rows = d.drawdowns.map((x, i) => ({ ...x, n: i + 1 }));
    new DataTable(p.host, [
      { k: 'n', l: '#', f: (v) => v },
      { k: 'depth', l: 'Depth', f: (v) => fmtPct(v, 2), cls: () => 'neg' },
      { k: 'start', l: 'Peak', f: fmtDate }, { k: 'trough', l: 'Trough', f: fmtDate },
      { k: 'recovery', l: 'Recovered', f: (v) => (v == null ? 'ongoing' : fmtDate(v)), align: 'r' },
      { k: 'length', l: 'Length', f: (v) => `${v.toLocaleString(numberLocale())} bars` },
    ], rows, {
      onPick: (r) => {
        const end = r.recovery == null ? t[t.length - 1] : r.recovery;
        const pad = Math.max(end - r.start, 1) * 0.08;
        ep.chart.setView(r.start - pad, end + pad);
      },
    });
  }
  if (hasData(s.rolling_sharpe)) {
    timePanel('Rolling Sharpe', 's6', 'h-md', [
      { type: 'hline', y: 0 },
      { type: 'line', x: t, y: arr(s.rolling_sharpe), color: C.c1, label: 'Sharpe', fmt: (v) => fixed(v, 2) },
    ]);
  }
  if (hasData(s.rolling_vol)) {
    timePanel('Rolling volatility', 's6', 'h-md', [
      { type: 'line', x: t, y: arr(s.rolling_vol), color: C.c4, label: 'Volatility (annualised)', fmt: pctFmt },
    ], { yFmt: pctFmt });
  }
  if (hasData(s.rolling_beta)) {
    timePanel('Rolling beta to benchmark', 's6', 'h-md', [
      { type: 'hline', y: 1 },
      { type: 'line', x: t, y: arr(s.rolling_beta), color: C.c4, label: 'Beta', fmt: (v) => fixed(v, 2) },
    ], { yFmt: (v) => fixed(v, 2) });
  }
  if (hasData(s.rolling_corr)) {
    timePanel('Rolling correlation to benchmark', 's6', 'h-md', [
      { type: 'hline', y: 0 },
      { type: 'line', x: t, y: arr(s.rolling_corr), color: C.c1, label: 'Correlation', fmt: (v) => fixed(v, 2) },
    ], { yFmt: (v) => fixed(v, 2) });
  }
  const exp = [];
  if (hasData(s.gross_exposure)) exp.push({ type: 'line', x: t, y: arr(s.gross_exposure), color: C.ink, label: 'Gross' });
  if (hasData(s.net_exposure)) exp.push({ type: 'line', x: t, y: arr(s.net_exposure), color: C.c1, label: 'Net' });
  if (exp.length) timePanel('Exposure', 's6', 'h-md', exp, {}, 'share of equity');
  const al = d.allocation || d.weights;
  if (al && al.t.length && al.symbols.length) {
    const series = al.symbols.map((sym, k) => ({ label: sym, color: sym === 'Other' ? C.bench : PALETTE[k % PALETTE.length], y: al.values.map((row) => num(row[k])) }));
    timePanel('Allocation', 's6', 'h-md', [{ type: 'stack', x: al.t, series }], { yFmt: pctFmt }, d.allocation ? 'largest positions + other' : null);
  }

  // annual + monthly returns, distribution, QQ
  const ar = d.annual_returns;
  if (ar && ar.years.length) {
    const both = !!ar.benchmark && ar.benchmark.some(isNum);
    const bars = [];
    ar.years.forEach((yr, i) => {
      const w = both ? 0.4 : 0.8;
      if (isNum(ar.strategy[i])) bars.push({ x0: i + 0.1, x1: i + 0.1 + w, y: ar.strategy[i], color: C.ink, label: String(yr), series: 'Strategy' });
      if (both && isNum(ar.benchmark[i])) bars.push({ x0: i + 0.5, x1: i + 0.9, y: ar.benchmark[i], color: C.bench, label: String(yr), series: 'Benchmark' });
    });
    const p = add(panel('Annual returns', 's6', 'h-md'));
    const bc = new BarChart(p.host, { xTicks: ar.years.map((yr, i) => [i + 0.5, String(yr)]), yFmt: (v) => fmtPct(v, 1), legend: both ? [[C.ink, 'Strategy'], [C.bench, 'Benchmark']] : null });
    bc.set(bars);
  }
  if (d.monthly_returns.length) {
    const mm = monthlyMatrix(d.monthly_returns);
    const p = add(panel('Monthly returns', 's6', 'h-md'));
    const hm = new MatrixChart(p.host, { fmt: (v) => fmtPct(v, 1), valueLabel: 'Return' });
    hm.set(mm.years, MONTHS.concat('Year'), mm.grid);
  }
  if (d.returns.length > 2) {
    const h = histogram(d.returns);
    const p = add(panel('Return distribution', 's6', 'h-md', { hint: `\u03bc ${fmtPct(h.mean, 3)}  \u03c3 ${fmtPct(h.sd, 3)}  skew ${fixed(h.skew, 2)}` }));
    const bc = new BarChart(p.host, { xFmt: (v) => fmtPct(v, 1), valueLabel: 'Count', yFmt: (v) => fmtNum(v, 0) });
    bc.set(h.bars, h.curve);
  }
  if (d.qq) {
    const p = add(panel('QQ plot vs normal', 's6', 'h-md', { hint: 'standardised returns; dashed = normal' }));
    const q = d.qq;
    const sc = new ScatterChart(p.host, {
      diag: true, xLabel: 'Normal quantile', yFmt: (v) => fixed(v, 1), xFmt: (v) => fixed(v, 1),
      tip: (i) => ({ h: 'Quantile', rows: [{ l: 'Normal', v: fixed(q.theoretical[i], 2) }, { l: 'Sample', v: fixed(q.sample[i], 2) }] }),
    });
    sc.set({ x: q.theoretical, y: q.sample, color: q.sample.map(() => C.c1) });
  }

  // candles + fills
  let pickFill = null;
  const symbols = Object.keys(d.prices);
  if (symbols.length) {
    const priceSync = new Sync();
    const counts = {};
    for (const f of d.fills) counts[f.symbol] = (counts[f.symbol] || 0) + 1;
    const first = symbols.slice().sort((a, b) => (counts[b] || 0) - (counts[a] || 0))[0];
    const select = el('select', { 'aria-label': 'symbol' }, ...symbols.map((sym) => el('option', { value: sym, text: sym })));
    const p = add(panel('Price and fills', 's12', 'h-xl', { actions: [select], hint: '\u25b2 buy \u25bc sell' }));
    const chart = new TimeChart(p.host, { sync: priceSync, freeY: true, yFmt: (v) => fmtNum(v, 2) });
    const show = (sym) => {
      const px = d.prices[sym];
      const fills = d.fills.filter((f) => f.symbol === sym);
      chart.yUser = null;
      priceSync.set({ view: null });
      chart.setLayers([
        { type: 'candles', x: px.t, o: px.o, h: px.h, l: px.l, c: px.c, label: sym },
        { type: 'volbars', x: px.t, v: px.v, dir: px.c.map((c, i) => c - px.o[i]) },
        { type: 'markers', x: fills.map((f) => f.t), y: fills.map((f) => f.price), side: fills.map((f) => f.side) },
      ]);
    };
    select.value = first;
    select.addEventListener('change', () => show(select.value));
    show(first);
    pickFill = (f) => {
      select.value = f.symbol; show(f.symbol);
      const px = d.prices[f.symbol].t;
      const span = Math.max(30 * DAY, (px[px.length - 1] - px[0]) / 12);
      chart.setView(f.t - span / 2, f.t + span / 2);
    };
  }

  // attribution + trade analysis
  if (d.contribution && d.contribution.symbols.length) {
    const c = d.contribution;
    const p = add(panel('P&L contribution by symbol', 's6', 'h-md', { hint: 'cash flow net of fees, open size marked to last close' }));
    const bc = new BarChart(p.host, { xLabels: c.symbols, yFmt: fmtMoney, valueLabel: 'P&L' });
    bc.set(c.pnl.map((y, i) => ({ x0: i + 0.1, x1: i + 0.9, y, label: c.symbols[i] })));
  }
  const tr2 = d.trades;
  if (tr2 && tr2.symbol.length) {
    const wins = tr2.pnl.filter((v) => v > 0).length;
    const p = add(panel('Trade analysis', 's6', 'h-md', { hint: `${tr2.symbol.length.toLocaleString(numberLocale())} round trips, ${wins} wins, ${tr2.symbol.length - wins} losses` }));
    const sc = new ScatterChart(p.host, {
      xLabel: 'Holding period (days)', yFmt: (v) => fmtPct(v, 1), xFmt: (v) => fmtDays(v),
      tip: (i) => ({ h: `${tr2.symbol[i]} \u00b7 ${tr2.direction[i]}`, rows: [
        { l: 'Entry', v: fmtDate(tr2.entry[i]) }, { l: 'Exit', v: fmtDate(tr2.exit[i]) },
        { l: 'Held', v: fmtDays(tr2.holding[i]) }, { l: 'Return', v: fmtPct(tr2.ret[i], 2) }, { l: 'P&L', v: fmtMoney(tr2.pnl[i]) }] }),
    });
    sc.set({ x: tr2.holding, y: tr2.ret, color: tr2.pnl.map((v) => (v >= 0 ? C.up : C.down)) });
    const hp = add(panel('Holding period', 's6', 'h-md', { hint: 'distribution of round-trip durations' }));
    const bins = clamp(Math.ceil(Math.sqrt(tr2.holding.length)), 6, 30);
    const bc = new BarChart(hp.host, { xFmt: fmtDays, valueLabel: 'Trades', yFmt: (v) => fmtNum(v, 0) });
    bc.set(binBars(tr2.holding, bins, () => C.c1, (a, b) => `${fmtDays(a)} \u2026 ${fmtDays(b)}`));
  }
  if (s.turnover && s.turnover.some((v) => v > 0)) {
    timePanel('Turnover', 's6', 'h-md', [
      { type: 'bars', x: t, y: arr(s.turnover), pos: C.c1, neg: C.c1, label: 'Traded / equity', fmt: pctFmt },
    ], { yFmt: pctFmt, yMin: 0 }, 'one-way traded notional per bar');
  }
  if (s.cum_fees && s.cum_fees.some((v) => v > 0)) {
    timePanel('Cumulative fees', 's6', 'h-md', [
      { type: 'line', x: t, y: arr(s.cum_fees), color: C.c2, label: 'Fees', fmt: fmtMoney },
    ], { yFmt: fmtMoney, yMin: 0 }, 'commissions and taxes; slippage is in the fill prices');
  }
  if (d.correlation.symbols.length > 1) {
    const p = add(panel('Return correlation', 's6', 'h-md'));
    const hm = new MatrixChart(p.host, { vmax: 1, fmt: (v) => fixed(v, 2), pos: hex(C.c1), neg: hex(C.c2), valueLabel: 'Correlation', margin: { l: 70, t: 24 } });
    hm.set(d.correlation.symbols, d.correlation.symbols, d.correlation.matrix.map((r) => r.map(num)));
  }

  // factor + sweep
  if (d.factor) {
    const f = d.factor, fs = new Sync();
    const ic = f.ic.value.map(num);
    grid.append(seriesPanel(`${f.name}: information coefficient`, 's6', 'h-md', [{ type: 'bars', x: f.ic.t, y: ic, label: 'IC', fmt: (v) => fixed(v, 3) }], { sync: fs }).p.root);
    let acc = 0;
    const cum = ic.map((v) => (acc += Number.isFinite(v) ? v : 0));
    grid.append(seriesPanel('Cumulative IC', 's6', 'h-md', [{ type: 'line', x: f.ic.t, y: cum, color: C.c1, label: 'Cumulative IC', fmt: (v) => fixed(v, 3) }], { sync: fs }).p.root);
    const p = add(panel('Quantile mean returns', 's6', 'h-md'));
    const bc = new BarChart(p.host, { xLabels: f.quantiles.labels, yFmt: (v) => fmtPct(v, 2), valueLabel: 'Mean return' });
    bc.set(f.quantiles.mean_return.map((y, i) => ({ x0: i + 0.1, x1: i + 0.9, y: num(y), label: f.quantiles.labels[i] })));
    if (f.decay && f.decay.horizons.length) {
      const dp = add(panel('IC decay by horizon', 's6', 'h-md', { hint: 'mean rank IC vs forward-return horizon' }));
      const dc = new BarChart(dp.host, { xTicks: f.decay.horizons.map((h, i) => [i + 0.5, `${h}d`]), yFmt: (v) => fixed(v, 3), valueLabel: 'Mean IC' });
      dc.set(f.decay.ic.map((y, i) => ({ x0: i + 0.1, x1: i + 0.9, y: num(y), label: `${f.decay.horizons[i]}d forward` })));
    }
  }
  if (d.sweep) {
    const w = d.sweep;
    // the run's metric list carries the sweep's deflated Sharpe: it belongs to the best cell, so say so here
    const dsr = d.metrics.find((m) => m.key === 'dsr');
    const runs = w.x_values.length * w.y_values.length;
    const p = add(panel(`Sweep: ${w.metric}`, 's6', 'h-md', { hint: dsr && isNum(dsr.value)
      ? `${w.y_param} (rows) \u00d7 ${w.x_param} (cols) \u00b7 deflated Sharpe of the best cell ${fmtMetric(dsr.value, dsr.format)}, best of ${runs} runs`
      : `${w.y_param} (rows) \u00d7 ${w.x_param} (cols)` }));
    const hm = new MatrixChart(p.host, { mode: 'seq', fmt: (v) => fmtNum(v, 3), valueLabel: w.metric, margin: { l: 70, t: 24 } });
    const g = SweepSurface.prepare(w);
    hm.set(g.ys, g.xs, g.matrix, { highlight: g.best });
    if (g.nRows > 1 && g.nCols > 1) {
      // the 3-D surface is an optional view: built only when asked for
      let surface = null;
      const show = el('button', { text: 'Show 3-D view' });
      const p3 = add(panel(`Sweep in 3-D: ${w.metric}`, 's6', '', { hint: 'optional; the heatmap shows the same data', actions: [show] }));
      p3.host.append(el('p', { class: 'vq-note vq-pad', text: 'The surface is drawn only when you ask for it.' }));
      show.addEventListener('click', () => {
        const rotate = toggleButton('Rotate', (on) => surface.setAuto(on));
        const reset = el('button', { text: 'Reset view', onclick: () => surface.resetView() });
        show.replaceWith(rotate, reset);
        rotate.focus({ preventScroll: true });
        p3.host.replaceChildren();
        p3.body.className = 'body h-md';
        surface = new SweepSurface(p3.host);
        surface.setGrid(g);
      });
    }
  }

  // fills table
  const tp = add(panel('Fills', 's12', 'h-lg', { hint: `${d.fills.length.toLocaleString(numberLocale())} fills, click a header to sort, click a row to locate` }));
  fillsTable(tp.host, d.fills, (f) => { if (pickFill) pickFill(f); });
}

// ======================================================================================
// order-book app (static replay and live)
// ======================================================================================
const SPEEDS = [0.25, 0.5, 1, 2, 5, 10, 25];
const BASE_FPS = 24;

class BookView {
  constructor(root, model, { live = false } = {}) {
    this.model = model;
    this.live = live;
    this.idx = Math.max(0, model.frames.length - 1);
    this.playing = false;
    this.speed = 1;
    this.follow = live;
    this.paused = false;
    this.sync = new Sync();
    this.sync.onPick = (t) => this.pick(t);
    this.root = root;
    this.build();
    this.syncFollowBtn();
    this.refresh();
    if (!live) this.attachKeys();
  }
  build() {
    const m = this.model;
    this.kpis = el('div');
    this.root.append(this.kpis);
    // scrubber
    this.playBtn = el('button', { class: 'play', text: 'Play', onclick: () => this.togglePlay() });
    this.speedSel = el('select', { 'aria-label': 'Replay speed' }, ...SPEEDS.map((v) => el('option', { value: v, text: decimalText(String(v)) + '\u00d7' })));
    this.speedSel.value = '1';
    this.speedSel.addEventListener('change', () => { this.speed = Number(this.speedSel.value); });
    this.slider = el('input', { type: 'range', min: 0, max: 0, value: 0, step: 1, 'aria-label': 'time' });
    this.slider.addEventListener('input', () => { this.follow = false; this.syncFollowBtn(); this.setIdx(Number(this.slider.value)); });
    this.clock = el('div', { class: 'clock' });
    const bar = el('div', { class: 'vq-scrub' });
    if (this.live) {
      this.followBtn = el('button', { text: 'Follow', onclick: () => { this.follow = !this.follow; this.syncFollowBtn(); this.refresh(); } });
      this.pauseBtn = el('button', { text: 'Pause', onclick: () => { this.paused = !this.paused; this.pauseBtn.classList.toggle('on', this.paused); this.refresh(); } });
      bar.append(this.followBtn, this.pauseBtn);
    } else bar.append(this.playBtn, this.speedSel);
    this.readout = el('div', { class: 'vq-readout' });
    bar.append(this.slider, this.readout, this.clock);

    const grid = el('div', { class: 'vq-grid' });
    this.root.append(grid);
    const sp = (title, span, height, extra) => { const p = panel(title, span, height, extra); grid.append(p.root); return p; };

    const tick = m.tick, dec = decimalsOf(tick);
    const priceFmt = (v) => fixed(v, dec);
    this.heat = new TimeChart(sp('Liquidity heatmap', 's12', 'h-lg', { hint: 'scroll = zoom \u00b7 shift+scroll = price zoom \u00b7 drag = pan \u00b7 click = scrub \u00b7 dblclick = reset' }).host,
      { sync: this.sync, freeY: true, yPad: 0.3, minSpan: tick * 40, yFmt: priceFmt });
    grid.append(bar); // replay controls sit under the heatmap so it fits the first screen
    this.ladder = new Ladder(sp('Price ladder', 's4', 'h-lg').host);
    this.depth = new DepthChart(sp('Cumulative depth', 's8', 'h-lg').host);
    this.spread = new TimeChart(sp('Spread (ticks)', 's4', 'h-sm').host, { sync: this.sync, yFmt: (v) => fixed(v, 1), yMin: 0 });
    this.imb = new TimeChart(sp('Top-of-book imbalance', 's4', 'h-sm').host, { sync: this.sync, yFmt: (v) => fixed(v, 2) });
    this.ofi = new TimeChart(sp('Order-flow imbalance', 's4', 'h-sm').host, { sync: this.sync, yFmt: (v) => fmtNum(v) });
    this.surface = null;
    this.showBtn = el('button', { text: 'Show 3-D view', onclick: () => this.open3D() });
    this.p3 = sp('Order book in 3-D', 's12', '', { hint: 'optional; the heatmap above shows the same data', actions: [this.showBtn] });
    this.p3.host.append(el('p', { class: 'vq-note vq-pad', text: 'The surface is drawn only when you ask for it.' }));
    this.agentCharts = null;
    this.agentGrid = grid;
    this.agentBuilt = false;
  }
  open3D() {
    if (this.surface) return;
    const autoBtn = toggleButton('Rotate', (on) => this.surface.setAuto(on));
    const resetBtn = el('button', { text: 'Reset view', onclick: () => this.surface.resetView() });
    this.showBtn.replaceWith(autoBtn, resetBtn);
    autoBtn.focus({ preventScroll: true });
    this.p3.host.replaceChildren();
    this.p3.body.className = 'body h-xl';
    this.surface = new Surface3D(this.p3.host);
    this.surface.setGrid(buildGrid(this.frames, this.model.tick, 120, 400));
    if (this.frames.length) this.surface.setCursor(this.frames[this.idx].t);
  }
  buildAgent() {
    const a = this.model.agent;
    const tick = this.model.tick, dec = decimalsOf(tick);
    const sp = (title, span, height) => { const p = panel(title, span, height); this.agentGrid.append(p.root); return p; };
    this.quotes = new TimeChart(sp(`${a.name} quotes on mid`, 's12', 'h-md').host, { sync: this.sync, yFmt: (v) => fixed(v, dec), margin: { l: 70 } });
    this.inv = new TimeChart(sp('Inventory', 's6', 'h-sm').host, { sync: this.sync, yFmt: (v) => fmtNum(v) });
    this.pnl = new TimeChart(sp('PnL', 's6', 'h-sm').host, { sync: this.sync, yFmt: (v) => fmtNum(v) });
    this.agentBuilt = true;
  }
  /** Static-replay analytics: volume profile, spread distribution, maker P&L split and the tape. */
  addExtras(d) {
    const tick = this.model.tick, dec = decimalsOf(tick);
    const priceFmt = (v) => fixed(v, dec);
    const sp = (title, span, height, extra) => { const p = panel(title, span, height, extra); this.agentGrid.append(p.root); return p; };
    const st = d.stylised;
    if (st) {
      const bp = (v) => fixed((v * 1e4), 1);
      // bins span mean +/- 6 sd so a few extreme returns do not flatten the body; the rest are counted in the hint
      const n = st.returns.length, mean = st.returns.reduce((a, b) => a + b, 0) / n;
      const sd = Math.sqrt(st.returns.reduce((a, b) => a + (b - mean) ** 2, 0) / Math.max(1, n - 1));
      const lo = mean - 6 * sd, nb = 24, w = (12 * sd) / nb;
      const counts = new Array(nb).fill(0);
      let outside = 0;
      for (const r of st.returns) { const k = Math.floor((r - lo) / w); if (k >= 0 && k < nb) counts[k]++; else outside++; }
      const dist = sp('Return distribution vs normal', 's6', 'h-md', {
        hint: `${st.n_returns.toLocaleString(numberLocale())} mid-price returns over ${st.horizon_s}s \u00b7 excess kurtosis ${isNum(st.kurtosis) ? fixed((st.kurtosis - 3), 1) : NA} \u00b7 bp${outside ? ` \u00b7 ${outside} beyond \u00b16\u03c3 not shown` : ''}`,
      });
      const curve = Array.from({ length: 121 }, (_, i) => { const x = lo + (12 * sd * i) / 120; return [x, ((n * w) / (sd * Math.sqrt(2 * Math.PI))) * Math.exp(-0.5 * ((x - mean) / sd) ** 2)]; });
      new BarChart(dist.host, { xFmt: bp, yFmt: (v) => fmtNum(v, 0), valueLabel: 'Returns', legend: [[C.c1, 'returns'], [C.ink, 'normal with the same mean and sd']] })
        .set(counts.map((y, i) => ({ x0: lo + i * w, x1: lo + (i + 1) * w, y, color: C.c1, label: `${bp(lo + i * w)} \u2026 ${bp(lo + (i + 1) * w)} bp` })), curve);
      const lags = st.acf_returns.length, band = st.white_noise_band;
      const acf = sp('Autocorrelation: returns vs absolute returns', 's6', 'h-md', {
        hint: `lags 1\u2013${lags} \u00b7 dashed = 95% white-noise band \u00b1${fixed(band, 3)}${st.volatility_clustering ? ' \u00b7 volatility clusters' : ''}`,
      });
      const acfBars = [];
      for (let k = 0; k < lags; k++) {
        acfBars.push({ x0: k + 0.08, x1: k + 0.48, y: st.acf_returns[k], color: C.c1, label: `lag ${k + 1}`, series: 'Returns' });
        acfBars.push({ x0: k + 0.52, x1: k + 0.92, y: st.acf_abs[k], color: C.c2, label: `lag ${k + 1}`, series: 'Absolute returns' });
      }
      new BarChart(acf.host, {
        xTicks: Array.from({ length: lags }, (_, k) => [k + 0.5, String(k + 1)]), yFmt: (v) => fixed(v, 2), valueLabel: 'ACF',
        hlines: [{ y: band, color: C.bench }, { y: -band, color: C.bench }], legend: [[C.c1, 'returns'], [C.c2, 'absolute returns']],
      }).set(acfBars);
    }
    const vp = d.volume_profile;
    if (vp && vp.price.length) {
      const w = vp.price.length > 1 ? vp.price[1] - vp.price[0] : tick;
      const bars = [];
      vp.price.forEach((px, i) => {
        const range = `${priceFmt(px)} \u2026 ${priceFmt(px + w)}`;
        bars.push({ x0: px + 0.1 * w, x1: px + 0.5 * w, y: vp.buy[i], color: C.up, label: range, series: 'Buy volume' });
        bars.push({ x0: px + 0.5 * w, x1: px + 0.9 * w, y: vp.sell[i], color: C.down, label: range, series: 'Sell volume' });
      });
      const p = sp('Volume profile', 's6', 'h-md', { hint: 'traded quantity by price and aggressor side' });
      new BarChart(p.host, { xFmt: priceFmt, yFmt: (v) => fmtNum(v), legend: [[C.up, 'Buy'], [C.down, 'Sell']] }).set(bars);
    }
    const sh = d.spread_hist;
    if (sh && sh.ticks.length) {
      const total = sh.count.reduce((a, b) => a + b, 0) || 1;
      const last = sh.ticks.length - 1;
      const p = sp('Spread distribution', 's6', 'h-md', { hint: 'share of snapshots by quoted spread in ticks' });
      new BarChart(p.host, {
        xTicks: sh.ticks.map((k, i) => [i + 0.5, i === last && k === 20 ? `${k}+` : String(k)]), yFmt: (v) => fmtNum(v, 0), valueLabel: 'Snapshots',
      }).set(sh.count.map((y, i) => ({
        x0: i + 0.1, x1: i + 0.9, y, color: C.c1,
        label: `${sh.ticks[i]}${i === last && sh.ticks[i] === 20 ? '+' : ''} tick spread \u00b7 ${fixed(((y / total) * 100), 1)}%`,
      })));
    }
    const a = this.model.agent;
    if (a && a.spread_pnl && a.t.length) {
      const p = sp('Maker P&L decomposition', 's6', 'h-md', { hint: 'spread capture vs inventory / mark-to-market' });
      new TimeChart(p.host, { sync: this.sync, yFmt: (v) => fmtNum(v) }).setLayers([
        { type: 'hline', y: 0 },
        { type: 'line', x: a.t, y: arr(a.pnl), color: C.ink, label: 'Total', width: 1.6 },
        { type: 'line', x: a.t, y: arr(a.spread_pnl), color: C.c3, label: 'Spread capture' },
        { type: 'line', x: a.t, y: arr(a.inventory_pnl), color: C.c4, label: 'Inventory / MTM' },
      ]);
    }
    if (d.trades.length) {
      const rows = d.trades.slice(-TAPE_ROWS).reverse();
      const p = sp('Trade tape', 's6', 'h-md', { hint: `last ${rows.length} of ${d.trades.length.toLocaleString(numberLocale())} \u00b7 click a row to scrub` });
      new DataTable(p.host, [
        { k: 't', l: 'Time (UTC)', f: (v) => fmtClock(v, true) },
        { k: 'side', l: 'Aggressor', f: cap, cls: (r) => r.side },
        { k: 'price', l: 'Price', f: priceFmt }, { k: 'qty', l: 'Quantity', f: (v) => fmtNum(v) },
      ], rows, { onPick: (r) => this.pick(r.t) });
    }
  }
  // ---- state ----
  get frames() { return this.model.frames; }
  setIdx(i) {
    const n = this.frames.length;
    if (!n) return;
    this.idx = clamp(Math.round(i), 0, n - 1);
    const f = this.frames[this.idx];
    this.slider.value = this.idx;
    this.clock.textContent = fmtWhen(f.t, false, true);
    this.ladder.set(f, this.model.tick);
    this.depth.set(f, this.model.tick);
    if (this.surface) this.surface.setCursor(f.t);
    const dec = decimalsOf(this.model.tick);
    const fx = (v) => (isNum(v) ? fixed(v, dec) : NA);
    this.readout.textContent = minus(`mid ${fx(f.mid)}  spread ${isNum(f.spread) ? fixed((f.spread / this.model.tick), 1) : NA} ticks  imbalance ${isNum(f.imbalance) ? fixed(f.imbalance, 2) : NA}`);
    this.sync.set({ scrub: f.t });
  }
  pick(t) {
    if (!this.frames.length) return;
    this.follow = false;
    if (this.followBtn) this.syncFollowBtn();
    this.setIdx(nearest(this.frames.map((f) => f.t), t));
  }
  syncFollowBtn() { if (this.followBtn) this.followBtn.classList.toggle('on', this.follow); }
  togglePlay() {
    this.playing = !this.playing;
    this.playBtn.textContent = this.playing ? 'Pause' : 'Play';
    this.playBtn.classList.toggle('on', this.playing);
    if (this.playing) {
      if (this.idx >= this.frames.length - 1) this.setIdx(0);
      let last = performance.now(), acc = 0;
      const step = (now) => {
        if (!this.playing) return;
        acc += ((now - last) / 1000) * BASE_FPS * this.speed;
        last = now;
        const adv = Math.floor(acc);
        acc -= adv;
        if (adv) this.setIdx(Math.min(this.frames.length - 1, this.idx + adv));
        if (this.idx >= this.frames.length - 1) { this.togglePlay(); return; }
        requestAnimationFrame(step);
      };
      requestAnimationFrame(step);
    }
  }
  attachKeys() {
    window.addEventListener('keydown', (e) => {
      if (!this.playBtn.isConnected || e.defaultPrevented || e.altKey || e.ctrlKey || e.metaKey) return;
      if (e.target instanceof Element && e.target.closest('button,a,input,select,textarea,summary,[contenteditable],[role="button"]')) return;
      if (e.code === 'Space') { e.preventDefault(); this.togglePlay(); }
      else if (e.code === 'ArrowRight') { this.setIdx(this.idx + (e.shiftKey ? 20 : 1)); }
      else if (e.code === 'ArrowLeft') { this.setIdx(this.idx - (e.shiftKey ? 20 : 1)); }
    });
  }
  // ---- data refresh (also called for each live batch) ----
  refresh() {
    const m = this.model, tick = m.tick;
    const frames = m.frames;
    this.slider.max = Math.max(0, frames.length - 1);
    if (!frames.length) return;
    const cols = deriveColumns(frames, tick);
    const heatGrid = buildGrid(frames, tick, 360, 1500);
    if (this.surface) this.surface.setGrid(buildGrid(frames, tick, 120, 400));
    const tr = m.trades;
    const layers = [
      { type: 'heat', x: heatGrid ? Array.from(heatGrid.t) : [], grid: heatGrid, noTip: true },
      { type: 'line', x: cols.t, y: cols.mid, color: C.ink, width: 1.2, label: 'Mid', fmt: (v) => fixed(v, decimalsOf(tick)) },
      { type: 'line', x: cols.t, y: cols.micro, color: C.c4, width: 1, label: 'Microprice', fmt: (v) => fixed(v, decimalsOf(tick) + 1) },
      { type: 'bubbles', x: tr.map((x) => x.t), y: tr.map((x) => x.price), q: tr.map((x) => x.qty), side: tr.map((x) => x.side) },
    ];
    const a = m.agent;
    if (a) {
      layers.push({ type: 'step', x: a.t, y: arr(a.bid), color: C.c1, width: 1.2, label: 'Agent bid' });
      layers.push({ type: 'step', x: a.t, y: arr(a.ask), color: C.c2, width: 1.2, label: 'Agent ask' });
    }
    this.heat.setLayers(layers);
    this.spread.setLayers([{ type: 'step', x: cols.t, y: cols.spread, color: C.ink, label: 'Spread' }]);
    this.imb.setLayers([{ type: 'hline', y: 0 }, { type: 'line', x: cols.t, y: cols.imb, color: C.c1, label: 'Imbalance' }]);
    this.ofi.setLayers([{ type: 'bars', x: cols.t, y: cols.ofi, label: 'OFI', pos: C.up, neg: C.down }]);
    if (a) {
      if (!this.agentBuilt) this.buildAgent();
      const fills = a.fills || [];
      this.quotes.setLayers([
        { type: 'line', x: cols.t, y: cols.mid, color: C.ink, width: 1.2, label: 'Mid', fmt: (v) => fixed(v, decimalsOf(tick)) },
        { type: 'step', x: a.t, y: arr(a.bid), color: C.c1, label: 'Agent bid', fmt: (v) => fixed(v, decimalsOf(tick)) },
        { type: 'step', x: a.t, y: arr(a.ask), color: C.c2, label: 'Agent ask', fmt: (v) => fixed(v, decimalsOf(tick)) },
        { type: 'markers', x: fills.map((f) => f.t), y: fills.map((f) => f.price), side: fills.map((f) => f.side) },
      ]);
      this.inv.setLayers([{ type: 'hline', y: 0 }, { type: 'step', x: a.t, y: arr(a.inventory), color: C.c4, label: 'Inventory' }]);
      this.pnl.setLayers([{ type: 'hline', y: 0 }, { type: 'line', x: a.t, y: arr(a.pnl), color: C.ink, label: 'PnL' }]);
    }
    if (this.live && this.follow) this.setIdx(frames.length - 1);
    else this.setIdx(Math.min(this.idx, frames.length - 1));
    if (this.onRefresh) this.onRefresh(cols);
  }
}
const TAPE_ROWS = 200;


function buildOrderbook(root, d) {
  const pnl = mv(d, 'agent_pnl');
  root.append(header(d, { statement: [b(fmtNum(mv(d, 'trades'), 0)), ' trades moved ', b(fmtNum(mv(d, 'volume'), 0)), ' units at a mean spread of ', b(fmtNum(mv(d, 'mean_spread_bps'), 2)), ' bps',
    ...(isNum(pnl) ? ['; the market maker made ', b((pnl > 0 ? '+' : '') + fmtNum(pnl, 2)), ' over ', b(fmtNum(mv(d, 'agent_fills'), 0)), ' fills'] : []), '.'] }));
  root.append(kpiFromMetrics(d.metrics, [
    { key: 'trades', ctx: (m, by) => `${fmtMetric(by.volume && by.volume.value, 'num')} units traded`, also: ['volume'] },
    { key: 'mean_spread_bps', ctx: (m, by) => `${fmtMetric(by.mean_spread && by.mean_spread.value, 'num')} price units`, also: ['mean_spread'] },
    isNum(pnl)
      ? { key: 'agent_pnl', signed: true, ctx: (m, by) => `${fmtMetric(by.agent_fills && by.agent_fills.value, 'int')} fills, inventory ${fmtMetric(by.agent_inventory && by.agent_inventory.value, 'num')}`, also: ['agent_fills', 'agent_inventory'] }
      : { key: 'trade_sign_autocorrelation_lag1', ctx: () => 'lag-1 autocorrelation' },
    { key: 'realized_volatility', ctx: () => 'over the session' },
  ]));
  const model = new BookModel(d.instrument);
  for (const f of d.frames) model.frames.push(f);
  model.trades = d.trades.slice();
  if (d.agent) {
    model.agent = Object.assign({ name: 'Agent', fills: [] }, d.agent);
  }
  const view = new BookView(root, model);
  notesRow(root.querySelector('.vq-grid'), d.warnings, 2); // under the heatmap and its replay bar
  view.addExtras(d);
}

// ======================================================================================
// dataset-quality dashboard
// ======================================================================================
function datasetKpis(d) {
  const s = d.summary;
  return kpiFromMetrics(d.metrics, [
    { key: 'score', ctx: () => 'out of 100' },
    { key: 'coverage', ctx: () => 'bars present of those expected' },
    { key: 'rows', ctx: (m, by) => `${fmtMetric(by.symbols && by.symbols.value, 'int')} symbols`, also: ['symbols'] },
    { key: 'errors', tone: (m) => (m.value > 0 ? 'neg' : 'pos'), ctx: (m, by) => `${fmtMetric(by.warnings && by.warnings.value, 'int')} warnings, ${fmtMetric(by.info && by.info.value, 'int')} info`, also: ['warnings', 'info'] },
  ], [['Frequency', s.frequency || NA], ['Start', isNum(s.start) ? fmtDate(s.start) : NA], ['End', isNum(s.end) ? fmtDate(s.end) : NA]]);
}

function buildDataset(root, d) {
  root.append(header(d), datasetKpis(d));
  const grid = el('div', { class: 'vq-grid' });
  root.append(grid);
  notesRow(grid, d.warnings);
  const add = (p) => { grid.append(p.root); return p; };
  const rows = d.issues.rows;
  let pickIssue = null;

  // coverage heatmap: symbol x month, share of expected bars present
  const cov = d.coverage;
  if (cov.symbols.length && cov.periods.length) {
    const p = add(panel('Coverage', 's6', 'h-md', { hint: 'present / expected bars per month' }));
    const share = cov.expected.map((row, r) => row.map((e, c) => (e > 0 ? cov.present[r][c] / e : NaN)));
    const hm = new MatrixChart(p.host, {
      mode: 'cov', fmt: (v) => fmtPct(v, 0), valueLabel: 'Coverage', margin: { l: 70, t: 24 },
      tipRows: (r, c) => [{ l: 'Bars', v: `${cov.present[r][c]} / ${cov.expected[r][c]}` }],
    });
    hm.set(cov.symbols, cov.periods, share);
  }
  const kinds = Object.entries(d.issues.kinds).sort((a, b) => b[1] - a[1]);
  const kp = add(panel('Issues by kind', 's6', 'h-md', { hint: `${d.issues.total.toLocaleString(numberLocale())} total` }));
  if (kinds.length) {
    const bc = new BarChart(kp.host, { xLabels: kinds.map(([k]) => k.replace(/_/g, ' ')), yFmt: (v) => (Number.isInteger(v) ? fmtNum(v, 0) : ''), valueLabel: 'Issues' });
    bc.set(kinds.map(([k, n], i) => ({ x0: i + 0.1, x1: i + 0.9, y: n, color: C.c1, label: k.replace(/_/g, ' ') })));
  } else {
    kp.host.replaceWith(el('div', { class: 'vq-empty', text: 'No issues found.' }));
  }

  // price + volume with issue markers
  const symbols = Object.keys(d.prices);
  if (symbols.length) {
    const counts = {};
    for (const r of rows) counts[r.symbol] = (counts[r.symbol] || 0) + 1;
    const select = el('select', { 'aria-label': 'symbol' }, ...symbols.map((sym) => el('option', { value: sym, text: sym })));
    const p = add(panel('Price, volume and issues', 's12', 'h-xl', { actions: [legendRow([[C.down, 'error'], [C.warn, 'warning'], [C.c1, 'info']]), select], hint: 'diamonds mark issues' }));
    const chart = new TimeChart(p.host, { sync: new Sync(), margin: { l: 70 }, yFmt: (v) => fmtNum(v, 2) });
    const show = (sym) => {
      const px = d.prices[sym];
      const hits = rows.filter((r) => r.symbol === sym && isNum(r.t));
      chart.sync.set({ view: null });
      chart.setLayers([
        { type: 'line', x: px.t, y: px.c, color: C.ink, label: 'Close', fmt: (v) => fmtNum(v, 2) },
        { type: 'volbars', x: px.t, v: px.v, dir: px.c.map((c, i) => (i ? c - px.c[i - 1] : 0)) },
        { type: 'issues', noscale: true, noTip: true, x: hits.map((r) => r.t), y: hits.map((r) => px.c[nearest(px.t, r.t)]), color: hits.map((r) => SEVERITY_COLOR[r.severity] || C.bench) },
      ]);
    };
    select.value = symbols.slice().sort((a, b) => (counts[b] || 0) - (counts[a] || 0))[0];
    select.addEventListener('change', () => show(select.value));
    show(select.value);
    pickIssue = (r) => {
      if (d.prices[r.symbol]) { select.value = r.symbol; show(r.symbol); }
      if (isNum(r.t) && d.prices[r.symbol]) chart.setView(r.t - 45 * DAY, r.t + 45 * DAY);
    };
  }

  // issues table (filterable)
  const kindSel = el('select', { 'aria-label': 'issue kind' }, el('option', { value: '', text: 'All kinds' }), ...kinds.map(([k]) => el('option', { value: k, text: k.replace(/_/g, ' ') })));
  const sevSel = el('select', { 'aria-label': 'severity' }, el('option', { value: '', text: 'All severities' }), ...['error', 'warning', 'info'].map((s) => el('option', { value: s, text: s })));
  const ip = add(panel('Issues', 's12', rows.length <= 8 ? 'h-sm' : 'h-lg', { actions: [kindSel, sevSel] }));
  const hint = el('span', { class: 'hint' });
  ip.header.insertBefore(hint, kindSel);
  const table = new DataTable(ip.host, [
    { k: 't', l: 'Time (UTC)', f: (v) => (isNum(v) ? fmtDateTime(v) : NA) },
    { k: 'symbol', l: 'Symbol', f: (v) => v },
    { k: 'kind', l: 'Kind', f: (v) => v.replace(/_/g, ' ') },
    { k: 'severity', l: 'Severity', f: (v) => v, cls: (r) => 'sev-' + r.severity },
    { k: 'detail', l: 'Detail', f: (v) => v, cls: () => 'wide' },
  ], rows, { onPick: (r) => { if (pickIssue) pickIssue(r); } });
  const filter = () => {
    const shown = rows.filter((r) => (!kindSel.value || r.kind === kindSel.value) && (!sevSel.value || r.severity === sevSel.value));
    table.setRows(shown);
    hint.textContent = `${shown.length.toLocaleString(numberLocale())} of ${d.issues.total.toLocaleString(numberLocale())}` + (rows.length < d.issues.total ? ' (most severe kept)' : '');
  };
  kindSel.addEventListener('change', filter);
  sevSel.addEventListener('change', filter);
  filter();

  // per-symbol quality
  const st = d.symbol_stats;
  const srows = st.symbol.map((symbol, i) => {
    const r = { symbol };
    for (const k of Object.keys(st)) if (k !== 'symbol') r[k] = st[k][i];
    return r;
  });
  const count = (v) => (isNum(v) ? v.toLocaleString(numberLocale()) : NA);
  const sp = add(panel('Per-symbol quality', 's12', srows.length <= 6 ? 'h-sm' : 'h-md', { hint: 'click a row to chart the symbol' }));
  new DataTable(sp.host, [
    { k: 'symbol', l: 'Symbol', f: (v) => v }, { k: 'rows', l: 'Rows', f: count },
    { k: 'first', l: 'First', f: (v) => (isNum(v) ? fmtDate(v) : NA) }, { k: 'last', l: 'Last', f: (v) => (isNum(v) ? fmtDate(v) : NA) },
    { k: 'missing', l: 'Missing', f: count }, { k: 'duplicates', l: 'Duplicates', f: count }, { k: 'invalid_ohlc', l: 'Bad OHLC', f: count },
    { k: 'zero_volume', l: 'Zero vol', f: count }, { k: 'outliers', l: 'Outliers', f: count }, { k: 'stale', l: 'Stale', f: count },
    { k: 'coverage', l: 'Coverage', f: (v) => fmtPct(v, 1) },
  ], srows, { onPick: (r) => { if (pickIssue) pickIssue({ symbol: r.symbol, t: null }); } });

  if (d.returns.length > 2) {
    const h = histogram(d.returns);
    const p = add(panel('Return distribution', 's6', 'h-md', { hint: `all symbols \u00b7 \u03bc ${fmtPct(h.mean, 3)}  \u03c3 ${fmtPct(h.sd, 3)}  skew ${fixed(h.skew, 2)}` }));
    new BarChart(p.host, { xFmt: (v) => fmtPct(v, 1), valueLabel: 'Count', yFmt: (v) => fmtNum(v, 0) }).set(h.bars, h.curve);
  }
  if (d.correlation.symbols.length > 1) {
    const p = add(panel('Return correlation', 's6', 'h-md', { hint: 'pairwise on common timestamps' }));
    const hm = new MatrixChart(p.host, { vmax: 1, fmt: (v) => fixed(v, 2), pos: hex(C.c1), neg: hex(C.c2), valueLabel: 'Correlation', margin: { l: 70, t: 24 } });
    hm.set(d.correlation.symbols, d.correlation.symbols, d.correlation.matrix.map((r) => r.map(num)));
  }
}

// ---- live ----
const LIVE_CAP = 600;
function buildLive(root, cfg) {
  const dot = el('span', { class: 'vq-dot wait' });
  const label = el('span', { text: 'connecting' });
  const status = el('div', { class: 'vq-status', role: 'status' }, dot, label);
  const setStatus = (kind, text) => { dot.className = 'vq-dot ' + kind; label.textContent = text; };
  const head = el('div');
  root.append(head);
  head.append(header({ title: cfg.title || 'Live order book', subtitle: 'live stream \u00b7 ' + cfg.stream_path }, { right: status }));
  const body = el('div');
  root.append(body);
  body.append(el('div', { class: 'vq-empty', text: 'Waiting for stream\u2026' }));

  let model = null, view = null, dirty = false, lastDraw = 0, frameCount = 0, firstAt = 0;
  const kp = { mid: null, spr: null, imb: null, ofi: null, last: null, trades: null, frames: null, rate: null };

  function start(meta) {
    body.replaceChildren();
    model = new BookModel(meta.instrument, LIVE_CAP);
    const wrap = kpiBlock(
      [['mid', 'Mid', 'latest mid price'], ['spr', 'Spread (ticks)', 'quoted spread'], ['last', 'Last', 'last trade price'], ['rate', 'Frames per second', 'received since connecting']].map(([key, label, ctx]) => ({ key, label, value: NA, ctx })),
      [['Imbalance', NA, '', 'imb'], ['Order-flow imbalance', NA, '', 'ofi'], ['Trades in buffer', NA, '', 'trades'], ['Frames received', NA, '', 'frames']]);
    for (const k of Object.keys(kp)) kp[k] = { v: wrap.refs[k] };
    body.append(wrap);
    view = new BookView(body, model, { live: true });
    frameCount = 0; firstAt = performance.now();
    view.onRefresh = (cols) => {
      const n = cols.t.length, dec = decimalsOf(model.tick);
      const last = model.frames[n - 1];
      const f = (v, d) => (isNum(v) ? fixed(v, d) : NA);
      kp.mid.v.textContent = f(last.mid, dec);
      kp.spr.v.textContent = f(cols.spread[n - 1], 1);
      kp.imb.v.textContent = f(last.imbalance, 2);
      kp.ofi.v.textContent = fmtNum(last.ofi);
      kp.last.v.textContent = f(last.last_price, dec);
      kp.trades.v.textContent = model.trades.length.toLocaleString(numberLocale());
      kp.frames.v.textContent = frameCount.toLocaleString(numberLocale());
      kp.rate.v.textContent = fixed(((frameCount / Math.max(1, performance.now() - firstAt)) * 1000), 1);
    };
  }

  function loop(now) {
    if (view && dirty && !view.paused && now - lastDraw > 200) { dirty = false; lastDraw = now; view.refresh(); }
    requestAnimationFrame(loop);
  }
  requestAnimationFrame(loop);

  let retry = 500, es = null, timer = 0;
  function connect() {
    setStatus('wait', 'connecting');
    es = new EventSource(cfg.stream_path);
    es.onopen = () => { retry = 500; setStatus('ok', 'live'); };
    es.addEventListener('meta', (e) => {
      try { start(JSON.parse(e.data)); } catch (err) { setStatus('bad', 'bad meta: ' + err.message); }
    });
    es.addEventListener('frame', (e) => {
      if (!model) return;
      let f;
      try { f = JSON.parse(e.data); } catch (err) { return; }
      model.pushFrame(f);
      frameCount++;
      dirty = true;
    });
    es.onerror = () => {
      es.close();
      setStatus('bad', `disconnected \u00b7 retry in ${fixed((retry / 1000), 1)}s`);
      clearTimeout(timer);
      timer = setTimeout(connect, retry);
      retry = Math.min(retry * 2, 8000);
    };
  }
  connect();
}

// ======================================================================================
// bootstrap
// ======================================================================================
// A mounted dashboard owns a Scope. While its code runs (build, rAF, timers, listeners, SSE
// callbacks) ACTIVE points at that scope, so every resource it creates is registered and can be
// released by destroy(). The shadowing consts below only affect code inside this IIFE.
let ACTIVE = null;
class Scope {
  constructor(root) {
    this.root = root; this.dead = false;
    this.raf = new Set(); this.timers = new Set(); this.observers = new Set();
    this.sources = new Set(); this.listeners = [];
  }
  run(fn, ...args) {
    if (this.dead) return undefined;
    const prev = ACTIVE;
    ACTIVE = this;
    try { return fn(...args); } finally { ACTIVE = prev; }
  }
  wrap(fn) { return typeof fn === 'function' ? (...args) => this.run(fn, ...args) : fn; }
  destroy() {
    if (this.dead) return;
    this.dead = true;
    for (const id of this.raf) cancelAnimationFrame(id);
    for (const id of this.timers) clearTimeout(id);
    for (const o of this.observers) o.disconnect();
    for (const s of this.sources) s.close();
    for (const [target, type, fn, opts] of this.listeners) target.removeEventListener(type, fn, opts);
    for (const cv of this.root.querySelectorAll('canvas')) {
      const gl = cv.getContext('webgl');
      if (gl) { const ext = gl.getExtension('WEBGL_lose_context'); if (ext) ext.loseContext(); }
    }
    this.root.replaceChildren();
  }
}

const requestAnimationFrame = (cb) => {
  const scope = ACTIVE;
  if (!scope) return globalThis.requestAnimationFrame(cb);
  const id = globalThis.requestAnimationFrame((t) => { scope.raf.delete(id); scope.run(cb, t); });
  scope.raf.add(id);
  return id;
};
const setTimeout = (cb, ms) => {
  const scope = ACTIVE;
  if (!scope) return globalThis.setTimeout(cb, ms);
  const id = globalThis.setTimeout(() => { scope.timers.delete(id); scope.run(cb); }, ms);
  scope.timers.add(id);
  return id;
};
const ResizeObserver = class extends globalThis.ResizeObserver {
  constructor(cb) {
    const scope = ACTIVE;
    super(scope ? scope.wrap(cb) : cb);
    if (scope) scope.observers.add(this);
  }
};
const EventSource = class extends globalThis.EventSource {
  constructor(url, init) {
    super(url, init);
    const scope = ACTIVE;
    if (!scope) return;
    scope.sources.add(this);
    for (const k of ['onopen', 'onerror', 'onmessage']) {
      const native = Object.getOwnPropertyDescriptor(globalThis.EventSource.prototype, k);
      Object.defineProperty(this, k, {
        configurable: true,
        get: () => native.get.call(this),
        set: (fn) => native.set.call(this, scope.wrap(fn)),
      });
    }
  }
};

let patched = false;
function patchListeners() {
  if (patched) return;
  patched = true;
  const add = EventTarget.prototype.addEventListener;
  EventTarget.prototype.addEventListener = function (type, fn, opts) {
    const scope = ACTIVE;
    if (!scope || typeof fn !== 'function') return add.call(this, type, fn, opts);
    let wrapped = scope.wrap(fn);
    if (type === 'keydown' && (this === window || this === document)) {
      // Global shortcuts apply only inside the dashboard, never while typing in the host page.
      const inner = wrapped;
      wrapped = (e) => { if (e.target === document.body || scope.root.contains(e.target)) inner(e); };
    }
    scope.listeners.push([this, type, wrapped, opts]);
    return add.call(this, type, wrapped, opts);
  };
}

// ======================================================================================
// regime study app (kind = "regime")
// ======================================================================================
const regimeTitle = (r) => String(r).replace('_', ' ');
const regimeColor = (r) => REGIME_COLORS[r] || C.bench;

/** Background bands: one rectangle per run of equal labels; L = {x, labels, colors}. */
PAINT.bands = (ctx, L, c) => {
  const { x, labels } = L, { sx, p } = c;
  if (!x.length) return;
  const [i0, i1] = visRange(x, c.v0, c.v1);
  let i = i0;
  while (i <= i1) {
    const lab = labels[i];
    let j = i;
    while (j + 1 <= i1 && labels[j + 1] === lab) j++;
    if (lab && L.colors[lab]) {
      const xa = sx.px(x[i]), xb = sx.px(j + 1 < x.length ? x[j + 1] : x[j]);
      ctx.fillStyle = L.colors[lab];
      ctx.fillRect(xa, p.y, Math.max(1, xb - xa), p.h);
    }
    i = j + 1;
  }
};
/** Invisible layer that only feeds the crosshair tooltip. */
PAINT.ghost = () => {};

const rowsOf = (cols, keys) => Array.from({ length: cols[keys[0]].length }, (_, i) => Object.fromEntries(keys.map((k) => [k, cols[k][i]])));
const legendRow = (items) => el('span', { class: 'vq-legend' }, ...items.map(([color, label]) => el('span', null, el('i', { style: `background:${color}` }), label)));
function selectEl(label, options, value, onChange) {
  const s = el('select', { 'aria-label': label }, ...options.map(([v, l]) => el('option', { value: v, text: l })));
  s.value = value;
  s.addEventListener('change', () => onChange(s.value));
  return s;
}
const badge = (text, hidden) => { const b = el('span', { class: 'vq-badge', text }); if (hidden) b.style.display = 'none'; return b; };
const section = (text) => el('h2', { class: 'vq-sec', text });
const sgn = (v) => (!isNum(v) ? '' : v < 0 ? 'neg' : v > 0 ? 'pos' : '');

function tileBox(host, tiles) {
  dlBox(host, tiles);
}

function buildRegime(root, d) {
  root.append(header(d, { statement: [b(d.price.symbol), ': ', b(fmtNum(mv(d, 'bars'), 0)), ' bars sorted into ', b(String(d.price.labels.length)), ' regimes with ', b(fmtNum(mv(d, 'switches'), 0)), ' switches (', fmtNum(mv(d, 'switches_single'), 0),
    ' before hysteresis); a regime lasts ', b(fmtNum(mv(d, 'mean_spell'), 1)), ' bars on average against an indicator lag of ', b(fmtNum(mv(d, 'indicator_lag'), 1)), ' bars.'] }));
  root.append(kpiFromMetrics(d.metrics, [
    { key: 'switches', ctx: (m, by) => `${fmtMetric(by.switches_single && by.switches_single.value, 'int')} before hysteresis`, also: ['switches_single'] },
    { key: 'mean_spell', ctx: (m, by) => `decision lag ${fmtMetric(by.indicator_lag && by.indicator_lag.value, 'num')} bars`, also: ['indicator_lag'] },
    { key: 'wf_sharpe', ctx: (m, by) => `holdout Sharpe ${fmtMetric(by.holdout_sharpe && by.holdout_sharpe.value, 'ratio')}`, also: ['holdout_sharpe'] },
    { key: 'random_pct', ctx: (m, by) => `random-filter p = ${fmtMetric(by.random_p && by.random_p.value, 'ratio')}`, also: ['random_p'] },
  ]));
  const grid = el('div', { class: 'vq-grid' });
  root.append(grid);
  notesRow(grid, d.warnings);
  const sync = new Sync();
  const add = (p) => { grid.append(p.root); return p; };
  const timePanel = (title, span, height, layers, opts, hint) => {
    const r = seriesPanel(title, span, height, layers, Object.assign({ sync }, opts), hint);
    grid.append(r.p.root);
    return r;
  };
  const pct0 = (v) => fmtPct(v, 0);
  const f2 = (v) => (isNum(v) ? fixed(v, 2) : NA);
  const f3 = (v) => (isNum(v) ? fixed(v, 3) : NA);
  const tone = (v) => sgn(v);
  const pr = d.price, t = pr.t;
  const legend = legendRow(Object.entries(REGIME_COLORS).map(([k, c]) => [c, regimeTitle(k)]));

  // ---- price with regime bands
  const bandColors = Object.fromEntries(Object.entries(REGIME_COLORS).map(([k, c]) => [k, alpha(c, 0.14)]));
  let single = false;
  const bands = () => ({ type: 'bands', x: t, labels: single && pr.regime_single ? pr.regime_single : pr.regime, colors: bandColors, noscale: true, noTip: true });
  const price = { type: 'line', x: t, y: arr(pr.close), color: C.ink, label: pr.symbol, width: 1.2 };
  const pp = timePanel('Price and regimes', 's12', 'h-lg', [bands(), price], {}, 'band = regime known at that close, scroll = zoom, drag = pan');
  pp.p.header.append(legend);
  if (pr.regime_single) {
    pp.p.header.append(toggleButton('Without hysteresis', (on) => { single = on; pp.chart.setLayers([bands(), price]); }));
  }
  pp.p.header.append(toggleButton('Log scale', (on) => { pp.chart.opts.yLog = on; pp.chart.invalidate(); }));

  // ---- HMM
  if (d.hmm) {
    const h = d.hmm, k = h.filtered.length;
    const stateLabel = (j) => `state ${j}` + (j === 0 ? ' (calm)' : j === k - 1 ? ' (turbulent)' : '');
    const layer = (probs) => ({ type: 'stack', x: h.t, series: probs.map((y, j) => ({ label: stateLabel(j), color: STATE_COLORS[j % STATE_COLORS.length], y: arr(y) })) });
    const hp = timePanel('HMM state probabilities', 's12', 'h-sm', [layer(h.filtered)], { yMin: 0, yMax: 1, yPad: 0, yFmt: pct0 }, h.in_sample ? 'filtered \u00b7 parameters fitted on the whole sample (in-sample)' : 'filtered (causal) \u00b7 parameters fitted on the training window');
    if (h.smoothed) {
      const warn = badge('Look-ahead', true);
      hp.p.header.append(warn, toggleButton('Smoothed', (on) => { hp.chart.setLayers([layer(on ? h.smoothed : h.filtered)]); warn.style.display = on ? '' : 'none'; }));
    }
    const ps = add(panel('HMM parameters', 's6', 'h-sm', { hint: 'states ordered by variance of the first feature' }));
    const rows = h.means.map((mu, j) => ({ state: stateLabel(j), ...Object.fromEntries(h.features.flatMap((f, m) => [['mean_' + f, mu[m]], ['var_' + f, h.variances[j][m]]])), stay: h.transition ? h.transition[j][j] : null }));
    const cols = [{ k: 'state', l: 'State', f: (v) => v }];
    h.features.forEach((f) => cols.push({ k: 'mean_' + f, l: 'Mean ' + f, f: (v) => fmtNum(v, 5) }, { k: 'var_' + f, l: 'Var ' + f, f: (v) => (isNum(v) ? minus(decimalText(v.toExponential(2))) : NA) }));
    cols.push({ k: 'stay', l: 'P(stay)', f: pct0 });
    new DataTable(ps.host, cols, rows);
    if (h.transition) {
      const pt = add(panel('HMM transition matrix', 's6', 'h-sm', { hint: 'row = from, column = to' }));
      const labels = h.transition.map((_, j) => `state ${j}`);
      new MatrixChart(pt.host, { mode: 'seq', fmt: pct0, valueLabel: 'P(to | from)', margin: { l: 70, t: 24 } }).set(labels, labels, h.transition.map((r) => r.map(num)));
    }
  }

  // ---- jump model
  if (d.jump) {
    const J = d.jump, k = J.online.length;
    const stateLabel = (j) => `state ${j}` + (j === 0 ? ' (calm)' : j === k - 1 ? ' (turbulent)' : '');
    const layer = (probs) => ({ type: 'stack', x: J.t, series: probs.map((y, j) => ({ label: stateLabel(j), color: STATE_COLORS[j % STATE_COLORS.length], y: arr(y) })) });
    const hint = (J.in_sample ? 'online labels \u00b7 centroids fitted on the whole sample (in-sample)' : 'online labels (causal) \u00b7 centroids fitted on the training window') + ` \u00b7 penalty ${fmtNum(J.jump_penalty, 1)}`;
    const jp = timePanel('Jump model regimes', 's12', 'h-sm', [layer(J.online)], { yMin: 0, yMax: 1, yPad: 0, yFmt: pct0 }, hint);
    if (J.insample) {
      const warn = badge('Look-ahead', true);
      jp.p.header.append(warn, toggleButton('Back-tracked', (on) => { jp.chart.setLayers([layer(on ? J.insample : J.online)]); warn.style.display = on ? '' : 'none'; }));
    }
    const js = add(panel('Jump model states', 's6', 'h-sm', { hint: isNum(J.label_agreement) ? `online labels agree with the back-tracked path on ${pct0(J.label_agreement)} of bars` : 'states ordered by training volatility' }));
    new DataTable(js.host, [
      { k: 'state', l: 'State', f: (v) => stateLabel(v) }, { k: 'share', l: 'Share', f: pct0 },
      { k: 'mean_ret', l: 'Mean return', f: (v) => fmtNum(v, 5) }, { k: 'vol', l: 'Volatility', f: (v) => fmtNum(v, 4) },
      { k: 'mean_spell', l: 'Mean spell (bars)', f: (v) => fmtNum(v, 1) },
    ], J.states);
    if (J.transition) {
      const jt = add(panel('Jump model transitions', 's6', 'h-sm', { hint: 'in-sample label frequencies \u00b7 row = from, column = to' }));
      const labels = J.transition.map((_, j) => `state ${j}`);
      new MatrixChart(jt.host, { mode: 'seq', fmt: pct0, valueLabel: 'P(to | from)', margin: { l: 70, t: 24 } }).set(labels, labels, J.transition.map((r) => r.map(num)));
    }
  }

  // ---- indicators
  if (d.indicators) {
    grid.append(section('Indicators: causal percentiles and thresholds'));
    for (const pn of d.indicators.panels) {
      const layers = [];
      if (pn.enter != null) {
        layers.push({ type: 'hline', y: pn.enter, color: C.up }, { type: 'hline', y: pn.exit, color: C.down }, { type: 'hline', y: pn.quantile, color: C.bench, dash: [2, 4] });
      }
      layers.push({ type: 'line', x: t, y: arr(pn.pct), color: pn.axis === 'volatility' ? C.c4 : C.c1, label: pn.name + ' percentile', fmt: pct0 });
      layers.push({ type: 'ghost', x: t, y: arr(pn.values), label: pn.name, color: C.bench, noscale: true, fmt: (v) => fmtNum(v, 4) });
      const hint = (pn.enter != null ? `enter ${fixed(pn.enter, 2)} / exit ${fixed(pn.exit, 2)} \u00b7 ` : '') + (isNum(pn.lag) ? `lag \u2248 ${fixed(pn.lag, 1)} bars` : '');
      timePanel(`${pn.name.replace(/_/g, ' ')} (${pn.axis})`, 's6', 'h-md', layers, { yMin: 0, yMax: 1, yPad: 0, yFmt: pct0 }, hint);
    }
    const ic = d.indicators.correlation;
    if (ic && ic.names.length > 1) {
      const cp = add(panel('Indicator correlation', 's6', 'h-md', { hint: 'Pearson, complete pairs' }));
      new MatrixChart(cp.host, { mode: 'div', vmax: 1, fmt: f2, valueLabel: 'Pearson', margin: { l: 110, t: 24 } }).set(ic.names.map((n) => n.replace(/_/g, ' ')), ic.names.map((n) => n.replace(/_/g, ' ')), ic.matrix.map((r) => r.map(num)));
    }
  }

  // ---- ACF
  if (d.acf) {
    grid.append(section('Autocorrelation: direction vs volatility clustering (whole sample, descriptive)'));
    const peak = Math.max(...['returns', 'abs_returns'].flatMap((s) => d.acf[s].acf.map(Math.abs).concat(d.acf[s].upper.map(Math.abs))));
    const ghost = 'transparent';
    for (const [key, title] of [['returns', 'ACF of returns'], ['abs_returns', 'ACF of |returns|']]) {
      const a = d.acf[key];
      const lbp = a.ljung_box_p;
      const p = add(panel(title, 's6', 'h-md', { hint: `Ljung\u2013Box p = ${isNum(lbp) ? (lbp < 0.001 ? decimalText(lbp.toExponential(1)) : fixed(lbp, 3)) : NA} \u00b7 orange = outside 95% band` }));
      const bars = a.lag.map((lag, i) => ({
        x0: lag - 0.4, x1: lag + 0.4, y: a.acf[i], label: `lag ${lag}`,
        color: Math.abs(a.acf[i]) > a.upper[i] ? C.c2 : C.c1,
        rows: [{ l: 'ACF', v: f3(a.acf[i]) }, { l: '95% band', v: '\u00b1' + f3(a.upper[i]) }],
      }));
      const band = a.upper[0];
      new BarChart(p.host, { yFmt: (v) => fixed(v, 2), xFmt: (v) => String(Math.round(v)), hlines: [{ y: band }, { y: -band }, { y: peak * 1.05, color: ghost }, { y: -peak * 1.05, color: ghost }] }).set(bars);
    }
  }

  // ---- persistence and whipsaw
  if (d.persistence) {
    grid.append(section('Persistence: do regimes outlast the indicator lag?'));
    const ps = d.persistence;
    const pm = add(panel('Transition matrix', 's6', 'h-md', { hint: 'P(next regime | current regime)' }));
    new MatrixChart(pm.host, { mode: 'seq', fmt: pct0, valueLabel: 'P(to | from)', margin: { l: 100, t: 24 } }).set(ps.labels.map(regimeTitle), ps.labels.map(regimeTitle), ps.matrix.map((r) => r.map(num)));
    const lens = ps.spell_length;
    const dp = add(panel('Spell durations', 's6', 'h-md', { hint: isNum(ps.lag) ? `orange = shorter than the decision lag (${fixed(ps.lag, 1)} bars)` : 'bars per spell' }));
    if (lens.length) {
      const maxLen = Math.max(...lens), w = Math.max(1, Math.ceil(maxLen / 40));
      const nb = Math.ceil(maxLen / w), counts = new Array(nb).fill(0);
      for (const v of lens) counts[Math.min(nb - 1, Math.floor((v - 1) / w))]++;
      const bars = counts.map((y, i) => {
        const x0 = 1 + i * w - 0.5;
        return { x0, x1: x0 + w, y, color: x0 + w / 2 < (ps.lag ?? 0) ? C.c2 : C.c1, label: w === 1 ? `${i + 1} bars` : `${1 + i * w}\u2013${(i + 1) * w} bars` };
      });
      new BarChart(dp.host, { yFmt: (v) => (Number.isInteger(v) ? fmtNum(v, 0) : ''), valueLabel: 'Spells', vlines: isNum(ps.lag) ? [{ x: ps.lag + 0.5, label: `indicator lag \u2248 ${fixed(ps.lag, 1)}`, color: C.ink, dash: [5, 4] }] : [] }).set(bars);
    }
  }
  if (d.whipsaw) {
    const w = d.whipsaw;
    const names = { single_threshold: 'Single threshold', hysteresis: 'Hysteresis + min duration' };
    const wp = add(panel('Whipsaw \u00b7 regime switches', 's6', 'h-sm', { hint: 'same percentiles, with and without hysteresis' }));
    new BarChart(wp.host, { xLabels: w.variant.map((v) => names[v] || v), yFmt: (v) => (Number.isInteger(v) ? fmtNum(v, 0) : ''), valueLabel: 'Switches' })
      .set(w.n_switches.map((n, i) => ({ x0: i + 0.15, x1: i + 0.85, y: n, color: w.variant[i] === 'hysteresis' ? C.c3 : C.c2, label: names[w.variant[i]] || w.variant[i] })));
    const wt = add(panel('Whipsaw table', 's6', 'h-sm'));
    new DataTable(wt.host, [
      { k: 'variant', l: 'Variant', f: (v) => names[v] || v }, { k: 'n_switches', l: 'Switches', f: (v) => fmtNum(v, 0) },
      { k: 'spells', l: 'Spells', f: (v) => fmtNum(v, 0) }, { k: 'mean_spell', l: 'Mean spell', f: (v) => (isNum(v) ? fixed(v, 1) : NA) },
      { k: 'share_shorter_than_lag', l: '< lag', f: pct0 },
    ], rowsOf(w, ['variant', 'n_switches', 'spells', 'mean_spell', 'share_shorter_than_lag']));
  }

  // ---- performance by regime
  if (d.performance && d.performance.subjects.length) {
    grid.append(section('Performance by regime: returns earned under the regime known at the previous close'));
    for (const s of d.performance.subjects) {
      const sp = add(panel(`${s.name}`, 's6', 'h-sm', { hint: 'regime performance' }));
      new DataTable(sp.host, [
        { k: 'regime', l: 'Regime', f: regimeTitle }, { k: 'bars', l: 'Bars', f: (v) => fmtNum(v, 0) }, { k: 'share', l: 'Share', f: pct0 },
        { k: 'ann_return', l: 'Ann. return', f: (v) => fmtPct(v, 1), cls: (r) => tone(r.ann_return) },
        { k: 'ann_vol', l: 'Ann. vol', f: (v) => fmtPct(v, 1) },
        { k: 'sharpe', l: 'Sharpe', f: f2, cls: (r) => tone(r.sharpe) },
        { k: 'hit_rate', l: 'Hit rate', f: pct0 }, { k: 'max_drawdown', l: 'Max DD', f: (v) => fmtPct(v, 1), cls: () => 'neg' },
      ], rowsOf(s, ['regime', 'bars', 'share', 'ann_return', 'ann_vol', 'sharpe', 'hit_rate', 'max_drawdown']));
    }
  }

  // ---- four uses
  if (d.uses && d.uses.series.length) {
    grid.append(section('Four uses of regimes: filter, size, adapt, allocate (returns-level, regime lagged)'));
    const U = d.uses;
    const USE_COLORS = { base: C.ink, filter: C.c3, size: C.c1, adapt: C.c4, allocation_static: C.bench, allocation_regime: C.c2 };
    const strategies = [...new Set(U.series.map((s) => s.strategy))];
    const choose = (who) => U.series.filter((s) => who === 'all' || s.strategy === who);
    const mk = (who) => choose(who).map((s) => ({ type: 'line', x: U.t, y: arr(s.equity), color: USE_COLORS[s.use] || C.c5, label: `${s.strategy} ${s.use.replace('allocation_', 'alloc ')}`, width: s.use === 'base' ? 1.1 : 1.5, fmt: f2 }));
    const up = timePanel('Equity: four uses', 's8', 'h-lg', mk('all'), { yFmt: f2 }, 'growth of 1, gated by the regime of the previous close');
    const tbl = add(panel('Sharpe and exposure', 's4', 'h-lg', { hint: 'click header to sort' }));
    const table = new DataTable(tbl.host, [
      { k: 'key', l: 'Series', f: (v) => v.replace(/_/g, ' ') },
      { k: 'sharpe', l: 'Sharpe', f: f2, cls: (r) => tone(r.sharpe) }, { k: 'ann_return', l: 'Ann. ret', f: (v) => fmtPct(v, 1), cls: (r) => tone(r.ann_return) },
      { k: 'max_drawdown', l: 'Max DD', f: (v) => fmtPct(v, 1) }, { k: 'exposure', l: 'Exposure', f: pct0 },
    ], U.series);
    const choice = [['all', 'All series'], ...strategies.map((s) => [s, s])];
    const sel = selectEl('strategy', choice, 'all', (who) => {
      up.chart.setLayers(mk(who));
      table.setRows(choose(who));
    });
    up.p.header.append(sel);
    up.p.header.append(toggleButton('Log scale', (on) => { up.chart.opts.yLog = on; up.chart.invalidate(); }));
  }

  // ---- look-ahead
  if (d.lookahead) {
    grid.append(section('Look-ahead traps: why the causal version matters'));
    const L = d.lookahead;
    const lp = add(panel('Look-ahead comparison', 's6', 'h-md', { hint: isNum(L.label_agreement) ? `full-sample labels agree with causal on ${pct0(L.label_agreement)} of bars` : '' }));
    lp.header.append(badge('Look-ahead'));
    const rows = rowsOf(L, ['strategy', 'variant', 'label', 'look_ahead', 'sharpe', 'ann_return', 'sharpe_vs_causal']);
    const who = [...new Set(rows.map((r) => r.strategy))];
    const lc = new BarChart(lp.host, { yFmt: f2, valueLabel: 'Sharpe', legend: [[C.c3, 'causal'], [C.c7, 'look-ahead']] });
    const drawLook = (name) => {
      const sub = rows.filter((r) => r.strategy === name);
      lc.opts.xLabels = sub.map((r) => r.variant.replace('rule_', 'rule ').replace('hmm_', 'hmm ').replace(/_/g, ' '));
      lc.set(sub.map((r, i) => ({ x0: i + 0.1, x1: i + 0.9, y: isNum(r.sharpe) ? r.sharpe : 0, color: r.look_ahead ? C.c7 : C.c3, label: `${r.strategy} \u00b7 ${r.variant.replace(/_/g, ' ')}`, rows: [{ l: r.look_ahead ? 'look-ahead' : 'causal', v: f2(r.sharpe) }] })));
    };
    drawLook(who[who.length - 1]);
    lp.header.append(selectEl('strategy', who.map((s) => [s, s]), who[who.length - 1], drawLook));
    const lt = add(panel('Look-ahead table', 's6', 'h-md', { hint: L.note }));
    new DataTable(lt.host, [
      { k: 'strategy', l: 'Strategy', f: (v) => v }, { k: 'variant', l: 'Variant', f: (v) => v.replace(/_/g, ' '), cls: (r) => (r.look_ahead ? 'neg' : '') },
      { k: 'look_ahead', l: 'Look-ahead', f: (v) => (v ? 'Yes' : 'No'), cls: (r) => (r.look_ahead ? 'neg' : '') },
      { k: 'sharpe', l: 'Sharpe', f: f2 }, { k: 'sharpe_vs_causal', l: '\u0394 vs causal', f: (v) => (isNum(v) ? (v > 0 ? '+' : '') + fixed(v, 2) : NA), cls: (r) => (r.look_ahead ? 'warn' : '') },
    ], rows);
  }

  // ---- trade analysis
  if (d.trades && d.trades.strategies.length) {
    for (const tr of d.trades.strategies) {
      grid.append(section(`Trade analysis: ${tr.name}, ${tr.n} trades`));
      const inds = tr.indicators.map((c) => c.replace(/_entry$/, ''));
      const dotColor = tr.regime.map((r) => regimeColor(r));
      if (inds.length) {
        let cur = tr.indicators[0];
        const sp = add(panel('R-multiple vs indicator', 's6', 'h-md', { hint: 'indicator read at the bar before entry' }));
        const sc = new ScatterChart(sp.host, { xLabel: inds[0], yFmt: (v) => fixed(v, 1) + 'R', xFmt: (v) => fmtNum(v, 2), tip: (i) => ({ h: `trade ${i + 1} \u00b7 ${regimeTitle(tr.regime[i] || 'n/a')}`, rows: [{ l: 'R', v: f2(tr.r[i]) }, { l: inds[tr.indicators.indexOf(cur)], v: fmtNum(tr.x[cur][i], 3) }] }) });
        const draw = () => { sc.opts.xLabel = inds[tr.indicators.indexOf(cur)]; sc.set({ x: tr.x[cur].map(num), y: tr.r.map(num), color: dotColor }); };
        draw();
        sp.header.append(legend, selectEl('indicator', tr.indicators.map((c, i) => [c, inds[i]]), cur, (v) => { cur = v; draw(); }));
      }
      if (tr.binned && tr.binned.length) {
        let cur = tr.binned[0].indicator;
        const bp = add(panel('R by indicator bin', 's6', 'h-md', { hint: 'mean R with 95% bootstrap CI \u00b7 outlined = significant after Benjamini\u2013Hochberg' }));
        const bc = new BarChart(bp.host, { yFmt: (v) => fixed(v, 1) + 'R', xFmt: (v) => String(v) });
        const draw = () => {
          const rows = tr.binned.find((b) => b.indicator === cur).rows;
          bc.opts.xLabels = rows.map((r) => `${fmtNum(r.lo, 2)}\u2013${fmtNum(r.hi, 2)}`);
          bc.set(rows.map((r, i) => ({
            x0: i + 0.12, x1: i + 0.88, y: num(r.mean), lo: num(r.ci_low), hi: num(r.ci_high),
            color: r.mean >= 0 ? C.up : C.down, outline: r.significant_bh ? C.ink : null,
            label: `${cur} bin ${r.bin + 1}`,
            rows: [{ l: 'mean R', v: f2(r.mean) }, { l: '95% CI', v: `${f2(r.ci_low)} \u2026 ${f2(r.ci_high)}` }, { l: 'n', v: String(r.n) }, { l: 'BH significant', v: r.significant_bh ? 'yes' : 'no' }],
          })));
        };
        draw();
        bp.header.append(selectEl('indicator', tr.binned.map((b) => [b.indicator, b.indicator]), cur, (v) => { cur = v; draw(); }));
      }
      if (tr.heatmap) {
        const hm = tr.heatmap;
        const nx = Math.max(...hm.rows.map((r) => r.x_bin)) + 1, ny = Math.max(...hm.rows.map((r) => r.y_bin)) + 1;
        const vals = Array.from({ length: ny }, () => new Array(nx).fill(NaN));
        const xl = new Array(nx).fill(''), yl = new Array(ny).fill('');
        for (const r of hm.rows) {
          vals[r.y_bin][r.x_bin] = num(r.mean);
          xl[r.x_bin] = `${fmtNum(r.x_lo, 2)}\u2013${fmtNum(r.x_hi, 2)}`;
          yl[r.y_bin] = `${fmtNum(r.y_lo, 2)}\u2013${fmtNum(r.y_hi, 2)}`;
        }
        const hp = add(panel(`Mean R \u00b7 ${hm.y} \u00d7 ${hm.x}`, 's6', 'h-md', { hint: `rows = ${hm.y}, columns = ${hm.x} \u00b7 blank = too few trades` }));
        new MatrixChart(hp.host, { mode: 'div', fmt: (v) => fixed(v, 2), valueLabel: 'mean R', margin: { l: 90, t: 24 }, tipRows: (r, c) => [{ l: 'trades', v: String(hm.rows.find((q) => q.y_bin === r && q.x_bin === c).n) }] }).set(yl, xl, vals);
      }
      const mp = add(panel('MAE vs MFE', 's6', 'h-md', { hint: 'in units of risk \u00b7 colour = regime at entry' }));
      mp.header.append(legend);
      new ScatterChart(mp.host, { xLabel: 'MAE (R, adverse)', diag: true, yFmt: (v) => fixed(v, 1), xFmt: (v) => fixed(v, 1), tip: (i) => ({ h: `trade ${i + 1} \u00b7 ${regimeTitle(tr.regime[i] || 'n/a')}`, rows: [{ l: 'MAE', v: f2(tr.mae_r[i]) }, { l: 'MFE', v: f2(tr.mfe_r[i]) }, { l: 'R', v: f2(tr.r[i]) }] }) })
        .set({ x: tr.mae_r.map(num), y: tr.mfe_r.map(num), color: dotColor });
    }
  }

  // ---- data snooping
  if (d.snooping) {
    const sn = d.snooping;
    const sp = add(panel('Data snooping', 's6', 'h-sm', { hint: `${sn.n_bins} bins \u00d7 ${sn.n_trials} trials on pure noise` }));
    sp.host.classList.add('vq-pad');
    tileBox(sp.host, [
      ['Individual false positives', fmtPct(sn.false_positive_rate, 1)], ['Any "discovery", raw', fmtPct(sn.raw_any_rate, 0), 'neg'],
      ['Any "discovery", BH', fmtPct(sn.bh_any_rate, 0), 'pos'], ['Raw discoveries / trial', isNum(sn.raw_mean_discoveries) ? fixed(sn.raw_mean_discoveries, 2) : NA],
    ]);
    sp.host.append(el('p', { class: 'vq-note', text: 'Scan many bins and something always looks significant. Benjamini\u2013Hochberg keeps the false-discovery rate near its nominal level.' }));
  }

  // ---- validation
  if (d.validation) {
    const V = d.validation;
    grid.append(section(`Validation: ${V.indicator} filter on ${V.strategy}, out of sample only`));
    const signs = [...new Set(V.curve.sign)];
    const bestSign = V.chosen.sign;
    let curSign = signs.includes(bestSign) ? bestSign : signs[0];
    const cp = add(panel('Threshold curve', 's6', 'h-md', { hint: 'bars = raw Sharpe, line = plateau-smoothed (in-sample)' }));
    const cc = new BarChart(cp.host, { xLabels: null, xFmt: (v) => fixed(v, 2), yFmt: f2, valueLabel: 'Sharpe' });
    const drawCurve = () => {
      const idx = V.curve.q.map((q, i) => i).filter((i) => V.curve.sign[i] === curSign);
      const qs = idx.map((i) => V.curve.q[i]);
      const step = qs.length > 1 ? Math.min(...qs.slice(1).map((q, i) => q - qs[i])) : 0.05;
      cc.opts.vlines = curSign === bestSign ? [{ x: V.chosen.q, label: `chosen q = ${fixed(V.chosen.q, 2)}`, color: C.ink }] : [];
      cc.set(idx.map((i) => ({ x0: V.curve.q[i] - step * 0.42, x1: V.curve.q[i] + step * 0.42, y: num(V.curve.sharpe[i]), color: V.curve.sharpe[i] >= 0 ? C.up : C.down, label: `q = ${fixed(V.curve.q[i], 2)}`, rows: [{ l: 'raw Sharpe', v: f2(V.curve.sharpe[i]) }, { l: 'smoothed', v: f2(V.curve.smoothed[i]) }] })),
        idx.filter((i) => isNum(V.curve.smoothed[i])).map((i) => [V.curve.q[i], V.curve.smoothed[i]]));
    };
    drawCurve();
    cp.header.append(selectEl('sign', signs.map((s) => [String(s), s > 0 ? 'trade when high' : 'trade when low']), String(curSign), (v) => { curSign = Number(v); drawCurve(); }));

    const fp = add(panel('Walk-forward folds', 's6', 'h-md', { hint: V.stability ? `q std ${f3(V.stability.q_std)} \u00b7 sign agreement ${pct0(V.stability.sign_agreement)} \u00b7 ${V.stability.n_changes} changes` : '' }));
    new DataTable(fp.host, [
      { k: 'fold', l: 'Fold', f: (v) => String(v + 1) }, { k: 'oos_start', l: 'OOS from', f: fmtDate }, { k: 'oos_end', l: 'to', f: fmtDate },
      { k: 'sign', l: 'Sign', f: (v) => (v > 0 ? '+' : '\u2212') }, { k: 'q', l: 'q', f: f2 },
      { k: 'is_sharpe', l: 'IS Sharpe', f: f2 }, { k: 'oos_sharpe', l: 'OOS Sharpe', f: f2, cls: (r) => tone(r.oos_sharpe) },
    ], rowsOf(V.folds, ['fold', 'oos_start', 'oos_end', 'sign', 'q', 'is_sharpe', 'oos_sharpe']));

    const sp = new Sync();
    const ep = seriesPanel('Stitched out-of-sample equity', 's6', 'h-md', [
      { type: 'line', x: V.stitched.t, y: arr(V.stitched.unfiltered), color: C.bench, dash: [5, 4], label: 'unfiltered', fmt: f2 },
      { type: 'line', x: V.stitched.t, y: arr(V.stitched.filtered), color: C.ink, label: 'filtered', fmt: f2, width: 1.6 },
    ], { sync: sp, yFmt: f2 }, isNum(V.stitched_sharpe) ? `filtered OOS Sharpe ${f2(V.stitched_sharpe)}` : '');
    grid.append(ep.p.root);

    if (V.random) {
      const R = V.random;
      const xs = R.sharpes.filter(isNum);
      const rp = add(panel('Random-filter benchmark', 's6', 'h-md', { hint: `${R.n} random filters with the same exposure \u00b7 real beats ${isNum(R.percentile) ? fixed(R.percentile, 1) : NA}% \u00b7 p = ${f3(R.p_value)}` }));
      if (xs.length) {
        const lo = Math.min(...xs, R.real_sharpe), hi = Math.max(...xs, R.real_sharpe);
        const nb = 30, w = (hi - lo) / nb || 1, counts = new Array(nb).fill(0);
        for (const v of xs) counts[Math.min(nb - 1, Math.floor((v - lo) / w))]++;
        const bars = counts.map((y, i) => ({ x0: lo + i * w, x1: lo + (i + 1) * w, y, color: lo + (i + 0.5) * w >= R.real_sharpe ? C.c2 : C.c1, label: `Sharpe ${f2(lo + i * w)} \u2026 ${f2(lo + (i + 1) * w)}` }));
        new BarChart(rp.host, { yFmt: (v) => (Number.isInteger(v) ? fmtNum(v, 0) : ''), valueLabel: 'Random filters', xFmt: f2, vlines: [{ x: R.real_sharpe, label: `real ${f2(R.real_sharpe)}`, color: C.ink }] }).set(bars);
      }
    }
    if (V.holdout) {
      const H = V.holdout;
      const hp = add(panel('Holdout', 's6', 'h-md', { hint: H.already_evaluated ? 'recorded result of the single evaluation' : 'evaluated once, never tuned' }));
      hp.host.classList.add('vq-pad');
      tileBox(hp.host, [
        ['Holdout Sharpe', f2(H.sharpe), tone(H.sharpe)], ['Unfiltered Sharpe', f2(H.unfiltered_sharpe)],
        ['Exposure', pct0(H.exposure)], ['Switches', isNum(H.n_switches) ? fmtNum(H.n_switches, 0) : NA], ['Bars', isNum(H.n_bars) ? fmtNum(H.n_bars, 0) : NA],
        ['Filter', `${H.sign > 0 ? '+' : '\u2212'} q ${f2(H.q)}`],
      ]);
      hp.host.append(el('p', { class: 'vq-note', text: 'The filter was frozen on pre-holdout data. Re-testing a holdout until it looks good turns it into training data.' }));
    }
  }
}

// ======================================================================================
// reinforcement-learning experiment (kind = "rl")
// ======================================================================================
/** Numeric-x line chart: series [{label, color, x[], y[], width, dash, step, points}], marks [{x, y, lo, hi, color, label}]. */
class XYChart extends Chart {
  constructor(host, opts = {}) {
    super(host, Object.assign({}, opts, { margin: Object.assign({ b: 30, t: opts.legend ? 26 : 10 }, opts.margin) }));
    this.opts = opts;
    this.series = [];
    this.marks = [];
  }
  set(series, marks) { this.series = series; this.marks = marks || []; this.invalidate(); }
  draw(ctx, p) {
    let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
    const takeX = (x) => { if (Number.isFinite(x)) { if (x < x0) x0 = x; if (x > x1) x1 = x; } };
    const takeY = (y) => { if (Number.isFinite(y)) { if (y < y0) y0 = y; if (y > y1) y1 = y; } };
    for (const s of this.series) s.x.forEach((x, i) => { takeX(x); takeY(s.y[i]); if (s.lo) { takeY(s.lo[i]); takeY(s.hi[i]); } });
    for (const vl of this.opts.vlines || []) takeX(vl.x);
    for (const m of this.marks) { takeX(m.x); takeY(m.y); takeY(m.lo); takeY(m.hi); }
    for (const hl of this.opts.hlines || []) takeY(hl.y);
    if (!(x0 <= x1)) return;
    if (x0 === x1) { x0 -= 0.5; x1 += 0.5; }
    if (this.opts.xPad) { const gap = (x1 - x0) * this.opts.xPad; x0 -= gap; x1 += gap; }
    if (!(y0 <= y1)) { y0 = 0; y1 = 1; }
    const pad = (y1 - y0) * 0.08 || Math.abs(y1) * 0.05 || 1;
    y0 -= pad; y1 += pad;
    const sx = new Scale().domain(x0, x1).range(p.x, p.x + p.w);
    const sy = new Scale().domain(y0, y1).range(p.y + p.h, p.y);
    const yfmt = this.opts.yFmt || ((v) => fmtNum(v));
    const xfmt = this.opts.xFmt || ((v) => fmtNum(v, 0));
    const yt = linearTicks(y0, y1, Math.max(2, p.h / 38));
    drawYAxis(ctx, p, sy, yt.ticks, yt.step, this.opts.yFmt);
    const xt = linearTicks(x0, x1, Math.max(2, p.w / 84));
    ctx.font = font(11);
    ctx.textAlign = 'center';
    ctx.textBaseline = 'top';
    for (const t of xt.ticks) {
      const x = Math.round(sx.px(t)) + 0.5;
      ctx.strokeStyle = C.grid;
      ctx.beginPath(); ctx.moveTo(x, p.y); ctx.lineTo(x, p.y + p.h); ctx.stroke();
      ctx.fillStyle = C.axis;
      ctx.fillText(this.opts.xFmt ? this.opts.xFmt(t) : fmtAxis(t, xt.step), x, p.y + p.h + 6);
    }
    if (this.opts.xLabel) { ctx.fillStyle = C.axis; ctx.fillText(this.opts.xLabel, p.x + p.w / 2, p.y + p.h + 18); }
    ctx.save();
    ctx.beginPath(); ctx.rect(p.x, p.y, p.w, p.h); ctx.clip();
    ctx.strokeStyle = C.lineStrong;
    if (y0 < 0 && y1 > 0) { const y = Math.round(sy.px(0)) + 0.5; ctx.beginPath(); ctx.moveTo(p.x, y); ctx.lineTo(p.x + p.w, y); ctx.stroke(); }
    for (const hl of this.opts.hlines || []) {
      const y = Math.round(sy.px(hl.y)) + 0.5;
      ctx.strokeStyle = hl.color || C.bench;
      ctx.setLineDash(hl.dash || [4, 3]);
      ctx.beginPath(); ctx.moveTo(p.x, y); ctx.lineTo(p.x + p.w, y); ctx.stroke();
    }
    ctx.setLineDash([]);
    for (const vl of this.opts.vlines || []) {
      const x = Math.round(sx.px(vl.x)) + 0.5;
      ctx.strokeStyle = vl.color || C.bench;
      ctx.setLineDash(vl.dash || [4, 3]);
      ctx.beginPath(); ctx.moveTo(x, p.y); ctx.lineTo(x, p.y + p.h); ctx.stroke();
      if (vl.label) {
        ctx.setLineDash([]);
        ctx.font = font(11);
        ctx.textAlign = 'left';
        ctx.textBaseline = 'top';
        ctx.fillStyle = C.text2;
        ctx.fillText(vl.label, x + 5, p.y + 4);
      }
    }
    ctx.setLineDash([]);
    for (const s of this.series) {
      if (s.lo) {
        // confidence band: one filled strip per run of finite bounds
        ctx.fillStyle = alpha(s.color, 0.12);
        let run = [];
        const flush = () => {
          if (run.length > 1) {
            ctx.beginPath();
            run.forEach((i, k) => ctx[k ? 'lineTo' : 'moveTo'](sx.px(s.x[i]), sy.px(s.hi[i])));
            for (let k = run.length - 1; k >= 0; k--) ctx.lineTo(sx.px(s.x[run[k]]), sy.px(s.lo[run[k]]));
            ctx.closePath(); ctx.fill();
          }
          run = [];
        };
        s.x.forEach((x, i) => { if (Number.isFinite(x) && Number.isFinite(s.lo[i]) && Number.isFinite(s.hi[i])) run.push(i); else flush(); });
        flush();
      }
    }
    for (const s of this.series) {
      ctx.strokeStyle = s.color;
      ctx.lineWidth = s.width || 1.4;
      ctx.lineJoin = 'round';
      ctx.setLineDash(s.dash || []);
      let open = false, prev = NaN;
      ctx.beginPath();
      s.x.forEach((x, i) => {
        const y = s.y[i];
        if (!Number.isFinite(y) || !Number.isFinite(x)) { open = false; return; }
        if (!open) ctx.moveTo(sx.px(x), sy.px(y));
        else {
          if (s.step) ctx.lineTo(sx.px(x), sy.px(prev));
          ctx.lineTo(sx.px(x), sy.px(y));
        }
        open = true; prev = y;
      });
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.lineWidth = 1;
      if (s.points) {
        ctx.fillStyle = s.color;
        s.x.forEach((x, i) => { if (Number.isFinite(s.y[i])) { ctx.beginPath(); ctx.arc(sx.px(x), sy.px(s.y[i]), 2.2, 0, Math.PI * 2); ctx.fill(); } });
      }
    }
    const tags = [];
    for (const m of this.marks) {
      const px = Math.round(sx.px(m.x)) + 0.5;
      ctx.strokeStyle = m.color || C.c1;
      if (Number.isFinite(m.lo) && Number.isFinite(m.hi)) {
        ctx.beginPath();
        ctx.moveTo(px, sy.px(m.lo)); ctx.lineTo(px, sy.px(m.hi));
        ctx.moveTo(px - 3, sy.px(m.lo)); ctx.lineTo(px + 3, sy.px(m.lo));
        ctx.moveTo(px - 3, sy.px(m.hi)); ctx.lineTo(px + 3, sy.px(m.hi));
        ctx.stroke();
      }
      ctx.fillStyle = m.color || C.c1;
      const py = sy.px(m.y), r = m.size || 4;
      ctx.beginPath(); ctx.moveTo(px, py - r); ctx.lineTo(px + r, py); ctx.lineTo(px, py + r); ctx.lineTo(px - r, py); ctx.closePath(); ctx.fill();
      if (m.text) tags.push({ px, py, r, text: m.text, color: C.text2 });
    }
    if (tags.length) {
      // labels beside their marks, pushed apart vertically so neighbours never overprint
      ctx.font = font(11);
      ctx.textBaseline = 'middle';
      tags.sort((a, b) => a.py - b.py);
      let floor = -Infinity;
      for (const t of tags) {
        t.y = Math.max(t.py, floor + 12);
        floor = t.y;
        const w = ctx.measureText(t.text).width;
        const left = t.px + t.r + 6 + w > p.x + p.w;
        ctx.textAlign = left ? 'right' : 'left';
        ctx.fillStyle = t.color;
        ctx.fillText(t.text, t.px + (left ? -(t.r + 6) : t.r + 6), t.y);
      }
    }
    const mouse = this.mouse;
    let tip = null;
    if (mouse && mouse.x >= p.x && mouse.x <= p.x + p.w) {
      const xv = sx.inv(mouse.x);
      const gx = Math.round(mouse.x) + 0.5;
      ctx.strokeStyle = alpha(C.accent, 0.5);
      ctx.beginPath(); ctx.moveTo(gx, p.y); ctx.lineTo(gx, p.y + p.h); ctx.stroke();
      const rows = [];
      let head = null;
      for (const s of this.series) {
        if (!s.x.length || s.noTip) continue;
        const i = nearest(s.x, xv);
        if (head == null) head = (this.opts.xName || 'x') + ' ' + xfmt(s.x[i]);
        rows.push({ c: s.color, l: s.label, v: Number.isFinite(s.y[i]) ? yfmt(s.y[i]) + (s.lo && Number.isFinite(s.lo[i]) ? ` [${yfmt(s.lo[i])}, ${yfmt(s.hi[i])}]` : '') : NA });
      }
      let best = null;
      for (const m of this.marks) if (Math.abs(sx.px(m.x) - mouse.x) < 9 && (!best || Math.abs(m.x - xv) < Math.abs(best.x - xv))) best = m;
      if (best) rows.push({ c: best.color || C.c1, l: best.label || 'mark', v: yfmt(best.y) + (Number.isFinite(best.lo) ? ` [${yfmt(best.lo)}, ${yfmt(best.hi)}]` : '') });
      if (rows.length) tip = [mouse.x, mouse.y, head || '', rows];
    }
    ctx.restore();
    drawFrame(ctx, p);
    if (tip) this.showTip(...tip); else this.hideTip();
    if (this.opts.legend) drawSwatches(ctx, p, this.opts.legend);
  }
}

function quantile(sorted, q) {
  const pos = q * (sorted.length - 1), lo = Math.floor(pos), hi = Math.min(sorted.length - 1, lo + 1);
  return sorted[lo] + (pos - lo) * (sorted[hi] - sorted[lo]);
}

/** One box-and-dot column per group: groups [{label, color, values[]}]. */
class StripChart extends Chart {
  constructor(host, opts = {}) {
    super(host, Object.assign({ margin: { b: 34 } }, opts));
    this.opts = opts;
    this.groups = [];
  }
  set(groups) {
    this.groups = groups.map((g) => {
      const v = g.values.filter(isNum).sort((a, b) => a - b);
      return { ...g, v, stats: v.length ? { min: v[0], max: v[v.length - 1], q1: quantile(v, 0.25), med: quantile(v, 0.5), q3: quantile(v, 0.75), mean: v.reduce((a, b) => a + b, 0) / v.length } : null };
    });
    this.invalidate();
  }
  draw(ctx, p) {
    const G = this.groups.filter((g) => g.stats);
    if (!G.length) return;
    const lo0 = Math.min(...G.map((g) => g.stats.min)), hi0 = Math.max(...G.map((g) => g.stats.max));
    const pad = (hi0 - lo0) * 0.08 || Math.abs(hi0) * 0.05 || 1;
    const sy = new Scale().domain(lo0 - pad, hi0 + pad).range(p.y + p.h, p.y);
    const yt = linearTicks(sy.d0, sy.d1, Math.max(2, p.h / 38));
    drawYAxis(ctx, p, sy, yt.ticks, yt.step, this.opts.yFmt);
    const slot = p.w / this.groups.length;
    if (sy.d0 < 0 && sy.d1 > 0) {
      const y = Math.round(sy.px(0)) + 0.5;
      ctx.strokeStyle = C.lineStrong;
      ctx.beginPath(); ctx.moveTo(p.x, y); ctx.lineTo(p.x + p.w, y); ctx.stroke();
    }
    let hit = -1;
    const mx = this.mouse ? this.mouse.x : null;
    ctx.font = font(11);
    this.groups.forEach((g, gi) => {
      const cx = p.x + slot * (gi + 0.5);
      if (mx != null && Math.abs(mx - cx) < slot / 2) hit = gi;
      ctx.fillStyle = C.axis;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'top';
      ctx.fillText(g.label, cx, p.y + p.h + 6);
      const s = g.stats;
      if (!s) return;
      const half = Math.min(26, slot * 0.28);
      ctx.strokeStyle = g.color;
      ctx.beginPath(); ctx.moveTo(Math.round(cx) + 0.5, sy.px(s.min)); ctx.lineTo(Math.round(cx) + 0.5, sy.px(s.max)); ctx.stroke();
      ctx.fillStyle = alpha(g.color, 0.15);
      ctx.fillRect(cx - half, sy.px(s.q3), half * 2, Math.max(1, sy.px(s.q1) - sy.px(s.q3)));
      ctx.strokeRect(cx - half + 0.5, sy.px(s.q3) + 0.5, half * 2, Math.max(1, sy.px(s.q1) - sy.px(s.q3)));
      ctx.lineWidth = 2;
      ctx.beginPath(); ctx.moveTo(cx - half, sy.px(s.med)); ctx.lineTo(cx + half, sy.px(s.med)); ctx.stroke();
      ctx.lineWidth = 1;
      ctx.fillStyle = g.color;
      ctx.globalAlpha = 0.75;
      g.values.forEach((v, i) => {
        if (!isNum(v)) return;
        const jitter = (((i * 0.6180339887) % 1) - 0.5) * half * 1.6;
        ctx.beginPath(); ctx.arc(cx + jitter, sy.px(v), 2.4, 0, Math.PI * 2); ctx.fill();
      });
      ctx.globalAlpha = 1;
      ctx.fillStyle = C.ink;
      const my = sy.px(s.mean);
      ctx.beginPath(); ctx.moveTo(cx, my - 5); ctx.lineTo(cx + 5, my); ctx.lineTo(cx, my + 5); ctx.lineTo(cx - 5, my); ctx.closePath(); ctx.fill();
    });
    drawFrame(ctx, p);
    if (hit >= 0 && this.groups[hit].stats) {
      const g = this.groups[hit], s = g.stats, f = this.opts.yFmt || ((v) => fmtNum(v));
      this.showTip(this.mouse.x, this.mouse.y, g.label, [
        { l: 'episodes', v: String(g.v.length) }, { l: 'mean (\u25c7)', v: f(s.mean) }, { l: 'median', v: f(s.med) },
        { l: 'quartiles', v: `${f(s.q1)} \u2026 ${f(s.q3)}` }, { l: 'min / max', v: `${f(s.min)} / ${f(s.max)}` },
      ]);
    } else this.hideTip();
  }
}

function policyColor(names, name, ref, subject = 'agent') {
  if (name === subject) return C.ink;
  if (name === ref) return C.bench;
  const rest = names.filter((n) => n !== subject && n !== ref);
  return PALETTE[Math.max(0, rest.indexOf(name)) % PALETTE.length];
}
const fmtP = (v) => (!isNum(v) ? NA : v < 0.001 ? '<' + fixed(0.001, 3) : fixed(v, 3));
const nameOf = (names, v) => (names && Number.isInteger(v) && names[v] !== undefined ? `${v} \u00b7 ${names[v]}` : fmtNum(v));
/** Policy identifiers read in prose: `buy_and_hold` -> "buy and hold", `sma_trend` -> "SMA trend". */
const policyWords = (id) => String(id).split('_').map((w) => (/^(sma|ema|twap|vwap|hmm|ppo|dqn|cem)$/.test(w) ? w.toUpperCase() : w)).join(' ');

/**
 * How the run statement and its KPI read the agent-minus-best-baseline difference. Without a p-value (one
 * test path each, so nothing to pair) the difference is untested, not "not significant".
 */
function rlVerdict(pv, pText) {
  if (!isNum(pv)) return { said: ' is untested: one path each, no p-value.', ctx: 'untested, one path each' };
  return { said: pv < 0.05 ? ' is significant' : ' is not significant', ctx: `paired p = ${pText}` };
}

function buildRl(root, d) {
  const bestName = policyWords((((d.metrics.find((m) => m.key === 'best_baseline_return') || {}).label) || '').replace(/^[^(]*\(/, '').replace(/\)$/, ''));
  const pv = mv(d, 'p_value');
  const verdict = rlVerdict(pv, fmtP(pv));
  root.append(header(d, { statement: ['The agent returned ', b(fmtNum(mv(d, 'agent_return'))), ' per test episode against ', b(fmtNum(mv(d, 'best_baseline_return'))), ` for the best baseline${bestName ? ' (' + bestName + ')' : ''}; the difference of `,
    b(signedNum(mv(d, 'diff_vs_best'))), verdict.said, ...(isNum(pv) ? [' (paired p = ', b(fmtP(pv)), ').'] : [])] }));
  root.append(kpiFromMetrics(d.metrics, [
    { key: 'agent_return', ctx: (m, by) => `best baseline${bestName ? ' ' + bestName : ''} ${fmtNum(by.best_baseline_return && by.best_baseline_return.value)}`, also: ['best_baseline_return'] },
    { key: 'diff_vs_best', signed: true, ctx: () => verdict.ctx, also: ['p_value'] },
    { key: 'baselines_beaten', ctx: () => 'on mean test return' },
    { key: 'test_episodes', ctx: (m, by) => `${fmtMetric(by.train_episodes && by.train_episodes.value, 'int')} training episodes`, also: ['train_episodes'] },
  ]));
  const grid = el('div', { class: 'vq-grid' });
  root.append(grid);
  notesRow(grid, d.warnings);
  const add = (p) => { grid.append(p.root); return p; };
  const names = d.evaluation.policies, ref = d.evaluation.reference;
  const color = (n) => policyColor(names, n, ref);
  const policyLegend = legendRow(names.map((n) => [color(n), n]));

  // ---- learning curve first, so a chart opens the page in a narrow column too
  if (d.learning) {
    const L = d.learning;
    const lp = add(panel('Learning curve', 's7', 'h-lg', { hint: `smoothed over ${L.window} episodes` }));
    const x = L.episode.map((e) => e + 1);
    const chart = new XYChart(lp.host, {
      xName: 'episode', xLabel: 'training episode', legend: [[C.bench, 'episode return'], [C.ink, 'smoothed'], ...(L.valid_episode.length ? [[C.c1, 'greedy evaluation on training data']] : [])],
    });
    chart.set([
      { label: 'episode return', color: C.bench, x, y: arr(L.reward), width: 1 },
      { label: 'smoothed', color: C.ink, x, y: arr(L.reward_smoothed), width: 2 },
    ], L.valid_episode.map((e, i) => ({ x: e + 1, y: L.valid_return[i], lo: L.valid_low ? L.valid_low[i] : null, hi: L.valid_high ? L.valid_high[i] : null, color: C.c1, label: 'greedy, train data' })));
  }

  // ---- environment card
  const ec = add(panel('Environment', d.learning ? 's5' : 's12', '', { hint: d.env.id }));
  ec.host.classList.add('vq-pad');
  ec.host.append(el('p', { class: 'vq-note', text: d.env.summary || '' }));
  ec.host.append(el('p', { class: 'vq-note', text: `Observation (${d.env.observation.size}): ${d.env.observation.names.join(', ')}` }));
  const act = d.env.action;
  const isBox = act.type === 'box';
  const actRows = act.names.map((name, i) => ({ i, name, range: isBox ? `[${act.low[i] == null ? '-\u221e' : fmtNum(act.low[i])}, ${act.high[i] == null ? '\u221e' : fmtNum(act.high[i])}]` : '' }));
  const tableHost = el('div', { class: 'vq-tbl', style: `height:${Math.min(220, 32 + 24 * Math.max(2, actRows.length))}px` });
  ec.host.append(el('p', { class: 'vq-note', text: isBox ? `Continuous action, ${actRows.length} dimension(s):` : `Discrete actions (${actRows.length}):` }), tableHost);
  new DataTable(tableHost, [{ k: 'i', l: isBox ? 'Dim' : '#', f: (v) => String(v) }, { k: 'name', l: 'Name', f: (v) => v }, ...(isBox ? [{ k: 'range', l: 'Range', f: (v) => v }] : [])], actRows);
  ec.host.append(el('p', { class: 'vq-note', text: d.env.reward }));
  if (d.env.split) ec.host.append(el('p', { class: 'vq-note', text: `Train: decisions up to ${(d.env.split.train_last_bar || d.env.split.train_end).slice(0, 10)} \u00b7 test: decisions from ${(d.env.split.test_first_bar || d.env.split.test_start).slice(0, 10)}. The agent never sees the test period while training.` }));
  else ec.host.append(el('p', { class: 'vq-note', text: 'Train, validation and test use disjoint simulated episode-seed ranges.' }));
  if (d.env.wrappers && d.env.wrappers.length) ec.host.append(el('p', { class: 'vq-note', text: 'Wrappers: ' + d.env.wrappers.map((w) => Object.entries(w).map(([k, v]) => (k === 'name' ? v : `${k}=${v}`)).join(' ')).join(' \u2192 ') }));
  const params = Object.entries(d.agent.params).filter(([k]) => k !== 'seed').map(([k, v]) => `${k}=${v === null ? 'default' : typeof v === 'number' ? fmtNum(v) : v}`);
  ec.host.append(el('p', { class: 'vq-note' }, el('span', { text: 'Agent' }), ` ${d.agent.name}${params.length ? ' \u00b7 ' + params.join(' \u00b7 ') : ''}`));

  // ---- out-of-sample comparison
  grid.append(section('Out of sample: same test episodes for every policy'));
  const E = d.evaluation;
  const cp = add(panel('Mean test return', 's6', 'h-md', { hint: `${E.episodes} episodes \u00b7 bars = mean, whiskers = 95% bootstrap CI \u00b7 dashed = ${ref}` }));
  const bars = names.map((n, i) => ({
    x0: i - 0.35, x1: i + 0.35, y: E.mean[i], lo: E.ci_low[i], hi: E.ci_high[i], color: color(n), label: n,
    rows: [{ l: 'mean return', v: fmtNum(E.mean[i]) }, { l: '95% CI', v: `${fmtNum(E.ci_low[i])} \u2026 ${fmtNum(E.ci_high[i])}` }],
  }));
  new BarChart(cp.host, { xLabels: names, yFmt: (v) => fmtNum(v), hlines: [{ y: E.mean[names.indexOf(ref)], color: C.bench }] }).set(bars);
  const dp = add(panel('Per-episode test returns', 's6', 'h-md', { hint: 'box = quartiles \u00b7 line = median \u00b7 \u25c7 = mean \u00b7 dot = episode' }));
  new StripChart(dp.host, { yFmt: (v) => fmtNum(v) }).set(names.map((n, i) => ({ label: n, color: color(n), values: E.returns[i] })));

  // ---- one test episode
  grid.append(section('One test episode: every policy on the same seed ' + d.rollout.seed));
  const R = d.rollout;
  const hasEquity = R.series.every((s) => s.equity);
  let mode = 'cumulative';
  const rp = add(panel('Cumulative reward', 's12', 'h-md', { hint: 'decision step on the x axis' }));
  rp.header.append(policyLegend);
  const rc = new XYChart(rp.host, { xName: 'step', xLabel: 'decision step' });
  const drawRoll = () => {
    rc.set(R.series.map((s) => ({ label: s.policy, color: color(s.policy), x: s.step, y: arr(mode === 'equity' ? s.equity : s.cumulative), width: s.policy === 'agent' ? 2.2 : 1.2, dash: s.policy === ref ? [5, 4] : null })));
  };
  if (hasEquity) rp.header.append(toggleButton('Show equity', (on) => { mode = on ? 'equity' : 'cumulative'; rp.root.querySelector('.vq-ptitle').textContent = on ? 'Equity' : 'Cumulative reward'; drawRoll(); }));
  drawRoll();
  const hasState = R.series.some((s) => s.state);
  const hasAction = R.series.some((s) => s.action) && !!R.action_names;
  if (hasState || hasAction) {
    let view = hasState ? 'state' : 'action';
    const sp = add(panel(hasState ? R.state_label : 'Agent action', 's12', 'h-sm', { hint: 'same episode' }));
    const sc = new XYChart(sp.host, { xName: 'step', xLabel: 'decision step', margin: { l: view === 'action' ? 104 : 58 } });
    const drawState = () => {
      sc.opts.yFmt = view === 'action' ? (v) => nameOf(R.action_names, v) : null;
      if (view === 'action') {
        const a = R.series.find((s) => s.policy === 'agent');
        sc.set([{ label: 'agent action', color: color('agent'), x: a.step, y: arr(a.action), width: 1.2, step: true, points: true }]);
      } else sc.set(R.series.filter((s) => s.state).map((s) => ({ label: s.policy, color: color(s.policy), x: s.step, y: arr(s.state), width: s.policy === 'agent' ? 2.2 : 1.2, step: true })));
      sp.root.querySelector('.vq-ptitle').textContent = view === 'action' ? 'Agent action' : R.state_label;
    };
    if (hasState && hasAction) sp.header.append(toggleButton('Show agent actions', (on) => { view = on ? 'action' : 'state'; sc.m.l = on ? 104 : 58; sc.resize(); drawState(); }));
    drawState();
  }

  // ---- action distribution
  const A = d.actions;
  const ap = add(panel('Action distribution', 's12', 'h-md', { hint: 'share of all test-episode decisions' }));
  const others = A.policies.filter((p) => p.name !== 'agent');
  const agentShare = A.policies.find((p) => p.name === 'agent');
  let other = others.find((p) => p.name === ref) || others[0];
  const ac = new BarChart(ap.host, { yFmt: (v) => fmtPct(v, 0), valueLabel: 'share' });
  const drawActions = () => {
    const b = [];
    A.labels.forEach((label, i) => {
      b.push({ x0: i, x1: i + 0.45, y: agentShare.share[i], color: color('agent'), label, series: 'agent' });
      if (other) b.push({ x0: i + 0.5, x1: i + 0.95, y: other.share[i], color: color(other.name), label, series: other.name });
    });
    ac.opts.xTicks = A.labels.map((l, i) => [i + 0.475, l]);
    ac.opts.legend = [[color('agent'), 'agent'], ...(other ? [[color(other.name), other.name]] : [])];
    ac.set(b);
  };
  if (others.length) ap.header.append(selectEl('Compare with', others.map((p) => [p.name, p.name]), other.name, (v) => { other = others.find((p) => p.name === v); drawActions(); }));
  drawActions();

  // ---- table
  grid.append(section('Comparison table'));
  const tp = add(panel('Policies', 's12', 'h-sm', { hint: `paired differences on identical episodes \u00b7 reference ${ref}` }));
  const C2 = d.comparison;
  const rows = rowsOf(C2, ['policy', 'kind', 'mean_return', 'ci_low', 'ci_high', 'diff_mean', 'diff_pvalue', 'agent_diff_mean', 'agent_diff_pvalue', 'agent_beats']);
  const sign = (v) => (isNum(v) ? (v > 0 ? 'pos' : v < 0 ? 'neg' : '') : '');
  new DataTable(tp.host, [
    { k: 'policy', l: 'Policy', f: (v) => v }, { k: 'kind', l: 'Kind', f: (v) => v },
    { k: 'mean_return', l: 'Mean return', f: (v) => fmtNum(v), cls: (r) => sign(r.mean_return) },
    { k: 'ci_low', l: 'CI low', f: (v) => fmtNum(v) }, { k: 'ci_high', l: 'CI high', f: (v) => fmtNum(v) },
    { k: 'diff_mean', l: `Diff vs ${ref}`, f: (v) => (isNum(v) ? fmtNum(v) : NA), cls: (r) => sign(r.diff_mean) },
    { k: 'diff_pvalue', l: 'p', f: fmtP },
    { k: 'agent_diff_mean', l: 'Agent \u2212 policy', f: (v) => (isNum(v) ? fmtNum(v) : NA), cls: (r) => sign(r.agent_diff_mean) },
    { k: 'agent_diff_pvalue', l: 'p', f: fmtP },
    { k: 'agent_beats', l: 'Agent beats', f: (v) => (v === true ? 'yes' : v === false ? 'no' : NA), cls: (r) => (r.agent_beats === true ? 'pos' : r.agent_beats === false ? 'warn' : '') },
  ], rows);
  root.append(el('p', { class: 'vq-note', text: 'Simulation on synthetic or caller-supplied data: not evidence of tradable performance. p-values are two-sided paired bootstrap tests on episode returns; "beats" needs a positive mean difference and p < 0.05.' }));
}

// ======================================================================================
// portfolio dashboard (kind = "portfolio")
// ======================================================================================
const SVGNS = 'http:/' + '/www.w3.org/2000/svg'; // an XML namespace id, never fetched; split so the page holds no URL literal
function svg(tag, attrs, ...kids) {
  const node = document.createElementNS(SVGNS, tag);
  for (const [k, v] of Object.entries(attrs || {})) if (v != null) node.setAttribute(k, v);
  for (const kid of kids) if (kid != null) node.append(kid instanceof Node ? kid : document.createTextNode(String(kid)));
  return node;
}
const shortName = (s) => (String(s).includes(':') ? String(s).split(':').slice(1).join(':') : String(s));
const optTitle = (n) => String(n).replace(/_/g, ' ');
const fmtDec = (s) => Number(s).toLocaleString(numberLocale(), { maximumFractionDigits: 8 });

/** Clustered bars: one group per category, one bar per series; series = [{name, color, values}]. */
function groupedBars(cats, series, fmt) {
  const gap = 0.14, w = (1 - 2 * gap) / series.length, bars = [];
  cats.forEach((cat, i) => series.forEach((s, j) => bars.push({
    x0: i + gap + j * w + w * 0.05, x1: i + gap + (j + 1) * w - w * 0.05, y: s.values[i], color: s.color, label: cat,
    rows: [{ c: s.color, l: optTitle(s.name), v: fmt(s.values[i]) }],
  })));
  return bars;
}

/** One stacked column per category; segs = [{label, color, values[]}], negative values stack downwards. */
class StackedBars extends Chart {
  constructor(host, opts = {}) {
    super(host, Object.assign({ margin: { t: 30, b: 28 } }, opts));
    this.opts = opts;
    this.cats = [];
    this.segs = [];
  }
  set(cats, segs) { this.cats = cats; this.segs = segs; this.invalidate(); }
  draw(ctx, p) {
    const n = this.cats.length;
    if (!n) return;
    let hi = 0, lo = 0;
    for (let i = 0; i < n; i++) {
      let pos = 0, neg = 0;
      for (const s of this.segs) { const v = s.values[i]; if (v >= 0) pos += v; else neg += v; }
      hi = Math.max(hi, pos); lo = Math.min(lo, neg);
    }
    const pad = (hi - lo) * 0.06 || 0.05;
    const sy = new Scale().domain(lo < 0 ? lo - pad : 0, hi + pad).range(p.y + p.h, p.y);
    const fmt = this.opts.yFmt || ((v) => fmtNum(v));
    const yt = linearTicks(sy.d0, sy.d1, Math.max(2, p.h / 38));
    drawYAxis(ctx, p, sy, yt.ticks, yt.step, this.opts.yFmt);
    const slot = p.w / n, bw = Math.min(slot * 0.6, 96);
    const mx = this.mouse ? this.mouse.x : null;
    let hit = -1;
    ctx.font = font(11);
    ctx.textBaseline = 'middle';
    for (let i = 0; i < n; i++) {
      const cx = p.x + slot * (i + 0.5);
      const hot = mx != null && Math.abs(mx - cx) < slot / 2;
      if (hot) hit = i;
      let pos = 0, neg = 0;
      for (const s of this.segs) {
        const v = s.values[i];
        const a = v >= 0 ? pos : neg, b = a + v;
        if (v >= 0) pos = b; else neg = b;
        const yTop = sy.px(Math.max(a, b)), yBot = sy.px(Math.min(a, b));
        ctx.globalAlpha = hot ? 1 : 0.85;
        ctx.fillStyle = s.color;
        ctx.fillRect(cx - bw / 2, yTop, bw, Math.max(0.5, yBot - yTop));
        ctx.globalAlpha = 1;
        if (yBot - yTop >= 15) {
          ctx.fillStyle = inkOn(s.color);
          ctx.textAlign = 'center';
          ctx.fillText(fmt(v), cx, (yTop + yBot) / 2 + 0.5);
        }
      }
      ctx.fillStyle = C.axis;
      ctx.textAlign = 'center';
      ctx.textBaseline = 'top';
      ctx.fillText(this.cats[i], cx, p.y + p.h + 8);
      ctx.textBaseline = 'middle';
    }
    if (sy.d0 < 0) {
      ctx.strokeStyle = C.lineStrong;
      const y0 = Math.round(sy.px(0)) + 0.5;
      ctx.beginPath(); ctx.moveTo(p.x, y0); ctx.lineTo(p.x + p.w, y0); ctx.stroke();
    }
    drawFrame(ctx, p);
    drawSwatches(ctx, p, this.segs.map((s) => [s.color, s.label]));
    if (hit >= 0) this.showTip(this.mouse.x, this.mouse.y, this.cats[hit], this.segs.map((s) => ({ c: s.color, l: s.label, v: fmt(s.values[hit]) })));
    else this.hideTip();
  }
}

function buildPortfolio(root, d) {
  const best = d.portfolios.reduce((a, q) => (q.sharpe > a.sharpe ? q : a), d.portfolios[0]);
  const calm = d.portfolios.reduce((a, q) => (q.volatility < a.volatility ? q : a), d.portfolios[0]);
  root.append(header(d, { statement: ['In sample, ', b(optTitle(best.name)), ' has the highest Sharpe ratio (', b(fmtNum(best.sharpe, 2)), ') and ', b(optTitle(calm.name)), ' the lowest volatility (', b(fmtPct(calm.volatility)), ') across ', b(String(d.assets.length)), ' assets.'] }));
  root.append(kpiFromMetrics(d.metrics, [
    { key: 'best_sharpe', ctx: () => `${optTitle(best.name)}, in sample` },
    { key: 'min_volatility', ctx: () => `${optTitle(calm.name)}, annualised` },
    { key: 'mean_corr', ctx: () => 'average pairwise correlation' },
    { key: 'assets', ctx: (m, by) => `${fmtMetric(by.observations && by.observations.value, 'int')} periods`, also: ['observations'] },
  ]));
  const grid = el('div', { class: 'vq-grid' });
  root.append(grid);
  notesRow(grid, d.warnings);
  const add = (p) => { grid.append(p.root); return p; };
  const names = d.portfolios.map((p) => p.name);
  const color = (n) => PALETTE[Math.max(0, names.indexOf(n)) % PALETTE.length];
  const assets = d.assets.map((a) => a.name);
  const pct0 = (v) => fmtPct(v, 0), pct1 = (v) => fmtPct(v, 1);

  // ---- efficient frontier with the chosen portfolios
  const fp = add(panel('Efficient frontier', 's7', 'h-md', { hint: `annualised \u00b7 ${d.covariance.replace(/_/g, ' ')} covariance \u00b7 \u25c6 = optimiser portfolios, grey = single assets` }));
  const fx = new XYChart(fp.host, { xName: 'volatility', xLabel: 'annualised volatility', xFmt: pct1, yFmt: pct1, xPad: 0.07, legend: [[C.bench, 'efficient frontier'], ...d.portfolios.map((q) => [color(q.name), optTitle(q.name)])] });
  fx.set(
    [{ label: 'frontier', color: C.bench, dash: [5, 4], x: d.frontier.volatility, y: d.frontier.return, width: 2, noTip: true }],
    [
      ...d.assets.map((a) => ({ x: a.volatility, y: a.expected_return, color: C.bench, size: 3, text: a.name, label: `${a.name} \u00b7 vol ${fmtPct(a.volatility, 1)}` })),
      ...d.portfolios.map((q) => ({ x: q.volatility, y: q.expected_return, color: color(q.name), label: `${optTitle(q.name)} \u00b7 vol ${fmtPct(q.volatility, 1)}` })),
    ],
  );

  // ---- correlation heatmap in hierarchical-clustering order
  const C0 = d.correlation;
  const cp = add(panel('Correlation', 's5', 'h-md', { hint: 'assets in hierarchical-clustering (HRP) order' }));
  new MatrixChart(cp.host, { mode: 'div', vmax: 1, pos: hex(C.c1), neg: hex(C.c2), fmt: (v) => fixed(v, 2), valueLabel: 'Correlation', margin: { l: 72, t: 22, b: 6 } })
    .set(C0.assets, C0.assets, C0.matrix);

  // ---- weights and risk contributions per optimiser
  const series = (key) => d.portfolios.map((q) => ({ name: q.name, color: color(q.name), values: q[key] }));
  const legend = names.map((n) => [color(n), optTitle(n)]);
  const wp = add(panel('Weights by optimiser', 's7', 'h-md', { hint: 'share of capital' }));
  new BarChart(wp.host, { xTicks: assets.map((a, i) => [i + 0.5, a]), yFmt: pct0, legend, valueLabel: 'Weight' }).set(groupedBars(assets, series('weights'), pct1));
  const rp = add(panel('Risk contributions', 's5', 'h-md', { hint: `share of portfolio volatility \u00b7 dashed = equal risk (${pct1(1 / assets.length)})` }));
  new BarChart(rp.host, { xTicks: assets.map((a, i) => [i + 0.5, a]), yFmt: pct0, hlines: [{ y: 1 / assets.length, color: C.bench }], valueLabel: 'Risk share' })
    .set(groupedBars(assets, series('risk_contributions'), pct1));

  // ---- factor risk decomposition
  const F = d.factor;
  if (F) {
    const dp = add(panel('Factor risk decomposition', 's7', 'h-md', { hint: `share of model variance \u00b7 ${F.observations} observations` }));
    const segs = F.factors.map((f, k) => ({ label: f, color: PALETTE[(k + 1) % PALETTE.length], values: F.portfolios.map((q) => q.factor_contributions[k]) }));
    segs.push({ label: 'specific', color: C.bench, values: F.portfolios.map((q) => q.specific_share) });
    new StackedBars(dp.host, { yFmt: pct0 }).set(F.portfolios.map((q) => optTitle(q.name)), segs);
    const ep = add(panel('Factor exposures', 's5', 'h-md', { hint: 'time-series OLS betas per asset' }));
    new MatrixChart(ep.host, {
      mode: 'div', pos: hex(C.c1), neg: hex(C.c2), fmt: (v) => fixed(v, 2), valueLabel: 'Beta', margin: { l: 72, t: 22, b: 6 },
      tipRows: (r) => [{ l: 'R\u00b2', v: fixed(F.r_squared[r], 2) }],
    }).set(F.assets, F.factors, F.exposures);
  }

  // ---- summary table
  const tp = add(panel('Portfolios', 's12', d.portfolios.length <= 4 ? 'h-sm' : 'h-md', { hint: `annualised with ${d.periods_per_year} periods \u00b7 risk-free ${fmtPct(d.risk_free, 2)}` }));
  const rows = d.portfolios.map((q) => {
    const top = q.weights.reduce((best, w, i) => (w > q.weights[best] ? i : best), 0);
    return { ...q, top: `${assets[top]} ${pct1(q.weights[top])}`, converged: q.converged ? 'yes' : 'no' };
  });
  new DataTable(tp.host, [
    { k: 'name', l: 'Optimiser', f: optTitle },
    { k: 'expected_return', l: 'Expected return', f: (v) => fmtPct(v, 2), cls: (r) => sgn(r.expected_return) },
    { k: 'volatility', l: 'Volatility', f: (v) => fmtPct(v, 2) },
    { k: 'sharpe', l: 'Sharpe', f: (v) => (isNum(v) ? fixed(v, 2) : NA), cls: (r) => sgn(r.sharpe) },
    { k: 'effective_n', l: 'Effective N', f: (v) => (isNum(v) ? fixed(v, 1) : NA) },
    { k: 'top', l: 'Largest weight', f: (v) => v },
    { k: 'converged', l: 'Converged', f: (v) => v },
  ], rows);
  root.append(el('p', { class: 'vq-note', text: 'Optimiser weights are fitted in sample on the supplied returns: they are not forecasts. Expected returns are sample means; volatility and returns are annualised.' }));
}

// ======================================================================================
// runtime dashboard (kind = "runtime"): a trading-node run
// ======================================================================================
const orderColor = (s) => ORDER_COLORS[s] || C.bench;

/** Vertical lines at x[]; with labels they are dashed full-height flags, without they are short ticks on the floor. */
PAINT.vmarks = (ctx, L, c) => {
  const { sx, p } = c;
  ctx.save();
  ctx.strokeStyle = L.color;
  ctx.fillStyle = L.color;
  ctx.font = font(11);
  ctx.textBaseline = 'top';
  L.x.forEach((t, i) => {
    const px = Math.round(sx.px(t)) + 0.5;
    if (px < p.x || px > p.x + p.w) return;
    ctx.beginPath();
    if (L.names && L.names[i]) {
      ctx.setLineDash([5, 3]);
      ctx.moveTo(px, p.y); ctx.lineTo(px, p.y + p.h);
      ctx.stroke();
      ctx.setLineDash([]);
      const right = px > p.x + p.w * 0.6;
      ctx.textAlign = right ? 'right' : 'left';
      ctx.fillText(L.names[i], px + (right ? -5 : 5), p.y + 20);
    } else {
      ctx.moveTo(px, p.y + p.h); ctx.lineTo(px, p.y + p.h - 7);
      ctx.stroke();
    }
  });
  ctx.restore();
};

function buildRuntime(root, d) {
  const status = el('span', { class: 'vq-status' }, el('i', { class: 'vq-dot ' + (d.run.killed ? 'bad' : 'ok') }), d.run.killed ? 'kill switch armed' : 'kill switch idle');
  const total = mv(d, 'total_return');
  root.append(header(d, { right: status, statement: ['Ended at ', b(fmtNum(mv(d, 'final_equity'))), ` ${d.run.currency || ''}`.trimEnd(), isNum(total) ? ` (${total < 0 ? 'down' : 'up'} ${fmtPct(Math.abs(total))})` : '', '; ', b(fmtNum(mv(d, 'orders'), 0)), ' orders, ',
    b(fmtNum(mv(d, 'fills'), 0)), ' filled and ', b(fmtNum(mv(d, 'rejected'), 0)), ' rejected', d.run.killed ? '; the kill switch armed.' : '.'] }));
  root.append(kpiFromMetrics(d.metrics, [
    { key: 'final_equity', ctx: () => d.run.currency || 'account currency' },
    { key: 'total_return', signed: true, ctx: () => 'over the run' },
    { key: 'max_drawdown', ctx: () => 'deepest peak-to-trough fall' },
    { key: 'rejected', ctx: (m, by) => `of ${fmtMetric(by.orders && by.orders.value, 'int')} orders`, also: ['orders'] },
  ]));
  const grid = el('div', { class: 'vq-grid' });
  root.append(grid);
  notesRow(grid, d.warnings);
  const add = (p) => { grid.append(p.root); return p; };
  const sync = new Sync();
  const timePanel = (title, span, height, layers, opts, hint, actions) => {
    const p = panel(title, span, height, { hint, actions });
    const chart = new TimeChart(p.host, Object.assign({ sync }, opts));
    chart.setLayers(layers);
    grid.append(p.root);
    return { p, chart };
  };
  const inst = d.instruments.map(shortName);
  const O = d.orders, F = d.fills, EQ = d.equity;
  const kills = d.events.filter((e) => e.kind === 'kill');
  const rejects = d.events.filter((e) => e.kind === 'reject');

  // ---- equity with kill switch and rejections
  const eqLayers = [
    { type: 'hline', y: EQ.value[0], color: C.bench },
    { type: 'line', x: EQ.t, y: EQ.value, color: C.ink, label: 'equity', width: 1.5 },
  ];
  if (rejects.length) eqLayers.push({ type: 'vmarks', x: rejects.map((e) => e.t), color: alpha(C.down, 0.6), noscale: true, noTip: true });
  if (kills.length) eqLayers.push({ type: 'vmarks', x: kills.map((e) => e.t), names: kills.map(() => 'Kill switch'), color: C.down, noscale: true, noTip: true });
  const eqHint = [d.run.currency, kills.length ? 'dashed = kill switch' : null, rejects.length ? 'ticks = rejected orders' : null].filter(Boolean).join(' \u00b7 ');
  timePanel('Equity', 's8', 'h-md', eqLayers, { yFmt: (v) => fmtNum(v) }, eqHint);

  // ---- final order states
  const sp = add(panel('Orders by final state', 's4', 'h-md', { hint: `${O.id.length} orders` }));
  const present = d.order_states.states.map((s, i) => [s, d.order_states.counts[i]]).filter(([, n]) => n > 0);
  new BarChart(sp.host, { xLabels: present.map(([s]) => optTitle(s)), yFmt: (v) => (Number.isInteger(v) ? fmtNum(v, 0) : ''), valueLabel: 'Orders' })
    .set(present.map(([s, n], i) => ({ x0: i + 0.12, x1: i + 0.88, y: n, color: orderColor(s), label: optTitle(s) })));

  // ---- order events over time, stacked by state
  const OE = d.order_events;
  if (OE.t.length) {
    const t0 = Math.min(...OE.t), t1 = Math.max(...OE.t);
    const buckets = 48, width = (t1 - t0) / buckets || 1;
    // one empty bucket on each side keeps the outer bars inside the plot
    const x = Array.from({ length: buckets + 2 }, (_, k) => t0 + (k - 0.5) * width);
    const states = d.order_states.states.filter((s) => OE.state.includes(s));
    const counts = Object.fromEntries(states.map((s) => [s, new Array(buckets + 2).fill(0)]));
    OE.t.forEach((t, i) => { counts[OE.state[i]][Math.min(buckets - 1, Math.floor((t - t0) / width)) + 1]++; });
    timePanel('Order events by state', 's6', 'h-sm', [
      { type: 'stack', bars: true, x, series: states.map((s) => ({ label: optTitle(s), color: orderColor(s), y: counts[s] })), fmt: (v) => fmtNum(v, 0) },
    ], { yFmt: (v) => fmtNum(v, 0), yPad: 0.13 }, `${buckets} time buckets \u00b7 each state transition counted once`);
  }

  // ---- fills on price
  const priced = new Map(d.prices.series.map((s) => [s.instrument, s]));
  const traded = d.instruments.map((_, i) => i).filter((i) => priced.has(i) || F.instrument.includes(i));
  if (traded.length) {
    const counts = traded.map((i) => F.instrument.filter((j) => j === i).length);
    let pick = traded[counts.indexOf(Math.max(...counts))];
    const layersFor = (i) => {
      const sel = F.t.map((_, k) => k).filter((k) => F.instrument[k] === i);
      const s = priced.get(i);
      return [
        ...(s ? [{ type: 'line', x: s.t, y: s.price, color: C.ink, label: d.prices.source === 'supplied' ? 'price' : 'fill price', width: 1.3 }] : []),
        { type: 'markers', x: sel.map((k) => F.t[k]), y: sel.map((k) => F.price[k]), side: sel.map((k) => F.side[k]) },
      ];
    };
    const picker = selectEl('instrument', traded.map((i) => [String(i), inst[i]]), String(pick), (v) => { pick = Number(v); fillChart.chart.setLayers(layersFor(pick)); });
    const fillChart = timePanel('Fills on price', 's6', 'h-sm', layersFor(pick), { yFmt: (v) => fmtNum(v) }, '\u25b2 buy \u00b7 \u25bc sell', [picker]);
  }

  // ---- positions over time (rebuilt from fills)
  if (d.positions.series.length) {
    const tEnd = EQ.t.length ? EQ.t[EQ.t.length - 1] : d.positions.t[d.positions.t.length - 1];
    const x = [...d.positions.t, tEnd];
    timePanel('Positions', 's6', 'h-sm', [
      { type: 'hline', y: 0 },
      ...d.positions.series.map((s) => ({ type: 'step', x, y: [...s.quantity, s.quantity[s.quantity.length - 1]], color: PALETTE[s.instrument % PALETTE.length], label: inst[s.instrument], width: 1.5 })),
    ], { yFmt: (v) => fmtNum(v), yPad: 0.13 }, 'signed quantity, rebuilt from fills');
  }

  // ---- latency (only when the venue acknowledged orders after submission)
  const hasLatency = !!(d.latency && d.latency.ack_ms.length);
  if (hasLatency) {
    const ack = d.latency.ack_ms.slice().sort((a, b) => a - b);
    const fill = d.latency.fill_ms.slice().sort((a, b) => a - b);
    const ms = (v) => (v < 1e3 ? `${fmtNum(v)} ms` : v < 6e4 ? `${fixed((v / 1e3), v < 1e4 ? 2 : 1)} s` : v < 3.6e6 ? `${fixed((v / 6e4), 1)} min` : v < 8.64e7 ? `${fixed((v / 3.6e6), 1)} h` : `${fixed((v / 8.64e7), 1)} d`);
    const lp = add(panel('Acknowledgement latency', 's6', 'h-sm', { hint: `median ${ms(quantile(ack, 0.5))} \u00b7 p95 ${ms(quantile(ack, 0.95))}${fill.length ? ` \u00b7 median time to first fill ${ms(quantile(fill, 0.5))}` : ''}` }));
    const flat = ack[ack.length - 1] - ack[0] < 1e-9; // every order waited the same: one bar, not 24 empty bins
    new BarChart(lp.host, flat ? { xLabels: [ms(ack[0])], yFmt: (v) => fmtNum(v, 0), valueLabel: 'Orders' } : { xFmt: ms, yFmt: (v) => fmtNum(v, 0), valueLabel: 'Orders' })
      .set(flat ? [{ x0: 0.2, x1: 0.8, y: ack.length, color: C.c1, label: ms(ack[0]) }] : binBars(ack, 24, () => C.c1, (a, b) => `${ms(a)} \u2026 ${ms(b)}`));
  }

  // ---- risk events
  const ep = add(panel('Risk and operational events', hasLatency ? 's12' : 's6', 'h-sm', { hint: `${kills.length} kill switch \u00b7 ${rejects.length} rejected orders \u00b7 ${d.events.length - kills.length - rejects.length} other` }));
  new DataTable(ep.host, [
    { k: 't', l: 'Time (UTC)', f: (v) => fmtDateTime(v) },
    { k: 'kind', l: 'Kind', f: (v) => v, cls: (r) => (r.kind === 'kill' ? 'neg' : 'warn') },
    { k: 'message', l: 'Message', f: (v) => v, cls: () => 'wide' },
  ], d.events, { sortKey: 't' });

  // ---- orders
  const op = add(panel('Orders', 's12', 'h-lg', { hint: 'click a column to sort' }));
  const rows = O.id.map((id, i) => ({
    id, instrument: inst[O.instrument[i]], side: O.side[i], type: O.type[i], quantity: O.quantity[i], price: O.price[i],
    t: O.t_submit[i], state: O.state[i], filled: O.filled[i], reason: O.reason[i],
  }));
  new DataTable(op.host, [
    { k: 't', l: 'Submitted (UTC)', f: (v) => fmtDateTime(v) }, { k: 'id', l: 'Order', f: (v) => v },
    { k: 'instrument', l: 'Instrument', f: (v) => v }, { k: 'side', l: 'Side', f: cap, cls: (r) => r.side },
    { k: 'type', l: 'Type', f: (v) => v }, { k: 'quantity', l: 'Quantity', f: (v) => fmtNum(v) },
    { k: 'price', l: 'Limit', f: (v) => (isNum(v) ? fmtNum(v) : NA) }, { k: 'filled', l: 'Filled', f: (v) => fmtNum(v) },
    { k: 'state', l: 'State', f: (v) => optTitle(v), cls: (r) => (r.state === 'rejected' ? 'neg' : r.state === 'filled' ? 'pos' : '') },
    { k: 'reason', l: 'Reason', f: (v) => v, cls: () => 'wide' },
  ], rows, { sortKey: 't' });
  root.append(el('p', { class: 'vq-note', text: 'Positions are rebuilt from fills starting flat; quantities and prices are shown as floating-point numbers for plotting, the runtime itself accounts in exact decimals.' }));
}

// ======================================================================================
// markets dashboard (kind = "markets"): calendar, sessions, tick ladder, price band
// ======================================================================================
const PHASE_NAMES = { pre_open: 'Pre-open', opening_auction: 'Opening auction', continuous: 'Continuous', break: 'Break', closing_auction: 'Closing auction', post_close: 'Post-close', closed: 'Closed' };
const PHASE_SHORT = { pre_open: 'Pre', opening_auction: 'Open', continuous: 'Cont.', break: 'Break', closing_auction: 'Close', post_close: 'Post', closed: '' };
const CAL_NAMES = { holiday: 'Closed', early: 'Early close', special: 'Special schedule' };
const WEEKDAYS = ['Sun', 'Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat'];
/** `s` in the page's language, for a word that is put into a longer text. */
const word = (s) => (isVi() ? tr(s) : s);
const hm = (m) => { const t = Math.round(m); return `${pad2(Math.floor(t / 60))}:${pad2(t % 60)}`; };

function monthBlock(year, m, byDate, weekmask) {
  const n = new Date(Date.UTC(year, m + 1, 0)).getUTCDate();
  const lead = (new Date(Date.UTC(year, m, 1)).getUTCDay() + 6) % 7;
  const cells = (isVi() ? ['T2', 'T3', 'T4', 'T5', 'T6', 'T7', 'CN'] : ['M', 'T', 'W', 'T', 'F', 'S', 'S']).map((c) => el('div', { class: 'wd', text: c }));
  for (let i = 0; i < lead; i++) cells.push(el('div', { class: 'pad' }));
  let trading = 0;
  for (let day = 1; day <= n; day++) {
    const iso = `${year}-${pad2(m + 1)}-${pad2(day)}`;
    const ex = byDate.get(iso);
    let cls = '', title = '';
    if (!weekmask.includes((lead + day - 1) % 7)) cls = 'off';
    else {
      if (ex) { cls = ex.kind; title = `${iso} \u00b7 ${word(CAL_NAMES[ex.kind])}${ex.label ? ': ' + word(ex.label) : ''}`; }
      if (!ex || ex.kind !== 'holiday') trading++;
    }
    cells.push(el('div', { class: cls, title: title || iso, text: String(day) }));
  }
  return el('div', { class: 'vq-month' }, el('h3', { class: 'vq-mtitle' }, MONTHS[m], el('span', { text: `${trading} trading days` })), el('div', { class: 'g' }, ...cells));
}

function laneList(d) {
  const regular = d.sessions.regular.length ? d.sessions.regular : [{ phase: 'continuous', start: 0, end: 1440 }];
  const lanes = [{ label: d.sessions.regular.length ? 'Regular' : 'Always open', sessions: regular, dates: null }];
  for (const s of d.sessions.special) lanes.push({ label: s.label === 'early close' ? 'Early close' : 'Special', sessions: s.sessions, dates: s.dates });
  return lanes;
}

function renderSessions(host, d) {
  const lanes = laneList(d);
  const wrap = el('div');
  const notes = el('div', { class: 'vq-pad vq-notes' });
  for (const lane of lanes) {
    const times = lane.sessions.map((s) => `${word(PHASE_NAMES[s.phase])} ${hm(s.start)}\u2013${hm(s.end)}`).join(' \u00b7 ');
    const dates = lane.dates ? ` (${lane.dates.length} day${lane.dates.length === 1 ? '' : 's'}: ${lane.dates.slice(0, 3).join(', ')}${lane.dates.length > 3 ? ', \u2026' : ''})` : '';
    notes.append(el('p', { class: 'vq-note', text: `${word(lane.label)}${dates}: ${times}` }));
  }
  host.append(wrap, notes);
  const all = lanes.flatMap((l) => l.sessions);
  const lo = Math.max(0, Math.floor((Math.min(...all.map((s) => s.start)) - 20) / 60) * 60);
  const hi = Math.min(1440, Math.ceil((Math.max(...all.map((s) => s.end)) + 20) / 60) * 60);
  const draw = () => {
    const W = host.clientWidth;
    if (!W) return;
    const padL = 78, padR = 14, top = 12, laneH = 26, pitch = 56;
    const H = top + lanes.length * pitch + 4;
    const x = (m) => padL + ((m - lo) / (hi - lo)) * (W - padL - padR);
    const root = svg('svg', { width: W, height: H, viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': 'Session phases through the trading day' });
    const step = hi - lo > 600 ? 120 : 60;
    for (let m = Math.ceil(lo / step) * step; m <= hi; m += step) {
      root.append(svg('line', { x1: x(m), x2: x(m), y1: top - 4, y2: H - 18, stroke: C.grid }));
      root.append(svg('text', { x: x(m), y: H - 4, fill: C.axis, 'font-size': 11, 'font-family': UI, 'text-anchor': 'middle' }, hm(m)));
    }
    lanes.forEach((lane, i) => {
      const y = top + 14 + i * pitch;
      root.append(svg('text', { x: padL - 8, y: y + laneH / 2 + 3, fill: C.text, 'font-size': 11, 'font-family': UI, 'text-anchor': 'end' }, lane.label));
      for (const s of lane.sessions) {
        const x0 = x(s.start), x1 = x(s.end), w = x1 - x0;
        const label = word(PHASE_NAMES[s.phase]);
        root.append(svg('rect', { x: x0, y, width: Math.max(1, w - 1), height: laneH, fill: PHASE_COLORS[s.phase], 'fill-opacity': s.phase === 'break' ? 1 : 0.92 }, svg('title', null, `${label} ${hm(s.start)}\u2013${hm(s.end)}`)));
        if (w >= label.length * 6.4 + 10) root.append(svg('text', { x: (x0 + x1) / 2, y: y + laneH / 2 + 3.5, fill: inkOn(PHASE_COLORS[s.phase]), 'font-size': 11, 'font-family': UI, 'font-weight': 600, 'text-anchor': 'middle' }, label));
        else if (PHASE_SHORT[s.phase]) root.append(svg('text', { x: (x0 + x1) / 2, y: y - 4, fill: C.text, 'font-size': 11, 'font-family': UI, 'font-weight': 600, 'text-anchor': 'middle' }, PHASE_SHORT[s.phase]));
      }
    });
    wrap.replaceChildren(root);
  };
  new ResizeObserver(draw).observe(host);
  draw();
}

function renderTicks(host, d) {
  const P = d.prices, steps = P.steps, ref = Number(P.reference);
  const at = steps.reduce((best, s, i) => (ref >= Number(s.from) ? i : best), 0);
  host.classList.add('vq-pad');
  host.append(el('div', { class: 'vq-ticks' }, ...steps.map((s, i) => el('div', { class: i === at ? 'on' : '' },
    el('b', { text: `tick ${fmtDec(s.tick)}` }),
    el('span', { text: `${fmtDec(s.from)} \u2264 price${i + 1 < steps.length ? ' < ' + fmtDec(steps[i + 1].from) : ''}` })))));
  host.append(el('p', { class: 'vq-note', text: `Reference ${fmtDec(P.reference)} ${P.currency} trades on a ${fmtDec(steps[at].tick)} tick; buy limits round down and sell limits round up to the grid.` }));
}

function renderBand(host, d) {
  const P = d.prices, B = P.band, ref = Number(P.reference);
  host.classList.add('vq-pad');
  const left = el('div');
  const table = el('table', { class: 'vq auto' },
    el('thead', null, el('tr', null, el('th', { class: 'a-r', text: 'Price' }), el('th', { class: 'a-r', text: 'Tick' }), el('th', { class: 'a-l', text: 'Status' }))),
    el('tbody', null, ...P.ladder.map((r) => el('tr', { class: r.kind === 'reference' ? 'ref' : '' },
      el('td', { class: 'a-r ' + (r.kind === 'reference' ? 'pos' : ''), text: fmtDec(r.price) }), el('td', { class: 'a-r', text: fmtDec(r.tick) }),
      el('td', { class: 'a-l ' + (r.outside_band ? 'warn' : ''), text: r.kind === 'reference' ? 'reference' : r.outside_band ? 'outside band' : '' })))));
  if (B) {
    const floor = Number(B.floor), ceil = Number(B.ceiling);
    const W = 330, H = 236, top = 16, bot = 16, bx = 128, bw = 22;
    const y = (v) => top + ((ceil - v) / (ceil - floor)) * (H - top - bot);
    const root = svg('svg', { width: W, height: H, viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': 'Daily price band around the reference price' });
    const text = (tx, ty, fill, s, anchor = 'start', weight = 400) => svg('text', { x: tx, y: ty, fill, 'font-size': 11, 'font-family': UI, 'font-weight': weight, 'text-anchor': anchor }, s);
    root.append(svg('rect', { x: bx, y: y(ceil), width: bw, height: y(ref) - y(ceil), fill: C.up, 'fill-opacity': 0.14 }));
    root.append(svg('rect', { x: bx, y: y(ref), width: bw, height: y(floor) - y(ref), fill: C.down, 'fill-opacity': 0.14 }));
    const pct = B.pct == null ? '' : ` ${fmtPct(B.pct, 0)}`;
    for (const [v, col, label, sub] of [[ceil, C.up, 'ceiling', `+${pct.trim()}`], [ref, C.ink, 'reference', ''], [floor, C.down, 'floor', `\u2212${pct.trim()}`]]) {
      root.append(svg('line', { x1: bx - 8, x2: bx + bw + 8, y1: y(v), y2: y(v), stroke: col, 'stroke-width': 1.5 }));
      root.append(text(bx - 14, y(v) + 4, col, `${label}${sub ? ' ' + sub : ''}`, 'end', 600));
      root.append(text(bx + bw + 14, y(v) + 4, C.text, fmtDec(v)));
    }
    for (const b of B.tick_boundaries) {
      const yy = y(Number(b));
      root.append(svg('line', { x1: bx - 8, x2: bx + bw + 8, y1: yy, y2: yy, stroke: C.warn, 'stroke-dasharray': '3 2' }));
      root.append(text(bx + bw + 14, yy + 4, C.warn, `tick changes at ${fmtDec(b)}`));
    }
    left.append(root, el('p', { class: 'vq-note', text: `${B.ticks_to_ceiling} ticks up to the ceiling, ${B.ticks_to_floor} down to the floor.` }));
  } else left.append(el('p', { class: 'vq-note', text: 'This venue has no daily price limit.' }));
  host.append(el('div', { class: 'vq-band' }, left, table));
}

function buildMarkets(root, d) {
  root.append(header(d));
  root.append(kpiFromMetrics(d.metrics, [
    { key: 'trading_days', ctx: (m, by) => `${fmtMetric(by.holidays && by.holidays.value, 'int')} closures in ${d.calendar.year}`, also: ['holidays'] },
    { key: 'band', ctx: () => 'either side of the reference price' },
    { key: 'lot_size', ctx: () => 'minimum order size' },
    { key: 'settlement_days', ctx: () => 'trade date plus n days' },
  ]));
  const grid = el('div', { class: 'vq-grid' });
  root.append(grid);
  notesRow(grid, d.warnings);
  const cal = d.calendar;
  const byDate = new Map(cal.exceptions.map((e) => [e.date, e]));

  const cp = panel(`Trading calendar ${cal.year}`, '', '', { hint: `source: ${cal.source}` });
  cp.header.append(legendRow([[C.down, 'closed'], [C.warn, 'early close'], [C.accent, 'special'], [C.axis, 'weekend']]));
  cp.host.append(el('div', { class: 'vq-cal' }, ...Array.from({ length: 12 }, (_, m) => monthBlock(cal.year, m, byDate, cal.weekmask))));
  const closures = cal.exceptions.map((e) => ({ ...e, weekday: WEEKDAYS[new Date(e.date + 'T00:00:00Z').getUTCDay()], what: CAL_NAMES[e.kind] }));
  const lp = panel('Closures and shortened days', '', '', { hint: `${closures.length} in ${cal.year}` });
  lp.body.style.height = tableHeight(closures.length, 420);
  new DataTable(lp.host, [
    { k: 'date', l: 'Date', f: (v) => v }, { k: 'weekday', l: 'Day', f: (v) => v },
    { k: 'what', l: 'Status', f: (v) => v, cls: (r) => (r.kind === 'holiday' ? 'neg' : 'warn') },
    { k: 'label', l: 'Reason', f: (v) => v || NA, cls: () => 'wide' },
  ], closures, { sortKey: 'date' });
  grid.append(el('div', { class: 'vq-stack s7' }, cp.root, lp.root));

  const stack = el('div', { class: 'vq-stack' });
  grid.append(stack);
  const sp = panel('Session phases', '', '', { hint: d.market.timezone });
  renderSessions(sp.host, d);
  const tp = panel('Tick ladder', '', '', { hint: `price to minimum increment, lot ${fmtNum(Number(d.metrics.find((m) => m.key === 'lot_size').value))}` });
  renderTicks(tp.host, d);
  const bp = panel('Daily price band', '', '', { hint: `reference ${fmtDec(d.prices.reference)} ${d.prices.currency}` });
  renderBand(bp.host, d);
  stack.append(sp.root, tp.root, bp.root);

  const rp = panel('Venue rules', 's12', '', { hint: d.market.id });
  grid.append(rp.root);
  rp.host.classList.add('vq-pad');
  const yes = (v) => (v ? 'yes' : 'no');
  const facts = [
    ['Short selling', yes(d.market.allow_short)], ['Sell before settlement', yes(d.market.sell_unsettled)],
    ['Odd lots', yes(d.market.odd_lot_allowed)], ['Order types', d.market.order_types.join(', ') || 'limit and market'],
  ];
  const box = el('div', { class: 'vq-facts' });
  dlBox(box, facts);
  // the notes quote their sources, so they stay in English
  rp.host.append(el('div', { class: 'vq-band' }, box, el('div', { class: 'vq-sources' }, ...d.market.notes.map((note) => el('p', { class: 'vq-note', lang: 'en', text: note })))));
}

// ======================================================================================
// RL studies: walk-forward, tuning, multi-agent, offline evaluation
// (kinds "rl_walk_forward", "rl_tune", "marl", "rl_offline")
// ======================================================================================
const colRows = (cols) => rowsOf(cols, Object.keys(cols));
const pctOrDash = (v) => (isNum(v) ? fmtPct(v) : NA);
const numOrDash = (v) => (isNum(v) ? fmtNum(v) : NA);
const tableHeight = (n, max = 320) => `${Math.min(max, 36 + 24 * Math.max(1, n))}px`;

function rlHead(root, d, plan = {}) {
  root.append(header(d, { statement: plan.statement }));
  if (plan.kpis) root.append(plan.kpis);
  else if (d.metrics && d.metrics.length) root.append(kpiFromMetrics(d.metrics, plan.heads || [], plan.extra || []));
  const g = el('div', { class: 'vq-grid' });
  root.append(g);
  notesRow(g, d.warnings);
  return g;
}

function addPanel(grid, title, span, height, extra) {
  const p = panel(title, span, height, extra);
  grid.append(p.root);
  return p;
}

function tablePanel(grid, title, span, cols, rows, opts, extra) {
  const p = addPanel(grid, title, span, '', extra);
  p.body.style.height = tableHeight(rows.length, (opts && opts.maxHeight) || 320);
  new DataTable(p.host, cols, rows, opts);
  return p;
}

function buildWalkForward(root, d) {
  const names = d.policies, ref = d.reference;
  const color = (n) => policyColor(names, n, ref, names[0]);
  const grid = rlHead(root, d, {
    statement: ['Retrained on ', b(fmtNum(mv(d, 'folds'), 0)), ' rolling folds, the agent returned ', b(signedPct(mv(d, 'stitched_return'))), ' stitched out of sample against ',
      b(signedPct(mv(d, 'ref_stitched_return'))), ` for ${ref || 'the reference'}; it beat the reference in `, b(fmtPct(mv(d, 'win_rate'), 0)), ' of folds.'],
    heads: [
      { key: 'stitched_return', signed: true, ctx: (m, by) => `reference ${signedPct(by.ref_stitched_return && by.ref_stitched_return.value)}`, also: ['ref_stitched_return'] },
      { key: 'stitched_sharpe', ctx: () => 'out of sample, annualised' },
      { key: 'stitched_max_drawdown', ctx: () => 'deepest peak-to-trough fall' },
      { key: 'win_rate', ctx: (m, by) => `of ${fmtMetric(by.folds && by.folds.value, 'int')} folds`, also: ['folds'] },
    ],
  });
  const F = d.folds;
  const foldIds = [...new Set(F.fold)].sort((a, b) => a - b);
  const lookup = new Map(F.fold.map((f, i) => [`${f}|${F.policy[i]}`, i]));
  const valueAt = (key, fold, policy) => { const i = lookup.get(`${fold}|${policy}`); return i === undefined ? NaN : num(F[key][i]); };
  const legend = legendRow(names.map((n) => [color(n), n]));

  grid.append(section('Out of sample: each fold is tested on bars the agent never trained on'));
  const METRICS = {
    total_return: ['Return per fold', pctOrDash, 'total return over the test window'],
    sharpe: ['Sharpe per fold', numOrDash, 'annualised, per test window'],
    max_drawdown: ['Max drawdown per fold', pctOrDash, 'deepest peak-to-trough fall'],
    turnover: ['Turnover per fold', numOrDash, 'sum of absolute position changes'],
  };
  const bp = addPanel(grid, METRICS.total_return[0], 's7', 'h-lg', { hint: METRICS.total_return[2] });
  bp.header.append(legend);
  const bc = new BarChart(bp.host, { valueLabel: 'value' });
  const drawBars = (key) => {
    const [, fmt] = METRICS[key];
    const bars = [];
    const series = names.map((n) => ({ name: n, color: color(n), values: foldIds.map((f) => valueAt(key, f, n)) }));
    const w = (1 - 0.28) / series.length;
    foldIds.forEach((f, i) => series.forEach((s, j) => {
      if (!isNum(s.values[i])) return;
      bars.push({ x0: i + 0.14 + j * w + w * 0.05, x1: i + 0.14 + (j + 1) * w - w * 0.05, y: s.values[i], color: s.color, label: `fold ${f}`, rows: [{ c: s.color, l: s.name, v: fmt(s.values[i]) }] });
    }));
    bc.opts.yFmt = fmt;
    bc.opts.xTicks = foldIds.map((f, i) => {
      const row = lookup.get(`${f}|${names[0]}`);
      return [i + 0.5, row === undefined ? `#${f}` : `#${f} ${String(F.test_start[row]).slice(0, 10)}`];
    });
    bc.set(bars.length ? bars : [{ x0: 0, x1: 1, y: 0, color: C.bench, label: 'no data' }]);
  };
  bp.header.append(selectEl('Metric', Object.entries(METRICS).map(([k, v]) => [k, v[0]]), 'total_return', (k) => {
    bp.root.querySelector('.vq-ptitle').textContent = METRICS[k][0];
    bp.root.querySelector('.hint').textContent = METRICS[k][2];
    drawBars(k);
  }));
  drawBars('total_return');

  const S = d.stitched;
  const sp = addPanel(grid, 'Stitched out-of-sample equity', 's5', 'h-lg', { hint: 'test windows compounded in order, start = 1' });
  sp.header.append(legend.cloneNode(true));
  const chart = new XYChart(sp.host, { xName: S.t ? 'date' : 'step', xFmt: S.t ? fmtDate : null, yFmt: (v) => fixed(v, 3), hlines: [{ y: 1, color: C.bench }] });
  chart.set(S.series.map((s) => ({ label: s.policy, color: color(s.policy), x: S.t || s.equity.map((_, i) => i), y: arr(s.equity), width: s.policy === names[0] ? 2.2 : 1.3, dash: s.policy === ref ? [5, 4] : null })));

  grid.append(section('Comparison'));
  const sign = (v) => sgn(v);
  tablePanel(grid, 'Policies', 's12', [
    { k: 'policy', l: 'Policy', f: (v) => v },
    { k: 'folds', l: 'Folds', f: (v) => String(v) },
    { k: 'mean_fold_return', l: 'Mean fold return', f: pctOrDash, cls: (r) => sign(r.mean_fold_return) },
    { k: 'std_fold_return', l: 'Std', f: pctOrDash },
    { k: 'mean_fold_sharpe', l: 'Mean Sharpe', f: numOrDash },
    { k: 'mean_max_drawdown', l: 'Mean max DD', f: pctOrDash },
    { k: 'stitched_return', l: 'Stitched return', f: pctOrDash, cls: (r) => sign(r.stitched_return) },
    { k: 'stitched_sharpe', l: 'Stitched Sharpe', f: numOrDash },
    { k: 'stitched_max_drawdown', l: 'Stitched DD', f: pctOrDash },
    { k: 'total_turnover', l: 'Turnover', f: numOrDash },
    { k: 'total_cost_pct', l: 'Costs', f: pctOrDash },
    { k: 'diff_mean', l: `Diff vs ${ref || 'reference'}`, f: pctOrDash, cls: (r) => sign(r.diff_mean) },
    { k: 'diff_ci_low', l: 'CI low', f: pctOrDash },
    { k: 'diff_ci_high', l: 'CI high', f: pctOrDash },
    { k: 'diff_pvalue', l: 'p', f: fmtP },
    { k: 'win_rate', l: 'Win rate', f: (v) => (isNum(v) ? fmtPct(v, 0) : NA) },
  ], colRows(d.comparison), { maxHeight: 220 }, { hint: ref ? `paired bootstrap on per-fold return differences \u00b7 reference ${ref}` : '' });

  const foldRows = foldIds.map((f) => {
    const i = lookup.get(`${f}|${names[0]}`);
    const row = { fold: f, train: `${String(F.train_start[i]).slice(0, 10)} to ${String(F.train_end[i]).slice(0, 10)}`, test: `${String(F.test_start[i]).slice(0, 10)} to ${String(F.test_end[i]).slice(0, 10)}` };
    for (const n of names) row[n] = valueAt('total_return', f, n);
    return row;
  });
  tablePanel(grid, 'Folds', 's12', [
    { k: 'fold', l: 'Fold', f: (v) => String(v) }, { k: 'train', l: 'Train window', f: (v) => v }, { k: 'test', l: 'Test window', f: (v) => v },
    ...names.map((n) => ({ k: n, l: n, f: pctOrDash, cls: (r) => sgn(r[n]) })),
  ], foldRows, { sortKey: 'fold' }, { hint: 'total return of each policy over each test window' });
  root.append(el('p', { class: 'vq-note', text: 'Simulation on synthetic or caller-supplied data: not evidence of tradable performance. Folds are chronological with an embargo between training and test bars; the agent is retrained per fold unless the config says otherwise. With few folds the paired test has little power: read a p-value as a rough guide, not as proof.' }));
}

// ---- tuning -----------------------------------------------------------------------------
const basisText = (S) => (S.sharpe_basis === 'excess_over_reference' ? 'of the winner\u2019s per-episode excess return over the reference policy' : S.sharpe_basis === 'returns' ? 'of the winner\u2019s raw per-episode returns; for cost-type objectives with negative returns these are not meaningful' : 'of the winner');
const SELECTION_ROWS = [
  ['best_score', 'Best score', numOrDash, 'Validation score of the chosen configuration, as measured by the search itself.'],
  ['expected_max_null', 'Expected best by luck', numOrDash, 'Mean score of the configurations plus the expected maximum of this many equally skilled ones: a best score near it is what selection among equals produces.'],
  ['score_std_across_configs', 'Spread across configs', numOrDash, 'Standard deviation of final scores across configurations; wide spread makes luck look like skill.'],
  ['bootstrap_optimism', 'Bootstrap optimism', numOrDash, 'Average amount by which the best in-sample resample overstates that config on held-out episodes.'],
  ['corrected_score', 'Corrected score', numOrDash, (S) => `Best score minus the bootstrap optimism: a more honest estimate of what to expect. ${S.corrected_score_reason ? `Empty here: ${S.corrected_score_reason}` : 'Empty when the score is not the mean episode return'}.`],
  ['sharpe', 'Winner Sharpe', numOrDash, (S) => `Per-episode Sharpe ratio ${basisText(S)}.`],
  ['psr_zero', 'PSR (SR > 0)', (v) => (isNum(v) ? fixed(v, 3) : NA), (S) => `P(true Sharpe > 0) ${basisText(S)}; not deflated.`],
  ['dsr', 'Deflated Sharpe', (v) => (isNum(v) ? fixed(v, 3) : NA), (S) => `PSR deflated for the number of configurations tried; below about 0.95 the result is not distinguishable from luck.${S.sharpe_basis === 'returns' ? ' Computed on raw returns: not meaningful for cost-type objectives with negative returns.' : ''}`],
  ['pvalue_bonferroni', 'Bonferroni p-value', fmtP, 'Paired p-value against the reference policy, multiplied by the number of configurations.'],
];

function buildTune(root, d) {
  const T = d.trials, B = d.best, S = d.selection, n = T.trial.length;
  const grid = rlHead(root, d, {
    statement: ['Best of ', b(fmtNum(mv(d, 'n_configs'), 0)), ' configurations scored ', b(fmtNum(mv(d, 'best_score'))), '; corrected for selection it is ', b(fmtNum(mv(d, 'corrected_score'))),
      ', with a deflated Sharpe of ', b(fmtNum(mv(d, 'dsr'))), ' and a Bonferroni p of ', b(fmtNum(mv(d, 'pvalue_bonferroni'))), '.'],
    heads: [
      { key: 'best_score', ctx: (m, by) => `${fmtMetric(by.n_evaluations && by.n_evaluations.value, 'int')} evaluations` },
      { key: 'corrected_score', ctx: () => 'after bootstrap optimism' },
      { key: 'dsr', ctx: () => 'deflated Sharpe; below 0.95 looks like luck' },
      { key: 'pvalue_bonferroni', ctx: () => 'against the reference policy' },
    ],
  });
  const dir = d.maximize ? 'higher is better' : 'lower is better';
  const budgets = [...new Set(T.budget)];
  let mode = T.bracket.some((b) => b !== T.bracket[0]) ? 'bracket' : 'rung';
  const colorOf = (i) => (T.trial[i] === B.trial ? C.ink : PALETTE[(mode === 'bracket' ? T.bracket[i] : T.rung[i]) % PALETTE.length]);
  const keyOf = (i) => (mode === 'bracket' ? T.bracket[i] : T.rung[i]);

  // best config card
  const bp = addPanel(grid, 'Best configuration', 's4', '', { hint: `trial ${B.trial}, ${dir}` });
  bp.host.classList.add('vq-pad');
  const facts = [['Score', numOrDash(B.score)], ['Budget', fmtNum(B.budget, 0)], ['Config', `#${B.config}`], ...Object.entries(B.params).map(([k, v]) => [optTitle(k), typeof v === 'number' ? fmtNum(v) : String(v)])];
  for (const [k, v] of Object.entries(B.metrics)) if (isNum(v)) facts.push([optTitle(k), fmtNum(v)]);
  dlBox(bp.host, facts);
  bp.host.append(el('p', { class: 'vq-note', text: `${d.method} search over ${S.n_configs} configurations and ${n} evaluations.` }));

  // score vs budget
  const sp = addPanel(grid, 'Score vs budget', 's8', 'h-lg', { hint: 'one dot per evaluation, dark = chosen trial' });
  const legendHost = el('span');
  sp.header.append(legendHost);
  const sc = new ScatterChart(sp.host, {
    xLabel: 'budget (training episodes)', yFmt: (v) => fmtNum(v),
    tip: (i) => ({ h: `trial ${T.trial[i]} \u00b7 config #${T.config[i]}`, rows: [
      { l: 'score', v: fmtNum(T.score[i]) }, { l: 'budget', v: fmtNum(T.budget[i], 0) }, { l: mode, v: String(keyOf(i)) },
      ...Object.entries(JSON.parse(T.params[i])).map(([k, v]) => ({ l: optTitle(k), v: typeof v === 'number' ? fmtNum(v) : String(v) })),
    ] }),
  });
  const drawScatter = () => {
    sc.set({ x: T.budget, y: T.score, color: T.trial.map((_, i) => colorOf(i)) });
    const keys = [...new Set(T.trial.map((_, i) => keyOf(i)))].sort((a, b) => a - b);
    legendHost.replaceChildren(legendRow(keys.slice(0, 8).map((k) => [PALETTE[k % PALETTE.length], `${mode} ${k}`])));
  };
  if (new Set(T.bracket).size > 1 || new Set(T.rung).size > 1) sp.header.append(selectEl('Colour by', [['bracket', 'colour: bracket'], ['rung', 'colour: rung']], mode, (v) => { mode = v; drawScatter(); }));
  drawScatter();

  // selection bias
  grid.append(section('Selection bias: how much of the winning score is luck?'));
  const rows = SELECTION_ROWS.filter(([k]) => isNum(S[k]) || (k === 'corrected_score' && S.corrected_score_reason)).map(([k, label, fmt, why]) => ({ label, value: fmt(S[k]), why: typeof why === 'function' ? why(S) : why }));
  tablePanel(grid, 'Selection-bias report', 's8', [
    { k: 'label', l: 'Diagnostic', f: (v) => v }, { k: 'value', l: 'Value', f: (v) => v },
    { k: 'why', l: 'Reading', f: (v) => v, cls: () => 'wide' },
  ], rows, { maxHeight: 360 }, { hint: `${S.n_configs} configurations compared` });
  const bp2 = addPanel(grid, 'Score by budget', 's4', 'h-md', { hint: 'box = quartiles \u00b7 \u25c7 = mean' });
  const bud = [...budgets].sort((a, b) => a - b);
  new StripChart(bp2.host, { yFmt: (v) => fmtNum(v) }).set(bud.map((b, j) => ({ label: fmtNum(b, 0), color: PALETTE[j % PALETTE.length], values: T.score.filter((_, i) => T.budget[i] === b) })));
  root.append(el('p', { class: 'vq-note', text: `Picking the maximum of many noisy scores is optimistic by construction: the more configurations you try, the larger the part of the winner\u2019s score that is luck. The report compares the winner with what ${S.n_configs} equally skilled configurations would produce (expected best by luck), measures the optimism by bootstrap, and deflates the Sharpe ratio and the p-value for the number of trials. Scores at different budgets (hyperband rungs) are not directly comparable. Treat a corrected score far below the best score, a DSR below 0.95 or a large Bonferroni p-value as a sign the search found noise.` }));

  // all trials
  grid.append(section('All evaluations'));
  const trialRows = colRows(T);
  tablePanel(grid, 'Trials', 's12', [
    { k: 'trial', l: 'Trial', f: (v) => String(v) }, { k: 'config', l: 'Config', f: (v) => String(v) },
    { k: 'bracket', l: 'Bracket', f: (v) => String(v) }, { k: 'rung', l: 'Rung', f: (v) => String(v) },
    { k: 'budget', l: 'Budget', f: (v) => fmtNum(v, 0) }, { k: 'score', l: 'Score', f: (v) => fmtNum(v), cls: (r) => (r.trial === B.trial ? 'pos' : '') },
    { k: 'seconds', l: 'Seconds', f: (v) => (isNum(v) ? fixed(v, 2) : NA) }, { k: 'params', l: 'Parameters', f: (v) => v, cls: () => 'wide' },
  ], trialRows, { sortKey: 'score', asc: !d.maximize, maxHeight: 380 }, { hint: `${budgets.length} distinct budget(s) \u00b7 click a header to sort` });
}

// ---- multi-agent -------------------------------------------------------------------------
function flatten(prefix, value, out) {
  if (value !== null && typeof value === 'object' && !Array.isArray(value)) {
    for (const [k, v] of Object.entries(value)) flatten(prefix ? `${prefix}.${k}` : k, v, out);
  } else out.push([prefix, value]);
  return out;
}
const showCell = (v) => (isNum(v) ? fmtNum(v, Number.isInteger(v) ? 0 : undefined) : v === null || v === undefined ? NA : Array.isArray(v) ? v.join(', ') : String(v));

function buildMarl(root, d) {
  const flat = flatten('', d.summary, []);
  const Sm = d.summary;
  const heads = flat.filter(([, v]) => isNum(v)).slice(0, 4);
  const headKeys = new Set(heads.map(([k]) => k));
  const grid = rlHead(root, { ...d, subtitle: `method: ${d.method}` }, {
    statement: [b(String(d.method)), ' learners', Array.isArray(Sm.learners) ? ` (${Sm.learners.join(', ')})` : '', isNum(Sm.episodes_per_learner) ? ' trained for ' : ' trained together', ...(isNum(Sm.episodes_per_learner) ? [b(fmtNum(Sm.episodes_per_learner, 0)), ' episodes each'] : []),
      ...(isNum(Sm.spread_ticks) ? ['; the market ended with a mean spread of ', b(fmtNum(Sm.spread_ticks)), ' ticks'] : []), '.'],
    kpis: kpiBlock(heads.map(([k, v]) => ({ label: optTitle(k), value: showCell(v), ctx: 'training summary' })),
      flat.filter(([k, v]) => !headKeys.has(k) && (isNum(v) || typeof v === 'string')).map(([k, v]) => [optTitle(k), showCell(v)])),
  });

  const tableOf = (name) => d.tables[name] || d.tables.training;
  const colOf = (t, c) => t.rows.map((r) => num(r[t.columns.indexOf(c)]));
  const seriesNames = Object.keys(d.series);
  if (seriesNames.length) grid.append(section('Learning dynamics'));
  seriesNames.forEach((name, si) => {
    const spec = d.series[name], t = tableOf(name);
    if (!spec.y.length || !t.rows.length) return;
    const x = colOf(t, spec.x);
    const ys = spec.y.map((c) => ({ c, v: colOf(t, c) }));
    const mags = ys.map(({ v }) => Math.max(0, ...v.filter(isNum).map(Math.abs)));
    const pos = mags.filter((m) => m > 0);
    const split = ys.length > 1 && pos.length > 1 && Math.max(...pos) / Math.min(...pos) > 5;
    const groups = split ? ys.map((y) => [y]) : [ys];
    groups.forEach((g) => {
      const title = split ? optTitle(g[0].c.replace(/^return:/, 'return \u00b7 ')) : optTitle(name);
      const p = addPanel(grid, title, split ? 's4' : groups.length === 1 && seriesNames.length < 3 ? 's6' : 's4', 'h-md', { hint: `x = ${spec.x}` });
      if (!split && g.length > 1) p.header.append(legendRow(g.map((y, i) => [PALETTE[i % PALETTE.length], optTitle(y.c.replace(/^return:/, ''))])));
      new XYChart(p.host, { xName: spec.x, xLabel: spec.x, xPad: 0.04 }).set(g.map((y, i) => ({ label: optTitle(y.c), color: PALETTE[(split ? si + ys.indexOf(y) : i) % PALETTE.length], x, y: y.v, width: 2, points: x.length < 40 })));
    });
  });

  const order = Object.keys(d.tables).filter((n) => n !== 'training');
  if (d.tables.training) order.push('training');
  grid.append(section('Tables'));
  for (const name of order) {
    const t = d.tables[name];
    const rows = t.rows.map((r) => Object.fromEntries(t.columns.map((c, i) => [c, r[i]])));
    tablePanel(grid, optTitle(name), 's12', t.columns.map((c) => ({ k: c, l: optTitle(c), f: showCell, cls: (r) => (typeof r[c] === 'number' && /return|pnl|minus|bias/i.test(c) ? sgn(r[c]) : '') })), rows, { maxHeight: 300 }, { hint: `${rows.length} row${rows.length === 1 ? '' : 's'}` });
  }
  const rest = flat.filter(([, v]) => !(isNum(v) || typeof v === 'string'));
  if (rest.length) tablePanel(grid, 'Summary (other)', 's6', [{ k: 'k', l: 'Key', f: (v) => v }, { k: 'v', l: 'Value', f: showCell }], rest.map(([k, v]) => ({ k, v })), { maxHeight: 220 });
  root.append(el('p', { class: 'vq-note', text: 'Simulation on the in-process agent-based market: independent learners face a moving target, so single-run curves are noisy and a drop in exploitability or a gain in return is a property of this synthetic market only.' }));
}

// ---- offline evaluation -------------------------------------------------------------------
/** Dot-and-whisker rows grouped by policy; groups [{label, color, truth:{est, lo, hi}|null, rows:[{label, est, lo, hi, truth, ess, n}]}]. */
class IntervalChart extends Chart {
  constructor(host, opts = {}) {
    super(host, Object.assign({ margin: { l: 96, r: 18, t: 8, b: 28 } }, opts));
    this.opts = opts;
    this.groups = [];
  }
  set(groups) { this.groups = groups; this.invalidate(); }
  draw(ctx, p) {
    const G = this.groups;
    if (!G.length) return;
    let lo = Infinity, hi = -Infinity;
    const take = (v) => { if (isNum(v)) { if (v < lo) lo = v; if (v > hi) hi = v; } };
    for (const g of G) { if (g.truth) { take(g.truth.lo); take(g.truth.hi); take(g.truth.est); } for (const r of g.rows) { take(r.est); take(r.lo); take(r.hi); } }
    if (!(lo <= hi)) return;
    const pad = (hi - lo) * 0.06 || Math.abs(hi) * 0.05 || 1;
    const sx = new Scale().domain(lo - pad, hi + pad).range(p.x, p.x + p.w);
    const total = G.reduce((s, g) => s + g.rows.length + 1, 0);
    const rh = Math.min(22, p.h / total);
    const xt = linearTicks(sx.d0, sx.d1, Math.max(2, p.w / 90));
    ctx.font = font(11);
    ctx.textAlign = 'center';
    ctx.textBaseline = 'top';
    for (const t of xt.ticks) {
      const x = Math.round(sx.px(t)) + 0.5;
      ctx.strokeStyle = C.grid;
      ctx.beginPath(); ctx.moveTo(x, p.y); ctx.lineTo(x, p.y + total * rh); ctx.stroke();
      ctx.fillStyle = C.axis;
      ctx.fillText(fmtAxis(t, xt.step), x, p.y + total * rh + 6);
    }
    const mouse = this.mouse;
    let tip = null, y = p.y;
    G.forEach((g) => {
      const top = y, h = (g.rows.length + 1) * rh;
      ctx.fillStyle = alpha(C.text, 0.04);
      ctx.fillRect(p.x - this.m.l + 4, top, p.w + this.m.l - 4, h);
      if (g.truth) {
        ctx.fillStyle = alpha(C.ink, 0.1);
        ctx.fillRect(sx.px(g.truth.lo), top + rh, Math.max(1, sx.px(g.truth.hi) - sx.px(g.truth.lo)), h - rh);
        const tx = Math.round(sx.px(g.truth.est)) + 0.5;
        ctx.strokeStyle = C.ink;
        ctx.setLineDash([4, 3]);
        ctx.beginPath(); ctx.moveTo(tx, top + rh * 0.6); ctx.lineTo(tx, top + h); ctx.stroke();
        ctx.setLineDash([]);
      }
      ctx.textAlign = 'left';
      ctx.textBaseline = 'middle';
      ctx.fillStyle = g.color;
      ctx.font = font(12, 600);
      ctx.fillText(g.label, p.x - this.m.l + 10, top + rh / 2);
      ctx.font = font(11);
      g.rows.forEach((r, i) => {
        const cy = top + rh * (i + 1.5);
        ctx.textAlign = 'right';
        ctx.fillStyle = r.truth ? C.ink : C.axis;
        ctx.fillText(r.label, p.x - 8, cy);
        const col = r.truth ? C.ink : g.color;
        const hot = mouse && Math.abs(mouse.y - cy) < rh / 2 && mouse.x < p.x + p.w + 4;
        ctx.strokeStyle = col;
        ctx.lineWidth = hot ? 2 : 1.4;
        if (isNum(r.lo) && isNum(r.hi)) {
          ctx.beginPath();
          ctx.moveTo(sx.px(r.lo), cy); ctx.lineTo(sx.px(r.hi), cy);
          ctx.moveTo(sx.px(r.lo), cy - 3); ctx.lineTo(sx.px(r.lo), cy + 3);
          ctx.moveTo(sx.px(r.hi), cy - 3); ctx.lineTo(sx.px(r.hi), cy + 3);
          ctx.stroke();
        }
        ctx.lineWidth = 1;
        if (isNum(r.est)) {
          ctx.fillStyle = col;
          const px = sx.px(r.est);
          ctx.beginPath();
          if (r.truth) { ctx.moveTo(px, cy - 5); ctx.lineTo(px + 5, cy); ctx.lineTo(px, cy + 5); ctx.lineTo(px - 5, cy); ctx.closePath(); }
          else ctx.arc(px, cy, hot ? 4.4 : 3.4, 0, Math.PI * 2);
          ctx.fill();
        }
        if (hot) {
          const f = (v) => fmtNum(v);
          tip = [mouse.x, mouse.y, `${g.label} \u00b7 ${r.label}`, [
            { l: 'estimate', v: f(r.est) }, { l: '95% interval', v: isNum(r.lo) ? `${f(r.lo)} \u2026 ${f(r.hi)}` : NA },
            ...(g.truth && !r.truth ? [{ l: 'online truth', v: f(g.truth.est) }, { l: 'error', v: isNum(r.est) ? f(r.est - g.truth.est) : NA }] : []),
            ...(isNum(r.ess) ? [{ l: 'ESS fraction', v: fmtPct(r.ess, 1) }] : []),
          ]];
        }
      });
      y += h;
    });
    ctx.strokeStyle = C.grid;
    ctx.strokeRect(p.x + 0.5, p.y + 0.5, p.w, total * rh);
    if (tip) this.showTip(...tip); else this.hideTip();
  }
}

function buildOffline(root, d) {
  const S = d.summary, E = d.estimates;
  const warns = d.warnings.length > 5 ? [...d.warnings.slice(0, 4), `\u2026 and ${d.warnings.length - 5} more estimator warnings (see summary.warnings in the payload)`, d.warnings[d.warnings.length - 1]] : d.warnings;
  const verdictText = S.ope_ranking_agrees === true ? 'rank the policies like the online truth' : S.ope_ranking_agrees === false ? 'do not rank the policies like the online truth' : 'were checked against the online truth';
  root.append(header(d, { statement: [
    'Behaviour policy returned ', b(fmtNum(mv(d, 'behaviour_return'))), ' per episode over ', b(fmtNum(mv(d, 'episodes'), 0)), ' logged episodes; the best online policy returned ',
    b(fmtNum(mv(d, 'best_online'))), '. Offline estimates ', verdictText, '.'] }));
  root.append(kpiFromMetrics(d.metrics, [
    { key: 'behaviour_return', ctx: (m, by) => `mean over ${fmtMetric(by.episodes && by.episodes.value, 'int')} logged episodes`, also: ['episodes'] },
    { key: 'best_online', ctx: () => 'best policy on fresh simulated episodes' },
    { custom: { label: 'OPE ranks like online', value: S.ope_ranking_agrees === true ? 'Yes' : S.ope_ranking_agrees === false ? 'No' : NA, ctx: 'doubly-robust estimate against the online truth', tone: S.ope_ranking_agrees === true ? 'pos' : S.ope_ranking_agrees === false ? 'warn' : '' } },
    { key: 'policies', ctx: () => 'evaluated offline and online' },
  ], [
    ['Environment', S.env_id || NA], ['Best online policy', S.best_online || NA],
    ...(S.behaviour ? [['Behaviour policy', `${S.behaviour.policy}, \u03b5 ${S.behaviour.epsilon ?? NA}`]] : []),
  ]));
  const grid = el('div', { class: 'vq-grid' });
  root.append(grid);
  notesRow(grid, warns);

  const names = [...new Set(E.policy)].sort((a, b) => (a === 'behaviour') - (b === 'behaviour') || S.policies.indexOf(a) - S.policies.indexOf(b));
  const order = ['online', ...S.methods, 'behaviour'];
  const rank = (m) => { const i = order.indexOf(m); return i < 0 ? order.length : i; };
  const color = (n) => (n === 'behaviour' ? C.bench : policyColor(S.policies, n));
  const index = new Map(E.policy.map((p, i) => [`${p}|${E.method[i]}`, i]));
  const rowAt = (i) => ({ est: E.estimate[i], lo: E.ci_low[i], hi: E.ci_high[i], ess: E.ess_fraction[i], n: E.n_episodes[i] });
  const groups = names.map((policy) => {
    const ids = E.policy.map((p, i) => (p === policy ? i : -1)).filter((i) => i >= 0).sort((a, b) => rank(E.method[a]) - rank(E.method[b]));
    const t = index.get(`${policy}|online`);
    return { label: policy, color: color(policy), truth: t === undefined || !isNum(E.estimate[t]) ? null : rowAt(t), rows: ids.map((i) => ({ label: E.method[i], truth: E.method[i] === 'online', ...rowAt(i) })) };
  });
  grid.append(section('Off-policy estimates against the online truth'));
  const rowsTotal = groups.reduce((s, g) => s + g.rows.length + 1, 0);
  const ip = addPanel(grid, 'Estimated policy value', 's8', '', { hint: 'dot = estimate, whisker = 95% interval, diamond and dashed line = online truth' });
  ip.body.style.height = `${Math.max(240, rowsTotal * 22 + 44)}px`;
  new IntervalChart(ip.host).set(groups);

  // ESS
  const essMethods = S.methods.filter((m) => E.method.some((x, i) => x === m && isNum(E.ess_fraction[i])));
  const essPolicies = names.filter((n) => n !== 'behaviour');
  const ep = addPanel(grid, 'Effective sample size', 's4', 'h-md', { hint: 'ESS / episodes; low means a few episodes dominate' });
  if (essMethods.length) {
    const series = essMethods.map((m, j) => ({ name: m, color: PALETTE[j % PALETTE.length], values: essPolicies.map((n) => { const i = index.get(`${n}|${m}`); return i === undefined ? NaN : num(E.ess_fraction[i]); }) }));
    ep.header.append(legendRow(series.map((s) => [s.color, s.name])));
    const bars = groupedBars(essPolicies, series, (v) => fmtPct(v, 1)).filter((b) => isNum(b.y));
    new BarChart(ep.host, { yFmt: (v) => fmtPct(v, 1), xTicks: essPolicies.map((n, i) => [i + 0.5, n]) }).set(bars.length ? bars : [{ x0: 0, x1: 1, y: 0, color: C.bench, label: 'no data' }]);
  } else ep.host.append(el('div', { class: 'vq-empty', text: 'No estimator reported an effective sample size.' }));

  // dataset
  grid.append(section('Logged dataset and fitting'));
  const returns = d.dataset.return.filter(isNum);
  const hp = addPanel(grid, 'Behaviour episode returns', d.fit ? 's6' : 's12', 'h-md', { hint: `${returns.length} logged episodes, line = mean` });
  if (returns.length) {
    const mean = returns.reduce((a, b) => a + b, 0) / returns.length;
    const bars = binBars(returns, clamp(Math.ceil(Math.sqrt(returns.length)), 6, 40), () => C.c1, (a, b) => `${fmtNum(a)} \u2026 ${fmtNum(b)}`);
    new BarChart(hp.host, { xFmt: (v) => fmtNum(v), valueLabel: 'episodes', vlines: [{ x: mean, color: C.ink, label: `mean ${fmtNum(mean)}` }] }).set(bars);
  }
  if (d.fit) {
    const F = d.fit;
    const diag = Object.keys(F).filter((k) => k !== 'agent' && k !== 'iteration' && F[k].some(isNum));
    const fp = addPanel(grid, 'Fitting diagnostics', 's6', 'h-md', { hint: 'per training iteration' });
    if (diag.length) {
      const agents = [...new Set(F.agent)];
      const fc = new XYChart(fp.host, { xName: 'iteration', xLabel: 'iteration', yFmt: (v) => fmtNum(v) });
      const draw = (key) => fc.set(agents.map((a, j) => {
        const ids = F.agent.map((x, i) => (x === a ? i : -1)).filter((i) => i >= 0);
        return { label: a, color: PALETTE[j % PALETTE.length], x: ids.map((i) => F.iteration[i]), y: ids.map((i) => num(F[key][i])), width: 1.8 };
      }));
      fp.header.append(legendRow(agents.map((a, j) => [PALETTE[j % PALETTE.length], a])));
      if (diag.length > 1) fp.header.append(selectEl('Diagnostic', diag.map((k) => [k, optTitle(k)]), diag[0], draw));
      draw(diag[0]);
    } else fp.host.append(el('div', { class: 'vq-empty', text: 'The fitted agents reported no diagnostics.' }));
  }

  grid.append(section('Estimates table'));
  const rows = colRows(E).map((r) => {
    const t = index.get(`${r.policy}|online`);
    return { ...r, error: t !== undefined && r.method !== 'online' && isNum(r.estimate) && isNum(E.estimate[t]) ? r.estimate - E.estimate[t] : null };
  });
  tablePanel(grid, 'Estimates', 's12', [
    { k: 'policy', l: 'Policy', f: (v) => v }, { k: 'method', l: 'Method', f: (v) => v },
    { k: 'estimate', l: 'Estimate', f: numOrDash }, { k: 'ci_low', l: 'CI low', f: numOrDash }, { k: 'ci_high', l: 'CI high', f: numOrDash },
    { k: 'error', l: 'Error vs online', f: numOrDash }, { k: 'ess_fraction', l: 'ESS', f: (v) => (isNum(v) ? fmtPct(v, 1) : NA) },
    { k: 'n_episodes', l: 'Episodes', f: (v) => (isNum(v) ? fmtNum(v, 0) : NA) },
  ], rows, { sortKey: 'policy', maxHeight: 340 }, { hint: 'online rows are the Monte-Carlo truth from fresh episodes' });
  const verdict = S.ope_ranking_agrees === true ? 'The doubly-robust estimate ranks the policies the same way as the online truth.' : S.ope_ranking_agrees === false ? 'The doubly-robust estimate does not rank the policies like the online truth: do not trust offline evaluation of this data for policy selection.' : '';
  root.append(el('p', { class: 'vq-note', text: `Off-policy estimators (IS, WIS, PDIS, DR, FQE) re-weight or model logged behaviour data to value other policies; their variance grows with the mismatch between behaviour and target policy, which the effective sample size exposes. The online truth is measured on fresh simulated episodes and is only available because this is a simulator. ${verdict}`.trim() }));
}

// ======================================================================================
// research dashboards (kinds "optimization", "factor", "hft", "event_study", "portfolio_opt")
// ======================================================================================
const ordinal = (n) => { const v = Math.round(n), m = v % 100, s = ['th', 'st', 'nd', 'rd']; return v + (s[(m - 20) % 10] || s[m] || s[0]); };
const pctRank = (v) => (isNum(v) ? `${ordinal(v * 100)} percentile` : NA);
const paramVal = (v) => (v == null ? NA : typeof v === 'number' ? fmtNum(v) : String(v));
const paramText = (params) => Object.entries(params).map(([k, v]) => `${k} = ${paramVal(v)}`).join(', ');
const fmt2 = (v) => (isNum(v) ? fmtNum(v, 2) : NA);
const fmt3 = (v) => (isNum(v) ? fmtNum(v, 3) : NA);
const pct0 = (v) => fmtPct(v, 0);
const pct1 = (v) => fmtPct(v, 1);
const countFmt = (v) => (Number.isInteger(v) ? fmtNum(v, 0) : '');
const mean = (a) => a.reduce((s, v) => s + v, 0) / (a.length || 1);
const sd = (a) => { const m = mean(a); return Math.sqrt(a.reduce((s, v) => s + (v - m) ** 2, 0) / Math.max(1, a.length - 1)); };

/** Evenly spaced category bars: items [{label, y, color, lo, hi, rows}] -> bars plus the tick labels. */
function catBars(items) {
  return {
    bars: items.map((it, i) => ({ x0: i + 0.14, x1: i + 0.86, y: it.y, color: it.color, label: it.label, lo: it.lo, hi: it.hi, rows: it.rows })),
    ticks: items.map((it, i) => [i + 0.5, it.label]),
  };
}

/** Parallel coordinates: axes [{name, norm[], lo, hi, cats}] (norm 0..1 or NaN, one value per line); score[] shades the lines. */
class ParallelChart extends Chart {
  constructor(host, opts = {}) {
    super(host, Object.assign({ margin: { l: 44, r: 44, t: 40, b: 24 } }, opts));
    this.opts = opts;
    this.axes = [];
    this.score = [];
    this.best = -1;
  }
  set(axes, score, best) { this.axes = axes; this.score = score; this.best = best; this.invalidate(); }
  xOf(p, k) { return p.x + (this.axes.length > 1 ? (p.w * k) / (this.axes.length - 1) : p.w / 2); }
  draw(ctx, p) {
    const A = this.axes, n = A.length, m = this.score.length;
    if (n < 2 || !m) return;
    const yOf = (v) => p.y + p.h * (1 - v);
    const finite = this.score.filter(isNum);
    const lo = Math.min(...finite), hi = Math.max(...finite);
    const shade = (s) => (isNum(s) ? lerpColor(hex(C.bench), hex(C.c1), hi > lo ? (s - lo) / (hi - lo) : 0.5) : C.bench);
    ctx.font = font(11);
    ctx.textBaseline = 'middle';
    A.forEach((a, k) => {
      const x = Math.round(this.xOf(p, k)) + 0.5;
      ctx.strokeStyle = C.lineStrong;
      ctx.beginPath(); ctx.moveTo(x, p.y); ctx.lineTo(x, p.y + p.h); ctx.stroke();
      ctx.fillStyle = C.text;
      ctx.textAlign = 'center';
      ctx.fillText(a.name, x, p.y - 26);
      ctx.fillStyle = C.axis;
      if (a.cats) {
        ctx.textAlign = k === n - 1 ? 'right' : 'left';
        a.cats.forEach((c, j) => ctx.fillText(c, x + (k === n - 1 ? -6 : 6), yOf(a.cats.length > 1 ? j / (a.cats.length - 1) : 0.5)));
      } else {
        ctx.textAlign = 'center';
        ctx.fillText(a.fmt(a.hi), x, p.y - 11);
        ctx.fillText(a.fmt(a.lo), x, p.y + p.h + 12);
      }
    });
    // the pointer picks the line nearest to it on the segment it is over
    let hit = -1;
    const mouse = this.mouse;
    if (mouse && mouse.x >= p.x && mouse.x <= p.x + p.w) {
      const seg = clamp(Math.floor(((mouse.x - p.x) / p.w) * (n - 1)), 0, n - 2);
      const f = ((mouse.x - this.xOf(p, seg)) / (this.xOf(p, seg + 1) - this.xOf(p, seg))) || 0;
      let best = 9;
      for (let i = 0; i < m; i++) {
        const a = A[seg].norm[i], c = A[seg + 1].norm[i];
        if (!isNum(a) || !isNum(c)) continue;
        const dy = Math.abs(yOf(a + (c - a) * f) - mouse.y);
        if (dy < best) { best = dy; hit = i; }
      }
    }
    const order = Array.from({ length: m }, (_, i) => i).sort((a, b) => (isNum(this.score[a]) ? this.score[a] : -Infinity) - (isNum(this.score[b]) ? this.score[b] : -Infinity));
    const trace = (i) => {
      ctx.beginPath();
      let open = false;
      A.forEach((a, k) => {
        const v = a.norm[i];
        if (!isNum(v)) { open = false; return; }
        const x = this.xOf(p, k), y = yOf(v);
        if (!open) ctx.moveTo(x, y); else ctx.lineTo(x, y);
        open = true;
      });
      ctx.stroke();
    };
    ctx.lineJoin = 'round';
    for (const i of order) {
      if (i === this.best || i === hit) continue;
      ctx.strokeStyle = alpha(shade(this.score[i]), isNum(this.score[i]) ? 0.5 : 0.2);
      ctx.lineWidth = 1;
      trace(i);
    }
    for (const [i, color, w] of [[this.best, C.ink, 2.2], [hit, C.accent, 2.4]]) {
      if (i < 0) continue;
      ctx.strokeStyle = color;
      ctx.lineWidth = w;
      trace(i);
    }
    ctx.lineWidth = 1;
    if (hit >= 0 && this.opts.tip) { const t = this.opts.tip(hit); this.showTip(mouse.x, mouse.y, t.h, t.rows); } else this.hideTip();
  }
}

/** Cluster tree: tree {order, merges[{left, right, height, size}], clusters}; leaves in tree.order along x. */
class DendrogramChart extends Chart {
  constructor(host, opts = {}) {
    super(host, Object.assign({ margin: { l: 48, r: 12, t: 12, b: 62 } }, opts));
    this.opts = opts;
    this.names = [];
    this.tree = null;
  }
  set(names, tree) {
    this.names = names;
    this.m.b = clamp(Math.max(...names.map((s) => s.length)) * 6.4 + 16, 40, 130);
    this.tree = tree;
    const n = names.length;
    this.leafAt = new Array(2 * n - 1);
    this.ht = new Array(2 * n - 1).fill(0);
    this.leaves = new Array(2 * n - 1);
    tree.order.forEach((leaf, i) => { this.leafAt[leaf] = i; this.leaves[leaf] = [leaf]; });
    tree.merges.forEach((m, i) => {
      const id = n + i;
      this.leafAt[id] = (this.leafAt[m.left] + this.leafAt[m.right]) / 2;
      this.ht[id] = m.height;
      this.leaves[id] = this.leaves[m.left].concat(this.leaves[m.right]);
    });
    this.invalidate();
  }
  tone(id) {
    const cl = this.tree.clusters;
    if (!cl) return C.text2;
    const first = cl[this.leaves[id][0]];
    return this.leaves[id].every((l) => cl[l] === first) ? PALETTE[first % PALETTE.length] : C.text3;
  }
  draw(ctx, p) {
    if (!this.tree) return;
    const n = this.names.length, M = this.tree.merges;
    const top = Math.max(1e-9, ...M.map((m) => m.height)) * 1.06;
    const sy = new Scale().domain(0, top).range(p.y + p.h, p.y);
    const slot = p.w / n;
    const px = (pos) => p.x + (pos + 0.5) * slot;
    const yt = linearTicks(0, top, Math.max(2, p.h / 38));
    drawYAxis(ctx, p, sy, yt.ticks, yt.step, (v) => fmtNum(v, 2));
    const mouse = this.mouse;
    let hit = -1;
    ctx.lineWidth = 1.5;
    M.forEach((m, i) => {
      const id = n + i, y = sy.px(m.height);
      const xl = px(this.leafAt[m.left]), xr = px(this.leafAt[m.right]);
      if (mouse && Math.abs(mouse.y - y) < 6 && mouse.x >= Math.min(xl, xr) - 4 && mouse.x <= Math.max(xl, xr) + 4) hit = i;
      for (const [c, x] of [[m.left, xl], [m.right, xr]]) {
        ctx.strokeStyle = this.tone(c);
        ctx.beginPath(); ctx.moveTo(x, sy.px(this.ht[c])); ctx.lineTo(x, y); ctx.stroke();
      }
      ctx.strokeStyle = this.tone(id);
      ctx.beginPath(); ctx.moveTo(xl, y); ctx.lineTo(xr, y); ctx.stroke();
    });
    ctx.lineWidth = 1;
    ctx.font = font(11);
    ctx.fillStyle = C.axis;
    ctx.textBaseline = 'middle';
    this.tree.order.forEach((leaf, i) => {
      ctx.save();
      ctx.translate(px(i), p.y + p.h + 8);
      ctx.rotate(-Math.PI / 2);
      ctx.textAlign = 'right';
      ctx.fillText(this.names[leaf], 0, 0);
      ctx.restore();
    });
    drawFrame(ctx, p);
    if (hit >= 0) {
      const m = M[hit], ids = this.leaves[n + hit].map((l) => this.names[l]);
      this.showTip(mouse.x, mouse.y, `Merge at distance ${fmtNum(m.height, 3)}`, [{ l: 'assets', v: String(m.size) }, { l: 'members', v: ids.length > 6 ? `${ids.slice(0, 6).join(', ')}, \u2026` : ids.join(', ') }]);
    } else this.hideTip();
  }
}

/** Bin one parameter column: [{label, idx[]}] per category, per distinct value or equal-width bins. */
function binColumn(col, kind, maxBins = 8) {
  const rows = col.map((v, i) => [v, i]).filter(([v]) => v != null);
  if (kind === 'cat') {
    const cats = [...new Set(rows.map(([v]) => v))].sort();
    return cats.map((c) => ({ label: String(c), idx: rows.filter(([v]) => v === c).map(([, i]) => i) }));
  }
  const vals = [...new Set(rows.map(([v]) => v))].sort((a, c) => a - c);
  if (vals.length <= maxBins) return vals.map((v) => ({ label: fmtNum(v), idx: rows.filter(([x]) => x === v).map(([, i]) => i) }));
  const lo = vals[0], hi = vals[vals.length - 1], w = (hi - lo) / maxBins;
  const bins = Array.from({ length: maxBins }, (_, k) => ({ label: fmtNum(lo + (k + 0.5) * w), idx: [] }));
  for (const [v, i] of rows) bins[Math.min(maxBins - 1, Math.floor((v - lo) / w))].idx.push(i);
  return bins.filter((bn) => bn.idx.length);
}

/** y against one parameter: a line for numbers, diamonds for categories (the x axis shows the labels). */
function paramPlot(host, yFmt) {
  const chart = new XYChart(host, { yFmt, xPad: 0.05 });
  const set = (kind, name, x, y, label) => {
    const cats = kind === 'cat' ? x : null;
    chart.opts.xLabel = name;
    chart.opts.xFmt = cats ? (v) => (Number.isInteger(v) && cats[v] !== undefined ? cats[v] : '') : null;
    const xs = cats ? x.map((_, i) => i) : x;
    chart.set(cats ? [] : [{ label, color: C.c1, x: xs, y, width: 1.6 }], xs.map((v, i) => ({ x: v, y: y[i], color: C.c1, size: 4, label })));
  };
  return { chart, set };
}

/**
 * Explanations are shared with the app. Preserve unknown or legacy prose, never assume eligibility.
 */
const STUDY_REASONS = {
  contaminated: "The holdout was contaminated.",
  touching_lockbox: "Trials used holdout data.",
  after_open: "Trials were added after the holdout was opened.",
  lockbox_data_changed: "The holdout data changed.",
  lockbox_reused: "Another study opened this holdout, or one it cannot be told apart from.",
  lockbox_incomplete: "A holdout run did not finish successfully.",
  late_seal: "The holdout was sealed after trials began.",
  ledger_gap: "Trial records are missing or out of sequence.",
  mixed_clocks_or_bases: "Return frequencies or risk-free assumptions differ.",
  unsealed: "No holdout was sealed.",
  unknown_seal_order: "The seal time relative to the trials is unknown.",
  lockbox_reuse_unknown: "An older record of another study's holdout overlaps these dates without naming its symbols.",
  unstamped: "Some trials have no timestamps.",
  unknown_basis: "The return convention is unknown.",
  incomplete_cohort: "Not all trials share a time grid.",
  insufficient: "Not enough comparable observations.",
  repeated_configs: "Some configurations were repeated.",
  high_pbo: "PBO exceeds 50%.",
  pbo_unavailable: "PBO could not be estimated.",
  low_trial_dispersion: "The trials' Sharpe ratios vary less than unskilled trials with the same correlations would; they look like a selected subset.",
  seen_in_other_study: "Some trials were already recorded in another study, so too few trials are counted here.",
};
function studyReasons(S, lang = document.documentElement.lang) {
  const reasons = S.eligibility == null ? ['This study report predates eligibility labels, so its verdict is read as limited.'] : (S.eligibility_reasons || []);
  return reasons.map((code) => {
    const reason = Object.hasOwn(STUDY_REASONS, code) ? STUDY_REASONS[code] : String(code);
    return lang === 'vi' ? tr(reason) : reason;
  }).join(' ');
}
function eligibilityOf(S) {
  const LABELS = { blocked: 'blocked', limited: 'limited', eligible_within_record: 'eligible within the recorded study' };
  const WHY = { blocked: 'Do not rely on the verdict.', limited: 'Rely on the verdict only with its caveats.', eligible_within_record: 'The verdict holds for the trials recorded in this study only.' };
  const key = S.eligibility || 'limited';
  return { label: LABELS[key] || key, why: studyReasons(S) || WHY[key] || '' };
}

function buildOptimization(root, d) {
  const T = d.trials, W = d.walk_forward, S = d.study, B = d.best;
  const st = [];
  if (T) {
    st.push('The best of ', b(fmtNum(mv(d, 'n_trials'), 0)), ' trials scored ', b(fmtNum(B.score)), ` on ${d.objective} with ${paramText(B.params)}.`);
  }
  if (S) {
    if (isNum(S.deflated_sharpe)) {
      st.push(' The study winner\u2019s deflated Sharpe is ', b(fmt2(S.deflated_sharpe)), S.deflated_sharpe < 0.95 ? ', below the 0.95 threshold of the numerical verdict' : ', at or above the 0.95 threshold of the numerical verdict',
        isNum(S.pbo) ? `; the probability of backtest overfitting is ${fmt2(S.pbo)}.` : '.');
    } else if (!isNum(S.best_sharpe)) st.push(' ', 'No comparable study winner.');
    st.push(' Eligibility: ', b(eligibilityOf(S).label), '.');
  }
  if (W) {
    const om = W.oos_metrics;
    st.push(T ? ' ' : '', 'Walk-forward over ', b(fmtNum(mv(d, 'folds'), 0)), ' folds returned ', b(signedPct(om.total_return)), ' out of sample',
      isNum(om.sharpe) ? ` (Sharpe ${fmtNum(om.sharpe)})` : '', isNum(W.selection_percentile) ? `; the chosen set ranked at the ${pctRank(W.selection_percentile)} of its fold\u2019s candidates on average.` : '.');
  }
  const grid = rlHead(root, d, {
    statement: st,
    heads: [
      { key: 'best_score', ctx: (m, by) => `${d.objective}, ${fmtMetric(by.n_evaluated && by.n_evaluated.value, 'int')} evaluated` },
      { key: 'dsr', ctx: () => 'deflated Sharpe; below 0.95 looks like luck' },
      { key: 'oos_return', signed: true, ctx: () => 'stitched out of sample' },
      { key: 'oos_sharpe', ctx: () => 'out of sample, annualised' },
      { key: 'pbo', ctx: () => 'probability of backtest overfitting' },
    ],
  });

  if (T) {
    const names = Object.keys(T.params);
    const budgets = [...new Set(T.budget)].sort((a, c) => a - c), top = budgets[budgets.length - 1];
    const paramAt = (i) => Object.fromEntries(names.map((k) => [k, T.params[k][i]]));
    const use = T.trial.map((_, i) => i).filter((i) => isNum(T.score[i]) && T.budget[i] === top);

    const op = addPanel(grid, 'Objective by trial', 's8', 'h-md', { hint: `one dot per trial \u00b7 line = best so far${budgets.length > 1 ? ' at the top budget' : ''} \u00b7 highlighted = chosen` });
    const scatter = new ScatterChart(op.host, {
      xLabel: 'trial',
      tip: (i) => ({ h: `trial ${T.trial[i]}${T.cached[i] ? ' (cached)' : ''}`, rows: [{ l: 'score', v: fmtNum(T.score[i]) }, ...(budgets.length > 1 ? [{ l: 'budget', v: fmtNum(T.budget[i]) }] : []), ...Object.entries(paramAt(i)).map(([k, v]) => ({ l: optTitle(k), v: paramVal(v) }))] }),
    });
    let run = -Infinity;
    const bestSoFar = T.trial.map((_, i) => { if (isNum(T.score[i]) && T.budget[i] === top) run = Math.max(run, T.score[i]); return run === -Infinity ? NaN : run; });
    scatter.set(
      { x: T.trial, y: T.score.map(num), color: T.trial.map((t, i) => (t === B.trial ? C.ink : budgets.length > 1 ? PALETTE[budgets.indexOf(T.budget[i]) % PALETTE.length] : C.c1)) },
      [{ x: T.trial, y: bestSoFar, color: C.ink, step: true, width: 1.2 }],
    );

    const bp = addPanel(grid, 'Best configuration', 's4', 'h-md', { hint: `trial ${B.trial}, higher is better` });
    bp.host.classList.add('vq-pad');
    const facts = [['Score', fmtNum(B.score)], ['Objective', d.objective], ['Sampler', d.sampler], ...Object.entries(B.params).map(([k, v]) => [optTitle(k), paramVal(v)])];
    for (const [k, v] of Object.entries(B.metrics)) if (isNum(v) && k !== 'periods') facts.push([optTitle(k), fmtNum(v)]);
    dlBox(bp.host, facts);

    grid.append(section('What drives the score'));
    if (d.importance.length) {
      const ip = addPanel(grid, 'Parameter importance', 's4', 'h-md', { hint: 'share of score variance one parameter explains alone' });
      const { bars, ticks } = catBars(d.importance.map((e) => ({ label: e.param, y: e.importance, color: C.c1, rows: [{ l: 'importance', v: fmtPct(e.importance, 1) }, { l: 'trials', v: fmtNum(e.n, 0) }] })));
      new BarChart(ip.host, { xTicks: ticks, yFmt: pct0, valueLabel: 'Importance' }).set(bars);
    }
    const mnames = Object.keys(d.marginal);
    if (mnames.length) {
      const mp = addPanel(grid, 'Mean score by parameter', 's4', 'h-md', { hint: 'other parameters vary at random' });
      let mk = mnames[0];
      const plot = paramPlot(mp.host, null);
      const redraw = () => { const M = d.marginal[mk]; plot.set(M.kind, mk, M.x, M.y, 'mean score'); };
      if (mnames.length > 1) mp.header.append(selectEl('Parameter', mnames.map((k) => [k, k]), mk, (v) => { mk = v; redraw(); }));
      redraw();
    }
    const sliceNames = names.filter((k) => use.some((i) => T.params[k][i] != null));
    if (sliceNames.length >= 2) {
      const ranked = d.importance.map((e) => e.param).filter((k) => sliceNames.includes(k));
      let xk = ranked[0] || sliceNames[0], yk = ranked[1] || sliceNames.find((k) => k !== xk);
      const sp = addPanel(grid, 'Two-parameter slice', 's4', 'h-md', { hint: 'mean score per cell, trials at the top budget' });
      const mc = new MatrixChart(sp.host, { mode: 'seq', fmt: (v) => fmtNum(v), valueLabel: 'Mean score', margin: { l: 64, t: 22, b: 30 } });
      const drawSlice = () => {
        const xb = binColumn(use.map((i) => T.params[xk][i]), d.param_kinds[xk]), yb = binColumn(use.map((i) => T.params[yk][i]), d.param_kinds[yk]);
        const cell = yb.map((yy) => xb.map((xx) => { const hit = yy.idx.filter((j) => xx.idx.includes(j)); return hit.length ? mean(hit.map((j) => T.score[use[j]])) : NaN; }));
        mc.opts.tipRows = (r, c) => [{ l: 'trials', v: String(yb[r].idx.filter((j) => xb[c].idx.includes(j)).length) }];
        mc.set(yb.map((v) => v.label), xb.map((v) => v.label), cell);
      };
      sp.header.append(selectEl('Columns', sliceNames.map((k) => [k, `x: ${k}`]), xk, (v) => { xk = v; drawSlice(); }), selectEl('Rows', sliceNames.map((k) => [k, `y: ${k}`]), yk, (v) => { yk = v; drawSlice(); }));
      drawSlice();
    }

    const pp = addPanel(grid, 'Parallel coordinates', 's8', 'h-lg', { hint: 'one line per trial at the top budget \u00b7 blue = higher score \u00b7 bold = chosen \u00b7 last axis = score' });
    const scores = use.map((i) => T.score[i]);
    const slo = Math.min(...scores), shi = Math.max(...scores);
    const axes = names.map((k) => {
      const col = use.map((i) => T.params[k][i]);
      if (d.param_kinds[k] === 'cat') {
        const cats = [...new Set(col.filter((v) => v != null))].sort();
        return { name: k, cats, norm: col.map((v) => (v == null ? NaN : cats.length > 1 ? cats.indexOf(v) / (cats.length - 1) : 0.5)) };
      }
      const f = col.filter(isNum), lo = Math.min(...f), hi = Math.max(...f);
      return { name: k, lo, hi, fmt: (v) => fmtNum(v), norm: col.map((v) => (isNum(v) ? (v - lo) / (hi - lo || 1) : NaN)) };
    });
    axes.push({ name: 'score', lo: slo, hi: shi, fmt: (v) => fmtNum(v), norm: scores.map((v) => (v - slo) / (shi - slo || 1)) });
    new ParallelChart(pp.host, { tip: (j) => { const i = use[j]; return { h: `trial ${T.trial[i]}`, rows: [{ l: 'score', v: fmtNum(T.score[i]) }, ...Object.entries(paramAt(i)).map(([k, v]) => ({ l: optTitle(k), v: paramVal(v) }))] }; } })
      .set(axes, scores, use.findIndex((i) => T.trial[i] === B.trial));

    const hp = addPanel(grid, 'Score distribution', 's4', 'h-lg', { hint: `${use.length} scored trials \u00b7 line = chosen` });
    if (use.length > 1 && shi > slo) new BarChart(hp.host, { xFmt: (v) => fmtNum(v), yFmt: countFmt, valueLabel: 'Trials', vlines: [{ x: B.score, label: `chosen ${fmtNum(B.score)}`, color: C.ink }] }).set(binBars(scores, clamp(Math.ceil(Math.sqrt(use.length)) + 2, 6, 24), () => C.c1, (a, c) => `${fmtNum(a)} \u2026 ${fmtNum(c)}`));
    else hp.host.append(el('p', { class: 'vq-note', text: 'Too few distinct scores to draw a distribution.' }));
  }

  if (S) {
    grid.append(section('Selection bias: how much of the winning score is luck?'));
    const rows = [
      ['Deflated Sharpe', fmt3(S.deflated_sharpe), `Probability that the best trial\u2019s true Sharpe beats the best of ${S.n_trials} unskilled trials; below about 0.95 it is not distinguishable from luck.`],
      ['Best trial Sharpe', fmt2(S.best_sharpe), 'Annualised Sharpe ratio of the best trial in the study.'],
      ['Expected best by luck', isNum(S.expected_max_sharpe) ? fmtNum(S.expected_max_sharpe, 4) : NA, 'Per-period Sharpe the best of that many unskilled trials would reach.'],
      ['Probability of overfitting', isNum(S.pbo) ? fmt3(S.pbo) : NA, isNum(S.pbo) ? 'Share of train/test splits where the in-sample winner lands below the median out of sample (CSCV).' : `Not computed${S.pbo_reason ? `: ${S.pbo_reason}` : ''}.`],
      ['Trials counted', fmtNum(S.n_trials, 0), `${fmtNum(S.n_unique_configs, 0)} distinct configurations recorded in study \u201c${S.name}\u201d.`],
      ['Numerical verdict', optTitle(S.verdict), 'Numerical label only: significant needs a deflated Sharpe of at least 0.95. Read it with the eligibility below.'],
      ['Eligibility', eligibilityOf(S).label, eligibilityOf(S).why],
      ...S.notes.map((n) => ['Note', '', n]),
    ].map(([label, value, why]) => ({ label, value, why }));
    tablePanel(grid, 'Study report', 's12', [
      { k: 'label', l: 'Diagnostic', f: (v) => v }, { k: 'value', l: 'Value', f: (v) => v }, { k: 'why', l: 'Reading', f: (v) => v, cls: () => 'wide' },
    ], rows, { maxHeight: 280 }, { hint: 'counts only trials recorded in the study, so the deflation is a floor' });
  }

  if (W) {
    grid.append(section('Walk-forward: parameters chosen on the past, scored on the next window'));
    const F = W.folds, ST = W.stitched, nf = F.fold.length;
    const ep = addPanel(grid, 'Stitched out-of-sample equity', 's7', 'h-md', { hint: `test windows compounded in order, start = ${fmtNum(ST.initial)} \u00b7 ticks = fold starts` });
    new TimeChart(ep.host, { yFmt: (v) => fmtNum(v, 3) }).setLayers([
      { type: 'hline', y: ST.initial, color: C.bench },
      { type: 'line', x: ST.t, y: ST.equity, color: C.ink, label: 'out-of-sample equity', width: 1.6, fmt: (v) => fmtNum(v, 3) },
      { type: 'vmarks', x: F.test_start, color: alpha(C.text3, 0.7), noscale: true, noTip: true },
    ]);
    const pcp = addPanel(grid, 'Selection percentile by fold', 's5', 'h-md', { hint: 'rank of the chosen set among the fold\u2019s candidates on test data \u00b7 dashed = median' });
    const { bars, ticks } = catBars(F.fold.map((f, i) => ({ label: `#${f}`, y: isNum(F.percentile[i]) ? F.percentile[i] : 0, color: isNum(F.percentile[i]) ? C.c1 : C.bench, rows: [{ l: 'percentile', v: pctRank(F.percentile[i]) }, { l: 'candidates', v: fmtNum(F.n_candidates[i], 0) }] })));
    new BarChart(pcp.host, { xTicks: ticks, yFmt: pct0, hlines: [{ y: 0.5, color: C.bench }], valueLabel: 'Percentile' }).set(bars);

    const pnames = Object.keys(F.params);
    if (pnames.length) {
      const fp = addPanel(grid, 'Chosen parameter by fold', 's6', 'h-md', { hint: 'a stable choice stays flat; a wandering one is fitting noise' });
      let pk = pnames[0];
      const chart = new XYChart(fp.host, { xLabel: 'fold', yFmt: (v) => fmtNum(v), xFmt: (v) => (Number.isInteger(v) ? String(v) : ''), xPad: 0.06 });
      const redraw = () => {
        const cats = W.param_kinds[pk] === 'cat' ? [...new Set(F.params[pk].filter((v) => v != null))].sort() : null;
        const y = F.params[pk].map((v) => (v == null ? NaN : cats ? cats.indexOf(v) : v));
        chart.opts.yFmt = cats ? (v) => (Number.isInteger(v) && cats[v] !== undefined ? cats[v] : '') : (v) => fmtNum(v);
        chart.set([{ label: pk, color: C.c1, x: F.fold, y, width: 1.6, step: true, points: true }], []);
      };
      if (pnames.length > 1) fp.header.append(selectEl('Parameter', pnames.map((k) => [k, k]), pk, (v) => { pk = v; redraw(); }));
      redraw();
    }
    const stRows = Object.entries(W.stability).map(([name, s]) => ({ name, kind: s.kind === 'cat' ? 'category' : 'number', stability: s.stability, change_rate: s.change_rate }));
    tablePanel(grid, 'Parameter stability', 's6', [
      { k: 'name', l: 'Parameter', f: (v) => v }, { k: 'kind', l: 'Type', f: (v) => v },
      { k: 'stability', l: 'Stability (1 = same every fold)', f: fmt2 }, { k: 'change_rate', l: 'Folds where it changed', f: (v) => (isNum(v) ? fmtPct(v, 0) : NA) },
    ], stRows, { maxHeight: 220 }, { hint: `${nf} folds` });
    const foldRows = F.fold.map((f, i) => ({
      fold: f, train: `${fmtDate(F.train_start[i])} to ${fmtDate(F.train_end[i])}`, test: `${fmtDate(F.test_start[i])} to ${fmtDate(F.test_end[i])}`,
      train_score: F.train_score[i], test_score: F.test_score[i], test_return: F.test_return[i], percentile: F.percentile[i], n_candidates: F.n_candidates[i],
      params: paramText(Object.fromEntries(pnames.map((k) => [k, F.params[k][i]]))),
    }));
    tablePanel(grid, 'Folds', 's12', [
      { k: 'fold', l: 'Fold', f: (v) => String(v) }, { k: 'train', l: 'Train window', f: (v) => v }, { k: 'test', l: 'Test window', f: (v) => v },
      { k: 'train_score', l: 'Train score', f: numOrDash }, { k: 'test_score', l: 'Test score', f: numOrDash, cls: (r) => sgn(r.test_score) },
      { k: 'test_return', l: 'Test return', f: pctOrDash, cls: (r) => sgn(r.test_return) }, { k: 'percentile', l: 'Percentile', f: (v) => (isNum(v) ? fmtPct(v, 0) : NA) },
      { k: 'n_candidates', l: 'Candidates', f: (v) => fmtNum(v, 0) }, { k: 'params', l: 'Chosen parameters', f: (v) => v, cls: () => 'wide' },
    ], foldRows, { sortKey: 'fold', maxHeight: 300 }, { hint: 'train score is the search objective; test score is the same objective out of sample' });
  }

  if (T) {
    grid.append(section('All trials'));
    const names = Object.keys(T.params), mnames = ['sharpe', 'total_return', 'max_drawdown'].filter((k) => T.metrics[k]);
    const rows = T.trial.map((t, i) => ({ trial: t, budget: T.budget[i], score: T.score[i], cached: T.cached[i] ? 'yes' : 'no', ...Object.fromEntries(names.map((k) => [`p_${k}`, T.params[k][i]])), ...Object.fromEntries(mnames.map((k) => [`m_${k}`, T.metrics[k][i]])) }));
    tablePanel(grid, 'Trials', 's12', [
      { k: 'trial', l: 'Trial', f: (v) => String(v) }, { k: 'budget', l: 'Budget', f: (v) => fmtNum(v) },
      { k: 'score', l: 'Score', f: numOrDash, cls: (r) => (r.trial === B.trial ? 'pos' : '') },
      ...names.map((k) => ({ k: `p_${k}`, l: k, f: paramVal, align: d.param_kinds[k] === 'cat' ? 'l' : 'r' })),
      ...mnames.map((k) => ({ k: `m_${k}`, l: optTitle(k), f: numOrDash })), { k: 'cached', l: 'Cached', f: (v) => v },
    ], rows, { sortKey: 'score', asc: false, maxHeight: 380 }, { hint: 'click a header to sort \u00b7 trials the engine rejected carry no score' });
  }
  root.append(el('p', { class: 'vq-note', text: 'Picking the best of many noisy scores is optimistic by construction. Parameter importance counts one-parameter effects only: two parameters that matter together can both look unimportant. The deflated Sharpe compares the winner with the best of as many unskilled trials as the study recorded; walk-forward scores are the honest ones, because no test bar influenced the choice.' }));
}

/** Quantile colour: lowest = loss colour, middle = reference grey, highest = gain colour. */
function quantileColor(q, Q) {
  const t = Q > 1 ? (q - 1) / (Q - 1) : 0.5;
  return t < 0.5 ? lerpColor(hex(C.down), hex(C.bench), t * 2) : lerpColor(hex(C.bench), hex(C.up), (t - 0.5) * 2);
}
const hintOf = (p) => {
  let h = p.root.querySelector('.hint');
  if (!h) { h = el('span', { class: 'hint' }); p.header.querySelector('.grow').after(h); }
  return h;
};
const monthNames = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];

function buildFactor(root, d) {
  const H = d.horizons, Q = d.quantiles;
  let hor = H[0];
  const sumRows = colRows(d.summary), first = sumRows.find((r) => r.horizon === H[0]);
  const spread = mv(d, 'spread');
  const nDates = mv(d, 'n_dates');
  const grid = rlHead(root, d, {
    statement: ['Rank IC averaged ', b(isNum(mv(d, 'mean_ic')) ? fmtNum(mv(d, 'mean_ic'), 3) : NA), ` over ${fmtNum(nDates, 0)} dates at the ${H[0]}-period horizon (t = `, b(fmt2(first.t_stat)), '); the top quantile ',
      isNum(spread) ? (spread >= 0 ? 'beat' : 'lagged') : 'compared with', ' the bottom by ', b(isNum(spread) ? fmtPct(Math.abs(spread)) : NA), ' per period, with ', b(isNum(mv(d, 'turnover')) ? fmtPct(mv(d, 'turnover'), 0) : NA), ' mean turnover.'],
    heads: [
      { key: 'mean_ic', ctx: () => `rank correlation with forward return, ${H[0]}-period` },
      { key: 'ic_ir', ctx: () => 'mean IC over its standard deviation' },
      { key: 'spread', signed: true, ctx: () => `Q${Q} minus Q1, per ${H[0]}-period return` },
      { key: 'turnover', ctx: () => 'share of a quantile that changes each date' },
    ],
  });
  const subs = [], sels = [];
  const horizonSel = () => {
    const s = selectEl('Horizon', H.map((h) => [String(h), `${h}-period`]), String(hor), (v) => { hor = Number(v); sels.forEach((o) => { o.value = v; }); subs.forEach((f) => f()); });
    sels.push(s);
    return s;
  };
  const multi = H.length > 1;
  const withSel = (p) => { if (multi) p.header.append(horizonSel()); return p; };

  // ---- quantile returns and their cumulative path
  const qRows = (h) => colRows(d.quantile_returns).filter((r) => r.horizon === h).sort((a, c) => a.quantile - c.quantile);
  const qp = withSel(addPanel(grid, 'Mean return by factor quantile', d.cumulative ? 's5' : 's12', 'h-md', { hint: '' }));
  const qc = new BarChart(qp.host, { yFmt: (v) => fmtPct(v, 2), valueLabel: 'Mean return' });
  const drawQ = () => {
    const rows = qRows(hor);
    const { bars, ticks } = catBars(rows.map((r) => ({ label: `Q${r.quantile}`, y: isNum(r.mean_return) ? r.mean_return : 0, color: isNum(r.mean_return) && r.mean_return < 0 ? C.down : C.up, rows: [{ l: 'mean return', v: isNum(r.mean_return) ? fmtPct(r.mean_return, 3) : NA }, { l: 'observations', v: fmtNum(r.count, 0) }] })));
    qc.opts.xTicks = ticks;
    qc.set(bars);
    const top = rows.find((r) => r.quantile === Q), low = rows.find((r) => r.quantile === 1);
    hintOf(qp).textContent = `${hor}-period forward return \u00b7 Q1 = lowest factor values${top && low && isNum(top.mean_return) && isNum(low.mean_return) ? ` \u00b7 Q${Q} minus Q1 ${signedPct(top.mean_return - low.mean_return)}` : ''}`;
  };
  subs.push(drawQ);
  drawQ();
  if (d.cumulative) {
    const cp = withSel(addPanel(grid, 'Cumulative return by quantile', 's7', 'h-md', { hint: '' }));
    const chart = new TimeChart(cp.host, { yFmt: (v) => fmtPct(v, 1) });
    const drawC = () => {
      const c = d.cumulative.find((e) => e.horizon === hor);
      if (!c || !c.t.length) { chart.setLayers([]); hintOf(cp).textContent = 'no dates with every quantile filled'; return; }
      chart.setLayers([
        { type: 'hline', y: 0 },
        ...c.quantiles.map((s) => ({ type: 'line', x: c.t, y: s.values, color: quantileColor(s.quantile, Q), label: `Q${s.quantile}`, width: s.quantile === 1 || s.quantile === Q ? 1.8 : 1.2, fmt: (v) => fmtPct(v, 2) })),
      ]);
      hintOf(cp).textContent = `compounded on every ${hor === 1 ? '' : `${ordinal(hor)} `}date so overlapping returns count once \u00b7 ${c.t.length} periods`;
    };
    subs.push(drawC);
    drawC();
  }

  // ---- information coefficient
  grid.append(section('Information coefficient'));
  const icBy = {};
  d.ic.t.forEach((t, i) => {
    const slot = icBy[d.ic.horizon[i]] || (icBy[d.ic.horizon[i]] = { t: [], v: [] });
    slot.t.push(t); slot.v.push(num(d.ic.ic[i]));
  });
  const ip = withSel(addPanel(grid, 'Rank IC by date', 's8', 'h-md', { hint: '' }));
  const ic = new TimeChart(ip.host, { yFmt: (v) => fmtNum(v, 2) });
  const drawIc = () => {
    const s = icBy[hor] || { t: [], v: [] };
    const w = clamp(Math.round(s.t.length / 8), 3, 21);
    const roll = s.v.map((_, i) => { const win = s.v.slice(Math.max(0, i - w + 1), i + 1).filter(isNum); return i + 1 >= w && win.length ? mean(win) : NaN; });
    ic.setLayers([
      { type: 'hline', y: 0, color: C.bench },
      { type: 'bars', x: s.t, y: s.v, color: C.bench, pos: alpha(C.up, 0.55), neg: alpha(C.down, 0.55), label: 'IC', fmt: (v) => fmtNum(v, 3) },
      { type: 'line', x: s.t, y: roll, color: C.ink, label: `${w}-date mean`, width: 1.6, fmt: (v) => fmtNum(v, 3) },
    ]);
    hintOf(ip).textContent = `${hor}-period forward return \u00b7 ${s.t.length} dates \u00b7 line = ${w}-date rolling mean`;
  };
  subs.push(drawIc);
  drawIc();
  const hp = withSel(addPanel(grid, 'IC distribution', 's4', 'h-md', { hint: '' }));
  const hc = new BarChart(hp.host, { xFmt: (v) => fmtNum(v, 2), yFmt: countFmt, valueLabel: 'Dates' });
  const drawHist = () => {
    const v = (icBy[hor] ? icBy[hor].v : []).filter(isNum);
    if (v.length < 2) { hc.set([]); hintOf(hp).textContent = 'too few dates'; return; }
    const m = mean(v);
    hc.opts.vlines = [{ x: m, color: C.ink }, { x: 0, color: C.bench, dash: [4, 3], width: 1 }];
    hc.set(binBars(v, clamp(Math.ceil(Math.sqrt(v.length)) + 2, 8, 30), (x) => (x >= 0 ? C.up : C.down), (a, c) => `${fmtNum(a, 3)} \u2026 ${fmtNum(c, 3)}`));
    hintOf(hp).textContent = `${hor}-period \u00b7 mean ${fmtNum(m, 3)} (line) \u00b7 standard deviation ${fmtNum(sd(v), 3)}`;
  };
  subs.push(drawHist);
  drawHist();

  const mp = withSel(addPanel(grid, 'Monthly mean IC', 's7', new Set(d.ic_monthly.month.map((m) => m.slice(0, 4))).size > 3 ? 'h-md' : 'h-sm', { hint: '' }));
  const mc = new MatrixChart(mp.host, { mode: 'div', fmt: (v) => fmtNum(v, 2), valueLabel: 'Mean IC', margin: { l: 48, t: 22, b: 6 } });
  const drawMonthly = () => {
    const M = d.ic_monthly, idx = M.month.map((_, i) => i).filter((i) => M.horizon[i] === hor);
    const years = [...new Set(idx.map((i) => M.month[i].slice(0, 4)))].sort();
    const cells = years.map(() => new Array(12).fill(NaN)), count = years.map(() => new Array(12).fill(0));
    for (const i of idx) { const y = years.indexOf(M.month[i].slice(0, 4)), m = Number(M.month[i].slice(5, 7)) - 1; cells[y][m] = num(M.mean_ic[i]); count[y][m] = M.n_dates[i]; }
    mc.opts.tipRows = (r, c) => [{ l: 'dates', v: String(count[r][c]) }];
    mc.set(years, monthNames, cells);
    hintOf(mp).textContent = `${hor}-period \u00b7 average of the daily ICs in each month`;
  };
  subs.push(drawMonthly);
  drawMonthly();
  const dp = addPanel(grid, 'IC by horizon', 's5', new Set(d.ic_monthly.month.map((m) => m.slice(0, 4))).size > 3 ? 'h-md' : 'h-sm', { hint: 'mean IC \u00b7 bar = 95% interval' });
  const { bars: dbars, ticks: dticks } = catBars(sumRows.map((r) => {
    const se = isNum(r.std_ic) && r.n_dates > 0 ? r.std_ic / Math.sqrt(r.n_dates) : NaN;
    return { label: `${r.horizon}`, y: isNum(r.mean_ic) ? r.mean_ic : 0, color: isNum(r.mean_ic) && r.mean_ic < 0 ? C.down : C.c1, lo: isNum(se) ? r.mean_ic - 1.96 * se : undefined, hi: isNum(se) ? r.mean_ic + 1.96 * se : undefined, rows: [{ l: 'mean IC', v: fmtNum(r.mean_ic, 4) }, { l: 't-statistic', v: fmt2(r.t_stat) }, { l: 'IC > 0', v: isNum(r.hit_rate) ? fmtPct(r.hit_rate, 0) : NA }] };
  }));
  new BarChart(dp.host, { xTicks: dticks, yFmt: (v) => fmtNum(v, 2), valueLabel: 'Mean IC' }).set(dbars);

  // ---- turnover, rank persistence, groups
  grid.append(section('Turnover and persistence'));
  const T = d.turnover;
  const byQ = {};
  T.t.forEach((t, i) => { (byQ[T.quantile[i]] || (byQ[T.quantile[i]] = { t: [], v: [] })).t.push(t); byQ[T.quantile[i]].v.push(num(T.turnover[i])); });
  const qs = Object.keys(byQ).map(Number).sort((a, c) => a - c);
  const tb = addPanel(grid, 'Mean turnover by quantile', 's4', 'h-md', { hint: 'share of a quantile\u2019s names that were not in it on the previous date' });
  const tcat = catBars(qs.map((q) => ({ label: `Q${q}`, y: mean(byQ[q].v.filter(isNum)), color: C.c1, rows: [{ l: 'mean turnover', v: fmtPct(mean(byQ[q].v.filter(isNum)), 1) }] })));
  new BarChart(tb.host, { xTicks: tcat.ticks, yFmt: pct0, valueLabel: 'Turnover' }).set(tcat.bars);
  const tp = addPanel(grid, 'Turnover over time', 's8', 'h-md', { hint: 'a factor that flips its extremes every date is expensive to trade' });
  new TimeChart(tp.host, { yFmt: pct0 }).setLayers(qs.filter((q) => q === 1 || q === Q).map((q) => ({ type: 'line', x: byQ[q].t, y: byQ[q].v, color: quantileColor(q, Q), label: `Q${q}`, width: 1.4, fmt: (v) => fmtPct(v, 1) })));
  if (d.rank_autocorr) {
    const R = d.rank_autocorr, periods = [...new Set(R.period)].sort((a, c) => a - c);
    const rp = addPanel(grid, 'Rank autocorrelation', 's6', 'h-md', { hint: 'correlation of today\u2019s cross-sectional ranks with those p dates ago \u00b7 near 1 = slow factor' });
    new TimeChart(rp.host, { yFmt: (v) => fmtNum(v, 2) }).setLayers([
      { type: 'hline', y: 0 },
      ...periods.map((p, k) => { const idx = R.ts.map((_, i) => i).filter((i) => R.period[i] === p); return { type: 'line', x: idx.map((i) => R.ts[i]), y: idx.map((i) => num(R.autocorr[i])), color: PALETTE[k % PALETTE.length], label: `lag ${p}`, width: 1.4, fmt: (v) => fmtNum(v, 3) }; }),
    ]);
  }
  if (d.ic_by_group) {
    const G = d.ic_by_group, groups = [...new Set(G.group)];
    const gp = withSel(addPanel(grid, 'IC by group', 's6', 'h-md', { hint: '' }));
    const gc = new BarChart(gp.host, { yFmt: (v) => fmtNum(v, 2), valueLabel: 'Mean IC' });
    const drawG = () => {
      const items = groups.map((g) => G.group.findIndex((x, i) => x === g && G.horizon[i] === hor)).filter((i) => i >= 0).map((i) => {
        const se = isNum(G.std_ic[i]) && G.n_dates[i] > 0 ? G.std_ic[i] / Math.sqrt(G.n_dates[i]) : NaN;
        return { label: G.group[i], y: isNum(G.mean_ic[i]) ? G.mean_ic[i] : 0, color: isNum(G.mean_ic[i]) && G.mean_ic[i] < 0 ? C.down : C.c1, lo: isNum(se) ? G.mean_ic[i] - 1.96 * se : undefined, hi: isNum(se) ? G.mean_ic[i] + 1.96 * se : undefined, rows: [{ l: 'mean IC', v: fmtNum(G.mean_ic[i], 4) }, { l: 't-statistic', v: fmt2(G.t_stat[i]) }, { l: 'dates', v: fmtNum(G.n_dates[i], 0) }] };
      });
      const cat = catBars(items);
      gc.opts.xTicks = cat.ticks;
      gc.set(cat.bars);
      hintOf(gp).textContent = `${hor}-period \u00b7 mean IC within each group, with a 95% interval`;
    };
    subs.push(drawG);
    drawG();
  }

  // ---- tables
  grid.append(section('Statistics'));
  tablePanel(grid, 'IC summary', 's12', [
    { k: 'horizon', l: 'Horizon', f: (v) => `${v}-period` }, { k: 'mean_ic', l: 'Mean IC', f: (v) => (isNum(v) ? fmtNum(v, 4) : NA), cls: (r) => sgn(r.mean_ic) },
    { k: 'std_ic', l: 'Std', f: (v) => (isNum(v) ? fmtNum(v, 4) : NA) }, { k: 'ic_ir', l: 'IC information ratio', f: fmt2 }, { k: 't_stat', l: 't-statistic', f: fmt2 },
    { k: 'p_value', l: 'p', f: fmtP }, { k: 'hit_rate', l: 'IC > 0', f: (v) => (isNum(v) ? fmtPct(v, 0) : NA) }, { k: 'skew', l: 'Skew', f: fmt2 }, { k: 'kurtosis', l: 'Excess kurtosis', f: fmt2 },
    { k: 'n_dates', l: 'Dates', f: (v) => fmtNum(v, 0) },
  ], sumRows, { sortKey: 'horizon', maxHeight: 220 }, { hint: 't-test of mean IC = 0 across dates; forward returns of long horizons overlap, so read t with care' });
  if (d.spread_ci) {
    tablePanel(grid, 'Top-minus-bottom spread', 's6', [
      { k: 'horizon', l: 'Horizon', f: (v) => `${v}-period` }, { k: 'mean_spread', l: 'Mean spread', f: (v) => (isNum(v) ? fmtPct(v, 3) : NA), cls: (r) => sgn(r.mean_spread) },
      { k: 'ci_low', l: 'CI low', f: (v) => (isNum(v) ? fmtPct(v, 3) : NA) }, { k: 'ci_high', l: 'CI high', f: (v) => (isNum(v) ? fmtPct(v, 3) : NA) },
      { k: 't_stat', l: 't', f: fmt2 }, { k: 'p_value', l: 'p', f: fmtP }, { k: 'n_dates', l: 'Dates', f: (v) => fmtNum(v, 0) },
    ], colRows(d.spread_ci), { sortKey: 'horizon', maxHeight: 220 }, { hint: `Q${Q} minus Q1 \u00b7 Newey-West standard error with horizon \u2212 1 lags` });
  }
  if (d.factor_alpha_beta) {
    tablePanel(grid, 'Alpha and beta of the factor portfolio', 's6', [
      { k: 'horizon', l: 'Horizon', f: (v) => `${v}-period` }, { k: 'alpha', l: 'Alpha', f: (v) => (isNum(v) ? fmtPct(v, 3) : NA), cls: (r) => sgn(r.alpha) },
      { k: 'alpha_t', l: 'Alpha t', f: fmt2 }, { k: 'alpha_p', l: 'Alpha p', f: fmtP }, { k: 'beta', l: 'Beta', f: fmt2 }, { k: 'beta_t', l: 'Beta t', f: fmt2 },
      { k: 'r2', l: 'R\u00b2', f: fmt2 }, { k: 'n', l: 'Dates', f: (v) => fmtNum(v, 0) },
    ], colRows(d.factor_alpha_beta), { sortKey: 'horizon', maxHeight: 220 }, { hint: 'dollar-neutral portfolio weighted by the demeaned factor, against the market return supplied' });
  }
  if (d.factor_returns) {
    const FR = d.factor_returns, rows = H.map((h) => {
      const v = FR.factor_return.filter((x, i) => FR.horizon[i] === h && isNum(x));
      return { horizon: h, mean: mean(v), std: sd(v), hit: v.filter((x) => x > 0).length / (v.length || 1), n: v.length };
    });
    tablePanel(grid, 'Dollar-neutral factor portfolio', 's6', [
      { k: 'horizon', l: 'Horizon', f: (v) => `${v}-period` }, { k: 'mean', l: 'Mean return per date', f: (v) => fmtPct(v, 3), cls: (r) => sgn(r.mean) },
      { k: 'std', l: 'Std', f: (v) => fmtPct(v, 3) }, { k: 'hit', l: 'Dates > 0', f: (v) => fmtPct(v, 0) }, { k: 'n', l: 'Dates', f: (v) => fmtNum(v, 0) },
    ], rows, { sortKey: 'horizon', maxHeight: 220 }, { hint: 'gross exposure 1, no costs' });
  }
  root.append(el('p', { class: 'vq-note', text: 'Information coefficients are rank correlations between the factor and the forward return across names, computed per date. Quantile returns average the per-date bucket means; they ignore costs, capacity and VN price limits, and the forward returns of horizon h overlap, so neighbouring dates are not independent.' }));
}

// ---- event study ------------------------------------------------------------------------
const offsetText = (k) => (k < 0 ? `\u2212${-k}` : String(k));

function buildEventStudy(root, d) {
  const G = d.groups, g0 = G[0], last = g0.offset.length - 1, [lo, hi] = d.window;
  const multi = G.length > 1;
  const nEv = mv(d, 'events');
  const grid = rlHead(root, d, {
    statement: [`Over bars ${offsetText(lo)} to ${offsetText(hi)} around `, b(fmtNum(nEv, 0)), ' events', multi ? ` (${g0.name} group)` : '', ', the average cumulative abnormal return was ', b(signedPct(g0.car[last])),
      ` (t = ${fmt2(g0.t_stat[last])}, p = ${fmtP(g0.p_value[last])})${multi ? `; ${G.length - 1} more group${G.length > 2 ? 's' : ''} below.` : '.'}`],
    heads: [
      { key: 'car_end', signed: true, ctx: () => `average cumulative abnormal return, ${multi ? g0.name : 'all events'}` },
      { key: 't_end', ctx: () => 'cross-sectional t-statistic' },
      { key: 'p_end', ctx: () => 'two-sided p-value' },
      { key: 'events', ctx: (m, by) => `${fmtMetric(by.skipped && by.skipped.value, 'int')} skipped`, also: ['skipped'] },
    ],
  });
  const colorOf = (i) => (multi ? (G[i].name === 'all' ? C.ink : PALETTE[(i - 1) % PALETTE.length]) : C.ink);

  const cp = addPanel(grid, 'Cumulative abnormal return', 's8', 'h-lg', { hint: 'mean CAR by bar from the event \u00b7 band = bootstrap interval over events \u00b7 dashed = event bar' });
  new XYChart(cp.host, {
    xName: 'bar', xLabel: 'bars from the event (0 = first bar at or after it)', xFmt: (v) => (Number.isInteger(v) ? offsetText(v) : ''), yFmt: (v) => fmtPct(v, 1),
    vlines: [{ x: 0, label: 'event' }], legend: multi ? G.map((g, i) => [colorOf(i), g.name]) : null,
  }).set(G.map((g, i) => ({ label: multi ? g.name : 'CAR', color: colorOf(i), x: g.offset, y: g.car.map(num), lo: g.ci_low.map(num), hi: g.ci_high.map(num), width: 2 })));

  let gi = 0;
  const ap = addPanel(grid, 'Average abnormal return by bar', 's4', 'h-lg', { hint: '' });
  const ac = new BarChart(ap.host, { xFmt: (v) => (Number.isInteger(v) ? offsetText(v) : ''), yFmt: (v) => fmtPct(v, 2), valueLabel: 'Average abnormal return' });
  const drawAr = () => {
    const g = G[gi];
    ac.set(g.offset.map((k, i) => ({ x0: k - 0.42, x1: k + 0.42, y: isNum(g.avg_ar[i]) ? g.avg_ar[i] : 0, color: isNum(g.avg_ar[i]) && g.avg_ar[i] < 0 ? C.down : C.up, label: `bar ${offsetText(k)}`, rows: [{ l: 'average AR', v: isNum(g.avg_ar[i]) ? fmtPct(g.avg_ar[i], 3) : NA }, { l: 't-statistic', v: fmt2(g.ar_t_stat[i]) }, { l: 'events', v: fmtNum(g.n[i], 0) }] })));
    hintOf(ap).textContent = `${multi ? `${g.name} \u00b7 ` : ''}one bar per offset \u00b7 t-statistics in the tooltip`;
  };
  if (multi) ap.header.append(selectEl('Group', G.map((g, i) => [String(i), g.name]), '0', (v) => { gi = Number(v); drawAr(); drawHist(); }));
  drawAr();

  grid.append(section('Spread across events'));
  const E = d.events;
  const hp = addPanel(grid, 'Event CAR distribution', 's5', 'h-md', { hint: '' });
  const hc = new BarChart(hp.host, { xFmt: (v) => fmtPct(v, 1), yFmt: countFmt, valueLabel: 'Events' });
  const drawHist = () => {
    const name = G[gi].name, v = E.car.filter((x, i) => (name === 'all' || E.group[i] === name) && isNum(x));
    if (v.length < 2) { hc.set([]); hintOf(hp).textContent = 'too few events'; return; }
    const m = mean(v);
    hc.opts.vlines = [{ x: m, color: C.ink }, { x: 0, color: C.bench, dash: [4, 3], width: 1 }];
    hc.set(binBars(v, clamp(Math.ceil(Math.sqrt(v.length)) + 2, 8, 30), (x) => (x >= 0 ? C.up : C.down), (a, c) => `${fmtPct(a, 2)} \u2026 ${fmtPct(c, 2)}`));
    hintOf(hp).textContent = `${multi ? `${name} \u00b7 ` : ''}${v.length} events \u00b7 mean ${signedPct(m)} (line) \u00b7 ${v.filter((x) => x > 0).length} positive`;
  };
  drawHist();
  const endRows = G.map((g) => { const k = g.offset.length - 1; return { group: g.name, car: g.car[k], ci_low: g.ci_low[k], ci_high: g.ci_high[k], t: g.t_stat[k], p: g.p_value[k], n: g.n[k] }; });
  const endTitle = `CAR at bar ${offsetText(g0.offset[last])}`, endHint = `${d.model ? `${optTitle(d.model)} \u00b7 ` : ''}interval = percentile bootstrap over events`;
  if (multi) {
    tablePanel(grid, endTitle, 's7', [
      { k: 'group', l: 'Group', f: (v) => v }, { k: 'car', l: 'Mean CAR', f: pctOrDash, cls: (r) => sgn(r.car) }, { k: 'ci_low', l: 'CI low', f: pctOrDash }, { k: 'ci_high', l: 'CI high', f: pctOrDash },
      { k: 't', l: 't', f: fmt2 }, { k: 'p', l: 'p', f: fmtP }, { k: 'n', l: 'Events', f: (v) => fmtNum(v, 0) },
    ], endRows, { maxHeight: 220 }, { hint: endHint });
  } else {
    const er = endRows[0];
    const ep = addPanel(grid, endTitle, 's7', 'h-md', { hint: endHint });
    ep.host.classList.add('vq-pad');
    dlBox(ep.host, [['Mean CAR', signedPct(er.car), sgn(er.car)], ['Interval, low', pctOrDash(er.ci_low)], ['Interval, high', pctOrDash(er.ci_high)], ['t-statistic', fmt2(er.t)], ['p-value', fmtP(er.p)], ['Events', fmtNum(er.n, 0)]]);
  }

  grid.append(section('Detail'));
  const allRows = G.flatMap((g) => g.offset.map((k, i) => ({ group: g.name, offset: k, avg_ar: g.avg_ar[i], ar_t: g.ar_t_stat[i], car: g.car[i], se: g.se[i], t: g.t_stat[i], p: g.p_value[i], ci_low: g.ci_low[i], ci_high: g.ci_high[i], n: g.n[i] })));
  tablePanel(grid, 'By bar', 's12', [
    { k: 'group', l: 'Group', f: (v) => v }, { k: 'offset', l: 'Bar', f: (v) => offsetText(v) }, { k: 'avg_ar', l: 'Average AR', f: (v) => (isNum(v) ? fmtPct(v, 3) : NA), cls: (r) => sgn(r.avg_ar) },
    { k: 'ar_t', l: 'AR t', f: fmt2 }, { k: 'car', l: 'CAR', f: (v) => (isNum(v) ? fmtPct(v, 3) : NA), cls: (r) => sgn(r.car) }, { k: 'se', l: 'Std error', f: (v) => (isNum(v) ? fmtPct(v, 3) : NA) },
    { k: 't', l: 'CAR t', f: fmt2 }, { k: 'p', l: 'p', f: fmtP }, { k: 'ci_low', l: 'CI low', f: (v) => (isNum(v) ? fmtPct(v, 3) : NA) }, { k: 'ci_high', l: 'CI high', f: (v) => (isNum(v) ? fmtPct(v, 3) : NA) },
    { k: 'n', l: 'Events', f: (v) => fmtNum(v, 0) },
  ], allRows, { sortKey: multi ? 'group' : 'offset', maxHeight: 360 }, { hint: 'click a header to sort' });
  const evRows = E.car.map((car, i) => ({ symbol: E.symbol[i], t: E.t[i], group: E.group[i], car }));
  tablePanel(grid, 'Events', 's7', [
    { k: 't', l: 'Event time (UTC)', f: (v) => (isNum(v) ? fmtDateTime(v) : NA) }, { k: 'symbol', l: 'Symbol', f: (v) => v },
    ...(multi ? [{ k: 'group', l: 'Group', f: (v) => v }] : []), { k: 'car', l: 'CAR over the window', f: pctOrDash, cls: (r) => sgn(r.car) },
  ], evRows, { sortKey: 'car', asc: false, maxHeight: 320 }, { hint: `${evRows.length} events used` });
  if (d.skipped.length) {
    tablePanel(grid, 'Skipped events', 's5', [
      { k: 'symbol', l: 'Symbol', f: (v) => v }, { k: 'time', l: 'Time', f: (v) => v }, { k: 'reason', l: 'Reason', f: (v) => v, cls: () => 'wide' },
    ], d.skipped.map(([symbol, time, reason]) => ({ symbol, time, reason })), { maxHeight: 320 }, { hint: 'could not be measured' });
  }
  root.append(el('p', { class: 'vq-note', text: 'The abnormal return is the stock\u2019s return minus an expected return from the chosen model; the CAR adds those up from the first window bar. Standard errors and t-statistics are cross-sectional, so clustered events (many on one date) overstate the evidence. Daily price limits on HOSE and HNX truncate the reaction on day 0.' }));
}

// ---- high-frequency backtest ------------------------------------------------------------
const hftStatusColor = (s) => ORDER_COLORS[s] || ({ new: C.c1, none: C.c6 })[s] || C.bench;
const fmtMicros = (v) => (v < 1000 ? `${fmtNum(v, v < 10 ? 1 : 0)} \u00b5s` : v < 1e6 ? `${fmtNum(v / 1000, 1)} ms` : `${fmtNum(v / 1e6, 2)} s`);
const fmtMillis = (v) => (v < 1 ? `${fmtNum(v * 1000, 0)} \u00b5s` : v < 1000 ? `${fmtNum(v, v < 10 ? 1 : 0)} ms` : `${fmtNum(v / 1000, 2)} s`);

/** Histogram panel of a sample: one bar when every value is equal, nothing when it is empty. */
function histPanel(grid, title, span, values, fmtV, valueLabel) {
  const v = values.filter(isNum).sort((a, c) => a - c);
  const p = addPanel(grid, title, span, 'h-sm', { hint: v.length ? `${v.length} orders \u00b7 median ${fmtV(quantile(v, 0.5))} \u00b7 p95 ${fmtV(quantile(v, 0.95))}` : 'no orders reached this stage' });
  if (!v.length) return p;
  const flat = v[v.length - 1] - v[0] < 1e-12;
  new BarChart(p.host, flat ? { xLabels: [fmtV(v[0])], yFmt: countFmt, valueLabel } : { xFmt: fmtV, yFmt: countFmt, valueLabel })
    .set(flat ? [{ x0: 0.2, x1: 0.8, y: v.length, color: C.c1, label: fmtV(v[0]) }] : binBars(v, clamp(Math.ceil(Math.sqrt(v.length)) + 2, 8, 24), () => C.c1, (a, c) => `${fmtV(a)} \u2026 ${fmtV(c)}`));
  return p;
}

function buildHft(root, d) {
  const R = d.run, EQ = d.equity, F = d.fills, O = d.orders, S = d.stats;
  const pnl = mv(d, 'pnl'), cur = R.currency ? ` ${R.currency}` : '';
  const seconds = (R.end_ms - R.start_ms) / 1000;
  const makerShare = F.t.length ? F.maker.filter(Boolean).length / F.t.length : NaN;
  const grid = rlHead(root, d, {
    statement: ['The strategy ended ', pnl < 0 ? 'down ' : 'up ', b(fmtMetric(Math.abs(pnl), 'money')), cur, ' after ', b(fmtNum(F.t.length, 0)), ' fills', isNum(makerShare) ? ` (${fmtPct(makerShare, 0)} as maker)` : '', ' over ', b(`${fmtNum(seconds, seconds < 100 ? 1 : 0)} s`),
      ' of market time; ', b(isNum(mv(d, 'fill_ratio')) ? fmtPct(mv(d, 'fill_ratio'), 0) : NA), ' of its orders executed at least in part.'],
    heads: [
      { key: 'pnl', signed: true, ctx: () => `${R.currency ? `${R.currency} \u00b7 ` : ''}equity at the end minus initial cash` },
      ...(isNum(mv(d, 'return')) ? [{ key: 'return', signed: true, ctx: () => 'on initial cash' }] : [{ key: 'sharpe', ctx: () => 'increments of equity, annualised' }]),
      { key: 'fill_ratio', ctx: (m, by) => `${isNum(by.qty_fill_ratio && by.qty_fill_ratio.value) ? fmtPct(by.qty_fill_ratio.value, 0) : NA} of ordered size`, also: ['qty_fill_ratio'] },
      { key: 'max_drawdown', ctx: () => `${R.currency ? `${R.currency}, ` : ''}peak to trough on the samples` },
    ],
  });
  const sync = new Sync();
  const timePanel = (title, span, height, layers, opts, hint) => {
    const p = panel(title, span, height, { hint });
    const chart = new TimeChart(p.host, Object.assign({ sync }, opts));
    chart.setLayers(layers);
    grid.append(p.root);
    return { p, chart };
  };
  timePanel('Equity', 's12', 'h-md', [
    { type: 'hline', y: EQ.value[0], color: C.bench },
    { type: 'line', x: EQ.t, y: EQ.value, color: C.ink, label: 'equity', width: 1.5, fmt: (v) => fmtNum(v, 4) },
  ], { yFmt: (v) => fmtNum(v, 3) }, `cash + position \u00d7 mid at ${EQ.t.length} samples${R.currency ? ` \u00b7 ${R.currency}` : ''}`);
  timePanel('Position', 's12', 'h-sm', [
    { type: 'hline', y: 0 },
    { type: 'step', x: EQ.t, y: EQ.position, color: C.c1, label: 'position', width: 1.5, fmt: (v) => fmtNum(v) },
  ], { yFmt: (v) => fmtNum(v), yPad: 0.13 }, 'signed size in shares, sampled with the equity');
  timePanel('Fills on price', 's12', 'h-lg', [
    { type: 'line', x: EQ.t, y: EQ.mid.map(num), color: C.ink, label: 'mid price', width: 1.3, fmt: (v) => fmtNum(v, 4) },
    { type: 'markers', x: F.t, y: F.price, side: F.side },
  ], { yFmt: (v) => fmtNum(v, 3) }, `\u25b2 buy \u00b7 \u25bc sell \u00b7 line = mid price at the samples \u00b7 ${F.t.length} fills`);

  grid.append(section('Orders, latency and queue'));
  const states = [...new Set(O.status)];
  const counts = states.map((s) => O.status.filter((x) => x === s).length);
  const sp = addPanel(grid, 'Orders by final state', 's4', 'h-sm', { hint: `${O.status.length} orders logged` });
  new BarChart(sp.host, { xLabels: states.map(optTitle), yFmt: countFmt, valueLabel: 'Orders' }).set(states.map((s, i) => ({ x0: i + 0.12, x1: i + 0.88, y: counts[i], color: hftStatusColor(s), label: optTitle(s) })));
  if (O.sent_ms.length) {
    const t0 = Math.min(...O.sent_ms), t1 = Math.max(...O.sent_ms), nb = clamp(Math.ceil(Math.sqrt(O.sent_ms.length)), 4, 24), w = (t1 - t0) / nb || 1;
    const sent = new Array(nb).fill(0), hit = new Array(nb).fill(0), qty = new Array(nb).fill(0), ex = new Array(nb).fill(0);
    O.sent_ms.forEach((t, i) => { const k = Math.min(nb - 1, Math.floor((t - t0) / w)); sent[k]++; if (O.executed[i] > 0) hit[k]++; qty[k] += O.qty[i]; ex[k] += O.executed[i]; });
    const x = sent.map((_, k) => Math.round(t0 + (k + 0.5) * w));
    const keep = sent.map((n, k) => (n > 0 ? k : -1)).filter((k) => k >= 0);
    timePanel('Fill ratio over time', 's8', 'h-sm', [
      { type: 'line', x: keep.map((k) => x[k]), y: keep.map((k) => hit[k] / sent[k]), color: C.c1, label: 'orders with a fill', width: 1.5, fmt: (v) => fmtPct(v, 0) },
      { type: 'line', x: keep.map((k) => x[k]), y: keep.map((k) => (qty[k] ? ex[k] / qty[k] : NaN)), color: C.c2, dash: [5, 4], label: 'size filled', width: 1.5, fmt: (v) => fmtPct(v, 0) },
    ], { yFmt: pct0, yMin: 0, yMax: 1 }, `${nb} buckets of order send time \u00b7 share of orders that executed anything, and of ordered size`);
  }
  histPanel(grid, 'Entry latency', 's4', O.entry_latency_us, fmtMicros, 'Orders');
  histPanel(grid, 'Queue ahead on arrival', 's4', O.queue_ahead, (v) => `${fmtNum(v, v < 10 ? 1 : 0)} lots`, 'Orders');
  histPanel(grid, 'Wait from resting to first fill', 's4', O.wait_ms, fmtMillis, 'Orders');

  grid.append(section('Statistics and fills'));
  const sp2 = addPanel(grid, 'Run statistics', 's4', 'h-xl', { hint: 'from the backtester' });
  sp2.host.classList.add('vq-pad');
  const ns = (v) => (isNum(v) ? fmtMicros(v / 1000) : NA);
  const intOr = (v) => (isNum(v) ? fmtNum(v, 0) : NA);
  dlBox(sp2.host, [
    ['Events processed', intOr(S.events_processed)], ['Orders submitted', intOr(S.orders_submitted)], ['Maker fills', intOr(S.maker_fills)], ['Taker fills', intOr(S.taker_fills)],
    ['Traded size (lots)', intOr(S.traded_lots)], ['Fees', isNum(S.fees) ? fmtNum(S.fees, 4) : NA], ['Cancel rejects', intOr(S.cancel_rejects)], ['Cancel races lost', intOr(S.cancel_races_lost)],
    ['Resting orders', intOr(S.resting_orders)], ['Resting orders that filled', isNum(S.queue_fill_ratio) ? fmtPct(S.queue_fill_ratio, 0) : NA],
    ['Mean queue ahead (lots)', isNum(S.mean_queue_ahead_lots) ? fmtNum(S.mean_queue_ahead_lots, 1) : NA], ['Median wait to fill', isNum(S.median_wait_to_fill_ns) ? fmtMillis(S.median_wait_to_fill_ns / 1e6) : NA],
    ['Mean entry latency', ns(S.mean_entry_latency_ns)], ['Mean response latency', ns(S.mean_response_latency_ns)],
  ]);
  const fp = addPanel(grid, 'Fills', 's8', 'h-xl', { hint: 'click a column to sort' });
  new DataTable(fp.host, [
    { k: 't', l: 'Time (UTC)', f: (v) => fmtDateTime(v, true) }, { k: 'side', l: 'Side', f: cap, cls: (r) => r.side }, { k: 'qty', l: 'Quantity', f: (v) => fmtNum(v) },
    { k: 'price', l: 'Price', f: (v) => fmtNum(v, 4) }, { k: 'liq', l: 'Liquidity', f: (v) => v }, { k: 'fee', l: 'Fee', f: (v) => fmtNum(v, 4) }, { k: 'order_id', l: 'Order', f: (v) => String(v) },
  ], F.t.map((t, i) => ({ t, side: F.side[i], qty: F.qty[i], price: F.price[i], liq: F.maker[i] ? 'maker' : 'taker', fee: F.fee[i], order_id: F.order_id[i] })), { sortKey: 't' });
  root.append(el('p', { class: 'vq-note', text: 'Simulated fills: queue position, latency and the exchange\u2019s partial-fill behaviour come from the chosen models, and your own orders do not move the replayed book. Equity is marked at the mid price; sizes and prices are floats for plotting, the backtester accounts in integer ticks and lots.' }));
}

// ---- portfolio optimisation -------------------------------------------------------------
function buildPortfolioOpt(root, d) {
  const A = d.allocations, assets = d.assets, n = assets.length;
  const color = (name) => PALETTE[Math.max(0, A.findIndex((a) => a.name === name)) % PALETTE.length];
  const calm = A.reduce((a, q) => (q.volatility < a.volatility ? q : a), A[0]);
  const even = A.reduce((a, q) => ((q.effective_n || 0) > (a.effective_n || 0) ? q : a), A[0]);
  const grid = rlHead(root, d, {
    statement: [`Across ${n} assets, `, b(optTitle(calm.name)), ' has the lowest in-sample volatility (', b(fmtPct(calm.volatility)), ') and ', b(optTitle(even.name)), ' the most even weights (effective N ', b(isNum(even.effective_n) ? fixed(even.effective_n, 1) : NA), ').'],
    heads: [
      { key: 'min_volatility', ctx: () => `${optTitle(calm.name)}, annualised` },
      { key: 'max_weight', ctx: () => 'largest single weight in any allocation' },
      { key: 'allocations', ctx: (m, by) => `${fmtMetric(by.assets && by.assets.value, 'int')} assets, ${fmtMetric(by.observations && by.observations.value, 'int')} periods`, also: ['assets', 'observations'] },
      ...(d.tree.clusters ? [{ key: 'clusters', ctx: () => `cut used by ${optTitle(d.tree.clusters_from)}` }] : []),
    ],
  });
  const series = (key) => A.map((q) => ({ name: q.name, color: color(q.name), values: q[key] }));
  const legend = A.map((q) => [color(q.name), optTitle(q.name)]);
  const wp = addPanel(grid, 'Weights by allocation', 's7', 'h-md', { hint: 'share of capital' });
  new BarChart(wp.host, { xTicks: assets.map((a, i) => [i + 0.5, a]), yFmt: pct0, legend, valueLabel: 'Weight' }).set(groupedBars(assets, series('weights'), pct1));
  const rp = addPanel(grid, 'Risk contributions', 's5', 'h-md', { hint: `share of portfolio volatility \u00b7 dashed = equal risk (${pct1(1 / n)})` });
  new BarChart(rp.host, { xTicks: assets.map((a, i) => [i + 0.5, a]), yFmt: pct0, hlines: [{ y: 1 / n, color: C.bench }], valueLabel: 'Risk share' }).set(groupedBars(assets, series('risk_contributions'), pct1));

  grid.append(section('Risk and return'));
  if (d.frontiers.length) {
    let fm = d.frontiers[0];
    const fp = addPanel(grid, 'Efficient frontier', 's6', 'h-lg', { hint: '' });
    const fx = new XYChart(fp.host, { xName: 'risk', xPad: 0.07, yFmt: pct1, legend });
    const drawF = () => {
      const fmtR = fm.annualised ? pct1 : (v) => fmtPct(v, 2);
      fx.opts.xLabel = fm.annualised ? 'annualised volatility' : `${fm.label} of the per-period portfolio return`;
      fx.opts.xFmt = fmtR;
      fx.set([{ label: 'frontier', color: C.bench, dash: [5, 4], x: fm.risk, y: fm.return, width: 2, noTip: true }],
        fm.points.map((q) => ({ x: q.risk, y: q.return, color: color(q.name), size: 4, text: optTitle(q.name), label: `${optTitle(q.name)} \u00b7 ${fmtR(q.risk)}` })));
      hintOf(fp).textContent = `annualised return against ${fm.label} \u00b7 dashed = minimum-risk portfolios for each return target \u00b7 \u25c6 = allocations`;
    };
    if (d.frontiers.length > 1) fp.header.append(selectEl('Risk measure', d.frontiers.map((f, i) => [String(i), f.label]), '0', (v) => { fm = d.frontiers[Number(v)]; drawF(); }));
    drawF();
  }
  const tp = addPanel(grid, 'Asset tree', 's6', 'h-lg', { hint: `${d.tree.linkage} linkage on correlation distance${d.tree.clusters ? ` \u00b7 colours = clusters of ${optTitle(d.tree.clusters_from)}` : ''}` });
  new DendrogramChart(tp.host).set(assets, d.tree);
  const C0 = d.correlation;
  const cp = addPanel(grid, 'Correlation', 's6', 'h-md', { hint: 'assets in dendrogram leaf order' });
  new MatrixChart(cp.host, { mode: 'div', vmax: 1, pos: hex(C.c1), neg: hex(C.c2), fmt: (v) => fixed(v, 2), valueLabel: 'Correlation', margin: { l: 72, t: 22, b: 6 } }).set(C0.assets, C0.assets, C0.matrix);
  const cl = d.tree.clusters;
  tablePanel(grid, 'Assets', 's6', [
    { k: 'asset', l: 'Asset', f: (v) => v }, ...(cl ? [{ k: 'cluster', l: `Cluster (${optTitle(d.tree.clusters_from)})`, f: (v) => String(v) }] : []),
    { k: 'vol', l: 'Volatility', f: (v) => fmtPct(v, 2) }, { k: 'leaf', l: 'Tree position', f: (v) => String(v) },
  ], assets.map((a, i) => ({ asset: a, cluster: cl ? cl[i] + 1 : null, vol: d.volatility[i], leaf: d.tree.order.indexOf(i) + 1 })), { sortKey: 'leaf', maxHeight: 288 }, { hint: 'annualised volatility from the same covariance' });

  grid.append(section('Allocations'));
  const rows = A.map((q) => { const top = q.weights.reduce((best, w, i) => (w > q.weights[best] ? i : best), 0); return { ...q, top: `${assets[top]} ${pct1(q.weights[top])}`, converged: q.converged ? 'yes' : 'no', notes: q.notes.join(' ') }; });
  tablePanel(grid, 'Summary', 's12', [
    { k: 'name', l: 'Allocation', f: optTitle }, ...(A.some((q) => q.name !== q.method) ? [{ k: 'method', l: 'Method', f: optTitle }] : []),
    { k: 'expected_return', l: 'Expected return', f: (v) => fmtPct(v, 2), cls: (r) => sgn(r.expected_return) }, { k: 'volatility', l: 'Volatility', f: (v) => fmtPct(v, 2) },
    { k: 'effective_n', l: 'Effective N', f: (v) => (isNum(v) ? fixed(v, 1) : NA) }, { k: 'top', l: 'Largest weight', f: (v) => v }, { k: 'converged', l: 'Converged', f: (v) => v },
    ...(rows.some((r) => r.notes) ? [{ k: 'notes', l: 'Notes', f: (v) => v, cls: () => 'wide' }] : []),
  ], rows, { maxHeight: 320 }, { hint: `annualised with ${d.periods_per_year} periods \u00b7 ${d.covariance.replace(/_/g, ' ')} covariance` });
  const wrows = A.map((q) => ({ name: q.name, ...Object.fromEntries(assets.map((a, i) => [`w_${i}`, q.weights[i]])) }));
  tablePanel(grid, 'Weights', 's12', [
    { k: 'name', l: 'Allocation', f: optTitle }, ...assets.map((a, i) => ({ k: `w_${i}`, l: a, f: (v) => fmtPct(v, 2) })),
  ], wrows, { maxHeight: 320 }, { hint: 'share of capital per asset' });
  root.append(el('p', { class: 'vq-note', text: 'Allocations are fitted in sample on the supplied returns: they are not forecasts. Risk contributions are Euler contributions to portfolio volatility. A frontier of CVaR or another scenario measure uses the historical scenarios of the same sample, in per-period units; the volatility frontier is annualised.' }));
}

function mount(root, d) {
  patchListeners();
  applyTheme();
  const scope = new Scope(root);
  let stopLocalising = () => {};
  try {
    const app = el('div', { class: 'vq-app' });
    root.append(app);
    scope.run(() => {
      if (d.kind === 'backtest') buildBacktest(app, d);
      else if (d.kind === 'orderbook') buildOrderbook(app, d);
      else if (d.kind === 'dataset') buildDataset(app, d);
      else if (d.kind === 'regime') buildRegime(app, d);
      else if (d.kind === 'rl') buildRl(app, d);
      else if (d.kind === 'portfolio') buildPortfolio(app, d);
      else if (d.kind === 'runtime') buildRuntime(app, d);
      else if (d.kind === 'markets') buildMarkets(app, d);
      else if (d.kind === 'rl_walk_forward') buildWalkForward(app, d);
      else if (d.kind === 'rl_tune') buildTune(app, d);
      else if (d.kind === 'marl') buildMarl(app, d);
      else if (d.kind === 'rl_offline') buildOffline(app, d);
      else if (d.kind === 'optimization') buildOptimization(app, d);
      else if (d.kind === 'factor') buildFactor(app, d);
      else if (d.kind === 'hft') buildHft(app, d);
      else if (d.kind === 'event_study') buildEventStudy(app, d);
      else if (d.kind === 'portfolio_opt') buildPortfolioOpt(app, d);
      else if (d.kind === 'live') buildLive(app, d);
      else throw new Error('unknown payload kind: ' + d.kind);
    });
    stopLocalising = localise(root);
  } catch (err) {
    scope.destroy();
    throw err;
  }
  return { destroy: () => { stopLocalising(); scope.destroy(); } };
}
window.VietQuantDashboard = { mount, studyReasons };

function boot() {
  const data = document.getElementById('vq-data');
  if (!data) return;
  const root = document.getElementById('app');
  try {
    const d = JSON.parse(data.textContent);
    document.title = (d.title || 'VietQuant Lab') + ' \u00b7 VietQuant Lab';
    mount(root, d);
  } catch (err) {
    root.replaceChildren(el('div', { class: 'vq-app' }, el('div', { class: 'vq-error', role: 'alert' }, el('strong', { text: 'Error' }), el('span', { text: 'Dashboard failed to render: ' + err.message }))));
    throw err;
  }
}
if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', boot);
else boot();
})();
