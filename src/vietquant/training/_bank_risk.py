"""Exercise bank: returns, risk, sizing and portfolio problems (private; see ``tasks``)."""

from __future__ import annotations

import math

from vietquant import analytics
from vietquant.training._bankkit import num, num_list, number_key, pct, pct_list, returns, t
from vietquant.training.tasks import Draft, register


@register("simple_return", "returns", 1, "Simple return between two prices")
def _simple_return(rng) -> Draft:
    p0 = rng.randrange(10_000, 150_000, 50)
    p1 = round(p0 * (1 + rng.uniform(-0.25, 0.35)) / 50) * 50
    r = analytics.simple_returns([p0, p1])[0]
    return Draft(
        {"p0": p0, "p1": p1},
        "vietquant.analytics.simple_returns",
        number_key(r, 2, percent=True),
        lambda L: [
            t(
                L,
                f"A stock moved from {num(p0, L, 0)} VND to {num(p1, L, 0)} VND. What is its "
                "simple return in percent (2 decimals)?",
                f"Giá cổ phiếu thay đổi từ {num(p0, L, 0)} đồng thành {num(p1, L, 0)} đồng. "
                "Lợi suất đơn giản là bao nhiêu phần trăm (2 chữ số thập phân)?",
            ),
            t(
                L,
                f"Price at the start: {num(p0, L, 0)} VND; at the end: {num(p1, L, 0)} VND. "
                "Compute the simple return.",
                f"Giá đầu kỳ {num(p0, L, 0)} đồng, giá cuối kỳ {num(p1, L, 0)} đồng. Tính lợi "
                "suất đơn giản.",
            ),
        ],
        lambda L: [
            t(L, "Simple return r = P1 / P0 − 1.", "Lợi suất đơn giản r = P1 / P0 − 1."),
            f"P1 / P0 = {num(p1, L, 0)} / {num(p0, L, 0)} = {num(p1 / p0, L, 6)}.",
            f"r = {num(p1 / p0, L, 6)} − 1 = {pct(r, L, 4)}.",
        ],
        lambda L: pct(r, L),
    )


@register("log_return", "returns", 1, "Log return between two prices")
def _log_return(rng) -> Draft:
    p0 = rng.randrange(10_000, 150_000, 50)
    p1 = round(p0 * (1 + rng.uniform(-0.2, 0.3)) / 50) * 50
    r = analytics.log_returns([p0, p1])[0]
    return Draft(
        {"p0": p0, "p1": p1},
        "vietquant.analytics.log_returns",
        number_key(r, 2, percent=True),
        lambda L: [
            t(
                L,
                f"Compute the log return of a price going from {num(p0, L, 0)} to "
                f"{num(p1, L, 0)} VND, in percent.",
                f"Tính lợi suất logarit khi giá đi từ {num(p0, L, 0)} đến {num(p1, L, 0)} đồng, "
                "theo phần trăm.",
            ),
            t(
                L,
                f"Continuously compounded return: start {num(p0, L, 0)}, end {num(p1, L, 0)}. "
                "Give it in percent with 2 decimals.",
                f"Lợi suất ghép lãi liên tục: đầu kỳ {num(p0, L, 0)}, cuối kỳ {num(p1, L, 0)}. "
                "Cho kết quả theo phần trăm, 2 chữ số thập phân.",
            ),
        ],
        lambda L: [
            t(L, "Log return r = ln(P1 / P0).", "Lợi suất logarit r = ln(P1 / P0)."),
            f"P1 / P0 = {num(p1 / p0, L, 6)}.",
            f"ln({num(p1 / p0, L, 6)}) = {num(r, L, 6)} = {pct(r, L, 4)}.",
        ],
        lambda L: pct(r, L),
    )


@register("compound_return", "returns", 1, "Cumulative return of monthly returns")
def _compound(rng) -> Draft:
    rs = returns(rng, 6, 0.008, 0.05)
    eq = analytics.equity_from_returns(rs)
    total = eq[-1] - 1.0
    return Draft(
        {"returns": rs},
        "vietquant.analytics.equity_from_returns",
        number_key(total, 2, percent=True),
        lambda L: [
            t(
                L,
                f"Monthly returns: {pct_list(rs, L)}. What is the cumulative return over the "
                "six months?",
                f"Lợi suất các tháng: {pct_list(rs, L)}. Lợi suất tích lũy sau sáu tháng là bao "
                "nhiêu?",
            ),
            t(
                L,
                f"A fund returned {pct_list(rs, L)} in six consecutive months. Compound them "
                "into one return.",
                f"Một quỹ đạt {pct_list(rs, L)} trong sáu tháng liên tiếp. Hãy ghép lãi thành một "
                "lợi suất.",
            ),
        ],
        lambda L: [
            t(
                L,
                "Compound: (1 + r1)(1 + r2)…(1 + r6) − 1.",
                "Ghép lãi: (1 + r1)(1 + r2)…(1 + r6) − 1.",
            ),
            t(L, "Growth factors: ", "Các hệ số tăng trưởng: ")
            + num_list([1 + r for r in rs], L, 4)
            + ".",
            t(L, f"Product = {num(eq[-1], L, 6)}.", f"Tích = {num(eq[-1], L, 6)}."),
            f"{num(eq[-1], L, 6)} − 1 = {pct(total, L, 4)}.",
        ],
        lambda L: pct(total, L),
    )


@register("annualized_return", "returns", 2, "Geometric annualised return of 12 monthly returns")
def _annualized(rng) -> Draft:
    rs = returns(rng, 12, 0.01, 0.04)
    ann = analytics.annualized_return(rs, periods_per_year=12)
    assert ann is not None  # monthly returns above -100% keep the wealth positive
    growth = math.prod(1 + r for r in rs)
    return Draft(
        {"returns": rs},
        "vietquant.analytics.annualized_return",
        number_key(ann, 2, percent=True),
        lambda L: [
            t(
                L,
                f"Twelve monthly returns: {pct_list(rs, L)}. Compute the geometric annualised "
                "return.",
                f"Mười hai lợi suất tháng: {pct_list(rs, L)}. Tính lợi suất năm hóa theo trung "
                "bình hình học.",
            ),
            t(
                L,
                f"Given monthly returns {pct_list(rs, L)}, what is the annualised (CAGR) "
                "return with 12 periods per year?",
                f"Với các lợi suất tháng {pct_list(rs, L)}, lợi suất năm hóa (CAGR) với 12 kỳ "
                "mỗi năm là bao nhiêu?",
            ),
        ],
        lambda L: [
            t(
                L,
                "CAGR = (∏(1 + r))^(12 / n) − 1 with n = 12.",
                "CAGR = (∏(1 + r))^(12 / n) − 1 với n = 12.",
            ),
            t(L, f"∏(1 + r) = {num(growth, L, 6)}.", f"∏(1 + r) = {num(growth, L, 6)}."),
            f"{num(growth, L, 6)}^(12/12) − 1 = {pct(ann, L, 4)}.",
        ],
        lambda L: pct(ann, L),
    )


def _std_steps(L, rs):
    m = sum(rs) / len(rs)
    var = sum((r - m) ** 2 for r in rs) / (len(rs) - 1)
    return (
        m,
        var,
        [
            t(L, f"Mean return = {pct(m, L, 4)}.", f"Lợi suất trung bình = {pct(m, L, 4)}."),
            t(
                L,
                f"Sample variance (n − 1) = {num(var, L, 8)}; standard deviation = "
                f"{pct(math.sqrt(var), L, 4)}.",
                f"Phương sai mẫu (n − 1) = {num(var, L, 8)}; độ lệch chuẩn = "
                f"{pct(math.sqrt(var), L, 4)}.",
            ),
        ],
    )


@register("annualized_volatility", "risk", 1, "Annualised volatility of daily returns")
def _vol(rng) -> Draft:
    rs = returns(rng, 10, 0.0005, 0.018)
    vol = analytics.annualized_volatility(rs, periods_per_year=252)
    assert vol is not None  # ten returns have a sample standard deviation

    def steps(L):
        _, var, out = _std_steps(L, rs)
        out.append(
            t(
                L,
                f"Annualise with √252: {pct(math.sqrt(var), L, 4)} × {num(math.sqrt(252), L, 4)}"
                f" = {pct(vol, L, 4)}.",
                f"Năm hóa bằng √252: {pct(math.sqrt(var), L, 4)} × {num(math.sqrt(252), L, 4)}"
                f" = {pct(vol, L, 4)}.",
            )
        )
        return out

    return Draft(
        {"returns": rs},
        "vietquant.analytics.annualized_volatility",
        number_key(vol, 2, percent=True),
        lambda L: [
            t(
                L,
                f"Daily returns: {pct_list(rs, L)}. Estimate the annualised volatility "
                "(sample standard deviation, 252 trading days).",
                f"Lợi suất ngày: {pct_list(rs, L)}. Ước lượng độ biến động năm hóa (độ lệch "
                "chuẩn mẫu, 252 ngày giao dịch).",
            ),
            t(
                L,
                f"Using 252 trading days per year and the sample standard deviation, what "
                f"annualised volatility do these daily returns imply: {pct_list(rs, L)}?",
                f"Với 252 ngày giao dịch mỗi năm và độ lệch chuẩn mẫu, các lợi suất ngày sau hàm "
                f"ý độ biến động năm hóa bao nhiêu: {pct_list(rs, L)}?",
            ),
        ],
        steps,
        lambda L: pct(vol, L),
    )


@register("sharpe_ratio", "risk", 2, "Annualised Sharpe ratio of monthly returns")
def _sharpe(rng) -> Draft:
    rs = returns(rng, 12, 0.009, 0.035)
    rf = rng.choice([0.0, 0.02, 0.03, 0.045])
    sr = analytics.sharpe_ratio(rs, periods_per_year=12, risk_free=rf)
    assert sr is not None  # twelve drawn returns are not all equal
    ex = [r - rf / 12 for r in rs]

    def steps(L):
        m, var, out = _std_steps(L, ex)
        out.insert(
            0,
            t(
                L,
                f"Excess return each month = r − {pct(rf, L)} / 12.",
                f"Lợi suất vượt mỗi tháng = r − {pct(rf, L)} / 12.",
            ),
        )
        out.append(
            f"Sharpe = {num(m, L, 6)} / {num(math.sqrt(var), L, 6)} × √12 = {num(sr, L, 4)}."
        )
        return out

    return Draft(
        {"returns": rs, "risk_free": rf},
        "vietquant.analytics.sharpe_ratio",
        number_key(sr, 2),
        lambda L: [
            t(
                L,
                f"Monthly returns: {pct_list(rs, L)}. Annual risk-free rate {pct(rf, L)}. "
                "Compute the annualised Sharpe ratio (monthly excess return r − rf/12, sample "
                "std, √12 scaling).",
                f"Lợi suất tháng: {pct_list(rs, L)}. Lãi suất phi rủi ro {pct(rf, L)}/năm. Tính "
                "hệ số Sharpe năm hóa (lợi suất vượt mỗi tháng r − rf/12, độ lệch chuẩn mẫu, "
                "nhân √12).",
            ),
            t(
                L,
                f"What is the annualised Sharpe ratio of {pct_list(rs, L)} (monthly) with a "
                f"{pct(rf, L)} annual risk-free rate (excess return r − rf/12 each month, sample "
                "standard deviation, √12 scaling)?",
                f"Hệ số Sharpe năm hóa của chuỗi lợi suất tháng {pct_list(rs, L)} với lãi suất "
                f"phi rủi ro {pct(rf, L)}/năm (lợi suất vượt mỗi tháng r − rf/12, độ lệch chuẩn "
                "mẫu, nhân √12) là bao nhiêu?",
            ),
        ],
        steps,
        lambda L: num(sr, L),
    )


@register("sortino_ratio", "risk", 2, "Annualised Sortino ratio of monthly returns")
def _sortino(rng) -> Draft:
    rs = returns(rng, 12, 0.008, 0.04)
    while not any(r < 0 for r in rs):
        rs = returns(rng, 12, 0.0, 0.04)
    so = analytics.sortino_ratio(rs, periods_per_year=12)
    assert so is not None  # the loop above keeps a negative month, so the downside is not 0
    m = sum(rs) / len(rs)
    dd = math.sqrt(sum(min(r, 0.0) ** 2 for r in rs) / len(rs))
    return Draft(
        {"returns": rs},
        "vietquant.analytics.sortino_ratio",
        number_key(so, 2),
        lambda L: [
            t(
                L,
                f"Monthly returns: {pct_list(rs, L)}. Compute the annualised Sortino ratio "
                "(target 0, downside deviation over all months, √12 scaling).",
                f"Lợi suất tháng: {pct_list(rs, L)}. Tính hệ số Sortino năm hóa (ngưỡng 0, độ "
                "lệch giảm tính trên mọi tháng, nhân √12).",
            ),
            t(
                L,
                "Sortino ratio, annualised, for these monthly returns (target 0, downside "
                f"deviation over all months, √12 scaling): {pct_list(rs, L)}?",
                "Hệ số Sortino năm hóa (ngưỡng 0, độ lệch giảm tính trên mọi tháng, nhân √12) "
                f"của các lợi suất tháng sau: {pct_list(rs, L)}?",
            ),
        ],
        lambda L: [
            t(L, f"Mean return = {pct(m, L, 4)}.", f"Lợi suất trung bình = {pct(m, L, 4)}."),
            t(
                L,
                f"Downside deviation = √(Σ min(r, 0)² / n) = {pct(dd, L, 4)}.",
                f"Độ lệch giảm = √(Σ min(r, 0)² / n) = {pct(dd, L, 4)}.",
            ),
            f"Sortino = {num(m, L, 6)} / {num(dd, L, 6)} × √12 = {num(so, L, 4)}.",
        ],
        lambda L: num(so, L),
    )


def _path(rng, n):
    p = [100.0]
    for _ in range(n - 1):
        p.append(round(p[-1] * (1 + rng.gauss(0.0, 0.06)), 1))
    return p


@register("max_drawdown", "risk", 1, "Maximum drawdown of a price path")
def _mdd(rng) -> Draft:
    p = _path(rng, 9)
    depth, peak, trough, _ = analytics.max_drawdown(p)
    return Draft(
        {"path": p},
        "vietquant.analytics.max_drawdown",
        number_key(depth, 2, percent=True),
        lambda L: [
            t(
                L,
                f"Portfolio values: {num_list(p, L, 1)}. What is the maximum drawdown?",
                f"Giá trị danh mục: {num_list(p, L, 1)}. Mức sụt giảm tối đa (max drawdown) là "
                "bao nhiêu?",
            ),
            t(
                L,
                f"Find the deepest peak-to-trough fall in this series: {num_list(p, L, 1)}.",
                f"Tìm mức giảm sâu nhất từ đỉnh xuống đáy của chuỗi: {num_list(p, L, 1)}.",
            ),
        ],
        lambda L: [
            t(
                L,
                "Drawdown at t = value / running peak − 1; the maximum drawdown is the minimum.",
                "Drawdown tại t = giá trị / đỉnh trước đó − 1; max drawdown là giá trị nhỏ nhất.",
            ),
            t(
                L,
                f"Peak {num(p[peak], L, 1)} (observation {peak + 1}), trough "
                f"{num(p[trough], L, 1)} (observation {trough + 1}).",
                f"Đỉnh {num(p[peak], L, 1)} (quan sát {peak + 1}), đáy {num(p[trough], L, 1)} "
                f"(quan sát {trough + 1}).",
            ),
            f"{num(p[trough], L, 1)} / {num(p[peak], L, 1)} − 1 = {pct(depth, L, 4)}.",
        ],
        lambda L: pct(depth, L),
    )


def _two_readings(p, depth, peak, trough) -> bool:
    """True when the deepest drawdown has more than one peak or trough: the peak value comes
    back before the trough (the drawdown is 0 there), or the same depth is reached twice."""
    high, depths = p[0], []
    for v in p:
        high = max(high, v)
        depths.append(v / high - 1)
    return p[: trough + 1].count(p[peak]) > 1 or sum(abs(d - depth) < 1e-12 for d in depths) > 1


@register("drawdown_length", "risk", 1, "Periods from peak to trough of the deepest drawdown")
def _mdd_len(rng) -> Draft:
    p = _path(rng, 10)
    depth, peak, trough, _ = analytics.max_drawdown(p)
    while depth == 0.0 or _two_readings(p, depth, peak, trough):
        p = _path(rng, 10)
        depth, peak, trough, _ = analytics.max_drawdown(p)
    n = trough - peak
    return Draft(
        {"path": p},
        "vietquant.analytics.max_drawdown",
        number_key(n, 0, unit="periods"),
        lambda L: [
            t(
                L,
                f"Values: {num_list(p, L, 1)}. How many periods pass from the peak to the "
                "trough of the deepest drawdown?",
                f"Chuỗi giá trị: {num_list(p, L, 1)}. Từ đỉnh đến đáy của đợt sụt giảm sâu nhất "
                "mất bao nhiêu kỳ?",
            ),
            t(
                L,
                f"For the series {num_list(p, L, 1)}, count the periods between the peak and "
                "the trough of its maximum drawdown.",
                f"Với chuỗi {num_list(p, L, 1)}, đếm số kỳ giữa đỉnh và đáy của mức sụt giảm "
                "tối đa.",
            ),
        ],
        lambda L: [
            t(
                L,
                f"Maximum drawdown {pct(depth, L)}: peak at observation {peak + 1}, trough at "
                f"observation {trough + 1}.",
                f"Max drawdown {pct(depth, L)}: đỉnh ở quan sát {peak + 1}, đáy ở quan sát "
                f"{trough + 1}.",
            ),
            f"{trough + 1} − {peak + 1} = {n}.",
        ],
        lambda L: t(L, f"{n} periods", f"{n} kỳ"),
    )


@register("calmar_ratio", "risk", 2, "Calmar ratio of monthly returns")
def _calmar(rng) -> Draft:
    rs = returns(rng, 12, 0.008, 0.045)
    cal = analytics.calmar_ratio(rs, periods_per_year=12)
    while cal is None:
        rs = returns(rng, 12, 0.008, 0.045)
        cal = analytics.calmar_ratio(rs, periods_per_year=12)
    cagr = analytics.annualized_return(rs, 12)
    assert cagr is not None  # a Calmar ratio was defined, so the CAGR is
    eq = analytics.equity_from_returns(rs)
    depth = analytics.max_drawdown(eq)[0]
    return Draft(
        {"returns": rs},
        "vietquant.analytics.calmar_ratio",
        number_key(cal, 2),
        lambda L: [
            t(
                L,
                f"Monthly returns: {pct_list(rs, L)}. Compute the Calmar ratio (CAGR divided "
                "by the absolute maximum drawdown of the compounded path starting at 1).",
                f"Lợi suất tháng: {pct_list(rs, L)}. Tính hệ số Calmar (CAGR chia cho trị tuyệt "
                "đối của max drawdown trên đường giá trị ghép lãi bắt đầu từ 1).",
            ),
            t(
                L,
                f"What is the Calmar ratio of {pct_list(rs, L)} (monthly, 12 per year; CAGR "
                "over the absolute maximum drawdown of the compounded path starting at 1)?",
                f"Hệ số Calmar của chuỗi tháng {pct_list(rs, L)} (12 kỳ mỗi năm; CAGR chia cho "
                "trị tuyệt đối của max drawdown trên đường giá trị ghép lãi bắt đầu từ 1) là bao "
                "nhiêu?",
            ),
        ],
        lambda L: [
            f"CAGR = {pct(cagr, L, 4)}.",
            t(
                L,
                f"Maximum drawdown of the compounded path = {pct(depth, L, 4)}.",
                f"Max drawdown của đường giá trị ghép lãi = {pct(depth, L, 4)}.",
            ),
            f"Calmar = {pct(cagr, L, 4)} / {pct(abs(depth), L, 4)} = {num(cal, L, 4)}.",
        ],
        lambda L: num(cal, L),
    )
