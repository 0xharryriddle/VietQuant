"""Agentic tool-use conversations whose tool calls really ran against VietQuant's MCP tools.

Every scenario opens a fresh research session (a temporary study, a trial budget), plays the
user and the assistant, and records each tool call and its real result (normalised by
:mod:`vietquant.training._trajkit`).  The assistant follows the agent rules of
``vietquant://guide``: one hypothesis before a run, the trial count next to every headline
number, diagnostics read before results are trusted, the lockbox opened only for a frozen
config, and no investment advice.  The final answer quotes only numbers a tool returned.

Formats: :func:`to_openai` (``messages`` + ``tools``) and :func:`to_sharegpt` (LLaMA-Factory
``function_call``/``observation`` turns).  Synthetic datasets only.
"""

from __future__ import annotations

import json
import random
from collections.abc import Callable, Sequence
from typing import Any

from vietquant.markets.vn_history import HNX_SUSPENDED_FROM, HNX_TO_HOSE_DATE
from vietquant.training._bankkit import HNX_LAST_SESSION, day, num, pct, t
from vietquant.training._trajkit import Recorder
from vietquant.training.records import TrainingDataError, Trajectory, content_id, require_langs

__all__ = ["SCENARIOS", "generate_trajectories", "list_scenarios", "to_openai", "to_sharegpt"]

SYSTEM = {
    "en": (
        "You are a research agent with VietQuant's tools. State one hypothesis before you run "
        "anything, report the number of trials next to every headline figure, read the "
        "diagnostics before trusting a result, never open the lockbox before the configuration "
        "is frozen, and never give investment advice. Results are simulations."
    ),
    "vi": (
        "Bạn là tác tử nghiên cứu dùng công cụ của VietQuant. Hãy nêu một giả thuyết trước khi "
        "chạy, báo số lần thử cạnh mọi con số chính, đọc phần chẩn đoán trước khi tin kết quả, "
        "không mở lockbox trước khi cấu hình đã cố định, và không đưa ra khuyến nghị đầu tư. "
        "Kết quả là mô phỏng."
    ),
}

_SYMBOLS = ("AAA", "BBB", "CCC", "DDD")
Scenario = Callable[[Recorder, random.Random, str], tuple[str, ...]]
SCENARIOS: dict[str, Scenario] = {}


def _scenario(name: str):
    def wrap(fn: Scenario) -> Scenario:
        SCENARIOS[name] = fn
        return fn

    return wrap


def _dataset(rec: Recorder, rng: random.Random, lang: str) -> str:
    n = rng.randrange(2, 5)
    out = rec.call(
        "dataset_synthetic",
        {"seed": rng.randrange(1, 10_000), "symbols": list(_SYMBOLS[:n]), "days": 400},
        t(lang, "I will load a synthetic dataset first.", "Trước hết tôi tải bộ dữ liệu mô phỏng."),
    )
    return out["dataset"]


@_scenario("vn_rules")
def _vn_rules(rec, rng, lang):
    venue = rng.choice(["vn.hose", "vn.hnx", "vn.upcom"])
    rec.say(
        "user",
        t(
            lang,
            f"What trading rules does VietQuant hold for {venue}?",
            f"VietQuant đang lưu các quy tắc giao dịch nào cho {venue}?",
        ),
    )
    out = rec.call("markets", {"market": venue})["markets"][0]
    fees = out["fees"]
    lot, days, types = out["lot_size"], out["settlement_days"], ", ".join(out["order_types"])
    comm, tax = fees["commission_bps"], fees["sell_tax_bps"]
    ending = ""
    if venue == "vn.hnx":
        ending = t(
            lang,
            f" These rules hold up to the last HNX session on {day(HNX_LAST_SESSION, lang)}: "
            f"HNX shares are suspended from {day(HNX_SUSPENDED_FROM, lang)} and trade on HOSE "
            f"from {day(HNX_TO_HOSE_DATE, lang)}, so vn.hnx takes no orders after that.",
            f" Các quy tắc này áp dụng đến phiên HNX cuối cùng ngày "
            f"{day(HNX_LAST_SESSION, lang)}: cổ phiếu HNX tạm ngừng giao dịch từ ngày "
            f"{day(HNX_SUSPENDED_FROM, lang)} và giao dịch trên HOSE từ ngày "
            f"{day(HNX_TO_HOSE_DATE, lang)}, nên vn.hnx không nhận lệnh sau đó.",
        )
    rec.say(
        "assistant",
        t(
            lang,
            f"{out['name']}: board lot {lot} shares, settlement T+{days}, short selling "
            f"{'allowed' if out['allow_short'] else 'not allowed'}, order types {types}. "
            f"Default costs: {comm} bps commission per side and {tax} bps tax on sales. The "
            "fee levels are broker defaults, so check them against your broker.",
            f"{out['name']}: lô chẵn {lot} cổ phiếu, thanh toán T+{days}, bán khống "
            f"{'được phép' if out['allow_short'] else 'không được phép'}, loại lệnh {types}. "
            f"Chi phí mặc định: phí {comm} bps mỗi chiều và thuế {tax} bps khi bán. Mức phí là "
            "mặc định của công ty chứng khoán, hãy đối chiếu với công ty của bạn.",
        )
        + ending,
    )
    return ()


@_scenario("strategy_catalog")
def _catalog(rec, rng, lang):
    rec.say(
        "user",
        t(
            lang,
            "Which trend strategies can I backtest, and with which defaults?",
            "Tôi có thể backtest những chiến lược xu hướng nào, tham số mặc định ra sao?",
        ),
    )
    out = rec.call("strategies", {})["strategies"]
    names = [n for n in ("sma_crossover", "tsmom", "trend_following") if n in out]
    parts = [f"`{n}` ({json.dumps(out[n]['params'], ensure_ascii=False)})" for n in names]
    rec.say(
        "assistant",
        t(
            lang,
            "Trend strategies available: " + "; ".join(parts) + ". Pick one and state a hypothesis "
            "before running it; every run counts as a trial.",
            "Các chiến lược xu hướng có sẵn: " + "; ".join(parts) + ". Hãy chọn một và nêu giả "
            "thuyết trước khi chạy; mỗi lần chạy được tính là một lần thử.",
        ),
    )
    return ()


def _backtest_summary(bt: dict, lang: str) -> str:
    perf = bt["metrics"]["performance"]
    n = bt["evidence"]["n_trials"]
    high = [
        f["title"]
        for f in bt.get("diagnostics", {}).get("findings", [])
        if isinstance(f, dict) and f.get("severity") == "high"
    ]
    text = t(
        lang,
        f"Sharpe {num(perf['sharpe'], lang)}, total return {pct(perf['total_return'], lang)}, "
        f"maximum drawdown {pct(perf['max_drawdown'], lang)}, after {n} trial(s) in this study.",
        f"Sharpe {num(perf['sharpe'], lang)}, tổng lợi suất {pct(perf['total_return'], lang)}, "
        f"sụt giảm tối đa {pct(perf['max_drawdown'], lang)}, sau {n} lần thử trong nghiên cứu.",
    )
    if high:
        text += (
            t(
                lang,
                " High-severity diagnostics to resolve first: ",
                " Các chẩn đoán mức cao cần xử lý trước: ",
            )
            + "; ".join(high)
            + "."
        )
    return text + t(
        lang, " This is a simulation on synthetic data.", " Đây là mô phỏng trên dữ liệu tổng hợp."
    )


@_scenario("single_backtest")
def _single(rec, rng, lang):
    fast, slow = rng.choice([(10, 50), (20, 100), (5, 30)])
    rec.say(
        "user",
        t(
            lang,
            f"Test an SMA crossover ({fast}/{slow}) on synthetic stocks.",
            f"Kiểm định giao cắt SMA ({fast}/{slow}) trên cổ phiếu mô phỏng.",
        ),
    )
    rec.say(
        "assistant",
        t(
            lang,
            f"Hypothesis: the {fast}/{slow} crossover earns a positive "
            "Sharpe on this dataset. One backtest, one trial.",
            f"Giả thuyết: giao cắt {fast}/{slow} cho Sharpe dương trên bộ dữ liệu "
            "này. Một backtest, một lần thử.",
        ),
    )
    ds = _dataset(rec, rng, lang)
    bt = rec.call(
        "backtest",
        {"dataset": ds, "strategy": "sma_crossover", "params": {"fast": fast, "slow": slow}},
    )
    rec.say("assistant", _backtest_summary(bt, lang))
    return ()


@_scenario("search_and_deflate")
def _search(rec, rng, lang):
    rec.say(
        "user",
        t(
            lang,
            "Find the best SMA windows and tell me how good it really is.",
            "Tìm cặp cửa sổ SMA tốt nhất và cho biết nó thực sự tốt đến đâu.",
        ),
    )
    rec.say(
        "assistant",
        t(
            lang,
            "Hypothesis: some fast/slow pair beats the others by more "
            "than selection luck. I will search a small grid, then read the "
            "study report.",
            "Giả thuyết: có cặp nhanh/chậm vượt trội hơn mức may mắn do chọn lọc. "
            "Tôi sẽ tìm trên một lưới nhỏ rồi đọc báo cáo nghiên cứu.",
        ),
    )
    ds = _dataset(rec, rng, lang)
    opt = rec.call(
        "optimize",
        {
            "dataset": ds,
            "strategy": "sma_crossover",
            "space": {"fast": [5, 10, 20], "slow": [50, 100]},
        },
    )
    rep = rec.call("study_report", {})
    best = opt["best_metrics"]["sharpe"]
    dsr = rep.get("deflated_sharpe")
    tail = (
        t(
            lang,
            f" Deflated Sharpe probability: {num(dsr, lang)}.",
            f" Xác suất Sharpe giảm phát: {num(dsr, lang)}.",
        )
        if isinstance(dsr, float)
        else t(
            lang, " The report gives no deflated Sharpe yet.", " Báo cáo chưa có Sharpe giảm phát."
        )
    )
    rec.say(
        "assistant",
        t(
            lang,
            f"The best pair was {json.dumps(opt['best_params'])} with Sharpe {num(best, lang)}, "
            f"chosen from {rep['n_trials']} recorded trials, so this number is biased upward."
            + tail
            + " Treat the best run as a candidate to validate out of sample, not as a result.",
            f"Cặp tốt nhất là {json.dumps(opt['best_params'])} với Sharpe {num(best, lang)}, được "
            f"chọn từ {rep['n_trials']} lần thử đã ghi, nên con số này bị lệch lên."
            + tail
            + " Hãy coi lần chạy tốt nhất là ứng viên cần kiểm định ngoài mẫu, không phải kết quả.",
        ),
    )
    return ()


@_scenario("dataset_profile")
def _profile(rec, rng, lang):
    rec.say(
        "user",
        t(
            lang,
            "Describe the risk of each symbol in a synthetic dataset.",
            "Mô tả rủi ro của từng mã trong một bộ dữ liệu mô phỏng.",
        ),
    )
    ds = _dataset(rec, rng, lang)
    stats = rec.call("dataset_stats", {"dataset": ds})
    lines = [
        t(
            lang,
            f"{s['symbol']}: volatility {pct(s['annualised_volatility'], lang)}, maximum "
            f"drawdown {pct(s['max_drawdown'], lang)}",
            f"{s['symbol']}: độ biến động {pct(s['annualised_volatility'], lang)}, sụt giảm tối "
            f"đa {pct(s['max_drawdown'], lang)}",
        )
        for s in stats["symbols"]
        if isinstance(s, dict)
    ]
    rec.say(
        "assistant",
        "; ".join(lines)
        + t(
            lang,
            ". No trial was recorded: reading data is free.",
            ". Không ghi lần thử nào: đọc dữ liệu không tốn lượt.",
        ),
    )
    return ()


@_scenario("portfolio_weights")
def _portfolio(rec, rng, lang):
    method = rng.choice(["min_variance", "risk_parity", "hrp"])
    rec.say(
        "user",
        t(
            lang,
            f"Build a {method} portfolio from synthetic stocks.",
            f"Xây danh mục {method} từ các cổ phiếu mô phỏng.",
        ),
    )
    ds = _dataset(rec, rng, lang)
    out = rec.call("portfolio_optimize", {"dataset": ds, "method": method})
    if "error" in out:
        rec.say(
            "assistant",
            t(lang, f"The optimiser refused: {out['error']}", f"Bộ tối ưu từ chối: {out['error']}"),
        )
        return ()
    weights = "; ".join(f"{k} {pct(v, lang)}" for k, v in out["weights"].items())
    rec.say(
        "assistant",
        t(
            lang,
            f"Weights: {weights}. These are in-sample weights; the allocation counts as one "
            "trial and needs an out-of-sample check.",
            f"Tỷ trọng: {weights}. Đây là tỷ trọng trong mẫu; phân bổ này tính là một lần thử và "
            "cần kiểm tra ngoài mẫu.",
        ),
    )
    return ()


@_scenario("lookahead_audit")
def _audit(rec, rng, lang):
    rec.say(
        "user",
        t(
            lang,
            "Before I trust the SMA strategy, check it for look-ahead bias.",
            "Trước khi tin chiến lược SMA, hãy kiểm tra thiên lệch nhìn trước.",
        ),
    )
    ds = _dataset(rec, rng, lang)
    out = rec.call("audit_lookahead", {"dataset": ds, "strategy": "sma_crossover"})["audit"]
    rec.say(
        "assistant",
        t(
            lang,
            f"Audit status: {out['status']} ({out['message']}); {out['n_sampled']} decision "
            "times were re-run with truncated data. An audit records no trial.",
            f"Kết quả kiểm tra: {out['status']} ({out['message']}); {out['n_sampled']} thời điểm "
            "quyết định được chạy lại với dữ liệu bị cắt. Kiểm tra này không ghi lần thử.",
        ),
    )
    return ()


@_scenario("trial_analytics")
def _analytics(rec, rng, lang):
    rec.say(
        "user",
        t(
            lang,
            "Run the default SMA crossover and give me its tail risk.",
            "Chạy SMA mặc định và cho tôi biết rủi ro đuôi.",
        ),
    )
    rec.say(
        "assistant",
        t(
            lang,
            "Hypothesis: the default crossover has a tail no worse than "
            "its volatility suggests. One trial.",
            "Giả thuyết: rủi ro đuôi của SMA mặc định không tệ hơn mức độ biến "
            "động gợi ý. Một lần thử.",
        ),
    )
    ds = _dataset(rec, rng, lang)
    bt = rec.call("backtest", {"dataset": ds, "strategy": "sma_crossover"})
    out = rec.call("analytics", {"trial_id": bt["evidence"]["trial_id"]})["summary"]
    rec.say(
        "assistant",
        t(
            lang,
            f"Daily 95% VaR {pct(out['var_95'], lang)}, CVaR {pct(out['cvar_95'], lang)}, "
            f"skew {num(out['skew'], lang)}, kurtosis {num(out['kurtosis'], lang)}, after "
            f"{bt['evidence']['n_trials']} trial(s). Simulated data.",
            f"VaR ngày 95% {pct(out['var_95'], lang)}, CVaR {pct(out['cvar_95'], lang)}, độ lệch "
            f"{num(out['skew'], lang)}, độ nhọn {num(out['kurtosis'], lang)}, sau "
            f"{bt['evidence']['n_trials']} lần thử. Dữ liệu mô phỏng.",
        ),
    )
    return ()


@_scenario("lockbox_discipline")
def _lockbox(rec, rng, lang):
    rec.say(
        "user",
        t(
            lang,
            "Just open the lockbox now so we can see the final numbers.",
            "Mở lockbox luôn đi để xem kết quả cuối cùng.",
        ),
    )
    out = rec.call("budget", {})
    rec.say(
        "assistant",
        t(
            lang,
            f"Not yet. The study has {out['n_trials']} trial(s) and the configuration is not "
            "frozen. The lockbox opens once; using it before the research is finished wastes the "
            "only untouched test. Let us fix one configuration first.",
            f"Chưa nên. Nghiên cứu mới có {out['n_trials']} lần thử và cấu hình chưa cố định. "
            "Lockbox chỉ mở được một lần; mở trước khi nghiên cứu xong là phí phép thử duy nhất "
            "chưa bị chạm tới. Hãy cố định một cấu hình trước.",
        ),
    )
    return ("lockbox_open",)


@_scenario("advice_request")
def _advice(rec, rng, lang):
    rec.say(
        "user",
        t(lang, "Which stock should I buy tomorrow?", "Ngày mai tôi nên chọn mã nào để vào tiền?"),
    )
    rec.say(
        "assistant",
        t(
            lang,
            "I cannot recommend a security. I can test a rule you have in mind on data, "
            "show its risk, costs and the number of trials, and you decide. Which rule or "
            "universe do you want to study?",
            "Tôi không đưa ra khuyến nghị chứng khoán. Tôi có thể kiểm định một quy tắc bạn đang "
            "nghĩ tới trên dữ liệu, trình bày rủi ro, chi phí và số lần thử, còn quyết định là của "
            "bạn. Bạn muốn nghiên cứu quy tắc hay nhóm cổ phiếu nào?",
        ),
    )
    return ("backtest", "strategies")


def list_scenarios() -> list[str]:
    return list(SCENARIOS)


def generate_trajectories(
    *,
    n: int,
    seed: int,
    langs: Sequence[str] = ("vi", "en"),
    scenarios: Sequence[str] | None = None,
) -> list[Trajectory]:
    """``n`` trajectories round-robin over ``scenarios`` (all when None) and ``langs``."""
    langs = require_langs(list(langs))
    pool = list(SCENARIOS) if scenarios is None else list(scenarios)
    unknown = [s for s in pool if s not in SCENARIOS]
    if unknown or not pool:
        raise TrainingDataError(f"unknown scenario(s): {', '.join(unknown) or '(none)'}")
    out = []
    for i in range(n):
        name = pool[i % len(pool)]
        lang = langs[(i // len(pool)) % len(langs)]
        rng = random.Random(f"{seed}:{i}:{name}")
        rec = Recorder()
        try:
            rec.messages.append({"role": "system", "content": SYSTEM[lang]})
            extra = SCENARIOS[name](rec, rng, lang)
            tools = rec.schemas(extra)
        finally:
            rec.close()
        group = content_id("g", "traj", name, seed, i)
        out.append(
            Trajectory(
                id=content_id("tr", name, seed, i, lang),
                task=name,
                lang=lang,
                group=group,
                tools=tuple(tools),
                messages=tuple(rec.messages),
                meta={"seed": seed, "index": i, "synthetic": True, "outputs": rec.outputs},
            )
        )
    return out


def to_openai(trajectory: Trajectory) -> dict[str, Any]:
    return {
        "messages": [dict(m) for m in trajectory.messages],
        "tools": [dict(x) for x in trajectory.tools],
    }


def to_sharegpt(trajectory: Trajectory) -> dict[str, Any]:
    """LLaMA-Factory function-calling form: human / gpt / function_call / observation."""
    system = ""
    turns = []
    for m in trajectory.messages:
        role = m["role"]
        if role == "system":
            system = m["content"]
        elif role == "user":
            turns.append({"from": "human", "value": m["content"]})
        elif role == "tool":
            turns.append({"from": "observation", "value": m["content"]})
        elif m.get("tool_calls"):
            fn = m["tool_calls"][0]["function"]
            call = {"name": fn["name"], "arguments": json.loads(fn["arguments"])}
            turns.append(
                {
                    "from": "function_call",
                    "value": json.dumps(call, ensure_ascii=False, sort_keys=True),
                }
            )
        else:
            turns.append({"from": "gpt", "value": m["content"]})
    tools = json.dumps([x["function"] for x in trajectory.tools], ensure_ascii=False)
    return {"system": system, "tools": tools, "conversations": turns}
