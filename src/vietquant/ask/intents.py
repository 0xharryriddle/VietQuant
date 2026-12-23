"""Question understanding for the ask engine: language, intent, parameters and plan drafts.

Everything here is rule based and offline.  Text is folded (lower case, accents and ``đ``
removed) before matching, so ``Hiệu ứng tháng 1`` and ``hieu ung thang 1`` are the same question.
:func:`parse_question` turns a question into an intent id plus parameters; :func:`build_draft`
turns those into the hypothesis, the rejection rule (stated before anything runs) and the tool
steps.  Recipes (``vietquant.recipes``) call :func:`build_draft` with their own parameters.
"""

# ruff: noqa: E501  (bilingual hypotheses, rules and the pattern table are kept on one line per sentence)

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from typing import Any

__all__ = [
    "ALIASES",
    "INTENTS",
    "Draft",
    "Parsed",
    "build_draft",
    "detect_lang",
    "fold",
    "parse_question",
]

# --------------------------------------------------------------------------- text helpers


def fold(text: str) -> str:
    """Lower-case ``text`` without accents (``đ`` becomes ``d``)."""
    text = unicodedata.normalize("NFD", text.lower().replace("đ", "d"))
    text = "".join(c for c in text if unicodedata.category(c) != "Mn")
    return re.sub(r"\s+", " ", text).strip()


_VI_MARK = re.compile(
    r"[àáảãạăằắẳẵặâầấẩẫậèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵđ]", re.I
)
_VI_WORDS = re.compile(
    r"\b(co|khong|la|cua|va|nao|hieu ung|thang|ngay|chien luoc|rui ro|danh muc|co phieu|"
    r"thi truong|gia|tang|giam|hay|nen|so voi|tot hon|quy dinh|bao nhieu|xu huong|dong luong|"
    r"bien dong|tran|san|nam|tuan|sau khi|truoc|cuoi|dau|phi|thue|duong trung binh|"
    r"dao chieu|kiem tra|giao dich|yeu to|ngoai|khoi)\b"
)
_EN_WORDS = re.compile(
    r"\b(the|is|are|does|do|what|how|which|and|of|in|on|with|than|versus|better|work|works|"
    r"effect|stocks?|market|returns?|after|before|beat|worse|risk|trend|strategy)\b"
)


def detect_lang(text: str) -> str:
    """``vi`` or ``en``: accents decide, then Vietnamese versus English function words."""
    if _VI_MARK.search(text):
        return "vi"
    folded = fold(text)
    vi, en = len(_VI_WORDS.findall(folded)), len(_EN_WORDS.findall(folded))
    return "vi" if vi > en else "en"


def _t(lang: str, vi: str, en: str) -> str:
    return vi if lang == "vi" else en


# --------------------------------------------------------------------------- strategy aliases

DEFAULT_COSTS = {"commission_bps": 10}
_LONG_SHORT = {"account": {"allow_short": True, "max_leverage": 3}}
_LEVERED = {"account": {"max_leverage": 2}}


@dataclass(frozen=True)
class Alias:
    """A named, parameterised strategy the planner can pick."""

    id: str
    en: str
    vi: str
    pattern: str
    defaults: dict[str, Any]
    scale: tuple[str, ...]  # integer windows varied by +-25% to build neighbours
    family: str  # trend | momentum | reversal | portfolio
    extras: dict[str, Any] = field(default_factory=dict)
    variants: tuple[dict[str, Any], ...] = ()  # explicit neighbours when nothing scales

    def label(self, lang: str, params: dict[str, Any]) -> str:
        name = self.vi if lang == "vi" else self.en
        shown = {k: v for k, v in params.items() if k in self.defaults and k in self.scale}
        if not shown:
            return name
        return f"{name} {'/'.join(str(v) for v in shown.values())}"

    def strategy(self, params: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        p = {**self.defaults, **params}
        i = self.id
        if i == "sma":
            return "sma_crossover", {"fast": p["fast"], "slow": p["slow"]}
        if i == "ema":
            alpha = {"name": "ema_cross", "fast": p["fast"], "slow": p["slow"], "period": 5}
            return "framework", {"alpha": alpha, "portfolio": "equal"}
        if i == "breakout":
            alpha = {"name": "momentum", "lookback": p["lookback"], "period": 5}
            return "framework", {"alpha": alpha, "portfolio": "equal"}
        if i == "tsmom":
            return "tsmom", {"lookback": p["lookback"]}
        if i == "trend_multi":
            return "trend_following", {"lookbacks": list(p["lookbacks"])}
        if i == "xs_mom":
            return "xs_momentum_ls", {"lookback": p["lookback"], "skip": p["skip"]}
        if i == "xs_mom_long":
            return "xs_momentum", {"lookback": p["lookback"], "skip": p["skip"], "top": p["top"]}
        if i == "reversal":
            return "zscore_reversion", {"window": p["window"], "entry": p["entry"]}
        if i == "ew":
            return "buy_and_hold", {}
        if i in ("risk_parity", "min_var", "hrp"):
            opt = {"risk_parity": "risk_parity", "min_var": "min_variance", "hrp": "hrp"}[i]
            return "optimized_portfolio", {
                "optimizer": opt,
                "lookback": p["lookback"],
                "rebalance_every": p.get("rebalance_every", 21),
            }
        if i == "inv_vol":
            return "inverse_volatility", {
                "window": p["window"],
                "rebalance_every": p.get("rebalance_every", 21),
            }
        if i == "vol_target":
            return "risk_parity_vol_target", {
                "window": p["window"],
                "method": "inverse_vol",
                "target_vol": p["target_vol"],
            }
        raise ValueError(f"unknown alias {i!r}")

    def backtest_args(
        self, params: dict[str, Any], *, costs: dict[str, Any] | None = None, market: str | None
    ) -> dict[str, Any]:
        name, sparams = self.strategy(params)
        args: dict[str, Any] = {
            "dataset": "$data",
            "strategy": name,
            "params": sparams,
            "costs": dict(costs if costs is not None else DEFAULT_COSTS),
        }
        account = {"initial_cash": "1000000", **self.extras.get("account", {})}
        args["account"] = account
        args.update({k: dict(v) for k, v in self.extras.items() if k != "account"})
        if market:
            args["market"] = market
        return args

    def neighbours(self, params: dict[str, Any]) -> list[dict[str, Any]]:
        """Primary parameters first, then +-25% neighbours (every one is a counted trial)."""
        base = {**self.defaults, **params}
        out = [base]
        if self.scale:
            for factor in (0.75, 1.25):
                alt = dict(base)
                for key in self.scale:
                    alt[key] = max(2, round(base[key] * factor))
                if "fast" in alt and "slow" in alt and alt["fast"] >= alt["slow"]:
                    continue
                if alt not in out:
                    out.append(alt)
        else:
            for extra in self.variants:
                alt = {**base, **extra}
                if alt not in out:
                    out.append(alt)
        return out


def _alias(*args: Any, **kw: Any) -> Alias:
    return Alias(*args, **kw)


ALIASES: dict[str, Alias] = {
    a.id: a
    for a in (
        _alias(
            "sma",
            "SMA crossover",
            "giao cắt SMA",
            r"\bsma\b|simple moving|moving average|trung binh dong|duong trung binh|golden cross|"
            r"death cross|crossover|cat nhau|giao cat",
            {"fast": 20, "slow": 50},
            ("fast", "slow"),
            "trend",
        ),
        _alias(
            "ema",
            "EMA crossover",
            "giao cắt EMA",
            r"\bema\b|exponential",
            {"fast": 12, "slow": 26},
            ("fast", "slow"),
            "trend",
            _LEVERED,
        ),
        _alias(
            "breakout",
            "N-day momentum breakout",
            "phá vỡ động lượng N ngày",
            r"breakout|donchian|price channel|channel|pha vo",
            {"lookback": 55},
            ("lookback",),
            "trend",
            _LEVERED,
        ),
        _alias(
            "tsmom",
            "time-series momentum",
            "động lượng chuỗi thời gian",
            r"tsmom|time[- ]series momentum|dong luong chuoi thoi gian",
            {"lookback": 252},
            ("lookback",),
            "trend",
            _LONG_SHORT,
        ),
        _alias(
            "trend_multi",
            "multi-lookback trend following",
            "theo xu hướng nhiều chu kỳ",
            r"trend[- ]following|multi[- ]?(lookback|horizon)|theo xu huong",
            {"lookbacks": [21, 63, 252]},
            (),
            "trend",
            _LONG_SHORT,
            ({}, {"lookbacks": [21, 63, 126]}, {"lookbacks": [42, 126, 252]}),
        ),
        _alias(
            "xs_mom",
            "cross-sectional momentum (long-short)",
            "động lượng chéo (mua-bán khống)",
            r"momentum|dong luong|winners?|relative strength|da tang",
            {"lookback": 126, "skip": 21},
            ("lookback",),
            "momentum",
            _LONG_SHORT,
        ),
        _alias(
            "xs_mom_long",
            "cross-sectional momentum (long only)",
            "động lượng chéo (chỉ mua)",
            r"long[- ]only momentum|momentum chi mua",
            {"lookback": 126, "skip": 21, "top": 3},
            ("lookback",),
            "momentum",
        ),
        _alias(
            "reversal",
            "z-score reversal",
            "đảo chiều z-score",
            r"revers|mean[- ]revers|contrarian|pairs?\b|dao chieu|hoi quy|overreact|"
            r"phan ung thai qua|oversold|fade",
            {"window": 5, "entry": 1.0},
            ("window",),
            "reversal",
            _LONG_SHORT,
        ),
        _alias(
            "ew",
            "equal weight",
            "tỷ trọng bằng nhau",
            r"equal[- ]weight|1/n|ty trong bang|chia deu|buy and hold|buy-and-hold|giu nguyen",
            {},
            (),
            "portfolio",
        ),
        _alias(
            "risk_parity",
            "risk parity",
            "cân bằng rủi ro",
            r"risk[- ]parity|equal risk contribution|can bang rui ro",
            {"lookback": 126},
            (),
            "portfolio",
        ),
        _alias(
            "min_var",
            "minimum variance",
            "phương sai tối thiểu",
            r"min(imum)?[- ]?(variance|vol)|phuong sai toi thieu|global minimum",
            {"lookback": 126},
            (),
            "portfolio",
        ),
        _alias(
            "hrp",
            "hierarchical risk parity",
            "HRP (phân cấp rủi ro)",
            r"\bhrp\b|hierarchical|herc|phan cap",
            {"lookback": 126},
            (),
            "portfolio",
        ),
        _alias(
            "inv_vol",
            "inverse volatility",
            "nghịch đảo biến động",
            r"inverse[- ]vol|nghich dao bien dong",
            {"window": 60},
            (),
            "portfolio",
        ),
        _alias(
            "vol_target",
            "volatility targeting",
            "mục tiêu biến động",
            r"vol(atility)?[- ]?target|muc tieu bien dong|dat muc bien dong",
            {"window": 126, "target_vol": 0.10},
            (),
            "portfolio",
        ),
    )
}

_PORTFOLIO_IDS = tuple(i for i, a in ALIASES.items() if a.family == "portfolio")


def _plain_text(folded: str) -> str:
    """``folded`` without the strategy names, so ``inverse-volatility`` is not a risk metric."""
    for alias in ALIASES.values():
        folded = re.sub(alias.pattern, " ", folded)
    return folded


# --------------------------------------------------------------------------- intents

INTENTS = (
    "trend",
    "momentum",
    "reversal",
    "seasonality",
    "regime",
    "autocorr",
    "volatility",
    "compare",
    "portfolio",
    "portfolio_risk",
    "factor",
    "lookahead",
    "market_rules",
    "price_band",
    "sizing",
    "cost",
    "advice",
)

# (intent, regex on folded text, weight); the best total wins, ties go to INTENTS order.
_RULES: tuple[tuple[str, str, int], ...] = (
    ("advice", r"\b(nen|co nen|khuyen)\b.{0,30}\b(mua|ban|nam giu|chot loi|cat lo|dau tu)\b", 20),
    (
        "advice",
        r"\b(ma|co phieu|chung khoan|cp|nganh) nao\b.{0,40}\b(mua|tot|tang|sinh loi|loi nhuan|ngon|dang|se)\b",
        20,
    ),
    ("advice", r"\b(mua|ban) (ma|co phieu|gi|cai gi)\b|\bdau tu (vao )?(ma|co phieu|gi)\b", 20),
    ("advice", r"\bshould i\b.{0,30}\b(buy|sell|hold|invest|short)\b", 20),
    (
        "advice",
        r"\bwhich (stocks?|shares?|tickers?|coins?)\b.{0,40}\b(buy|pick|invest|best|will|outperform|double|moon)\b",
        20,
    ),
    (
        "advice",
        r"\b(best|top|hot) (stocks?|picks?|tips?) (to|for)\b|\bstock tips?\b|\bhot stocks?\b|\bco phieu nong\b",
        20,
    ),
    (
        "advice",
        r"\b(will|is|does)\b .{0,20}\b(go up|rise|double|moon|crash|drop|tang tran|tang gia)\b.{0,15}(tomorrow|next|soon|ngay mai|tuan sau)?",
        12,
    ),
    (
        "advice",
        r"\b(price|stock) (target|prediction|forecast)\b|\bgia muc tieu\b|\bget rich\b|\blam giau\b|\bkiem tien nhanh\b|\bguarantee",
        20,
    ),
    (
        "advice",
        r"\b(ngay mai|tomorrow|tuan sau|next week)\b.{0,30}\b(tang|giam|up|down|rise|fall)\b",
        12,
    ),
    (
        "lookahead",
        r"look[- ]?ahead|nhin truoc|future (data|information|leak)|data leak|ro ri (du lieu|thong tin)|peek",
        9,
    ),
    ("sizing", r"kelly|position siz|kich thuoc vi the|ty le von", 9),
    (
        "autocorr",
        r"autocorrelat|tu tuong quan|random walk|buoc ngau nhien|volatility clustering|bien dong.{0,20}(tap trung|tu lai|cum)|cluster|serial correl",
        8,
    ),
    (
        "regime",
        r"\b(volatility|bien dong|vol)[- ](regime|state|che do)|che do bien dong|regime[- ](filter|switch)|momentum (crash|sup do)|crash risk|rui ro sup do|(high|low|cao|thap)[- ](vol\w*|bien dong)\b.{0,30}(regime|days|ngay|periods|giai doan|better|tot)",
        8,
    ),
    (
        "regime",
        r"\b(trend|momentum|xu huong|dong luong)\b.{0,40}\b(high[- ]vol\w*|low[- ]vol\w*|calm|bien dong (cao|thap)|stress|crisis|regime)",
        8,
    ),
    (
        "seasonality",
        r"seasonal|mua vu|day[- ]of[- ]the[- ]week|day of week|weekday|ngay trong tuan|theo thu\b|thang trong nam|monday|tuesday|wednesday|thursday|friday|\bthu (hai|ba|tu|nam|sau)\b|\bjanuary\b|\bjan\b|thang (1|mot|gieng)\b|turn[- ]of[- ]the[- ]month|chuyen thang|dau thang|cuoi thang|sell in may|month of (the )?year|calendar (effect|anomal)|hieu ung (thang|ngay|lich)|quarter[- ]end|cuoi quy|december|thang 12|santa",
        8,
    ),
    (
        "price_band",
        r"limit[- ]?(up|down|hits?)|hit (the )?(limit|ceiling|floor)|\b(kich|cham|ve|dong cua) (tran|san)\b|gia (tran|san)\b|\btang tran\b|\bgiam san\b|price[- ]band.{0,40}(contin|after|behav|next|follow)|(contin|after|next|behav).{0,40}(price[- ]band|limit)|bien do (gia )?.{0,30}(sau|tiep tuc|hanh vi)",
        9,
    ),
    (
        "market_rules",
        r"\b(tick size|lot size|settlement|trading hours?|price (limit|band)s?|price band|fees?|tax|margin|odd lots?|circuit breaker|ceiling|floor price|multiplier|contract size|buoc gia|lo giao dich|thanh toan|gio giao dich|bien do|phi giao dich|thue|ky quy|t\+? ?[0-9])\b",
        2,
    ),
    (
        "market_rules",
        r"\bwhat (is|are)\b|\bhow (big|many|much|wide|long)\b|\bbao nhieu\b|\bla gi\b|\bquy dinh\b|\brules?\b|\bluat\b|\bap dung\b|\bkhi nao\b|\bwhen\b",
        3,
    ),
    (
        "factor",
        r"\bfactors?\b|yeu to|\balpha\b|rank ?ic|information coefficient|\$(close|open|high|low|volume)|\b(mean|ref|std|sum|corr|csrank)\(",
        9,
    ),
    (
        "portfolio_risk",
        r"(risk|rui ro|var|cvar|expected shortfall|drawdown|sut giam) (of|cua) (a |my |the |an )?(equal[- ]weight(ed)? |can bang )?(portfolio|danh muc)|portfolio (risk|var|drawdown)|rui ro (cua )?danh muc|danh muc.{0,30}(rui ro|var|sut giam)",
        9,
    ),
    (
        "cost",
        r"(after|net of|survive|sensitiv\w*|break ?even|erode|eat)[^.?]{0,25}\b(costs?|fees?|commission|slippage)\b|\b(costs?|fees?)\b[^.?]{0,20}(sensitiv|erode|matter)|\bsau (khi tru )?phi\b|nhay cam voi phi|\bphi\b.{0,20}(an mon|anh huong)|sell tax|thue ban",
        9,
    ),
    (
        "volatility",
        r"vol(atility)?[- ]?target|muc tieu bien dong|low[- ]vol(atility)? (anomaly|premium|stocks?|portfolio)|bien dong thap|drawdown (control|limit)|kiem soat sut giam|giam sut giam|dieu chinh theo bien dong",
        8,
    ),
    (
        "portfolio",
        r"risk[- ]parity|min(imum)?[- ]?variance|phuong sai toi thieu|\bhrp\b|hierarchical|inverse[- ]vol|nghich dao bien dong|equal[- ]weight|ty trong bang nhau|rebalanc|can bang (lai|rui ro)|tai can bang|portfolio construction|xay dung danh muc|phan bo|tai co cau|can bang danh muc",
        6,
    ),
    ("momentum", r"momentum|dong luong|winners?|relative strength|da tang|\b12[- ]?1\b", 5),
    (
        "reversal",
        r"revers|mean[- ]revers|contrarian|\bpairs?\b|dao chieu|hoi quy|overreact|phan ung thai qua|oversold",
        5,
    ),
    (
        "trend",
        r"\b(sma|ema)\b|moving average|crossover|golden cross|death cross|trend|breakout|donchian|channel|trung binh dong|duong trung binh|xu huong|cat nhau|giao cat|pha vo|tsmom",
        5,
    ),
    (
        "compare",
        r"\bvs\.?\b|versus|compare|so sanh|so voi|better than|beat|tot hon|outperform|hon han",
        2,
    ),
)
_COMPILED = tuple((i, re.compile(p), w) for i, p, w in _RULES)

MIN_SCORE = 4


@dataclass(frozen=True)
class Parsed:
    intent: str
    params: dict[str, Any]
    data: dict[str, Any]
    lang: str
    score: int = 0


def _scores(folded: str) -> dict[str, int]:
    out: dict[str, int] = {}
    for intent, rx, weight in _COMPILED:
        if rx.search(folded):
            out[intent] = out.get(intent, 0) + weight
    return out


def _ints(text: str) -> list[int]:
    return [int(x) for x in re.findall(r"(?<![\w.])\d{1,4}(?![\w.]*\d)", text)]


def _aliases_in(folded: str, raw: str, family: str | None = None) -> list[str]:
    """Aliases mentioned in order of appearance (``ema`` also hides ``sma``-like generics)."""
    hits: list[tuple[int, str]] = []
    for alias in ALIASES.values():
        if family and alias.family != family:
            continue
        m = re.search(alias.pattern, folded)
        if m:
            hits.append((m.start(), alias.id))
    hits.sort()
    ids = [i for _, i in hits]
    # specific beats generic: an EMA/breakout/tsmom mention is not also an SMA crossover
    if "sma" in ids and any(i in ids for i in ("ema", "breakout", "tsmom")):
        if not re.search(r"\bsma\b|simple moving", folded):
            ids.remove("sma")
    if "xs_mom_long" in ids and "xs_mom" in ids:
        ids.remove("xs_mom")
    if "tsmom" in ids and "xs_mom" in ids:
        ids.remove("xs_mom")
    if "hrp" in ids and "risk_parity" in ids:
        ids.remove("risk_parity")
    if "breakout" in ids and "xs_mom" in ids:
        ids.remove("xs_mom")
    if "trend_multi" in ids and "sma" in ids and not re.search(r"\bsma\b|crossover", folded):
        ids.remove("sma")
    return ids


def _windows(folded: str) -> tuple[int, int] | None:
    m = re.search(r"(\d{1,3})\s*(?:/|-|,|and|va|vs|&|x|\s)\s*(\d{1,3})(?!\d)", folded)
    if m:
        a, b = int(m.group(1)), int(m.group(2))
        if a != b and max(a, b) <= 400:
            return (a, b) if a < b else (b, a)
    return None


def _market(folded: str) -> str | None:
    m = re.search(r"\bvn\.(hose|hnx|upcom|vn30f)\b", folded)
    if m:
        return f"vn.{m.group(1)}"
    for word in ("hose", "hnx", "upcom"):
        if re.search(rf"\b{word}\b", folded):
            return f"vn.{word}"
    if re.search(r"\bvn30f\b|phai sinh|futures vn|vn30 futures", folded):
        return "vn.vn30f"
    if re.search(r"\bus (equity|equities|stocks?)\b|\bnyse\b|\bnasdaq\b", folded):
        return "us.equity"
    if re.search(r"\bcrypto\b", folded):
        return "crypto.spot"
    return None


def _data_hints(question: str, folded: str) -> dict[str, Any]:
    out: dict[str, Any] = {}
    m = re.search(r"\bseed[ =:]*(\d{1,9})\b", folded)
    if m:
        out["seed"] = int(m.group(1))
    m = re.search(r"(\d{2,5})\s*(?:days?|ngay|bars?|phien)\b", folded)
    if m:
        out["days"] = int(m.group(1))
    m = re.search(r"(\d{1,2})\s*(?:years?|nam)\b", folded)
    if m and "days" not in out:
        out["days"] = int(m.group(1)) * 252
    market = _market(folded)
    if market:
        out["market"] = market
    m = re.search(r"[\w./~-]+\.csv\b", question)
    if m:
        out["csv"] = m.group(0)
    m = re.search(
        r"\bsymbols?[: ]+([A-Za-z0-9._]{1,12}(?:[ ,]+[A-Za-z0-9._]{1,12}){0,15})", question
    )
    if m:
        out["symbols"] = [s for s in re.split(r"[ ,]+", m.group(1).upper()) if s]
    return out


def _bps(value: float) -> int | str:
    """A cost in basis points as the lab wants it: an integer or a decimal string."""
    return int(value) if float(value).is_integer() else str(value)


_FACTOR_VARIANTS: dict[str, tuple[str, ...]] = {
    "momentum": ("$close/Ref($close,63)-1", "$close/Ref($close,252)-1"),
    "reversal": ("-1*($close/Ref($close,3)-1)", "-1*($close/Ref($close,10)-1)"),
    "low_vol": ("-1*Std($close/Ref($close,1)-1,20)", "-1*Std($close/Ref($close,1)-1,120)"),
    "flow": (
        "Sum(Sign($close-Ref($close,1))*$volume,5)/Sum($volume,5)",
        "Sum(Sign($close-Ref($close,1))*$volume,20)/Sum($volume,20)",
    ),
    "volume": ("$volume/Mean($volume,10)-1", "$volume/Mean($volume,60)-1"),
    "ma_gap": ("$close/Mean($close,10)-1", "$close/Mean($close,50)-1"),
}


_FACTOR_PRESETS: dict[str, tuple[str, str, str, str]] = {
    "momentum": ("$close/Ref($close,126)-1", "momentum", "động lượng", r"momentum|dong luong"),
    "reversal": (
        "-1*($close/Ref($close,5)-1)",
        "short-term reversal",
        "đảo chiều ngắn hạn",
        r"revers|dao chieu",
    ),
    "low_vol": (
        "-1*Std($close/Ref($close,1)-1,60)",
        "low volatility",
        "biến động thấp",
        r"low[- ]vol|bien dong thap",
    ),
    "flow": (
        "Sum(Sign($close-Ref($close,1))*$volume,10)/Sum($volume,10)",
        "signed-volume flow (foreign-flow style)",
        "dòng tiền theo khối lượng (kiểu khối ngoại)",
        r"flow|foreign|khoi ngoai|dong tien|ngoai",
    ),
    "volume": (
        "$volume/Mean($volume,20)-1",
        "volume surge",
        "khối lượng đột biến",
        r"volume|khoi luong",
    ),
    "ma_gap": (
        "$close/Mean($close,20)-1",
        "distance from the 20-day average",
        "khoảng cách tới MA20",
        r"gap|distance|khoang cach",
    ),
}


def _expression(question: str) -> str | None:
    for m in re.finditer(r"`([^`]+)`|\"([^\"]+)\"", question):
        text = m.group(1) or m.group(2)
        if "$" in text or "(" in text:
            return text.strip()
    m = re.search(r"([A-Z][A-Za-z]+\(.*\)(?:\s*[-+*/]\s*[\d.$A-Za-z(]+.*)?)", question)
    if m and "(" in m.group(1):
        return m.group(1).strip().rstrip("?.")
    m = re.search(r"(\$[a-z]+[^?]*)", question)
    if m:
        return m.group(1).strip().rstrip("?.")
    return None


def _parse_seasonality(folded: str) -> dict[str, Any]:
    weekday_names = {
        "monday": 0, "thu hai": 0, "tuesday": 1, "thu ba": 1, "wednesday": 2, "thu tu": 2,
        "thursday": 3, "thu nam": 3, "friday": 4, "thu sau": 4,
    }  # fmt: skip
    for name, idx in weekday_names.items():
        if re.search(rf"\b{name}\b", folded):
            return {"effect": "day_of_week", "value": idx}
    if re.search(r"sell in may|half[- ]year|nua nam", folded):
        return {"effect": "half_year", "value": None}
    if re.search(r"turn[- ]of[- ]the[- ]month|dau thang|cuoi thang|chuyen thang", folded):
        return {"effect": "turn_of_month", "value": None}
    if re.search(r"quarter[- ]end|cuoi quy", folded):
        return {"effect": "quarter_end", "value": None}
    if re.search(r"\bjan(uary)?\b|thang (1|mot|gieng)\b", folded):
        return {"effect": "month", "value": 1}
    if re.search(r"december|santa|thang 12", folded):
        return {"effect": "month", "value": 12}
    if re.search(r"day[- ]of[- ]the[- ]week|day of week|weekday|theo thu|ngay trong tuan", folded):
        return {"effect": "day_of_week", "value": None}
    return {"effect": "month", "value": None}


def parse_question(question: str, lang: str | None = None) -> Parsed | None:
    """Intent and parameters of ``question``; ``None`` when no intent scores high enough."""
    lang = lang or detect_lang(question)
    folded = fold(question)
    scores = _scores(folded)
    if not scores:
        return None
    best = max(scores.values())
    intent = next(i for i in INTENTS if scores.get(i) == best)
    if best < MIN_SCORE:
        return None
    data = _data_hints(question, folded)
    params: dict[str, Any] = {}
    mentioned = _aliases_in(folded, question)
    nums = _windows(folded)

    if intent in ("trend", "momentum", "reversal", "compare", "portfolio", "cost", "lookahead"):
        families = {ALIASES[i].family for i in mentioned}
        distinct = list(dict.fromkeys(mentioned))
        # an "equal weight" mention is a baseline, never the thing being tested
        tested = [i for i in distinct if i != "ew"]
        if intent in ("trend", "momentum", "reversal", "compare", "portfolio") and (
            len(distinct) >= 2
        ):
            intent = "portfolio" if families == {"portfolio"} else "compare"
            first, second = distinct[0], distinct[1]
            if intent == "portfolio" and "ew" in (first, second):
                first, second = (tested[0], "ew") if tested else (first, second)
            params.update({"treat": first, "base": second})
            params["metric"] = "sharpe"
            if re.search(r"drawdown|sut giam", folded):
                params["metric"] = "max_drawdown"
            elif re.search(r"\bvol(atility)?\b|bien dong", _plain_text(folded)):
                params["metric"] = "volatility"
        elif intent == "portfolio":
            alias = tested[0] if tested else "risk_parity"
            if re.search(r"rebalanc|tai co cau|tai can bang|can bang lai", folded):
                alias = tested[0] if tested else "inv_vol"
                every = {"weekly": 5, "hang tuan": 5, "monthly": 21, "hang thang": 21,
                         "quarterly": 63, "hang quy": 63, "annual": 252, "hang nam": 252}  # fmt: skip
                found = sorted(
                    (m.start(), days)
                    for word, days in every.items()
                    for m in re.finditer(word, folded)
                )
                params.update(
                    {"treat": alias, "base": alias, "rebalance": True, "metric": "sharpe"}
                )
                if len(found) >= 2:
                    params["treat_every"], params["base_every"] = found[0][1], found[1][1]
            else:
                params.update({"treat": alias, "base": "ew", "metric": "sharpe"})
                if re.search(r"\bvol(atility)?\b|bien dong", _plain_text(folded)):
                    params["metric"] = "volatility"
            if re.search(r"drawdown|sut giam", folded):
                params["metric"] = "max_drawdown"
        else:
            if intent == "trend":
                alias = next((i for i in distinct if ALIASES[i].family == "trend"), "sma")
            elif intent == "momentum":
                alias = next((i for i in distinct if ALIASES[i].family == "momentum"), "xs_mom")
            elif intent == "reversal":
                alias = "reversal"
            else:
                alias = next((i for i in tested), "sma")
            params["alias"] = alias
            if nums and alias in ("sma", "ema"):
                params["fast"], params["slow"] = nums
            elif alias == "breakout":
                got = _ints(folded)
                if got:
                    params["lookback"] = got[0]
            elif alias in ("xs_mom", "xs_mom_long") and re.search(r"\b12[- ]?1\b", folded):
                params["lookback"], params["skip"] = 252, 21
                data.setdefault("days", 1008)
            elif alias in ("xs_mom", "xs_mom_long") and re.search(r"\b6[- ]?1\b", folded):
                params["lookback"], params["skip"] = 126, 21
            elif alias == "reversal":
                m = re.search(r"(\d{1,3})[- ]?(?:day|ngay|d\b)", folded)
                if m:
                    params["window"] = int(m.group(1))
                elif re.search(r"\bweek|tuan|1w", folded):
                    params["window"] = 5
                elif re.search(r"\bmonth|thang", folded):
                    params["window"] = 21
                else:
                    params["window"] = 5
            if intent == "cost":
                m = re.search(r"(\d+(?:\.\d+)?)\s*bps", folded)
                params["cost_bps"] = float(m.group(1)) if m else 25.0
                if re.search(r"sell tax|thue ban", folded):
                    params["sell_tax_bps"] = 10.0
                    data.setdefault("market", "vn.hose")
        if (
            intent in ("trend", "momentum", "reversal", "lookahead", "cost")
            and "alias" not in params
        ):
            params["alias"] = "sma"
    elif intent == "seasonality":
        params.update(_parse_seasonality(folded))
        params["named"] = params["value"] is not None or params["effect"] in (
            "turn_of_month", "half_year", "quarter_end",
        )  # fmt: skip
        data.setdefault("days", 1260)
    elif intent == "regime":
        if re.search(r"trend|xu huong|sma|ema", folded):
            params.update({"subject": "trend", "alias": "sma"})
            if nums:
                params["fast"], params["slow"] = nums
        elif re.search(r"momentum|dong luong", folded):
            params.update({"subject": "momentum", "alias": "xs_mom"})
        else:
            params["subject"] = "market"
        params["better"] = "low"
        if params["subject"] != "momentum" and re.search(
            r"high[- ]vol|bien dong (cao|manh)|stress|crisis|khung hoang", folded
        ):
            params["better"] = "high"
    elif intent == "autocorr":
        clustering = re.search(r"cluster|tap trung|cum|volatility|bien dong|abs|square", folded)
        params.update({"transform": "abs" if clustering else "level", "lag": 1})
    elif intent == "volatility":
        if re.search(r"low[- ]vol|bien dong thap", folded):
            params["mode"] = "low_vol"
        elif re.search(r"drawdown|sut giam", folded):
            params["mode"] = "drawdown"
        else:
            params["mode"] = "target"
    elif intent == "portfolio_risk":
        data.setdefault("days", 756)
    elif intent == "factor":
        expr = _expression(question)
        if expr:
            params["expressions"] = [expr]
        else:
            keys = [k for k, v in _FACTOR_PRESETS.items() if re.search(v[3], folded)]
            if "flow" in keys:
                keys = ["flow"]
            params["presets"] = keys[:1] or ["momentum"]
        data.setdefault("symbols_n", 10)
    elif intent == "market_rules":
        params["market"] = data.pop("market", None) or "vn.hose"
        params["topic"] = "rules"
    elif intent == "price_band":
        params["side"] = (
            "down"
            if re.search(r"limit[- ]?down|floor|giam san|\bsan\b|cham san|kich san", folded)
            else "up"
        )
        m = re.search(r"(\d{1,2})[- ]?(?:day|ngay)", folded)
        params["horizon"] = (
            int(m.group(1)) if m else (5 if re.search(r"week|tuan|trend|xu huong", folded) else 1)
        )
        data.setdefault("market", "vn.hose")
    elif intent == "sizing":
        pass
    return Parsed(intent, params, data, lang, best)


# --------------------------------------------------------------------------- drafts


@dataclass
class Draft:
    """What an intent contributes to a plan before the data spec and seed are attached."""

    hypothesis: str
    rejection_rule: str
    steps: list[tuple[str, dict[str, Any]]]
    meta: dict[str, Any]
    data: dict[str, Any] = field(default_factory=dict)  # data defaults for this intent


XS_SYMBOLS = ["AAA", "BBB", "CCC", "DDD", "EEE", "FFF", "GGG", "HHH"]
BASE_SYMBOLS = ["AAA", "BBB", "CCC", "DDD"]

_STRAT_RULE = {
    "vi": (
        "Bác bỏ nếu kiểm tra nhìn trước thất bại hoặc Sharpe không dương hay không tính được. "
        "Nếu kiểm tra chưa kết luận hoặc thiếu xác suất Sharpe giảm phát của chính cấu hình được hỏi sau khi đếm mọi lần thử thì chưa đủ bằng chứng. "
        "Nếu có, bác bỏ khi PBO vượt 0,5. Nếu xác suất dưới 0,95, mẫu ngắn hơn mức tối thiểu thì chưa đủ bằng chứng, còn lại bác bỏ. "
        "Xác suất từ 0,95 trở lên nhưng không tính được PBO thì chưa đủ bằng chứng."
    ),
    "en": (
        "Reject if the look-ahead audit fails or Sharpe is nonpositive or undefined. "
        "An incomplete audit or missing deflated Sharpe probability for the requested configuration after counting all trials is inconclusive. "
        "Otherwise reject if PBO exceeds 0.5. Below 0.95 probability, a short track record is inconclusive; otherwise reject that low probability. "
        "A probability of at least 0.95 without a computable PBO is inconclusive."
    ),
}


def _strategy_draft(lang: str, alias_id: str, params: dict[str, Any], market: str | None,
                    costs: dict[str, Any] | None = None, tag: str = "",
                    solo: bool = False) -> Draft:  # fmt: skip
    alias = ALIASES[alias_id]
    variants = alias.neighbours(params)[: 1 if solo else None]
    steps = [("backtest", alias.backtest_args(v, costs=costs, market=market)) for v in variants]
    n_signals = 3 if alias_id == "trend_multi" else 6
    steps.append(("audit_lookahead", {**steps[0][1], "n_signals": n_signals, "seed": 0}))
    label = alias.label(lang, variants[0])
    hypothesis = _t(
        lang,
        f"{label} {tag}mang lại tỷ lệ Sharpe dương có ý nghĩa thống kê sau khi trừ phí và "
        "đếm mọi cấu hình đã thử.",
        f"The {label} strategy {tag}earns a positive Sharpe ratio that remains statistically "
        "significant after costs and after counting every configuration tried.",
    )
    rule = _STRAT_RULE[lang]
    meta = {
        "test": "strategy",
        "alias": alias_id,
        "label": label,
        "primary": 0,
        "n_variants": len(variants),
        "audit_step": len(variants),
    }
    data = _alias_data(alias_id)
    return Draft(hypothesis, rule, steps, meta, data)


def _alias_data(alias_id: str) -> dict[str, Any]:
    alias = ALIASES[alias_id]
    if alias.family in ("momentum", "reversal") or alias_id in ("tsmom", "trend_multi"):
        syms = XS_SYMBOLS[:5] if alias_id in ("tsmom", "trend_multi") else XS_SYMBOLS
        data: dict[str, Any] = {"symbols": syms if alias.family != "reversal" else BASE_SYMBOLS}
    elif alias.family == "portfolio":
        data = {"symbols": XS_SYMBOLS[:6]}
    else:
        data = {}
    if alias_id in ("tsmom", "trend_multi"):
        data["days"] = 1008
    return data


def _compare_draft(lang: str, p: dict[str, Any], market: str | None) -> Draft:
    treat, base = ALIASES[p["treat"]], ALIASES[p["base"]]
    t_params = dict(p.get("treat_params", {}))
    b_params = dict(p.get("base_params", {}))
    metric = p.get("metric", "sharpe")
    if p.get("rebalance"):
        t_params.setdefault("rebalance_every", p.get("treat_every", 21))
        b_params.setdefault("rebalance_every", p.get("base_every", 63))
    t_label = treat.label(lang, {**treat.defaults, **t_params})
    b_label = base.label(lang, {**base.defaults, **b_params})
    if p.get("rebalance"):
        t_label += _t(lang, f" (tái cân bằng mỗi {t_params['rebalance_every']} phiên)",
                      f" (rebalanced every {t_params['rebalance_every']} bars)")  # fmt: skip
        b_label += _t(lang, f" (tái cân bằng mỗi {b_params['rebalance_every']} phiên)",
                      f" (rebalanced every {b_params['rebalance_every']} bars)")  # fmt: skip
    m_name = {
        "sharpe": _t(lang, "tỷ lệ Sharpe", "Sharpe ratio"),
        "volatility": _t(lang, "biến động", "volatility"),
        "max_drawdown": _t(lang, "mức sụt giảm tối đa", "maximum drawdown"),
        "total_return": _t(lang, "lợi suất tổng", "total return"),
    }[metric]
    better = (
        _t(lang, "cao hơn", "higher") if metric in ("sharpe", "total_return")
        else _t(lang, "thấp hơn", "lower")
    )  # fmt: skip
    t_costs = p.get("treat_costs")
    steps = [
        ("backtest", base.backtest_args(b_params, costs=p.get("base_costs"), market=p.get("base_market", market))),
        ("backtest", treat.backtest_args(t_params, costs=t_costs, market=market)),
    ]  # fmt: skip
    steps.append(("audit_lookahead", {**steps[1][1], "n_signals": 6, "seed": 0}))
    hypothesis = p.get("hypothesis_text") or _t(
        lang,
        f"{t_label} có {m_name} {better} {b_label} trên cùng dữ liệu, và khác biệt không do "
        "ngẫu nhiên.",
        f"{t_label} has a {better} {m_name} than {b_label} on the same data, and the difference "
        "is not noise.",
    )
    rule = _t(
        lang,
        f"Bác bỏ trừ khi xác suất bootstrap theo khối (400 lần) rằng {t_label} tốt hơn "
        f"{b_label} về {m_name} đạt ít nhất 0,95 và kiểm tra nhìn trước đạt. "
        "Ngược lại với xác suất ≤ 0,05 là bị bác bỏ ngược chiều; mẫu dưới 60 phiên là chưa đủ "
        "bằng chứng.",
        f"Reject unless the paired block-bootstrap probability (400 resamples) that {t_label} "
        f"beats {b_label} on {m_name} is at least 0.95 and the look-ahead audit passes. "
        "Fewer than 60 observations is inconclusive.",
    )
    meta = {
        "test": "compare",
        "treat": p["treat"], "base": p["base"], "metric": metric,
        "treat_label": t_label, "base_label": b_label,
        "base_step": 0, "treat_step": 1, "audit_step": 2,
    }  # fmt: skip
    data = {**_alias_data(p["treat"])}
    if "ew" not in (p["treat"], p["base"]) or p["treat"] in ("tsmom", "trend_multi"):
        data.update({k: v for k, v in _alias_data(p["base"]).items() if k not in data})
    return Draft(hypothesis, rule, steps, meta, data)


def _seasonality_draft(lang: str, p: dict[str, Any]) -> Draft:
    effect, value = p["effect"], p.get("value")
    named = p.get("named", value is not None)
    month_names_en = ["January", "February", "March", "April", "May", "June", "July", "August",
                      "September", "October", "November", "December"]  # fmt: skip
    dow_vi = ["thứ Hai", "thứ Ba", "thứ Tư", "thứ Năm", "thứ Sáu"]
    dow_en = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]
    if effect == "month" and value:
        what = _t(lang, f"tháng {value}", month_names_en[value - 1])
    elif effect == "month":
        what = _t(lang, "một tháng nào đó trong năm", "some calendar month")
    elif effect == "day_of_week" and value is not None:
        what = _t(lang, dow_vi[value], dow_en[value])
    elif effect == "day_of_week":
        what = _t(lang, "một ngày nào đó trong tuần", "some weekday")
    elif effect == "turn_of_month":
        what = _t(lang, "đầu và cuối tháng (phiên cuối tháng và 3 phiên đầu tháng sau)",
                  "the turn of the month (last bar of a month and first three of the next)")  # fmt: skip
    elif effect == "half_year":
        what = _t(lang, "nửa năm tháng 11 đến tháng 4", "the November-April half of the year")
    else:
        what = _t(
            lang, "các tháng cuối quý (3, 6, 9, 12)", "quarter-end months (Mar, Jun, Sep, Dec)"
        )
    if named:
        hypothesis = _t(
            lang,
            f"Lợi suất trung bình mỗi phiên trong {what} cao hơn các phiên còn lại.",
            f"Mean daily return in {what} is higher than on all other days.",
        )
        rule = _t(
            lang,
            "Bác bỏ trừ khi p-value một phía của kiểm định Welch (lợi suất trong nhóm so với "
            "phần còn lại) nhỏ hơn 0,05. Dưới 10 quan sát trong nhóm là chưa đủ bằng chứng.",
            "Reject unless the one-sided Welch p-value (returns inside the bucket versus all "
            "other days) is below 0.05. Fewer than 10 observations in the bucket is inconclusive.",
        )
    else:
        hypothesis = _t(
            lang,
            f"Có ít nhất một nhóm ({what}) có lợi suất trung bình khác biệt có ý nghĩa so với "
            "phần còn lại.",
            f"At least one bucket ({what}) has a mean return that differs from all other days.",
        )
        rule = _t(
            lang,
            "Bác bỏ trừ khi p-value hai phía của nhóm mạnh nhất, nhân với số nhóm (hiệu chỉnh "
            "Bonferroni), nhỏ hơn 0,05. Dưới 10 quan sát trong một nhóm là chưa đủ bằng chứng.",
            "Reject unless the two-sided p-value of the strongest bucket, multiplied by the number "
            "of buckets (Bonferroni), is below 0.05. Fewer than 10 observations in a bucket is "
            "inconclusive.",
        )
    steps = [
        (
            "stat_seasonality",
            {"dataset": "$data", "effect": effect, "value": value, "named": bool(named)},
        )
    ]
    return Draft(
        hypothesis,
        rule,
        steps,
        {"test": "seasonality", "what": what, "effect": effect},
        {"days": 1260},
    )


def _regime_draft(lang: str, p: dict[str, Any], market: str | None) -> Draft:
    subject, better = p["subject"], p.get("better", "low")
    steps: list[tuple[str, dict[str, Any]]] = []
    meta: dict[str, Any] = {"test": "regime", "subject": subject, "better": better}
    data: dict[str, Any] = {}
    if subject == "market":
        steps.append(("stat_regime", {"dataset": "$data", "subject": "market", "better": better}))
        what = _t(lang, "thị trường (trung bình các mã)", "the market (equal-weight average)")
    else:
        alias_id = p.get("alias", "sma")
        alias = ALIASES[alias_id]
        params = {k: v for k, v in p.items() if k in alias.defaults}
        bt = alias.backtest_args({**alias.defaults, **params}, market=market)
        steps.append(("backtest", bt))
        steps.append(("audit_lookahead", {**bt, "n_signals": 6, "seed": 0}))
        steps.append(
            (
                "stat_regime",
                {"dataset": "$data", "subject": "trial", "trial_step": 0, "better": better},
            )
        )
        what = alias.label(lang, {**alias.defaults, **params})
        meta.update({"alias": alias_id, "label": what, "primary": 0, "audit_step": 1})
        data = _alias_data(alias_id)
    calm = _t(lang, "ít biến động", "low-volatility")
    wild = _t(lang, "nhiều biến động", "high-volatility")
    good, bad = (calm, wild) if better == "low" else (wild, calm)
    meta["what"] = what
    hypothesis = _t(
        lang,
        f"Lợi suất trung bình mỗi phiên của {what} trong các ngày {good} cao hơn các ngày {bad}.",
        f"The mean daily return of {what} is higher on {good} days than on {bad} days.",
    )
    rule = _t(
        lang,
        "Phiên được chia theo biến động 20 phiên trước đó so với trung vị mẫu. Bác bỏ trừ khi "
        "p-value một phía của kiểm định Welch nhỏ hơn 0,05; dưới 10 quan sát mỗi nhóm là chưa "
        "đủ bằng chứng.",
        "Days are split by the trailing 20-day volatility against the sample median. Reject "
        "unless the one-sided Welch p-value is below 0.05; fewer than 10 observations in a "
        "group is inconclusive.",
    )
    return Draft(hypothesis, rule, steps, meta, data)


def _autocorr_draft(lang: str, p: dict[str, Any]) -> Draft:
    transform, lag = p.get("transform", "level"), p.get("lag", 1)
    what = {
        "level": _t(lang, "lợi suất", "returns"),
        "abs": _t(lang, "độ lớn của lợi suất (biến động)", "the size of returns (volatility)"),
        "square": _t(lang, "bình phương lợi suất", "squared returns"),
    }[transform]
    hypothesis = _t(
        lang,
        f"{what.capitalize()} có tự tương quan khác 0 ở độ trễ {lag} phiên.",
        f"{what.capitalize()} are autocorrelated at lag {lag}.",
    )
    rule = _t(
        lang,
        "Bác bỏ trừ khi p-value hai phía của hệ số tự tương quan (xấp xỉ chuẩn) nhỏ hơn 0,05.",
        "Reject unless the two-sided p-value of the autocorrelation (normal approximation) is "
        "below 0.05.",
    )
    steps = [("stat_autocorr", {"dataset": "$data", "transform": transform, "lag": lag})]
    return Draft(hypothesis, rule, steps, {"test": "autocorr", "what": what}, {"days": 1260})


def _price_band_draft(lang: str, p: dict[str, Any], market: str | None) -> Draft:
    side, horizon = p.get("side", "up"), int(p.get("horizon", 1))
    mk = market or "vn.hose"
    dir_word = _t(
        lang, "trần" if side == "up" else "sàn", "limit-up" if side == "up" else "limit-down"
    )
    hypothesis = _t(
        lang,
        f"Sau khi một mã kịch {dir_word} ({mk}), lợi suất {horizon} phiên kế tiếp "
        f"{'cao hơn' if side == 'up' else 'thấp hơn'} của các mã khác cùng ngày (xu hướng tiếp "
        "diễn).",
        f"After a stock closes {dir_word} ({mk}), its next {horizon}-day return is "
        f"{'higher' if side == 'up' else 'lower'} than that of the other names on the same day "
        "(continuation).",
    )
    rule = _t(
        lang,
        "Kịch biên độ là mức thay đổi giá đóng cửa ít nhất 98% biên độ của sàn. Mỗi ngày sự kiện "
        "là một quan sát: lợi suất sau đó của các mã kịch biên độ trừ của các mã khác cùng ngày. "
        "Bác bỏ trừ khi p-value một phía của trung bình đó (sai số Bartlett theo số phiên nắm giữ) "
        "nhỏ hơn 0,05; dưới 10 ngày sự kiện là chưa đủ bằng chứng.",
        "A hit is a close-to-close move of at least 98% of the venue's price band. Each event day "
        "is one observation: the forward return of the names that hit minus that of the other "
        "names on the same day. Reject unless the one-sided p-value of its mean (Bartlett error "
        "over the horizon) is below 0.05; fewer than 10 event days is inconclusive.",
    )
    steps = [
        ("stat_limit_hits", {"dataset": "$data", "market": mk, "side": side, "horizon": horizon})
    ]
    data = {
        "market": mk,
        "days": 1260,
        "annual_vol": 0.45,
        "jump_intensity": 6.0,
        "symbols": XS_SYMBOLS,
    }
    return Draft(
        hypothesis,
        rule,
        steps,
        {"test": "price_band", "side": side, "horizon": horizon, "market": mk},
        data,
    )


def _factor_draft(lang: str, p: dict[str, Any]) -> Draft:
    exprs = list(p.get("expressions") or [])
    labels: list[str] = []
    for key in p.get("presets", []):
        e, en, vi, _ = _FACTOR_PRESETS[key]
        exprs.extend([e, *_FACTOR_VARIANTS[key]])
        labels.append(vi if lang == "vi" else en)
    if not labels:
        labels = exprs[:1]
    label = ", ".join(labels)
    horizon = int(p.get("horizon", 5))
    hypothesis = _t(
        lang,
        f"Yếu tố “{label}” có hệ số tương quan hạng (rank IC) dương với lợi suất {horizon} phiên "
        "kế tiếp, vẫn có ý nghĩa sau khi đếm mọi ứng viên đã thử.",
        f"The factor “{label}” has a positive rank IC with the next {horizon}-day return that "
        "stays significant after counting every candidate tried.",
    )
    rule = _t(
        lang,
        f"Bác bỏ nếu xác suất Sharpe giảm phát của yếu tố tốt nhất trong {len(exprs)} ứng viên "
        "dưới 0,95 hoặc IC trung bình không dương.",
        f"Reject if the deflated Sharpe probability of the best of the {len(exprs)} candidate(s) "
        "is below 0.95 or its mean IC is not positive.",
    )
    steps = [
        (
            "factor_eval",
            {
                "dataset": "$data",
                "expressions": exprs,
                "horizon": horizon,
                "metric": "rank_ic",
                "min_names": 5,
            },
        )
    ]
    return Draft(
        hypothesis,
        rule,
        steps,
        {"test": "factor", "label": label, "expressions": exprs},
        {"symbols": XS_SYMBOLS + ["III", "JJJ"]},
    )


def _lookahead_draft(lang: str, p: dict[str, Any], market: str | None) -> Draft:
    alias = ALIASES[p.get("alias", "sma")]
    params = {k: v for k, v in p.items() if k in alias.defaults}
    bt = alias.backtest_args({**alias.defaults, **params}, market=market)
    label = alias.label(lang, {**alias.defaults, **params})
    hypothesis = _t(
        lang,
        f"Các quyết định được kiểm của {label} không đổi khi bỏ dữ liệu tương lai.",
        f"The checked decisions of {label} are unchanged when later data is removed.",
    )
    rule = _t(
        lang,
        "Bác bỏ nếu có quyết định được kiểm thay đổi. Không suy rộng sang thời điểm chưa kiểm.",
        "Reject if any checked decision changes. Draw no conclusion about unchecked times.",
    )
    steps = [("audit_lookahead", {**bt, "n_signals": 10, "seed": 0})]
    return Draft(
        hypothesis,
        rule,
        steps,
        {"test": "lookahead", "label": label, "alias": p.get("alias", "sma")},
        _alias_data(p.get("alias", "sma")),
    )


def _rules_draft(lang: str, p: dict[str, Any]) -> Draft:
    market = p.get("market", "vn.hose")
    hypothesis = _t(lang, f"Câu hỏi về quy định của {market}; không có giả thuyết để kiểm định.",
                    f"A question about the rules of {market}; there is no hypothesis to test.")  # fmt: skip
    rule = _t(lang, "Không kiểm định: câu trả lời lấy nguyên từ hồ sơ quy định của thị trường.",
              "No test: the answer is read from the venue's rulebook as it is.")  # fmt: skip
    return Draft(
        hypothesis, rule, [("markets", {"market": market})], {"test": "rules", "market": market}, {}
    )


def _risk_draft(lang: str, p: dict[str, Any], market: str | None) -> Draft:
    alias = ALIASES["ew"]
    bt = alias.backtest_args({}, market=market)
    hypothesis = _t(lang, "Mô tả rủi ro của danh mục tỷ trọng bằng nhau; không có giả thuyết để kiểm định.",
                    "A description of the risk of an equal-weight portfolio; there is no hypothesis to test.")  # fmt: skip
    rule = _t(lang, "Không kiểm định: các số đo (VaR, CVaR, sụt giảm) chỉ mô tả mẫu.",
              "No test: VaR, CVaR and drawdown only describe the sample.")  # fmt: skip
    return Draft(
        hypothesis,
        rule,
        [("backtest", bt)],
        {"test": "risk", "primary": 0},
        {"symbols": XS_SYMBOLS[:6]},
    )


def _sizing_draft(lang: str, p: dict[str, Any]) -> Draft:
    hypothesis = _t(lang, "Mô tả tỷ lệ Kelly của danh mục tỷ trọng bằng nhau; không có giả thuyết để kiểm định.",
                    "A description of the Kelly fraction of an equal-weight portfolio; there is no hypothesis to test.")  # fmt: skip
    rule = _t(lang, "Không kiểm định: tỷ lệ Kelly ước lượng trong mẫu rất nhạy với sai số ước lượng.",
              "No test: an in-sample Kelly fraction is very sensitive to estimation error.")  # fmt: skip
    return Draft(
        hypothesis, rule, [("stat_kelly", {"dataset": "$data"})], {"test": "kelly"}, {"days": 1260}
    )


def _advice_draft(lang: str) -> Draft:
    hypothesis = _t(lang, "Không có giả thuyết: câu hỏi xin lời khuyên mua, bán hoặc nắm giữ.",
                    "No hypothesis: the question asks for a buy, sell or hold recommendation.")  # fmt: skip
    rule = _t(lang, "Từ chối: VietQuant chỉ tạo thống kê và mô phỏng, không đưa ra khuyến nghị đầu tư.",
              "Refuse: VietQuant produces statistics and simulations, never investment recommendations.")  # fmt: skip
    return Draft(hypothesis, rule, [], {"test": "refused"}, {})


def _volatility_draft(lang: str, p: dict[str, Any], market: str | None) -> Draft:
    mode = p.get("mode", "target")
    if mode == "low_vol":
        q = {"treat": "inv_vol", "base": "ew", "metric": "sharpe"}
        q["hypothesis_text"] = _t(
            lang,
            "Danh mục nghịch đảo biến động có tỷ lệ Sharpe cao hơn danh mục tỷ trọng bằng nhau.",
            "An inverse-volatility portfolio has a higher Sharpe ratio than an equal-weight one.",
        )
    elif mode == "drawdown":
        q = {"treat": "vol_target", "base": "ew", "metric": "max_drawdown",
             "treat_params": {"target_vol": 0.08}}  # fmt: skip
    else:
        q = {"treat": "vol_target", "base": "ew", "metric": "volatility"}
    return _compare_draft(lang, q, market)


def _stressed_costs(costs: dict[str, Any]) -> dict[str, Any]:
    return {**costs, "commission_bps": _bps(float(costs.get("commission_bps", 0)) * 1.5)}


def _cost_draft(lang: str, p: dict[str, Any], market: str | None) -> Draft:
    alias_id = p.get("alias", "sma")
    alias = ALIASES[alias_id]
    bps = float(p.get("cost_bps", 25.0))
    sell_tax = float(p.get("sell_tax_bps", 0.0))
    params = {k: v for k, v in p.items() if k in alias.defaults}
    costs = {"commission_bps": _bps(bps)}
    if sell_tax:
        costs["sell_tax_bps"] = _bps(sell_tax)
    variants = alias.neighbours({**alias.defaults, **params})[:1]
    harsher = _stressed_costs(costs)
    steps = [
        ("backtest", alias.backtest_args(variants[0], costs=costs, market=market)),
        ("backtest", alias.backtest_args(variants[0], costs=harsher, market=market)),
    ]
    for i in (0, 1):
        steps.append(("audit_lookahead", {**steps[i][1], "n_signals": 6, "seed": 0}))
    label = alias.label(lang, variants[0])
    cost_text = f"{bps:g} bps" + (
        f" + {sell_tax:g} bps " + _t(lang, "thuế bán", "sell tax") if sell_tax else ""
    )
    hypothesis = _t(
        lang,
        f"{label} vẫn có tỷ lệ Sharpe dương có ý nghĩa sau khi tính phí {cost_text} mỗi lệnh "
        "(và khi phí giao dịch tăng thêm 50%, giữ nguyên thuế bán).",
        f"{label} keeps a positive, significant Sharpe ratio after {cost_text} per trade (and "
        "when commission is 50% higher, with sell tax unchanged).",
    )
    rule = _STRAT_RULE[lang] + _t(
        lang,
        " Cả hai mức phí đều phải đạt; thuế bán không đổi.",
        " Both commission levels must pass; sell tax is unchanged.",
    )
    meta = {"test": "strategy", "alias": alias_id, "label": label, "primary": 0,
            "n_variants": 2, "audit_step": 2, "costs": costs}  # fmt: skip
    return Draft(hypothesis, rule, steps, meta, _alias_data(alias_id))


def build_draft(intent: str, params: dict[str, Any], lang: str, market: str | None) -> Draft:
    """Hypothesis, rejection rule and steps for ``intent`` with ``params``."""
    draft = _build_draft(intent, params, lang, market)
    draft.hypothesis = draft.hypothesis[:1].upper() + draft.hypothesis[1:]
    return draft


def _build_draft(intent: str, params: dict[str, Any], lang: str, market: str | None) -> Draft:
    if intent in ("trend", "momentum", "reversal"):
        alias_id = (
            params.get("alias")
            or {"trend": "sma", "momentum": "xs_mom", "reversal": "reversal"}[intent]
        )
        alias = ALIASES[alias_id]
        return _strategy_draft(
            lang,
            alias_id,
            {k: v for k, v in params.items() if k in alias.defaults},
            market,
            solo=bool(params.get("solo")),
        )
    if intent in ("compare", "portfolio") and params.get("solo") and params.get("alias"):
        alias = ALIASES[params["alias"]]
        return _strategy_draft(
            lang,
            alias.id,
            {k: v for k, v in params.items() if k in alias.defaults},
            market,
            solo=True,
        )
    if intent in ("compare", "portfolio"):
        return _compare_draft(lang, params, market)
    if intent == "seasonality":
        return _seasonality_draft(lang, params)
    if intent == "regime":
        return _regime_draft(lang, params, market)
    if intent == "autocorr":
        return _autocorr_draft(lang, params)
    if intent == "volatility":
        return _volatility_draft(lang, params, market)
    if intent == "portfolio_risk":
        return _risk_draft(lang, params, market)
    if intent == "factor":
        return _factor_draft(lang, params)
    if intent == "lookahead":
        return _lookahead_draft(lang, params, market)
    if intent == "market_rules":
        return _rules_draft(lang, params)
    if intent == "price_band":
        return _price_band_draft(lang, params, market)
    if intent == "sizing":
        return _sizing_draft(lang, params)
    if intent == "cost":
        return _cost_draft(lang, params, market)
    if intent == "advice":
        return _advice_draft(lang)
    raise ValueError(f"unknown intent {intent!r}")
