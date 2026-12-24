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

from vietquant.ask.numbers import MIN_SAMPLE, Numbers
from vietquant.ask.venue import market_named, topics

__all__ = [
    "ALIASES",
    "DEFAULT_DAYS",
    "INTENTS",
    "MAX_DAYS",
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

DEFAULT_DAYS = 756
MAX_DAYS = 3000
DEFAULT_COSTS: dict[str, Any] = {"commission_bps": 10}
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
        """The name with its windows; a portfolio shows the settings that are not the defaults."""
        name = self.vi if lang == "vi" else self.en
        if "{" in name:
            return name.format_map({**self.defaults, **params})
        if self.scale:
            shown = [str(v) for k, v in params.items() if k in self.scale]
            if params.get("fast") == 1:  # an average of one bar is the price
                shown[0] = _t(lang, "giá", "price")
            return f"{name} {'/'.join(shown)}" if shown else name
        stated = []
        for key, value in params.items():
            if value == self.defaults.get(key):
                continue
            if key == "target_vol":
                pct = f"{value * 100:.4g}%"
                stated.append(_t(lang, f"mức {pct.replace('.', ',')}", f"{pct} target"))
            elif key in ("window", "lookback"):
                stated.append(_t(lang, f"cửa sổ {value} phiên", f"{value}-day window"))
        return f"{name} ({', '.join(stated)})" if stated else name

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
            r"\bs?ma\d{1,3}\b|\bma ?\d{1,3} ?/ ?\d{1,3}\b|\bsma\b|simple moving|moving average|"
            r"trung binh dong|duong trung binh|golden cross|death cross|crossover|cat nhau|giao cat",
            {"fast": 20, "slow": 50},
            ("fast", "slow"),
            "trend",
        ),
        _alias(
            "ema",
            "EMA crossover",
            "giao cắt EMA",
            r"\bema(?:\d{1,3})?\b|exponential",
            {"fast": 12, "slow": 26},
            ("fast", "slow"),
            "trend",
            _LEVERED,
        ),
        _alias(
            "breakout",
            "{lookback}-day momentum breakout",
            "phá vỡ động lượng {lookback} ngày",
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
            r"equal[- ]weight|1/n|ty trong bang|chia deu|buy and hold|buy-and-hold|giu nguyen|"
            r"mua va (?:nam )?giu",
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
            r"vol(atility)?[- ]?target|target\w* \d+(?:\.\d+)? ?% (?:annual )?vol|"
            r"muc tieu bien dong|bien dong muc tieu|dat muc bien dong",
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
        r"\b(volatility|bien dong|vol)[- ](regime|state|che do)|che do bien dong|regime[- ](filter|switch)|(momentum|dong luong)( co)? (crash|sup do)|crash risk|rui ro sup do|(high|low|cao|thap)[- ](vol\w*|bien dong)\b.{0,30}(regime|days|ngay|periods|giai doan|better|tot)",
        8,
    ),
    (
        "regime",
        r"\b(trend|momentum|xu huong|dong luong)\b.{0,40}\b(high[- ]vol\w*|low[- ]vol\w*|vol(atility)? is (high|low|rising)|calm|bien dong (\d+ (ngay|phien) )?(cao|thap)|stress|crisis|regime)",
        8,
    ),
    (
        "seasonality",
        r"seasonal|mua vu|day[- ]of[- ]the[- ]week|day of week|weekday|ngay trong tuan|theo thu\b|thang trong nam|monday|tuesday|wednesday|thursday|friday|\bthu (hai|ba|tu|nam|sau)\b|\bjan\b|thang (1|mot|gieng)\b|(?<!from )(?<!to )(?<!since )(?<!until )\b(january|february|april|june|july|august|september|october|november|december)\b|\b(march|may) (effect|returns?|seasonality)\b|\breturns? (in|of|during) (march|may)\b|\bthang (1[0-2]|[2-9])\b(?! ?/| nam (19|20)).{0,30}\b(cao|thap|tang|giam|tot|xau|kem|am|loi suat)\b|loi suat (trong |cua )?thang \d|\bthu may\b|turn[- ]of[- ]the[- ]month|chuyen thang|dau thang|cuoi thang|\b(first|last)( \w+){0,2} (day|session)s? of (the |each |every |a )?month\b|\b(phien|ngay) (giao dich )?(dau|cuoi)( tien| cung)? (cua )?(moi )?thang\b|\breturns?\b.{0,25}\bby (calendar )?month\b|\bloi suat\b.{0,25}\btheo thang\b|sell in may|month of (the )?year|calendar (effect|anomal)|hieu ung (thang|ngay|lich)|\bthang nao\b|\bwhich month|\b(best|worst|strongest|weakest) month|quarter[- ]end|cuoi quy|thang 12|santa",
        8,
    ),
    (
        "price_band",
        r"limit[- ]?(up|down|hits?)|hit(s|ting)? (the )?(limit|ceiling|floor)|\b(kich|cham|ve|dong cua) (tran|san)\b|gia (tran|san)\b|\btang tran\b|\bgiam san\b|price[- ]band.{0,40}(contin|after|behav|next|follow)|(contin|after|next|behav).{0,40}(price[- ]band|limit)|bien do (gia )?.{0,30}(sau|tiep tuc|hanh vi)",
        9,
    ),
    (
        "market_rules",
        r"\b(tick size|lot size|settlement|trading hours?|price (limit|band)s?|price band|fees?|tax|margin|odd lots?|circuit breaker|ceiling|floor price|multiplier|contract size|order types?|(max(imum)?|largest) order( size)?|buoc gia|lo giao dich|thanh toan|gio giao dich|bien do|phi giao dich|thue|ky quy|loai lenh|he so nhan|khoi luong toi da|mo cua|dong cua|phien (ato|atc)|t\+? ?[0-9])\b",
        2,
    ),
    (
        "market_rules",
        r"\bwhat (is|are|was|were)\b|\bwhat\b.{0,30}\b(does|do|did)\b|\bhow (big|many|much|wide|long)\b|\bbao nhieu\b|\bmay gio\b|\bnhung loai\b|\bloai lenh nao\b|\bla gi\b|\bquy dinh\b|\brules?\b|\bluat\b|\bap dung\b|\bkhi nao\b|\bwhen\b",
        3,
    ),
    (
        "factor",
        r"\bfactors?\b|yeu to|\balpha\b|rank ?ic|information coefficient|\b(volume|khoi luong|foreign flow|dong tien|khoi ngoai)\b.{0,30}\b(predicts?|du bao|du doan)\b|\$(close|open|high|low|volume)|\b(mean|ref|std|sum|corr|csrank)\(",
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
        r"vol(atility)?[- ]?target|target\w* \d+(\.\d+)? ?% (annual )?vol|muc tieu bien dong|bien dong muc tieu|low[- ]vol(atility)? (anomaly|premium|stocks?|portfolio)|bien dong thap|drawdown (control|limit)|kiem soat sut giam|giam sut giam|dieu chinh theo bien dong",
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
    (  # losers that beat winners are a reversal, whatever the question calls momentum
        "reversal",
        r"\blosers?\b.{0,40}\b(outperform|beat|better|win|rebound|bounce|recover)|\b(fell|fallen|dropped|declined)\b.{0,30}\b(rebound|bounce|recover)|\b(da giam|giam manh|thua)\b.{0,40}\b(thang|hoi|phuc hoi|tot hon|cao hon|bat lai)\b",
        7,
    ),
    (
        "trend",
        r"\b[es]ma(\d{1,3})?\b|\bma\d{1,3}\b|\bma ?\d{1,3} ?/ ?\d{1,3}\b|moving average|crossover|golden cross|death cross|trend|breakout|donchian|channel|trung binh dong|duong trung binh|xu huong|cat nhau|giao cat|pha vo|tsmom",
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
    unused: tuple[str, ...] = ()  # numbers of the question that no part of the plan took
    sample: str = ""  # its wording for the length of the data


def _scores(folded: str) -> dict[str, int]:
    out: dict[str, int] = {}
    for intent, rx, weight in _COMPILED:
        if rx.search(folded):
            out[intent] = out.get(intent, 0) + weight
    return out


Hit = tuple[int, int, str]  # start, end and alias id of a mention


def _alias_hits(folded: str) -> list[Hit]:
    """Every mention of a strategy, in order (``ema`` also hides ``sma``-like generics)."""
    hits = sorted(
        (m.start(), m.end(), alias.id)
        for alias in ALIASES.values()
        for m in re.finditer(alias.pattern, folded)
    )
    ids = {i for _, _, i in hits}
    hidden = set()
    # specific beats generic: an EMA/breakout/tsmom mention is not also an SMA crossover
    named = re.search(r"\bs?ma\d|\bsma\b|simple moving", folded)
    if ids & {"ema", "breakout", "tsmom"} and not named:
        hidden.add("sma")
    if "trend_multi" in ids and not named and "crossover" not in folded:
        hidden.add("sma")
    if ids & {"xs_mom_long", "tsmom", "breakout"}:
        hidden.add("xs_mom")
    if "hrp" in ids:
        hidden.add("risk_parity")
    return [h for h in hits if h[2] not in hidden]


_REBALANCE = re.compile(r"rebalanc|tai co cau|tai can bang|can bang lai")
_VERSUS = re.compile(
    r"\b(?:vs|versus|beats?|beating|outperforms?|than|against|so voi|hon|thang duoc|danh bai)\b"
)
_JOIN = re.compile(r"\b(?:and|or|with|to|va|hay|hoac|voi)\b")
_WHICH = re.compile(r"\b(?:compare|which|better|so sanh|cai nao|tot hon)\b")
_MA = ("sma", "ema")


def _alias_params(alias_id: str, numbers: Numbers, lo: int = 0, hi: int | None = None) -> dict[str, Any]:  # fmt: skip
    """The parameters the question states for a strategy between two positions of its text."""
    alias = ALIASES[alias_id]
    here = numbers.text[lo:hi]
    if alias_id in _MA:
        pair = numbers.pair(lo, hi)
        if pair:
            return {"fast": pair[0], "slow": pair[1]}
        if re.search(r"(?:golden|death) cross", here):
            return {"fast": 50, "slow": 200}
        slow = numbers.window(lo, hi) or numbers.after(
            r"\b[es]?ma|average|trung binh(?: dong)?", lo, hi
        )
        return {"fast": 1, "slow": slow} if slow and slow > 1 else {}  # the price and its average
    if alias.family == "momentum":
        months = re.search(
            r"(?<![\w.,/-])(\d{1,2})[- ]1\b(?! ?(?:day|week|month|ngay|tuan|thang))", here
        )
        if months and 2 <= int(months[1]) <= 24:
            return {"lookback": 21 * int(months[1]), "skip": 21}
    out: dict[str, Any] = {}
    name = next((k for k in ("lookback", "window") if k in alias.defaults), None)
    if name:
        bars = numbers.window(lo, hi) or numbers.after(alias.pattern, lo, hi)
        if bars is None and alias_id == "reversal":
            bars = (
                21
                if re.search(r"\bmonth|thang", here) and not re.search(r"\bweek|tuan", here)
                else 5
            )
        if bars is not None:
            out[name] = bars
            if "skip" in alias.defaults:  # skipping a month leaves nothing of a short window
                out["skip"] = alias.defaults["skip"] if bars > 42 else 0
    if alias_id == "vol_target":
        target = numbers.percent()
        if target:
            out["target_vol"] = target
    return out


Side = tuple[str, dict[str, Any]]


def _sides(folded: str, hits: list[Hit]) -> tuple[Side, Side, Numbers] | None:
    """The two strategies a comparison names, each with the parameters stated on its side."""

    def split(lo: int, hi: int, join: str = "") -> tuple[Side, Side, Numbers] | None:
        numbers = Numbers(folded)
        numbers.costs()
        left = [h[2] for h in hits if h[1] <= lo]
        right = [h[2] for h in hits if h[0] >= hi]
        # "a 20-day breakout or a 55-day one": one name, a window on each side
        if not left and any(x.end <= lo and not x.use for x in numbers.lengths):
            left = right[:1]
        if not right and any(x.start >= hi and not x.use for x in numbers.lengths):
            right = left[:1]
        if not left or not right:
            return None
        # "trend following with SMA 20/50" is about the crossover
        first = next((i for i in left if i != "trend_multi"), left[0])
        second = next((i for i in right if i != "trend_multi"), right[0])
        a = _alias_params(first, numbers, 0, lo)
        b = _alias_params(second, numbers, hi)
        if first == second:
            if _REBALANCE.search(folded) or not a or not b or a == b:
                return None
            if join and not _WHICH.search(folded):
                return None
            # "MA50 and MA200" is one crossover, "MA50 or MA200" a choice
            if join not in ("", "or", "hay", "hoac") and 1 in (a.get("fast"), b.get("fast")):
                return None
        return (first, a), (second, b), numbers

    for m in _VERSUS.finditer(folded):
        if found := split(m.start(), m.end()):
            return found
    for m in _JOIN.finditer(folded):
        if found := split(m.start(), m.end(), m[0]):
            return found
    other = next((h for h in hits if h[2] != hits[0][2]), None)
    return split(other[0], other[0], ",") if other else None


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


@dataclass(frozen=True)
class FactorPreset:
    """A factor whose expression has one window ``{n}``: the default one, and the two others that
    are tried beside it."""

    expression: str
    window: int
    others: tuple[int, int]
    en: str
    vi: str
    pattern: str

    def candidates(self, window: int | None = None) -> list[str]:
        if window is None or window == self.window:
            windows = (self.window, *self.others)
        else:
            windows = (window, max(2, (window + 1) // 2), 2 * window)
        return [self.expression.replace("{n}", str(n)) for n in dict.fromkeys(windows)]

    def label(self, lang: str, window: int | None = None) -> str:
        name = self.vi if lang == "vi" else self.en
        if "{n}" in name:
            return name.replace("{n}", str(window or self.window))
        if window is None or window == self.window:
            return name
        return f"{name} {window} phiên" if lang == "vi" else f"{window}-day {name}"


_FACTOR_PRESETS = {
    "momentum": FactorPreset(
        "$close/Ref($close,{n})-1", 126, (63, 252), "momentum", "động lượng", r"momentum|dong luong"
    ),
    "reversal": FactorPreset(
        "-1*($close/Ref($close,{n})-1)", 5, (3, 10),
        "short-term reversal", "đảo chiều ngắn hạn", r"revers|dao chieu",
    ),
    "low_vol": FactorPreset(
        "-1*Std($close/Ref($close,1)-1,{n})", 60, (20, 120),
        "low volatility", "biến động thấp", r"low[- ]vol|bien dong thap",
    ),
    "flow": FactorPreset(
        "Sum(Sign($close-Ref($close,1))*$volume,{n})/Sum($volume,{n})", 10, (5, 20),
        "signed-volume flow (foreign-flow style)", "dòng tiền theo khối lượng (kiểu khối ngoại)",
        r"flow|foreign|khoi ngoai|dong tien|ngoai",
    ),
    "volume": FactorPreset(
        "$volume/Mean($volume,{n})-1", 20, (10, 60),
        "volume surge", "khối lượng đột biến", r"volume|khoi luong",
    ),
    "ma_gap": FactorPreset(
        "$close/Mean($close,{n})-1", 20, (10, 50),
        "distance from the {n}-day average", "khoảng cách tới MA{n}", r"gap|distance|khoang cach",
    ),
}  # fmt: skip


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


_WEEKDAYS = {
    "monday": 0, "thu hai": 0, "tuesday": 1, "thu ba": 1, "wednesday": 2, "thu tu": 2,
    "thursday": 3, "thu nam": 3, "friday": 4, "thu sau": 4,
}  # fmt: skip
_MONTHS = {
    "january": 1, "jan": 1, "february": 2, "feb": 2, "march": 3, "april": 4, "june": 6, "july": 7,
    "august": 8, "aug": 8, "september": 9, "sept": 9, "october": 10, "oct": 10, "november": 11,
    "nov": 11, "december": 12, "dec": 12, "santa": 12, "thang gieng": 1, "thang mot": 1,
}  # fmt: skip
# "may" is a verb and "tháng năm" loses its accent: only the forms that can be the fifth month
_MAY = r"\b(?:in|of|during|than|is|does|do) may\b|\bmay (?:effect|returns?|seasonality)\b"
_TURN_OF_MONTH = re.compile(
    r"turn[- ]of[- ]the[- ]month|dau thang|cuoi thang|chuyen thang|"
    r"\b(?:first|last)(?: \w+){0,2} (?:day|session)s? of (?:the |each |every |a )?month\b|"
    r"\b(?:phien|ngay) (?:giao dich )?(?:dau|cuoi)(?: tien| cung)? (?:cua )?(?:moi )?thang\b"
)
_BUCKET = re.compile(
    rf"\b(?P<name>{'|'.join([*_WEEKDAYS, *_MONTHS])})s?\b|(?P<may>{_MAY})|"
    r"\bthang (?P<month>1[0-2]|0?[1-9])\b(?! ?/| nam (?:19|20))"
)
_LOWER = re.compile(
    r"\b(?:lower|lowest|falls?|falling|fell|drops?|declin\w*|weak(?:er|est)?|worse|worst|"
    r"negative|down|underperform\w*|loss(?:es)?|lose|giam|thap (?:hon|nhat)|kem|xau|am|"
    r"te (?:hon|nhat))\b"
)
_HIGHER = re.compile(
    r"\b(?:higher|highest|rises?|rising|rose|gains?|strong(?:er|est)?|better|best|positive|up|"
    r"outperform\w*|tang|cao (?:hon|nhat)|tot|(?<!giam )manh)\b"
)


# a factor question that expects the losers: "predict lower returns", "a negative IC"
_INVERSE = re.compile(
    r"\b(?:lower|negative|worse|weaker)(?: \w+){0,3} (?:returns?|ic)\b|\binvers\w*|"
    r"\bloi suat(?: \w+){0,3} (?:thap|am|kem|xau)\b|\bic(?: \w+){0,2} am\b|\bnguoc chieu\b"
)
_APART = re.compile(rf"{_VERSUS.pattern}|\b(?:differs?|different|from|khac|voi)\b")
_BAND_EVENT = re.compile(
    r"limit[- ]?(?:up|down|hits?)|\b(?:tang tran|giam san)\b|"
    r"hit(?:s|ting)? (?:the )?(?:limit|ceiling|floor)"
)


def _reverses(folded: str, side: str) -> bool:
    """Whether a price-band question expects the move to turn back rather than go on."""
    rest = _BAND_EVENT.sub(" ", folded)
    if re.search(r"\brevers\w*|\bdao chieu\b|\bpull(?:s|ed)? ?back\b|\bchinh lai\b", rest):
        return True
    if re.search(r"\bcontinu\w*|\bkeeps?\b|\btiep (?:tuc|dien)\b|\bfollow[- ]through\b", rest):
        return False
    if side == "down" and re.search(r"\b(?:re)?bound\w*|\bbounc\w*|\brecover\w*|\bhoi (?:phuc|lai)\b|\bphuc hoi\b|\bbat (?:lai|tang)\b", rest):  # fmt: skip
        return True
    return _side(rest) == ("lower" if side == "up" else "higher")


def _side(folded: str) -> str | None:
    """``lower`` or ``higher`` when the wording asks for one direction only."""
    lower, higher = _LOWER.search(folded), _HIGHER.search(folded)
    if bool(lower) == bool(higher):
        return None
    return "lower" if lower else "higher"


def _parse_seasonality(folded: str) -> tuple[dict[str, Any], list[tuple[int, int]]]:
    """The calendar test a question asks for, and where it names a weekday or month left out."""
    side = _side(folded)
    lower = {"side": "lower"} if side == "lower" else {}  # higher is what a named test asks
    spans = [m.span() for m in _BUCKET.finditer(folded)]
    if re.search(r"sell in may|half[- ]year|nua nam", folded):
        return {"effect": "half_year", "value": None, "named": True}, []
    if _TURN_OF_MONTH.search(folded):
        return {"effect": "turn_of_month", "value": None, "named": True, **lower}, spans
    if re.search(r"quarter[- ]end|cuoi quy", folded):
        return {"effect": "quarter_end", "value": None, "named": True, **lower}, spans
    named = []
    for m in _BUCKET.finditer(folded):
        if m["name"] in _WEEKDAYS:
            named.append(("day_of_week", _WEEKDAYS[m["name"]], m.start(), m.end()))
        else:
            month = 5 if m["may"] else int(m["month"]) if m["month"] else _MONTHS[m["name"]]
            named.append(("month", month, m.start(), m.end()))
    if named:
        effect, value, _, end = named[0]
        # with no direction in the question the test is two-sided; "the January effect" is by
        # definition a higher return
        one_sided = side is not None or (effect, value) == ("month", 1)
        out = {"effect": effect, "value": value, "named": one_sided, **lower}
        left = [span for (kind, v, *_), span in zip(named, spans, strict=True) if (kind, v) != (effect, value)]  # fmt: skip
        for (kind, other, start, _), span in zip(named, spans, strict=True):
            if kind != effect or other == value:
                continue
            between = folded[end:start]
            which = re.search(r"\b(?:or|hay|hoac)\b", between) and _WHICH.search(folded)
            if which or _APART.search(between):
                out["against"] = other
                left.remove(span)
                if which:  # "better on Monday or on Friday": either answer is one
                    out["named"] = False
                    out.pop("side", None)
                break
        return out, left
    either = {"named": False} | ({"side": side} if side else {})
    if re.search(r"day[- ]of[- ]the[- ]week|day of week|weekday|theo thu|ngay trong tuan|thu may", folded):  # fmt: skip
        return {"effect": "day_of_week", "value": None, **either}, []
    return {"effect": "month", "value": None, **either}, []


def _joined(spans: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Sorted spans of a text, with those that overlap or are one character apart made one."""
    out: list[tuple[int, int]] = []
    for start, end in sorted(spans):
        if out and start <= out[-1][1] + 1:
            out[-1] = (out[-1][0], max(end, out[-1][1]))
        else:
            out.append((start, end))
    return out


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
    numbers = Numbers(folded)
    params: dict[str, Any] = {}
    idle: list[tuple[int, int]] = []  # words that name something this test has no part for

    if intent in _STRATEGY_INTENTS:
        intent, params, numbers = _parse_strategy(intent, folded, numbers)
        if params.get("sell_tax_bps"):
            data.setdefault("market", "vn.hose")
    elif intent == "seasonality":
        params, idle = _parse_seasonality(folded)
        strategies = [(a, b) for a, b, name in _alias_hits(folded) if name != "ew"]
        idle += strategies
        data.setdefault("days", 1260)
        # "the 12 months", "the first 3 days": the calendar, not a sample
        numbers.lengths = [
            x for x in numbers.lengths
            if strategies
            or (x.bars >= MIN_SAMPLE and not re.match(r"12[ -]?(?:months?|thang)\b", folded[x.start:]))
        ]  # fmt: skip
    elif intent == "regime":
        params.update(_parse_regime(folded, numbers))
    elif intent == "autocorr":
        clustering = re.search(r"cluster|tap trung|cum|volatility|bien dong|abs|square", folded)
        lag = re.search(r"\b(?:lag|do tre)(?: of| la| =)? ?(\d{1,2})\b", folded)
        params.update({"transform": "abs" if clustering else "level"})
        params["lag"] = max(1, int(lag[1])) if lag else 1
    elif intent == "volatility":
        if re.search(r"low[- ]vol|bien dong thap", folded):
            params["mode"] = "low_vol"
        elif re.search(r"drawdown|sut giam", folded):
            params["mode"] = "drawdown"
        else:
            params["mode"] = "target"
        params.update(_alias_params(VOLATILITY_ALIAS[params["mode"]], numbers))
    elif intent == "portfolio_risk":
        data.setdefault("days", 756)
    elif intent == "factor":
        expr = _expression(question)
        if expr:
            params["expressions"] = [expr]
        else:
            keys = [k for k, v in _FACTOR_PRESETS.items() if re.search(v.pattern, folded)]
            if "flow" in keys:
                keys = ["flow"]
            params["presets"] = keys[:1] or ["momentum"]
        ahead = next((x for x in numbers.lengths if x.use == "next"), None)
        if ahead and ahead.bars <= MAX_FACTOR_HORIZON:
            params["horizon"], ahead.use = ahead.bars, "window"
        window = None if expr else numbers.window()
        if window and window > 1:
            params["window"] = window
        if _INVERSE.search(folded):
            params["negative"] = True
        data.setdefault("symbols_n", 10)
    elif intent == "market_rules":
        data.pop("market", None)
        named = market_named(folded)
        params["market"], params["assumed"] = named or "vn.hose", named is None
        params["topics"] = topics(folded)
        on = numbers.date(day_first=lang == "vi")
        if on:
            params["on"] = on.isoformat()
        numbers.lengths, numbers.rates = [], []  # "T+2", "a 7% band": what is asked about
    elif intent == "price_band":
        params["side"] = (
            "down"
            if re.search(r"limit[- ]?down|floor|giam san|\bsan\b|cham san|kich san", folded)
            else "up"
        )
        if _reverses(folded, params["side"]):
            params["reversal"] = True
        params["horizon"] = numbers.horizon(MAX_BAND_HORIZON) or (
            5 if re.search(r"week|tuan|trend|xu huong", numbers.text) else 1
        )
        data.setdefault("market", "vn.hose")
    unused: tuple[str, ...] = ()
    sample = ""
    if intent != "advice":
        raw = unicodedata.normalize("NFC", " ".join(question.split()))
        words = raw if len(raw) == len(folded) else folded
        length = numbers.sample()
        if length:
            data["days"], sample = length.bars, words[length.start : length.end]
        if intent not in ("seasonality", "market_rules"):  # "... in May": the test takes every day
            idle = [m.span() for m in _BUCKET.finditer(folded)]
        unused = tuple(words[start:end] for start, end in _joined(numbers.unused() + idle))
    return Parsed(intent, params, data, lang, best, unused, sample)


VOLATILITY_ALIAS = {"target": "vol_target", "drawdown": "vol_target", "low_vol": "inv_vol"}
REGIME_WINDOW = 20  # bars of trailing volatility that split calm from volatile days
MAX_FACTOR_HORIZON = 60
MAX_BAND_HORIZON = 20
_STRATEGY_INTENTS = (
    "trend", "momentum", "reversal", "compare", "portfolio", "cost", "lookahead",
)  # fmt: skip
_EVERY = {
    "weekly": 5, "hang tuan": 5, "monthly": 21, "hang thang": 21,
    "quarterly": 63, "hang quy": 63, "annual": 252, "hang nam": 252,
}  # fmt: skip


def _compare_metric(folded: str) -> str:
    if re.search(r"drawdown|sut giam", folded):
        return "max_drawdown"
    if re.search(r"\bvol(atility)?\b|bien dong", _plain_text(folded)):
        return "volatility"
    return "sharpe"


def _parse_strategy(
    intent: str, folded: str, numbers: Numbers
) -> tuple[str, dict[str, Any], Numbers]:
    """Which strategy, or pair of them, the question is about, with what it states of each."""
    hits = _alias_hits(folded)
    distinct = list(dict.fromkeys(i for _, _, i in hits))
    # an "equal weight" mention is a baseline, never the thing being tested
    tested = [i for i in distinct if i != "ew"]
    params: dict[str, Any] = {}
    sides = None if intent == "lookahead" else _sides(folded, hits)
    if sides:
        (first, a), (second, b), numbers = sides
    fee, tax = numbers.costs()
    costs: dict[str, Any] = {} if fee is None else {"cost_bps": fee}
    if tax is not None or re.search(r"sell tax|thue ban", folded):
        costs["sell_tax_bps"] = 10.0 if tax is None else tax
    if sides:
        portfolios = {ALIASES[i].family for i in (first, second)} == {"portfolio"}
        if portfolios and first == "ew":
            (first, a), (second, b) = (second, b), (first, a)
        params = {"treat": first, "base": second, "metric": _compare_metric(folded)}
        params.update({k: v for k, v in (("treat_params", a), ("base_params", b)) if v})
        return "portfolio" if portfolios else "compare", {**params, **costs}, numbers
    if intent == "portfolio":
        alias = tested[0] if tested else "risk_parity"
        params["metric"] = _compare_metric(folded)
        if _REBALANCE.search(folded):
            alias = tested[0] if tested else "inv_vol"
            found = sorted(
                [(m.start(), days) for word, days in _EVERY.items()
                 for m in re.finditer(word, folded)]
                + [(x.start, x.bars) for x in numbers.lengths if x.use == "" and x.bars <= 252]
            )  # fmt: skip
            params.update({"treat": alias, "base": alias, "rebalance": True})
            if len(found) >= 2:
                params["treat_every"], params["base_every"] = found[0][1], found[1][1]
                for item in numbers.lengths:
                    if item.start in (found[0][0], found[1][0]):
                        item.use = "window"
        else:
            params.update({"treat": alias, "base": "ew"})
            stated = _alias_params(alias, numbers)
            if stated:
                params["treat_params"] = stated
        return intent, {**params, **costs}, numbers
    family = [i for i in tested if ALIASES[i].family == intent]
    default = {"momentum": "xs_mom", "reversal": "reversal"}.get(intent, "sma")
    alias = next(iter(family or tested), default)
    if intent == "reversal":
        alias = "reversal"
    params = _alias_params(alias, numbers)
    if alias == "trend_multi" and not re.search(r"multi|nhieu", folded):
        # one stated lookback is time-series momentum over it, not the usual mix of three
        single = _alias_params("tsmom", numbers)
        if single:
            alias, params = "tsmom", single
    params["alias"] = alias
    if fee is not None and intent in ("trend", "momentum", "reversal"):
        intent = "cost"  # a stated fee is tested at that fee, and at one 50% higher
    if intent == "cost":
        params.update({"cost_bps": 25.0, **costs})
    return intent, params, numbers


def _parse_regime(folded: str, numbers: Numbers) -> dict[str, Any]:
    """What is compared between calm and volatile days, and which side should be better."""
    for item in numbers.lengths:  # "60-day volatility" measures the regime, not the strategy
        if re.match(r"[ -](?:\w+ )?vol|^ bien dong", folded[item.end :]) or re.search(
            r"(?:volatility|bien dong)(?: \w+)? $", folded[: item.start]
        ):
            item.use = "window" if item.bars == REGIME_WINDOW else "volatility"
    out: dict[str, Any] = {"subject": "market"}
    if re.search(r"trend|xu huong|sma|ema", folded):
        named = [i for _, _, i in _alias_hits(folded) if ALIASES[i].family == "trend"]
        alias = next((i for i in named if i != "trend_multi"), "sma")
        out = {"subject": "trend", "alias": alias, **_alias_params(alias, numbers)}
    elif re.search(r"momentum|dong luong", folded):
        out = {"subject": "momentum", "alias": "xs_mom", **_alias_params("xs_mom", numbers)}
    out["better"] = "low"
    if out["subject"] != "momentum" and re.search(
        r"high[- ]vol|bien dong (cao|manh)|stress|crisis|khung hoang", folded
    ):
        out["better"] = "high"
    return out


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
    data = _alias_data(alias_id, params)
    return Draft(hypothesis, rule, steps, meta, data)


def _alias_data(alias_id: str, params: dict[str, Any]) -> dict[str, Any]:
    """The simulated symbols a strategy needs, and at least four of its longest windows of bars."""
    alias = ALIASES[alias_id]
    if alias.family in ("momentum", "reversal") or alias_id in ("tsmom", "trend_multi"):
        syms = XS_SYMBOLS[:5] if alias_id in ("tsmom", "trend_multi") else XS_SYMBOLS
        data: dict[str, Any] = {"symbols": syms if alias.family != "reversal" else BASE_SYMBOLS}
    elif alias.family == "portfolio":
        data = {"symbols": XS_SYMBOLS[:6]}
    else:
        data = {}
    p = {**alias.defaults, **params}
    longest = max((p.get(k, 0) for k in ("slow", "lookback", "window")), default=0)
    days = 4 * max([longest, *p.get("lookbacks", ())])
    if days > DEFAULT_DAYS:
        data["days"] = min(days, MAX_DAYS)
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
    t_costs, b_costs = p.get("treat_costs"), p.get("base_costs")
    if fees := _fees(p):
        t_costs = b_costs = fees
    steps = [
        ("backtest", base.backtest_args(b_params, costs=b_costs, market=p.get("base_market", market))),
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
    data = _alias_data(p["treat"], t_params)
    other = _alias_data(p["base"], b_params)
    if "ew" not in (p["treat"], p["base"]) or p["treat"] in ("tsmom", "trend_multi"):
        data = {**other, **data}
    if "days" in data or "days" in other:
        data["days"] = max(data.get("days", 0), other.get("days", 0))
    return Draft(hypothesis, rule, steps, meta, data)


_MONTH_EN = ("January", "February", "March", "April", "May", "June", "July", "August",
             "September", "October", "November", "December")  # fmt: skip
_DOW_VI = ("thứ Hai", "thứ Ba", "thứ Tư", "thứ Năm", "thứ Sáu")
_DOW_EN = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday")


def bucket_name(lang: str, effect: str, value: int) -> str:
    """The weekday or month a seasonality bucket stands for, in the reader's language."""
    if effect == "month":
        return _t(lang, f"tháng {value}", _MONTH_EN[value - 1])
    return _t(lang, _DOW_VI[value], _DOW_EN[value])


def _seasonality_draft(lang: str, p: dict[str, Any]) -> Draft:
    effect, value = p["effect"], p.get("value")
    named = p.get("named", value is not None)
    side, against = p.get("side"), p.get("against")
    lower = side == "lower"
    if effect in ("month", "day_of_week") and value is not None:
        what = bucket_name(lang, effect, value)
    elif effect == "month":
        what = _t(lang, "một tháng nào đó trong năm", "some calendar month")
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
    versus = "" if against is None else bucket_name(lang, effect, against)
    on = {"day_of_week": "on", "turn_of_month": "at"}.get(effect, "in")
    way = _t(lang, "thấp hơn" if lower else "cao hơn", "lower" if lower else "higher")
    if named:
        hypothesis = _t(
            lang,
            f"Lợi suất trung bình mỗi phiên trong {what} {way} {versus or 'các phiên còn lại'}.",
            f"Mean daily return {on} {what} is {way} than "
            f"{f'{on} {versus}' if versus else 'on all other days'}.",
        )
        rule = _t(
            lang,
            "Bác bỏ trừ khi p-value một phía của kiểm định Welch (lợi suất trong nhóm so với "
            f"{versus or 'phần còn lại'}) nhỏ hơn 0,05. Dưới 10 quan sát trong nhóm là chưa đủ "
            "bằng chứng.",
            "Reject unless the one-sided Welch p-value (returns inside the bucket versus "
            f"{versus or 'all other days'}) is below 0.05. Fewer than 10 observations in the "
            "bucket is inconclusive.",
        )
    elif value is not None:
        hypothesis = _t(
            lang,
            f"Lợi suất trung bình mỗi phiên trong {what} khác {versus or 'các phiên còn lại'}.",
            f"Mean daily return {on} {what} differs from "
            f"{f'that {on} {versus}' if versus else 'all other days'}.",
        )
        rule = _t(
            lang,
            "Bác bỏ trừ khi p-value hai phía của kiểm định Welch (lợi suất trong nhóm so với "
            f"{versus or 'phần còn lại'}) nhỏ hơn 0,05. Dưới 10 quan sát trong nhóm là chưa đủ "
            "bằng chứng.",
            "Reject unless the two-sided Welch p-value (returns inside the bucket versus "
            f"{versus or 'all other days'}) is below 0.05. Fewer than 10 observations in the "
            "bucket is inconclusive.",
        )
    elif side:
        hypothesis = _t(
            lang,
            f"Có ít nhất một nhóm ({what}) có lợi suất trung bình {way} phần còn lại.",
            f"At least one bucket ({what}) has a {way} mean return than all other days.",
        )
        rule = _t(
            lang,
            f"Bác bỏ trừ khi p-value một phía của nhóm {'thấp' if lower else 'cao'} nhất, nhân với "
            "số nhóm (hiệu chỉnh Bonferroni), nhỏ hơn 0,05. Dưới 10 quan sát trong một nhóm là "
            "chưa đủ bằng chứng.",
            f"Reject unless the one-sided p-value of the {'lowest' if lower else 'highest'} bucket, "
            "multiplied by the number of buckets (Bonferroni), is below 0.05. Fewer than 10 "
            "observations in a bucket is inconclusive.",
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
    args = {"dataset": "$data", "effect": effect, "value": value, "named": bool(named)}
    if side:
        args["side"] = side
    if against is not None:
        args["against"] = against
    return Draft(
        hypothesis,
        rule,
        [("stat_seasonality", args)],
        {"test": "seasonality", "what": what, "effect": effect}
        | ({"versus": versus} if versus else {}),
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
        data = _alias_data(alias_id, params)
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
    reversal = bool(p.get("reversal"))
    higher = (side == "up") != reversal
    mk = market or "vn.hose"
    dir_word = _t(
        lang, "trần" if side == "up" else "sàn", "limit-up" if side == "up" else "limit-down"
    )
    hypothesis = _t(
        lang,
        f"Sau khi một mã kịch {dir_word} ({mk}), lợi suất {horizon} phiên kế tiếp "
        f"{'cao hơn' if higher else 'thấp hơn'} của các mã khác cùng ngày "
        f"({'đảo chiều' if reversal else 'xu hướng tiếp diễn'}).",
        f"After a stock closes {dir_word} ({mk}), its next {horizon}-day return is "
        f"{'higher' if higher else 'lower'} than that of the other names on the same day "
        f"({'reversal' if reversal else 'continuation'}).",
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
    args = {"dataset": "$data", "market": mk, "side": side, "horizon": horizon}
    steps = [("stat_limit_hits", args | ({"reversal": True} if reversal else {}))]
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
    negative = bool(p.get("negative"))
    exprs = list(p.get("expressions") or [])
    asked = {expr: expr for expr in exprs}  # the factors the question names, with their labels
    for key in p.get("presets", []):
        preset = _FACTOR_PRESETS[key]
        first, *others = preset.candidates(p.get("window"))
        asked[first] = preset.label(lang, p.get("window"))
        exprs.extend([first, *others])
    if negative:
        exprs = [f"-1*({expr})" for expr in exprs]
        asked = {f"-1*({expr})": label for expr, label in asked.items()}
    label = ", ".join(asked.values())
    horizon = int(p.get("horizon", 5))
    n = len(set(exprs))
    hypothesis = _t(
        lang,
        f"Yếu tố “{label}” có hệ số tương quan hạng (rank IC) {'âm' if negative else 'dương'} với "
        f"lợi suất {horizon} phiên kế tiếp, vẫn có ý nghĩa sau khi đếm mọi ứng viên đã thử.",
        f"The factor “{label}” has a {'negative' if negative else 'positive'} rank IC with the "
        f"next {horizon}-day return that stays significant after counting every candidate tried.",
    )
    tested = _t(lang, "yếu tố", "the factor")
    if len(asked) > 1:
        tested = _t(lang, "yếu tố tốt nhất trong số đó", "the best of these factors")
    counted = _t(
        lang,
        f", sau khi đếm cả {n} ứng viên đã thử,",
        f", after counting all {n} candidates tried,",
    )
    rule = _t(
        lang,
        f"Bác bỏ nếu xác suất Sharpe giảm phát của {tested}{counted if n > 1 else ''} dưới 0,95 "
        f"hoặc IC trung bình không {'âm' if negative else 'dương'}.",
        f"Reject if the deflated Sharpe probability of {tested}{counted if n > 1 else ''} is below "
        f"0.95 or its mean IC is not {'negative' if negative else 'positive'}.",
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
        {"test": "factor", "label": label, "asked": asked}
        | ({"negative": True} if negative else {}),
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
        {"test": "lookahead", "label": label, "alias": alias.id},
        _alias_data(alias.id, params),
    )


def _rules_draft(lang: str, p: dict[str, Any]) -> Draft:
    market = p.get("market", "vn.hose")
    hypothesis = _t(lang, f"Câu hỏi về quy định của {market}; không có giả thuyết để kiểm định.",
                    f"A question about the rules of {market}; there is no hypothesis to test.")  # fmt: skip
    rule = _t(lang, "Không kiểm định: câu trả lời lấy nguyên từ hồ sơ quy định của thị trường.",
              "No test: the answer is read from the venue's rulebook as it is.")  # fmt: skip
    args = {"market": market, **({"on": p["on"]} if p.get("on") else {})}
    meta = {"test": "rules", **args, "topics": list(p.get("topics", ()))}
    if p.get("assumed"):
        meta["assumed"] = True  # the question named no venue
    return Draft(hypothesis, rule, [("markets", args)], meta, {})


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
    q: dict[str, Any]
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
    stated = {k: v for k, v in p.items() if k in ALIASES[q["treat"]].defaults}
    q["treat_params"] = {**q.get("treat_params", {}), **stated}
    return _compare_draft(lang, q, market)


def _fees(p: dict[str, Any]) -> dict[str, Any] | None:
    """The costs of a plan whose question states a fee or a tax; ``None`` for the default ones."""
    return _stated_costs(p) if "cost_bps" in p or "sell_tax_bps" in p else None


def _stated_costs(p: dict[str, Any]) -> dict[str, Any]:
    costs = {**DEFAULT_COSTS}
    if "cost_bps" in p:
        costs["commission_bps"] = _bps(float(p["cost_bps"]))
    if p.get("sell_tax_bps"):
        costs["sell_tax_bps"] = _bps(float(p["sell_tax_bps"]))
    return costs


def _stressed_costs(costs: dict[str, Any]) -> dict[str, Any]:
    return {**costs, "commission_bps": _bps(float(costs.get("commission_bps", 0)) * 1.5)}


def _cost_draft(lang: str, p: dict[str, Any], market: str | None) -> Draft:
    alias_id = p.get("alias", "sma")
    alias = ALIASES[alias_id]
    bps = float(p.get("cost_bps", 25.0))
    sell_tax = float(p.get("sell_tax_bps", 0.0))
    params = {k: v for k, v in p.items() if k in alias.defaults}
    costs = _stated_costs({**p, "cost_bps": bps})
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
    return Draft(hypothesis, rule, steps, meta, _alias_data(alias_id, params))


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
            costs=_fees(params),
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
