"""Vietnamese Accounting Standards (VAS) statement items and accounting-identity checks.

Statements are filed on four templates; each item here has a stable **id** (used as the
``field`` of :class:`vietquant.data.fundamentals.FundamentalRecord`) and, where verified, the
official **code** (*ma so*) of the line:

* ``DN`` - ordinary enterprises (most listed companies): Circular 200/2014/TT-BTC (fiscal years
  from 2015; replaced by Circular 99/2025/TT-BTC for fiscal years starting 2026-01-01, see
  :func:`dn_regime`), forms B01-DN (balance sheet), B02-DN (income statement), B03-DN (cash flow).
* ``TCTD`` - credit institutions (banks): the reporting regime of Decision 16/2007/QD-NHNN as
  amended by Circular 49/2014/TT-NHNN (issued 2014-12-31, effective 2015-02-15, amended once more
  2022-04-01; title and dates read, the forms were not) **[line items unverified]**.
* ``CTCK`` - securities companies: Circular 334/2016/TT-BTC (issued and effective 2016-12-27;
  it replaces annexes 02 and 04 of Circular 210/2014/TT-BTC; title and dates read, the forms
  were not) **[line items unverified]**.
* ``DNPNT`` - non-life insurers and reinsurers: Circular 232/2012/TT-BTC (issued 2012-12-28,
  effective 2014-01-01; title and dates read, the forms were not) **[line items unverified]**.

* **DN codes** were read in the official forms of Circular 200/2014/TT-BTC: income statement
  B02-DN (01, 02, 10, 11, 20-25, 30-32, 40, 50-52, 60, 70, 71; ``tt200_b02``), balance sheet B01-DN
  (100, 110, 120, 130, 140, 200, 220, 270, 300, 310, 330, 400, 440; ``tt200_b01``) and cash flow
  B03-DN (20, 30, 40, 50, 61; ``tt200_b03``).  Codes 61 and 62 of the income statement belong to
  the consolidated form B02-DN/HN, which was not read **[unverified]**.  ``code`` is metadata
  only and no computation depends on it.
* TCTD, CTCK and DNPNT items are the headline lines every such report carries; their ids are a
  stable naming convention of this module, with ``code=None``.

``flow`` items (income statement, cash flow) are per-period amounts; ``stock`` items (balance
sheet) are balances at the period end.  Amounts are exact ``Decimal`` in VND (or the unit the
caller uses consistently).

:func:`check_identities` tests the arithmetic relations between the items a statement contains
(for DN: 10 = 01 - 02, 20 = 10 - 11, 30 = 20 + 21 - 22 - 24 - 25, 40 = 31 - 32, 50 = 30 + 40,
60 = 50 - 51 - 52, 270 = 100 + 200, 440 = 300 + 400, 270 = 440, ...).  An identity is checked
only when every id it mentions is present, so partial statements are fine; the report lists what
was checked and what was skipped.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date
from decimal import Decimal

TEMPLATES = ("DN", "TCTD", "CTCK", "DNPNT")
SOURCES: dict[str, str] = {
    "tt200_b01": (
        "https://dulieuphapluat.vn/bieu-mau/bang-can-doi-ke-toan-nam-cua-doanh-nghiep-hoat-dong-"
        "lien-tuc-mau-so-b-01-dn-thong-tu-so-2002014tt-btc-1662604182-241.html"
    ),
    "tt200_b02": (
        "https://acac.vn/wp-content/uploads/mau-bao-cao-ket-qua-hoat-dong-kinh-doanh.doc.pdf"
    ),
    "tt200_b03": (
        "https://aztax.com.vn/wp-content/uploads/2024/01/Mau-so-B-03-%E2%80%93-DN.doc.pdf"
    ),
    "tt200": "https://congbao.chinhphu.vn/van-ban/thong-tu-so-200-2014-tt-btc-6697.htm",
    "tt99_2025": "https://congbao.chinhphu.vn/van-ban/thong-tu-so-99-2025-tt-btc-46529.htm",
    "tt49_2014_nhnn": "https://congbao.chinhphu.vn/van-ban/thong-tu-so-49-2014-tt-nhnn-5158.htm",
    "tt334_2016": "https://congbao.chinhphu.vn/van-ban/thong-tu-so-334-2016-tt-btc-22357.htm",
    "tt232_2012": "https://congbao.chinhphu.vn/van-ban/thong-tu-so-232-2012-tt-btc-3410.htm",
}

#: Accounting regime of the ``DN`` template by the start of the fiscal year it applies from:
#: Circular 200/2014/TT-BTC (issued 2014-12-22, effective 2015-02-05, fiscal years starting on or
#: after 2015-01-01) and Circular 99/2025/TT-BTC (issued 2025-10-27, effective 2026-01-01, fiscal
#: years starting on or after that date).  Earlier regimes (Decision 15/2006/QD-BTC) are not
#: encoded.
DN_REGIMES: tuple[tuple[date, str], ...] = (
    (date(2015, 1, 1), "200/2014/TT-BTC"),
    (date(2026, 1, 1), "99/2025/TT-BTC"),
)


def dn_regime(fiscal_year_start: date) -> str:
    """Circular whose ``DN`` forms govern a fiscal year starting on ``fiscal_year_start``.

    The ``code`` fields of the ``DN`` items are Circular 200/2014's; Circular 99/2025 renumbers
    some lines (a comparison table of the two forms was read in a secondary source, not the
    circular's annex), so codes are **[unverified]** for statements of fiscal years from
    2026.  Item ids do not depend on the regime.
    """
    found = None
    for start, name in DN_REGIMES:
        if start <= fiscal_year_start:
            found = name
    if found is None:
        raise ValueError(f"no DN accounting regime encoded before {DN_REGIMES[0][0]}")
    return found


@dataclass(frozen=True, slots=True)
class VasItem:
    """One statement line: ``kind`` is ``"stock"`` (balance sheet) or ``"flow"``."""

    id: str
    statement: str  # "BS", "IS" or "CF"
    kind: str
    name: str
    name_vi: str
    code: str | None = None


def _bs(id: str, name: str, vi: str, code: str | None = None) -> VasItem:
    return VasItem(id, "BS", "stock", name, vi, code)


def _is(id: str, name: str, vi: str, code: str | None = None) -> VasItem:
    return VasItem(id, "IS", "flow", name, vi, code)


def _cf(id: str, name: str, vi: str, code: str | None = None) -> VasItem:
    return VasItem(id, "CF", "flow", name, vi, code)


_DN = (
    _bs("BS_CASH", "Cash and cash equivalents", "Tien va cac khoan tuong duong tien", "110"),
    _bs(
        "BS_ST_INVESTMENTS", "Short-term financial investments", "Dau tu tai chinh ngan han", "120"
    ),
    _bs("BS_ST_RECEIVABLES", "Short-term receivables", "Cac khoan phai thu ngan han", "130"),
    _bs("BS_INVENTORIES", "Inventories", "Hang ton kho", "140"),
    _bs("BS_CURRENT_ASSETS", "Current assets", "Tai san ngan han", "100"),
    _bs("BS_NONCURRENT_ASSETS", "Non-current assets", "Tai san dai han", "200"),
    _bs("BS_FIXED_ASSETS", "Fixed assets", "Tai san co dinh", "220"),
    _bs("BS_TOTAL_ASSETS", "Total assets", "Tong cong tai san", "270"),
    _bs("BS_LIABILITIES", "Total liabilities", "No phai tra", "300"),
    _bs("BS_CURRENT_LIABILITIES", "Current liabilities", "No ngan han", "310"),
    _bs("BS_NONCURRENT_LIABILITIES", "Non-current liabilities", "No dai han", "330"),
    _bs("BS_EQUITY", "Owners' equity", "Von chu so huu", "400"),
    _bs("BS_TOTAL_RESOURCES", "Total liabilities and equity", "Tong cong nguon von", "440"),
    _is("IS_REVENUE", "Gross revenue from sales and services", "Doanh thu ban hang", "01"),
    _is("IS_DEDUCTIONS", "Revenue deductions", "Cac khoan giam tru doanh thu", "02"),
    _is("IS_NET_REVENUE", "Net revenue", "Doanh thu thuan", "10"),
    _is("IS_COGS", "Cost of goods sold", "Gia von hang ban", "11"),
    _is("IS_GROSS_PROFIT", "Gross profit", "Loi nhuan gop", "20"),
    _is("IS_FINANCIAL_INCOME", "Financial income", "Doanh thu hoat dong tai chinh", "21"),
    _is("IS_FINANCIAL_EXPENSE", "Financial expenses", "Chi phi tai chinh", "22"),
    _is("IS_INTEREST_EXPENSE", "Interest expense (of which)", "Chi phi lai vay", "23"),
    _is("IS_SELLING_EXPENSE", "Selling expenses", "Chi phi ban hang", "24"),
    _is(
        "IS_ADMIN_EXPENSE",
        "General and administrative expenses",
        "Chi phi quan ly doanh nghiep",
        "25",
    ),
    _is("IS_OPERATING_PROFIT", "Operating profit", "Loi nhuan thuan tu HDKD", "30"),
    _is("IS_OTHER_INCOME", "Other income", "Thu nhap khac", "31"),
    _is("IS_OTHER_EXPENSE", "Other expenses", "Chi phi khac", "32"),
    _is("IS_OTHER_PROFIT", "Other profit", "Loi nhuan khac", "40"),
    _is("IS_PROFIT_BEFORE_TAX", "Profit before tax", "Tong loi nhuan ke toan truoc thue", "50"),
    _is("IS_CURRENT_TAX", "Current corporate income tax", "Chi phi thue TNDN hien hanh", "51"),
    _is("IS_DEFERRED_TAX", "Deferred corporate income tax", "Chi phi thue TNDN hoan lai", "52"),
    _is("IS_NET_INCOME", "Profit after tax", "Loi nhuan sau thue", "60"),
    _is(
        "IS_NET_INCOME_PARENT",
        "Profit attributable to parent shareholders",
        "LNST cua co dong cong ty me",
        "61",
    ),
    _is(
        "IS_NET_INCOME_MINORITY",
        "Profit attributable to minority interests",
        "LNST cua co dong khong kiem soat",
        "62",
    ),
    _is("IS_EPS_BASIC", "Basic earnings per share", "Lai co ban tren co phieu", "70"),
    _is("IS_EPS_DILUTED", "Diluted earnings per share", "Lai suy giam tren co phieu", "71"),
    _cf(
        "CF_OPERATING",
        "Net cash flow from operating activities",
        "Luu chuyen tien thuan tu HDKD",
        "20",
    ),
    _cf(
        "CF_INVESTING",
        "Net cash flow from investing activities",
        "Luu chuyen tien thuan tu HDDT",
        "30",
    ),
    _cf(
        "CF_FINANCING",
        "Net cash flow from financing activities",
        "Luu chuyen tien thuan tu HDTC",
        "40",
    ),
    _cf("CF_NET_CHANGE", "Net change in cash", "Luu chuyen tien thuan trong ky", "50"),
    _cf("CF_FX_EFFECT", "Effect of exchange-rate changes", "Anh huong cua thay doi ty gia", "61"),
)

_TCTD = (
    _bs("BS_TOTAL_ASSETS", "Total assets", "Tong tai san"),
    _bs("BS_CASH", "Cash, gold and precious metals", "Tien mat, vang bac, da quy"),
    _bs("BS_CUSTOMER_LOANS", "Loans to customers", "Cho vay khach hang"),
    _bs("BS_LOAN_LOSS_RESERVE", "Provision for loan losses", "Du phong rui ro cho vay"),
    _bs("BS_INVESTMENT_SECURITIES", "Investment securities", "Chung khoan dau tu"),
    _bs("BS_LIABILITIES", "Total liabilities", "Tong no phai tra"),
    _bs("BS_CUSTOMER_DEPOSITS", "Deposits from customers", "Tien gui cua khach hang"),
    _bs("BS_EQUITY", "Owners' equity", "Von chu so huu"),
    _bs("BS_TOTAL_RESOURCES", "Total liabilities and equity", "Tong no phai tra va von chu so huu"),
    _is(
        "IS_INTEREST_INCOME",
        "Interest and similar income",
        "Thu nhap lai va cac khoan thu nhap tuong tu",
    ),
    _is(
        "IS_INTEREST_EXPENSE",
        "Interest and similar expenses",
        "Chi phi lai va cac chi phi tuong tu",
    ),
    _is("IS_NET_INTEREST_INCOME", "Net interest income", "Thu nhap lai thuan"),
    _is("IS_TOTAL_OPERATING_INCOME", "Total operating income", "Tong thu nhap hoat dong"),
    _is("IS_OPERATING_EXPENSE", "Operating expenses", "Chi phi hoat dong"),
    _is(
        "IS_PROVISION_EXPENSE", "Credit-loss provision expense", "Chi phi du phong rui ro tin dung"
    ),
    _is("IS_PROFIT_BEFORE_TAX", "Profit before tax", "Tong loi nhuan truoc thue"),
    _is("IS_INCOME_TAX", "Corporate income tax", "Chi phi thue TNDN"),
    _is("IS_NET_INCOME", "Profit after tax", "Loi nhuan sau thue"),
    _is(
        "IS_NET_INCOME_PARENT",
        "Profit attributable to parent shareholders",
        "LNST cua co dong cong ty me",
    ),
    _is("IS_EPS_BASIC", "Basic earnings per share", "Lai co ban tren co phieu"),
)

_CTCK = (
    _bs("BS_TOTAL_ASSETS", "Total assets", "Tong cong tai san"),
    _bs("BS_LIABILITIES", "Total liabilities", "No phai tra"),
    _bs("BS_EQUITY", "Owners' equity", "Von chu so huu"),
    _bs("BS_TOTAL_RESOURCES", "Total liabilities and equity", "Tong cong nguon von"),
    _is("IS_OPERATING_REVENUE", "Operating revenue", "Doanh thu hoat dong"),
    _is("IS_OPERATING_EXPENSE", "Operating expenses", "Chi phi hoat dong"),
    _is("IS_PROFIT_BEFORE_TAX", "Profit before tax", "Tong loi nhuan ke toan truoc thue"),
    _is("IS_INCOME_TAX", "Corporate income tax", "Chi phi thue TNDN"),
    _is("IS_NET_INCOME", "Profit after tax", "Loi nhuan sau thue"),
    _is(
        "IS_NET_INCOME_PARENT",
        "Profit attributable to parent shareholders",
        "LNST cua co dong cong ty me",
    ),
    _is("IS_EPS_BASIC", "Basic earnings per share", "Lai co ban tren co phieu"),
)

_DNPNT = (
    _bs("BS_TOTAL_ASSETS", "Total assets", "Tong cong tai san"),
    _bs("BS_LIABILITIES", "Total liabilities", "No phai tra"),
    _bs("BS_EQUITY", "Owners' equity", "Von chu so huu"),
    _bs("BS_TOTAL_RESOURCES", "Total liabilities and equity", "Tong cong nguon von"),
    _is("IS_NET_REVENUE", "Net insurance revenue", "Doanh thu phi bao hiem thuan"),
    _is("IS_PROFIT_BEFORE_TAX", "Profit before tax", "Tong loi nhuan ke toan truoc thue"),
    _is("IS_INCOME_TAX", "Corporate income tax", "Chi phi thue TNDN"),
    _is("IS_NET_INCOME", "Profit after tax", "Loi nhuan sau thue"),
    _is(
        "IS_NET_INCOME_PARENT",
        "Profit attributable to parent shareholders",
        "LNST cua co dong cong ty me",
    ),
    _is("IS_EPS_BASIC", "Basic earnings per share", "Lai co ban tren co phieu"),
)

_ITEMS: dict[str, tuple[VasItem, ...]] = {"DN": _DN, "TCTD": _TCTD, "CTCK": _CTCK, "DNPNT": _DNPNT}


def _template(template: str) -> str:
    if template not in _ITEMS:
        raise ValueError(f"template must be one of {TEMPLATES}")
    return template


def items(template: str = "DN") -> tuple[VasItem, ...]:
    """Every item of ``template`` in statement order."""
    return _ITEMS[_template(template)]


def item(template: str, item_id: str) -> VasItem:
    """The item with ``item_id`` on ``template`` (``KeyError`` if absent)."""
    for it in items(template):
        if it.id == item_id:
            return it
    raise KeyError(f"{template} has no item {item_id!r}")


def by_code(template: str, code: str) -> VasItem:
    """The item with official ``code`` (only items with a verified code are indexed)."""
    for it in items(template):
        if it.code == code:
            return it
    raise KeyError(f"{template} has no item with code {code!r}")


def is_flow(template: str, item_id: str) -> bool:
    """Whether ``item_id`` is a per-period amount (income/cash flow) rather than a balance."""
    return item(template, item_id).kind == "flow"


# --- identities ----------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Identity:
    """``lhs == sum(sign * item)`` over ``terms``."""

    name: str
    lhs: str
    terms: tuple[tuple[str, int], ...]


def _ident(name: str, lhs: str, *terms: str) -> Identity:
    return Identity(name, lhs, tuple((t[1:], -1) if t.startswith("-") else (t, 1) for t in terms))


_COMMON_BS = (
    _ident("balance sheet balances", "BS_TOTAL_ASSETS", "BS_TOTAL_RESOURCES"),
    _ident("resources = liabilities + equity", "BS_TOTAL_RESOURCES", "BS_LIABILITIES", "BS_EQUITY"),
    _ident("assets = liabilities + equity", "BS_TOTAL_ASSETS", "BS_LIABILITIES", "BS_EQUITY"),
)

_IDENTITIES: dict[str, tuple[Identity, ...]] = {
    "DN": (
        *_COMMON_BS,
        _ident(
            "assets = current + non-current",
            "BS_TOTAL_ASSETS",
            "BS_CURRENT_ASSETS",
            "BS_NONCURRENT_ASSETS",
        ),
        _ident(
            "liabilities = current + non-current",
            "BS_LIABILITIES",
            "BS_CURRENT_LIABILITIES",
            "BS_NONCURRENT_LIABILITIES",
        ),
        _ident(
            "net revenue = revenue - deductions", "IS_NET_REVENUE", "IS_REVENUE", "-IS_DEDUCTIONS"
        ),
        _ident(
            "gross profit = net revenue - COGS", "IS_GROSS_PROFIT", "IS_NET_REVENUE", "-IS_COGS"
        ),
        _ident(
            "operating profit = gross + financial income - financial expense - selling - G&A",
            "IS_OPERATING_PROFIT",
            "IS_GROSS_PROFIT",
            "IS_FINANCIAL_INCOME",
            "-IS_FINANCIAL_EXPENSE",
            "-IS_SELLING_EXPENSE",
            "-IS_ADMIN_EXPENSE",
        ),
        _ident(
            "other profit = other income - other expense",
            "IS_OTHER_PROFIT",
            "IS_OTHER_INCOME",
            "-IS_OTHER_EXPENSE",
        ),
        _ident(
            "PBT = operating profit + other profit",
            "IS_PROFIT_BEFORE_TAX",
            "IS_OPERATING_PROFIT",
            "IS_OTHER_PROFIT",
        ),
        _ident(
            "PAT = PBT - current tax - deferred tax",
            "IS_NET_INCOME",
            "IS_PROFIT_BEFORE_TAX",
            "-IS_CURRENT_TAX",
            "-IS_DEFERRED_TAX",
        ),
        _ident(
            "PAT = parent + minority",
            "IS_NET_INCOME",
            "IS_NET_INCOME_PARENT",
            "IS_NET_INCOME_MINORITY",
        ),
        _ident(
            "net cash change = CFO + CFI + CFF",
            "CF_NET_CHANGE",
            "CF_OPERATING",
            "CF_INVESTING",
            "CF_FINANCING",
        ),
    ),
    "TCTD": (
        *_COMMON_BS,
        _ident(
            "NII = interest income - interest expense",
            "IS_NET_INTEREST_INCOME",
            "IS_INTEREST_INCOME",
            "-IS_INTEREST_EXPENSE",
        ),
        _ident(
            "PBT = operating income - operating expense - provisions",
            "IS_PROFIT_BEFORE_TAX",
            "IS_TOTAL_OPERATING_INCOME",
            "-IS_OPERATING_EXPENSE",
            "-IS_PROVISION_EXPENSE",
        ),
        _ident("PAT = PBT - tax", "IS_NET_INCOME", "IS_PROFIT_BEFORE_TAX", "-IS_INCOME_TAX"),
    ),
    "CTCK": (
        *_COMMON_BS,
        _ident(
            "PBT = operating revenue - operating expense",
            "IS_PROFIT_BEFORE_TAX",
            "IS_OPERATING_REVENUE",
            "-IS_OPERATING_EXPENSE",
        ),
        _ident("PAT = PBT - tax", "IS_NET_INCOME", "IS_PROFIT_BEFORE_TAX", "-IS_INCOME_TAX"),
    ),
    "DNPNT": (
        *_COMMON_BS,
        _ident("PAT = PBT - tax", "IS_NET_INCOME", "IS_PROFIT_BEFORE_TAX", "-IS_INCOME_TAX"),
    ),
}
# The CTCK/TCTD/DNPNT relations above are simplified aggregates of the headline lines; the
# real forms carry many more lines between them, so they hold only when the supplied operating
# lines are the form's own subtotals **[unverified]**.


def identities(template: str = "DN") -> tuple[Identity, ...]:
    return _IDENTITIES[_template(template)]


@dataclass(frozen=True, slots=True)
class IdentityViolation:
    name: str
    expected: Decimal
    actual: Decimal

    @property
    def difference(self) -> Decimal:
        return self.actual - self.expected


@dataclass(frozen=True, slots=True)
class IdentityReport:
    checked: tuple[str, ...]
    skipped: tuple[str, ...]
    violations: tuple[IdentityViolation, ...]

    @property
    def ok(self) -> bool:
        return not self.violations


def check_identities(
    statement: Mapping[str, Decimal],
    template: str = "DN",
    *,
    tolerance: Decimal | int | str = 0,
) -> IdentityReport:
    """Check the accounting identities of ``template`` on ``statement`` (item id -> amount).

    An identity whose items are not all present is skipped.  ``tolerance`` is the absolute
    difference allowed (statements round each line, so a few VND/units of slack is normal).
    Unknown ids raise ``KeyError`` so a typo is not silently skipped.
    """
    known = {it.id for it in items(template)}
    for key, value in statement.items():
        if key not in known:
            raise KeyError(f"{template} has no item {key!r}")
        if not isinstance(value, Decimal) or not value.is_finite():
            raise ValueError(f"{key} must be a finite Decimal")
    tol = Decimal(str(tolerance))
    if tol < 0:
        raise ValueError("tolerance must be nonnegative")
    checked: list[str] = []
    skipped: list[str] = []
    bad: list[IdentityViolation] = []
    for rule in identities(template):
        needed = [rule.lhs, *(t for t, _ in rule.terms)]
        if any(n not in statement for n in needed):
            skipped.append(rule.name)
            continue
        checked.append(rule.name)
        expected = sum((sign * statement[t] for t, sign in rule.terms), Decimal(0))
        actual = statement[rule.lhs]
        if abs(actual - expected) > tol:
            bad.append(IdentityViolation(rule.name, expected, actual))
    return IdentityReport(tuple(checked), tuple(skipped), tuple(bad))


__all__ = [
    "DN_REGIMES",
    "SOURCES",
    "TEMPLATES",
    "Identity",
    "IdentityReport",
    "IdentityViolation",
    "VasItem",
    "by_code",
    "check_identities",
    "dn_regime",
    "identities",
    "is_flow",
    "item",
    "items",
]
