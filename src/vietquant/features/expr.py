"""A Qlib-compatible expression engine: a safe string DSL for per-bar features and labels.

``compile_expr("Mean($close, 5) / Mean($close, 20) - 1")`` parses the text with a small
tokenizer and recursive-descent parser (no ``eval``) into an AST of fixed operators, and
``.evaluate(data)`` returns a long :class:`~vietquant.tables.Table` ``symbol, ts, value``.  The
syntax and the operator semantics follow Qlib's ``qlib.data.ops`` (see
:mod:`vietquant.features.expr_kernels` for the exact rolling rules: ``min_periods=1`` windows,
NaN / ``+-inf`` skipped, ``ddof=1``; ``Slope`` / ``Rsquare`` / ``Resi`` regress the finite values
on their positions in the window, so a missing bar keeps its position, as Qlib's ``rolling.pyx``).

Fields: ``$open $high $low $close $volume $vwap`` (and ``$factor`` when you list it in
``fields``).  ``$vwap`` and ``$factor`` are not on :class:`~vietquant.core.domain.Bar`: supply them
as ``{symbol: {ts_ns: value}}`` or, for ``$vwap`` only, ``vwap="typical"`` (the
``(high + low + close) / 3`` stand-in :func:`~vietquant.features.alpha158.alpha158` also uses).

Operators
---------
* arithmetic ``+ - * / **``, unary ``-``, comparisons ``> >= < <= == !=`` (``1.0`` / ``0.0``; a
  comparison with NaN is false), logic ``& | ~`` (also ``and or not``) which bind looser than
  comparisons, so ``$a > 1 & $b > 2`` works; ``Add Sub Mul Div Power Neg Gt Ge Lt Le Eq Ne And Or
  Not`` are the same operators in Qlib's functional spelling;
* element-wise ``Abs Sign Log Greater Less If(cond, a, b) Mask(x, cond)`` (``Mask`` is NaN where
  ``cond`` is false; Qlib's instrument-regex ``Mask`` is not supported);
* time-series ``Ref(x, k) Delta(x, n)`` and rolling ``Sum Mean Var Std Skew Kurt Max Min Med Mad
  Count Rank IdxMax IdxMin Slope Rsquare Resi WMA EMA(x, n)``, ``Quantile(x, n, q)``,
  ``Corr(x, y, n)``, ``Cov(x, y, n)``; a window of ``0`` is the expanding window;
* cross-sectional (per timestamp, across symbols): ``CSRank(x[, "group"])`` percentile in
  ``(0, 1]``, ``CSRankDesc(x[, "group"])`` rank with 1 = largest, ``CSZScore(x[, "group"])``,
  ``CSDemean(x[, "group"])`` and ``CSNeutralize(x, "group")`` (group demean).  ``group`` names a
  ``{symbol: label}`` mapping passed as ``groups={"sector": {...}}``.

Causality
---------
Every feature at ``ts`` uses bars at or before ``ts`` (cross-sectional operators use the other
symbols' values at the *same* ``ts``).  A negative ``Ref`` offset looks into the future, so it is
rejected by :func:`compile_expr` and allowed only by :func:`compile_label`.

Differences from Qlib, by design
--------------------------------
* ``Ref(x, 0)`` is ``x`` (Qlib returns the first value of the loaded window, which depends on
  where the data starts); ``Delta(x, 0)`` is rejected for the same reason.
* ``WMA`` is the linearly weighted mean with weights ``1..n`` over the finite window values
  (newest heaviest, weights sum to one).  Qlib's current source returns ``np.nanmean(w * x)``,
  which divides by the window length a second time; that is not reproduced.
* ``EMA`` follows pandas ``ewm(span=n, adjust=True)`` over the whole history; ``Rank`` /
  ``Resi`` are NaN when the current value is missing.
* ``IdxMax`` / ``IdxMin`` count positions in the raw window (missing values keep their slot).
* Each symbol's own bar sequence is its series (Qlib uses a shared calendar with NaN gaps).

Two evaluators share one AST and give the same numbers: a stdlib one (always available) and a
NumPy one (``engine="numpy"``, extra ``vietquant[fast]``) that agrees with it to ``1e-12``.
``engine="auto"`` (default) uses NumPy when importable.
"""

from __future__ import annotations

import difflib
import hashlib
import math
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from vietquant.core.domain import from_ns, to_ns
from vietquant.features import expr_kernels as K
from vietquant.plugins import PluginError, Registry
from vietquant.tables import Table

__all__ = [
    "DEFAULT_FIELDS",
    "EvalContext",
    "Expr",
    "ExprError",
    "Node",
    "Panel",
    "build_node",
    "compile_expr",
    "compile_label",
    "custom_op",
    "evaluate_many",
    "field_node",
    "list_ops",
    "register_op",
    "resolve_engine",
    "unregister_op",
]

SEMANTICS_VERSION = "vq-expr-1"
DEFAULT_FIELDS: tuple[str, ...] = ("open", "high", "low", "close", "volume", "vwap")
_BAR_FIELDS = ("open", "high", "low", "close", "volume")
_NAN = math.nan


class ExprError(ValueError):
    """An expression is syntactically or semantically invalid."""


# ======================================================================= operator registry
@dataclass(frozen=True, slots=True)
class OpSpec:
    """Signature letters: ``x`` expression, ``N`` window (int >= 0), ``k`` int offset,
    ``n`` number >= 0, ``q`` float in [0, 1], ``s`` string; a ``?`` suffix marks an optional one."""

    name: str
    sig: tuple[str, ...]
    kind: str  # elem, ref, delta, roll, pair, cs, custom_elem, custom_roll
    min_window: int = 0
    fn: Callable[..., float] | None = None
    window: int | None = 0
    version: str = ""


def _spec(names: Iterable[str], sig: tuple[str, ...], kind: str, **kw: Any) -> dict[str, OpSpec]:
    return {n: OpSpec(n, sig, kind, **kw) for n in names}


_BUILTIN: dict[str, OpSpec] = {
    **_spec(("Neg", "Abs", "Sign", "Log", "Not"), ("x",), "elem"),
    **_spec(
        (
            "Add",
            "Sub",
            "Mul",
            "Div",
            "Power",
            "Greater",
            "Less",
            "Gt",
            "Ge",
            "Lt",
            "Le",
            "Eq",
            "Ne",
            "And",
            "Or",
            "Mask",
        ),
        ("x", "x"),
        "elem",
    ),  # fmt: skip
    **_spec(("If",), ("x", "x", "x"), "elem"),
    **_spec(("Ref",), ("x", "k"), "ref"),
    **_spec(("Delta",), ("x", "N"), "delta", min_window=1),
    **_spec(
        (
            "Sum",
            "Mean",
            "Var",
            "Std",
            "Max",
            "Min",
            "Med",
            "Mad",
            "Count",
            "Rank",
            "IdxMax",
            "IdxMin",
            "Slope",
            "Rsquare",
            "Resi",
            "WMA",
        ),
        ("x", "N"),
        "roll",
    ),  # fmt: skip
    **_spec(("Skew",), ("x", "N"), "roll", min_window=3),
    **_spec(("Kurt",), ("x", "N"), "roll", min_window=4),
    **_spec(("EMA",), ("x", "n"), "roll"),
    **_spec(("Quantile",), ("x", "N", "q"), "roll"),
    **_spec(("Corr", "Cov"), ("x", "x", "N"), "pair"),
    **_spec(("CSRank", "CSRankDesc", "CSZScore", "CSDemean"), ("x", "s?"), "cs"),
    **_spec(("CSNeutralize",), ("x", "s"), "cs"),
}
_OPERATOR_NAMES = {
    "+": "Add", "-": "Sub", "*": "Mul", "/": "Div", "**": "Power", ">": "Gt", ">=": "Ge",
    "<": "Lt", "<=": "Le", "==": "Eq", "!=": "Ne", "&": "And", "|": "Or",
}  # fmt: skip
_CS_OPS = frozenset(n for n, s in _BUILTIN.items() if s.kind == "cs")
_LEAVES = ("field", "const", "str")
_OP_NAME = r"[A-Za-z_]\w*"


def _is_custom_op(value: object) -> bool:
    return (
        isinstance(value, OpSpec)
        and value.kind in ("custom_elem", "custom_roll")
        and callable(value.fn)
    )


operators: Registry[OpSpec] = Registry(
    "expression operator",
    "vietquant.expr_operators",
    _is_custom_op,
    "the result of vietquant.features.expr.custom_op(N, fn, window=0, arity=1, version=''): "
    "fn(*values) -> float per bar when window=0, fn(window_values) -> float when rolling",
    lambda: _BUILTIN,
    usage='N(...) inside any expression given to compile_expr / compile_label, e.g. "N($close)"',
    name_pattern=_OP_NAME,
)


def _spec_of(name: str) -> OpSpec | None:
    try:
        return operators.get(name)
    except PluginError as exc:
        if operators.is_disabled(name) or name in operators.known():
            raise ExprError(str(exc)) from None
        return None


def _custom_version(op: str) -> str | None:
    if op in _BUILTIN or op in _LEAVES:
        return None
    try:
        return operators.get(op).version
    except PluginError:
        return None


def list_ops() -> tuple[str, ...]:
    """Names of every operator (built in, registered and installed), sorted.  Operators that
    are switched off are left out."""
    return tuple(operators.names())


def custom_op(
    name: str,
    fn: Callable[..., float],
    window: int | None = 0,
    *,
    arity: int = 1,
    version: str = "",
) -> OpSpec:
    """Describe a custom operator: the object :func:`register_op` stores and the one an
    installed ``vietquant.expr_operators`` entry point must resolve to.

    ``window=0`` (default): element-wise, ``Name(e1, ..., e<arity>)`` calls ``fn(*values)`` per
    bar.  ``window=k > 0``: a rolling operator with the fixed window ``k``, ``Name(x)``, that
    calls ``fn(values)`` with the finite values of the window (a list, oldest first).
    ``window=None``: rolling with the window as the last literal argument, ``Name(x, n)``.
    ``fn`` must return a float (NaN for undefined); ``version`` becomes part of the expression
    hash so that changing the implementation invalidates cached values.  Custom operators run
    in Python under both engines.
    """
    if not isinstance(name, str) or not re.fullmatch(_OP_NAME, name):
        raise ExprError(f"operator name {name!r} must be an identifier")
    if not callable(fn):
        raise ExprError("fn must be callable")
    if window is not None and (isinstance(window, bool) or not isinstance(window, int)):
        raise ExprError("window must be an int >= 0 or None")
    if window is not None and window < 0:
        raise ExprError("window must be >= 0")
    if isinstance(arity, bool) or not isinstance(arity, int) or arity < 1:
        raise ExprError("arity must be a positive int")
    if (window is None or window > 0) and arity != 1:
        raise ExprError("rolling custom operators take one expression")
    if window == 0:
        sig, kind = ("x",) * arity, "custom_elem"
    else:
        sig, kind = (("x", "N") if window is None else ("x",)), "custom_roll"
    return OpSpec(name, sig, kind, fn=fn, window=window, version=version)


def register_op(
    name: str,
    fn: Callable[..., float],
    window: int | None = 0,
    *,
    arity: int = 1,
    version: str = "",
) -> None:
    """Register a custom operator callable from expressions for this process.

    The arguments are those of :func:`custom_op`.  The name must not be taken by a built-in,
    a registered or an installed operator.
    """
    if not isinstance(name, str) or not re.fullmatch(_OP_NAME, name):
        raise ExprError(f"operator name {name!r} must be an identifier")
    if name in operators.known():
        raise ExprError(f"operator {name!r} already exists; unregister_op() a custom one first")
    operators.register(name, custom_op(name, fn, window, arity=arity, version=version))


def unregister_op(name: str) -> None:
    """Remove a custom operator (built-ins cannot be removed)."""
    try:
        operators.unregister(name)
    except PluginError:
        raise ExprError(f"{name!r} is not a registered custom operator") from None


# ======================================================================= AST
def _fmt_num(v: float) -> str:
    if v == int(v) and abs(v) < 1e15:
        return str(int(v))
    return repr(float(v))


class Node:
    """One AST node.  ``op`` is ``field`` / ``const`` / ``str`` or an operator name; ``args``
    are child nodes, ``params`` the literal parameters (windows, offsets, quantiles, groups)."""

    __slots__ = ("args", "key", "lookahead", "lookback", "op", "params")

    def __init__(
        self,
        op: str,
        args: tuple[Node, ...] = (),
        params: tuple[Any, ...] = (),
        lookback: float = 0,
        lookahead: int = 0,
    ) -> None:
        self.op = op
        self.args = args
        self.params = params
        self.lookback = lookback
        self.lookahead = lookahead
        if op == "field":
            self.key = f"${params[0]}"
        elif op == "const":
            self.key = _fmt_num(params[0])
        elif op == "str":
            self.key = '"' + str(params[0]).replace('"', '\\"') + '"'
        else:
            shown = [a.key for a in args] + [
                '"' + p + '"' if isinstance(p, str) else _fmt_num(p) for p in params
            ]
            self.key = f"{op}({','.join(shown)})"

    def __repr__(self) -> str:
        return f"Node({self.key})"

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Node) and self.key == other.key

    def __hash__(self) -> int:
        return hash(self.key)

    def walk(self) -> Iterable[Node]:
        yield self
        for a in self.args:
            yield from a.walk()

    @property
    def is_const(self) -> bool:
        return self.op == "const"


def field_node(name: str) -> Node:
    return Node("field", params=(name,))


def _const_node(value: float) -> Node:
    return Node("const", params=(float(value),))


def _bounds(spec: OpSpec, args: tuple[Node, ...], params: tuple[Any, ...]) -> tuple[float, int]:
    back = max((a.lookback for a in args), default=0)
    ahead = max((a.lookahead for a in args), default=0)
    kind = spec.kind
    if kind == "ref":
        k = params[0]
        if k >= 0:
            return back + k, max(0, ahead - k)
        return back, ahead - k
    if kind == "delta":
        return back + params[0], ahead
    if kind == "roll" and spec.name == "EMA":
        return math.inf, ahead
    if kind in ("roll", "pair"):
        n = params[0]
        return (math.inf if n == 0 else back + n - 1), ahead
    if kind == "custom_roll":
        n = spec.window if spec.window is not None else params[0]
        return (math.inf if n == 0 else back + n - 1), ahead
    return back, ahead


def _whole(value: float, what: str, where: str) -> int:
    if not math.isfinite(value) or value != int(value):
        raise ExprError(f"{where}: {what} must be an integer literal, got {_fmt_num(value)}")
    return int(value)


def _check_param(spec: OpSpec, letter: str, node: Node, allow_future: bool) -> Any:
    where = spec.name
    if letter == "s":
        if node.op != "str":
            raise ExprError(f'{where}: expected a quoted string such as "sector", got {node.key}')
        return node.params[0]
    if node.op != "const":
        raise ExprError(f"{where}: expected a numeric literal, got {node.key}")
    v = node.params[0]
    if letter == "N":
        n = _whole(v, "the window", where)
        if n < 0:
            raise ExprError(f"{where}: the window must be >= 0 (0 is the expanding window)")
        floor = spec.min_window
        if n != 0 and n < floor:
            raise ExprError(f"{where}: the window must be 0 or >= {floor}, got {n}")
        if n == 0 and spec.kind == "delta":
            raise ExprError("Delta: the window must be >= 1; Delta(x, 0) has no causal meaning")
        return n
    if letter == "k":
        k = _whole(v, "the offset", where)
        if k < 0 and not allow_future:
            raise ExprError(
                f"{where}: offset {k} reads {-k} bar(s) of the future; "
                "negative offsets are only allowed in labels (use compile_label)"
            )
        return k
    if letter == "n":
        if not math.isfinite(v) or v < 0:
            raise ExprError(f"{where}: the window must be a number >= 0, got {_fmt_num(v)}")
        return float(v) if v != int(v) else int(v)
    if letter == "q":
        if not 0.0 <= v <= 1.0:
            raise ExprError(f"{where}: the quantile must be in [0, 1], got {_fmt_num(v)}")
        return float(v)
    raise AssertionError(letter)  # pragma: no cover


def _build(name: str, items: Sequence[Node], allow_future: bool) -> Node:
    """Validate ``items`` (mixed expression / literal nodes in signature order) and make a Node."""
    spec = _spec_of(name)
    if spec is None:
        hint = difflib.get_close_matches(name, list_ops(), n=2)
        more = f"; did you mean {' or '.join(hint)}?" if hint else ""
        raise ExprError(f"unknown operator {name!r}{more}")
    required = sum(1 for s in spec.sig if not s.endswith("?"))
    if not required <= len(items) <= len(spec.sig):
        shown = ", ".join(spec.sig)
        raise ExprError(f"{name} takes ({shown}); got {len(items)} argument(s)")
    args: list[Node] = []
    params: list[Any] = []
    for letter, node in zip(spec.sig, items, strict=False):
        letter = letter.rstrip("?")
        if letter == "x":
            if node.op == "str":
                raise ExprError(f"{name}: a string literal is not an expression")
            args.append(node)
        else:
            params.append(_check_param(spec, letter, node, allow_future))
    if spec.kind == "elem" and args and all(a.is_const for a in args):
        return _const_node(_fold(name, [a.params[0] for a in args]))
    back, ahead = _bounds(spec, tuple(args), tuple(params))
    return Node(name, tuple(args), tuple(params), back, ahead)


def _fold(name: str, vals: list[float]) -> float:
    if name == "If":
        return K.if_(*vals)
    if len(vals) == 1:
        return K.SCALAR1[name](vals[0])
    return K.SCALAR2[name](vals[0], vals[1])


def build_node(
    op: str, args: Sequence[Node] = (), params: Sequence[Any] = (), *, allow_future: bool = False
) -> Node:
    """Make a validated :class:`Node` programmatically (``args`` expressions, ``params`` literals).

    ``build_node("Mean", [field], [5])`` is ``Mean($field, 5)``.  Used by the mining mutators.
    """
    spec = _spec_of(op)
    if spec is None:
        raise ExprError(f"unknown operator {op!r}")
    items: list[Node] = []
    xs, ps = list(args), list(params)
    for letter in spec.sig:
        if letter.rstrip("?") == "x":
            if not xs:
                raise ExprError(f"{op}: missing expression argument")
            items.append(xs.pop(0))
        elif ps:
            p = ps.pop(0)
            items.append(Node("str", params=(p,)) if isinstance(p, str) else _const_node(p))
    if xs or ps:
        raise ExprError(f"{op}: too many arguments")
    return _build(op, items, allow_future)


# ======================================================================= tokenizer / parser
_TOKEN = re.compile(
    r"""\s*(?:
    (?P<num>(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)
  | (?P<field>\$[A-Za-z_]\w*)
  | (?P<name>[A-Za-z_]\w*)
  | (?P<str>'[^']*'|"[^"]*")
  | (?P<op>\*\*|>=|<=|==|!=|[-+*/<>&|~(),])
    )""",
    re.VERBOSE,
)
_CMP = {">", ">=", "<", "<=", "==", "!="}


def _tokens(text: str) -> list[tuple[str, str, int]]:
    out: list[tuple[str, str, int]] = []
    pos = 0
    n = len(text)
    while pos < n:
        if text[pos:].strip() == "":
            break
        m = _TOKEN.match(text, pos)
        if m is None:
            bad = text[pos:].lstrip()[0]
            col = n - len(text[pos:].lstrip()) + 1
            raise ExprError(f"unexpected character {bad!r} at column {col} of {text!r}")
        kind = m.lastgroup or ""
        out.append((kind, m.group(kind), m.start(kind)))
        pos = m.end()
    out.append(("end", "", n))
    return out


class _Parser:
    def __init__(self, text: str, fields: Sequence[str], allow_future: bool) -> None:
        self.text = text
        self.fields = tuple(fields)
        self.allow_future = allow_future
        self.toks = _tokens(text)
        self.i = 0

    # ---- helpers
    def peek(self) -> tuple[str, str, int]:
        return self.toks[self.i]

    def take(self) -> tuple[str, str, int]:
        tok = self.toks[self.i]
        self.i += 1
        return tok

    def fail(self, message: str, pos: int) -> ExprError:
        return ExprError(f"{message} (column {pos + 1} of {self.text!r})")

    def at_op(self, *ops: str) -> bool:
        kind, value, _ = self.peek()
        return (kind == "op" and value in ops) or (kind == "name" and value in ops)

    def expect(self, op: str) -> None:
        kind, value, pos = self.take()
        if kind != "op" or value != op:
            shown = "end of expression" if kind == "end" else repr(value)
            raise self.fail(f"expected {op!r}, found {shown}", pos)

    def binary(self, name: str, a: Node, b: Node, pos: int) -> Node:
        try:
            return _build(name, [a, b], self.allow_future)
        except ExprError as exc:
            raise self.fail(str(exc), pos) from None

    # ---- grammar
    def parse(self) -> Node:
        node = self.or_()
        kind, value, pos = self.peek()
        if kind != "end":
            raise self.fail(f"unexpected {value!r} after the expression", pos)
        if node.op == "str":
            raise self.fail("a string literal is not an expression", 0)
        return node

    def or_(self) -> Node:
        node = self.and_()
        while self.at_op("|", "or"):
            pos = self.take()[2]
            node = self.binary("Or", node, self.and_(), pos)
        return node

    def and_(self) -> Node:
        node = self.not_()
        while self.at_op("&", "and"):
            pos = self.take()[2]
            node = self.binary("And", node, self.not_(), pos)
        return node

    def not_(self) -> Node:
        if self.at_op("~", "not"):
            pos = self.take()[2]
            try:
                return _build("Not", [self.not_()], self.allow_future)
            except ExprError as exc:
                raise self.fail(str(exc), pos) from None
        return self.cmp()

    def cmp(self) -> Node:
        node = self.arith()
        kind, value, pos = self.peek()
        if kind == "op" and value in _CMP:
            self.take()
            node = self.binary(_OPERATOR_NAMES[value], node, self.arith(), pos)
            kind, value, pos = self.peek()
            if kind == "op" and value in _CMP:
                raise self.fail("chained comparisons are not supported; combine with &", pos)
        return node

    def arith(self) -> Node:
        node = self.term()
        while self.at_op("+", "-"):
            _, value, pos = self.take()
            node = self.binary(_OPERATOR_NAMES[value], node, self.term(), pos)
        return node

    def term(self) -> Node:
        node = self.unary()
        while self.at_op("*", "/"):
            _, value, pos = self.take()
            node = self.binary(_OPERATOR_NAMES[value], node, self.unary(), pos)
        return node

    def unary(self) -> Node:
        if self.at_op("-"):
            pos = self.take()[2]
            try:
                return _build("Neg", [self.unary()], self.allow_future)
            except ExprError as exc:
                raise self.fail(str(exc), pos) from None
        if self.at_op("+"):
            self.take()
            return self.unary()
        return self.power()

    def power(self) -> Node:
        node = self.atom()
        if self.at_op("**"):
            pos = self.take()[2]
            node = self.binary("Power", node, self.unary(), pos)
        return node

    def atom(self) -> Node:
        kind, value, pos = self.take()
        if kind == "num":
            return _const_node(float(value))
        if kind == "str":
            return Node("str", params=(value[1:-1],))
        if kind == "field":
            name = value[1:]
            if name not in self.fields:
                hint = difflib.get_close_matches(name, self.fields, n=1)
                more = f"; did you mean ${hint[0]}?" if hint else ""
                allowed = ", ".join("$" + f for f in self.fields)
                raise self.fail(f"unknown field {value!r}{more} (available: {allowed})", pos)
            return field_node(name)
        if kind == "name":
            if not self.at_op("("):
                raise self.fail(
                    f"{value!r} is not a field or a call; fields are written ${value}", pos
                )
            return self.call(value, pos)
        if kind == "op" and value == "(":
            node = self.or_()
            self.expect(")")
            return node
        shown = "the end of the expression" if kind == "end" else repr(value)
        raise self.fail(f"expected a value, found {shown}", pos)

    def call(self, name: str, pos: int) -> Node:
        self.expect("(")
        items: list[Node] = []
        if not self.at_op(")"):
            while True:
                items.append(self.or_())
                if self.at_op(","):
                    self.take()
                    continue
                break
        self.expect(")")
        try:
            return _build(name, items, self.allow_future)
        except ExprError as exc:
            raise self.fail(str(exc), pos) from None


# ======================================================================= Expr
class Expr:
    """A compiled expression.  Build with :func:`compile_expr` / :func:`compile_label`."""

    __slots__ = ("_hash", "is_label", "root", "text")

    def __init__(self, text: str, root: Node, *, is_label: bool = False) -> None:
        self.text = text
        self.root = root
        self.is_label = is_label
        self._hash: str | None = None

    @property
    def canonical(self) -> str:
        """The normalised functional form, e.g. ``Div(Mean($close,5),Mean($close,20))``."""
        return self.root.key

    @property
    def lookback(self) -> float:
        """Bars of history before ``ts`` that can influence the value (``inf``: unbounded,
        e.g. ``EMA`` or an expanding window)."""
        return self.root.lookback

    @property
    def lookahead(self) -> int:
        """Bars after ``ts`` the value reads; ``0`` for every feature, ``> 0`` for labels."""
        return self.root.lookahead

    @property
    def fields(self) -> frozenset[str]:
        return frozenset(n.params[0] for n in self.root.walk() if n.op == "field")

    def hash(self) -> str:
        """SHA-256 of the canonical form plus the engine semantics version (and the versions of
        any custom operators used), so equal expressions hash equal whatever their spelling."""
        if self._hash is None:
            custom = sorted(
                (n.op, version)
                for n in self.root.walk()
                if (version := _custom_version(n.op)) is not None
            )
            payload = f"{SEMANTICS_VERSION}|{'label' if self.is_label else 'feature'}|"
            payload += f"{self.root.key}|{custom}"
            self._hash = hashlib.sha256(payload.encode()).hexdigest()
        return self._hash

    def __str__(self) -> str:
        return self.root.key

    def __repr__(self) -> str:
        return f"Expr({self.text!r})"

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Expr) and self.hash() == other.hash()

    def __hash__(self) -> int:
        return hash(self.hash())

    def evaluate(
        self,
        data: Any,
        symbols: Sequence[str] | None = None,
        *,
        vwap: Mapping[str, Mapping[int, Any]] | str | None = None,
        factor: Mapping[str, Mapping[int, Any]] | None = None,
        groups: Mapping[str, Mapping[str, str]] | None = None,
        eligible: Mapping[str, Sequence[bool]] | None = None,
        engine: str = "auto",
    ) -> Table:
        """Evaluate on ``data`` (``MarketData`` or a ``Table`` with ``symbol`` / ``ts`` and the
        field columns) and return ``symbol, ts, value`` (rows by symbol then time; NaN -> None).

        ``eligible`` maps symbol -> one bool per bar; cross-sectional operators ignore the
        ineligible bars (they are excluded from ranks and statistics and come out NaN).
        """
        ctx = EvalContext(
            data,
            symbols,
            vwap=vwap,
            factor=factor,
            groups=groups,
            eligible=eligible,
            engine=engine,
        )
        return ctx.panel(self).to_table()

    def evaluate_panel(self, data: Any, symbols: Sequence[str] | None = None, **kw: Any) -> Panel:
        """Like :meth:`evaluate` but returns the raw :class:`Panel` (floats, NaN kept)."""
        return EvalContext(data, symbols, **kw).panel(self)


def _compile(text: str, fields: Sequence[str], allow_future: bool) -> Expr:
    if not isinstance(text, str) or not text.strip():
        raise ExprError("expression must be a non-empty string")
    bad = [f for f in fields if not isinstance(f, str) or not re.fullmatch(r"[A-Za-z_]\w*", f)]
    if bad:
        raise ExprError(f"invalid field names: {bad}")
    node = _Parser(text, fields, allow_future).parse()
    return Expr(text, node, is_label=allow_future)


def compile_expr(text: str, *, fields: Sequence[str] = DEFAULT_FIELDS) -> Expr:
    """Parse a feature expression.  Raises :class:`ExprError` (a ``ValueError``) for unknown
    operators, fields or attributes, wrong arities and any negative ``Ref`` (the future)."""
    return _compile(text, fields, False)


def compile_label(text: str, *, fields: Sequence[str] = DEFAULT_FIELDS) -> Expr:
    """Parse a label expression: like :func:`compile_expr` but negative ``Ref`` offsets are
    allowed (``Ref($close, -2) / Ref($close, -1) - 1``).  A label is a target, never an input."""
    return _compile(text, fields, True)


# ======================================================================= inputs
@dataclass(frozen=True, slots=True)
class Panel:
    """Evaluation result: per symbol the bar timestamps (ns) and the values (NaN kept)."""

    symbols: tuple[str, ...]
    ts_ns: tuple[tuple[int, ...], ...]
    values: tuple[tuple[float, ...], ...]

    def to_table(self, column: str = "value") -> Table:
        sym: list[object] = []
        ts: list[object] = []
        val: list[object] = []
        for s, stamps, vals in zip(self.symbols, self.ts_ns, self.values, strict=True):
            sym.extend([s] * len(stamps))
            ts.extend(from_ns(t) for t in stamps)
            val.extend(None if v != v else v for v in vals)
        return Table({"symbol": sym, "ts": ts, column: val}, name="expr")


def resolve_engine(engine: str) -> str:
    """``"python"``, ``"numpy"`` or ``"auto"`` -> the concrete engine (numpy when importable)."""
    if engine not in ("auto", "python", "numpy"):
        raise ValueError("engine must be 'auto', 'python' or 'numpy'")
    if engine == "auto":
        try:
            import numpy  # noqa: F401
        except ModuleNotFoundError:
            return "python"
        return "numpy"
    return engine


def _to_float(value: object) -> float:
    if value is None:
        return _NAN
    return float(value)  # type: ignore[arg-type]


def _ns_of(value: object) -> int:
    if isinstance(value, datetime):
        return to_ns(value)
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    raise ValueError(f"ts values must be timezone-aware datetimes or integer ns, got {value!r}")


class _Source:
    """Symbols, bar timestamps and raw field columns of one input dataset."""

    def __init__(self, data: Any, symbols: Sequence[str] | None) -> None:
        self._data = data
        self._cols: dict[str, dict[str, list[float]]] = {}
        if isinstance(data, Table):
            self._init_table(data, symbols)
        elif hasattr(data, "series") and hasattr(data, "symbols"):
            names = tuple(data.symbols if symbols is None else symbols)
            unknown = sorted(set(names) - set(data.symbols))
            if unknown:
                raise ValueError(f"unknown symbols: {', '.join(unknown)}")
            self.symbols = names
            self.ts = [list(data.series(s, "close")[0]) for s in names]
            self._table_rows: dict[str, list[int]] | None = None
        else:
            raise TypeError("data must be a MarketData or a Table")

    def _init_table(self, table: Table, symbols: Sequence[str] | None) -> None:
        for need in ("symbol", "ts"):
            if need not in table:
                raise ValueError(f"table is missing column {need!r}")
        by: dict[str, list[tuple[int, int]]] = {}
        for i, (s, t) in enumerate(zip(table["symbol"], table["ts"], strict=True)):
            by.setdefault(str(s), []).append((_ns_of(t), i))
        names = tuple(sorted(by) if symbols is None else symbols)
        unknown = sorted(set(names) - set(by))
        if unknown:
            raise ValueError(f"unknown symbols: {', '.join(unknown)}")
        self.symbols = names
        self.ts = []
        self._table_rows = {}
        for s in names:
            rows = sorted(by[s])
            if any(a[0] == b[0] for a, b in zip(rows, rows[1:], strict=False)):
                raise ValueError(f"duplicate timestamp for {s}")
            self.ts.append([r[0] for r in rows])
            self._table_rows[s] = [r[1] for r in rows]

    def column(self, symbol_index: int, name: str) -> list[float] | None:
        """The raw column for one symbol, or ``None`` when the data has no such field."""
        sym = self.symbols[symbol_index]
        cache = self._cols.setdefault(sym, {})
        if name in cache:
            return cache[name]
        out: list[float] | None
        if self._table_rows is not None:
            table: Table = self._data
            if name not in table:
                return None
            col = table[name]
            out = [_to_float(col[i]) for i in self._table_rows[sym]]
        elif name in _BAR_FIELDS:
            out = [float(v) for v in self._data.series(sym, name)[1]]
        else:
            return None
        cache[name] = out
        return out


class EvalContext:
    """Data bound to an evaluator; evaluating several expressions shares common sub-expressions.

    ``panel(expr)`` returns a :class:`Panel`; ``values(expr)`` the per-symbol lists of floats.
    Memoised intermediates are dropped once they exceed ``memo_limit`` stored values.
    """

    def __init__(
        self,
        data: Any,
        symbols: Sequence[str] | None = None,
        *,
        vwap: Mapping[str, Mapping[int, Any]] | str | None = None,
        factor: Mapping[str, Mapping[int, Any]] | None = None,
        groups: Mapping[str, Mapping[str, str]] | None = None,
        eligible: Mapping[str, Sequence[bool]] | None = None,
        engine: str = "auto",
        memo_limit: int = 20_000_000,
    ) -> None:
        self.engine = resolve_engine(engine)
        self._np: Any = None
        if self.engine == "numpy":
            from vietquant.features import expr_numpy

            self._np = expr_numpy.load_numpy()
        self._src = _Source(data, symbols)
        self.symbols: tuple[str, ...] = self._src.symbols
        self.ts_ns: list[list[int]] = self._src.ts
        if isinstance(vwap, str) and vwap != "typical":
            raise ValueError("vwap must be a mapping {symbol: {ts_ns: value}} or 'typical'")
        self._vwap, self._factor = vwap, factor
        self._groups = {} if groups is None else dict(groups)
        self._elig: list[list[bool]] | None = None
        if eligible is not None:
            self._elig = []
            for s, stamps in zip(self.symbols, self.ts_ns, strict=True):
                flags = list(eligible.get(s, ())) if s in eligible else None
                if flags is None or len(flags) != len(stamps):
                    raise ValueError(f"eligible[{s!r}] must hold one bool per bar ({len(stamps)})")
                self._elig.append([bool(f) for f in flags])
        self._memo: dict[str, list[Any]] = {}
        self._memo_size = 0
        self._memo_limit = memo_limit
        self._raw: dict[str, list[Any]] = {}
        self._cs_index: list[list[tuple[int, int]]] | None = None

    # ---- inputs
    def _field(self, name: str) -> list[Any]:
        if name in self._raw:
            return self._raw[name]
        cols: list[list[float]] = []
        for i, s in enumerate(self.symbols):
            col = self._src.column(i, name)
            if col is None:
                col = self._derived(i, s, name)
            cols.append(col)
        out: list[Any] = [self._arr(c) for c in cols]
        self._raw[name] = out
        return out

    def _derived(self, i: int, symbol: str, name: str) -> list[float]:
        stamps = self.ts_ns[i]
        if name in ("vwap", "factor"):
            given = self._vwap if name == "vwap" else self._factor
            if isinstance(given, Mapping):
                table = given.get(symbol, {})
                return [float(table[t]) if t in table else _NAN for t in stamps]
            if name == "vwap" and given == "typical":
                h, lo, c = (self._src.column(i, f) for f in ("high", "low", "close"))
                if h is None or lo is None or c is None:
                    raise ValueError("vwap='typical' needs high, low and close")
                return [(a + b + d) / 3 for a, b, d in zip(h, lo, c, strict=True)]
            hint = (
                "pass vwap={symbol: {ts_ns: value}} or vwap='typical' (the (high+low+close)/3 "
                "approximation), or add a 'vwap' column to the table"
                if name == "vwap"
                else "pass factor={symbol: {ts_ns: value}} or add a 'factor' column to the table"
            )
            raise ValueError(f"field ${name} is not in the data; {hint}")
        raise ValueError(f"field ${name} is not in the data")

    def _arr(self, values: list[float]) -> Any:
        return self._np.asarray(values, dtype=self._np.float64) if self._np is not None else values

    # ---- public
    def values(self, expr: Expr | Node) -> list[list[float]]:
        """Per symbol list of floats (NaN kept)."""
        node = expr.root if isinstance(expr, Expr) else expr
        out = self._eval(node)
        return [list(v.tolist()) if self._np is not None else list(v) for v in out]

    def panel(self, expr: Expr | Node) -> Panel:
        vals = self.values(expr)
        return Panel(
            self.symbols,
            tuple(tuple(t) for t in self.ts_ns),
            tuple(tuple(v) for v in vals),
        )

    # ---- evaluation
    def _eval(self, node: Node) -> list[Any]:
        hit = self._memo.get(node.key)
        if hit is not None:
            return hit
        out = self._compute(node)
        size = sum(len(v) for v in out)
        if self._memo_size + size > self._memo_limit:
            self._memo.clear()
            self._memo_size = 0
        self._memo[node.key] = out
        self._memo_size += size
        return out

    def _compute(self, node: Node) -> list[Any]:
        op = node.op
        if op == "field":
            return self._field(node.params[0])
        if op == "const":
            v = node.params[0]
            return [self._arr([v] * len(t)) for t in self.ts_ns]
        spec = _spec_of(op)
        assert spec is not None
        kids = [self._eval(a) for a in node.args]
        kind = spec.kind
        if kind == "elem":
            return self._elementwise(op, kids)
        if kind == "ref":
            return [self._shift(x, node.params[0]) for x in kids[0]]
        if kind == "delta":
            return [self._sub(x, self._shift(x, node.params[0])) for x in kids[0]]
        if kind == "roll":
            return [self._roll(op, x, node.params) for x in kids[0]]
        if kind == "pair":
            return [
                self._pair(op, x, y, node.params[0]) for x, y in zip(kids[0], kids[1], strict=True)
            ]
        if kind == "cs":
            return self._cross_section(op, kids[0], node.params[0] if node.params else None)
        return self._custom(spec, kids, node.params)

    def _lists(self, x: Any) -> list[float]:
        return x.tolist() if self._np is not None else x

    def _back(self, values: list[float]) -> Any:
        return self._arr(values)

    def _sub(self, a: Any, b: Any) -> Any:
        if self._np is not None:
            with self._np.errstate(all="ignore"):
                return a - b
        return [p - q for p, q in zip(a, b, strict=True)]

    def _shift(self, x: Any, k: int) -> Any:
        if self._np is not None:
            from vietquant.features import expr_numpy

            return expr_numpy.shift(self._np, x, k)
        return K.ref(x, k)

    def _elementwise(self, op: str, kids: list[list[Any]]) -> list[Any]:
        out: list[Any] = []
        for per_symbol in zip(*kids, strict=True):
            if self._np is not None:
                from vietquant.features import expr_numpy

                out.append(expr_numpy.elementwise(self._np, op, list(per_symbol)))
            elif op == "If":
                out.append([K.if_(c, a, b) for c, a, b in zip(*per_symbol, strict=True)])
            elif len(per_symbol) == 1:
                f1 = K.SCALAR1[op]
                out.append([f1(a) for a in per_symbol[0]])
            else:
                f2 = K.SCALAR2[op]
                out.append([f2(a, b) for a, b in zip(*per_symbol, strict=True)])
        return out

    def _roll(self, op: str, x: Any, params: tuple[Any, ...]) -> Any:
        n = params[0]
        if self._np is not None:
            from vietquant.features import expr_numpy as en

            if op in en.NUMPY_ROLLING:
                q = 0.5 if op == "Med" else (params[1] if op == "Quantile" else 0.0)
                res = en.rolling(self._np, x, int(n), op, q)
                if op == "Rsquare" and n > 0:
                    res = en.flat_guard(self._np, res, [x], int(n))
                return res
            return self._back(K.ema(self._lists(x), n))  # EMA
        if op == "EMA":
            return K.ema(x, n)
        w = int(n)
        if op in _RAW_KERNELS:
            res = K.roll_raw(x, w, _RAW_KERNELS[op])
            return K.flat_guard(res, [x], w) if op == "Rsquare" and w > 0 else res
        fn = K.k_quantile(0.5 if op == "Med" else params[1]) if op in ("Med", "Quantile") else None
        return K.roll(x, w, fn or _FINITE_KERNELS[op])

    def _pair(self, op: str, x: Any, y: Any, n: int) -> Any:
        if self._np is not None:
            from vietquant.features import expr_numpy as en

            res = en.rolling_pair(self._np, x, y, n, op)
            return en.flat_guard(self._np, res, [x, y], n) if op == "Corr" else res
        fn = K.k_corr if op == "Corr" else K.k_cov
        res = K.roll_pair(x, y, n, fn)
        return K.flat_guard(res, [x, y], n) if op == "Corr" else res

    def _custom(self, spec: OpSpec, kids: list[list[Any]], params: tuple[Any, ...]) -> list[Any]:
        fn = spec.fn
        assert fn is not None
        out: list[Any] = []
        for per_symbol in zip(*kids, strict=True):
            cols = [self._lists(c) for c in per_symbol]
            if spec.kind == "custom_elem":
                vals = [_safe(fn, row) for row in zip(*cols, strict=True)]
            else:
                w = spec.window if spec.window is not None else int(params[0])
                vals = K.roll(cols[0], w, lambda v, fn=fn: _safe(fn, (v,)))
            out.append(self._back(vals))
        return out

    def _index(self) -> list[list[tuple[int, int]]]:
        if self._cs_index is None:
            by: dict[int, list[tuple[int, int]]] = {}
            for s, stamps in enumerate(self.ts_ns):
                for p, t in enumerate(stamps):
                    by.setdefault(t, []).append((s, p))
            self._cs_index = [by[t] for t in sorted(by)]
        return self._cs_index

    def _cross_section(self, op: str, kids: list[Any], group: str | None) -> list[Any]:
        if op == "CSNeutralize" and group is None:
            raise ExprError("CSNeutralize needs a group name")
        labels: list[str] | None = None
        if group is not None:
            if group not in self._groups:
                raise ValueError(f"group {group!r} was not passed (groups={{{group!r}: ...}})")
            mapping = self._groups[group]
            missing = [s for s in self.symbols if s not in mapping]
            if missing:
                raise ValueError(f"group {group!r} has no label for {', '.join(missing)}")
            labels = [str(mapping[s]) for s in self.symbols]
        row_fn = K.CS_ROW[op]
        cols = [self._lists(c) for c in kids]
        out = [[_NAN] * len(c) for c in cols]
        for members in self._index():
            vals = [cols[s][p] for s, p in members]
            if self._elig is not None:
                vals = [
                    v if self._elig[s][p] else _NAN for v, (s, p) in zip(vals, members, strict=True)
                ]
            if labels is None:
                res = row_fn(vals)
            else:
                res = [_NAN] * len(vals)
                parts: dict[str, list[int]] = {}
                for j, (s, _) in enumerate(members):
                    parts.setdefault(labels[s], []).append(j)
                for idx in parts.values():
                    for j, r in zip(idx, row_fn([vals[j] for j in idx]), strict=True):
                        res[j] = r
            for (s, p), r in zip(members, res, strict=True):
                out[s][p] = r
        return [self._back(o) for o in out]


_FINITE_KERNELS: dict[str, Callable[[list[float]], float]] = {
    "Sum": K.k_sum,
    "Mean": K.k_mean,
    "Var": K.k_var,
    "Std": K.k_std,
    "Skew": K.k_skew,
    "Kurt": K.k_kurt,
    "Max": K.k_max,
    "Min": K.k_min,
    "Mad": K.k_mad,
    "Count": K.k_count,
    "WMA": K.k_wma,
}
_RAW_KERNELS: dict[str, Callable[[list[float]], float]] = {
    "IdxMax": K.k_idxmax,
    "IdxMin": K.k_idxmin,
    "Rank": K.k_rank,
    "Resi": K.k_resi,
    "Slope": K.k_slope,
    "Rsquare": K.k_rsquare,
}


def _safe(fn: Callable[..., float], args: Sequence[Any]) -> float:
    try:
        return float(fn(*args))
    except (ArithmeticError, ValueError):
        return _NAN


# ======================================================================= many expressions
def evaluate_many(
    exprs: Mapping[str, Expr | str],
    data: Any,
    symbols: Sequence[str] | None = None,
    *,
    vwap: Mapping[str, Mapping[int, Any]] | str | None = None,
    factor: Mapping[str, Mapping[int, Any]] | None = None,
    groups: Mapping[str, Mapping[str, str]] | None = None,
    eligible: Mapping[str, Sequence[bool]] | None = None,
    engine: str = "auto",
    fields: Sequence[str] = DEFAULT_FIELDS,
) -> Table:
    """Evaluate named expressions into one wide table ``symbol, ts, <name>...``.

    Strings are compiled as features.  All expressions share one evaluator, so a sub-expression
    that occurs in several of them (``Ref($close, 1)`` in Alpha158) is computed once.
    """
    if not exprs:
        raise ValueError("exprs must not be empty")
    compiled = {
        name: e if isinstance(e, Expr) else compile_expr(e, fields=fields)
        for name, e in exprs.items()
    }
    if {"symbol", "ts"} & set(compiled):
        raise ValueError("expression names must not be 'symbol' or 'ts'")
    ctx = EvalContext(
        data, symbols, vwap=vwap, factor=factor, groups=groups, eligible=eligible, engine=engine
    )
    out: dict[str, list[object]] = {"symbol": [], "ts": []}
    for s, stamps in zip(ctx.symbols, ctx.ts_ns, strict=True):
        out["symbol"].extend([s] * len(stamps))
        out["ts"].extend(from_ns(t) for t in stamps)
    for name, e in compiled.items():
        col: list[object] = []
        for vals in ctx.values(e):
            col.extend(None if v != v else v for v in vals)
        out[name] = col
    return Table(out, name="features")
