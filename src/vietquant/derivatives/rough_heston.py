"""Rough Heston: characteristic function by the fractional Riccati equation (stdlib only).

Model (El Euch and Rosenbaum, "The characteristic function of rough Heston models",
*Mathematical Finance* 29(1), 2019, DOI 10.1111/mafi.12173), with ``α = H + ½ ∈ (½, 1]``::

    dS_t = S_t √V_t dW_t,
    V_t  = V_0 + 1/Γ(α) ∫_0^t (t−s)^{α−1} λ (θ − V_s) ds
                + 1/Γ(α) ∫_0^t (t−s)^{α−1} ν √V_s dB_s,       d<W, B> = ρ dt.

The characteristic function of ``X_T = log(S_T / S_0)`` (zero drift, ``S`` a martingale) is

    E[exp(i u X_T)] = exp( θ λ I¹h(u, T) + V_0 I^{1−α} h(u, T) ),

where ``h`` solves the fractional Riccati equation

    D^α h = ½ (−u² − i u) + (i u ρ ν − λ) h + ½ ν² h²,   I^{1−α} h(0) = 0,

``D^α`` / ``I^β`` the Riemann–Liouville derivative / integral.  For ``α = 1`` (``H = ½``) this is
the classical Heston model with mean-reversion ``λ``, long-run variance ``θ`` and vol-of-vol
``ν`` (its Riccati ODE, exactly).

Numerics.

* :func:`rough_heston_cf` -- ``h`` by the Adams predictor-corrector scheme of Diethelm, Ford and
  Freed (*Nonlinear Dynamics* 29, 2002) on a uniform grid of ``steps`` points, as in El Euch
  and Rosenbaum Section 5; the integrals ``I¹h``, ``I^{1−α}h`` by the matching product
  trapezoidal weights.  Cost ``O(steps²)`` per frequency; the convolution weights are shared
  across frequencies.  ``method="pade"`` instead uses the rational approximation of Gatheral
  and Radoičić ("Rational approximation of the rough Heston solution", *Int. J. Theor. Appl.
  Finance* 22(3), 2019, DOI 10.1142/S0219024919500109): the short-time series
  ``h = Σ b_k t^{kα}`` is matched to a ``[n/n]`` rational function in ``t^α`` whose
  ``t → ∞`` limit is the stable root of the stationary Riccati equation.
* :func:`rough_heston_prices` -- Lewis (2001) integral ``C = e^{−rT}[F − √(FK)/π ∫_0^∞
  Re(e^{iuk} φ(u − i/2)) / (u² + ¼) du]``, ``k = log(F/K)``, composite Gauss–Legendre;
  characteristic function evaluated once per node and shared by all strikes.
* :func:`rough_heston_implied_vols` inverts prices with ``derivatives.pricing.implied_vol``.

Units: ``t`` in years, rates continuously compounded, variances annualised.  No function looks
ahead (pure pricing).  Truncation of the Fourier integral at ``u_max`` and the Adams step size
are controlled by the caller: check convergence by doubling ``steps`` / ``u_max`` (short
maturities and small ``H`` need larger ``u_max``).  No listed options exist on Vietnamese
equities or VN30; use for covered-warrant or issuer-quote analysis or for cross-market work.
"""

from __future__ import annotations

import cmath
import math
from collections.abc import Sequence
from dataclasses import dataclass
from operator import mul

from vietquant.derivatives.pricing import implied_vol
from vietquant.numerics import gauss_legendre

_Complex = complex | float


@dataclass(frozen=True, slots=True)
class RoughHestonParams:
    """Rough Heston parameters (see module docstring).  ``hurst = ½`` is classical Heston.

    ``lam`` is the mean-reversion speed λ, ``theta`` the long-run variance, ``nu`` the
    vol-of-vol, ``rho`` the spot/vol correlation, ``v0`` the initial variance.
    """

    hurst: float
    lam: float
    theta: float
    nu: float
    rho: float
    v0: float

    def __post_init__(self) -> None:
        for name in ("hurst", "lam", "theta", "nu", "rho", "v0"):
            v = getattr(self, name)
            if isinstance(v, bool) or not isinstance(v, int | float) or not math.isfinite(v):
                raise ValueError(f"{name} must be a finite number")
        if not 0.0 < self.hurst <= 0.5:
            raise ValueError("hurst must be in (0, 0.5]")
        if self.lam < 0.0 or self.theta < 0.0 or self.v0 < 0.0:
            raise ValueError("lam, theta and v0 must be non-negative")
        if self.nu <= 0.0:
            raise ValueError("nu must be positive")
        if not -1.0 <= self.rho <= 1.0:
            raise ValueError("rho must be in [-1, 1]")

    @property
    def alpha(self) -> float:
        """Kernel exponent ``α = H + ½``."""
        return self.hurst + 0.5


def _check_time(t: float) -> float:
    if isinstance(t, bool) or not isinstance(t, int | float) or not math.isfinite(t) or t <= 0.0:
        raise ValueError("t must be a positive finite number")
    return float(t)


def _check_steps(steps: int) -> int:
    if isinstance(steps, bool) or not isinstance(steps, int) or steps < 2:
        raise ValueError("steps must be an integer >= 2")
    return steps


def _trapezoid_weights(beta: float, n: int) -> tuple[float, list[float]]:
    """Product-trapezoid weights for ``I^β`` at ``t_n``: ``(a_0, [c_1 .. c_{n-1}])``.

    ``I^β f(t_n) ≈ Δ^β / Γ(β + 2) · (a_0 f_0 + Σ_{j=1}^{n-1} c_{n-j} f_j + f_n)`` with
    ``a_0 = (n−1)^{β+1} − (n−1−β) n^β`` and ``c_m = (m+1)^{β+1} + (m−1)^{β+1} − 2 m^{β+1}``.
    """
    p = beta + 1.0
    a0 = (n - 1.0) ** p - (n - 1.0 - beta) * n**beta
    cs = [(m + 1.0) ** p + (m - 1.0) ** p - 2.0 * m**p for m in range(1, n)]
    return a0, cs


def _adams(
    a: complex,
    p: RoughHestonParams,
    t: float,
    steps: int,
    kernels: _Kernels,
    implicit: bool = False,
) -> list[complex]:
    """Solution ``h(a, t_j)``, ``j = 0..steps``, of the fractional Riccati equation.

    ``implicit=False``: Adams predictor-corrector.  ``implicit=True``: the corrector equation is
    quadratic in ``h_n`` and solved exactly (root nearest the predictor), which removes the
    explicit-predictor instability at large ``|a|``.
    """
    alpha = p.alpha
    dt = t / steps
    f0 = 0.5 * (-a * a - 1j * a)
    lin = 1j * a * p.rho * p.nu - p.lam
    quad_c = 0.5 * p.nu * p.nu
    pred_scale = dt**alpha / math.gamma(alpha + 1.0)
    corr_scale = dt**alpha / math.gamma(alpha + 2.0)
    crev, drev, a0s = kernels.crev, kernels.drev, kernels.a0
    h = [0j]
    ff = [f0]
    for n in range(1, steps + 1):
        hp = pred_scale * sum(map(mul, drev[steps - n :], ff))
        fp = f0 + lin * hp + quad_c * hp * hp
        hist = a0s[n] * f0 + sum(map(mul, crev[steps - n :], ff[1:]))
        if implicit:
            hn = _implicit_root(corr_scale, hist + f0, lin, quad_c, hp)
        else:
            hn = corr_scale * (hist + fp)
        h.append(hn)
        ff.append(f0 + lin * hn + quad_c * hn * hn)
    return h


def _implicit_root(w: float, rest: complex, lin: complex, qc: float, guess: complex) -> complex:
    """Root of ``h = w (rest + lin h + qc h²)`` nearest ``guess``."""
    qa = w * qc
    qb = w * lin - 1.0
    qcst = w * rest
    disc = cmath.sqrt(qb * qb - 4.0 * qa * qcst)
    den1, den2 = -qb - disc, -qb + disc
    if abs(den2) >= abs(den1):  # cancellation-free: small root 2c/den, large root den/(2a)
        small, large = 2.0 * qcst / den2, den1 / (2.0 * qa)
    else:
        small, large = 2.0 * qcst / den1, den2 / (2.0 * qa)
    return small if abs(small - guess) <= abs(large - guess) else large


@dataclass(frozen=True, slots=True)
class _Kernels:
    crev: list[float]
    drev: list[float]
    a0: list[float]


_KERNEL_CACHE: dict[tuple[float, int], _Kernels] = {}


def _kernels(alpha: float, steps: int) -> _Kernels:
    key = (alpha, steps)
    got = _KERNEL_CACHE.get(key)
    if got is None:
        _, cs = _trapezoid_weights(alpha, steps)
        # c_m depends on m only (not on n); reversed so the tail slice pairs with f_1..f_{n-1}.
        crev = cs[::-1]
        drev = [m**alpha - (m - 1.0) ** alpha for m in range(steps, 0, -1)]
        a0 = [0.0] + [
            (n - 1.0) ** (alpha + 1.0) - (n - 1.0 - alpha) * n**alpha for n in range(1, steps + 1)
        ]
        got = _Kernels(crev, drev, a0)
        if len(_KERNEL_CACHE) > 32:
            _KERNEL_CACHE.clear()
        _KERNEL_CACHE[key] = got
    return got


def _integrals_from_grid(h: Sequence[complex], alpha: float, t: float) -> tuple[complex, complex]:
    """``(I¹h(T), I^{1−α}h(T))`` from grid values by product trapezoid weights."""
    n = len(h) - 1
    dt = t / n
    out = []
    for beta in (1.0, 1.0 - alpha):
        a0, cs = _trapezoid_weights(beta, n)
        total = a0 * h[0] + sum(map(mul, cs[::-1][: n - 1], h[1:n])) + h[n]
        out.append(dt**beta / math.gamma(beta + 2.0) * total)
    return out[0], out[1]


def fractional_riccati(
    u: _Complex, t: float, params: RoughHestonParams, *, steps: int = 100, scheme: str = "adams"
) -> tuple[complex, complex, complex]:
    """Adams solution at time ``t``: ``(h(u, t), I¹h(u, t), I^{1−α}h(u, t))``.

    ``u`` is the (possibly complex) Fourier variable.  ``steps`` uniform steps; convergence is
    ``O(steps^{−(1+α)})`` for the smooth part and slower near ``0`` for small ``H``.
    ``scheme="adams"`` is the Diethelm–Ford–Freed predictor-corrector (explicit predictor:
    unstable when ``ν |u| t / steps`` is large; a non-finite result raises ``ValueError``);
    ``scheme="implicit"`` solves the corrector's quadratic exactly and stays stable.
    """
    tt = _check_time(t)
    n = _check_steps(steps)
    if scheme not in ("adams", "implicit"):
        raise ValueError("scheme must be 'adams' or 'implicit'")
    h = _adams(complex(u), params, tt, n, _kernels(params.alpha, n), scheme == "implicit")
    if not cmath.isfinite(h[-1]):
        raise ValueError(
            f"Adams scheme overflowed at u={u}; increase steps, lower u_max "
            "or use scheme='implicit'"
        )
    i1, ia = _integrals_from_grid(h, params.alpha, tt)
    return h[-1], i1, ia


def rough_heston_cf(
    u: _Complex,
    t: float,
    params: RoughHestonParams,
    *,
    steps: int = 100,
    method: str = "adams",
    pade_order: int = 3,
    scheme: str = "adams",
) -> complex:
    """``E[exp(i u log(S_t/S_0))]`` under rough Heston (zero drift; ``u`` may be complex).

    ``method="adams"`` (default, convergent in ``steps``) or ``"pade"`` (Gatheral–Radoičić
    ``[pade_order/pade_order]`` rational approximation; fast but approximate, accurate for
    moderate ``t`` and ``|u|``).  ``u = −i`` returns exactly ``1`` (martingale).
    """
    if method == "adams":
        _, i1, ia = fractional_riccati(u, t, params, steps=steps, scheme=scheme)
    elif method == "pade":
        i1, ia = _pade_integrals(complex(u), _check_time(t), params, pade_order)
    else:
        raise ValueError("method must be 'adams' or 'pade'")
    return cmath.exp(params.theta * params.lam * i1 + params.v0 * ia)


# ------------------------------------------------------------------------------- Padé


def riccati_series(a: complex, params: RoughHestonParams, order: int) -> list[complex]:
    """Short-time series coefficients ``b_0 .. b_order``: ``h(a, t) = Σ b_k t^{kα}``, ``b_0 = 0``.

    From ``D^α t^{kα} = Γ(kα + 1)/Γ((k−1)α + 1) t^{(k−1)α}`` and the Riccati right-hand side.
    """
    alpha = params.alpha
    lin = 1j * a * params.rho * params.nu - params.lam
    qc = 0.5 * params.nu * params.nu
    b: list[complex] = [0j]
    for k in range(1, order + 1):
        if k == 1:
            g = 0.5 * (-a * a - 1j * a)
        else:
            g = lin * b[k - 1] + qc * sum(b[i] * b[k - 1 - i] for i in range(1, k - 1))
        ratio = math.exp(math.lgamma((k - 1) * alpha + 1.0) - math.lgamma(k * alpha + 1.0))
        b.append(g * ratio)
    return b


def _solve_complex(mat: list[list[complex]], rhs: list[complex]) -> list[complex]:
    n = len(rhs)
    m = [row[:] + [rhs[i]] for i, row in enumerate(mat)]
    for c in range(n):
        piv = max(range(c, n), key=lambda r: abs(m[r][c]))
        if abs(m[piv][c]) < 1e-300:
            raise ValueError("singular Pade system")
        m[c], m[piv] = m[piv], m[c]
        for r in range(c + 1, n):
            f = m[r][c] / m[c][c]
            for k in range(c, n + 1):
                m[r][k] -= f * m[c][k]
    x = [0j] * n
    for r in range(n - 1, -1, -1):
        x[r] = (m[r][n] - sum(m[r][k] * x[k] for k in range(r + 1, n))) / m[r][r]
    return x


def riccati_pade_coefficients(
    a: _Complex, params: RoughHestonParams, order: int = 3
) -> tuple[list[complex], list[complex]]:
    """Gatheral–Radoičić ``[n/n]`` coefficients ``(p_1..p_n, q_0=1, q_1..q_n)`` in ``x = t^α``.

    ``h(a, t) ≈ Σ_{k=1}^n p_k x^k / Σ_{k=0}^n q_k x^k`` matching series coefficients
    ``b_1 .. b_{2n−1}`` and ``p_n / q_n = h_∞``, the stable root of the stationary Riccati
    equation ``½ν²h² − (λ − iaρν)h − ½(a² + ia) = 0``.
    """
    n = int(order)
    if n < 1:
        raise ValueError("order must be >= 1")
    aa = complex(a)
    b = riccati_series(aa, params, 2 * n)
    w = params.lam - 1j * aa * params.rho * params.nu
    nu2 = params.nu * params.nu
    h_inf = (w - cmath.sqrt(w * w + nu2 * (aa * aa + 1j * aa))) / nu2
    mat: list[list[complex]] = []
    rhs: list[complex] = []
    for k in range(n + 1, 2 * n):
        mat.append([b[k - j] if k - j >= 1 else 0j for j in range(1, n + 1)])
        rhs.append(-b[k])
    row = [b[n - j] if n - j >= 1 else 0j for j in range(1, n)] + [-h_inf]
    mat.append(row)
    rhs.append(-b[n])
    q = [1.0 + 0j] + _solve_complex(mat, rhs)
    pc = [
        sum(q[j] * (b[k - j] if k - j >= 1 else 0j) for j in range(0, k + 1))
        for k in range(1, n + 1)
    ]
    return pc, q


def riccati_pade(a: _Complex, t: float, params: RoughHestonParams, order: int = 3) -> complex:
    """Rational approximation of ``h(a, t)``; see :func:`riccati_pade_coefficients`."""
    tt = _check_time(t)
    if 0.5 * (-(complex(a) ** 2) - 1j * complex(a)) == 0:  # u = 0 or -i: h ≡ 0
        return 0j
    pc, q = riccati_pade_coefficients(a, params, order)
    x = tt**params.alpha
    num = sum(p * x ** (k + 1) for k, p in enumerate(pc))
    den = sum(c * x**k for k, c in enumerate(q))
    return num / den


def _pade_integrals(
    a: complex, t: float, params: RoughHestonParams, order: int
) -> tuple[complex, complex]:
    if 0.5 * (-a * a - 1j * a) == 0:  # u = 0 or -i: h ≡ 0 exactly, so φ = 1
        return 0j, 0j
    pc, q = riccati_pade_coefficients(a, params, order)
    alpha = params.alpha

    def h(s: float) -> complex:
        if s <= 0.0:
            return 0j
        x = s**alpha
        return sum(p * x ** (k + 1) for k, p in enumerate(pc)) / sum(
            c * x**k for k, c in enumerate(q)
        )

    nodes, weights = gauss_legendre(24)

    def composite(f, lo: float, hi: float, panels: int) -> complex:
        tot = 0j
        width = (hi - lo) / panels
        for i in range(panels):
            c0 = lo + i * width
            for xn, wn in zip(nodes, weights, strict=True):
                tot += 0.5 * width * wn * f(c0 + 0.5 * width * (xn + 1.0))
        return tot

    # I¹h: substitute s = t v^{1/α} (h ~ s^α is smooth in v = (s/t)^α).
    def f1(v: float) -> complex:
        s = t * v ** (1.0 / alpha)
        return h(s) * t * (1.0 / alpha) * v ** (1.0 / alpha - 1.0)

    i1 = composite(f1, 0.0, 1.0, 4)
    beta = 1.0 - alpha
    if beta == 0.0:
        return i1, h(t)

    # I^β h(t) = 1/(Γ(β) β) ∫_0^{t^β} h(t − y^{1/β}) dy.
    def f2(y: float) -> complex:
        return h(t - y ** (1.0 / beta))

    ia = composite(f2, 0.0, t**beta, 4) / (math.gamma(beta) * beta)
    return i1, ia


# ----------------------------------------------------------------------------- pricing


def _check_kind(kind: str) -> None:
    if kind not in ("call", "put"):
        raise ValueError("kind must be 'call' or 'put'")


def rough_heston_prices(
    s: float,
    strikes: Sequence[float],
    t: float,
    r: float,
    q: float,
    params: RoughHestonParams,
    kind: str = "call",
    *,
    steps: int = 100,
    u_max: float = 200.0,
    panels: int = 10,
    nodes: int = 16,
    method: str = "adams",
    pade_order: int = 3,
    scheme: str = "implicit",
) -> list[float]:
    """European option prices under rough Heston by the Lewis (2001) Fourier integral.

    ``s`` spot, ``strikes`` list, ``t`` years, ``r`` / ``q`` continuous rate / dividend yield.
    The integral over ``[0, u_max]`` uses ``panels × nodes`` Gauss–Legendre points on
    quadratically spaced panels; one characteristic-function evaluation per node serves every
    strike.  Puts by parity.  ``scheme`` is passed to :func:`fractional_riccati`; the default
    ``"implicit"`` is stable at the large ``u`` the slowly decaying integrand needs, and the
    explicit ``"adams"`` predictor may overflow there (raising ``ValueError``).
    """
    _check_kind(kind)
    if s <= 0.0 or not math.isfinite(s):
        raise ValueError("s must be positive and finite")
    ks = [float(k) for k in strikes]
    if not ks or any(k <= 0.0 or not math.isfinite(k) for k in ks):
        raise ValueError("strikes must be positive and finite")
    tt = _check_time(t)
    if u_max <= 0.0 or panels < 1 or nodes < 2:
        raise ValueError("u_max > 0, panels >= 1 and nodes >= 2 required")
    xs, ws = gauss_legendre(nodes)
    grid: list[tuple[float, float]] = []
    for i in range(panels):  # quadratically spaced panels: fine near 0, wide in the tail
        lo, hi = u_max * (i / panels) ** 2, u_max * ((i + 1) / panels) ** 2
        width = hi - lo
        for xn, wn in zip(xs, ws, strict=True):
            grid.append((lo + 0.5 * width * (xn + 1.0), 0.5 * width * wn))
    phis = [
        rough_heston_cf(
            u - 0.5j, tt, params, steps=steps, method=method, pade_order=pade_order, scheme=scheme
        )
        for u, _ in grid
    ]
    fwd = s * math.exp((r - q) * tt)
    disc = math.exp(-r * tt)
    out = []
    for strike in ks:
        k = math.log(fwd / strike)
        integral = math.fsum(
            w * (cmath.exp(1j * u * k) * phi).real / (u * u + 0.25)
            for (u, w), phi in zip(grid, phis, strict=True)
        )
        call = disc * (fwd - math.sqrt(fwd * strike) * integral / math.pi)
        if kind == "call":
            out.append(call)
        else:
            out.append(call - s * math.exp(-q * tt) + strike * disc)
    return out


def rough_heston_price(
    s: float,
    k: float,
    t: float,
    r: float,
    q: float,
    params: RoughHestonParams,
    kind: str = "call",
    *,
    steps: int = 100,
    u_max: float = 200.0,
    panels: int = 10,
    nodes: int = 16,
    method: str = "adams",
    pade_order: int = 3,
    scheme: str = "implicit",
) -> float:
    """Single-strike :func:`rough_heston_prices`."""
    return rough_heston_prices(
        s,
        [k],
        t,
        r,
        q,
        params,
        kind,
        steps=steps,
        u_max=u_max,
        panels=panels,
        nodes=nodes,
        method=method,
        pade_order=pade_order,
        scheme=scheme,
    )[0]


def rough_heston_implied_vols(
    s: float,
    strikes: Sequence[float],
    t: float,
    r: float,
    q: float,
    params: RoughHestonParams,
    *,
    steps: int = 100,
    u_max: float = 200.0,
    panels: int = 10,
    nodes: int = 16,
    method: str = "adams",
    pade_order: int = 3,
    scheme: str = "implicit",
) -> list[float]:
    """Black–Scholes implied volatilities of rough Heston prices (OTM options per strike).

    Uses puts below the forward and calls above it for accuracy, then
    ``derivatives.pricing.implied_vol``.  The keywords are those of :func:`rough_heston_prices`.
    """
    t = _check_time(t)
    fwd = s * math.exp((r - q) * t)
    vols = []
    for strike in strikes:
        kind = "put" if strike < fwd else "call"
        price = rough_heston_prices(
            s,
            [strike],
            t,
            r,
            q,
            params,
            kind,
            steps=steps,
            u_max=u_max,
            panels=panels,
            nodes=nodes,
            method=method,
            pade_order=pade_order,
            scheme=scheme,
        )[0]
        vols.append(implied_vol(price, s, strike, t, r, q, kind))
    return vols


__all__ = [
    "RoughHestonParams",
    "fractional_riccati",
    "riccati_pade",
    "riccati_pade_coefficients",
    "riccati_series",
    "rough_heston_cf",
    "rough_heston_implied_vols",
    "rough_heston_price",
    "rough_heston_prices",
]
