"""Finite-difference inventory HJB solver against the Cartea-Jaimungal closed form."""

from __future__ import annotations

import pytest

from vietquant.optimal.execution import CarteaJaimungalLiquidation
from vietquant.optimal.hjb import InventoryGrid, solve_inventory_hjb

K, PHI, ALPHA, B, MU = 1.0, 2.0, 5.0, 0.5, 0.8


def _cj_solve(
    problem: CarteaJaimungalLiquidation,
    mu: float,
    q_min: float,
    q_max: float,
    step: float,
    steps: int,
    bound: float,
    scheme: str = "implicit",
):
    """CJ HJB (Cartea-Jaimungal 2016, eq. 21 with nu = -u): reward -k u^2 + b q u."""
    return solve_inventory_hjb(
        grid=InventoryGrid(q_min, q_max, step),
        horizon=problem.horizon,
        steps=steps,
        reward=lambda t, q, u: -problem.k * u * u + problem.b * q * u,
        source=lambda t, q: problem.b * mu * q - problem.phi * q * q,
        terminal=lambda q: -problem.alpha * q * q,
        control_bounds=(-bound, bound),
        scheme=scheme,
    )


@pytest.fixture(scope="module")
def flow_solutions():
    problem = CarteaJaimungalLiquidation(K, PHI, ALPHA, 1.0, b=B)
    coarse = _cj_solve(problem, MU, -20.0, 20.0, 0.5, 40, 60.0)
    fine = _cj_solve(problem, MU, -20.0, 20.0, 0.25, 80, 60.0)
    return problem, coarse, fine


def test_hjb_matches_closed_form_with_order_flow(flow_solutions):
    """Value h(0, q) with permanent impact and constant flow: first-order upwind convergence.

    Reference: Cartea and Jaimungal (2016) closed form (``value``).  The scheme is first order in
    the grid step and time step, so the error halves under refinement and Richardson
    extrapolation 2 h(dq/2) - h(dq) reaches 0.5 % of the value.
    """
    problem, coarse, fine = flow_solutions
    for q in (-3.0, 2.0, 4.0):
        exact = problem.value(0.0, q, MU)
        e_coarse = abs(coarse.value(0, q) - exact)
        e_fine = abs(fine.value(0, q) - exact)
        assert 1.6 < e_coarse / e_fine < 2.6
        richardson = 2.0 * fine.value(0, q) - coarse.value(0, q)
        assert abs(richardson - exact) < 5e-3 * abs(exact)


def test_hjb_optimal_control_matches_closed_form_speed(flow_solutions):
    """The maximising u at t = 0 is minus the closed-form speed, up to discretisation error."""
    problem, _, fine = flow_solutions
    for q in (-3.0, 2.0, 4.0):
        nu = problem.order_flow_speed(0.0, q, lambda _u: MU)
        assert -fine.control(0, q) == pytest.approx(nu, rel=0.03, abs=0.06)


def test_hjb_no_flow_value_on_every_time_slice():
    """Without flow h(t, q) = (chi(t) - b/2) q^2 and the control tracks nu* = -chi q / k.

    Checked at ``t = 0`` and ``t = T/2`` after Richardson extrapolation of the two grids.
    """
    problem = CarteaJaimungalLiquidation(K, PHI, ALPHA, 1.0, b=0.0)
    coarse = _cj_solve(problem, 0.0, 0.0, 6.0, 0.5, 30, 60.0)
    fine = _cj_solve(problem, 0.0, 0.0, 6.0, 0.25, 60, 60.0)
    for frac in (0, 15):  # step indices on the coarse grid: t = 0 and t = T / 2
        for q in (1.5, 3.0, 5.0):
            exact = problem.value(coarse.times[frac], q)
            richardson = 2.0 * fine.value(2 * frac, q) - coarse.value(frac, q)
            assert richardson == pytest.approx(exact, rel=0.01)
    assert -fine.control(0, 4.0) == pytest.approx(problem.speed(0.0, 4.0), rel=0.05)


def test_hjb_explicit_scheme_converges_to_closed_form():
    """Explicit Euler with the CFL limit dt = dq / u_max: Richardson reaches 2 % of the value."""
    problem = CarteaJaimungalLiquidation(K, PHI, ALPHA, 1.0, b=0.0)
    coarse = _cj_solve(problem, 0.0, 0.0, 2.0, 0.2, 60, 12.0, scheme="explicit")
    fine = _cj_solve(problem, 0.0, 0.0, 2.0, 0.1, 120, 12.0, scheme="explicit")
    for q in (0.6, 1.0, 2.0):
        exact = problem.value(0.0, q)
        richardson = 2.0 * fine.value(0, q) - coarse.value(0, q)
        assert richardson == pytest.approx(exact, rel=0.02)
        assert abs(fine.value(0, q) - exact) < abs(coarse.value(0, q) - exact)


def test_hjb_pure_transport_is_exact():
    """h_t + max_{|u|<=1} u h_q = 0, h(T, q) = q on integer lots: h(0, q) = min(q + T, q_max)."""
    sol = solve_inventory_hjb(
        grid=InventoryGrid(0.0, 10.0, 1.0),
        horizon=4.0,
        steps=4,
        reward=lambda t, q, u: 0.0,
        terminal=lambda q: q,
        control_bounds=(-1.0, 1.0),
        scheme="explicit",
    )
    for q in range(11):
        assert sol.values[0][q] == pytest.approx(min(q + 4.0, 10.0), abs=1e-12)
    assert all(c >= 0.0 for c in sol.controls[0])  # always buy more inventory (terminal is q)


def test_hjb_state_constraint_at_inventory_floor():
    """Selling is impossible at q = q_min: the control at the lowest node is never negative."""
    problem = CarteaJaimungalLiquidation(K, PHI, ALPHA, 1.0, b=0.0)
    sol = _cj_solve(problem, 0.0, 0.0, 4.0, 0.5, 20, 30.0)
    assert all(row[0] >= 0.0 for row in sol.controls)
    assert all(row[-1] <= 0.0 for row in sol.controls)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"horizon": 0.0}, "horizon"),
        ({"steps": 0}, "steps"),
        ({"control_bounds": (1.0, 2.0)}, "control_bounds"),
        ({"control_bounds": (0.0, 0.0)}, "some trading"),
        ({"scheme": "crank"}, "scheme"),
        ({"scheme": "explicit", "steps": 2, "control_bounds": (-5.0, 5.0)}, "CFL"),
        ({"policy_tol": 0.0}, "policy_tol"),
    ],
)
def test_hjb_rejects_bad_arguments(kwargs, message):
    base = {
        "grid": InventoryGrid(0.0, 4.0, 1.0),
        "horizon": 1.0,
        "steps": 10,
        "reward": lambda t, q, u: -u * u,
        "terminal": lambda q: -q * q,
        "control_bounds": (-2.0, 2.0),
    }
    base.update(kwargs)
    with pytest.raises(ValueError, match=message):
        solve_inventory_hjb(**base)


@pytest.mark.parametrize(
    ("args", "message"),
    [((0.0, 1.0, 1.0), "multiple"), ((0.0, 4.0, 0.0), "positive"), ((0.0, 4.0, 1.5), "multiple")],
)
def test_inventory_grid_validation(args, message):
    with pytest.raises(ValueError, match=message):
        InventoryGrid(*args)


def test_solution_interpolation_bounds():
    sol = solve_inventory_hjb(
        grid=InventoryGrid(0.0, 4.0, 1.0),
        horizon=1.0,
        steps=5,
        reward=lambda t, q, u: -u * u,
        terminal=lambda q: -q * q,
        control_bounds=(-3.0, 3.0),
    )
    # terminal slice: linear interpolation of -q^2 between the nodes 2 and 3
    assert sol.value(5, 2.5) == pytest.approx(-6.5)
    with pytest.raises(ValueError, match="outside"):
        sol.value(0, 5.0)
