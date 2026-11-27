"""Search spaces and non-adaptive samplers: encoding, conditions, determinism, coverage."""

from __future__ import annotations

import math
import random

import pytest

from vietquant.research.search import (
    Categorical,
    Float,
    Int,
    LatinHypercubeSampler,
    RandomSampler,
    SearchError,
    Space,
    compile_expression,
    make_sampler,
)


def test_dimension_round_trips_and_rejects_bad_bounds() -> None:
    i = Int(5, 50, step=5)
    assert i.levels() == list(range(5, 51, 5))
    assert [i.from_unit(u) for u in (0.0, 0.5, 0.999999)] == [5, 30, 50]
    assert all(i.from_unit(i.to_unit(v)) == v for v in i.levels())
    f = Float(1e-4, 1.0, log=True)
    assert math.isclose(f.from_unit(0.5), 1e-2, rel_tol=1e-9)
    assert math.isclose(f.from_unit(f.to_unit(0.03)), 0.03, rel_tol=1e-9)
    assert Float(0.0, 1.0, step=0.25).levels() == [0.0, 0.25, 0.5, 0.75, 1.0]
    c = Categorical(["a", "b", "c"])
    assert [c.from_unit(u) for u in (0.0, 0.4, 0.99)] == ["a", "b", "c"]
    for bad in (
        lambda: Int(5, 1),
        lambda: Int(0, 5, log=True),
        lambda: Float(2.0, 1.0),
        lambda: Float(-1.0, 1.0, log=True),
        lambda: Categorical([]),
    ):
        with pytest.raises(SearchError):
            bad()


def test_log_int_is_log_uniform() -> None:
    dim = Int(1, 1000, log=True)
    rng = random.Random(0)
    draws = [dim.from_unit(rng.random()) for _ in range(6000)]
    below_31 = sum(d <= 31 for d in draws) / len(draws)  # log10(32)/3 of the mass
    assert abs(below_31 - math.log(32) / math.log(1001)) < 0.03


def test_condition_filters_the_exact_cartesian_subset() -> None:
    n = 12
    space = Space(
        {"fast": Int(1, n), "slow": Int(1, n)},
        conditions=["fast < slow"],
    )
    pairs = space.grid()
    assert len(pairs) == n * (n - 1) // 2  # C(n, 2), closed form
    assert all(p["fast"] < p["slow"] for p in pairs)
    # callable condition and (a, op, b) pair give the same subset
    other = Space(
        {"fast": Int(1, n), "slow": Int(1, n)}, conditions=[lambda p: p["fast"] < p["slow"]]
    )
    paired = Space({"fast": Int(1, n), "slow": Int(1, n)}, pairs=[("fast", "<", "slow")])
    assert other.grid() == pairs == paired.grid()
    # random draws respect the condition too
    rng = random.Random(3)
    for _ in range(200):
        p = space.draw(rng)
        assert p["fast"] < p["slow"]


def test_derived_parameters_tie_two_values_together() -> None:
    space = Space({"fast": Int(2, 10)}, derived={"slow": "fast * 3", "gap": lambda p: p["fast"]})
    assert [p["slow"] for p in space.grid()] == [3 * f for f in range(2, 11)]
    assert space.draw(random.Random(0)).keys() == {"fast", "slow", "gap"}
    with pytest.raises(SearchError):
        Space({"a": Int(1, 2)}, derived={"a": "1"})


def test_expressions_are_whitelisted() -> None:
    check = compile_expression("fast < slow and abs(fast - slow) >= 2", ["fast", "slow"])
    assert check({"fast": 1, "slow": 5}) and not check({"fast": 1, "slow": 2})
    for text in ("__import__('os')", "fast.real", "[x for x in y]", "lambda: 1", "fast[0]"):
        with pytest.raises(SearchError):
            compile_expression(text)
    with pytest.raises(SearchError):
        compile_expression("fast < nope", ["fast"])
    with pytest.raises(SearchError, match="no feasible"):
        Space({"a": Int(1, 3)}, conditions=["a > 5"], max_tries=20).draw(random.Random(0))


def test_space_from_json_spec() -> None:
    space = Space.from_spec(
        {
            "params": {
                "fast": {"type": "int", "low": 3, "high": 30},
                "lr": {"type": "float", "min": 1e-3, "max": 1.0, "log": True},
                "mode": ["a", "b"],
            },
            "conditions": ["fast < 20"],
            "derived": {"slow": "fast * 2"},
        }
    )
    assert space.names == ("fast", "lr", "mode") and space.size is None
    assert all(p["fast"] < 20 for p in (space.draw(random.Random(i)) for i in range(30)))
    with pytest.raises(SearchError):
        Space.from_spec({"x": {"type": "weird", "low": 0, "high": 1}})


def _run(sampler_name: str, seed: int, n: int = 40) -> list[dict]:
    space = Space({"x": Float(0, 1), "k": Int(1, 9), "c": ["u", "v", "w"]})
    sampler = make_sampler(sampler_name)
    sampler.setup(space, n, seed)
    return [s.params for s in sampler.ask(n)]


@pytest.mark.parametrize("name", ["random", "lhs"])
def test_samplers_are_deterministic_and_seed_sensitive(name: str) -> None:
    assert _run(name, 7) == _run(name, 7)
    assert _run(name, 7) != _run(name, 8)


def test_random_chunking_does_not_change_the_sequence() -> None:
    space = Space({"x": Float(0, 1), "k": Int(1, 9)})
    whole = RandomSampler()
    whole.setup(space, 30, 5)
    all_at_once = whole.ask(30)
    chunked = RandomSampler()
    chunked.setup(space, 30, 5)
    pieces = [s for _ in range(6) for s in chunked.ask(5)]
    assert all_at_once == pieces


def test_latin_hypercube_has_one_point_per_stratum_in_every_dimension() -> None:
    n = 50
    space = Space({"a": Float(0, 10), "b": Float(-1, 1), "c": Float(1e-3, 1e3, log=True)})
    sampler = LatinHypercubeSampler()
    sampler.setup(space, n, 11)
    points = [s.params for s in sampler.ask(n)]
    assert len(points) == n
    for name in space.names:
        strata = sorted(int(space.dims[name].to_unit(p[name]) * n) for p in points)
        assert strata == list(range(n))


def test_lhs_covers_better_than_random() -> None:
    """Statistical (fixed seed): LHS has far smaller 1-D gaps than iid draws."""
    n = 40
    space = Space({"x": Float(0, 1)})

    def max_gap(points: list[dict]) -> float:
        xs = sorted([0.0, 1.0] + [p["x"] for p in points])
        return max(b - a for a, b in zip(xs, xs[1:], strict=False))

    lhs, rnd = LatinHypercubeSampler(), RandomSampler()
    lhs.setup(space, n, 1)
    rnd.setup(space, n, 1)
    assert max_gap([s.params for s in lhs.ask(n)]) < 2.0 / n
    assert max_gap([s.params for s in rnd.ask(n)]) > 2.0 / n


def test_grid_sampler_order_exhaustion_and_shuffle() -> None:
    space = Space({"a": Int(1, 3), "b": ["x", "y"]})
    grid = make_sampler("grid")
    grid.setup(space, 100, 0)
    got = [s.params for s in grid.ask(100)]
    assert got == [{"a": a, "b": b} for a in (1, 2, 3) for b in ("x", "y")]  # first key slowest
    assert grid.ask(10) == []
    shuffled = make_sampler({"name": "grid", "shuffle": True})
    shuffled.setup(space, 100, 4)
    mixed = [s.params for s in shuffled.ask(100)]
    assert mixed != got and sorted(map(str, mixed)) == sorted(map(str, got))
    with pytest.raises(SearchError):
        Space({"x": Float(0, 1)}).grid(points=0)


def test_make_sampler_rejects_unknown_names_and_options() -> None:
    with pytest.raises(SearchError, match="unknown sampler"):
        make_sampler("annealing")
    with pytest.raises(SearchError, match="invalid options"):
        make_sampler({"name": "tpe", "nope": 1})
