import numpy as np

from hydrasat.schedules.core import FEATURES, greedy_schedule, run_schedule, schedule_costs


def test_first_slot_that_finishes_inside_its_budget_wins():
    runtime = np.array([30.0, 4.0, 100.0])
    solved = np.array([True, True, True])
    # Solver 0 gets 10 s (not enough), then solver 1 finishes after 4 s more.
    assert run_schedule(runtime, solved, [(0, 10.0), (1, 50.0)], cutoff=1000) == (True, 14.0)


def test_no_resume_a_restarted_solver_starts_from_zero():
    runtime = np.array([30.0])
    solved = np.array([True])
    # 20 s + 20 s of the same solver, separated by a restart, never reaches 30 s.
    ok, elapsed = run_schedule(runtime, solved, [(0, 20.0), (FEATURES, 0.0), (0, 20.0)], cutoff=1000)
    assert not ok and elapsed == 40.0


def test_features_are_charged_and_can_push_a_solve_past_the_cutoff():
    runtime = np.array([90.0])
    solved = np.array([True])
    assert run_schedule(runtime, solved, [(FEATURES, 0.0), (0, 100.0)], cutoff=100, feature_cost=5) == (True, 95.0)
    ok, elapsed = run_schedule(runtime, solved, [(FEATURES, 0.0), (0, 100.0)], cutoff=100, feature_cost=20)
    assert not ok and elapsed == 100.0


def test_unsolved_status_never_counts_even_with_a_short_runtime():
    runtime = np.array([1.0])
    solved = np.array([False])
    assert not run_schedule(runtime, solved, [(0, 100.0)], cutoff=100)[0]


def test_schedule_costs_uses_par10():
    runtime = np.array([[5.0, np.nan], [np.nan, np.nan]])
    solved = np.array([[True, False], [False, False]])
    cost, hit = schedule_costs(runtime, solved, [[(0, 10.0)], [(0, 10.0)]], np.array([0, 1]), cutoff=10)
    assert list(hit) == [True, False]
    assert list(cost) == [5.0, 100.0]


def test_greedy_prefers_cheap_probes_that_solve_many():
    inf = np.inf
    # Solver 0 solves three scenarios in 1 s; solver 1 solves the fourth in 100 s.
    times = np.array([[1, inf], [1, inf], [1, inf], [inf, 100]], dtype=float)
    plan = greedy_schedule(times, budget=1000, grid=(1, 10, 100, 1000))
    assert plan[0] == (0, 1)
    assert plan[1][0] == 1
    assert sum(b for _, b in plan) <= 1000 + 1e-9


def test_greedy_respects_allowed_set_and_weights():
    times = np.array([[1.0, 2.0], [50.0, 2.0]])
    assert {a for a, _ in greedy_schedule(times, allowed=[1], budget=10)} == {1}
    # All the weight on scenario 1: solver 1 alone is the right answer.
    plan = greedy_schedule(times, budget=10, weights=np.array([0.0, 1.0]), grid=(1, 2, 10))
    assert plan[0][0] == 1


def test_best_schedule_falls_back_to_selection_when_hedging_does_not_pay():
    from hydrasat.schedules.core import best_schedule, expected_cost

    inf = np.inf
    # Solver 0 solves everything in 3000 s; ratio greedy would chase solver 1's quick wins
    # and leave too little time for the rest.
    times = np.array([[3000, 1], [3000, 1], [3000, inf], [3000, inf], [3000, inf]], dtype=float)
    plan = best_schedule(times, budget=5000, cutoff=5000)
    assert expected_cost(plan, times, None, 5000) <= expected_cost([(0, 5000)], times, None, 5000)
    assert expected_cost(plan, times, None, 5000) < 10 * 5000


def test_explicit_probing_cost_on_the_features_slot_overrides_the_default():
    runtime = np.array([50.0])
    solved = np.array([True])
    # Default: full probing (30 s); explicit: a cheap subset that cost 2 s.
    assert run_schedule(runtime, solved, [(FEATURES, 0.0), (0, 100.0)], 1000, feature_cost=30) == (True, 80.0)
    assert run_schedule(runtime, solved, [(FEATURES, 2.0), (0, 100.0)], 1000, feature_cost=30) == (True, 52.0)


def test_one_standard_error_rule_keeps_the_default_unless_the_gain_is_clear():
    from hydrasat.schedules.hedge import choose

    rng = np.random.default_rng(0)
    base = rng.uniform(0, 100, 200)
    noise = rng.normal(0, 30, 200)
    noisy = np.vstack([base, base - 1 + noise - noise.mean()])  # gain of exactly 1, SE ~2
    clear = np.vstack([base, base - 20])  # large, consistent gain
    assert choose(noisy, default=0, rule="min") == 1
    assert choose(noisy, default=0, rule="1se") == 0
    assert choose(clear, default=0, rule="1se") == 1
