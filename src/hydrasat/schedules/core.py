"""Solver schedules: simulate them exactly on ASlib data, and build them greedily.

A *schedule* is an ordered list of slots ``(algorithm, budget)``. Each slot runs one
solver from scratch for at most ``budget`` seconds; the first slot whose solver finishes
inside its budget solves the instance. Nothing is resumed: a solver started again later
begins from zero, which is the conservative assumption 3S, SUNNY and ASAP also make, and
the only one ASlib's single recorded runtime per (instance, solver) supports exactly.

The pseudo-algorithm ``FEATURES`` is a slot that solves nothing and costs the instance's
recorded feature-extraction time. Putting it in the schedule is what makes cost
accounting honest: a pre-solver placed before it can finish an easy instance before any
probing is paid for, while a selector placed after it pays the probing on every instance
(including the ones where probing itself overruns the cutoff).

Scoring is PAR-k on the whole schedule: elapsed time when solved within the cutoff,
``k * cutoff`` otherwise.

`greedy_schedule` builds a schedule against a set of runtime *scenarios* (rows of a
matrix): the training instances' true runtimes for a static schedule, or a model's
sampled runtimes for one test instance. It is the ratio greedy for min-sum set cover —
repeatedly take the slot that newly solves the most scenarios per second spent — whose
expected-completion-time objective it approximates within a factor of 4 (Feige, Lovász &
Tetali 2004) in the unit-budget setting it generalises.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

FEATURES = -1
Slot = tuple[int, float]

# Budgets a slot may take: geometric, so short probes and long commitments are both
# representable without the optimiser having to search a continuum.
DEFAULT_GRID = (1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0, 200.0, 500.0, 1000.0, 2000.0, 5000.0)


def run_schedule(
    runtime: np.ndarray,
    solved: np.ndarray,
    slots: Sequence[Slot],
    cutoff: float,
    feature_cost: float = 0.0,
) -> tuple[bool, float]:
    """(solved, elapsed seconds) of one schedule on one instance.

    ``runtime``/``solved`` are the instance's rows over algorithms. Elapsed time is capped
    at the cutoff, and a solve that would finish after the cutoff does not count.
    """
    elapsed = 0.0
    for algorithm, budget in slots:
        if elapsed >= cutoff:
            break
        if algorithm == FEATURES:
            # A positive budget on the FEATURES slot is an explicit probing cost (a plan
            # that probes only some feature steps); 0 means "the scenario's full probing".
            elapsed += budget if budget > 0 else feature_cost
            continue
        allowed = min(budget, cutoff - elapsed)
        took = runtime[algorithm]
        if solved[algorithm] and np.isfinite(took) and took <= allowed:
            return True, elapsed + float(took)
        elapsed += allowed
    return False, min(elapsed, cutoff)


def schedule_costs(
    runtime: np.ndarray,
    solved: np.ndarray,
    plans: Sequence[Sequence[Slot]],
    rows: np.ndarray,
    cutoff: float,
    feature_cost: np.ndarray | None = None,
    k: int = 10,
) -> tuple[np.ndarray, np.ndarray]:
    """PAR-k cost and solved flag of ``plans[j]`` on instance ``rows[j]``."""
    cost = np.empty(len(rows))
    hit = np.zeros(len(rows), dtype=bool)
    for j, (row, plan) in enumerate(zip(rows, plans, strict=True)):
        fc = 0.0 if feature_cost is None else float(feature_cost[row])
        ok, elapsed = run_schedule(runtime[row], solved[row], plan, cutoff, fc)
        hit[j] = ok
        cost[j] = elapsed if ok else k * cutoff
    return cost, hit


def scenario_times(runtime: np.ndarray, solved: np.ndarray, cutoff: float) -> np.ndarray:
    """Runtimes with every unsolved or missing run set to +inf (never finishes)."""
    times = np.where(solved & np.isfinite(runtime), runtime, np.inf)
    return np.where(times <= cutoff, times, np.inf)


def greedy_schedule(
    times: np.ndarray,
    allowed: Sequence[int] | None = None,
    budget: float = 5000.0,
    grid: Sequence[float] = DEFAULT_GRID,
    weights: np.ndarray | None = None,
    finish: bool = True,
) -> list[Slot]:
    """Ratio-greedy schedule over scenarios ``times`` (n_scenarios, n_algorithms).

    Each step adds the slot (a, b) maximising newly-solved weight per second, among
    algorithms in ``allowed`` and budgets that fit what is left of ``budget``. When no slot
    solves anything new, and ``finish`` is set, the remaining time goes to the allowed
    algorithm that solves the most remaining scenarios in it — so a schedule never ends
    with idle time while some candidate could still win.
    """
    n, n_alg = times.shape
    allowed = list(range(n_alg)) if allowed is None else list(allowed)
    w = np.ones(n) if weights is None else np.asarray(weights, dtype=float)
    open_ = np.ones(n, dtype=bool)
    slots: list[Slot] = []
    left = float(budget)
    grid = sorted(b for b in grid if b > 0)
    sub = times[:, allowed]

    while left > 1e-9 and open_.any():
        best_ratio, best = 0.0, None
        for b in grid:
            b = min(b, left)
            gains = (w[open_, None] * (sub[open_] <= b)).sum(axis=0)
            j = int(gains.argmax())
            if gains[j] > 0 and gains[j] / b > best_ratio:
                best_ratio, best = gains[j] / b, (allowed[j], b)
            if b >= left:
                break
        if best is None:
            break
        a, b = best
        slots.append((a, b))
        open_ &= ~(times[:, a] <= b)
        left -= b

    if finish and left > 1e-9:
        gains = (
            (w[open_, None] * (sub[open_] <= left)).sum(axis=0)
            if open_.any()
            else np.zeros(len(allowed))
        )
        # Break ties (including "nothing left to win") by most scenarios solved overall.
        overall = (w[:, None] * np.isfinite(sub)).sum(axis=0)
        order = np.lexsort((-overall, -gains))
        slots.append((allowed[int(order[0])], left))
    return _merge(slots)


def expected_cost(
    plan: Sequence[Slot], times: np.ndarray, weights: np.ndarray | None, cutoff: float, k: int = 10
) -> float:
    """Weighted mean PAR-k of ``plan`` over runtime scenarios (rows of ``times``)."""
    n = times.shape[0]
    w = np.ones(n) if weights is None else np.asarray(weights, dtype=float)
    cost = np.full(n, float(k) * cutoff)
    open_ = np.ones(n, dtype=bool)
    elapsed = 0.0
    for a, b in plan:
        if a == FEATURES or elapsed >= cutoff:
            continue
        b = min(b, cutoff - elapsed)
        hit = open_ & (times[:, a] <= b)
        cost[hit] = elapsed + times[hit, a]
        open_ &= ~hit
        elapsed += b
    return float((w * cost).sum() / max(w.sum(), 1e-12))


def best_schedule(
    times: np.ndarray,
    allowed: Sequence[int] | None = None,
    budget: float = 5000.0,
    weights: np.ndarray | None = None,
    cutoff: float | None = None,
    k: int = 10,
    grid: Sequence[float] = DEFAULT_GRID,
) -> list[Slot]:
    """Lowest expected PAR-k among the ratio-greedy schedule and every single-solver plan.

    Ratio greedy alone is the right rule for completion *time*, but PAR-k is dominated by
    the penalty for running out of budget, which makes it a budgeted coverage problem; for
    that, the classic guarantee (Khuller, Moss & Naor 1999) comes from taking the better of
    the ratio greedy and the best single element. Here the single elements are "give one
    solver the whole budget" — i.e. selection is always a candidate, and a schedule is only
    chosen when the weighted evidence says hedging pays.
    """
    cutoff = budget if cutoff is None else cutoff
    allowed = list(range(times.shape[1])) if allowed is None else list(allowed)
    candidates = [greedy_schedule(times, allowed, budget, grid, weights)]
    for min_slot in (50.0, 500.0):
        coarse = [b for b in grid if b >= min_slot]
        if coarse:
            candidates.append(greedy_schedule(times, allowed, budget, coarse, weights))
    candidates += [[(a, budget)] for a in allowed]
    scores = [expected_cost(p, times, weights, cutoff, k) for p in candidates]
    # Ties (e.g. no evidence at all) go to the simplest plan: fewest solvers.
    order = sorted(
        range(len(candidates)), key=lambda i: (round(scores[i], 6), schedule_size(candidates[i]))
    )
    return candidates[order[0]]


def _merge(slots: list[Slot]) -> list[Slot]:
    """Fold consecutive slots of the same solver into one (no restart in between)."""
    merged: list[Slot] = []
    for a, b in slots:
        if merged and merged[-1][0] == a:
            merged[-1] = (a, merged[-1][1] + b)
        else:
            merged.append((a, b))
    return merged


def schedule_size(plan: Sequence[Slot]) -> int:
    """Number of distinct solvers a plan runs."""
    return len({a for a, _ in plan if a != FEATURES})
