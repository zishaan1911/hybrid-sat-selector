"""Cost-aware probing: choose which ASlib feature steps to compute, by inner CV.

Probing is not free, and on industrial instances it is the largest overhead a selector
pays (SAT03-16_INDU: 170 s per instance on average with every step, up to 8,136 s; E12
found its cheap tud_* steps, 11 s, select *better* than all 16 steps). Which steps are
worth their cost is scenario-specific, so it is chosen, not fixed:

* steps are ordered by their mean recorded cost on the training fold;
* candidates are the cheapest 1, 2, 4, 8, ... steps (each closed under the steps they
  require) plus all of them;
* each candidate is scored by inner cross-validation (family-grouped when families are
  held out) of the evaluator pipeline, with probing charged at that candidate's own
  recorded cost; the cheapest-scoring candidate is kept.

The chosen subset's per-instance cost is written into the plan's FEATURES slot, so the
simulator charges exactly what was probed.
"""

from __future__ import annotations

import numpy as np

from .core import FEATURES, Slot, schedule_costs
from .methods import Context, ForestSchedule, Select, step_closure


def _with_cost(plans: list[list[Slot]], cost: np.ndarray) -> list[list[Slot]]:
    """Replace each plan's FEATURES slot budget with that instance's probing cost."""
    out = []
    for plan, c in zip(plans, cost, strict=True):
        out.append([(a, max(float(c), 1e-9)) if a == FEATURES else (a, b) for a, b in plan])
    return out


class AutoSteps:
    """Feature-step subset by inner CV, then a final pipeline on that subset.

    ``final``: 'select' (Presolve+Select(forest)), 'sched' (Presolve+ForestSched[par]),
    'committee' (Presolve+Committee) or 'autocommittee' (Presolve+AutoCommittee). The subset is always chosen with the fast
    Presolve+Select(forest) evaluator, so the choice does not depend on the final step.
    """

    def __init__(self, final: str = "select", presolve: float = 100.0) -> None:
        self.final, self.presolve = final, presolve
        self.name = f"AutoSteps[{final}]"

    # Sub-contexts and the subset choice live in the parent context's cache, so every
    # AutoSteps variant on the same fold shares one inner-CV pass and its forests.
    @staticmethod
    def _context(ctx: Context, steps: tuple[str, ...] | None) -> Context:
        if steps is None:
            return ctx
        key = ("autosteps_ctx", steps)
        if key not in ctx._cache:
            ctx._cache[key] = Context(
                ctx.scenario, ctx.grouped, k=ctx.k, feature_steps=steps, seed=ctx.seed
            )
        return ctx._cache[key]

    def _candidates(self, ctx: Context, idx: np.ndarray) -> list[tuple[str, ...] | None]:
        sc = ctx.scenario
        if sc.feature_costs is None or len(sc.feature_costs.columns) < 2:
            return [None]
        mean = sc.feature_costs.iloc[idx].mean(axis=0, skipna=True).fillna(0.0)
        order = list(mean.sort_values().index)
        sizes, k = [], 1
        while k < len(order):
            sizes.append(k)
            k *= 2
        out: list[tuple[str, ...] | None] = []
        seen = set()
        for k in sizes:
            closed = tuple(sorted(step_closure(sc, tuple(order[:k]))))
            if closed not in seen and len(closed) < len(order):
                seen.add(closed)
                out.append(closed)
        return [*out, None]

    def _final(self, sub: Context):
        if self.final == "select":
            return Select("forest", presolve=self.presolve)
        if self.final == "sched":
            return ForestSchedule(presolve=self.presolve, objective="par")
        from .hedge import AutoCommittee, Committee

        if self.final == "autocommittee":
            return AutoCommittee(presolve=self.presolve)
        return Committee(presolve=self.presolve)

    def _choose(self, ctx: Context, idx: np.ndarray) -> tuple[tuple[str, ...] | None, dict]:
        key = ("autosteps_choice", idx.tobytes(), self.presolve)
        if key in ctx._cache:
            return ctx._cache[key]
        cands = self._candidates(ctx, idx)
        totals = np.zeros(len(cands))
        if len(cands) > 1:
            for tr, te in ctx.inner_splits(idx):
                rows = idx[te]
                for c, steps in enumerate(cands):
                    sub = self._context(ctx, steps)
                    m = Select("forest", presolve=self.presolve).fit(sub, idx[tr])
                    cost, _ = schedule_costs(
                        ctx.scenario.runtime,
                        ctx.scenario.solved,
                        m.plan(rows),
                        rows,
                        ctx.cutoff,
                        sub.feature_cost,
                        ctx.k,
                    )
                    totals[c] += cost.sum()
        inner_train = [idx[tr] for tr, _ in ctx.inner_splits(idx)]
        for steps in cands:
            self._context(ctx, steps).release(inner_train)
        scores = {
            "all" if c is None else "+".join(c): float(t / len(idx))
            for c, t in zip(cands, totals, strict=True)
        }
        ctx._cache[key] = (cands[int(totals.argmin())], scores)
        return ctx._cache[key]

    def fit(self, ctx: Context, idx: np.ndarray) -> AutoSteps:
        idx = np.asarray(idx, dtype=int)
        self.ctx = ctx
        self.steps_, self.scores_ = self._choose(ctx, idx)
        self.sub_ = self._context(ctx, self.steps_)
        self.model_ = self._final(self.sub_).fit(self.sub_, idx)
        return self

    def plan(self, rows: np.ndarray) -> list[list[Slot]]:
        return _with_cost(self.model_.plan(rows), self.sub_.feature_cost[rows])
