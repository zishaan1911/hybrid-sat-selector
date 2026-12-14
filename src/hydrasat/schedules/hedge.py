"""Disagreement hedging: let two different selectors vote, and share time when they split.

Two selectors with different inductive biases — the forest-similarity regressor (robust
on unseen families, E12) and SATzilla-2012's cost-sensitive pairwise voting (strongest on
familiar ones) — are run side by side after probing:

* if they pick the same solver, that solver gets the rest of the cutoff (no cost);
* if they disagree, both get a slice: the one the forest predicts to be faster runs
  first for ``share`` of the remaining time, then the other runs for the rest.

Disagreement is the uncertainty signal. It needs no calibration and costs nothing when
the models agree, and on families neither model has seen it should rise — which is when
committing to a single guess is most expensive. An optional static pre-schedule before
probing (the presolve hedge) is kept as in `Select`.
"""

from __future__ import annotations

import numpy as np

from .competitors import Satzilla12
from .core import FEATURES, Slot
from .methods import Context, Select, presolver, weighted_stats


class Committee:
    def __init__(self, presolve: float = 100.0, share: float = 0.5) -> None:
        self.presolve, self.share = presolve, share
        pre = f"Presolve{presolve:g}+" if presolve else ""
        self.name = f"{pre}Committee(share={share:g})"

    def fit(self, ctx: Context, idx: np.ndarray) -> Committee:
        self.ctx = ctx
        self.pre_ = presolver(ctx, idx, self.presolve)
        self.forest_ = Select("forest").fit(ctx, idx)
        self.pairwise_ = Satzilla12().fit(ctx, idx)
        return self

    def plan(self, rows: np.ndarray) -> list[list[Slot]]:
        ctx = self.ctx
        a = self.forest_.choices(rows)
        b = np.array([p[-1][0] for p in self.pairwise_.plan(rows)])
        forest = self.forest_.forest_
        mean, _ = weighted_stats(ctx, forest, forest.weights(ctx, rows))
        pre_time = sum(t for _, t in self.pre_)
        self.disagree_ = a != b
        out = []
        for j, row in enumerate(rows):
            head = [*self.pre_, (FEATURES, 0.0)]
            if a[j] == b[j] or not ctx.has_features[row]:
                out.append([*head, (int(a[j]), ctx.cutoff)])
                continue
            first, second = (a[j], b[j]) if mean[j, a[j]] <= mean[j, b[j]] else (b[j], a[j])
            left = max(ctx.cutoff - pre_time - ctx.feature_cost[row], 1.0)
            out.append([*head, (int(first), self.share * left), (int(second), ctx.cutoff)])
        return out
