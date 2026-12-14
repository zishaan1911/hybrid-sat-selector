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
from .core import FEATURES, Slot, schedule_costs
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


SHARES = (0.0, 0.3, 0.5, 0.7, 1.0)


def share_costs(ctx: Context, idx: np.ndarray, presolve: float) -> np.ndarray:
    """Inner-CV cost of every share: (len(SHARES), len(idx)), columns in inner-fold order.

    Cached on the context: AutoCommittee, its 1-SE variant and AutoSteps[joint] on the
    same fold share one computation.
    """
    key = ("share_costs", np.asarray(idx, dtype=int).tobytes(), presolve)
    if key in ctx._cache:
        return ctx._cache[key]
    blocks = []
    for tr, te in ctx.inner_splits(idx):
        rows = idx[te]
        inner = Committee(presolve=presolve).fit(ctx, idx[tr])
        block = np.empty((len(SHARES), len(rows)))
        for s, share in enumerate(SHARES):
            inner.share = share
            block[s], _ = schedule_costs(
                ctx.scenario.runtime,
                ctx.scenario.solved,
                inner.plan(rows),
                rows,
                ctx.cutoff,
                ctx.feature_cost,
                ctx.k,
            )
        blocks.append(block)
    ctx.release([idx[tr] for tr, _ in ctx.inner_splits(idx)])
    ctx._cache[key] = np.concatenate(blocks, axis=1)
    return ctx._cache[key]


def choose(costs: np.ndarray, default: int, rule: str) -> int:
    """Row of ``costs`` (options x instances) with the lowest mean cost.

    rule 'min' takes it outright. Rule '1se' (Breiman's one-standard-error rule) keeps
    ``default`` unless the best option beats it by more than the standard error of their
    paired per-instance difference, so a noisy inner estimate cannot move the decision.
    """
    best = int(costs.mean(axis=1).argmin())
    if rule == "1se" and best != default:
        d = costs[default] - costs[best]
        if d.mean() <= d.std(ddof=1) / np.sqrt(len(d)):
            return default
    return best


class AutoCommittee(Committee):
    """`Committee` with its time share chosen per scenario by inner cross-validation.

    The share ranges over {0, 0.3, 0.5, 0.7, 1}: 1 runs the forest's pick alone, 0 hands
    the instance to SATzilla-2012's pick, and values between hedge across the two. Which
    model to trust on disagreements differs between scenarios (E12: the forest on SAT18
    with families held out, the pairwise vote on INDU with cheap probing), so it is learnt
    on the training fold, with inner folds family-grouped when families are held out.
    ``rule='1se'`` keeps the forest (share 1) unless another share is better by more than
    one standard error.
    """

    SHARES = SHARES

    def __init__(self, presolve: float = 100.0, rule: str = "min") -> None:
        super().__init__(presolve=presolve, share=0.5)
        self.rule = rule
        pre = f"Presolve{presolve:g}+" if presolve else ""
        self.name = f"{pre}AutoCommittee" + ("[1se]" if rule == "1se" else "")

    def fit(self, ctx: Context, idx: np.ndarray) -> AutoCommittee:
        idx = np.asarray(idx, dtype=int)
        costs = share_costs(ctx, idx, self.presolve)
        self.scores_ = dict(zip(SHARES, costs.mean(axis=1).tolist(), strict=True))
        self.share = SHARES[choose(costs, SHARES.index(1.0), self.rule)]
        return super().fit(ctx, idx)
