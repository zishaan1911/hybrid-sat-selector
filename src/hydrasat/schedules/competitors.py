"""Re-implementations of published algorithm-selection systems, on the schedule interface.

Each follows its paper's decision structure on this project's data and cost accounting
(feature probing charged as a `FEATURES` slot), so differences come from the method, not
from the harness. They are faithful in structure, simplified in tuning; the docstrings
say where.

* ``Isac``      Kadioglu et al. 2010: cluster instances in normalised feature space, run
                the best solver of the nearest cluster. (k-means with k ~ sqrt(n/2)
                instead of g-means.)
* ``ThreeS``    Kadioglu et al. 2011: a static pre-schedule over the first 10% of the
                cutoff, then k-NN selection (best mean PAR10 among the k nearest).
                (Greedy pre-schedule instead of the paper's integer program.)
* ``Satzilla12`` Xu et al. 2012: one cost-sensitive random-forest classifier per solver
                pair, weighted by the pair's cost difference, majority vote. Restricted to
                the ``top`` solvers by training marginal contribution, as SATzilla prunes
                its portfolio. (No pre-solvers or backup solver.)
"""

from __future__ import annotations

from itertools import combinations

import numpy as np
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

from .core import FEATURES, Slot
from .methods import Context, presolver, sbs_index


class _FeatureSpace:
    def _space(self, ctx: Context, idx: np.ndarray) -> np.ndarray:
        self.impute_ = SimpleImputer(strategy="median", keep_empty_features=True)
        self.scale_ = StandardScaler()
        return self.scale_.fit_transform(self.impute_.fit_transform(ctx.features[idx]))

    def _project(self, ctx: Context, rows: np.ndarray) -> np.ndarray:
        return self.scale_.transform(self.impute_.transform(ctx.features[rows]))


class Isac(_FeatureSpace):
    name = "ISAC"

    def fit(self, ctx: Context, idx: np.ndarray) -> Isac:
        self.ctx, idx = ctx, np.asarray(idx, dtype=int)
        self.sbs_ = sbs_index(ctx, idx)
        x = self._space(ctx, idx)
        k = max(2, int(np.sqrt(len(idx) / 2) + 0.5))
        self.km_ = KMeans(n_clusters=k, n_init=10, random_state=0).fit(x)
        self.best_ = np.full(k, self.sbs_)
        for c in range(k):
            members = idx[self.km_.labels_ == c]
            if len(members):
                self.best_[c] = int(ctx.cost[members].mean(axis=0).argmin())
        return self

    def plan(self, rows: np.ndarray) -> list[list[Slot]]:
        picks = self.best_[self.km_.predict(self._project(self.ctx, rows))]
        picks = np.where(self.ctx.has_features[rows], picks, self.sbs_)
        return [[(FEATURES, 0.0), (int(a), self.ctx.cutoff)] for a in picks]


class ThreeS(_FeatureSpace):
    name = "3S"

    def __init__(self, presolve_share: float = 0.1, k: int | None = None) -> None:
        self.presolve_share, self.k = presolve_share, k

    def fit(self, ctx: Context, idx: np.ndarray) -> ThreeS:
        self.ctx, self.idx_ = ctx, np.asarray(idx, dtype=int)
        self.sbs_ = sbs_index(ctx, idx)
        self.x_ = self._space(ctx, self.idx_)
        self.k_ = self.k or max(3, int(np.sqrt(len(self.idx_)) + 0.5))
        self.pre_ = presolver(ctx, self.idx_, self.presolve_share * ctx.cutoff)
        return self

    def plan(self, rows: np.ndarray) -> list[list[Slot]]:
        x = self._project(self.ctx, rows)
        out = []
        for j, row in enumerate(rows):
            if self.ctx.has_features[row]:
                near = self.idx_[np.argsort(((self.x_ - x[j]) ** 2).sum(axis=1))[: self.k_]]
                a = int(self.ctx.cost[near].mean(axis=0).argmin())
            else:
                a = self.sbs_
            out.append([*self.pre_, (FEATURES, 0.0), (a, self.ctx.cutoff)])
        return out


class Satzilla12(_FeatureSpace):
    def __init__(self, top: int = 10, n_trees: int = 99, presolve: float = 0.0) -> None:
        self.top, self.n_trees, self.presolve = top, n_trees, presolve
        self.name = f"Presolve{presolve:g}+SATzilla12" if presolve else "SATzilla12"

    def _portfolio(self, ctx: Context, idx: np.ndarray) -> list[int]:
        """Greedy forward selection of solvers by oracle PAR10 on the training rows."""
        cost = ctx.cost[idx]
        chosen: list[int] = []
        for _ in range(min(self.top, cost.shape[1])):
            best, best_val = None, np.inf
            for a in range(cost.shape[1]):
                if a in chosen:
                    continue
                val = cost[:, [*chosen, a]].min(axis=1).mean()
                if val < best_val:
                    best, best_val = a, val
            chosen.append(int(best))
        return chosen

    def fit(self, ctx: Context, idx: np.ndarray) -> Satzilla12:
        self.ctx, idx = ctx, np.asarray(idx, dtype=int)
        self.sbs_ = sbs_index(ctx, idx)
        self.solvers_ = self._portfolio(ctx, idx)
        self.pre_ = presolver(ctx, idx, self.presolve)
        x = self._space(ctx, idx)
        self.models_ = {}
        for a, b in combinations(self.solvers_, 2):
            diff = ctx.cost[idx, a] - ctx.cost[idx, b]
            keep = np.abs(diff) > 0
            y = (diff[keep] < 0).astype(int)  # 1 -> a is better
            if keep.sum() < 2 or len(np.unique(y)) < 2:
                self.models_[(a, b)] = int(y[0]) if keep.any() else None
                continue
            rf = RandomForestClassifier(n_estimators=self.n_trees, random_state=ctx.seed, n_jobs=1)
            self.models_[(a, b)] = rf.fit(x[keep], y, sample_weight=np.abs(diff[keep]))
        return self

    def plan(self, rows: np.ndarray) -> list[list[Slot]]:
        x = self._project(self.ctx, rows)
        votes = {a: np.zeros(len(rows)) for a in self.solvers_}
        for (a, b), m in self.models_.items():
            if m is None:
                continue
            a_wins = (
                np.full(len(rows), float(m)) if isinstance(m, int) else m.predict(x).astype(float)
            )
            votes[a] += a_wins
            votes[b] += 1.0 - a_wins
        table = np.stack([votes[a] for a in self.solvers_], axis=1)
        picks = np.asarray(self.solvers_)[table.argmax(axis=1)]
        picks = np.where(self.ctx.has_features[rows], picks, self.sbs_)
        return [[*self.pre_, (FEATURES, 0.0), (int(a), self.ctx.cutoff)] for a in picks]
