"""Scheduling methods behind one interface: ``fit(context, train_idx)`` / ``plan(test_idx)``.

Every method returns, per test instance, a list of slots (see `core`). The baselines are
the standard ones from the algorithm-scheduling literature, re-implemented on one code
base so that only the method varies:

* ``SBS``            the training single best solver for the whole cutoff.
* ``Static``         one greedy schedule for every instance (3S/aspeed-style objective).
* ``Select``         probe features, then run one predicted-best solver.
* ``Presolve+Select`` a short static pre-schedule *before* probing, then select
                     (the 3S / ASAP / AutoFolio structure).
* ``SUNNY``          k-NN neighbourhood, greedy solver subset, time shared in proportion
                     to neighbours solved (Amadini et al. 2014), as an approximation: the
                     subset is chosen greedily rather than by exhaustive search.

The method under study is a **forest-weighted per-instance schedule**, optionally
restricted to a **conformal candidate set**:

1. A random forest regresses every solver's log PAR10 cost from the instance's features.
   Its leaves define similarity weights ``w_i(x)`` over training instances (Meinshausen
   2006): the share of trees in which instance ``i`` falls in the same leaf as ``x``,
   normalised by leaf size.
2. The schedule for ``x`` is `greedy_schedule` over the *training instances' true
   runtimes*, weighted by ``w(x)``. Timeouts stay timeouts — nothing is imputed — and
   runtimes keep their real cross-solver correlation, which a per-solver regressor loses.
3. Conformal restriction: from the forest's weighted mean log costs ``m_a(x)``, the score
   of solver ``a`` is its predicted log-regret ``m_a(x) - min_b m_b(x)``, optionally
   divided by an uncertainty ``u(x)``. On held-out *calibration* instances (cross-fitted
   inside the training fold, grouped by family when families are held out) the
   nonconformity of an instance is the smallest score of any solver that is truly
   near-best for it (within a factor ``good_factor`` of the best cost). The candidate set
   ``C(x) = {a : score_a(x) <= q}`` with ``q`` the conformal ``(1 - alpha)`` quantile then
   contains a near-best solver with probability at least ``1 - alpha``, if test instances
   are exchangeable with calibration ones — which grouped calibration makes the honest
   assumption for a *new family*.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupKFold, KFold
from sklearn.preprocessing import StandardScaler

from ..data.scenario import Scenario
from ..eval.cost import feature_overhead
from ..eval.metrics import par_cost_matrix
from ..eval.splits import families
from ..models.selectors import FeatureClassifier
from .core import FEATURES, Slot, best_schedule, greedy_schedule, scenario_times, schedule_costs


# ---------------------------------------------------------------- shared context
@dataclass
class Context:
    """Everything a method may look at, computed once per scenario."""

    scenario: Scenario
    grouped: bool  # calibrate / tune with family-grouped inner folds
    k: int = 10
    # Instance representation for every model: SATzilla features (default), a graph
    # embedding matrix aligned to scenario.instances (NaN rows = no graph), or both.
    embeddings: np.ndarray | None = None
    representation: str = "features"
    # Seconds to charge per instance for computing the representation when it is not
    # SATzilla probing (e.g. graph construction + encoder time); None = SATzilla costs.
    representation_cost: np.ndarray | None = None
    # Probe only these ASlib feature steps (plus the steps they require): the selector sees
    # only their features and is charged only their recorded cost. None = every step.
    feature_steps: tuple[str, ...] | None = None
    seed: int = 0  # random state of every forest, for seed-robustness checks
    cost: np.ndarray = field(init=False)
    log_cost: np.ndarray = field(init=False)
    times: np.ndarray = field(init=False)
    features: np.ndarray = field(init=False)
    has_features: np.ndarray = field(init=False)
    feature_cost: np.ndarray = field(init=False)
    groups: np.ndarray = field(init=False)
    _cache: dict = field(init=False, default_factory=dict)

    def __post_init__(self) -> None:
        sc = self.scenario
        self.cost = par_cost_matrix(sc, self.k)
        self.log_cost = np.log10(1.0 + self.cost)
        self.times = scenario_times(sc.runtime, sc.solved, sc.cutoff)
        satzilla = sc.features.to_numpy(dtype=np.float64)
        if self.feature_steps is not None:
            steps = step_closure(sc, self.feature_steps)
            cols = [c for st in steps for c in sc.metadata["feature_steps"][st].get("provides", [])]
            keep = [c for c in sc.features.columns if c in set(cols)]
            satzilla = sc.features[keep].to_numpy(dtype=np.float64)
        if self.representation == "features":
            self.features = satzilla
        else:
            if self.embeddings is None or self.embeddings.shape[0] != sc.n_instances:
                raise ValueError("graph representations need an embedding row per instance")
            emb = np.asarray(self.embeddings, dtype=np.float64)
            if self.representation == "graph":
                self.features = emb
            elif self.representation == "hybrid":
                self.features = np.hstack([satzilla, emb])
            else:
                raise ValueError(f"unknown representation {self.representation!r}")
        self.has_features = np.isfinite(self.features).any(axis=1)
        if self.representation == "graph":
            # No graph -> no decision; the method falls back (static schedule / SBS).
            self.has_features = np.isfinite(self.embeddings).all(axis=1)
        sat_cost = feature_overhead(sc)
        if self.feature_steps is not None and sc.feature_costs is not None:
            chosen = [
                c for c in step_closure(sc, self.feature_steps) if c in sc.feature_costs.columns
            ]
            costs = sc.feature_costs[chosen].to_numpy(dtype=np.float64)
            sat_cost = np.nansum(np.where(np.isfinite(costs), costs, 0.0), axis=1)
        if self.representation_cost is None:
            self.feature_cost = sat_cost
        elif self.representation == "hybrid":
            self.feature_cost = sat_cost + self.representation_cost
        else:
            self.feature_cost = np.asarray(self.representation_cost, dtype=np.float64)
        self.groups = families(sc)

    @property
    def cutoff(self) -> float:
        return float(self.scenario.cutoff)

    def inner_splits(
        self, idx: np.ndarray, n: int = 5, seed: int = 0
    ) -> list[tuple[np.ndarray, np.ndarray]]:
        """Inner folds over ``idx`` (positions into idx), family-grouped if ``grouped``."""
        if self.grouped:
            g = self.groups[idx]
            n = min(n, len(set(g)))
            return list(GroupKFold(n_splits=n).split(idx, groups=g))
        return list(KFold(n_splits=n, shuffle=True, random_state=seed).split(idx))

    # Forests and calibration predictions depend only on the training rows, so every
    # method variant evaluated on the same fold shares them.
    def forest(self, idx: np.ndarray, target: str = "cost", balanced: bool = False) -> Forest:
        key = ("forest", np.asarray(idx, dtype=int).tobytes(), target, balanced)
        if key not in self._cache:
            self._cache[key] = Forest(target=target, balanced=balanced, seed=self.seed).fit(
                self, idx
            )
        return self._cache[key]

    def release(self, train_sets: list[np.ndarray]) -> None:
        """Drop cached forests fitted on these training sets (inner-CV folds used once).

        Inner-fold forests are needed only while a choice is being made; keeping every one
        across ten outer folds and several feature subsets exhausts memory on INDU.
        """
        keys = {np.asarray(t, dtype=int).tobytes() for t in train_sets}
        for key in [k for k in self._cache if k[0] == "forest" and k[1] in keys]:
            del self._cache[key]

    def family_weights(self, idx: np.ndarray) -> np.ndarray:
        """1 / family size within ``idx``: every family carries equal total weight."""
        _, inverse, counts = np.unique(self.groups[idx], return_inverse=True, return_counts=True)
        return 1.0 / counts[inverse]

    def calibration(
        self, idx: np.ndarray, n_inner: int
    ) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """Cross-fitted (rows, mean, std) for every training row with features."""
        idx = np.asarray(idx, dtype=int)
        key = ("calib", idx.tobytes(), n_inner)
        if key not in self._cache:
            parts = []
            for tr, te in self.inner_splits(idx, n_inner):
                inner = self.forest(idx[tr])
                rows = idx[te]
                rows = rows[self.has_features[rows]]
                if len(rows):
                    mean, std = weighted_stats(self, inner, inner.weights(self, rows))
                    parts.append((rows, mean, std))
            self._cache[key] = parts
        return self._cache[key]


def step_closure(scenario: Scenario, steps: tuple[str, ...]) -> list[str]:
    """The named feature steps plus every step they (transitively) require."""
    defs = scenario.metadata["feature_steps"]
    out: list[str] = []
    todo = list(steps)
    while todo:
        st = todo.pop()
        if st in out:
            continue
        if st not in defs:
            raise KeyError(f"{scenario.name}: unknown feature step {st!r}")
        out.append(st)
        todo.extend(defs[st].get("requires", []) or [])
    return out


def sbs_index(ctx: Context, idx: np.ndarray) -> int:
    return int(ctx.cost[idx].mean(axis=0).argmin())


# ---------------------------------------------------------------- forest model
class Forest:
    """Multi-output RF on log cost, exposing similarity weights over training rows.

    ``target="relative"`` regresses each instance's log costs *centred on their mean over
    solvers*. With squared error this is, up to a constant factor, the same split
    criterion as regressing all pairwise differences ``log c_a - log c_b`` (the
    pairwise-regression selector of AutoFolio/SATzilla-2012 lineage), at the cost of one
    output per solver instead of one per pair. Splits then chase *which solver is
    relatively better* rather than *how hard the instance is* — and hardness is the thing
    that changes most between families.

    ``balanced`` weights every training instance by 1 / family size, so a few large
    families cannot decide the splits for everyone.
    """

    def __init__(
        self,
        n_trees: int = 200,
        min_leaf: int = 2,
        max_features: float = 0.5,
        seed: int = 0,
        target: str = "cost",
        balanced: bool = False,
    ):
        if target not in ("cost", "relative"):
            raise ValueError(f"unknown target {target!r}")
        self.target, self.balanced = target, balanced
        self.params = {
            "n_estimators": n_trees,
            "min_samples_leaf": min_leaf,
            "max_features": max_features,
            "random_state": seed,
            "n_jobs": 1,
        }

    def fit(self, ctx: Context, idx: np.ndarray) -> Forest:
        self.idx_ = np.asarray(idx, dtype=int)
        self.impute_ = SimpleImputer(strategy="median", keep_empty_features=True)
        self.scale_ = StandardScaler()
        x = self.scale_.fit_transform(self.impute_.fit_transform(ctx.features[self.idx_]))
        y = ctx.log_cost[self.idx_]
        if self.target == "relative":
            y = y - y.mean(axis=1, keepdims=True)
        sw = ctx.family_weights(self.idx_) if self.balanced else None
        self.rf_ = RandomForestRegressor(**self.params).fit(x, y, sample_weight=sw)
        self.train_leaves_ = self.rf_.apply(x)  # (n_train, n_trees)
        self.leaf_sizes_ = [
            np.bincount(self.train_leaves_[:, t]) for t in range(self.train_leaves_.shape[1])
        ]
        return self

    def _x(self, ctx: Context, rows: np.ndarray) -> np.ndarray:
        return self.scale_.transform(self.impute_.transform(ctx.features[rows]))

    def weights(self, ctx: Context, rows: np.ndarray) -> np.ndarray:
        """(len(rows), n_train) forest similarity weights; each row sums to 1."""
        leaves = self.rf_.apply(self._x(ctx, rows))
        w = np.zeros((len(rows), len(self.idx_)))
        for t in range(leaves.shape[1]):
            same = self.train_leaves_[None, :, t] == leaves[:, t, None]
            w += same / self.leaf_sizes_[t][leaves[:, t]][:, None]
        return w / leaves.shape[1]


def weighted_stats(ctx: Context, forest: Forest, w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Weighted mean and std of log cost per solver: (n, n_alg) each."""
    y = ctx.log_cost[forest.idx_]
    mean = w @ y
    var = np.maximum(w @ (y**2) - mean**2, 0.0)
    return mean, np.sqrt(var)


# ---------------------------------------------------------------- baselines
class SBS:
    name = "SBS"

    def fit(self, ctx: Context, idx: np.ndarray) -> SBS:
        self.ctx, self.a_ = ctx, sbs_index(ctx, idx)
        return self

    def plan(self, rows: np.ndarray) -> list[list[Slot]]:
        return [[(self.a_, self.ctx.cutoff)] for _ in rows]


class Static:
    """One schedule for all instances, built over the training instances' runtimes."""

    def __init__(self, objective: str = "time") -> None:
        self.objective = objective
        self.name = "Static" + ("[par]" if objective == "par" else "")

    def fit(self, ctx: Context, idx: np.ndarray) -> Static:
        self.ctx = ctx
        if self.objective == "par":
            self.plan_ = best_schedule(ctx.times[idx], budget=ctx.cutoff, k=ctx.k)
        else:
            self.plan_ = greedy_schedule(ctx.times[idx], budget=ctx.cutoff)
        return self

    def plan(self, rows: np.ndarray) -> list[list[Slot]]:
        return [list(self.plan_) for _ in rows]


def presolver(ctx: Context, idx: np.ndarray, budget: float, balanced: bool = False) -> list[Slot]:
    """Static pre-schedule of at most ``budget`` seconds, run before any probing.

    ``balanced`` weights each training instance by 1 / (size of its family), so every
    family counts equally. Under family shift the presolver's job is to catch instances
    that are easy for *some* solver in families the model has never seen; with instance
    weights, a few large families decide which solvers it runs.
    """
    if budget <= 0:
        return []
    weights = None
    if balanced:
        g = ctx.groups[idx]
        _, inverse, counts = np.unique(g, return_inverse=True, return_counts=True)
        weights = 1.0 / counts[inverse]
    return greedy_schedule(ctx.times[idx], budget=budget, weights=weights, finish=False)


class Select:
    """Probe features, then one solver. ``model``: 'forest' (argmin of weighted mean log
    cost) or 'clf' (the project's cost-sensitive HGB classifier, Feat-clf)."""

    BUDGETS = (0.0, 20.0, 50.0, 100.0, 250.0, 500.0)

    def __init__(
        self,
        model: str = "forest",
        presolve: float | str = 0.0,
        balanced: bool = False,
        target: str = "cost",
        fam_weight: bool = False,
    ) -> None:
        self.model, self.presolve, self.balanced = model, presolve, balanced
        self.target, self.fam_weight = target, fam_weight
        if presolve == "auto":
            pre = "PresolveAuto+"
        else:
            pre = f"Presolve{presolve:g}{'b' if balanced else ''}+" if presolve else ""
        opts = ",".join(o for o, on in (("rel", target == "relative"), ("famw", fam_weight)) if on)
        self.name = f"{pre}Select({model}{',' + opts if opts else ''})"

    def _choose_budget(self, ctx: Context, idx: np.ndarray) -> float:
        """Presolve budget by inner CV (family-grouped when families are held out)."""
        totals = np.zeros(len(self.BUDGETS))
        for tr, te in ctx.inner_splits(idx):
            inner = Select(self.model, 0.0, self.balanced, self.target, self.fam_weight).fit(
                ctx, idx[tr]
            )
            rows = idx[te]
            picks = inner.choices(rows)
            for b, budget in enumerate(self.BUDGETS):
                pre = presolver(ctx, idx[tr], budget, self.balanced)
                plans = [[*pre, (FEATURES, 0.0), (int(a), ctx.cutoff)] for a in picks]
                c, _ = schedule_costs(
                    ctx.scenario.runtime,
                    ctx.scenario.solved,
                    plans,
                    rows,
                    ctx.cutoff,
                    ctx.feature_cost,
                    ctx.k,
                )
                totals[b] += c.sum()
        return float(self.BUDGETS[int(totals.argmin())])

    def fit(self, ctx: Context, idx: np.ndarray) -> Select:
        self.ctx, self.sbs_ = ctx, sbs_index(ctx, idx)
        self.budget_ = (
            self._choose_budget(ctx, idx) if self.presolve == "auto" else float(self.presolve)
        )
        self.pre_ = presolver(ctx, idx, self.budget_, self.balanced)
        if self.model == "forest":
            self.forest_ = ctx.forest(idx, self.target, self.fam_weight)
        else:
            self.clf_ = FeatureClassifier(estimator="hgb").fit(ctx.scenario, idx, ctx.cost)
        return self

    def choices(self, rows: np.ndarray) -> np.ndarray:
        if self.model == "forest":
            mean, _ = weighted_stats(self.ctx, self.forest_, self.forest_.weights(self.ctx, rows))
            out = mean.argmin(axis=1)
        else:
            out = self.clf_.predict(self.ctx.scenario, rows)
        return np.where(self.ctx.has_features[rows], out, self.sbs_)

    def plan(self, rows: np.ndarray) -> list[list[Slot]]:
        picks = self.choices(rows)
        return [[*self.pre_, (FEATURES, 0.0), (int(a), self.ctx.cutoff)] for a in picks]


class Sunny:
    """SUNNY: k nearest training neighbours, greedy covering subset, proportional slots."""

    def __init__(self, k: int | None = None, max_size: int = 4) -> None:
        self.k, self.max_size = k, max_size
        self.name = "SUNNY"

    def fit(self, ctx: Context, idx: np.ndarray) -> Sunny:
        self.ctx, self.idx_ = ctx, np.asarray(idx, dtype=int)
        self.sbs_ = sbs_index(ctx, idx)
        self.impute_ = SimpleImputer(strategy="median", keep_empty_features=True)
        self.scale_ = StandardScaler()
        self.x_ = self.scale_.fit_transform(self.impute_.fit_transform(ctx.features[self.idx_]))
        self.k_ = self.k or max(3, int(np.sqrt(len(self.idx_)) + 0.5))
        self.static_ = greedy_schedule(ctx.times[self.idx_], budget=ctx.cutoff)
        return self

    def _one(self, near: np.ndarray) -> list[Slot]:
        ctx = self.ctx
        t = ctx.times[near]  # (k, n_alg)
        solved_by = np.isfinite(t)
        chosen: list[int] = []
        open_ = np.ones(len(near), dtype=bool)
        while open_.any() and len(chosen) < self.max_size:
            gain = solved_by[open_].sum(axis=0).astype(float)
            if gain.max() == 0:
                break
            # Ties: least total time on the neighbours it solves.
            spent = np.where(solved_by, t, 0.0).sum(axis=0)
            a = int(np.lexsort((spent, -gain))[0])
            chosen.append(a)
            open_ &= ~solved_by[:, a]
        backup = int(ctx.cost[near].mean(axis=0).argmin())
        shares = {a: float(solved_by[:, a].sum()) for a in chosen}
        shares[backup] = shares.get(backup, 0.0) + float(open_.sum())
        total = sum(shares.values())
        if total == 0:
            return [(backup, ctx.cutoff)]
        mean_time = {
            a: float(np.mean(t[solved_by[:, a], a])) if solved_by[:, a].any() else np.inf
            for a in shares
        }
        order = sorted(shares, key=lambda a: mean_time[a])
        return [(a, ctx.cutoff * shares[a] / total) for a in order if shares[a] > 0]

    def plan(self, rows: np.ndarray) -> list[list[Slot]]:
        x = self.scale_.transform(self.impute_.transform(self.ctx.features[rows]))
        out = []
        for j, row in enumerate(rows):
            if not self.ctx.has_features[row]:
                out.append([(FEATURES, 0.0), *self.static_])
                continue
            d = ((self.x_ - x[j]) ** 2).sum(axis=1)
            near = self.idx_[np.argsort(d)[: self.k_]]
            out.append([(FEATURES, 0.0), *self._one(near)])
        return out


# ---------------------------------------------------------------- method under study
class ForestSchedule:
    """Forest-weighted per-instance schedule, optionally inside a conformal set.

    ``alpha=None``  : schedule over every solver (no conformal restriction).
    ``alpha=a``     : restrict to C(x) calibrated at miscoverage a.
    ``adaptive``    : divide scores by the forest's weighted std (bigger sets where the
                      model is less sure); otherwise plain log-regret scores.
    """

    def __init__(
        self,
        alpha: float | None = None,
        adaptive: bool = False,
        presolve: float = 0.0,
        good_factor: float = 2.0,
        n_inner: int = 5,
        objective: str = "time",
        balanced: bool = False,
    ) -> None:
        if objective not in ("time", "par"):
            raise ValueError(f"unknown objective {objective!r}")
        self.alpha, self.adaptive, self.presolve = alpha, adaptive, presolve
        self.good_factor, self.n_inner, self.objective = good_factor, n_inner, objective
        self.balanced = balanced
        parts = []
        if presolve:
            parts.append(f"Presolve{presolve:g}{'b' if balanced else ''}+")
        if alpha is None:
            parts.append("ForestSched")
        else:
            parts.append(f"ConfSched(a={alpha:g}{',adaptive' if adaptive else ''})")
        if objective == "par":
            parts.append("[par]")
        self.name = "".join(parts)

    # -- scores
    def _scores(self, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
        regret = mean - mean.min(axis=1, keepdims=True)
        if not self.adaptive:
            return regret
        u = np.maximum(std.mean(axis=1, keepdims=True), 0.05)
        return regret / u

    def _good(self, rows: np.ndarray) -> np.ndarray:
        """(len(rows), n_alg) mask of near-best solvers per instance (true costs)."""
        lc = self.ctx.log_cost[rows]
        return lc <= lc.min(axis=1, keepdims=True) + np.log10(self.good_factor)

    def fit(self, ctx: Context, idx: np.ndarray) -> ForestSchedule:
        self.ctx, idx = ctx, np.asarray(idx, dtype=int)
        self.pre_ = presolver(ctx, idx, self.presolve, self.balanced)
        self.forest_ = ctx.forest(idx)
        self.static_ = greedy_schedule(ctx.times[idx], budget=ctx.cutoff)
        self.q_ = np.inf
        if self.alpha is not None:
            r = []
            for rows, mean, std in ctx.calibration(idx, self.n_inner):
                s = self._scores(mean, std)
                r.append(np.where(self._good(rows), s, np.inf).min(axis=1))
            r = np.concatenate(r)
            n = len(r)
            level = min(1.0, np.ceil((n + 1) * (1 - self.alpha)) / n)
            self.q_ = float(np.quantile(r, level, method="higher"))
            self.calibration_ = r
        return self

    def candidate_sets(self, rows: np.ndarray) -> list[np.ndarray]:
        w = self.forest_.weights(self.ctx, rows)
        mean, std = weighted_stats(self.ctx, self.forest_, w)
        s = self._scores(mean, std)
        self.w_ = w
        return [np.flatnonzero(s[j] <= self.q_ + 1e-12) for j in range(len(rows))]

    def plan(self, rows: np.ndarray) -> list[list[Slot]]:
        ctx = self.ctx
        sets = self.candidate_sets(rows)
        train_times = ctx.times[self.forest_.idx_]
        pre_time = sum(b for _, b in self.pre_)
        self.set_sizes_ = []
        out = []
        for j, row in enumerate(rows):
            if not ctx.has_features[row]:
                out.append([*self.pre_, (FEATURES, 0.0), *self.static_])
                self.set_sizes_.append(ctx.scenario.n_algorithms)
                continue
            allowed = sets[j]
            self.set_sizes_.append(len(allowed))
            # Instances the pre-schedule would already have solved are not the problem
            # the per-instance schedule has to solve: drop them from its scenarios.
            weights = self.w_[j].copy()
            if self.pre_:
                pre_solved = np.zeros(len(weights), dtype=bool)
                for a, b in self.pre_:
                    pre_solved |= train_times[:, a] <= b
                weights[pre_solved] = 0.0
                if weights.sum() <= 0:
                    weights = self.w_[j]
            budget = max(ctx.cutoff - pre_time - ctx.feature_cost[row], 1.0)
            # Forest weights are sparse (leaf co-membership); zero-weight scenarios change
            # neither objective, so dropping them gives identical plans much faster.
            nz = weights > 0
            t, wt = train_times[nz], weights[nz]
            if self.objective == "par":
                plan = best_schedule(
                    t, allowed=allowed, budget=budget, weights=wt, cutoff=budget, k=ctx.k
                )
            else:
                plan = greedy_schedule(t, allowed=allowed, budget=budget, weights=wt)
            out.append([*self.pre_, (FEATURES, 0.0), *plan])
        return out


# ---------------------------------------------------------------- tuned pipeline
class AutoHedge:
    """Presolve budget and post-probing step chosen by inner cross-validation.

    Candidates are every (presolve budget, post-probing step) pair, the step being either
    selection (one solver) or a forest-weighted per-instance schedule (PAR10 objective).
    The pair with the lowest inner PAR10 is refitted on the whole training fold. Inner
    folds are family-grouped when families are held out (``Context.grouped``), so the
    amount of hedging is chosen for *unseen* families using training families only — no
    constant is fixed by looking at test results.
    """

    BUDGETS = (0.0, 20.0, 50.0, 100.0, 250.0)
    POSTS = ("select", "sched")

    def __init__(
        self, budgets: tuple[float, ...] | None = None, posts: tuple[str, ...] | None = None
    ):
        self.budgets = tuple(budgets or self.BUDGETS)
        self.posts = tuple(posts or self.POSTS)
        self.name = "AutoHedge"

    @staticmethod
    def _make(budget: float, post: str):
        if post == "select":
            return Select("forest", presolve=budget)
        return ForestSchedule(presolve=budget, objective="par")

    def fit(self, ctx: Context, idx: np.ndarray) -> AutoHedge:
        idx = np.asarray(idx, dtype=int)
        grid = [(b, p) for b in self.budgets for p in self.posts]
        totals = np.zeros(len(grid))
        for tr, te in ctx.inner_splits(idx):
            rows = idx[te]
            for g, (budget, post) in enumerate(grid):
                m = self._make(budget, post).fit(ctx, idx[tr])
                c, _ = schedule_costs(
                    ctx.scenario.runtime,
                    ctx.scenario.solved,
                    m.plan(rows),
                    rows,
                    ctx.cutoff,
                    ctx.feature_cost,
                    ctx.k,
                )
                totals[g] += c.sum()
        self.choice_ = grid[int(totals.argmin())]
        self.inner_par10_ = dict(zip(grid, totals / len(idx), strict=True))
        self.model_ = self._make(*self.choice_).fit(ctx, idx)
        return self

    def plan(self, rows: np.ndarray) -> list[list[Slot]]:
        return self.model_.plan(rows)
