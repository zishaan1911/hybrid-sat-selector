"""E11 (exploratory): new heads over the encoders E10 already trained, no GPU needed.

E10 left two findings that its pre-registered comparisons did not test:

* on family-held-out folds the *untrained* encoder generalised far better than the
  SATzilla features (48.7% vs 11.5% gap closed on SAT18-EXP), and adding the features to it
  (early fusion) destroyed that (-14.8%);
* the contrastive encoder, which never sees labels, was only evaluated on random folds.

Every encoder E10 trained is cached as an `.npz` of embeddings, so both questions can be
asked with tree heads alone. The hypotheses below are fixed in this file before it is run
and are reported whatever they say; they are exploratory (chosen after seeing E10), so a
"significant" here is a lead for a confirmatory run, not a result.

    family split   H1  Contrastive-graph-clf  vs Feat-clf
                   H2  Contrastive-graph-clf  vs Untrained-graph-clf
                   H3  BranchSelect(family)   vs Feat-clf
                   H4  BranchSelect(family)   vs Untrained-graph-clf
    random split   H5  BranchSelect(random)   vs Feat-clf

`BranchSelect` picks, inside each outer training fold, the representation whose inner
cross-validated PAR10 is lowest, then refits it on the whole training fold. Its inner folds
copy the outer protocol: grouped by family when the outer split holds families out,
random otherwise. Inner folds that ignore families would reward whatever recognises a
family it has already seen, which is the failure family-held-out evaluation exists to
expose. `BranchSelect(random inner)` is also run on the family split to show that.

usage (from the repo root, where data/ holds the scenario and the encoder cache):

    python scripts/e11_cached_heads.py --report experiments/e10_training/results/sat18_supervised_gpu.json \
        --cache data/trained --out data/e11_cached_heads_sat18.json
    python scripts/e11_cached_heads.py --report <any E10 report> --fake   # smoke test, random embeddings
"""

from __future__ import annotations

import argparse
import glob
import json
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.model_selection import GroupKFold, KFold

from hydrasat.cli.study import apply_split
from hydrasat.data.portfolio import match_portfolio
from hydrasat.data.scenario import Scenario
from hydrasat.eval.crossval import compare_results, fold_indices
from hydrasat.eval.diagnostics import paired_comparison
from hydrasat.eval.splits import families
from hydrasat.models.selectors import (
    FeatureClassifier,
    FeatureRegressor,
    OracleSelector,
    SBSSelector,
)
from hydrasat.models.trained import EncoderRepresentationSelector, FoldOutput


class FixedStore:
    """Stands in for `TrainedEncoderStore` when the embedding does not depend on the fold."""

    def __init__(self, embeddings: np.ndarray) -> None:
        self.embeddings = embeddings

    def fold(self, scenario: Scenario, train_idx: np.ndarray, cost: np.ndarray) -> FoldOutput:
        predicted = np.full((scenario.n_instances, scenario.n_algorithms), np.nan)
        return FoldOutput(embeddings=self.embeddings, predicted=predicted)


class BranchSelect:
    """Choose a representation per outer fold by inner cross-validation, then refit it."""

    def __init__(self, candidates: dict, grouped: bool, n_inner: int = 5, seed: int = 0,
                 name: str | None = None) -> None:
        self.candidates = candidates  # name -> zero-argument factory
        self.grouped = grouped
        self.n_inner = n_inner
        self.seed = seed
        self.name = name or f"BranchSelect({'family' if grouped else 'random'} inner)"
        self.picks: list[str] = []

    def _inner_splits(self, scenario: Scenario, train_idx: np.ndarray):
        if self.grouped:
            groups = families(scenario)[train_idx]
            n = min(self.n_inner, len(set(groups)))
            return GroupKFold(n_splits=n).split(train_idx, groups=groups)
        return KFold(self.n_inner, shuffle=True, random_state=self.seed).split(train_idx)

    def fit(self, scenario: Scenario, train_idx: np.ndarray, cost: np.ndarray) -> BranchSelect:
        train_idx = np.asarray(train_idx)
        totals = {name: 0.0 for name in self.candidates}
        for inner_train, inner_test in self._inner_splits(scenario, train_idx):
            fit_idx, eval_idx = train_idx[inner_train], train_idx[inner_test]
            for name, factory in self.candidates.items():
                choices = factory().fit(scenario, fit_idx, cost).predict(scenario, eval_idx)
                totals[name] += float(cost[eval_idx, choices].sum())
        best = min(totals, key=totals.get)
        self.picks.append(best)
        self.inner_ = self.candidates[best]().fit(scenario, train_idx, cost)
        return self

    def predict(self, scenario: Scenario, test_idx: np.ndarray) -> np.ndarray:
        return self.inner_.predict(scenario, test_idx)


def load_embeddings(cache: str, instances: list[str]) -> dict[str, np.ndarray]:
    """The untrained and contrastive embeddings, re-ordered to `instances`."""
    found: dict[str, np.ndarray] = {}
    for path in sorted(glob.glob(f"{cache}/**/*.npz", recursive=True)):
        with np.load(path, allow_pickle=True) as data:
            config = json.loads(str(data["config"]))
            trained = len(json.loads(str(data["history"]))) > 0
            if config["mode"] == "contrastive" and trained:
                kind = "Contrastive"
            elif config["mode"] == "supervised" and not trained:
                kind = "Untrained"
            else:
                continue  # supervised encoders are per fold; E10 already evaluated them
            order = {str(name): i for i, name in enumerate(data["instances"])}
            if kind in found or not all(name in order for name in instances):
                continue
            found[kind] = data["embeddings"][[order[name] for name in instances]]
    missing = {"Untrained", "Contrastive"} - set(found)
    if missing:
        raise SystemExit(f"no cached {sorted(missing)} embedding under {cache}")
    return found


def run_split(scenario: Scenario, embeddings: dict, split: str, seed: int) -> dict:
    scenario = apply_split(scenario, split)
    splits = fold_indices(scenario)

    def heads(label: str, matrix: np.ndarray) -> dict:
        store = FixedStore(matrix)
        return {
            f"{label}-graph-clf": lambda: EncoderRepresentationSelector(store, "graph", "clf", seed, label),
            f"{label}-hybrid-clf": lambda: EncoderRepresentationSelector(store, "hybrid", "clf", seed, label),
            f"{label}-stacked(ridge)": lambda: EncoderRepresentationSelector(
                store, "stacked", "reg", seed, label),
        }

    feat_clf = lambda: FeatureClassifier("hgb", cost_sensitive=True, seed=seed, name="Feat-clf")
    untrained = heads("Untrained", embeddings["Untrained"])
    contrastive = heads("Contrastive", embeddings["Contrastive"])
    candidates = {
        "Feat-clf": feat_clf,
        "Untrained-graph-clf": untrained["Untrained-graph-clf"],
        "Untrained-hybrid-clf": untrained["Untrained-hybrid-clf"],
        "Contrastive-graph-clf": contrastive["Contrastive-graph-clf"],
    }
    branch = {
        "family": BranchSelect(candidates, grouped=True, seed=seed),
        "random": BranchSelect(candidates, grouped=False, seed=seed),
    }
    factories = [SBSSelector, feat_clf, lambda: FeatureRegressor(seed=seed, name="Feat-reg"),
                 *untrained.values(), *contrastive.values()]
    # BranchSelect instances are reused across folds so their per-fold picks are recorded.
    factories.append(lambda: branch["family"])
    if split == "family":
        factories.append(lambda: branch["random"])
    else:
        factories[-1] = lambda: branch["random"]
    factories.append(OracleSelector)

    results = compare_results(scenario, factories, splits=splits)
    by_name = {r.name: r for r in results}
    rows = [r.summary() for r in results]
    print(f"\n## {scenario.name}, {split} folds ({len(splits)} folds, n={scenario.n_instances})")
    for row in rows:
        print(f"  {row['selector']:<34} {row['par10']:>9,.0f}  {row['gap_closed']:>7.1%}  "
              f"acc {row['accuracy']:.1%}")
    for selector in branch.values():
        if selector.picks:
            print(f"  {selector.name} picks: {dict(Counter(selector.picks))}")

    hypotheses = {
        "family": [("H1", "Contrastive-graph-clf", "Feat-clf"),
                   ("H2", "Contrastive-graph-clf", "Untrained-graph-clf"),
                   ("H3", "BranchSelect(family inner)", "Feat-clf"),
                   ("H4", "BranchSelect(family inner)", "Untrained-graph-clf")],
        "aslib": [("H5", "BranchSelect(random inner)", "Feat-clf")],
    }[split]
    comparisons = []
    for tag, a, b in hypotheses:
        result = paired_comparison(scenario, by_name[a].choices, by_name[b].choices, a, b)
        comparisons.append({"hypothesis": tag, **result.to_dict()})
        print(f"  {tag} {a} vs {b}: {result.difference:+,.0f}s  95% CI [{result.ci_low:+,.0f}, "
              f"{result.ci_high:+,.0f}]  wins {result.wins_a}/{result.wins_b}  "
              f"Wilcoxon p={result.p_value:.3g}  "
              f"{'SIGNIFICANT' if result.significant else 'not significant'}")
    return {
        "split": split,
        "rows": rows,
        "comparisons": comparisons,
        "picks": {s.name: s.picks for s in branch.values() if s.picks},
    }


CONFIRMATORY = [
    # Fixed before INDU's untrained and contrastive embeddings existed (see the E11 README).
    ("C1", "Untrained-graph-clf", "Feat-clf"),
    ("C2", "Untrained-graph-clf", "Feat-clf(rf)"),
    ("C3", "Contrastive-graph-clf", "Untrained-graph-clf"),
]


def run_confirm(scenario: Scenario, embeddings: dict, seed: int) -> dict:
    """The pre-registered family-held-out test on a scenario E11's exploration never saw."""
    scenario = apply_split(scenario, "family")
    splits = fold_indices(scenario)
    untrained = FixedStore(embeddings["Untrained"])
    contrastive = FixedStore(embeddings["Contrastive"])
    factories = [
        SBSSelector,
        lambda: FeatureClassifier("hgb", cost_sensitive=True, seed=seed, name="Feat-clf"),
        lambda: FeatureClassifier("rf", cost_sensitive=True, seed=seed, name="Feat-clf(rf)"),
        lambda: FeatureRegressor(seed=seed, name="Feat-reg"),
        lambda: EncoderRepresentationSelector(untrained, "graph", "clf", seed, "Untrained"),
        lambda: EncoderRepresentationSelector(contrastive, "graph", "clf", seed, "Contrastive"),
        OracleSelector,
    ]
    results = compare_results(scenario, factories, splits=splits)
    by_name = {r.name: r for r in results}
    rows = [r.summary() for r in results]
    print(f"\n## CONFIRMATORY: {scenario.name}, family folds ({len(splits)} folds, "
          f"n={scenario.n_instances})")
    for row in rows:
        print(f"  {row['selector']:<24} {row['par10']:>9,.0f}  {row['gap_closed']:>7.1%}  "
              f"acc {row['accuracy']:.1%}")
    comparisons = []
    for tag, a, b in CONFIRMATORY:
        result = paired_comparison(scenario, by_name[a].choices, by_name[b].choices, a, b)
        comparisons.append({"hypothesis": tag, **result.to_dict()})
        print(f"  {tag} {a} vs {b}: {result.difference:+,.0f}s  95% CI [{result.ci_low:+,.0f}, "
              f"{result.ci_high:+,.0f}]  wins {result.wins_a}/{result.wins_b}  "
              f"Wilcoxon p={result.p_value:.3g}  "
              f"{'SIGNIFICANT' if result.significant else 'not significant'}")
    return {"split": "family", "confirmatory": True, "rows": rows, "comparisons": comparisons}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--report", required=True, help="an E10 result JSON: fixes the instance set")
    parser.add_argument("--scenario", default="data/SAT18-EXP")
    parser.add_argument("--cache", default="data/trained")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--splits", default="aslib,family")
    parser.add_argument("--fake", action="store_true", help="random embeddings (smoke test)")
    parser.add_argument("--all-solvers", action="store_true",
                        help="keep every solver (E10's INDU runs); default: the proposal portfolio")
    parser.add_argument("--confirm", action="store_true",
                        help="run only the pre-registered confirmatory test C1-C3")
    args = parser.parse_args()

    report = json.loads(Path(args.report).read_text(encoding="utf-8"))
    scenario = Scenario.load(args.scenario)
    if not args.all_solvers:
        scenario = scenario.subset_algorithms(
            [m.algorithm for m in match_portfolio(scenario) if m.algorithm])
    keep = set(report["instances"])
    scenario = scenario.subset_instances(
        np.array([name in keep for name in scenario.instances]), label="graph")
    if args.fake:
        rng = np.random.default_rng(args.seed)
        embeddings = {k: rng.normal(size=(scenario.n_instances, 8)) for k in ("Untrained", "Contrastive")}
    else:
        embeddings = load_embeddings(args.cache, scenario.instances)

    import sklearn
    output = {
        "scenario": scenario.name,
        "source_report": args.report,
        "fake": args.fake,
        "versions": {"sklearn": sklearn.__version__, "numpy": np.__version__},
        "results": [run_confirm(scenario, embeddings, args.seed)] if args.confirm else [
            run_split(scenario, embeddings, split, args.seed) for split in args.splits.split(",")
        ],
    }
    if args.out:
        args.out.write_text(json.dumps(output, indent=1, default=float))
        print(f"\nwrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
