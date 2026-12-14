"""E12: per-instance solver schedules, and conformal candidate sets under family shift.

Exploration script (development scenarios only: SAT18-EXP and SAT03-16_INDU). SAT20-MAIN
is held back for a pre-registered confirmation once the configuration is frozen.

Every method plans a schedule per test instance inside the same outer folds (ASlib's
random folds, or family-held-out folds), and the plans are scored exactly on the recorded
runtimes, with feature extraction charged where the plan probes features. Reports PAR10,
solved count, gap closed between SBS and VBS, mean schedule size and, for conformal
methods, empirical coverage of a near-best solver.

    python scripts/e12_schedules.py --scenario data/SAT18-EXP --split family
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from hydrasat.data.scenario import Scenario
from hydrasat.eval.crossval import fold_indices
from hydrasat.eval.diagnostics import paired_costs
from hydrasat.eval.splits import family_folds
from hydrasat.schedules.competitors import Isac, Satzilla12, ThreeS
from hydrasat.schedules.core import schedule_costs, schedule_size
from hydrasat.schedules.hedge import AutoCommittee, Committee
from hydrasat.schedules.methods import (
    SBS,
    AutoHedge,
    Context,
    ForestSchedule,
    Select,
    Static,
    Sunny,
)
from hydrasat.schedules.steps import AutoSteps


def methods(grid: str):
    base = [
        SBS(),
        Static(),
        Select("clf"),
        Select("forest"),
        Select("forest", presolve=100),
        Sunny(),
        ForestSchedule(),
    ]
    conformal = [ForestSchedule(alpha=a) for a in (0.05, 0.1, 0.2, 0.3)]
    conformal += [ForestSchedule(alpha=a, adaptive=True) for a in (0.1, 0.2)]
    conformal += [ForestSchedule(alpha=0.1, presolve=100), ForestSchedule(presolve=100)]
    par = [Static("par"), ForestSchedule(objective="par")]
    par += [ForestSchedule(alpha=a, objective="par") for a in (0.05, 0.1, 0.2)]
    par += [ForestSchedule(alpha=0.1, adaptive=True, objective="par")]
    if grid == "par":
        return [SBS(), Select("forest"), *par]
    if grid == "presolve":
        # Budget sweep for the hedge-before-probing effect, with and without a
        # per-instance schedule after probing (PAR10 objective).
        sweep = [SBS(), Static("par"), Select("forest")]
        sweep += [Select("forest", presolve=t) for t in (20, 50, 100, 250, 500)]
        sweep += [ForestSchedule(objective="par")]
        sweep += [ForestSchedule(presolve=t, objective="par") for t in (50, 100, 250)]
        sweep += [ForestSchedule(alpha=0.1, presolve=100, objective="par")]
        return sweep
    if grid == "robust":
        out = [SBS(), Select("forest")]
        for target in ("cost", "relative"):
            for fw in (False, True):
                if target == "cost" and not fw:
                    continue
                out.append(Select("forest", target=target, fam_weight=fw))
        out += [Select("forest", presolve=100), Select("forest", presolve="auto")]
        out += [Select("forest", presolve=100, target="relative"),
                Select("forest", presolve=100, target="relative", fam_weight=True),
                Select("forest", presolve="auto", target="relative", fam_weight=True)]
        return out
    if grid == "autohedge":
        return [SBS(), Select("forest"), Select("forest", presolve=100),
                ForestSchedule(presolve=100, objective="par"), AutoHedge()]
    if grid == "competitors":
        return [SBS(), Select("forest"), Select("forest", presolve=100),
                Isac(), ThreeS(), Satzilla12(), Satzilla12(presolve=100), Sunny(), Select("clf")]
    if grid == "joint":
        return [SBS(), Select("forest", presolve=100), Satzilla12(presolve=100),
                AutoCommittee(presolve=100), AutoCommittee(presolve=100, rule="1se"),
                AutoSteps("joint")]
    if grid == "final":
        return [SBS(), Select("forest", presolve=100), Satzilla12(presolve=100),
                AutoCommittee(presolve=100), AutoSteps("select"), AutoSteps("autocommittee")]
    if grid == "hedge":
        return [SBS(), Select("forest", presolve=100), Satzilla12(presolve=100),
                Committee(presolve=100), AutoCommittee(presolve=100)]
    if grid == "autosteps":
        return [SBS(), Select("forest", presolve=100), Committee(presolve=100),
                AutoSteps("select"), AutoSteps("sched"), AutoSteps("committee")]
    if grid == "steps":
        return [SBS(), Select("forest"), Select("forest", presolve=100),
                ForestSchedule(presolve=100, objective="par")]
    if grid == "core":
        return [SBS(), Select("forest"), Select("forest", presolve=100),
                ForestSchedule(presolve=100, objective="par"), Satzilla12(presolve=100),
                Committee(presolve=100)]
    if grid == "committee":
        return [SBS(), Select("forest", presolve=100), Satzilla12(presolve=100),
                Committee(presolve=0), Committee(presolve=100),
                Committee(presolve=100, share=0.3), Committee(presolve=100, share=0.7)]
    if grid == "clf":
        return [SBS(), Select("forest"), Select("clf")]
    if grid == "balanced":
        out = [SBS(), Select("forest")]
        for t in (20, 50, 100, 250, 500):
            out += [Select("forest", presolve=t), Select("forest", presolve=t, balanced=True)]
        out += [ForestSchedule(objective="par"),
                ForestSchedule(presolve=100, objective="par", balanced=True)]
        return out
    return base + (conformal + par if grid == "full" else conformal[:2])


def splits_for(scenario: Scenario, split: str):
    if split == "random":
        return fold_indices(scenario)
    folds = family_folds(scenario)
    return [(np.flatnonzero(folds != f), np.flatnonzero(folds == f)) for f in np.unique(folds)]


REF = "Select(forest)"


def run(scenario: Scenario, split: str, grid: str, skip: frozenset = frozenset(),
        steps: tuple[str, ...] | None = None, seed: int = 0) -> dict:
    ctx = Context(scenario, grouped=split == "family", feature_steps=steps, seed=seed)
    folds = splits_for(scenario, split)
    n = scenario.n_instances
    vbs = ctx.cost.min(axis=1)
    out: dict = {"scenario": scenario.name, "split": split, "methods": {},
                 "feature_steps": list(steps) if steps else "all", "seed": seed}
    per_instance = {}
    for factory in methods(grid):
        name = factory.name
        if name in skip:
            continue
        cost = np.zeros(n)
        hit = np.zeros(n, dtype=bool)
        size = np.zeros(n)
        covered = np.full(n, np.nan)
        t0 = time.time()
        choices: list = []
        for train, test in folds:
            m = type(factory)(**_kwargs(factory)).fit(ctx, train)
            plans = m.plan(test)
            c, h = schedule_costs(
                scenario.runtime, scenario.solved, plans, test, scenario.cutoff, ctx.feature_cost, ctx.k
            )
            cost[test], hit[test] = c, h
            size[test] = [schedule_size(p) for p in plans]
            if isinstance(m, AutoHedge):
                choices.append(m.choice_)
            if isinstance(m, AutoCommittee):
                choices.append([m.share, float(m.disagree_.mean())])
            elif isinstance(m, Committee):
                choices.append(float(m.disagree_.mean()))
            if isinstance(m, AutoSteps):
                steps = "all" if m.steps_ is None else "+".join(m.steps_)
                choices.append(f"{steps}|{m.share_:g}" if m.final == "joint" else steps)
            if isinstance(m, ForestSchedule) and m.alpha is not None:
                sets = m.candidate_sets(test)
                good = m._good(test)
                covered[test] = [good[j, s].any() for j, s in enumerate(sets)]
                no_feat = ~ctx.has_features[test]
                covered[test[no_feat]] = np.nan
        per_instance[name] = cost
        out.setdefault("costs", {})[name] = [round(float(v), 3) for v in cost]
        out["methods"][name] = {
            "par10": float(cost.mean()),
            "solved": int(hit.sum()),
            "mean_size": float(size.mean()),
            "coverage": None if np.isnan(covered).all() else float(np.nanmean(covered)),
            "seconds": round(time.time() - t0, 1),
        }
        if choices:
            out["methods"][name]["fold_choices"] = [
                list(c) if isinstance(c, tuple) else c for c in choices
            ]
        print(f"  {name:<40} PAR10 {cost.mean():>9,.0f}  solved {hit.sum():>4}/{n}  "
              f"size {size.mean():4.2f}" + (f"  cov {np.nanmean(covered):.3f}" if not np.isnan(covered).all() else "")
              + f"  ({time.time() - t0:.0f}s)", flush=True)

    sbs = per_instance["SBS"].mean()
    for name, rec in out["methods"].items():
        rec["gap_closed"] = float((sbs - rec["par10"]) / (sbs - vbs.mean()))
    out["vbs"] = float(vbs.mean())
    out["vbs_solved"] = int(np.isfinite(ctx.times).any(axis=1).sum())

    ref = REF
    out["comparisons"] = []
    for name, cost in per_instance.items():
        if name in (ref, "SBS"):
            continue
        r = paired_costs(cost, per_instance[ref], name, ref)
        out["comparisons"].append(r.to_dict())
    return out


def _kwargs(m) -> dict:
    if isinstance(m, Select):
        return {"model": m.model, "presolve": m.presolve, "balanced": m.balanced,
                "target": m.target, "fam_weight": m.fam_weight}
    if isinstance(m, ForestSchedule):
        return {"alpha": m.alpha, "adaptive": m.adaptive, "presolve": m.presolve,
                "good_factor": m.good_factor, "n_inner": m.n_inner, "objective": m.objective,
                "balanced": m.balanced}
    if isinstance(m, Static):
        return {"objective": m.objective}
    if isinstance(m, Sunny):
        return {"k": m.k, "max_size": m.max_size}
    if isinstance(m, AutoCommittee):
        return {"presolve": m.presolve, "rule": m.rule}
    if isinstance(m, Committee):
        return {"presolve": m.presolve, "share": m.share}
    if isinstance(m, AutoSteps):
        return {"final": m.final, "presolve": m.presolve}
    if isinstance(m, ThreeS):
        return {"presolve_share": m.presolve_share, "k": m.k}
    if isinstance(m, Satzilla12):
        return {"top": m.top, "n_trees": m.n_trees, "presolve": m.presolve}
    return {}


def table(result: dict) -> str:
    lines = [f"### {result['scenario']} - {result['split']} folds", "",
             "| Method | PAR10 | solved | gap closed | mean size | coverage |", "|---|---:|---:|---:|---:|---:|"]
    for name, r in result["methods"].items():
        cov = "" if r["coverage"] is None else f"{r['coverage']:.3f}"
        lines.append(f"| {name} | {r['par10']:,.0f} | {r['solved']} | {100 * r['gap_closed']:.1f}% | "
                     f"{r['mean_size']:.2f} | {cov} |")
    lines.append(f"| VBS | {result['vbs']:,.0f} | {result['vbs_solved']} | 100% | 1 | |")
    lines += ["", f"Paired vs {REF} (negative = better than the reference):", ""]
    for c in result["comparisons"]:
        sig = "significant" if c["significant"] else "n.s."
        lines.append(f"- {c['name_a']}: {c['difference']:+,.0f} [{c['ci_low']:+,.0f}, {c['ci_high']:+,.0f}], "
                     f"p={c['p_value']:.2g}, {sig}")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenario", required=True)
    ap.add_argument("--split", choices=["random", "family", "both"], default="both")
    ap.add_argument("--grid", choices=["small", "full", "par", "presolve", "balanced", "clf", "robust", "autohedge", "competitors", "committee", "core", "steps", "autosteps", "hedge", "final", "joint"], default="full")
    ap.add_argument("--out")
    ap.add_argument("--skip", default="", help="comma-separated method names to leave out")
    ap.add_argument("--ref", default="Select(forest)", help="method every other one is compared with")
    ap.add_argument("--steps", default="all",
                    help="feature steps to probe: 'all', 'tud' (every tud_* step), or a comma list")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if "SAT20" in args.scenario:
        raise SystemExit("SAT20-MAIN is reserved for the pre-registered confirmation (E13).")
    global REF
    REF = args.ref
    scenario = Scenario.load(args.scenario)
    results = []
    for split in (["random", "family"] if args.split == "both" else [args.split]):
        print(f"== {scenario.name} / {split}", flush=True)
        steps = None
        if args.steps == "tud":
            steps = tuple(k for k in scenario.metadata["feature_steps"] if k.startswith("tud"))
        elif args.steps != "all":
            steps = tuple(args.steps.split(","))
        r = run(scenario, split, args.grid, frozenset(filter(None, args.skip.split(","))),
                steps, args.seed)
        print(table(r), flush=True)
        results.append(r)
    if args.out:
        Path(args.out).write_text(json.dumps(results, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
