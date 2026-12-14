# E12 — Per-instance schedules and conformal candidate sets under family shift

E9 measured the project's largest effect: selectors that close two thirds of the SBS–VBS gap on
ASlib's random folds close almost none of it once the instance's *family* was absent from
training. E10/E11 asked whether a better representation fixes that; this experiment asks a
different question: **if the model cannot be trusted on a new family, can the decision be made
robust to its mistakes instead?**

Selection bets the whole cutoff on one solver. A *schedule* hedges: several solvers get slices
of the cutoff, so a wrong first guess costs a slice rather than the instance. Schedules are old
(3S, SUNNY, ASAP, Run2Survive), but how much to hedge is set by a model that is itself
overconfident on unseen families. The method studied here sets it with **conformal prediction
calibrated on held-out families**, which gives a candidate set with a stated coverage guarantee
for a new family.

## Method

`src/hydrasat/schedules/` — all scored exactly on ASlib's recorded runtimes.

1. **Simulation** (`core.run_schedule`). A schedule is an ordered list of (solver, budget)
   slots, each run from scratch (no resumption — the assumption 3S, SUNNY and ASAP make, and the
   only one ASlib's single runtime per pair supports). A `FEATURES` slot charges the instance's
   recorded feature-extraction time, so pre-solving before probing and probing overruns are
   accounted for. PAR10 over the whole schedule.
2. **Forest similarity** (`methods.Forest`). A multi-output random forest regresses every
   solver's log PAR10 from the SATzilla features; its leaves give weights over training
   instances (Meinshausen 2006).
3. **Forest-weighted schedule** (`ForestSchedule`, α = none). For a test instance, the ratio
   greedy for min-sum set cover (`core.greedy_schedule`) over the training instances' *true*
   runtimes, weighted by similarity. Timeouts stay timeouts and cross-solver correlation is kept;
   nothing is imputed.
4. **Conformal candidate set** (`ForestSchedule`, α set). Score of solver *a* = predicted
   log-regret `m_a(x) − min_b m_b(x)` (optionally divided by the forest's weighted spread —
   "adaptive"). Calibration instances come from cross-fitting inside the training fold, grouped
   by family when families are held out. An instance's nonconformity is the smallest score of
   any solver within a factor 2 of its best cost. The set `C(x) = {a : score ≤ q̂}`, q̂ the
   conformal (1 − α) quantile, contains a near-best solver with probability ≥ 1 − α for an
   exchangeable test instance. The schedule is step 3 restricted to `C(x)`.

Baselines on the same folds and code: SBS; one static greedy schedule; Select (Feat-clf, the
project's cost-sensitive HGB classifier, and argmin of the forest); Presolve100+Select (3S /
ASAP structure: static pre-schedule before probing); SUNNY (k = √n neighbours, greedy covering
subset of ≤ 4 solvers, proportional slices — the subset is greedy rather than exhaustive).
Full portfolios: 37 solvers on SAT18-EXP, 10 on SAT03-16_INDU, 67 on SAT20-MAIN.

## Protocol

* **Development:** SAT18-EXP and SAT03-16_INDU, random and family-held-out folds. Every
  configuration tried is reported below, including the ones that lost.
* **Confirmation:** SAT20-MAIN is not run by this script (it refuses). Once the configuration is
  frozen, hypotheses and the exact command are committed *before* the first SAT20-MAIN schedule
  run (E13). Disclosure: E1–E9 used SAT20-MAIN for *selection* on a 4-solver subset (E9: −29.7%
  gap closed with families held out); no schedule has been evaluated on it.

## Results

(pending)
