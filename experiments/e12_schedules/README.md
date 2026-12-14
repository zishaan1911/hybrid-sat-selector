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

Added during development, as the results below called for them:

5. **Competitors** (`competitors.py`), re-implemented on the same folds and simulator: ISAC
   (k-means over features, best solver per cluster), 3S (10 % static pre-schedule + kNN), and
   SATzilla-2012 (cost-sensitive pairwise random-forest voting over the 10 solvers that
   contribute most to the training oracle), with and without the 100 s pre-schedule.
6. **Disagreement hedging** (`hedge.Committee`). The forest and SATzilla-2012 each pick a
   solver after probing. If they agree, that solver gets the remaining time; if not, the one
   the forest predicts faster runs for `share` of it and the other for the rest.
7. **Learnt hedge** (`hedge.AutoCommittee`). The share is chosen from {0, 0.3, 0.5, 0.7, 1} by
   inner cross-validation on the training fold (family-grouped when families are held out):
   1 is the forest alone, 0 is SATzilla-2012 alone. The `[1se]` variant keeps share 1 unless
   another share beats it by more than one standard error of the paired inner-CV difference.
8. **Cost-aware probing** (`steps.AutoSteps`). ASlib records each feature step's cost per
   instance, so a method can probe a subset and be charged exactly that subset's cost (the
   `FEATURES` slot carries it). Candidates are the cheapest 1, 2, 4, 8 … steps (closed under
   their prerequisites) and all steps; `AutoSteps[select|sched|committee|autocommittee]`
   choose the subset by inner CV with Presolve+Select(forest), and `AutoSteps[joint]` chooses
   subset and share together with the committee itself, 1-SE toward all features + forest.
9. **AutoHedge** (`methods.AutoHedge`): inner CV over pre-schedule budget × {select, schedule}.

## Protocol

* **Development:** SAT18-EXP and SAT03-16_INDU, random and family-held-out folds. Every
  configuration tried is reported below, including the ones that lost.
* **Confirmation:** SAT20-MAIN is not run by this script (it refuses). Once the configuration is
  frozen, hypotheses and the exact command are committed *before* the first SAT20-MAIN schedule
  run (E13). Disclosure: E1–E9 used SAT20-MAIN for *selection* on a 4-solver subset (E9: −29.7%
  gap closed with families held out); no schedule has been evaluated on it.

## Results

PAR10 in seconds (cutoff 5,000 s); *gap closed* = (SBS − method) / (SBS − VBS). Paired tests
are per instance against a named reference: 95 % bootstrap CI of the mean difference and a
Wilcoxon signed-rank test; **significant** means p < 0.05 *and* a CI that excludes 0 (the rule
fixed before E12 started). Every local table, wins and losses, is regenerated by
`python scripts/e12_tables.py` into [TABLES.md](TABLES.md).

**Platforms.** Runs marked *local* ran on the project machine (Python 3.14, scikit-learn
1.10.0); runs marked *Colab* on a Colab CPU runtime (Python 3.13, scikit-learn 1.10.0). Folds
are identical, SATzilla-2012 numbers are identical, but forest-based numbers drift by about
1–2 %, so comparisons are only ever made within one run. Colab result files were not
archived; their tables below are transcribed from the run logs, and every run can be redone
with the command in its row label (`scripts/e12_schedules.py --grid … --seed …`).

### Headline: unseen families

Family-held-out folds, seed 0, local.

| Method | SAT18-EXP PAR10 | gap closed | INDU PAR10 | gap closed |
|---|---:|---:|---:|---:|
| SBS | 23,213 | 0 % | 10,620 | 0 % |
| ISAC | 24,039 | −6.2 % | 10,949 | −9.1 % |
| SUNNY | 22,617 | 4.5 % | 10,587 | 0.9 % |
| SATzilla-2012 | 22,880 | 2.5 % | 9,724 | 24.7 % |
| 3S | 19,037 | 31.2 % | 10,234 | 10.6 % |
| Select(forest) | 21,170 | 15.3 % | 10,096 | 14.4 % |
| Presolve100+SATzilla-2012 | 19,061 | 31.1 % | 9,582 | 28.6 % |
| **Presolve100+Select(forest)** | **16,926** | **47.0 %** | 9,932 | 19.0 % |
| Presolve100+ForestSched[par] | 17,619 | 41.8 % | 9,462 | 31.9 % |
| *cheap probing (tud steps, 11 s):* | | | | |
| Presolve100+Select(forest) | – | – | 9,526 | 30.2 % |
| Presolve100+SATzilla-2012 | – | – | 8,907 | 47.2 % |
| **Presolve100+AutoCommittee** | – | – | **8,858** | **48.6 %** |
| VBS | 9,841 | 100 % | 6,992 | 100 % |

SAT18-EXP has a single feature step (0.1 s), so cheap probing does not apply to it.

What the development data support, in order of strength:

1. **Pre-scheduling before probing is the most robust gain under family shift.** On SAT18-EXP
   with families held out, Presolve100+Select(forest) beats Select(forest) by 4,244 PAR10
   (CI [−5,701, −2,833], significant) and every budget from 20 s to 500 s is significantly
   better than none. On INDU every budget from 20 s to 250 s is significantly better
   (−135 to −212); 500 s is not. On random folds the effect is small (SAT18 −99, n.s.; INDU
   −130, significant). Mechanism (SAT18, family folds): selection timed out on 44 instances
   that some solver solves in ≤ 100 s; the pre-schedule rescued 30 and lost none, at about
   100 s on instances that were solved anyway. The response to the budget is lumpy on SAT18
   (20 s: 36.6 %, 100 s: 47.0 %, 250 s: 38.8 %, 500 s: 47.1 % gap closed): with ~35 test
   instances per fold a few rescued instances move PAR10 a lot.
2. **Cheap probing beats full probing on INDU.** Same platform, paired per instance, families
   held out: the tud steps (11 s mean) against all 16 steps (170 s mean) are significantly
   better for every pipeline — Presolve100+Select −406 [−682, −133], Presolve100+ForestSched
   −349 [−628, −79], Select −567 [−869, −268]. Going cheaper still (tud_base, 0.8 s) helps the
   forest selector but loses the schedule's gain; the basic SATzilla steps alone are not
   significantly different from all features. The best subset depends on the model.
3. **Which model to trust on disagreements depends on the scenario, and it can be learnt.**
   SATzilla-2012's pairwise vote is the best single selector on INDU with families held out,
   on INDU random folds with tud probing, and on SAT18 random folds, and among the worst on
   SAT18 with families held out (+2,135 to +2,842 PAR10 against Presolve100+Select).
   AutoCommittee learns the share per training fold: it chose SATzilla (share 0) in 7–9 of
   10 folds on every INDU family-fold run, and mostly hedged (share 0.3) on SAT18 random
   folds.
   * SAT18 random folds (Colab, three seeds): AutoCommittee −1,729, −1,455, −1,324 against
     Presolve100+Select, all significant; the best method on that split (70.1 %, 67.7 %,
     68.9 % gap closed).
   * INDU, tud probing, families held out: 8,858 (48.6 %), the best number on INDU; −668
     [−1,023, −318] against Presolve100+Select (Wilcoxon p = 0.14, so n.s. by the rule).
     Random folds: −181 [−359, −18], significant.
   * **Loss:** SAT18 with families held out, AutoCommittee is worse than Presolve100+Select
     in all three seeds (+241, +637, +767; none significant). With ~35 test instances per
     fold the inner-CV estimate of the share is noisy (it chose 0.3, 0.7 and 1.0 across
     folds). The one-standard-error variant below is the response.
4. **Per-instance schedules help on INDU, not on SAT18.** Presolve100+ForestSched[par] closes
   31.9 % on INDU families against 19.0 % for Presolve100+Select (−470 [−837, −113]), and 41.5 %
   with tud probing; on SAT18 it is never better than selection after the pre-schedule.

### Against the competitors

Paired against Presolve100+Select(forest), local, seed 0 (negative = competitor better).

| | SAT18 random | SAT18 families | INDU random | INDU families |
|---|---|---|---|---|
| ISAC | +1,898 n.s. | **+7,113 sig.** | **+664 sig.** | **+1,018 sig.** |
| 3S | +1,264 n.s. | **+2,111 sig.** | **+572 sig.** | +302 n.s. |
| SUNNY | +1,091 n.s. | **+5,691 sig.** | **+895 sig.** | **+656 sig.** |
| SATzilla-2012 | −984 n.s. | +5,954 n.s.¹ | +241 n.s. | −207 n.s. |
| Presolve100+SATzilla-2012 | **−1,244 sig.** | +2,135 n.s.¹ | +78 n.s. | −350 n.s.¹ |

¹ The bootstrap CI excludes 0 ([+3,966, +8,012], [+604, +3,706], [−704, −5]) but the Wilcoxon
test does not reject. This happens throughout E12 and has a cause: a pre-schedule adds about
100 s to every instance that both methods solve (many small differences of one sign) and
rescues a few timeouts (few large differences of the other sign). The signed-rank test is
about the typical per-instance difference; PAR10 is a mean. The rule is kept for E12 as fixed;
the E13 pre-registration proposes a test of the mean instead, decided before SAT20-MAIN is
touched.

So: our pipelines beat ISAC, 3S and SUNNY everywhere they differ significantly, and beat
SATzilla-2012 by a large margin on SAT18 with families held out. On INDU, and on SAT18 random
folds, SATzilla-2012's pairwise vote is the stronger *selector*, which is why the final
method learns when to defer to it rather than discarding it.

### Seeds and variance

Forest-based numbers move with the seed. INDU, families held out, Presolve100+Select(forest):
9,932 (local, seed 0); 10,174, 9,735, 10,081 (Colab, seeds 0–2). SAT18 families: 16,926
(local), 16,903 / 16,900 / 16,635 (Colab, seeds 0–2). Differences between methods inside one
run are paired and far more stable than these levels, but single-seed differences of a few
hundred PAR10 on INDU should not be over-read; E13 averages over seeds.

### What was tried and dropped

* **Conformal candidate sets** (the method this experiment set out to study). On SAT18 the
  coverage fell below target under family shift (0.875 at α = 0.1, calibration grouped by
  family; INDU met it, 0.910). Restricting the schedule to the set never helped with families
  held out: SAT18 19.4k–20.3k against 17.9k for the unrestricted ForestSched, INDU 9,608
  against 9,462, and a tie in one setting (SAT18, PAR objective with a pre-schedule: 17,591
  against 17,619). Exchangeability does not hold across families.
* **Family-balanced pre-schedules** (`b` suffix): no better than plain ones on INDU, much worse
  at 50 s and 100 s on SAT18 (−1,121 and −1,266 against −2,701 and −4,244).
* **Relative-regret and family-weighted forest targets:** significantly worse than the plain
  forest on SAT18 with families held out (+1,782 to +2,861).
* **Fixed-share committee without a pre-schedule:** significantly worse on SAT18 families
  (+3,440) — the hedge does not replace the pre-schedule.
* **AutoHedge** (inner CV over budget × select/schedule): INDU random 8,876 (−224 against
  Select, significant), but on families it did not beat its own components (SAT18 17,650 vs
  16,926 for Presolve100+Select; INDU 9,798 vs 9,462 for Presolve100+ForestSched).
* **AutoSteps scored with the forest selector** chose the cheapest subsets (0.8 s) in most
  folds. That suits the forest (Colab, INDU families: AutoSteps[sched] 9,260, −915 against
  Presolve100+Select with all features, significant), but starves SATzilla-2012, which needs
  the richer tud set (Colab, seed 1: AutoSteps[autocommittee] 9,662 against 9,390 for
  AutoCommittee on the fixed tud set). Hence AutoSteps[joint].

### AutoCommittee[1se] and AutoSteps[joint]

(running — results are added here when batch 3 finishes)
