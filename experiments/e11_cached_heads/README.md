# E11 — New heads on E10's encoders: what generalises to unseen families?

**Status: SAT18-EXP exploration done; INDU confirmatory test pre-registered below, not yet run.**

E10 trained the encoder and tested four comparisons fixed in advance. Its family-held-out run
showed something those comparisons did not ask about: the *untrained* encoder kept most of its
skill on unseen families while the SATzilla features lost almost all of theirs. E11 follows that
up using only what E10 cached — the embedding of every instance under each encoder — so every
run here is a set of tree heads on CPU, no GPU training.

Script: [`scripts/e11_cached_heads.py`](../../scripts/e11_cached_heads.py). Run on Colab next to
the E10 cache (scikit-learn 1.6.1, numpy 2.4.6, the same environment as E10's GPU runs).

## Exploration on SAT18-EXP (hypotheses chosen after seeing E10)

Four proposal solvers, the 333 instances with a graph, E10's GPU encoders (100k-clause budget,
dim 64). PAR10 in seconds, pooled over 10 outer folds; gap closed between SBS and VBS. Bootstrap
CI and Wilcoxon must both agree for "significant".

| selector | random folds | | families held out (65 families) | |
|---|---|---|---|---|
| | PAR10 | gap | PAR10 | gap |
| SBS | 23,763 | 0.0% | 24,146 | 0.0% |
| Feat-clf | 18,815 | 71.5% | 23,303 | 11.5% |
| Feat-reg | 19,562 | 60.7% | 23,548 | 8.2% |
| Untrained-graph-clf | 18,694 | 73.2% | **20,587** | **48.7%** |
| Untrained-hybrid-clf | 18,803 | 71.6% | 25,226 | −14.8% |
| Untrained-stacked (ridge) | 19,418 | 62.7% | 23,393 | 10.3% |
| Contrastive-graph-clf | 18,841 | 71.1% | 23,932 | 2.9% |
| Contrastive-hybrid-clf | 18,805 | 71.6% | 23,738 | 5.6% |
| Contrastive-stacked (ridge) | 19,276 | 64.8% | 22,907 | 17.0% |
| BranchSelect (family inner) | — | — | 21,803 | 32.1% |
| BranchSelect (random inner) | 19,084 | 67.6% | 21,965 | 29.8% |
| VBS | 16,838 | 100% | 16,838 | 100% |

`BranchSelect` picks one representation per outer fold — Feat-clf, Untrained-graph-clf,
Untrained-hybrid-clf or Contrastive-graph-clf — by 5-fold inner CV, then refits it. "Family
inner" groups the inner folds by family, copying the outer protocol.

| | comparison (families held out unless stated) | difference | 95% CI | Wilcoxon p | verdict |
|---|---|---|---|---|---|
| H1 | Contrastive-graph-clf vs Feat-clf | +628 s | [−559, +1,903] | 0.46 | not significant |
| H2 | Contrastive-graph-clf vs Untrained-graph-clf | +3,345 s | [+1,868, +4,911] | 2×10⁻⁶ | **significant: contrastive worse** |
| H3 | BranchSelect (family) vs Feat-clf | −1,501 s | [−2,665, −450] | 0.0006 | **significant: BranchSelect better** |
| H4 | BranchSelect (family) vs Untrained-graph-clf | +1,216 s | [+164, +2,371] | 0.005 | **significant: BranchSelect worse** |
| H5 | BranchSelect (random) vs Feat-clf, random folds | +269 s | [−23, +698] | 1.0 | not significant |

What this says, with the caveat that these hypotheses were chosen after seeing E10:

- **Label-free pretraining did not buy generalisation.** The contrastive encoder lost the
  untrained encoder's family robustness (H2) and is no better than the features (H1). Its
  objective — two subsamples of one formula embed together — rewards recognising *which formula*,
  which may be close to recognising its family.
- **Any fusion with the features gave the robustness back.** Early fusion (−14.8%) and stacking
  (10.3%) both fall to the features' level: the trees and the ridge meta-model lean on features
  that separate the training families.
- **Choosing the branch by inner CV recovers part of it** (H3: 32.1% against the features' 11.5%)
  but not all (H4): with 7–9 families per inner fold, the inner estimate of which branch
  generalises is too noisy — it picked the graph branch in 3 of 10 folds.
- **Nothing here costs anything on random folds** (H5), and nothing gains either.

The untrained-graph vs features comparison itself — the effect everything above circles — was
never a hypothesis in E10 or here, so it is not claimed. It is the confirmatory test below.

## Pre-registered confirmatory test: SAT03-16_INDU, families held out

Fixed in commit `1c95b77` (2026-12-14 02:24 +08:00). **Correction to that commit's wording:**
E10's INDU run had already written its *untrained* embedding to the cache at 02:21, three
minutes earlier; it had not been opened or evaluated by anything in E11 when the hypotheses
were committed. The INDU *contrastive* embedding did not exist yet. INDU is new data for this
question (E11 explored only SAT18-EXP): all 10 solvers,
the instances with a graph (E10's INDU report fixes the set), 259 inferred families, E10's GPU
encoder settings (50k-clause budget, dim 64), `eval/splits.with_family_folds`, scikit-learn 1.6.1.

| | comparison | prediction |
|---|---|---|
| C1 | Untrained-graph-clf vs Feat-clf (HGB, cost-sensitive) | graph better |
| C2 | Untrained-graph-clf vs Feat-clf (RF, cost-sensitive) — E9's best INDU selector on held-out families | graph better |
| C3 | Contrastive-graph-clf vs Untrained-graph-clf | contrastive worse (replicates H2) |

Same test as everywhere else (paired bootstrap CI and Wilcoxon, both must agree). All three are
reported whatever they show. Command, once `indu_supervised_gpu.json` and the INDU contrastive
encoder exist:

    python scripts/e11_cached_heads.py --confirm --all-solvers --scenario data/SAT03-16_INDU \
        --report experiments/e10_training/results/indu_supervised_gpu.json \
        --out data/e11_confirm_indu.json

## Reproducibility notes found on the way

- **scikit-learn's version moves the feature regressor.** Same code, instances and folds:
  Feat-reg PAR10 18,680 under 1.10.0 and 19,562 under 1.6.1 (Feat-clf identical). E10's training
  reports now record library versions.
- **It also moves the family folds.** `GroupKFold` assigns families to folds differently across
  versions: the family-held-out SBS is 24,146 under 1.6.1 and 23,345 under 1.10.0 on the same
  instances. Family-split numbers are comparable only within one scikit-learn version.
