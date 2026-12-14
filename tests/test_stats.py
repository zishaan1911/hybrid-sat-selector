import numpy as np

from hydrasat.eval.diagnostics import holm, sign_flip_test


def test_sign_flip_detects_a_mean_shift_the_signed_rank_test_misses():
    from scipy.stats import wilcoxon

    # The E12 pattern: many small costs of one sign (a pre-schedule's ~100 s on instances
    # both methods solve) and fewer large rescues of the other. The mean clearly favours the
    # method; the signed-rank test does not reject.
    delta = np.concatenate([np.full(150, 100.0), np.full(50, -5_000.0)])
    assert delta.mean() < 0
    assert sign_flip_test(delta, n_perm=20_000) < 0.01
    assert wilcoxon(delta).pvalue > 0.05


def test_signed_rank_can_reject_in_the_direction_opposite_to_the_mean():
    from scipy.stats import wilcoxon

    delta = np.concatenate([np.full(180, 100.0), np.full(20, -5_000.0)])
    assert delta.mean() < 0  # better on average
    assert wilcoxon(delta, alternative="greater").pvalue < 0.01  # "worse" by signed ranks
    assert sign_flip_test(delta, n_perm=20_000) < 0.01


def test_sign_flip_is_uniform_ish_under_the_null():
    rng = np.random.default_rng(1)
    p = [sign_flip_test(rng.normal(0, 1, 60), n_perm=2_000, seed=s) for s in range(40)]
    assert 0.25 < np.mean(p) < 0.75
    assert min(p) > 0


def test_holm_adjustment():
    assert holm([0.01, 0.04, 0.03]) == [0.03, 0.06, 0.06]
    assert holm([0.5]) == [0.5]
