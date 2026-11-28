"""Tests for the convergence comparison.

The property under test is that a precision change is judged against the
baseline's own seed-to-seed variation, so that ordinary run-to-run noise is
never reported as a precision effect, and a real regression still is.
"""

from __future__ import annotations

import pytest

from novatensor.measure import ConvergenceVerdict, compare_convergence


def test_difference_smaller_than_seed_variation_is_indistinguishable():
    """Baseline seeds span 0.07; the candidate sits inside that. Not a finding."""
    r = compare_convergence([2.01, 1.98, 2.05], [2.03, 2.00, 2.02])
    assert r.verdict is ConvergenceVerdict.INDISTINGUISHABLE
    assert r.is_safe
    assert r.effect_over_spread < 1.0
    assert "preserved" in r.describe()


def test_real_regression_is_caught():
    """A candidate ending 0.70 higher, where seeds span 0.04, is a regression."""
    r = compare_convergence([1.20, 1.18, 1.22], [1.90, 1.88, 1.93])
    assert r.verdict is ConvergenceVerdict.DEGRADED
    assert not r.is_safe
    assert r.precision_effect > 0
    assert r.effect_over_spread > 10


def test_candidate_ending_better_is_reported_not_celebrated():
    """Lower precision reaching a better loss signals an uncontrolled comparison."""
    r = compare_convergence([1.90, 1.88, 1.93], [1.20, 1.18, 1.22])
    assert r.verdict is ConvergenceVerdict.IMPROVED
    assert not r.is_safe  # "improved" is suspicious, not a pass


def test_single_seed_cannot_support_a_verdict():
    """One run each cannot separate a precision effect from seed variation."""
    r = compare_convergence([2.0], [2.1])
    assert r.verdict is ConvergenceVerdict.UNRELIABLE
    assert "seeds" in r.notes[0]


def test_non_finite_loss_is_unreliable_not_degraded():
    """A diverged run means the comparison failed, not that we measured a gap."""
    r = compare_convergence([1.2, 1.1, 1.3], [float("nan"), 2.0, 2.1])
    assert r.verdict is ConvergenceVerdict.UNRELIABLE
    assert any("non-finite" in n for n in r.notes)


def test_identical_baselines_do_not_divide_by_zero():
    """A deterministic baseline gives zero spread; the comparison must survive."""
    r = compare_convergence([1.5, 1.5, 1.5], [1.5001, 1.5001, 1.5001])
    assert r.seed_spread == 0.0
    assert r.verdict is ConvergenceVerdict.INDISTINGUISHABLE
    r2 = compare_convergence([1.5, 1.5, 1.5], [2.5, 2.5, 2.5])
    assert r2.verdict is ConvergenceVerdict.DEGRADED


def test_tolerance_is_configurable():
    """Tolerance is in pooled standard errors; 2.0 is roughly a 95% criterion."""
    base, cand = [1.00, 1.02, 1.04], [1.08, 1.09, 1.10]
    assert compare_convergence(base, cand).verdict is ConvergenceVerdict.DEGRADED
    loose = compare_convergence(base, cand, tolerance_in_sems=8.0)
    assert loose.verdict is ConvergenceVerdict.INDISTINGUISHABLE


def test_curve_divergence_is_measured_when_curves_are_given():
    """Endpoints can agree while the paths there differ; both are worth seeing."""
    r = compare_convergence(
        [1.0, 1.0, 1.0], [1.0, 1.0, 1.0],
        baseline_curves=[[2.0, 1.5, 1.0]] * 3,
        candidate_curves=[[2.0, 3.0, 1.0]] * 3,
    )
    assert r.verdict is ConvergenceVerdict.INDISTINGUISHABLE
    assert r.max_curve_divergence == pytest.approx(1.0)  # 3.0 vs 1.5 at midpoint


def test_mismatched_curve_lengths_are_tolerated():
    r = compare_convergence(
        [1.0, 1.0, 1.0], [1.0, 1.0, 1.0],
        baseline_curves=[[2.0, 1.5, 1.0]] * 3,
        candidate_curves=[[2.0, 1.5]] * 3,
    )
    assert r.max_curve_divergence == pytest.approx(0.0)


# --- the weaknesses found by running this for real ------------------------

def test_fully_converged_baseline_cannot_be_judged_on_its_endpoint():
    """The failure this gate exists for.

    On the first real run every configuration reached loss 0.0004 by memorising
    its data, the seed spread was 0.0001, and the endpoint test returned SAFE.
    It would have returned SAFE for a broken optimization too. A task where
    everything converges proves nothing, and saying so is the only honest
    output.
    """
    r = compare_convergence(
        [0.0004, 0.0004, 0.0005], [0.0004, 0.0005, 0.0005]
    )
    assert r.verdict is ConvergenceVerdict.UNRELIABLE
    assert r.endpoint_uninformative
    assert any("cannot discriminate" in n for n in r.notes)


def test_curve_divergence_ignores_the_vanishing_tail():
    """Relative gaps late in training are division by almost nothing.

    Measured on real curves this metric reported 242% divergence for a healthy
    configuration, because loss had fallen to 1e-4 and any absolute difference
    there is enormous in relative terms. Bounding the denominator is the fix,
    and it is the third time this exact pathology appeared in this project.
    """
    base = [[2.44, 1.2, 0.3, 0.01, 0.0004]] * 3
    cand = [[2.44, 1.3, 0.35, 0.03, 0.0005]] * 3

    bounded = compare_convergence(
        [0.5, 0.52, 0.54], [0.5, 0.53, 0.55],
        baseline_curves=base, candidate_curves=cand, tolerance_in_sems=99.0,
    )
    unbounded = compare_convergence(
        [0.5, 0.52, 0.54], [0.5, 0.53, 0.55],
        baseline_curves=base, candidate_curves=cand, curve_floor_fraction=0.0,
        tolerance_in_sems=99.0,
    )
    assert bounded.max_curve_divergence < 0.25
    assert unbounded.max_curve_divergence > 1.5


def test_rate_to_target_gives_a_verdict_when_endpoints_tie():
    """With endpoints tied at zero, learning speed is the remaining evidence."""
    r = compare_convergence(
        [0.0004, 0.0004, 0.0004], [0.0004, 0.0004, 0.0004],
        baseline_curves=[[2.4, 1.5, 0.8, 0.2, 0.0004]] * 3,
        candidate_curves=[[2.4, 2.2, 1.8, 1.4, 0.0004]] * 3,
        target_loss=1.0,
    )
    assert r.baseline_points_to_target == pytest.approx(2.0)
    assert r.candidate_points_to_target == pytest.approx(4.0)
    assert r.rate_ratio == pytest.approx(2.0)
    assert r.verdict is ConvergenceVerdict.DEGRADED
    assert "rate-to-target" in r.describe()


def test_equal_rates_with_tied_endpoints_passes():
    r = compare_convergence(
        [0.0004, 0.0004, 0.0004], [0.0004, 0.0004, 0.0004],
        baseline_curves=[[2.4, 1.5, 0.8, 0.2, 0.0004]] * 3,
        candidate_curves=[[2.4, 1.6, 0.9, 0.2, 0.0004]] * 3,
        target_loss=1.0,
    )
    assert r.verdict is ConvergenceVerdict.INDISTINGUISHABLE
    assert r.endpoint_uninformative
    assert "endpoint uninformative" in r.describe()


def test_a_non_trivial_loss_floor_restores_the_endpoint_test():
    """With label noise the loss plateaus well above zero and endpoints work again."""
    r = compare_convergence([0.62, 0.60, 0.64], [0.63, 0.61, 0.62])
    assert r.verdict is ConvergenceVerdict.INDISTINGUISHABLE
    assert not r.endpoint_uninformative


def test_comparison_reports_its_own_sensitivity():
    """A pass must carry the size of the effect it could have detected."""
    r = compare_convergence([0.4773, 0.4530, 0.7749], [0.5564, 0.5456, 0.6263])
    assert r.verdict is ConvergenceVerdict.INDISTINGUISHABLE
    assert abs(r.precision_effect) < r.min_detectable_effect
    assert r.min_detectable_effect == pytest.approx(2 * r.pooled_sem, rel=1e-6)
    assert "could only detect" in r.sensitivity_note
    assert "3 seeds" in r.sensitivity_note


def test_threshold_uses_standard_error_not_range():
    """The statistical error this design exists to avoid.

    A range can only grow as observations are added, so a range-based threshold
    loosens with more data. Measured for real: going from 3 seeds to 7 made the
    range-based sensitivity worse (0.3219 -> 0.3653), which made the advice "add
    seeds to tighten this" exactly backwards. The standard error of the mean
    falls as 1/sqrt(n), so it is the correct yardstick for comparing means.

    On the same seven-seed data, the correct threshold is roughly a third of
    what the range gave.
    """
    base = [0.5765, 0.4826, 0.3646, 0.4457, 0.7300, 0.5818, 0.5797]
    cand = [0.5564, 0.5456, 0.6263, 0.8160, 0.5537, 0.5900, 0.7608]
    r = compare_convergence(base, cand)

    # the descriptive range is still reported, and is much larger
    assert r.seed_spread == pytest.approx(0.3654, abs=1e-3)
    assert r.min_detectable_effect < r.seed_spread / 2
    # and the verdict is driven by standard errors
    assert r.effect_in_sems == pytest.approx(1.62, abs=0.05)
    assert r.verdict is ConvergenceVerdict.INDISTINGUISHABLE
    # a pass at 1.6 SE is marginal, and must be described as such
    assert "marginally" in r.sensitivity_note


def test_a_comfortable_pass_is_distinguished_from_a_marginal_one():
    base = [0.5765, 0.4826, 0.3646, 0.4457, 0.7300, 0.5818, 0.5797]
    bf16 = [0.5149, 0.4421, 0.4994, 0.5878, 0.5422, 0.5769, 0.5174]
    r = compare_convergence(base, bf16)
    assert abs(r.effect_in_sems) < 1.0
    assert "comfortably" in r.sensitivity_note


def test_curve_divergence_uses_median_across_seeds_not_maximum():
    """A maximum over seeds grows with seed count, like a range does.

    Measured for real: the same healthy configuration reported 36% divergence
    at 3 seeds and 87% at 7, purely because the statistic was a maximum. The
    median is stable as seeds are added.
    """
    good = [[2.4, 1.5, 0.8]]
    outlier = [[2.4, 2.1, 0.8]]
    base = [[2.4, 1.5, 0.8]] * 7
    cand = good * 6 + outlier

    r = compare_convergence([0.5] * 7, [0.5] * 7,
                            baseline_curves=base, candidate_curves=cand)
    # one discrepant seed out of seven must not dominate the reported figure
    assert r.max_curve_divergence == pytest.approx(0.0, abs=1e-9)


def test_tighter_baselines_give_better_sensitivity():
    """Consistent baseline runs are what make a small effect detectable."""
    loose = compare_convergence([0.45, 0.48, 0.77], [0.5, 0.5, 0.5])
    tight = compare_convergence([0.45, 0.46, 0.47], [0.5, 0.5, 0.5])
    assert tight.min_detectable_effect < loose.min_detectable_effect
    # and the same candidate effect is now large enough to be caught
    assert loose.verdict is ConvergenceVerdict.INDISTINGUISHABLE
    assert tight.verdict is ConvergenceVerdict.DEGRADED
