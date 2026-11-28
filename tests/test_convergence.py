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
    base, cand = [1.00, 1.02, 1.04], [1.08, 1.09, 1.10]
    assert compare_convergence(base, cand).verdict is ConvergenceVerdict.DEGRADED
    loose = compare_convergence(base, cand, tolerance_in_spreads=3.0)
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
        baseline_curves=base, candidate_curves=cand,
    )
    unbounded = compare_convergence(
        [0.5, 0.52, 0.54], [0.5, 0.53, 0.55],
        baseline_curves=base, candidate_curves=cand, curve_floor_fraction=0.0,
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
    """A pass must carry the size of the effect it could have detected.

    Measured for real: baseline seeds of 0.4773, 0.4530 and 0.7749 gave a
    spread of 0.3219, so the test could only rule out regressions larger than
    that. fp16's actual effect was 0.0077 -- forty times smaller than the
    detection threshold. Reporting that as "convergence preserved" without the
    sensitivity would be an overclaim.
    """
    r = compare_convergence([0.4773, 0.4530, 0.7749], [0.5564, 0.5456, 0.6263])
    assert r.verdict is ConvergenceVerdict.INDISTINGUISHABLE
    assert r.min_detectable_effect == pytest.approx(0.3219, abs=1e-4)
    assert abs(r.precision_effect) < r.min_detectable_effect
    assert "could only detect" in r.sensitivity_note
    assert "3 seeds" in r.sensitivity_note


def test_tighter_baselines_give_better_sensitivity():
    """Consistent baseline runs are what make a small effect detectable."""
    loose = compare_convergence([0.45, 0.48, 0.77], [0.5, 0.5, 0.5])
    tight = compare_convergence([0.45, 0.46, 0.47], [0.5, 0.5, 0.5])
    assert tight.min_detectable_effect < loose.min_detectable_effect
    # and the same candidate effect is now large enough to be caught
    assert loose.verdict is ConvergenceVerdict.INDISTINGUISHABLE
    assert tight.verdict is ConvergenceVerdict.DEGRADED
