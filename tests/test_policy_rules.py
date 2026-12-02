"""Tests for the specific acceptance rules chosen for NovaTensor.

`test_policy_contract.py` constrains any reasonable policy. This file pins down
*our* policy, so that changing one of these decisions requires changing a test
and is therefore a deliberate act rather than a regression.
"""

from __future__ import annotations

import pytest

from novatensor.measure.stats import Comparison, Summary, Verdict, WallClockComparison
from novatensor.policy import (
    MIN_EQUIVALENCE_BATCHES,
    MIN_WORTHWHILE_SPEEDUP,
    NORM_RATIO_TOLERANCE,
    EquivalenceCheck,
    Risk,
    should_accept,
)


def _s(label, median):
    return Summary(
        label=label, n=40, median_s=median, mad_s=median * 0.01,
        p05_s=median * 0.98, p95_s=median * 1.02, min_s=median * 0.97,
    )


def steady(verdict, speedup=1.5, notes=()):
    return Comparison(
        baseline=_s("baseline", 0.1), candidate=_s("candidate", 0.1 / speedup),
        speedup=speedup, ci_low=speedup * 0.96, ci_high=speedup * 1.04,
        confidence=0.95, verdict=verdict, notes=notes,
    )


def wall(speedup=1.5, overhead=0.0, breakeven=0):
    return WallClockComparison(
        baseline_total_s=4.0, candidate_total_s=4.0 / speedup,
        speedup=speedup, overhead_s=overhead, breakeven_steps=breakeven,
    )


def equiv(dev=1e-5, non_finite=False, batches=8, norm_ratio=1.0):
    return EquivalenceCheck(
        direction_deviation=dev,
        norm_ratio=norm_ratio,
        produced_non_finite=non_finite,
        batches_compared=batches,
    )


# --- rule 1b: the reference itself is broken --------------------------------

def _eq_reference_broken(candidate_non_finite=False):
    return EquivalenceCheck(
        direction_deviation=0.0, norm_ratio=1.0,
        produced_non_finite=candidate_non_finite, batches_compared=0,
        reference_non_finite=True,
    )


@pytest.mark.parametrize("risk", list(Risk))
def test_a_broken_reference_is_never_accepted_and_is_not_blamed_on_the_candidate(risk):
    """If the original configuration's own gradients are NaN there is nothing to
    compare against. That is "could not verify", and it must hold at every risk
    level: a model that does not train does not become safe to alter because the
    user asked for aggressive."""
    d = should_accept(steady(Verdict.FASTER), wall(), _eq_reference_broken(), risk)
    assert not d.accept
    assert "could not verify" in d.reason
    assert "original" in d.reason
    assert "produced NaN" not in d.reason     # not the candidate's fault


def test_a_broken_reference_outranks_a_non_finite_candidate():
    """When the reference is NaN the candidate is expected to be NaN too."""
    d = should_accept(steady(Verdict.FASTER), wall(),
                      _eq_reference_broken(candidate_non_finite=True), Risk.BALANCED)
    assert "could not verify" in d.reason


def test_reference_flag_defaults_to_false_so_existing_callers_are_unaffected():
    assert equiv().reference_non_finite is False
    assert should_accept(steady(Verdict.FASTER), wall(), equiv(0.0), Risk.BALANCED).accept


# --- rule 2: thin evidence -------------------------------------------------

@pytest.mark.parametrize("risk", [Risk.CONSERVATIVE, Risk.BALANCED])
def test_thin_equivalence_evidence_blocks_acceptance(risk):
    d = should_accept(steady(Verdict.FASTER), wall(), equiv(dev=0.0, batches=1), risk)
    assert not d.accept
    assert "batch" in d.reason


def test_aggressive_waives_the_evidence_requirement():
    d = should_accept(
        steady(Verdict.FASTER), wall(), equiv(dev=0.0, batches=1), Risk.AGGRESSIVE
    )
    assert d.accept


def test_threshold_boundary_is_inclusive():
    """Exactly MIN_EQUIVALENCE_BATCHES must be enough, not one short."""
    ok = should_accept(
        steady(Verdict.FASTER), wall(),
        equiv(dev=0.0, batches=MIN_EQUIVALENCE_BATCHES), Risk.BALANCED,
    )
    assert ok.accept


# --- rule 3: deviation tolerance ------------------------------------------

def test_mixed_precision_deviation_passes_balanced_but_not_conservative():
    """Measured bf16 direction deviation (~1e-5) must pass balanced, fail strict.

    The value here is calibrated against a real RTX 3050 measurement rather
    than guessed. An earlier version of this test used 2.1e-3, a number taken
    from an elementwise metric that has since been replaced; see
    `adapters/equivalence.py` for why that metric was wrong.
    """
    e = equiv(dev=1e-5)
    assert should_accept(steady(Verdict.FASTER), wall(), e, Risk.BALANCED).accept
    assert not should_accept(steady(Verdict.FASTER), wall(), e, Risk.CONSERVATIVE).accept


def test_rejection_tells_the_user_how_to_override():
    d = should_accept(steady(Verdict.FASTER), wall(), equiv(dev=1e-5),
                      Risk.CONSERVATIVE)
    assert "risk level" in d.reason


# --- rule 5: unreliable measurement ---------------------------------------

def test_unreliable_keeps_the_users_configuration_by_default():
    """The promise is 'we proved it'. Applying an unproven change breaks it."""
    notes = ("candidate timings too noisy (MAD/median = 0.41)",)
    d = should_accept(steady(Verdict.UNRELIABLE, notes=notes), wall(), equiv(0.0),
                      Risk.BALANCED)
    assert not d.accept
    assert "noisy" in d.reason
    assert "original configuration" in d.reason


def test_unreliable_is_applied_only_at_aggressive_and_says_so():
    d = should_accept(steady(Verdict.UNRELIABLE), wall(), equiv(0.0), Risk.AGGRESSIVE)
    assert d.accept
    assert "unproven" in d.reason


@pytest.mark.parametrize("speedup", [0.6, 0.99])
def test_aggressive_never_applies_an_unreliable_candidate_that_measured_slower(speedup):
    """'Too noisy to prove' is not 'too noisy to tell which way it points'.

    Aggressive accepts what it could not verify, but the point estimate is still
    evidence: a candidate whose best guess is slower must not be applied.
    """
    d = should_accept(steady(Verdict.UNRELIABLE, speedup), wall(speedup), equiv(0.0),
                      Risk.AGGRESSIVE)
    assert not d.accept
    assert "slower" in d.reason
    assert f"{speedup:.3f}x" in d.reason


@pytest.mark.parametrize("speedup", [1.0, 1.5])
def test_aggressive_still_applies_an_unreliable_candidate_that_is_not_slower(speedup):
    d = should_accept(steady(Verdict.UNRELIABLE, speedup), wall(speedup), equiv(0.0),
                      Risk.AGGRESSIVE)
    assert d.accept
    assert "unproven" in d.reason


def test_unreliable_and_slower_is_still_rejected_at_the_other_levels():
    for risk in (Risk.CONSERVATIVE, Risk.BALANCED):
        d = should_accept(steady(Verdict.UNRELIABLE, 0.6), wall(0.6), equiv(0.0), risk)
        assert not d.accept


# --- rule 6: trivial gains ------------------------------------------------

def test_sub_threshold_gain_is_not_worth_the_churn():
    tiny = MIN_WORTHWHILE_SPEEDUP - 0.01
    d = should_accept(steady(Verdict.FASTER, tiny), wall(tiny), equiv(0.0),
                      Risk.BALANCED)
    assert not d.accept
    assert "threshold" in d.reason


# --- rule 7: wall-clock amortisation --------------------------------------

@pytest.mark.parametrize("risk", list(Risk))
def test_faster_per_step_but_slower_overall_with_no_startup_cost_is_rejected(risk):
    """The two measurements disagree and nothing explains why.

    A startup cost is the only legitimate reason for a per-step win to lose on
    wall clock. With none recorded (breakeven 0), accepting would claim the
    candidate "pays for itself after 0 steps" while the run as a whole was slower.
    """
    d = should_accept(
        steady(Verdict.FASTER, 1.5), wall(0.995, overhead=0.0, breakeven=0),
        equiv(0.0), risk,      # zero deviation: reach the wall-clock rule at every level
    )
    assert not d.accept
    assert "disagree" in d.reason
    assert "after 0 steps" not in d.reason


def test_a_real_startup_cost_with_a_finite_breakeven_is_still_accepted():
    d = should_accept(
        steady(Verdict.FASTER, 1.5), wall(0.9, overhead=3.0, breakeven=40),
        equiv(1e-5), Risk.BALANCED, planned_steps=1000,
    )
    assert d.accept
    assert "40 steps" in d.reason


def test_wall_clock_win_with_no_overhead_is_unaffected():
    d = should_accept(
        steady(Verdict.FASTER, 1.5), wall(1.5, overhead=0.0, breakeven=0),
        equiv(1e-5), Risk.BALANCED,
    )
    assert d.accept
    assert "after 0 steps" not in d.reason

def test_compile_is_kept_on_a_long_run_and_states_the_breakeven():
    """The case this rule exists for: slower on the probe, much faster in reality."""
    d = should_accept(
        steady(Verdict.FASTER, 1.41), wall(0.27, overhead=12.4, breakeven=210),
        equiv(1e-4), Risk.BALANCED, planned_steps=5000,
    )
    assert d.accept
    assert "210 steps" in d.reason


def test_compile_is_dropped_when_the_run_is_shorter_than_breakeven():
    d = should_accept(
        steady(Verdict.FASTER, 1.41), wall(0.27, overhead=12.4, breakeven=210),
        equiv(1e-4), Risk.BALANCED, planned_steps=50,
    )
    assert not d.accept
    assert "only 50 steps" in d.reason


def test_unknown_run_length_gives_the_optimization_the_benefit_of_the_doubt():
    """Without a run length we must not judge amortisation on a 40-step probe."""
    d = should_accept(
        steady(Verdict.FASTER, 1.41), wall(0.27, overhead=12.4, breakeven=210),
        equiv(1e-4), Risk.BALANCED, planned_steps=None,
    )
    assert d.accept
    assert "pays for itself" in d.reason


def test_startup_cost_with_no_per_step_gain_is_always_rejected():
    d = should_accept(
        steady(Verdict.FASTER, 1.05), wall(0.5, overhead=5.0, breakeven=None),
        equiv(0.0), Risk.AGGRESSIVE, planned_steps=10**9,
    )
    assert not d.accept
    assert "never pays back" in d.reason


# --- reason-string quality ------------------------------------------------

def test_bit_identical_results_are_called_out_explicitly():
    d = should_accept(steady(Verdict.FASTER, 1.12), wall(1.11), equiv(dev=0.0),
                      Risk.BALANCED)
    assert d.accept
    assert "bit-identical" in d.reason


def test_accepted_reasons_quantify_the_win_and_the_uncertainty():
    d = should_accept(steady(Verdict.FASTER, 1.74), wall(1.70), equiv(1e-5),
                      Risk.BALANCED)
    assert "1.74x" in d.reason
    assert "95% CI" in d.reason
    assert "8 batches" in d.reason


def test_decision_is_truthy_for_convenience():
    assert bool(should_accept(steady(Verdict.FASTER), wall(), equiv(0.0),
                              Risk.BALANCED))
    assert not bool(should_accept(steady(Verdict.SLOWER, 0.8), wall(0.8),
                                  equiv(0.0), Risk.BALANCED))


# --- rule 3b: gradient magnitude / effective learning rate ----------------

def test_direction_preserved_but_magnitude_shifted_is_rejected():
    """Right direction, wrong step size silently rescales the learning rate."""
    d = should_accept(
        steady(Verdict.FASTER, 1.8), wall(1.8),
        equiv(dev=1e-9, norm_ratio=1.40), Risk.BALANCED,
    )
    assert not d.accept
    assert "magnitude" in d.reason
    assert "learning rate" in d.reason


def test_tiny_magnitude_drift_is_tolerated():
    d = should_accept(
        steady(Verdict.FASTER, 1.8), wall(1.8),
        equiv(dev=1e-9, norm_ratio=1.001), Risk.BALANCED,
    )
    assert d.accept


@pytest.mark.parametrize("risk", list(Risk))
def test_norm_tolerance_is_ordered_by_risk(risk):
    """A stricter risk level must never tolerate more magnitude drift."""
    assert NORM_RATIO_TOLERANCE[Risk.CONSERVATIVE] <= NORM_RATIO_TOLERANCE[risk]
    assert NORM_RATIO_TOLERANCE[risk] <= NORM_RATIO_TOLERANCE[Risk.AGGRESSIVE]


def test_scaler_overflow_batches_do_not_themselves_reject():
    """GradScaler calibration overflow is expected and must not fail a candidate.

    This is the bug that rejected every FP16 configuration on first measurement:
    a fresh scaler starts at 65536 and deliberately overflows to find its scale,
    and those batches were being counted as corrupted gradients.
    """
    e = EquivalenceCheck(
        direction_deviation=1e-5, norm_ratio=1.0, produced_non_finite=False,
        batches_compared=5, scaler_overflow_batches=3,
    )
    d = should_accept(steady(Verdict.FASTER, 1.6), wall(1.6), e, Risk.BALANCED)
    assert d.accept


def test_bitwise_identical_requires_both_direction_and_magnitude():
    assert EquivalenceCheck(0.0, 1.0, False, 8).is_bitwise_identical
    assert not EquivalenceCheck(0.0, 1.05, False, 8).is_bitwise_identical
    assert not EquivalenceCheck(1e-9, 1.0, False, 8).is_bitwise_identical


# --- rule 2b: was the equivalence check even meaningful? -------------------

def _eq_with_norms(grad_norm, param_norm=10.0, dev=1e-5):
    return EquivalenceCheck(
        direction_deviation=dev, norm_ratio=1.0, produced_non_finite=False,
        batches_compared=8, reference_grad_norm=grad_norm, param_norm=param_norm,
    )


def test_vanishing_gradients_cannot_verify_anything():
    """At convergence, rounding rotates gradients more than any optimization.

    Measured on an RTX 3050: after over-training to loss 0.0008, bf16 showed a
    direction deviation of 5e-3 that was entirely float32 noise. Reporting that
    as evidence either way would be wrong, so the policy says "could not
    verify" and distinguishes it from "verified unsafe".
    """
    d = should_accept(
        steady(Verdict.FASTER, 1.63), wall(1.63),
        _eq_with_norms(grad_norm=1e-8), Risk.BALANCED,
    )
    assert not d.accept
    assert "could not verify" in d.reason
    assert "still learning" in d.reason


def test_healthy_gradients_permit_a_verdict():
    d = should_accept(
        steady(Verdict.FASTER, 1.63), wall(1.63),
        _eq_with_norms(grad_norm=0.5), Risk.BALANCED,
    )
    assert d.accept


def test_could_not_verify_is_distinct_from_verified_unsafe():
    """The two rejections must not be confusable; the user needs to tell them apart."""
    unverifiable = should_accept(
        steady(Verdict.FASTER), wall(), _eq_with_norms(grad_norm=1e-9),
        Risk.BALANCED,
    ).reason
    unsafe = should_accept(
        steady(Verdict.FASTER), wall(), _eq_with_norms(grad_norm=0.5, dev=0.5),
        Risk.BALANCED,
    ).reason
    assert "could not verify" in unverifiable
    assert "could not verify" not in unsafe
    assert "rotated" in unsafe


def test_aggressive_proceeds_without_a_usable_check():
    d = should_accept(
        steady(Verdict.FASTER, 1.63), wall(1.63),
        _eq_with_norms(grad_norm=1e-9), Risk.AGGRESSIVE,
    )
    assert d.accept


def test_conditioning_ratio_is_computed_not_assumed():
    eq = _eq_with_norms(grad_norm=1e-5, param_norm=10.0)
    assert eq.gradient_to_param_ratio == pytest.approx(1e-6)
    assert eq.is_well_conditioned  # exactly at the boundary counts as usable
    assert not _eq_with_norms(grad_norm=1e-6, param_norm=10.0).is_well_conditioned


# --- per-format precision floors -----------------------------------------
#
# The numbers in this section are measurements from an RTX 3050 Laptop GPU
# (torch 2.4.1+cu124, small conv net, batch 128), not estimates.

BF16_FLOOR = 2.0 ** -8   # 3.906e-3  (8 significant bits)
FP16_FLOOR = 2.0 ** -11  # 4.883e-4  (11 significant bits; same convention as bf16)
BF16_MEASURED = 6.21e-3
FP16_MEASURED = 7.83e-4


def _eq_fmt(dev, floor, norm_ratio=1.0):
    return EquivalenceCheck(
        direction_deviation=dev, norm_ratio=norm_ratio, produced_non_finite=False,
        batches_compared=6, reference_grad_norm=0.5, param_norm=4.0,
        expected_deviation_floor=floor,
    )


def test_measured_bf16_is_accepted_at_balanced():
    """The mis-calibration this scheme exists to fix.

    bf16 measured 6.21e-3 against a mantissa floor of 3.91e-3 -- about 1.6x,
    i.e. healthy. Under the previous fixed 1e-3 limit this was rejected, and no
    threshold could have admitted bf16 while remaining meaningful for fp16.
    """
    d = should_accept(
        steady(Verdict.FASTER, 1.627), wall(1.627),
        _eq_fmt(BF16_MEASURED, BF16_FLOOR, norm_ratio=1.00153), Risk.BALANCED,
    )
    assert d.accept
    assert "floor" in d.reason


def test_measured_fp16_is_accepted_at_balanced():
    d = should_accept(
        steady(Verdict.FASTER, 1.668), wall(1.668),
        _eq_fmt(FP16_MEASURED, FP16_FLOOR, norm_ratio=0.99971), Risk.BALANCED,
    )
    assert d.accept


def test_conservative_still_refuses_all_mixed_precision():
    """Bit-level reproducibility means no precision change, floors notwithstanding."""
    for dev, floor in ((BF16_MEASURED, BF16_FLOOR), (FP16_MEASURED, FP16_FLOOR)):
        d = should_accept(
            steady(Verdict.FASTER, 1.6), wall(1.6),
            _eq_fmt(dev, floor), Risk.CONSERVATIVE,
        )
        assert not d.accept, "conservative must not accept reduced precision"


def test_deviation_far_above_the_floor_is_still_caught():
    """The gate must stay useful: 50x bf16's floor is not rounding."""
    d = should_accept(
        steady(Verdict.FASTER, 1.6), wall(1.6),
        _eq_fmt(BF16_FLOOR * 50, BF16_FLOOR), Risk.BALANCED,
    )
    assert not d.accept
    assert "floor" in d.reason


def test_floor_relative_judgement_is_fair_across_formats():
    """Equal multiples of their own floors must get equal treatment.

    This is the property a fixed threshold cannot have: bf16 is
    eight times coarser than fp16, so any single number is either too lax for one or
    impossible for the other.
    """
    for mult in (1.5, 3.0):
        bf = should_accept(
            steady(Verdict.FASTER, 1.6), wall(1.6),
            _eq_fmt(BF16_FLOOR * mult, BF16_FLOOR), Risk.BALANCED,
        ).accept
        fp = should_accept(
            steady(Verdict.FASTER, 1.6), wall(1.6),
            _eq_fmt(FP16_FLOOR * mult, FP16_FLOOR), Risk.BALANCED,
        ).accept
        assert bf == fp, f"formats treated differently at {mult}x their floors"


def test_floor_of_zero_falls_back_to_absolute_limits():
    """An optimization that should not change numerics at all gets no leniency."""
    d = should_accept(
        steady(Verdict.FASTER, 1.2), wall(1.2),
        _eq_fmt(1e-2, floor=0.0), Risk.BALANCED,
    )
    assert not d.accept


# --- rule 2a: zero verified batches is never "verified", at any risk level ---

def _eq_zero_batches(**kw):
    return EquivalenceCheck(
        direction_deviation=0.0, norm_ratio=1.0, produced_non_finite=False,
        batches_compared=0, **kw,
    )


@pytest.mark.parametrize("risk", list(Risk))
def test_zero_verified_batches_is_rejected_at_every_risk_level(risk):
    """AGGRESSIVE waives *thin* evidence (fewer than MIN_EQUIVALENCE_BATCHES), not
    *no* evidence. With zero batches the deviation fields are their defaults,
    0.0 and 1.0, which read as a perfect match -- exactly what a check that never
    ran must not be able to claim."""
    d = should_accept(steady(Verdict.FASTER, 3.0), wall(3.0), _eq_zero_batches(), risk)

    assert not d.accept
    assert "could not verify" in d.reason
    assert "0 batch" in d.reason


@pytest.mark.parametrize("risk", list(Risk))
def test_zero_batches_is_not_rescued_by_a_great_speedup_or_a_noisy_machine(risk):
    for verdict in (Verdict.FASTER, Verdict.UNRELIABLE):
        d = should_accept(steady(verdict, 5.0), wall(5.0), _eq_zero_batches(), risk)
        assert not d.accept


def test_aggressive_still_accepts_thin_but_nonzero_evidence():
    """The waiver for thin evidence is the documented AGGRESSIVE trade; keep it."""
    thin = EquivalenceCheck(1e-5, 1.0, False, 1, reference_grad_norm=1.0, param_norm=10.0)
    assert should_accept(steady(Verdict.FASTER, 1.6), wall(1.6), thin, Risk.AGGRESSIVE).accept


@pytest.mark.parametrize("bad", [
    dict(batches_compared=0),
    dict(reference_non_finite=True),
    dict(produced_non_finite=True),
], ids=["nothing-compared", "reference-non-finite", "candidate-non-finite"])
def test_an_unverified_check_is_never_called_bitwise_identical(bad):
    """Defaults (0.0 deviation, 1.0 ratio) are what an empty check looks like."""
    fields = dict(direction_deviation=0.0, norm_ratio=1.0,
                  produced_non_finite=False, batches_compared=8)
    fields.update(bad)
    assert not EquivalenceCheck(**fields).is_bitwise_identical


def test_non_finite_numbers_in_the_check_are_never_read_as_a_match():
    """`max(0.0, nan)` is 0.0, so a NaN that reaches the policy must not pass."""
    nan = float("nan")
    for e in (
        EquivalenceCheck(nan, 1.0, False, 8, reference_grad_norm=1.0, param_norm=10.0),
        EquivalenceCheck(0.0, nan, False, 8, reference_grad_norm=1.0, param_norm=10.0),
        EquivalenceCheck(float("inf"), 1.0, False, 8, reference_grad_norm=1.0, param_norm=10.0),
    ):
        for risk in Risk:
            assert not should_accept(steady(Verdict.FASTER, 3.0), wall(3.0), e, risk).accept
