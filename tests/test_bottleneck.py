"""Tests for step-time attribution.

The purpose of this analysis is to stop a compute optimization being
recommended to someone whose GPU is idle waiting for data, so the tests focus on
the cases where the naive reading would mislead.
"""

from __future__ import annotations

import pytest

from novatensor.measure import Constraint, attribute


def test_data_slower_than_compute_is_data_bound():
    b = attribute(data_s=0.040, compute_s=0.015, combined_s=0.041)
    assert b.constraint is Constraint.DATA_BOUND
    assert b.waiting_fraction == pytest.approx(0.634, abs=0.01)


def test_compute_slower_than_data_is_compute_bound():
    b = attribute(data_s=0.005, compute_s=0.030, combined_s=0.032)
    assert b.constraint is Constraint.COMPUTE_BOUND


def test_near_equal_halves_are_balanced_not_a_coin_flip():
    """Within tolerance, neither is named the constraint."""
    assert attribute(0.020, 0.0205, 0.026).constraint is Constraint.BALANCED
    assert attribute(0.020, 0.019, 0.026).constraint is Constraint.BALANCED


# --- overlap, which is the part a single timing cannot tell you ------------

def test_identical_data_cost_distinguished_by_overlap():
    """The reason three timings are needed rather than two.

    Both cases fetch for 40 ms and compute for 15 ms. One prefetches and loses
    almost nothing; the other serialises and loses the full fetch every step.
    The remedy differs completely, and no single measurement separates them.
    """
    overlapped = attribute(0.040, 0.015, 0.041)
    serial = attribute(0.040, 0.015, 0.055)

    assert overlapped.data_s == serial.data_s
    assert overlapped.overlap_efficiency > 0.9
    assert serial.overlap_efficiency < 0.1
    # and only the serial case has pipeline work worth doing
    assert serial.pipeline_headroom > 1.3
    assert overlapped.pipeline_headroom < 1.05


def test_overlap_is_suppressed_when_there_is_nothing_to_overlap():
    """The fourth vanishing-denominator case in this project.

    With data at 0.2 ms against 33.4 ms of compute, only 0.2 ms is available to
    hide, so the efficiency ratio divides by almost nothing. Reporting 0%
    overlap there would be arithmetic masquerading as a finding.
    """
    b = attribute(data_s=0.0002, compute_s=0.0334, combined_s=0.0336)
    assert not b.overlap_is_meaningful
    assert b.overlap_efficiency == 1.0  # nothing wasted, nothing to recover
    assert "too little to overlap" in b.describe()
    assert "overlap 0%" not in b.describe()


def test_negligible_data_advice_states_the_measurement_limit():
    """GPU-resident batches are a best case and must be flagged as one."""
    b = attribute(0.0002, 0.0334, 0.0336)
    assert "negligible" in b.advice()
    assert "says nothing about a real data pipeline" in b.advice()


# --- headroom -------------------------------------------------------------

def test_compute_headroom_caps_what_a_compute_optimization_can_deliver():
    """A 2x compute win on a data-bound step is not a 2x wall-clock win."""
    b = attribute(data_s=0.040, compute_s=0.015, combined_s=0.041)
    assert b.compute_headroom < 1.1
    assert "capped at" in b.advice()


def test_compute_bound_with_good_overlap_endorses_compute_work():
    """But still names the cap, because the data floor never fully disappears."""
    b = attribute(data_s=0.015, compute_s=0.040, combined_s=0.042)
    assert b.constraint is Constraint.COMPUTE_BOUND
    assert b.overlap_efficiency > 0.8
    assert b.pipeline_headroom < 1.1
    advice = b.advice()
    assert "overlaps well" in advice
    assert "worth doing" in advice
    assert "capped at" in advice


def test_serial_and_ideal_bracket_the_combined_time():
    b = attribute(0.030, 0.020, 0.040)
    assert b.ideal_s == pytest.approx(0.030)
    assert b.serial_s == pytest.approx(0.050)
    assert b.ideal_s <= b.combined_s <= b.serial_s


def test_efficiency_is_clamped_against_noise():
    """A combined time below the ideal is measurement noise, not 110% overlap."""
    b = attribute(0.030, 0.020, 0.028)
    assert b.overlap_efficiency == 1.0


def test_zero_timings_do_not_explode():
    b = attribute(0.0, 0.0, 0.0)
    assert b.waiting_fraction == 0.0
    assert b.overlap_efficiency == 1.0
    assert b.pipeline_headroom == 1.0


def test_negative_timings_are_rejected():
    with pytest.raises(ValueError):
        attribute(-0.1, 0.1, 0.1)


# --- advice must branch on overlap, not on which half is bigger -----------

def test_serialised_pipeline_is_the_finding_even_when_compute_is_larger():
    """The contradiction this fix exists for.

    Measured on an RTX 3050 with a realistic dataset: data 29.61 ms, compute
    33.58 ms, step 63.74 ms. Compute is the larger half, so the constraint is
    COMPUTE_BOUND -- but the two are perfectly serialised, and loader tuning was
    worth 1.861x in practice. The earlier advice branched on the constraint and
    said "the loader is keeping up" while the same line reported 0% overlap.
    """
    b = attribute(data_s=0.02961, compute_s=0.03358, combined_s=0.06374)
    assert b.constraint is Constraint.COMPUTE_BOUND
    assert b.overlap_efficiency < 0.05
    assert b.pipeline_headroom == pytest.approx(1.90, abs=0.02)

    advice = b.advice()
    assert "barely overlapping" in advice
    assert "before any compute change" in advice
    assert "keeping up" not in advice


def test_once_overlapped_the_larger_half_is_the_real_constraint():
    """Same measured data after loader tuning: step 34.26 ms, overlap 98%."""
    b = attribute(data_s=0.02961, compute_s=0.03358, combined_s=0.03426)
    assert b.overlap_efficiency > 0.9
    advice = b.advice()
    assert "overlaps well" in advice
    assert "worth doing" in advice


def test_data_floor_caps_compute_work_after_the_loader_is_fixed():
    """The consequence worth surfacing: a 1.95x compute win is not 1.95x here.

    With the fetch fully overlapped, data loading becomes the floor. Dropping
    compute from 33.58 ms to 17 ms leaves the step waiting on 29.61 ms of data,
    so the achievable wall-clock gain is about 1.16x, not 1.95x.
    """
    b = attribute(data_s=0.02961, compute_s=0.03358, combined_s=0.03426)
    assert b.compute_headroom == pytest.approx(1.16, abs=0.02)
    assert "capped at 1.16x" in b.advice()


def test_negligible_compute_names_the_pipeline_as_the_problem():
    b = attribute(data_s=0.040, compute_s=0.0003, combined_s=0.0405)
    assert b.constraint is Constraint.DATA_BOUND
    assert not b.overlap_is_meaningful
    assert "data pipeline problem" in b.advice()
    assert "cannot help" in b.advice()


# --- worker throughput, not single-batch latency --------------------------

def test_parallel_workers_raise_the_effective_data_rate():
    """Latency is per batch; what limits a loop is the rate batches arrive.

    Measured here: 29.61 ms to fetch one batch. With 2 workers overlapping, a
    batch is available every 14.8 ms, so compute at 17 ms is still the
    constraint. Treating latency as the floor put the compute cap at 1.16x when
    the true figure was 2.31x -- understating the available win by half.
    """
    latency_only = attribute(0.02961, 0.03358, 0.03426, num_workers=0)
    with_workers = attribute(0.02961, 0.03358, 0.03426, num_workers=2)

    assert latency_only.effective_data_s == pytest.approx(0.02961)
    assert with_workers.effective_data_s == pytest.approx(0.014805)
    assert with_workers.compute_headroom > latency_only.compute_headroom * 1.9
    assert with_workers.compute_headroom == pytest.approx(2.31, abs=0.02)


def test_describe_shows_both_latency_and_rate_when_workers_are_used():
    b = attribute(0.02961, 0.03358, 0.03426, num_workers=2)
    text = b.describe()
    assert "29.61 ms latency" in text
    assert "14.80 ms with 2 workers" in text
    assert "compute 33.58 ms" in text


def test_single_worker_reports_plain_latency():
    assert "latency" not in attribute(0.03, 0.03, 0.04, num_workers=1).describe()
    assert "latency" not in attribute(0.03, 0.03, 0.04, num_workers=0).describe()


def test_constraint_is_decided_on_the_effective_rate():
    """Enough workers turn a data-bound step into a compute-bound one."""
    assert attribute(0.040, 0.015, 0.045, num_workers=0).constraint is (
        Constraint.DATA_BOUND
    )
    assert attribute(0.040, 0.015, 0.045, num_workers=4).constraint is (
        Constraint.COMPUTE_BOUND
    )


# --- inconsistent inputs must be refused, not computed -------------------

def test_a_step_cannot_be_faster_than_its_own_compute():
    """The stale-input bug this guard exists for.

    Measured for real: the fp32 compute figure (33.73 ms) was paired with the
    bf16 step time (18.36 ms), producing a line claiming a step contained more
    compute than it took, and a pipeline headroom of 0.54x. A headroom below 1.0
    is not a slow pipeline, it is a measurement error.
    """
    b = attribute(0.02861, 0.03373, 0.01836, num_workers=2)
    assert not b.inputs_consistent
    assert b.pipeline_headroom == 1.0
    assert "timings inconsistent" in b.describe()
    assert "re-measure" in b.describe()
    assert "No advice" in b.advice()


def test_consistent_timings_are_accepted():
    b = attribute(0.02861, 0.01800, 0.01836, num_workers=2)
    assert b.inputs_consistent
    assert "inconsistent" not in b.describe()
    assert b.pipeline_headroom >= 1.0


def test_small_noise_does_not_trip_the_consistency_check():
    """A step marginally under the ideal is jitter, not an inconsistency."""
    b = attribute(0.030, 0.020, 0.0295, num_workers=1)
    assert b.inputs_consistent


def test_pipeline_headroom_is_never_below_one():
    for args in ((0.03, 0.02, 0.029), (0.02861, 0.03373, 0.01836), (0.0, 0.0, 0.0)):
        assert attribute(*args).pipeline_headroom >= 1.0
