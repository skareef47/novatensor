"""Tests for the evidence gate.

The single most important property of this project is that it does not report
speedups that are not there. These tests exist to make that property
mechanical: if someone later "improves" the comparison logic in a way that
makes noise look like a win, these fail.
"""

from __future__ import annotations

import numpy as np
import pytest

from novatensor.measure import (
    Verdict,
    compare,
    compare_wall_clock,
    drop_warmup,
    summarize,
)


def _timings(rng, loc, n=60, jitter=0.02, spikes=0, spike_mult=3.0):
    """Synthesise realistic iteration timings.

    Real timings are right-skewed: noise only ever adds latency. We model that
    as a tight lognormal body plus occasional scheduler spikes.
    """
    body = loc * np.exp(rng.normal(0.0, jitter, size=n))
    if spikes:
        idx = rng.choice(n, size=spikes, replace=False)
        body[idx] *= spike_mult
    return body.tolist()


# --------------------------------------------------------------------------
# The anti-lying tests
# --------------------------------------------------------------------------

def test_identical_distributions_are_not_a_speedup():
    """Two samples from the same distribution must never be called faster."""
    rng = np.random.default_rng(1)
    a = _timings(rng, 0.100)
    b = _timings(rng, 0.100)
    result = compare(a, b)
    assert result.verdict is Verdict.INDISTINGUISHABLE
    assert not result.is_improvement
    assert result.ci_low <= 1.0 <= result.ci_high


def test_false_positive_rate_matches_confidence_level():
    """Calibration: at 95% confidence, noise should fool us ~5% of the time.

    This is the test that proves the interval is honest rather than merely
    conservative or merely decorative. We run many independent comparisons of
    two samples drawn from the *same* distribution and count how often a
    verdict other than INDISTINGUISHABLE comes back.
    """
    rng = np.random.default_rng(7)
    trials = 300
    false_claims = 0
    for _ in range(trials):
        a = _timings(rng, 0.050, n=40)
        b = _timings(rng, 0.050, n=40)
        verdict = compare(a, b, n_boot=2000, seed=None).verdict
        if verdict in (Verdict.FASTER, Verdict.SLOWER):
            false_claims += 1
    rate = false_claims / trials
    # Generous band: bootstrap percentile intervals are only approximately
    # calibrated, but a rate near 0.5 or 0.0 would mean the gate is broken.
    assert 0.005 <= rate <= 0.14, f"false positive rate {rate:.3f} off calibration"


def test_tiny_difference_in_noisy_data_is_rejected():
    """A 2% difference buried in 5% jitter is not detectable and must be refused."""
    rng = np.random.default_rng(3)
    a = _timings(rng, 0.1000, n=30, jitter=0.05)
    b = _timings(rng, 0.0980, n=30, jitter=0.05)
    assert compare(a, b).verdict is Verdict.INDISTINGUISHABLE


# --------------------------------------------------------------------------
# It must still detect real wins
# --------------------------------------------------------------------------

def test_real_speedup_is_detected():
    """A clear 2x win must be reported, with the interval bracketing it."""
    rng = np.random.default_rng(2)
    base = _timings(rng, 0.200)
    cand = _timings(rng, 0.100)
    result = compare(base, cand, candidate_label="amp")
    assert result.verdict is Verdict.FASTER
    assert result.is_improvement
    assert 1.9 < result.speedup < 2.1
    assert result.ci_low > 1.0
    assert result.ci_low < result.speedup < result.ci_high
    assert "faster" in result.describe()


def test_regression_is_detected_as_slower():
    """An optimization that made things worse must be flagged, not hidden."""
    rng = np.random.default_rng(4)
    base = _timings(rng, 0.100)
    cand = _timings(rng, 0.130)
    result = compare(base, cand, candidate_label="channels_last")
    assert result.verdict is Verdict.SLOWER
    assert not result.is_improvement
    assert result.ci_high < 1.0
    assert "SLOWER" in result.describe()


# --------------------------------------------------------------------------
# Robustness
# --------------------------------------------------------------------------

def test_single_spike_does_not_change_verdict():
    """One scheduler stall must not flip a genuine win into noise.

    This is why we use medians. With means, a single 5x outlier in a 40-sample
    run shifts the average by over 10%, which is larger than many real
    optimizations.
    """
    rng = np.random.default_rng(5)
    base = _timings(rng, 0.200, n=40)
    clean = _timings(rng, 0.150, n=40)
    spiked = list(clean)
    spiked[13] *= 5.0

    assert compare(base, clean).verdict is Verdict.FASTER
    assert compare(base, spiked).verdict is Verdict.FASTER

    mean_shift = abs(float(np.mean(spiked)) / float(np.mean(clean)) - 1.0)
    median_shift = abs(float(np.median(spiked)) / float(np.median(clean)) - 1.0)
    assert median_shift < 0.01 < mean_shift


def test_too_few_samples_is_unreliable_not_a_verdict():
    rng = np.random.default_rng(6)
    result = compare(_timings(rng, 0.2, n=4), _timings(rng, 0.1, n=4))
    assert result.verdict is Verdict.UNRELIABLE
    assert "post-warmup" in result.notes[0]
    assert "unreliable" in result.describe()


def test_extremely_noisy_machine_is_unreliable():
    """On a thermally throttling laptop, we must decline to answer."""
    rng = np.random.default_rng(8)
    base = _timings(rng, 0.100, n=40, jitter=0.6)
    cand = _timings(rng, 0.090, n=40, jitter=0.6)
    result = compare(base, cand)
    assert result.verdict is Verdict.UNRELIABLE
    assert any("noisy" in n for n in result.notes)


# --------------------------------------------------------------------------
# Warmup and summaries
# --------------------------------------------------------------------------

def test_median_ignores_a_single_compile_spike():
    """One huge first iteration does not fool the steady-state comparison.

    This documents behaviour that surprised us while writing these tests: with
    40 samples the median is so robust that warmup discarding is not even
    needed to see the per-step win. That is correct for "does this optimization
    work?" -- and exactly why a separate wall-clock metric is required for "did
    my run finish sooner?" (see the wall-clock tests below).
    """
    rng = np.random.default_rng(9)
    base = _timings(rng, 0.100, n=40)
    cand = _timings(rng, 0.070, n=40)
    cand[0] += 12.0  # torch.compile tracing on the first step

    assert compare(base, cand, warmup=0).verdict is Verdict.FASTER
    assert compare(base, cand, warmup=3).verdict is Verdict.FASTER


def test_warmup_discarding_restores_confidence_not_the_estimate():
    """What warmup discarding actually does, established by experiment.

    We assumed discarding warmup rescues a poisoned median. It does not -- the
    median barely moves, since breaking a median takes contaminating more than
    half the samples. What warmup discarding really fixes is *confidence*: with
    4 slow iterations in 14, bootstrap resamples sometimes draw a majority from
    the contaminated tail, so the interval widens until it straddles 1.0 and the
    gate correctly refuses to call a winner.

    This is the honesty gate behaving exactly as intended. The point estimate
    was a perfectly good 1.4x the whole time; the harness still declined to
    claim it, because that sample could not support the claim. Discard the
    warmup and the same data yields a confident verdict.
    """
    rng = np.random.default_rng(11)
    base = _timings(rng, 0.100, n=14)
    cand = _timings(rng, 0.070, n=14)
    for i in range(4):  # cuDNN autotuning on the first few shapes
        cand[i] += 0.5

    contaminated = compare(base, cand, warmup=0, min_samples=10)
    cleaned = compare(base, cand, warmup=4, min_samples=10)

    # The estimate is robust: both see roughly the same speedup.
    assert contaminated.speedup == pytest.approx(cleaned.speedup, rel=0.05)

    # But only the cleaned sample can support a claim.
    assert contaminated.verdict is Verdict.INDISTINGUISHABLE
    assert contaminated.ci_low < 1.0 < contaminated.ci_high
    assert cleaned.verdict is Verdict.FASTER
    assert cleaned.ci_low > 1.0

    # And the interval genuinely tightened rather than merely shifting.
    width = lambda r: r.ci_high - r.ci_low
    assert width(cleaned) < width(contaminated) / 2


# --------------------------------------------------------------------------
# Wall clock: the number the user actually cares about
# --------------------------------------------------------------------------

def test_per_step_win_can_still_lose_on_wall_clock():
    """The case that forced this metric to exist.

    A compiled configuration is 1.4x faster per step but pays 12 s up front.
    Over a 40-step run it finishes far later, so reporting only the per-step
    median would be a technically-true lie.
    """
    rng = np.random.default_rng(9)
    base = _timings(rng, 0.100, n=40)
    cand = _timings(rng, 0.070, n=40)
    cand[0] += 12.0

    assert compare(base, cand).verdict is Verdict.FASTER  # per step: a win

    wall = compare_wall_clock(base, cand, warmup=1)
    assert not wall.is_improvement
    assert wall.speedup < 0.5
    assert wall.overhead_s == pytest.approx(12.0, abs=0.2)
    assert "SLOWER" in wall.describe()


def test_breakeven_step_count_is_reported():
    """The user needs to know how long a run must be for the trade to pay off."""
    rng = np.random.default_rng(12)
    base = _timings(rng, 0.100, n=60, jitter=0.001)
    cand = _timings(rng, 0.050, n=60, jitter=0.001)
    cand[0] += 10.0  # 10 s cost, 0.05 s saved per step -> ~200 steps

    wall = compare_wall_clock(base, cand, warmup=1)
    assert wall.breakeven_steps == pytest.approx(200, abs=8)
    assert "breaks even after" in wall.describe()


def test_overhead_that_never_repays_is_flagged():
    """If the candidate is not faster per step, the one-off cost is pure loss."""
    rng = np.random.default_rng(13)
    base = _timings(rng, 0.100, n=30, jitter=0.001)
    cand = _timings(rng, 0.120, n=30, jitter=0.001)
    cand[0] += 5.0

    wall = compare_wall_clock(base, cand, warmup=1)
    assert wall.breakeven_steps is None
    assert "never repaid" in wall.describe()


def test_wall_clock_with_no_overhead_is_clean():
    rng = np.random.default_rng(14)
    base = _timings(rng, 0.200, n=30, jitter=0.001)
    cand = _timings(rng, 0.100, n=30, jitter=0.001)

    wall = compare_wall_clock(base, cand, warmup=2)
    assert wall.is_improvement
    assert wall.speedup == pytest.approx(2.0, rel=0.05)
    assert wall.overhead_s == pytest.approx(0.0, abs=1e-6)
    assert wall.breakeven_steps == 0
    assert "one-off" not in wall.describe()


def test_wall_clock_requires_data():
    with pytest.raises(ValueError):
        compare_wall_clock([], [0.1])


def test_summary_fields_are_robust():
    s = summarize([0.1] * 20 + [9.9], label="x")
    assert s.n == 21
    assert s.median_s == pytest.approx(0.1)
    assert s.mad_s == pytest.approx(0.0, abs=1e-12)
    assert s.min_s == pytest.approx(0.1)
    assert s.relative_dispersion == pytest.approx(0.0, abs=1e-9)


def test_drop_warmup_semantics():
    assert drop_warmup([1, 2, 3, 4], 2) == [3, 4]
    assert drop_warmup([1, 2], 0) == [1, 2]
    with pytest.raises(ValueError):
        drop_warmup([1, 2], -1)


@pytest.mark.parametrize(
    "bad",
    [[], [0.0, 0.1], [-0.1, 0.2], [float("nan"), 0.1], [float("inf"), 0.1]],
)
def test_unusable_clock_readings_raise(bad):
    with pytest.raises(ValueError):
        summarize(bad, label="bad")


def test_rejects_degenerate_configuration():
    with pytest.raises(ValueError):
        compare([0.1] * 20, [0.1] * 20, confidence=1.0)
    with pytest.raises(ValueError):
        compare([0.1] * 20, [0.1] * 20, n_boot=10)
