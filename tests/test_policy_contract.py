"""Contract tests for the acceptance policy.

These encode only the properties that must hold under *any* reasonable policy,
so they constrain the implementation without dictating it. They are expected to
fail until `should_accept` is implemented.
"""

from __future__ import annotations

import pytest

from novatensor.measure.stats import Summary, Verdict, Comparison, WallClockComparison
from novatensor.policy import EquivalenceCheck, Risk, should_accept


def _summary(label, median):
    return Summary(
        label=label, n=40, median_s=median, mad_s=median * 0.01,
        p05_s=median * 0.98, p95_s=median * 1.02, min_s=median * 0.97,
    )


def _steady(verdict, speedup=1.5):
    return Comparison(
        baseline=_summary("baseline", 0.1),
        candidate=_summary("candidate", 0.1 / speedup),
        speedup=speedup, ci_low=speedup * 0.95, ci_high=speedup * 1.05,
        confidence=0.95, verdict=verdict,
    )


def _wall(speedup=1.5, overhead=0.0, breakeven=0):
    return WallClockComparison(
        baseline_total_s=4.0, candidate_total_s=4.0 / speedup,
        speedup=speedup, overhead_s=overhead, breakeven_steps=breakeven,
    )


def _equiv(dev=1e-5, non_finite=False, batches=8, norm_ratio=1.0):
    return EquivalenceCheck(
        direction_deviation=dev,
        norm_ratio=norm_ratio,
        produced_non_finite=non_finite,
        batches_compared=batches,
    )


@pytest.mark.parametrize("risk", list(Risk))
def test_non_finite_gradients_are_always_rejected(risk):
    """No speed is worth a NaN. This must hold at every risk level."""
    d = should_accept(_steady(Verdict.FASTER, 3.0), _wall(3.0),
                      _equiv(non_finite=True), risk)
    assert not d.accept
    assert d.reason


def test_a_clear_safe_win_is_accepted():
    d = should_accept(_steady(Verdict.FASTER), _wall(), _equiv(), Risk.BALANCED)
    assert d.accept
    assert d.reason


def test_a_measured_regression_is_rejected():
    d = should_accept(_steady(Verdict.SLOWER, 0.8), _wall(0.8), _equiv(),
                      Risk.BALANCED)
    assert not d.accept


def test_no_measurable_gain_is_rejected():
    """Changing a user's training loop for nothing is a cost, not a neutral act."""
    d = should_accept(_steady(Verdict.INDISTINGUISHABLE, 1.004), _wall(1.004),
                      _equiv(), Risk.BALANCED)
    assert not d.accept


def test_conservative_is_never_more_permissive_than_aggressive():
    """Risk levels must be ordered: anything CONSERVATIVE keeps, AGGRESSIVE keeps."""
    cases = [
        (_steady(Verdict.FASTER), _wall(), _equiv(dev=1e-8)),
        (_steady(Verdict.FASTER), _wall(), _equiv(dev=2e-3)),
        (_steady(Verdict.FASTER), _wall(), _equiv(dev=5e-2)),
        (_steady(Verdict.UNRELIABLE), _wall(), _equiv(dev=1e-8)),
    ]
    for steady, wall, eq in cases:
        c = should_accept(steady, wall, eq, Risk.CONSERVATIVE).accept
        a = should_accept(steady, wall, eq, Risk.AGGRESSIVE).accept
        assert not (c and not a), "CONSERVATIVE accepted what AGGRESSIVE rejected"


def test_deviation_far_beyond_tolerance_is_rejected_when_conservative():
    d = should_accept(_steady(Verdict.FASTER, 2.0), _wall(2.0),
                      _equiv(dev=1e-2), Risk.CONSERVATIVE)
    assert not d.accept


def test_every_decision_explains_itself():
    """The reason string is the product. It must never be empty."""
    for verdict in Verdict:
        for risk in Risk:
            d = should_accept(_steady(verdict), _wall(), _equiv(), risk)
            assert d.reason.strip(), f"empty reason for {verdict}/{risk}"
