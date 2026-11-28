"""Tests for the public TuneResult surface.

These run without torch, which is possible only because the result object is
inert: it holds decisions and hands back context managers rather than patching
anything. If a future change makes TuneResult reach into torch on construction,
these tests stop working -- which is the warning we want.
"""

from __future__ import annotations

import pytest

from novatensor.capabilities import Capabilities
from novatensor.measure.stats import Comparison, Summary, Verdict, WallClockComparison
from novatensor.policy import Decision, EquivalenceCheck
from novatensor.tune import Trial, TuneResult


def caps(cuda=True, compile_reason=None):
    return Capabilities(
        torch_version="2.4.1+cu124",
        device_type="cuda" if cuda else "cpu",
        device_name="NVIDIA GeForce RTX 3050 Laptop GPU" if cuda else "cpu",
        compute_capability=(8, 6) if cuda else None,
        total_vram_bytes=4 * 1024**3 if cuda else 0,
        cpu_count=16,
        os_name="Windows",
        supports_fp16=cuda, supports_bf16=cuda, supports_tf32=cuda,
        cudnn_available=cuda, compile_available=False,
        compile_unavailable_reason=compile_reason,
    )


def _summary(label, median):
    return Summary(label=label, n=30, median_s=median, mad_s=median * 0.003,
                   p05_s=median * 0.99, p95_s=median * 1.01, min_s=median * 0.99)


def steady(speedup, verdict=Verdict.FASTER):
    return Comparison(
        baseline=_summary("fp32", 0.0338),
        candidate=_summary("cand", 0.0338 / speedup),
        speedup=speedup, ci_low=speedup * 0.997, ci_high=speedup * 1.003,
        confidence=0.95, verdict=verdict,
    )


def trial(name, accept, speedup=1.6, reason="because"):
    return Trial(
        name=name, decision=Decision(accept, reason),
        steady=steady(speedup),
        wall=WallClockComparison(1.18, 1.18 / speedup, speedup, 0.0, 0),
        equivalence=EquivalenceCheck(1e-5, 1.0, False, 6),
    )


class FakeLoss:
    """Stands in for a torch tensor, recording how backward was invoked."""

    def __init__(self):
        self.backward_calls = 0

    def backward(self):
        self.backward_calls += 1


class FakeScaler:
    """Mirrors GradScaler's contract: scale() returns a *new* scaled tensor."""

    def __init__(self):
        self.scaled_losses: list[FakeLoss] = []
        self.steps = 0
        self.updates = 0

    def scale(self, loss):
        scaled = FakeLoss()
        self.scaled_losses.append(scaled)
        return scaled

    def step(self, optimizer):
        self.steps += 1

    def update(self):
        self.updates += 1


class FakeOptimizer:
    def __init__(self):
        self.steps = 0

    def step(self):
        self.steps += 1


# --- doing nothing must be safe and complete ------------------------------

def test_empty_result_is_a_working_no_op():
    """Code written against tune() must run unchanged where nothing was accepted."""
    r = TuneResult(capabilities=caps())
    loss, opt = FakeLoss(), FakeOptimizer()

    with r.autocast():  # must not require torch when no dtype was chosen
        pass
    r.backward(loss)
    r.step(opt)

    assert loss.backward_calls == 1
    assert opt.steps == 1
    assert r.expected_speedup == 1.0
    assert r.accepted == []


def test_rejecting_everything_still_reports_clearly():
    r = TuneResult(capabilities=caps(), baseline_ms_per_step=33.79)
    r.trials = [trial("bf16", False, reason="rejected: too noisy")]
    text = r.report()
    assert "nothing accepted" in text
    assert "SKIP" in text
    assert "33.79 ms/step" in text
    assert "total: 1.00x" in text


def test_cpu_machine_with_no_candidates_reports_honestly():
    r = TuneResult(capabilities=caps(cuda=False))
    assert "no candidates" in r.report()


# --- scaler routing -------------------------------------------------------

def test_scaler_is_used_for_both_backward_and_step():
    """With loss scaling, the optimizer must be stepped through the scaler.

    Otherwise a step whose gradients overflowed is applied with corrupted
    values instead of being skipped, which is the one way loss scaling can
    silently damage a run.
    """
    r = TuneResult(capabilities=caps())
    r._scaler = FakeScaler()
    loss, opt = FakeLoss(), FakeOptimizer()

    r.backward(loss)
    r.step(opt)

    assert len(r._scaler.scaled_losses) == 1
    assert r._scaler.steps == 1
    assert r._scaler.updates == 1
    # backward runs on the scaled tensor, never on the caller's original
    assert loss.backward_calls == 0
    assert r._scaler.scaled_losses[0].backward_calls == 1
    # and the optimizer is stepped by the scaler, so overflowed steps are skipped
    assert opt.steps == 0


def test_without_a_scaler_the_optimizer_is_stepped_directly():
    r = TuneResult(capabilities=caps())
    loss, opt = FakeLoss(), FakeOptimizer()
    r.backward(loss)
    r.step(opt)
    assert loss.backward_calls == 1
    assert opt.steps == 1


# --- speedup accounting ---------------------------------------------------

def test_speedup_takes_the_best_accepted_not_the_product():
    """Precision candidates are alternatives, so multiplying them would lie."""
    r = TuneResult(capabilities=caps())
    r.trials = [trial("bf16", True, 1.632), trial("fp16", True, 1.681)]
    assert r.expected_speedup == pytest.approx(1.681)


def test_rejected_trials_do_not_contribute_speedup():
    r = TuneResult(capabilities=caps())
    r.trials = [trial("bf16", False, 1.632), trial("fp16", True, 1.200)]
    assert r.expected_speedup == pytest.approx(1.200)


def test_report_surfaces_machine_limitations():
    r = TuneResult(capabilities=caps(compile_reason="no MSVC compiler on PATH"))
    assert "MSVC" in r.report()


def test_trial_describe_is_readable():
    assert trial("bf16", True, reason="accepted: 1.63x faster").describe() == (
        "[KEEP] bf16: accepted: 1.63x faster"
    )
    assert trial("fp16", False, reason="rejected: NaN").describe().startswith("[SKIP]")


# --- the full configuration lattice, not just precision -------------------

def test_prepare_and_input_are_no_ops_without_a_config():
    """Code using the full API must still run where nothing was accepted."""
    r = TuneResult(capabilities=caps())
    sentinel = object()
    assert r.prepare(sentinel) is sentinel
    assert r.input(sentinel) is sentinel
    assert r.channels_last is False
    assert r.winning_name == "fp32 baseline"


def test_channels_last_is_reported_from_the_winning_config():
    from novatensor.adapters.amp import BF16
    from novatensor.adapters.configs import TrainingConfig

    r = TuneResult(capabilities=caps())
    r.config = TrainingConfig(amp=BF16, channels_last=True)
    assert r.channels_last
    assert r.winning_name == "bf16 autocast + channels_last"


def test_input_passes_through_when_layout_was_not_accepted():
    from novatensor.adapters.amp import BF16
    from novatensor.adapters.configs import TrainingConfig

    r = TuneResult(capabilities=caps())
    r.config = TrainingConfig(amp=BF16, channels_last=False)
    sentinel = object()
    assert r.input(sentinel) is sentinel


def test_report_names_the_winning_combination():
    from novatensor.adapters.amp import BF16
    from novatensor.adapters.configs import TrainingConfig

    r = TuneResult(capabilities=caps(), baseline_ms_per_step=34.31)
    r.config = TrainingConfig(amp=BF16, channels_last=True)
    r.trials = [trial("bf16 autocast + channels_last", True, 1.948)]
    text = r.report()
    assert "bf16 autocast + channels_last" in text
    assert "1.95x" in text


# --- the pipeline stage, and the gap it exposes ---------------------------

def test_total_speedup_chains_loader_and_compute():
    """Both factors were measured in sequence, so multiplying them is a chain
    of measurements rather than a composition of two independent guesses."""
    r = TuneResult(capabilities=caps())
    r.loader_speedup = 1.818
    r.trials = [trial("bf16 autocast + channels_last", True, 1.880)]
    assert r.total_speedup == pytest.approx(3.418, abs=0.01)


def test_report_distinguishes_delivered_from_isolated_compute_gain():
    """The finding this exists to surface.

    Compute optimizations measured 1.95x on device-resident batches and about
    1.16x through PyTorch's default loader. Reporting only the first would
    promise a speedup the user cannot reproduce; reporting only the second would
    hide that the optimization works and the pipeline is the constraint.
    """
    r = TuneResult(capabilities=caps(), baseline_ms_per_step=62.32)
    r.isolated_compute_speedup = 1.95
    r.trials = [trial("bf16 autocast", True, 1.16)]
    text = r.report()
    assert "1.16x delivered" in text
    assert "1.95x" in text
    assert "caps what reaches" in text


def test_report_flags_compute_work_that_delivers_nothing():
    """Data-bound: the optimization is real and its benefit is entirely eaten."""
    r = TuneResult(capabilities=caps())
    r.isolated_compute_speedup = 1.95
    r.trials = [trial("bf16 autocast", False, 1.01)]
    text = r.report()
    assert "deliver nothing" in text
    assert "waiting on data" in text


def test_loader_result_is_always_usable():
    """`result.loader` is set even when nothing beat the original, so callers
    can iterate it unconditionally rather than branching."""
    original = object()
    r = TuneResult(capabilities=caps())
    r.loader = original
    assert r.loader is original
    assert r.loader_speedup == 1.0


def test_report_includes_the_bottleneck_before_and_after():
    from novatensor.measure import attribute

    r = TuneResult(capabilities=caps(), baseline_ms_per_step=62.32)
    r.bottleneck_before = attribute(0.02973, 0.03348, 0.06232, num_workers=0)
    r.bottleneck_after = attribute(0.02973, 0.03348, 0.03428, num_workers=2)
    r.loader_speedup = 1.818
    r.loader_description = "workers=2, pin_memory, persistent"
    r.trials = [trial("bf16 autocast + channels_last", True, 1.880)]
    text = r.report()
    assert "before:" in text
    assert "after:" in text
    assert "barely overlapping" in text        # the before-advice
    assert "workers=2" in text
    assert "total: 3.42x" in text
