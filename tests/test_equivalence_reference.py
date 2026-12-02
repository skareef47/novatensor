"""B5: numerical equivalence is always judged against the untouched original.

The bug these tests pin down: `tune()` applied each candidate's process-wide flags
(`cudnn.benchmark`) and converted the model to channels_last *before* building
the "reference" step. So for a channels_last-only or cudnn.benchmark-only
candidate the reference ran under the candidate's own configuration, the two
sides were the same computation, and the check reported "identical" without
having compared anything.

How these tests run without torch
---------------------------------
They run the REAL `tune()`, the REAL `timing.preserved` / `TrainingSnapshot`
and the REAL gradient comparison, against a small numpy-backed stand-in for the
parts of torch they touch. What makes the stand-in worth having is that its
training step reads *ambient* state the way real PyTorch does -- the model's
memory format, `torch.backends.cudnn.benchmark`, the RNG and a BatchNorm-style
running buffer -- and perturbs its gradient accordingly. A reference computed
under the wrong ambient state therefore produces visibly wrong numbers.

What this does NOT show: that real cuDNN, real autocast or a real GPU behave this
way. Only the control flow and state handling around them is verified; the numbers
are a model of torch's behaviour, not torch's. `tests/test_equivalence_torch.py`
holds the tests that need real tensors.
"""

from __future__ import annotations

import contextlib
import sys
from unittest import mock

import numpy as np
import pytest
from torch_stub import (
    ALL,
    BENCHMARK,
    BF16_ONLY,
    BOTH,
    CHANNELS_LAST,
    FP16_ONLY,
    World,
    assert_ambient_equal,
    references,
    run_tune,
    trial,
)

from novatensor.adapters.amp import BF16, FP16
from novatensor.adapters.configs import TrainingConfig
from novatensor.policy import Risk


# --- the reference is the untouched original ---------------------------------

def test_reference_steps_run_under_the_original_configuration():
    """Not under any candidate's layout or cuDNN flag."""
    _, world, _ = run_tune(ALL)

    refs = references(world)
    assert refs, "no reference step ran at all"
    assert all(e["layout"] == "contiguous_format" for e in refs)
    assert all(e["benchmark"] is False for e in refs)


def test_reference_is_captured_once_before_any_candidate_runs():
    """Captured up front, not rebuilt per candidate, so no candidate can shape it."""
    _, world, _ = run_tune(ALL)

    kinds = ["ref" if (e["plain"] and e["backward_only"])
             else "cand" if e["backward_only"] else "other" for e in world.events]
    first_candidate = kinds.index("cand")
    assert "ref" not in kinds[first_candidate:], "reference rebuilt after a candidate ran"
    assert kinds.count("ref") == 3          # one pass over the 3 batches, in total


def test_every_candidate_sees_the_same_reference_gradients():
    """The same batch gives the same reference gradient, whichever candidate asks."""
    _, world, _ = run_tune(ALL)

    by_batch = {}
    for e in references(world):
        by_batch.setdefault(e["x"], []).append(e["grad"])
    for x, grads in by_batch.items():
        assert all(np.array_equal(grads[0], g) for g in grads), f"batch {x}"


# --- candidates that change no arithmetic are no longer compared to themselves

def test_channels_last_only_candidate_is_compared_to_the_original_layout():
    """Used to read 0.0: reference and candidate both ran channels_last."""
    result, _, _ = run_tune([CHANNELS_LAST])

    eq = trial(result, CHANNELS_LAST).equivalence
    assert eq.direction_deviation > 1e-8
    assert eq.batches_compared == 3


def test_cudnn_benchmark_only_candidate_is_compared_to_the_default_algorithms():
    """Used to read 0.0: reference and candidate both ran with benchmark on."""
    result, _, _ = run_tune([BENCHMARK])

    eq = trial(result, BENCHMARK).equivalence
    assert eq.direction_deviation > 1e-8
    assert eq.batches_compared == 3


def test_combined_candidate_reflects_both_changes():
    result, _, _ = run_tune([CHANNELS_LAST, BENCHMARK, BOTH])

    dev = lambda c: trial(result, c).equivalence.direction_deviation  # noqa: E731
    assert dev(BOTH) > max(dev(CHANNELS_LAST), dev(BENCHMARK))


def test_an_unchanged_configuration_compares_as_identical():
    """If state were not restored between passes, buffers and RNG would differ here."""
    result, _, _ = run_tune([TrainingConfig()])

    eq = trial(result, TrainingConfig()).equivalence
    assert eq.direction_deviation < 1e-12
    assert eq.norm_ratio == pytest.approx(1.0)


@pytest.mark.parametrize("config", [BF16_ONLY, FP16_ONLY], ids=["bf16", "fp16"])
def test_reduced_precision_candidates_are_measured_against_fp32(config):
    result, _, _ = run_tune([config])

    eq = trial(result, config).equivalence
    assert eq.direction_deviation > 1e-8
    assert eq.batches_compared == 3
    # fp16's fixed loss scale must be divided back out, or step size looks changed.
    assert eq.norm_ratio == pytest.approx(1.0, abs=1e-2)
    assert eq.expected_deviation_floor == config.amp.deviation_floor


def test_bf16_is_coarser_than_fp16():
    result, _, _ = run_tune([BF16_ONLY, FP16_ONLY])

    assert (trial(result, BF16_ONLY).equivalence.direction_deviation
            > trial(result, FP16_ONLY).equivalence.direction_deviation)


# --- candidate order must not matter -----------------------------------------

def _summary(result):
    return {t.name: (t.equivalence.direction_deviation, t.equivalence.norm_ratio,
                     t.equivalence.batches_compared, t.accepted)
            for t in result.trials}


ORDERS = [ALL, ALL[::-1], ALL[2:] + ALL[:2], [ALL[i] for i in (3, 0, 4, 2, 1)]]


def test_verdicts_do_not_depend_on_the_order_candidates_are_evaluated():
    summaries = [_summary(run_tune(order)[0]) for order in ORDERS]

    assert all(s == summaries[0] for s in summaries)


def test_the_reference_itself_does_not_depend_on_the_order_candidates_are_evaluated():
    """Not merely the verdicts: the reference gradients, step for step."""
    ref_grads = [[e["grad"] for e in references(run_tune(order)[1])] for order in ORDERS]

    assert all(len(g) == len(ref_grads[0]) for g in ref_grads)
    for grads in ref_grads[1:]:
        assert all(np.array_equal(a, b) for a, b in zip(ref_grads[0], grads))


def test_a_candidate_is_unaffected_by_which_others_were_tried_before_it():
    alone, _, _ = run_tune([BOTH])
    after_many, _, _ = run_tune([CHANNELS_LAST, FP16_ONLY, BENCHMARK, BOTH])

    assert (trial(alone, BOTH).equivalence.direction_deviation
            == trial(after_many, BOTH).equivalence.direction_deviation)


# --- state is left exactly as it was found -----------------------------------

def test_model_optimizer_rng_layout_and_cudnn_flags_are_restored():
    _, world, before = run_tune(ALL)

    assert_ambient_equal(before, world.ambient())


def _raise_for_fp16(config, backward_only):
    if config.amp is FP16 and backward_only:
        raise RuntimeError("op not implemented for Half")


def _nan_for_fp16(config, backward_only):
    return "nan" if config.amp is FP16 and backward_only else None


def _raise_for_reference(config, backward_only):
    if config.is_baseline and backward_only:
        raise RuntimeError("original step failed")


@pytest.mark.parametrize("hook", [_raise_for_fp16, _nan_for_fp16, _raise_for_reference],
                         ids=["candidate-raises", "candidate-nan", "reference-raises"])
def test_state_is_restored_even_when_a_comparison_fails(hook):
    _, world, before = run_tune(ALL, hook=hook)

    assert_ambient_equal(before, world.ambient())


# --- failures are conservative, and isolated ---------------------------------

def test_a_candidate_that_raises_is_rejected_with_its_cause():
    result, _, _ = run_tune(ALL, hook=_raise_for_fp16)

    failed = trial(result, FP16_ONLY)
    assert not failed.accepted
    assert "op not implemented for Half" in failed.decision.reason


def test_a_failing_candidate_does_not_disturb_the_others():
    """Their comparisons are against the same untouched reference as before."""
    with_failure, _, _ = run_tune(ALL, hook=_raise_for_fp16)
    healthy, _, _ = run_tune([c for c in ALL if c is not FP16_ONLY])

    for c in (CHANNELS_LAST, BENCHMARK, BOTH, BF16_ONLY):
        assert (trial(with_failure, c).equivalence.direction_deviation
                == trial(healthy, c).equivalence.direction_deviation)


def test_a_candidate_producing_nan_is_rejected():
    result, _, _ = run_tune(ALL, hook=_nan_for_fp16)

    bad = trial(result, FP16_ONLY)
    assert not bad.accepted
    assert bad.equivalence.produced_non_finite
    assert "NaN" in bad.decision.reason


def test_if_the_original_cannot_produce_reference_gradients_nothing_is_accepted():
    """No reference means no candidate can be verified; it must not mean 'identical'."""
    result, _, _ = run_tune(ALL, hook=_raise_for_reference)

    assert len(result.trials) == len(ALL)
    assert not result.accepted
    for t in result.trials:
        assert "could not verify" in t.decision.reason
        assert "original" in t.decision.reason


@pytest.mark.parametrize("risk", list(Risk))
def test_a_nan_original_is_never_accepted_at_any_risk_level(risk):
    nan_reference = lambda config, bo: "nan" if (config.is_baseline and bo) else None  # noqa: E731

    result, _, _ = run_tune(ALL, hook=nan_reference, risk=risk)

    assert not result.accepted
    assert all("could not verify" in t.decision.reason for t in result.trials)


# --- the new building blocks, directly ---------------------------------------

@contextlib.contextmanager
def world_in_sys_modules(hook=None):
    world = World(hook)
    with mock.patch.dict(sys.modules, {"torch": world.torch}):
        yield world


def _step(world, config, **kw):
    return world.make_step(world.model, world.optimizer, None, None, config, **kw)


def test_comparison_configures_the_candidate_after_restoring_the_original():
    """restore -> configure -> step, so nothing of the candidate can reach the reference."""
    from novatensor.adapters.equivalence import capture_reference, compare_to_reference

    with world_in_sys_modules() as w:
        plain = _step(w, TrainingConfig(), backward_only=True)
        batches = [(1.0, 0), (2.0, 0)]
        ref = capture_reference(w.model, w.optimizer, batches, reference_step=plain)

        seen = []

        def configure():
            seen.append(("configure", w.model.w.fmt, w.torch.backends.cudnn.benchmark))
            w.torch.backends.cudnn.benchmark = True
            w.model.to(memory_format="channels_last")

        compare_to_reference(
            w.model, w.optimizer, ref,
            _step(w, TrainingConfig(channels_last=True, cudnn_benchmark=True),
                  backward_only=True),
            configure=configure,
        )

        # Every time configure ran, the model was back in its original state...
        assert seen == [("configure", "contiguous_format", False)] * 2
        # ...and the step that followed ran in the candidate's.
        cand = [e for e in w.events if not e["plain"]]
        assert all(e["layout"] == "channels_last" and e["benchmark"] for e in cand)


def test_capture_and_compare_leave_everything_as_found():
    from novatensor.adapters.equivalence import capture_reference, compare_to_reference

    with world_in_sys_modules() as w:
        before = w.ambient()
        ref = capture_reference(
            w.model, w.optimizer, [(1.0, 0), (2.0, 0)],
            reference_step=_step(w, TrainingConfig(), backward_only=True),
        )
        assert_ambient_equal(before, w.ambient())

        compare_to_reference(
            w.model, w.optimizer, ref,
            _step(w, TrainingConfig(amp=BF16), backward_only=True),
            configure=lambda: w.model.to(memory_format="channels_last"),
        )
        assert_ambient_equal(before, w.ambient())


def test_the_captured_reference_is_not_altered_by_comparisons():
    from novatensor.adapters.equivalence import capture_reference, compare_to_reference

    with world_in_sys_modules() as w:
        ref = capture_reference(
            w.model, w.optimizer, [(1.0, 0), (2.0, 0)],
            reference_step=_step(w, TrainingConfig(), backward_only=True),
        )
        first = compare_to_reference(
            w.model, w.optimizer, ref,
            _step(w, TrainingConfig(amp=BF16), backward_only=True),
        )
        compare_to_reference(                      # a different candidate in between
            w.model, w.optimizer, ref,
            _step(w, TrainingConfig(amp=FP16), backward_only=True, manual_scale=1024.0),
            grad_scale=1024.0,
        )
        again = compare_to_reference(
            w.model, w.optimizer, ref,
            _step(w, TrainingConfig(amp=BF16), backward_only=True),
        )

        assert again.direction_deviation == first.direction_deviation
        assert again.norm_ratio == first.norm_ratio


def test_a_failing_candidate_step_still_restores_the_original():
    from novatensor.adapters.equivalence import capture_reference, compare_to_reference

    with world_in_sys_modules() as w:
        ref = capture_reference(
            w.model, w.optimizer, [(1.0, 0)],
            reference_step=_step(w, TrainingConfig(), backward_only=True),
        )
        before = w.ambient()

        def configure():
            w.model.to(memory_format="channels_last")
            w.torch.backends.cudnn.benchmark = True

        def explode(batch):
            raise RuntimeError("unsupported operation")

        with pytest.raises(RuntimeError, match="unsupported operation"):
            compare_to_reference(w.model, w.optimizer, ref, explode, configure=configure)

        assert_ambient_equal(before, w.ambient())


def test_check_equivalence_keeps_its_original_signature_and_result():
    """Public API: scripts/ and users call it directly, with no reference object."""
    from novatensor.adapters.equivalence import check_equivalence

    with world_in_sys_modules() as w:
        before = w.ambient()
        eq = check_equivalence(
            w.model, w.optimizer, [(1.0, 0), (2.0, 0), (3.0, 0)],
            reference_step=_step(w, TrainingConfig(), backward_only=True),
            candidate_step=_step(w, TrainingConfig(amp=BF16), backward_only=True),
            grad_scale=1.0, deviation_floor=BF16.deviation_floor,
        )

        assert eq.batches_compared == 3
        assert eq.direction_deviation > 1e-8
        assert not eq.produced_non_finite and not eq.reference_non_finite
        assert_ambient_equal(before, w.ambient())
