"""An equivalence check that did not really run must never read as a pass.

Three ways a check can silently be empty, each of which used to look like
"identical": the reference produced no usable gradients, the reference or the
candidate overflowed without any single element being NaN, and a run in which
no batch was ever compared. Runs the real `tune()`, `capture_reference` and
`compare_to_reference` against the numpy stand-in for torch in `torch_stub.py`.

What this cannot show: how real autograd behaves for an op with no gradient, or
real float32 overflow. The stand-in produces the *conditions* (None grads, huge
finite values); that torch produces those conditions is a property of torch.
"""

from __future__ import annotations

import contextlib
import sys
from unittest import mock

import pytest
from torch_stub import ALL, FP16_ONLY, World, run_tune

from novatensor.adapters import equivalence as eq_mod
from novatensor.adapters.configs import TrainingConfig
from novatensor.policy import Risk

REFERENCE_ONLY = lambda mode: (  # noqa: E731
    lambda config, backward_only: mode if (config.is_baseline and backward_only) else None
)
CANDIDATE_ONLY = lambda mode, name=None: (  # noqa: E731
    lambda config, backward_only: (
        mode if (not config.is_baseline and (name is None or config.name == name)) else None
    )
)


# --- end to end, through tune(), at every risk level -------------------------

@pytest.mark.parametrize(
    "mode,risk", [(m, r) for m in ("none", "zero", "huge") for r in Risk],
    ids=lambda v: v if isinstance(v, str) else v.value,
)
def test_a_reference_that_cannot_verify_anything_accepts_nothing_at_any_risk_level(mode, risk):
    """No gradients, all-zero gradients, or overflowing gradients in the original."""
    result, _, _ = run_tune(ALL, hook=REFERENCE_ONLY(mode), risk=risk)

    assert not result.accepted, [t.describe() for t in result.accepted]
    assert len(result.trials) == len(ALL)
    for t in result.trials:
        assert "could not verify" in t.decision.reason, t.decision.reason


@pytest.mark.parametrize("risk", list(Risk))
def test_a_candidate_whose_gradients_overflow_is_rejected_at_every_risk_level(risk):
    result, _, _ = run_tune(ALL, hook=CANDIDATE_ONLY("huge", FP16_ONLY.name), risk=risk)

    bad = next(t for t in result.trials if t.name == FP16_ONLY.name)
    assert not bad.accepted
    assert bad.equivalence.produced_non_finite
    assert "NaN or Inf" in bad.decision.reason


# --- the building blocks, directly -------------------------------------------

@contextlib.contextmanager
def _world(hook=None):
    world = World(hook)
    with mock.patch.dict(sys.modules, {"torch": world.torch}):
        yield world


def _steps(world, config=None):
    config = config or TrainingConfig()
    return world.make_step(world.model, world.optimizer, None, None, config,
                           backward_only=True)


def _capture(world, n=3):
    return eq_mod.capture_reference(
        world.model, world.optimizer, [(float(i + 1), 0) for i in range(n)],
        _steps(world),
    )


def test_an_overflowing_reference_is_flagged_not_compared():
    """Every element is finite, but the norm is inf: the cosine would be NaN, and
    `max(0.0, nan)` would have scored it as a perfect match."""
    with _world(REFERENCE_ONLY("huge")) as world:
        ref = _capture(world)
        check = eq_mod.compare_to_reference(
            world.model, world.optimizer, ref, _steps(world))

    assert ref.non_finite
    assert check.reference_non_finite
    assert check.batches_compared == 0
    assert not check.is_bitwise_identical


def test_a_reference_with_no_gradients_has_nothing_to_compare():
    with _world(REFERENCE_ONLY("none")) as world:
        ref = _capture(world)
        check = eq_mod.compare_to_reference(
            world.model, world.optimizer, ref, _steps(world))

    assert ref.batches == ()
    assert check.batches_compared == 0
    assert not check.is_bitwise_identical


def test_an_all_zero_reference_compares_nothing_rather_than_everything():
    with _world(REFERENCE_ONLY("zero")) as world:
        ref = _capture(world)
        check = eq_mod.compare_to_reference(
            world.model, world.optimizer, ref, _steps(world))

    assert check.batches_compared == 0
    assert not check.is_bitwise_identical


def test_a_candidate_whose_norm_overflows_is_reported_as_non_finite():
    with _world(CANDIDATE_ONLY("huge")) as world:
        ref = _capture(world)
        check = eq_mod.compare_to_reference(
            world.model, world.optimizer, ref, _steps(world, TrainingConfig(channels_last=True)))

    assert check.produced_non_finite
    assert not check.is_bitwise_identical


def test_state_is_restored_after_each_invalid_reference():
    for mode in ("none", "zero", "huge", "nan"):
        with _world(REFERENCE_ONLY(mode)) as world:
            before = world.ambient()
            ref = _capture(world)
            eq_mod.compare_to_reference(world.model, world.optimizer, ref, _steps(world))
            after = world.ambient()
        for key in before:
            assert (before[key] == after[key]).all() if hasattr(before[key], "all") \
                else before[key] == after[key], f"{mode}: {key}"
