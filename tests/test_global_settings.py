"""The user's process-wide settings are theirs: tuning must borrow, never overwrite.

The only global the package sets is `torch.backends.cudnn.benchmark`. Three rules:

1. The original configuration is measured, and every candidate is compared and
   timed, under the user's own setting. A candidate may turn the flag *on*; no
   candidate turns it *off*, because "off" is not an optimization and would make
   the comparison against an original that has it on a comparison between two
   different cuDNN configurations.
2. Whatever a candidate did is undone afterwards -- on success, on an ordinary
   exception, and on Ctrl-C.
3. `TuneResult.prepare()` is the one deliberate, persistent change. It may enable
   the flag when the winner needs it; it never disables one the user enabled.

Runs the real `tune()`, `preserved` and `TuneResult.prepare` against the stand-in
for torch in `torch_stub.py`. It cannot show what real cuDNN does with the flag.
"""

from __future__ import annotations

import contextlib
import sys
from unittest import mock

import pytest
from torch_stub import (
    ALL,
    BENCHMARK,
    BF16_ONLY,
    BOTH,
    World,
    assert_ambient_equal,
    run_tune,
    trial,
)

from novatensor.adapters import configs as cfg_mod
from novatensor.adapters.configs import TrainingConfig
from novatensor.capabilities import Capabilities
from novatensor.tune import TuneResult

AMBIENT = pytest.mark.parametrize("ambient", [False, True], ids=["off", "on"])


def _caps():
    return Capabilities(
        torch_version="2.4.1", device_type="cpu", device_name="cpu",
        compute_capability=None, total_vram_bytes=0, cpu_count=1, os_name="Linux",
        supports_fp16=False, supports_bf16=False, supports_tf32=False,
        cudnn_available=True, compile_available=False, compile_unavailable_reason=None,
    )


@contextlib.contextmanager
def _torch(benchmark):
    world = World(benchmark=benchmark)
    with mock.patch.dict(sys.modules, {"torch": world.torch}):
        yield world.torch.backends.cudnn


# --- rule 1 and 2, through tune() --------------------------------------------

@AMBIENT
def test_the_users_benchmark_setting_survives_tuning(ambient):
    result, world, before = run_tune(ALL, ambient_benchmark=ambient)

    assert world.torch.backends.cudnn.benchmark is ambient
    assert_ambient_equal(before, world.ambient())
    assert len(result.trials) == len(ALL)


@AMBIENT
def test_the_original_is_measured_under_the_users_own_setting(ambient):
    _, world, _ = run_tune(ALL, ambient_benchmark=ambient)

    refs = [e for e in world.events if e["plain"] and e["backward_only"]]
    assert refs and all(e["benchmark"] is ambient for e in refs)


def test_when_the_user_has_benchmark_on_no_candidate_turns_it_off():
    """A bf16-only or channels_last-only candidate used to run with the flag
    forced to False, so it was compared -- and timed -- against an original that
    had it on: two cuDNN configurations, not one change."""
    _, world, _ = run_tune(ALL, ambient_benchmark=True)

    assert world.events
    offenders = [(e["config"], e["backward_only"]) for e in world.events
                 if e["benchmark"] is not True]
    assert offenders == []
    assert world.timed and all(on is True for _, on in world.timed)


def test_an_unchanged_candidate_is_identical_when_the_user_has_benchmark_on():
    """Same configuration as the original, in the same cuDNN state: nothing differs.
    With the flag forced off for the candidate, it differed from itself."""
    result, _, _ = run_tune([TrainingConfig()], ambient_benchmark=True)

    check = trial(result, TrainingConfig()).equivalence
    assert check.batches_compared > 0
    assert check.direction_deviation < 1e-12           # float64 round-off of 1 - cos
    assert check.norm_ratio == pytest.approx(1.0, abs=1e-12)


def test_a_benchmark_candidate_gets_the_flag_only_while_it_is_evaluated():
    result, world, _ = run_tune(ALL, ambient_benchmark=False)

    for e in world.events:
        wants = "cudnn.benchmark" in e["config"]
        assert e["benchmark"] is (wants and not e["plain"]), e["config"]
    timed = dict(world.timed)
    assert timed[BENCHMARK.name] is True
    assert timed[BF16_ONLY.name] is False
    assert world.torch.backends.cudnn.benchmark is False


@AMBIENT
def test_tune_only_offers_to_enable_benchmark_when_the_user_has_it_off(ambient):
    # (the stand-in `enumerate_configs` records what tune() asked for)
    _, world, _ = run_tune(ALL, ambient_benchmark=ambient)
    (kwargs,) = world.enumerate_calls
    assert kwargs.get("include_cudnn_benchmark", True) is (not ambient)


def test_enumerate_configs_offers_benchmark_candidates_only_on_request():
    model = mock.Mock()
    with mock.patch.object(cfg_mod.layout, "inspect_model",
                           return_value=mock.Mock(applicable=False)):
        offered = cfg_mod.enumerate_configs(_caps(), model)
        withheld = cfg_mod.enumerate_configs(_caps(), model, include_cudnn_benchmark=False)

    assert any(c.cudnn_benchmark for c in offered)
    assert not any(c.cudnn_benchmark for c in withheld)


@AMBIENT
def test_apply_globals_never_turns_benchmark_off(ambient):
    with _torch(ambient) as cudnn:
        cfg_mod.apply_globals(TrainingConfig())
        assert cudnn.benchmark is ambient          # an unchanged config changes nothing
        cfg_mod.apply_globals(TrainingConfig(cudnn_benchmark=True))
        assert cudnn.benchmark is True             # enabling is the candidate's change


# --- rule 2: restoration on every failure path -------------------------------

def _boom(config, backward_only):
    if not config.is_baseline and config.cudnn_benchmark:
        raise RuntimeError("cudnn exploded")


def _interrupt(config, backward_only):
    if not config.is_baseline and config.cudnn_benchmark:
        raise KeyboardInterrupt


@AMBIENT
def test_benchmark_is_restored_when_a_candidate_comparison_raises(ambient):
    result, world, before = run_tune([BENCHMARK, BF16_ONLY], hook=_boom,
                                     ambient_benchmark=ambient)

    assert not trial(result, BENCHMARK).accepted
    assert "cudnn exploded" in trial(result, BENCHMARK).decision.reason
    assert_ambient_equal(before, world.ambient())


@AMBIENT
def test_benchmark_is_restored_when_a_candidate_fails_while_being_timed(ambient):
    def fail(world, config):
        if config.cudnn_benchmark:
            raise RuntimeError("timing exploded")

    result, world, before = run_tune([BENCHMARK, BOTH, BF16_ONLY], time_hook=fail,
                                     ambient_benchmark=ambient)

    assert "timing exploded" in trial(result, BENCHMARK).decision.reason
    assert_ambient_equal(before, world.ambient())


@pytest.mark.parametrize(
    "ambient,where", [(a, w) for a in (False, True) for w in ("comparison", "timing")],
    ids=lambda v: v if isinstance(v, str) else ("on" if v else "off"),
)
def test_ctrl_c_during_tuning_leaves_everything_as_found(ambient, where):
    world = World(_interrupt if where == "comparison" else None, benchmark=ambient)
    before = world.ambient()

    def interrupt(w, config):
        if config.cudnn_benchmark:
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        run_tune(ALL, world=world,
                 time_hook=interrupt if where == "timing" else None)

    assert_ambient_equal(before, world.ambient())
    assert world.torch.backends.cudnn.benchmark is ambient


# --- rule 3: TuneResult.prepare ----------------------------------------------

def _result(config):
    r = TuneResult(capabilities=_caps())
    r.config = config
    return r


@AMBIENT
def test_prepare_does_not_turn_off_a_benchmark_flag_the_winner_did_not_ask_about(ambient):
    with _torch(ambient) as cudnn:
        model = object()
        assert _result(TrainingConfig(amp=BF16_ONLY.amp)).prepare(model) is model
        assert cudnn.benchmark is ambient


def test_prepare_enables_benchmark_when_the_winner_needs_it():
    with _torch(False) as cudnn:
        _result(BENCHMARK).prepare(object())
        assert cudnn.benchmark is True


def test_prepare_with_nothing_accepted_touches_nothing():
    for ambient in (False, True):
        with _torch(ambient) as cudnn:
            _result(None).prepare(object())
            assert cudnn.benchmark is ambient


def test_prepare_is_idempotent():
    with _torch(False) as cudnn:
        r = _result(BENCHMARK)
        r.prepare(object())
        r.prepare(object())
        assert cudnn.benchmark is True
