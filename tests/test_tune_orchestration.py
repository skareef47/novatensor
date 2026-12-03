"""Control-flow tests for `tune()` itself, run without torch.

`tune()` is mostly orchestration: it decides what to measure, in what order, and
what to do when a measurement fails. None of that needs a GPU to check, only the
measurements do. So these tests replace every function that touches torch with a
scripted stand-in and assert on what `tune()` does with the outcomes.

What this does NOT cover: whether the real measurements are right. That needs
hardware and lives in `scripts/`. A passing run here says the decisions around
the measurements hold, nothing about the measurements.
"""

from __future__ import annotations

import contextlib
import importlib
import itertools
import sys
import types
from unittest import mock

import pytest

from novatensor.adapters import configs as cfg_mod
from novatensor.adapters import dataflow as dataflow_mod
from novatensor.adapters import equivalence as equivalence_mod
from novatensor.adapters import timing as timing_mod
from novatensor.adapters.amp import BF16
from novatensor.adapters.configs import TrainingConfig
from novatensor.adapters.timing import ProbeResult
from novatensor.capabilities import Capabilities
from novatensor.policy import EquivalenceCheck

# `novatensor.tune` the attribute is the function (re-exported by __init__), so the
# module has to be fetched explicitly to patch its globals.
tune_mod = importlib.import_module("novatensor.tune")


# --- stand-ins ---------------------------------------------------------------

class FakeDevice:
    def __init__(self, type="cuda"):
        self.type = type


class FakeParam:
    def __init__(self, ndim=2, device=None):
        self._ndim = ndim
        self.device = device or FakeDevice("cuda")

    def dim(self):
        return self._ndim


class FakeModel:
    def __init__(self, params=None):
        self._params = [FakeParam()] if params is None else params

    def parameters(self):
        return iter(self._params)


class FakeLoader:
    """Has the three attributes `_is_dataloader` looks for."""

    dataset = object()
    batch_size = 8
    sampler = object()
    num_workers = 0
    pin_memory = False
    persistent_workers = False
    prefetch_factor = None


class OutOfMemoryError(RuntimeError):
    """Named like torch's, which is how `tune` recognises it without torch."""


def caps(cuda=True):
    return Capabilities(
        torch_version="2.4.1+cu124",
        device_type="cuda" if cuda else "cpu",
        device_name="RTX 3050" if cuda else "cpu",
        compute_capability=(8, 6) if cuda else None,
        total_vram_bytes=4 * 1024**3 if cuda else 0,
        cpu_count=16, os_name="Linux",
        supports_fp16=False, supports_bf16=cuda,
        supports_tf32=cuda, cudnn_available=cuda, compile_available=False,
    )


def timings(median, n=12):
    """Tight, repeatable block timings so `compare` has a clean verdict."""
    return [median * (1.0 + 0.001 * (i % 3)) for i in range(n)]


BASE_S, FAST_S = 0.030, 0.018

GOOD_EQUIVALENCE = EquivalenceCheck(
    direction_deviation=1e-8, norm_ratio=1.0, produced_non_finite=False,
    batches_compared=6, reference_grad_norm=1.0, param_norm=10.0,
    expected_deviation_floor=2.0**-8,
)


def probe_result(median):
    return ProbeResult(label="x", timings_s=tuple(timings(median)),
                       peak_vram_bytes=0, steps_completed=20)


def default_loader_timing(model, optimizer, loss_fn, loader, device, config, **kw):
    """Plain config is the baseline; anything else is 'faster'."""
    return timings(BASE_S if config.is_baseline else FAST_S)


def run_tune(
    *, configs, loader_timing=default_loader_timing, equivalence=None,
    machine=None, model=None, data=None, fetch_timing=None, fixed=None, **tune_kwargs,
):
    """Run `tune()` with every torch-touching call replaced by a stand-in."""
    equivalence = equivalence or (lambda *a, **k: GOOD_EQUIVALENCE)
    data = data if data is not None else FakeLoader()
    model = model if model is not None else FakeModel()
    fake_torch = types.ModuleType("torch")
    fake_torch.bfloat16, fake_torch.float16 = "bfloat16", "float16"
    # tune() reads the user's cudnn.benchmark to decide whether to offer it
    fake_torch.backends = types.SimpleNamespace(
        cudnn=types.SimpleNamespace(benchmark=False)
    )

    with contextlib.ExitStack() as stack:
        stack.enter_context(mock.patch.dict(sys.modules, {"torch": fake_torch}))
        patch = lambda target, name, **kw: stack.enter_context(  # noqa: E731
            mock.patch.object(target, name, **kw)
        )
        patch(tune_mod, "probe", return_value=machine or caps())
        patch(tune_mod, "_time_through_loader", side_effect=loader_timing)
        if fixed is None:
            patch(timing_mod, "fixed_batches", return_value=[(1, 2), (3, 4)])
        else:                                 # a stand-in that really consumes `data`
            patch(timing_mod, "fixed_batches", side_effect=fixed)
        patch(timing_mod, "preserved", side_effect=lambda m, o: contextlib.nullcontext())
        patch(timing_mod, "released_memory",
              side_effect=lambda device_type: contextlib.nullcontext())
        patch(timing_mod, "probe_blocks",
              side_effect=lambda *a, **k: probe_result(BASE_S if k.get("label") == "compute" else FAST_S))
        patch(cfg_mod, "make_step", side_effect=lambda *a, **k: (lambda batch: None))
        patch(cfg_mod, "apply_globals")
        if configs is not None:               # None: use the real enumeration
            patch(cfg_mod, "enumerate_configs", return_value=configs)
        patch(dataflow_mod, "time_fetches", return_value=fetch_timing or [0.002] * 20)
        patch(dataflow_mod, "rebuild", side_effect=lambda loader, spec: loader)
        # The original's gradients are captured once, then every candidate is
        # compared against that; `equivalence` stands in for the comparison.
        patch(equivalence_mod, "capture_reference", return_value=object())
        patch(equivalence_mod, "compare_to_reference", side_effect=equivalence)
        return tune_mod.tune(
            model, object(), lambda out, y: None, data, verbose=False, **tune_kwargs
        )


def trial_named(result, name):
    return next(t for t in result.trials if t.name == name)


FAST_CONFIG = TrainingConfig(cudnn_benchmark=True)
AMP_CONFIG = TrainingConfig(amp=BF16)


# --- sanity: the harness itself ---------------------------------------------

def test_harness_runs_a_clean_tune_end_to_end():
    result = run_tune(configs=[FAST_CONFIG])
    assert [t.name for t in result.trials] == [FAST_CONFIG.name]
    assert trial_named(result, FAST_CONFIG.name).accepted
    assert result.config == FAST_CONFIG


# --- B1: a failing candidate must be a rejected trial, not a crash ----------

def test_oom_on_the_loader_path_rejects_that_candidate_only():
    def timing(model, optimizer, loss_fn, loader, device, config, **kw):
        if config.amp is not None:
            raise OutOfMemoryError("CUDA out of memory. Tried to allocate 2.00 GiB")
        return default_loader_timing(model, optimizer, loss_fn, loader, device, config)

    result = run_tune(configs=[AMP_CONFIG, FAST_CONFIG], loader_timing=timing)

    oom = trial_named(result, AMP_CONFIG.name)
    assert not oom.accepted
    assert "ran out of GPU memory" in oom.decision.reason
    # The failure must not stop the remaining candidates from being measured.
    assert trial_named(result, FAST_CONFIG.name).accepted
    assert result.config == FAST_CONFIG


def test_unexpected_error_on_the_loader_path_is_reported_with_its_cause():
    def timing(model, optimizer, loss_fn, loader, device, config, **kw):
        if config.amp is not None:
            raise RuntimeError("Inductor failed to build a kernel")
        return default_loader_timing(model, optimizer, loss_fn, loader, device, config)

    result = run_tune(configs=[AMP_CONFIG, FAST_CONFIG], loader_timing=timing)

    failed = trial_named(result, AMP_CONFIG.name)
    assert not failed.accepted
    assert "failed to run" in failed.decision.reason
    assert "Inductor failed to build a kernel" in failed.decision.reason
    assert trial_named(result, FAST_CONFIG.name).accepted


def test_error_inside_the_equivalence_check_is_a_rejected_trial():
    def equivalence(*args, **kwargs):
        if kwargs.get("deviation_floor", 0.0) > 1e-3:   # the bf16 candidate
            raise RuntimeError("bf16 is not supported by this operator")
        return GOOD_EQUIVALENCE

    result = run_tune(configs=[AMP_CONFIG, FAST_CONFIG], equivalence=equivalence)

    failed = trial_named(result, AMP_CONFIG.name)
    assert not failed.accepted
    assert "bf16 is not supported by this operator" in failed.decision.reason
    assert trial_named(result, FAST_CONFIG.name).accepted


def test_out_of_memory_in_the_equivalence_check_is_reported_as_oom():
    def equivalence(*args, **kwargs):
        raise OutOfMemoryError("CUDA out of memory")

    result = run_tune(configs=[AMP_CONFIG], equivalence=equivalence)
    assert "ran out of GPU memory" in trial_named(result, AMP_CONFIG.name).decision.reason


def test_failure_measuring_the_baseline_through_the_loader_leaves_setup_alone():
    def timing(*args, **kwargs):
        raise RuntimeError("DataLoader worker exited unexpectedly")

    data = FakeLoader()
    result = run_tune(configs=[FAST_CONFIG], loader_timing=timing, data=data)

    assert result.trials == []
    assert result.config is None
    assert result.loader is data          # the user's own loader, untouched
    assert result.accepted == []


def test_failures_never_swallow_keyboard_interrupt():
    def timing(model, optimizer, loss_fn, loader, device, config, **kw):
        if config.amp is not None:
            raise KeyboardInterrupt
        return default_loader_timing(model, optimizer, loss_fn, loader, device, config)

    with pytest.raises(KeyboardInterrupt):
        run_tune(configs=[AMP_CONFIG], loader_timing=timing)


# --- the helpers that make that possible ------------------------------------

def test_oom_is_recognised_by_type_name_and_by_message():
    assert tune_mod._is_out_of_memory(OutOfMemoryError("anything"))
    assert tune_mod._is_out_of_memory(RuntimeError("CUDA out of memory. Tried to..."))
    assert not tune_mod._is_out_of_memory(RuntimeError("shape mismatch"))
    assert not tune_mod._is_out_of_memory(ValueError("out of memory"))


def test_attempt_returns_a_value_or_the_failure_as_data():
    assert tune_mod._attempt(lambda a, b: a + b, 1, 2) == (3, None, False)

    value, error, oom = tune_mod._attempt(lambda: 1 / 0)
    assert value is None and oom is False
    assert error.startswith("ZeroDivisionError")

    def explode():
        raise OutOfMemoryError("CUDA out of memory\nlong allocator report follows")

    value, error, oom = tune_mod._attempt(explode)
    assert value is None and oom is True
    assert "\n" not in error          # one readable line, not a traceback


# --- B7: the model's device decides what applies, not the machine's ---------

def test_cpu_model_on_a_cuda_machine_is_not_offered_cuda_candidates():
    """A GPU being present says nothing about where this model lives."""
    cpu_model = FakeModel([FakeParam(2, FakeDevice("cpu"))])

    result = run_tune(configs=None, model=cpu_model, machine=caps(cuda=True))

    assert result.trials == []                      # no bf16, no cuDNN flags
    assert not result.capabilities.is_cuda
    assert result.capabilities.supports_bf16 is False
    assert "CPU" in result.capabilities.summary()


def test_cuda_model_on_a_cuda_machine_is_unchanged():
    gpu_model = FakeModel([FakeParam(2, FakeDevice("cuda"))])

    result = run_tune(configs=None, model=gpu_model, machine=caps(cuda=True))

    assert result.capabilities.is_cuda
    assert any(t.name.startswith("bf16") for t in result.trials)


def test_a_model_without_parameters_gets_a_clear_error():
    with pytest.raises(ValueError, match="parameter"):
        run_tune(configs=[FAST_CONFIG], model=FakeModel([]))


def test_for_device_returns_the_same_capabilities_when_nothing_changes():
    machine = caps(cuda=True)
    assert machine.for_device("cuda") is machine
    cpu = caps(cuda=False)
    assert cpu.for_device("cpu") is cpu


def test_for_device_cpu_drops_every_gpu_only_capability():
    machine = caps(cuda=True)
    view = machine.for_device("cpu")

    assert view.device_type == "cpu" and not view.is_cuda
    assert view.compute_capability is None and view.total_vram_bytes == 0
    assert not (view.supports_fp16 or view.supports_bf16 or view.supports_tf32)
    assert not view.cudnn_available
    # what is about the machine, not the device, is kept
    assert view.cpu_count == machine.cpu_count
    assert view.torch_version == machine.torch_version
    assert view.os_name == machine.os_name
    assert view.compile_available == machine.compile_available
    # and the original is not altered
    assert machine.is_cuda and machine.supports_bf16


# --- review findings: generators, batch format, worker count -----------------

def consume(loader, n):
    """Like the real `fixed_batches`: reads ``n`` batches out of ``loader``."""
    return list(itertools.islice(loader, n))


def test_generator_data_loses_no_batches():
    """Reading sample batches used to consume them from the user's one-shot stream,
    so training on `result.loader` silently skipped the first ``n_batches``."""
    source = [(i, i * 10) for i in range(20)]
    result = run_tune(configs=[FAST_CONFIG], data=(b for b in source),
                      fixed=consume, n_batches=3)
    assert list(result.loader) == source


def test_generator_shorter_than_the_sample_still_yields_everything():
    source = [(1, 2), (3, 4)]
    result = run_tune(configs=[FAST_CONFIG], data=iter(source), fixed=consume,
                      n_batches=8)
    assert list(result.loader) == source


def test_a_list_is_handed_back_unchanged():
    source = [(1, 2), (3, 4), (5, 6)]
    result = run_tune(configs=[FAST_CONFIG], data=source, fixed=consume, n_batches=2)
    assert result.loader is source


@pytest.mark.parametrize("bad", [{"input_ids": 1, "labels": 2}, (1, 2, 3), 5])
def test_batches_that_are_not_input_target_pairs_fail_clearly(bad):
    with pytest.raises(ValueError, match=r"\(inputs, targets\)"):
        run_tune(configs=[FAST_CONFIG], data=[bad], fixed=lambda loader, n: [bad])


class WorkerLoader(FakeLoader):
    num_workers = 4


def test_a_loader_that_already_has_workers_is_not_divided_by_them_twice():
    """The fetch time was measured with 4 workers running, so it is already about
    latency / 4. `attribute` divides by the worker count itself, so it must be
    given the latency back, or the data cost comes out 4x too small."""
    result = run_tune(configs=[FAST_CONFIG], data=WorkerLoader(),
                      fetch_timing=[0.004] * 20)
    before = result.bottleneck_before
    assert before.data_s == pytest.approx(0.016)
    assert before.effective_data_s == pytest.approx(0.004)


def test_a_loader_without_workers_keeps_its_measured_fetch_time():
    result = run_tune(configs=[FAST_CONFIG], data=FakeLoader(),
                      fetch_timing=[0.004] * 20)
    assert result.bottleneck_before.data_s == pytest.approx(0.004)
