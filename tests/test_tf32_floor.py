"""fp32 `channels_last` on a GPU that runs convolutions in TF32.

On an RTX 3050 Laptop (torch 2.4.1, cuDNN 9.1) the fp32 `channels_last` direction
deviation was ~2e-6 on a plain conv stack, 3.3e-5 with max-pool and 5.9e-4 on the
six-conv `trial_all` model, against ~1e-7 with `allow_tf32 = False`. PyTorch lets
cuDNN convolutions use TF32 by default on Ampere and newer, and NHWC kernels round
TF32 differently from NCHW ones. The floor the package assumed for a layout change,
float32 round-off (2**-23), was therefore wrong on such GPUs by a factor of ~5000,
which made the reported "N x floor" meaningless and kept the BALANCED limit pinned
at its 1e-3 absolute value however deep the network.

The fix is scoped narrowly: only a `channels_last` candidate, only when cuDNN would
actually run TF32 (CUDA device, compute capability >= 8, `cudnn.allow_tf32`), and it
changes nothing at CONSERVATIVE, whose limit ignores floors.

These tests run the real helpers against the numpy stand-in for torch. They show
the floor is chosen correctly; the numbers they cite were measured on hardware and
are recorded by `tests/test_cuda_hardware.py`.
"""

from __future__ import annotations

import contextlib
import sys
from types import SimpleNamespace
from unittest import mock

import pytest
from torch_stub import World

from novatensor.adapters import configs as cfg_mod
from novatensor.adapters.configs import TrainingConfig
from novatensor.policy import Risk, deviation_limit

TF32 = 2.0**-11          # unit round-off of a 10-bit mantissa, like fp16
FP32 = 2.0**-23
BATCHES = [(1.0, 0), (2.0, 0), (3.0, 0)]
CL = TrainingConfig(channels_last=True)
CUDA = SimpleNamespace(type="cuda")
CPU = SimpleNamespace(type="cpu")


@contextlib.contextmanager
def world(*, allow_tf32=True, capability=(8, 6)):
    w = World(None)
    w.torch.backends.cudnn.allow_tf32 = allow_tf32
    w.torch.cuda.get_device_capability = lambda device=None: capability
    with mock.patch.dict(sys.modules, {"torch": w.torch}), mock.patch.object(
        cfg_mod, "make_step", side_effect=w.make_step
    ):
        yield w


def _floor(config, device, **conditions):
    with world(**conditions) as w:
        ref = cfg_mod.capture_original(w.model, w.optimizer, None, device, BATCHES)
        eq = cfg_mod.compare_candidate(w.model, w.optimizer, None, device, config, ref)
    return eq.expected_deviation_floor


# --- the floor a config declares ---------------------------------------------

def test_channels_last_floor_is_tf32_when_convolutions_run_in_tf32():
    assert CL.floor_for(tf32_convolutions=True) == pytest.approx(TF32)
    assert CL.floor_for(tf32_convolutions=False) == pytest.approx(FP32)


def test_the_default_floor_is_unchanged():
    assert CL.deviation_floor == pytest.approx(FP32)
    assert TrainingConfig().deviation_floor == 0.0


def test_only_a_layout_change_gets_the_tf32_floor():
    """cudnn.benchmark picks another algorithm of the *same* TF32 setting as the
    baseline, and measured 1.2e-7, so it keeps the float32 round-off floor."""
    bench = TrainingConfig(cudnn_benchmark=True)
    assert bench.floor_for(tf32_convolutions=True) == pytest.approx(FP32)
    assert TrainingConfig().floor_for(tf32_convolutions=True) == 0.0


def test_reduced_precision_still_sets_the_floor_when_it_is_coarser():
    from novatensor.adapters.amp import BF16, FP16

    assert TrainingConfig(amp=BF16, channels_last=True).floor_for(
        tf32_convolutions=True
    ) == pytest.approx(BF16.deviation_floor)
    assert TrainingConfig(amp=FP16, channels_last=True).floor_for(
        tf32_convolutions=True
    ) == pytest.approx(FP16.deviation_floor)


# --- what the floor does to acceptance ----------------------------------------

def test_conservative_is_not_loosened():
    assert deviation_limit(Risk.CONSERVATIVE, TF32) == deviation_limit(Risk.CONSERVATIVE, FP32)
    assert deviation_limit(Risk.CONSERVATIVE, TF32) == 1e-6


def test_the_measured_hardware_deviations_are_a_small_multiple_of_the_tf32_floor():
    """Measured on the RTX 3050 Laptop (see the module docstring)."""
    for measured in (2.4e-6, 3.3e-5, 5.9e-4):
        assert measured / TF32 < 1.5
        assert measured <= deviation_limit(Risk.BALANCED, TF32)
    assert 5.9e-4 / FP32 > 4000     # what the old floor claimed it was


def test_balanced_limit_follows_the_floor_not_a_fixed_number():
    assert deviation_limit(Risk.BALANCED, TF32) == pytest.approx(5 * TF32)
    assert deviation_limit(Risk.BALANCED, TF32) > 1e-3
    assert deviation_limit(Risk.BALANCED, FP32) == 1e-3


# --- when compare_candidate applies it ----------------------------------------

def test_tf32_gpu_gets_the_tf32_floor():
    assert _floor(CL, CUDA) == pytest.approx(TF32)


@pytest.mark.parametrize("conditions", [
    {"allow_tf32": False},
    {"capability": (7, 5)},
], ids=["tf32-switched-off", "pre-ampere"])
def test_without_tf32_the_float32_floor_stays(conditions):
    assert _floor(CL, CUDA, **conditions) == pytest.approx(FP32)


def test_cpu_keeps_the_float32_floor():
    assert _floor(CL, CPU) == pytest.approx(FP32)


def test_a_failing_capability_query_falls_back_to_the_float32_floor():
    with world() as w:
        def boom(device=None):
            raise RuntimeError("no driver")
        w.torch.cuda.get_device_capability = boom
        ref = cfg_mod.capture_original(w.model, w.optimizer, None, CUDA, BATCHES)
        eq = cfg_mod.compare_candidate(w.model, w.optimizer, None, CUDA, CL, ref)
    assert eq.expected_deviation_floor == pytest.approx(FP32)


def test_a_torch_without_the_tf32_flag_keeps_the_float32_floor():
    with world() as w:
        del w.torch.backends.cudnn.allow_tf32
        ref = cfg_mod.capture_original(w.model, w.optimizer, None, CUDA, BATCHES)
        eq = cfg_mod.compare_candidate(w.model, w.optimizer, None, CUDA, CL, ref)
    assert eq.expected_deviation_floor == pytest.approx(FP32)


def test_the_users_tf32_setting_is_read_not_changed():
    with world(allow_tf32=True) as w:
        ref = cfg_mod.capture_original(w.model, w.optimizer, None, CUDA, BATCHES)
        cfg_mod.compare_candidate(w.model, w.optimizer, None, CUDA, CL, ref)
        assert w.torch.backends.cudnn.allow_tf32 is True
