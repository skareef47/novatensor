"""Tests for the optimization lattice and channels_last applicability.

Runs without torch by using stand-in objects, which is possible because the
combination logic is plain data. Only the step builder touches torch.
"""

from __future__ import annotations

import pytest

from novatensor.adapters import layout
from novatensor.adapters.amp import BF16, FP16
from novatensor.adapters.configs import TrainingConfig, enumerate_configs
from novatensor.capabilities import Capabilities


def caps(cuda=True, bf16=True, fp16=True):
    return Capabilities(
        torch_version="2.4.1+cu124",
        device_type="cuda" if cuda else "cpu",
        device_name="RTX 3050" if cuda else "cpu",
        compute_capability=(8, 6) if cuda else None,
        total_vram_bytes=4 * 1024**3 if cuda else 0,
        cpu_count=16, os_name="Windows",
        supports_fp16=fp16 and cuda, supports_bf16=bf16 and cuda,
        supports_tf32=cuda, cudnn_available=cuda, compile_available=False,
    )


class FakeParam:
    def __init__(self, ndim):
        self._ndim = ndim

    def dim(self):
        return self._ndim


class FakeModel:
    def __init__(self, dims):
        self._params = [FakeParam(d) for d in dims]

    def parameters(self):
        return iter(self._params)


CONV_MODEL = FakeModel([4, 1, 4, 1, 2])   # conv weights, biases, a linear layer
MLP_MODEL = FakeModel([2, 1, 2, 1])       # no 4D parameters at all


# --- naming and floors ----------------------------------------------------

def test_config_names_read_naturally():
    assert TrainingConfig().name == "fp32 baseline"
    assert TrainingConfig(channels_last=True).name == "channels_last"
    assert TrainingConfig(amp=BF16).name == "bf16 autocast"
    assert TrainingConfig(amp=BF16, channels_last=True).name == (
        "bf16 autocast + channels_last"
    )


def test_baseline_is_identifiable():
    assert TrainingConfig().is_baseline
    assert not TrainingConfig(channels_last=True).is_baseline


def test_the_coarsest_component_sets_the_deviation_floor():
    """A combination is judged by whichever part is least precise."""
    cl = TrainingConfig(channels_last=True).deviation_floor
    bf = TrainingConfig(amp=BF16).deviation_floor
    both = TrainingConfig(amp=BF16, channels_last=True).deviation_floor

    assert cl == pytest.approx(2.0**-23)       # float32 round-off only
    assert bf == pytest.approx(2.0**-8)        # bf16 mantissa
    assert both == bf                          # bf16 swamps the reorder noise
    assert cl < bf


def test_channels_last_alone_has_a_float32_floor():
    """It reorders reductions rather than reducing precision.

    This is what makes it the first candidate that could plausibly pass at
    conservative risk -- every mixed-precision config is disqualified there by
    construction.
    """
    assert TrainingConfig(channels_last=True).deviation_floor < 1e-6


def test_loss_scale_comes_from_the_precision_component():
    assert TrainingConfig(channels_last=True).equiv_scale == 1.0
    assert TrainingConfig(amp=BF16).equiv_scale == 1.0
    assert TrainingConfig(amp=FP16, channels_last=True).equiv_scale == 1024.0


# --- applicability --------------------------------------------------------

def test_models_without_4d_parameters_are_skipped():
    support = layout.inspect_model(MLP_MODEL)
    assert not support.applicable
    assert "no 4D parameters" in support.reason
    assert support.conv_layers == 0


def test_conv_models_are_detected_by_parameter_shape_not_module_type():
    """Custom layers holding 4D weights must be detected too.

    Checking for nn.Conv2d would silently skip anyone whose architecture is not
    built from the standard modules, which is exactly the user this package
    claims to support.
    """
    support = layout.inspect_model(CONV_MODEL)
    assert support.applicable
    assert support.conv_layers == 2


# --- enumeration ----------------------------------------------------------

def test_each_component_is_offered_alone_and_combined():
    """So the report can say which half of a winning combination did the work.

    Measured on an RTX 3050: channels_last alone was 0.262x and bf16 alone was
    1.596x, but together 1.894x -- the best configuration found. The product of
    the two measured alone predicts 0.42x, so composing instead of enumerating
    would have thrown away the winner.
    """
    names = [c.name for c in enumerate_configs(
        caps(), CONV_MODEL, include_cudnn_benchmark=False)]
    assert "channels_last" in names
    assert "bf16 autocast" in names
    assert "bf16 autocast + channels_last" in names
    assert "fp16 autocast + GradScaler + channels_last" in names
    assert len(names) == 5  # cl, bf16, bf16+cl, fp16, fp16+cl


def test_no_channels_last_configs_for_a_model_without_conv():
    names = [c.name for c in enumerate_configs(caps(), MLP_MODEL)]
    assert all("channels_last" not in n for n in names)
    # bf16, fp16, cudnn.benchmark, bf16+bench, fp16+bench
    assert len(names) == 5
    bare = [c.name for c in enumerate_configs(
        caps(), MLP_MODEL, include_cudnn_benchmark=False)]
    assert len(bare) == 2


def test_cpu_machines_get_nothing():
    assert enumerate_configs(caps(cuda=False), CONV_MODEL) == []


def test_hardware_without_bf16_support_omits_it():
    names = [c.name for c in enumerate_configs(caps(bf16=False), CONV_MODEL)]
    assert all("bf16" not in n for n in names)
    assert "fp16 autocast + GradScaler" in names


def test_baseline_is_not_enumerated_as_a_candidate():
    """The baseline is what candidates are measured against, not one of them."""
    for c in enumerate_configs(caps(), CONV_MODEL):
        assert not c.is_baseline


# --- cudnn.benchmark axis -------------------------------------------------

def test_cudnn_benchmark_appears_in_the_name():
    from novatensor.adapters.configs import TrainingConfig as TC
    assert TC(cudnn_benchmark=True).name == "cudnn.benchmark"
    assert TC(amp=BF16, channels_last=True, cudnn_benchmark=True).name == (
        "bf16 autocast + channels_last + cudnn.benchmark"
    )


def test_cudnn_benchmark_has_a_float32_floor_not_zero():
    """Autotuning can select an algorithm that accumulates in another order.

    Same class of change as a layout switch: no loss of precision, but not
    bit-identical either, so the floor is float32 round-off rather than zero.
    """
    from novatensor.adapters.configs import TrainingConfig as TC
    f = TC(cudnn_benchmark=True).deviation_floor
    assert f == pytest.approx(2.0**-23)
    assert f > 0.0


def test_benchmark_only_config_is_not_the_baseline():
    from novatensor.adapters.configs import TrainingConfig as TC
    assert not TC(cudnn_benchmark=True).is_baseline


def test_lattice_covers_every_combination():
    configs = enumerate_configs(caps(), CONV_MODEL)
    names = {c.name for c in configs}
    # 3 precision choices (none/bf16/fp16) x 2 layouts x 2 benchmark, minus the
    # all-off baseline, which is the reference rather than a candidate
    assert len(configs) == 11
    assert "channels_last" in names
    assert "cudnn.benchmark" in names
    assert "channels_last + cudnn.benchmark" in names
    assert "bf16 autocast + channels_last + cudnn.benchmark" in names
    assert all(not c.is_baseline for c in configs)


def test_benchmark_axis_can_be_disabled():
    few = enumerate_configs(CONV_MODEL and caps(), CONV_MODEL,
                            include_cudnn_benchmark=False)
    assert len(few) == 5
    assert all(not c.cudnn_benchmark for c in few)


def test_no_benchmark_axis_without_cudnn():
    c = Capabilities(
        torch_version="2.4.1", device_type="cuda", device_name="x",
        compute_capability=(8, 6), total_vram_bytes=4 * 1024**3, cpu_count=8,
        os_name="Linux", supports_fp16=True, supports_bf16=True,
        supports_tf32=True, cudnn_available=False, compile_available=False,
    )
    assert all(not cf.cudnn_benchmark for cf in enumerate_configs(c, CONV_MODEL))
