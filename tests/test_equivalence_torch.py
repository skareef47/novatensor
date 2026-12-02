"""Tests for `check_equivalence` that need real tensors.

Skipped when torch is not installed, which is the normal state of the numpy-only
CI jobs. They run in the CPU-torch smoke job and on any developer machine with
torch. They need no GPU.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from novatensor.adapters.equivalence import check_equivalence  # noqa: E402


def _setup():
    torch.manual_seed(0)
    model = torch.nn.Linear(3, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    batches = [(torch.ones(2, 3), torch.zeros(2, 1)) for _ in range(3)]
    return model, optimizer, batches


def _good_step(model):
    def step(batch):
        model(batch[0]).pow(2).sum().backward()
    return step


def test_a_nan_reference_is_flagged_not_scored_as_zero_deviation():
    """`max(0.0, nan)` is 0.0, so a NaN reference used to read as 'identical'."""
    model, optimizer, batches = _setup()

    def poisoned_reference(batch):
        (model(batch[0]) * float("nan")).sum().backward()

    eq = check_equivalence(
        model, optimizer, batches,
        reference_step=poisoned_reference, candidate_step=_good_step(model),
    )

    assert eq.reference_non_finite
    assert not eq.produced_non_finite
    assert eq.batches_compared == 0


def test_identical_finite_steps_are_unaffected():
    model, optimizer, batches = _setup()
    step = _good_step(model)

    eq = check_equivalence(
        model, optimizer, batches, reference_step=step, candidate_step=step
    )

    assert not eq.reference_non_finite and not eq.produced_non_finite
    assert eq.batches_compared == 3
    assert eq.direction_deviation < 1e-6
    assert eq.norm_ratio == pytest.approx(1.0)


def test_a_nan_candidate_is_still_flagged_as_the_candidates_fault():
    model, optimizer, batches = _setup()

    def poisoned_candidate(batch):
        (model(batch[0]) * float("nan")).sum().backward()

    eq = check_equivalence(
        model, optimizer, batches,
        reference_step=_good_step(model), candidate_step=poisoned_candidate,
    )

    assert eq.produced_non_finite
    assert not eq.reference_non_finite


def test_weights_are_restored_after_the_check():
    model, optimizer, batches = _setup()
    before = [p.detach().clone() for p in model.parameters()]

    check_equivalence(
        model, optimizer, batches,
        reference_step=_good_step(model), candidate_step=_good_step(model),
    )

    for was, now in zip(before, model.parameters()):
        assert torch.equal(was, now.detach())


# --- B5: the reference is the untouched original, with real tensors ----------
#
# These need a real convolution so that channels_last and autocast mean something.
# CPU is enough: memory format and autocast both exist there, though cuDNN does
# not, so `cudnn.benchmark` is only checked for being restored, not for its effect.

from novatensor.adapters.equivalence import (  # noqa: E402
    capture_reference,
    compare_to_reference,
)


def _conv_setup():
    torch.manual_seed(0)
    model = torch.nn.Sequential(
        torch.nn.Conv2d(3, 4, 3), torch.nn.Flatten(), torch.nn.Linear(4 * 6 * 6, 2)
    )
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    batches = [(torch.randn(2, 3, 8, 8), torch.randn(2, 2)) for _ in range(3)]
    return model, optimizer, batches


def _backward(model, *, channels_last=False, dtype=None):
    def step(batch):
        x, y = batch
        if channels_last:
            x = x.contiguous(memory_format=torch.channels_last)
        if dtype is None:
            loss = ((model(x) - y) ** 2).mean()
        else:
            with torch.autocast("cpu", dtype=dtype):
                loss = ((model(x) - y) ** 2).mean()
        loss.backward()
    return step


def _is_channels_last(model):
    return model[0].weight.is_contiguous(memory_format=torch.channels_last)


def _to_channels_last(model):
    def configure():
        model.to(memory_format=torch.channels_last)
        torch.backends.cudnn.benchmark = True
    return configure


def test_the_original_is_restored_before_the_candidate_is_configured():
    model, optimizer, batches = _conv_setup()
    original_benchmark = torch.backends.cudnn.benchmark
    ref = capture_reference(model, optimizer, batches, _backward(model))
    seen = []

    def configure():
        seen.append((_is_channels_last(model), torch.backends.cudnn.benchmark))
        _to_channels_last(model)()

    try:
        compare_to_reference(
            model, optimizer, ref, _backward(model, channels_last=True),
            configure=configure,
        )
    finally:
        torch.backends.cudnn.benchmark = original_benchmark   # keep other tests clean

    assert seen == [(False, original_benchmark)] * 3


def test_channels_last_candidate_is_compared_with_the_original_layout():
    model, optimizer, batches = _conv_setup()
    ref = capture_reference(model, optimizer, batches, _backward(model))
    original_benchmark = torch.backends.cudnn.benchmark

    try:
        eq = compare_to_reference(
            model, optimizer, ref, _backward(model, channels_last=True),
            configure=_to_channels_last(model),
        )
    finally:
        torch.backends.cudnn.benchmark = original_benchmark

    assert not eq.produced_non_finite and not eq.reference_non_finite
    assert eq.batches_compared == 3
    assert eq.direction_deviation < 1e-4          # float32 reordering, nothing more


def test_bf16_candidate_is_measured_against_float32():
    model, optimizer, batches = _conv_setup()
    ref = capture_reference(model, optimizer, batches, _backward(model))

    eq = compare_to_reference(
        model, optimizer, ref, _backward(model, dtype=torch.bfloat16)
    )

    assert eq.batches_compared == 3
    assert 0.0 < eq.direction_deviation < 0.1


def test_everything_is_restored_after_comparisons_and_the_reference_does_not_drift():
    model, optimizer, batches = _conv_setup()
    before_weights = [p.detach().clone() for p in model.parameters()]
    before_rng = torch.get_rng_state()
    original_benchmark = torch.backends.cudnn.benchmark
    ref = capture_reference(model, optimizer, batches, _backward(model))

    def run(**kw):
        return compare_to_reference(model, optimizer, ref, _backward(model, **kw))

    try:
        first = run(dtype=torch.bfloat16)
        compare_to_reference(                      # another candidate in between
            model, optimizer, ref, _backward(model, channels_last=True),
            configure=_to_channels_last(model),
        )
        again = run(dtype=torch.bfloat16)
    finally:
        torch.backends.cudnn.benchmark = original_benchmark

    assert again.direction_deviation == first.direction_deviation
    assert not _is_channels_last(model)
    assert torch.backends.cudnn.benchmark == original_benchmark
    assert torch.equal(torch.get_rng_state(), before_rng)
    for was, now in zip(before_weights, model.parameters()):
        assert torch.equal(was, now.detach())


def test_a_failing_candidate_leaves_the_original_in_place():
    model, optimizer, batches = _conv_setup()
    before = [p.detach().clone() for p in model.parameters()]
    original_benchmark = torch.backends.cudnn.benchmark
    ref = capture_reference(model, optimizer, batches, _backward(model))

    def explode(batch):
        raise RuntimeError("unsupported operation")

    try:
        with pytest.raises(RuntimeError, match="unsupported operation"):
            compare_to_reference(
                model, optimizer, ref, explode, configure=_to_channels_last(model)
            )
    finally:
        torch.backends.cudnn.benchmark = original_benchmark

    assert not _is_channels_last(model)
    for was, now in zip(before, model.parameters()):
        assert torch.equal(was, now.detach())


# --- invalid references, and the user's cudnn.benchmark, with real torch ------
#
# Written against the real torch API but only ever run where torch is installed;
# the same behaviours are exercised against the numpy stand-in in
# test_equivalence_validity.py and test_global_settings.py. They need no GPU:
# `torch.backends.cudnn.benchmark` is a plain flag on CPU-only builds.

import copy  # noqa: E402

from novatensor.adapters import configs as cfg_mod  # noqa: E402
from novatensor.adapters.configs import TrainingConfig  # noqa: E402
from novatensor.adapters.timing import preserved  # noqa: E402
from novatensor.tune import TuneResult  # noqa: E402


@pytest.fixture
def benchmark_flag():
    """Hand each test the user's setting back afterwards, whatever it did."""
    saved = torch.backends.cudnn.benchmark
    yield
    torch.backends.cudnn.benchmark = saved


def _same(a, b):
    if isinstance(a, torch.Tensor):
        return isinstance(b, torch.Tensor) and torch.equal(a, b)
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    return a == b


def test_a_reference_with_no_gradients_compares_nothing():
    model, optimizer, batches = _conv_setup()

    ref = capture_reference(model, optimizer, batches, lambda batch: None)
    eq = compare_to_reference(model, optimizer, ref, _backward(model))

    assert ref.batches == ()
    assert eq.batches_compared == 0
    assert not eq.is_bitwise_identical


def test_a_reference_whose_norm_overflows_is_flagged(benchmark_flag):
    model, optimizer, batches = _conv_setup()

    def huge(batch):
        for p in model.parameters():
            p.grad = torch.full_like(p, 1e30)       # finite, but its square is not

    probe = torch.cat([torch.full_like(p, 1e30).reshape(-1) for p in model.parameters()])
    if torch.isfinite(probe.norm()):
        pytest.skip("this torch build does not overflow float32 norms")

    ref = capture_reference(model, optimizer, batches, huge)
    eq = compare_to_reference(model, optimizer, ref, _backward(model))

    assert ref.non_finite
    assert eq.reference_non_finite and eq.batches_compared == 0


@pytest.mark.parametrize("initial", [False, True], ids=["off", "on"])
def test_apply_globals_enables_benchmark_but_never_disables_it(initial, benchmark_flag):
    torch.backends.cudnn.benchmark = initial

    cfg_mod.apply_globals(TrainingConfig())
    assert torch.backends.cudnn.benchmark is initial

    cfg_mod.apply_globals(TrainingConfig(cudnn_benchmark=True))
    assert torch.backends.cudnn.benchmark is True


@pytest.mark.parametrize("initial", [False, True], ids=["off", "on"])
def test_preserved_restores_benchmark_even_when_the_trial_raises(initial, benchmark_flag):
    model, optimizer, _ = _conv_setup()
    torch.backends.cudnn.benchmark = initial

    with pytest.raises(RuntimeError, match="boom"):
        with preserved(model, optimizer):
            cfg_mod.apply_globals(TrainingConfig(cudnn_benchmark=True))
            raise RuntimeError("boom")

    assert torch.backends.cudnn.benchmark is initial


@pytest.mark.parametrize("initial", [False, True], ids=["off", "on"])
def test_compare_candidate_leaves_the_users_benchmark_setting_alone(initial, benchmark_flag):
    model, optimizer, batches = _conv_setup()
    torch.backends.cudnn.benchmark = initial
    loss_fn = torch.nn.MSELoss()
    device = torch.device("cpu")

    ref = cfg_mod.capture_original(model, optimizer, loss_fn, device, batches)
    for config in (TrainingConfig(), TrainingConfig(cudnn_benchmark=True)):
        with preserved(model, optimizer):
            cfg_mod.compare_candidate(model, optimizer, loss_fn, device, config, ref)
        assert torch.backends.cudnn.benchmark is initial


@pytest.mark.parametrize("initial", [False, True], ids=["off", "on"])
def test_prepare_never_disables_a_benchmark_flag_the_user_enabled(initial, benchmark_flag):
    torch.backends.cudnn.benchmark = initial
    model = torch.nn.Linear(2, 2)

    TuneResult(capabilities=None).prepare(model)                       # nothing accepted
    assert torch.backends.cudnn.benchmark is initial

    result = TuneResult(capabilities=None)
    result.config = TrainingConfig()                                   # winner: no flag
    result.prepare(model)
    assert torch.backends.cudnn.benchmark is initial

    result.config = TrainingConfig(cudnn_benchmark=True)               # winner: needs it
    result.prepare(model)
    assert torch.backends.cudnn.benchmark is True


@pytest.mark.parametrize("make_optimizer", [
    lambda params: torch.optim.SGD(params, lr=0.1, momentum=0.9),
    lambda params: torch.optim.Adam(params, lr=1e-3),
], ids=["sgd-momentum", "adam"])
def test_optimizer_state_is_restored_after_comparisons(make_optimizer):
    model, _, batches = _conv_setup()
    optimizer = make_optimizer(model.parameters())
    for x, y in batches:                              # give the optimizer real state
        optimizer.zero_grad()
        ((model(x) - y) ** 2).mean().backward()
        optimizer.step()
    before = copy.deepcopy(optimizer.state_dict())
    weights = [p.detach().clone() for p in model.parameters()]

    ref = capture_reference(model, optimizer, batches, _backward(model))
    compare_to_reference(model, optimizer, ref, _backward(model, dtype=torch.bfloat16))
    compare_to_reference(model, optimizer, ref, _backward(model, channels_last=True),
                         configure=lambda: model.to(memory_format=torch.channels_last))

    assert _same(before, optimizer.state_dict())
    for was, now in zip(weights, model.parameters()):
        assert torch.equal(was, now.detach())
    assert not _is_channels_last(model)


def test_comparison_order_does_not_change_either_verdict():
    model, optimizer, batches = _conv_setup()
    ref = capture_reference(model, optimizer, batches, _backward(model))

    def bf16():
        return compare_to_reference(model, optimizer, ref, _backward(model, dtype=torch.bfloat16))

    def cl():
        return compare_to_reference(
            model, optimizer, ref, _backward(model, channels_last=True),
            configure=lambda: model.to(memory_format=torch.channels_last))

    a_first, b_second = bf16(), cl()
    b_first, a_second = cl(), bf16()

    assert a_first.direction_deviation == a_second.direction_deviation
    assert b_first.direction_deviation == b_second.direction_deviation
