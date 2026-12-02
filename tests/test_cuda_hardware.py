"""The equivalence machinery against a real GPU.

Everything else in this suite runs on CPU or on a numpy stand-in. This module is
the one that exercises real cuDNN kernels, real autocast on CUDA, real CUDA RNG
and real CUDA out-of-memory errors. It skips itself when torch or a CUDA device is
absent, so it is inert on CI and on laptops without a GPU.

Set ``NT_HW_REPORT`` to a file path to have the numbers each test measures
(deviation, norm ratio, memory) appended to it as JSON lines; the
`scripts/validate_hardware.py` driver does this and summarises them.

Thresholds here are *physical* expectations, not tuned to pass: a candidate must
stay within the same direction-deviation limit `should_accept` would apply at
BALANCED. If a real kernel exceeds it, that is a finding to report, not a limit to
loosen.
"""

from __future__ import annotations

import copy
import gc
import importlib
import json
import os

import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("no CUDA device available", allow_module_level=True)

from novatensor.adapters import configs as cfg  # noqa: E402
from novatensor.adapters import equivalence as eq_mod  # noqa: E402
from novatensor.adapters.amp import BF16, FP16  # noqa: E402
from novatensor.adapters.configs import TrainingConfig  # noqa: E402
from novatensor.adapters.timing import preserved  # noqa: E402
from novatensor.policy import Risk, deviation_limit  # noqa: E402

tune_mod = importlib.import_module("novatensor.tune")

DEVICE = torch.device("cuda")
N_BATCHES = 4

CHANNELS_LAST = TrainingConfig(channels_last=True)
BENCHMARK = TrainingConfig(cudnn_benchmark=True)
BOTH = TrainingConfig(channels_last=True, cudnn_benchmark=True)
BF16_ONLY = TrainingConfig(amp=BF16)
FP16_ONLY = TrainingConfig(amp=FP16)
BF16_CL = TrainingConfig(amp=BF16, channels_last=True)
FP16_CL = TrainingConfig(amp=FP16, channels_last=True)
ALL = [CHANNELS_LAST, BENCHMARK, BOTH, BF16_ONLY, FP16_ONLY, BF16_CL, FP16_CL]
IDS = [c.name for c in ALL]


def _record(kind, **fields):
    path = os.environ.get("NT_HW_REPORT")
    if path:
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps({"kind": kind, **fields}) + "\n")


def _needs(config):
    if config.amp is BF16 and not torch.cuda.is_bf16_supported():
        pytest.skip("this GPU does not support bf16")


@pytest.fixture(autouse=True)
def _clean():
    """Each test starts from, and returns, the user's own global state."""
    saved = (torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic)
    gc.collect()
    torch.cuda.empty_cache()
    yield
    torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic = saved
    gc.collect()
    torch.cuda.empty_cache()


def _env(optimizer="adam", dropout=True):
    """A model with weights, BatchNorm buffers, optional dropout (RNG) and optimizer state.

    Dropout is on for the restoration tests, which need RNG state to matter. It is
    off for the equivalence thresholds: a dropout mask is drawn in storage order,
    so a layout change draws a different mask from the same seed and the two runs
    are different random functions -- a real effect, but not one a numerical
    threshold can speak to (see the diagnostic test below).
    """
    torch.manual_seed(0)
    model = torch.nn.Sequential(
        torch.nn.Conv2d(3, 16, 3, padding=1),
        torch.nn.BatchNorm2d(16),
        torch.nn.ReLU(),
        torch.nn.Dropout(0.1 if dropout else 0.0),
        torch.nn.Conv2d(16, 16, 3, padding=1),
        torch.nn.AdaptiveAvgPool2d(1),
        torch.nn.Flatten(),
        torch.nn.Linear(16, 4),
    ).to(DEVICE)
    params = model.parameters()
    opt = (
        torch.optim.Adam(params, lr=1e-3)
        if optimizer == "adam"
        else torch.optim.SGD(params, lr=0.05, momentum=0.9)
    )
    loss_fn = torch.nn.MSELoss()
    batches = [
        (torch.randn(32, 3, 32, 32, device=DEVICE), torch.randn(32, 4, device=DEVICE))
        for _ in range(N_BATCHES)
    ]
    for x, y in batches:                        # real optimizer state and BN statistics
        opt.zero_grad(set_to_none=True)
        loss_fn(model(x), y).backward()
        opt.step()
    return model, opt, loss_fn, batches


def _same(a, b):
    if isinstance(a, torch.Tensor):
        return isinstance(b, torch.Tensor) and a.shape == b.shape and torch.equal(a, b)
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    return a == b


def _fingerprint(model, opt):
    return {
        "state": {k: v.detach().clone() for k, v in model.state_dict().items()},
        "optimizer": copy.deepcopy(opt.state_dict()),
        "cpu_rng": torch.get_rng_state().clone(),
        "cuda_rng": [s.clone() for s in torch.cuda.get_rng_state_all()],
        "channels_last": model[0].weight.is_contiguous(memory_format=torch.channels_last),
        "benchmark": bool(torch.backends.cudnn.benchmark),
        "deterministic": bool(torch.backends.cudnn.deterministic),
    }


def _compare(model, opt, loss_fn, config, ref):
    with preserved(model, opt):
        return cfg.compare_candidate(model, opt, loss_fn, DEVICE, config, ref)


def _mib(n):
    return n / 2**20


# --- every candidate, against the untouched original -------------------------

@pytest.mark.parametrize("config", ALL, ids=IDS)
def test_candidate_matches_the_original_within_its_floor(config):
    _needs(config)
    model, opt, loss_fn, batches = _env(dropout=False)
    ref = cfg.capture_original(model, opt, loss_fn, DEVICE, batches)

    eq = _compare(model, opt, loss_fn, config, ref)

    tf32 = cfg._cudnn_runs_tf32(DEVICE)
    floor = config.floor_for(tf32_convolutions=tf32)
    limit = deviation_limit(Risk.BALANCED, floor)
    _record("equivalence", config=config.name, tf32_convolutions=tf32, floor=floor, deviation=eq.direction_deviation,
            norm_ratio=eq.norm_ratio, batches=eq.batches_compared, limit=limit,
            non_finite=eq.produced_non_finite,
            scaler_overflow_batches=eq.scaler_overflow_batches)
    assert not eq.reference_non_finite
    assert not eq.produced_non_finite
    assert eq.batches_compared == N_BATCHES
    assert eq.expected_deviation_floor == floor      # what tune() would judge it by
    assert eq.direction_deviation <= limit, (eq.direction_deviation, limit)
    assert abs(eq.norm_ratio - 1.0) < 0.05


def test_the_unchanged_configuration_is_numerically_identical_to_itself():
    """The control: same configuration, same ambient state. Any deviation here is
    GPU non-determinism, which is the noise floor everything else sits on."""
    model, opt, loss_fn, batches = _env()
    ref = cfg.capture_original(model, opt, loss_fn, DEVICE, batches)

    eq = _compare(model, opt, loss_fn, TrainingConfig(), ref)

    _record("control", deviation=eq.direction_deviation, norm_ratio=eq.norm_ratio)
    assert eq.batches_compared == N_BATCHES
    assert eq.direction_deviation < 1e-6
    assert eq.norm_ratio == pytest.approx(1.0, abs=1e-5)


def test_where_the_channels_last_deviation_comes_from_is_recorded():
    """Diagnostic, not a gate. `trial_all.py` measured fp32 channels_last at ~6e-4,
    thousands of times the fp32 round-off floor the package assumes for it. This
    records the deviation for models that differ in one ingredient at a time
    (BatchNorm, max-pool, dropout) and with cuDNN's TF32 switch on and off, so the
    cause is measured rather than assumed. Measured on an RTX 3050 Laptop: conv and
    conv+BatchNorm stay at ~1e-7..3e-6, so neither TF32 nor BatchNorm explains it."""
    def build(width, bn, dropout, pool=False):
        layers, cin = [], 3
        for cout in width:
            layers.append(torch.nn.Conv2d(cin, cout, 3, padding=1, bias=not bn))
            if bn:
                layers.append(torch.nn.BatchNorm2d(cout))
            layers.append(torch.nn.ReLU())
            if pool:
                layers.append(torch.nn.MaxPool2d(2))
            cin = cout
        if dropout:
            layers.append(torch.nn.Dropout(0.1))
        layers += [torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten(), torch.nn.Linear(cin, 4)]
        return torch.nn.Sequential(*layers).to(DEVICE)

    w = (64, 128, 256)
    cases = [
        # label, widths, batchnorm, dropout, tf32, max-pool
        ("conv", w, False, False, True, False),
        ("conv, tf32 off", w, False, False, False, False),
        ("conv+bn", w, True, False, True, False),
        ("conv+bn, tf32 off", w, True, False, False, False),
        ("conv+bn+maxpool", w, True, False, True, True),
        ("conv+bn+maxpool, tf32 off", w, True, False, False, True),
        ("conv+dropout", w, False, True, True, False),
        ("conv+bn+dropout", w, True, True, True, False),
    ]
    saved = torch.backends.cudnn.allow_tf32
    rows = {}
    try:
        for label, width, bn, dropout, tf32, pool in cases:
            torch.backends.cudnn.allow_tf32 = tf32
            torch.manual_seed(0)
            model = build(width, bn, dropout, pool)
            opt = torch.optim.SGD(model.parameters(), lr=0.01)
            loss_fn = torch.nn.MSELoss()
            batches = [(torch.randn(32, 3, 32, 32, device=DEVICE),
                        torch.randn(32, 4, device=DEVICE)) for _ in range(N_BATCHES)]
            ref = cfg.capture_original(model, opt, loss_fn, DEVICE, batches)
            eq = _compare(model, opt, loss_fn, CHANNELS_LAST, ref)
            assert eq.batches_compared == N_BATCHES, label
            rows[label] = {"deviation": eq.direction_deviation, "norm_ratio": eq.norm_ratio}
            del model, opt, ref
            gc.collect()
            torch.cuda.empty_cache()
    finally:
        torch.backends.cudnn.allow_tf32 = saved
    _record("channels_last_sources", rows=rows)


# --- restoration --------------------------------------------------------------

@pytest.mark.parametrize("optimizer", ["adam", "sgd"])
@pytest.mark.parametrize("config", ALL, ids=IDS)
def test_weights_buffers_optimizer_rng_layout_and_flags_are_restored(config, optimizer):
    _needs(config)
    model, opt, loss_fn, batches = _env(optimizer)
    before = _fingerprint(model, opt)
    ref = cfg.capture_original(model, opt, loss_fn, DEVICE, batches)
    assert _same(before, _fingerprint(model, opt)), "capture_original altered state"

    _compare(model, opt, loss_fn, config, ref)

    after = _fingerprint(model, opt)
    for key in before:
        assert _same(before[key], after[key]), f"{key} was left changed by {config.name}"


@pytest.mark.parametrize("ambient", [False, True], ids=["benchmark-off", "benchmark-on"])
def test_the_users_cudnn_benchmark_setting_is_preserved(ambient):
    model, opt, loss_fn, batches = _env()
    torch.backends.cudnn.benchmark = ambient
    ref = cfg.capture_original(model, opt, loss_fn, DEVICE, batches)
    assert torch.backends.cudnn.benchmark is ambient

    for config in (TrainingConfig(), BENCHMARK, CHANNELS_LAST, BOTH):
        _compare(model, opt, loss_fn, config, ref)
        assert torch.backends.cudnn.benchmark is ambient, config.name

    # a candidate never turns the user's own setting off while it is evaluated
    seen = []
    with preserved(model, opt):
        cfg.apply_globals(TrainingConfig())
        seen.append(torch.backends.cudnn.benchmark)
    assert seen == [ambient]


# --- order independence --------------------------------------------------------

def test_verdicts_and_the_reference_do_not_depend_on_evaluation_order():
    """Forward, reverse, forward again, all against ONE reference -- which is how
    tune() uses it. The second forward pass measures how much a repeat of the very
    same evaluation moves (GPU kernels with atomics are not bit-reproducible), and
    the forward/reverse difference must stay within a few multiples of that, with a
    strict floor, so genuine order dependence cannot hide behind a loose bound."""
    model, opt, loss_fn, batches = _env()
    ref = cfg.capture_original(model, opt, loss_fn, DEVICE, batches)
    configs = [c for c in ALL if not (c.amp is BF16 and not torch.cuda.is_bf16_supported())]

    def sweep(order):
        out = {}
        for config in order:
            eq = _compare(model, opt, loss_fn, config, ref)
            out[config.name] = (eq.direction_deviation, eq.norm_ratio)
        return out

    forward, reverse, repeat = sweep(configs), sweep(list(reversed(configs))), sweep(configs)

    noise = [max(abs(forward[n][i] - repeat[n][i]) for n in forward) for i in (0, 1)]
    tol = (max(3 * noise[0], 1e-6), max(3 * noise[1], 1e-5))
    worst = [max(abs(forward[n][i] - reverse[n][i]) for n in forward) for i in (0, 1)]
    _record("order", repeat_noise=noise, forward_vs_reverse=worst, tolerance=tol,
            forward=forward, reverse=reverse, repeat=repeat)
    for name in forward:
        assert abs(forward[name][0] - reverse[name][0]) <= tol[0], (name, forward[name], reverse[name], tol)
        assert abs(forward[name][1] - reverse[name][1]) <= tol[1], (name, forward[name], reverse[name], tol)

    again = cfg.capture_original(model, opt, loss_fn, DEVICE, batches)
    for a, b in zip(ref.named_grads, again.named_grads):
        for key in a:
            assert torch.allclose(a[key], b[key], rtol=1e-4, atol=1e-6), key


# --- failures --------------------------------------------------------------------

def test_a_candidate_that_raises_leaves_the_original_in_place_and_others_unaffected():
    model, opt, loss_fn, batches = _env()
    ref = cfg.capture_original(model, opt, loss_fn, DEVICE, batches)
    before = _fingerprint(model, opt)
    good_before = _compare(model, opt, loss_fn, CHANNELS_LAST, ref)

    def explode(batch):
        raise RuntimeError("unsupported operation")

    with preserved(model, opt), pytest.raises(RuntimeError, match="unsupported operation"):
        eq_mod.compare_to_reference(
            model, opt, ref, explode,
            configure=lambda: (cfg.apply_globals(BOTH), model.to(memory_format=torch.channels_last)),
        )

    after = _fingerprint(model, opt)
    for key in before:
        assert _same(before[key], after[key]), key
    good_after = _compare(model, opt, loss_fn, CHANNELS_LAST, ref)
    assert good_after.direction_deviation == pytest.approx(
        good_before.direction_deviation, abs=1e-6)


def _fail_with(exc_factory):
    """Run a candidate whose step raises, inside the same guards tune() uses."""
    model, opt, loss_fn, batches = _env()
    ref = cfg.capture_original(model, opt, loss_fn, DEVICE, batches)
    before = _fingerprint(model, opt)
    gc.collect()
    torch.cuda.empty_cache()
    held = torch.cuda.memory_allocated()

    def step(batch):
        raise exc_factory()

    caught = None
    try:
        with preserved(model, opt):
            eq_mod.compare_to_reference(
                model, opt, ref, step, configure=lambda: cfg.apply_globals(BOTH))
    except Exception as exc:  # noqa: BLE001 - the error type is what is under test
        caught = exc
    assert caught is not None
    is_oom = tune_mod._is_out_of_memory(caught)
    del caught
    gc.collect()
    torch.cuda.empty_cache()
    after = _fingerprint(model, opt)
    for key in before:
        assert _same(before[key], after[key]), key
    assert torch.cuda.memory_allocated() <= held + 2**20          # nothing leaked
    assert _compare(model, opt, loss_fn, TrainingConfig(), ref).batches_compared == N_BATCHES
    return is_oom


def test_a_real_cuda_out_of_memory_is_recovered_from():
    """Allocate twice the card's memory. On Windows drivers with system-memory
    fallback enabled that allocation *succeeds* (it spills into shared memory), in
    which case a real OOM cannot be provoked here and the test says so by skipping
    rather than passing."""
    total = torch.cuda.get_device_properties(0).total_memory
    try:
        probe = torch.empty(total * 2, dtype=torch.uint8, device=DEVICE)
    except torch.cuda.OutOfMemoryError:
        pass
    else:
        del probe
        gc.collect()
        torch.cuda.empty_cache()
        _record("oom", real_oom_provoked=False, reason="allocation beyond VRAM succeeded")
        pytest.skip("driver system-memory fallback: an allocation of 2x VRAM succeeded, "
                    "so a real CUDA OOM cannot be provoked on this machine")

    def real_oom():
        try:
            torch.empty(total * 2, dtype=torch.uint8, device=DEVICE)
        except torch.cuda.OutOfMemoryError as exc:
            return exc
        return RuntimeError("expected an out-of-memory error")

    assert _fail_with(real_oom), "tune() would not recognise this as an out-of-memory error"
    _record("oom", real_oom_provoked=True, recovered=True)


def test_an_out_of_memory_error_is_classified_and_recovered_from():
    """The recovery path with a CUDA OutOfMemoryError raised by the candidate. It
    exercises state restoration and tune()'s classification of the error type; it
    does not exercise the allocator, which is what the test above is for."""
    assert _fail_with(lambda: torch.cuda.OutOfMemoryError("CUDA out of memory (simulated)"))
    _record("oom_simulated", recovered=True)


# --- memory ----------------------------------------------------------------------

def _tensor_bytes(obj):
    if isinstance(obj, torch.Tensor):
        return obj.numel() * obj.element_size() if obj.is_cuda else 0
    if isinstance(obj, dict):
        return sum(_tensor_bytes(v) for v in obj.values())
    if isinstance(obj, (list, tuple)):
        return sum(_tensor_bytes(v) for v in obj)
    return 0


@pytest.mark.parametrize("optimizer", ["adam", "sgd"])
def test_reference_snapshot_memory_overhead(optimizer):
    """In steady state the overhead is the snapshot of weights, buffers and optimizer state --
    nothing proportional to the number of batches (those gradients live on the
    host) -- and it is released with the reference. Uses a model large enough
    (~34 MB of weights) for the snapshot to dwarf allocator rounding, and clears
    gradients first so that freeing them is not mistaken for the snapshot."""
    torch.manual_seed(0)
    model = torch.nn.Sequential(
        torch.nn.Linear(2048, 2048), torch.nn.ReLU(),
        torch.nn.Linear(2048, 2048), torch.nn.ReLU(),
        torch.nn.Linear(2048, 16),
    ).to(DEVICE)
    opt = (torch.optim.Adam(model.parameters(), lr=1e-3) if optimizer == "adam"
           else torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9))
    loss_fn = torch.nn.MSELoss()
    batches = [(torch.randn(64, 2048, device=DEVICE), torch.randn(64, 16, device=DEVICE))
               for _ in range(N_BATCHES)]
    for x, y in batches:                                  # real optimizer state
        opt.zero_grad(set_to_none=True)
        loss_fn(model(x), y).backward()
        opt.step()
    opt.zero_grad(set_to_none=True)

    expected = _tensor_bytes(model.state_dict()) + _tensor_bytes(opt.state_dict())
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    base = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()

    ref = cfg.capture_original(model, opt, loss_fn, DEVICE, batches)
    torch.cuda.synchronize()
    held = torch.cuda.memory_allocated() - base
    capture_peak = torch.cuda.max_memory_allocated() - base

    torch.cuda.reset_peak_memory_stats()
    config = BF16_ONLY if torch.cuda.is_bf16_supported() else BENCHMARK
    _compare(model, opt, loss_fn, config, ref)
    compare_peak = torch.cuda.max_memory_allocated() - base
    torch.cuda.synchronize()
    after_compare = torch.cuda.memory_allocated() - base

    host_bytes = sum(
        t.numel() * t.element_size() for named in ref.named_grads for t in named.values()
    )
    assert all(not t.is_cuda for named in ref.named_grads for t in named.values())

    del ref
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    released = torch.cuda.memory_allocated() - base

    _record("snapshot_memory", optimizer=optimizer, expected_mib=_mib(expected),
            held_mib=_mib(held), capture_peak_mib=_mib(capture_peak),
            compare_peak_mib=_mib(compare_peak), held_after_compare_mib=_mib(after_compare),
            host_reference_mib=_mib(host_bytes), released_mib=_mib(released),
            weights_mib=_mib(_tensor_bytes(model.state_dict())),
            device=torch.cuda.get_device_name(0))
    # Right after capture the net is *below* `expected`: restoring the snapshot
    # hands the optimizer the snapshot's own tensors (Optimizer.load_state_dict
    # does not copy same-device, same-dtype state), which frees the originals. Once
    # a candidate has been compared the optimizer holds a fresh set again and the
    # steady-state overhead is the full weights + buffers + optimizer state.
    assert held <= expected + 2**21, (held, expected)
    assert 0.98 * expected <= after_compare <= 1.02 * expected + 2**20, (after_compare, expected)
    assert released <= 2**21, released


# --- the real tune() --------------------------------------------------------------

@pytest.mark.parametrize("ambient", [False, True], ids=["benchmark-off", "benchmark-on"])
def test_tune_end_to_end_restores_everything_and_reports_a_decision_for_each_candidate(ambient):
    model, opt, loss_fn, batches = _env()
    torch.backends.cudnn.benchmark = ambient
    before = _fingerprint(model, opt)

    result = tune_mod.tune(
        model, opt, loss_fn, batches, tune_loader=False, verbose=False,
        warmup_steps=5, measure_steps=10, timing_warmup=3, equivalence_batches=N_BATCHES,
        n_batches=N_BATCHES,
    )

    after = _fingerprint(model, opt)
    for key in before:
        assert _same(before[key], after[key]), key
    assert result.trials, "tune() evaluated no candidates on a CUDA machine"
    for t in result.trials:
        assert t.decision.reason
        if t.equivalence is not None:
            assert t.equivalence.batches_compared > 0 or not t.accepted
    if ambient:
        assert not any("cudnn.benchmark" in t.name for t in result.trials)
    _record("tune", ambient_benchmark=ambient,
            trials=[{"name": t.name, "accepted": t.accepted, "reason": t.decision.reason,
                     "deviation": getattr(t.equivalence, "direction_deviation", None),
                     "norm_ratio": getattr(t.equivalence, "norm_ratio", None)}
                    for t in result.trials])
