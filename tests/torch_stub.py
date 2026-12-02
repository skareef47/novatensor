"""A numpy-backed stand-in for the slice of torch the equivalence paths touch.

Shared by `test_equivalence_reference.py` and `test_trial_scripts.py`. It is a
plain module rather than part of a test file so that both can import it by name;
`conftest.py` puts this directory on `sys.path`, which works in every pytest
import mode.

It runs the REAL `tune()`, `timing.preserved` / `TrainingSnapshot` and gradient
comparison. What makes it worth having is that its training step reads *ambient*
state the way real PyTorch does -- the model's memory format,
`torch.backends.cudnn.benchmark`, the RNG and a BatchNorm-style running buffer --
and perturbs its gradient accordingly, so a reference computed under the wrong
ambient state produces visibly wrong numbers.

What it cannot show: that real cuDNN, real autocast or a GPU behave this way. The
numbers are a model of torch's behaviour, not torch's.
"""

from __future__ import annotations

import contextlib
import importlib
import sys
import types
from types import SimpleNamespace
from unittest import mock

import numpy as np

from novatensor.adapters import configs as cfg_mod
from novatensor.adapters import dataflow as dataflow_mod
from novatensor.adapters import timing as timing_mod
from novatensor.adapters.amp import BF16, FP16
from novatensor.adapters.configs import TrainingConfig
from novatensor.adapters.timing import ProbeResult
from novatensor.capabilities import Capabilities

tune_mod = importlib.import_module("novatensor.tune")


# --- a numpy-backed stand-in for the slice of torch these paths touch ---------

def _quiet(fn, *args):
    """numpy, but overflowing to inf/nan silently -- torch does not warn either."""
    with np.errstate(all="ignore"):
        return fn(*args)


class T:
    """Just enough of a tensor for gradient comparison."""

    def __init__(self, a):
        self.a = np.asarray(a, dtype=np.float64)

    shape = property(lambda self: self.a.shape)
    device = None                       # one device; `.to(device)` is a no-op
    detach = float = to = cpu = lambda self, *a, **k: self
    clone = lambda self: T(self.a.copy())                      # noqa: E731
    reshape = lambda self, *s: T(self.a.reshape(*s))           # noqa: E731
    abs = lambda self: T(np.abs(self.a))                       # noqa: E731
    max = lambda self: T(self.a.max())                         # noqa: E731
    norm = lambda self: T(_quiet(np.linalg.norm, self.a))      # noqa: E731
    clamp = lambda self, min=None: T(np.maximum(self.a, min))  # noqa: E731
    item = lambda self: float(self.a)                          # noqa: E731
    all = lambda self: T(bool(np.all(self.a)))                 # noqa: E731
    __bool__ = lambda self: bool(self.a)                       # noqa: E731

    @staticmethod
    def _v(o):
        return o.a if isinstance(o, T) else o

    __truediv__ = lambda self, o: T(_quiet(np.divide, self.a, T._v(o)))  # noqa: E731
    __mul__ = lambda self, o: T(_quiet(np.multiply, self.a, T._v(o)))    # noqa: E731
    __sub__ = lambda self, o: T(self.a - T._v(o))              # noqa: E731
    __rsub__ = lambda self, o: T(T._v(o) - self.a)             # noqa: E731
    __eq__ = lambda self, o: bool(np.all(self.a == T._v(o)))   # noqa: E731
    __hash__ = None


class P:
    """A parameter. `fmt` is its memory format; only 4D ones are convertible."""

    def __init__(self, data, ndim):
        self.data, self._ndim, self.grad = T(data), ndim, None
        self.fmt = "contiguous_format"
        self.device = SimpleNamespace(type="cpu")

    dim = lambda self: self._ndim                                       # noqa: E731
    detach = lambda self: self.data                                     # noqa: E731
    is_contiguous = lambda self, memory_format: self.fmt == memory_format  # noqa: E731


class FakeModel:
    def __init__(self):
        self.w = P(np.arange(1.0, 9.0).reshape(2, 1, 2, 2) / 10, ndim=4)  # "conv"
        self.v = P(np.linspace(0.2, 1.1, 6).reshape(2, 3), ndim=2)        # "linear"
        self.running = T([0.0])                                           # "BatchNorm"

    def parameters(self):
        return iter([self.w, self.v])

    def named_parameters(self):
        return iter([("w", self.w), ("v", self.v)])

    def state_dict(self):
        return {"w": self.w.data, "v": self.v.data, "running": self.running}

    def load_state_dict(self, sd):
        for name, t in sd.items():
            live = self.state_dict()[name]
            live.a[...] = t.a            # in place: strides/format are kept

    def to(self, memory_format):
        for p in (self.w, self.v):
            if p.dim() == 4:
                p.fmt = memory_format


class FakeOptimizer:
    def __init__(self, model):
        self.model, self.steps = model, 0

    def zero_grad(self, set_to_none=True):
        self.model.w.grad = self.model.v.grad = None

    def step(self):
        for p in (self.model.w, self.model.v):
            p.data.a -= 0.01 * p.grad.a
        self.steps += 1

    state_dict = lambda self: {"steps": self.steps}                  # noqa: E731
    load_state_dict = lambda self, sd: setattr(self, "steps", sd["steps"])  # noqa: E731


def make_fake_torch():
    t = types.ModuleType("torch")
    t.channels_last, t.contiguous_format = "channels_last", "contiguous_format"
    t.bfloat16, t.float16 = "bfloat16", "float16"
    t.cat = lambda ts: T(np.concatenate([x.a for x in ts]))
    t.isfinite = lambda x: T(np.isfinite(x.a))
    t.dot = lambda a, b: T(_quiet(np.dot, a.a, b.a))
    t.backends = SimpleNamespace(
        cudnn=SimpleNamespace(benchmark=False, deterministic=False)
    )
    t.cuda = SimpleNamespace(is_available=lambda: False)
    t.amp = SimpleNamespace(GradScaler=lambda device_type: object())  # fp16's scaler
    t._rng = [0]
    t.get_rng_state = lambda: t._rng[0]
    t.set_rng_state = lambda s: t._rng.__setitem__(0, s)
    return t


# How far each ambient condition rotates the gradient, standing in for the real
# effect of a different cuDNN algorithm / memory layout / reduced precision.
LAYOUT_ROTATION = 1e-3
BENCHMARK_ROTATION = 5e-4


class World:
    """One fake process: torch, a model, an optimizer, and a log of every step."""

    def __init__(self, hook=None, benchmark=False):
        self.torch = make_fake_torch()
        self.torch.backends.cudnn.benchmark = benchmark
        self.model = FakeModel()
        self.optimizer = FakeOptimizer(self.model)
        self.events, self.hook = [], hook

    def ambient(self):
        """Everything a trial is not allowed to leave changed."""
        m, t = self.model, self.torch
        return {
            "w": m.w.data.a.copy(), "v": m.v.data.a.copy(),
            "running": m.running.a.copy(), "steps": self.optimizer.steps,
            "rng": t._rng[0], "fmt": m.w.fmt,
            "benchmark": t.backends.cudnn.benchmark,
            "deterministic": t.backends.cudnn.deterministic,
        }

    def make_step(self, model, optimizer, loss_fn, device, config, *,
                  scaler=None, backward_only=False, manual_scale=1.0):
        world = self

        def step(batch):
            x, _ = batch
            mode = world.hook(config, backward_only) if world.hook else None
            optimizer.zero_grad(set_to_none=True)
            model.running.a += 1.0                      # BatchNorm-style side effect
            world.torch._rng[0] += 1
            noise = float(np.sin(world.torch._rng[0]))  # dropout-style RNG use

            rotation = 0.0
            if model.w.fmt == "channels_last":
                rotation += LAYOUT_ROTATION
            if world.torch.backends.cudnn.benchmark:
                rotation += BENCHMARK_ROTATION
            if config.amp is not None:
                rotation += config.amp.deviation_floor

            for i, p in enumerate((model.w, model.v)):
                base = (p.data.a * 0.5 + model.running.a[0] * 0.01
                        + noise * 0.1 + x)
                tilt = np.cos(np.arange(base.size).reshape(base.shape) * 1.7 + i)
                g = base + rotation * np.abs(base).mean() * tilt
                if mode == "nan":
                    g = np.full_like(g, np.nan)
                elif mode == "huge":        # finite, but its norm overflows
                    g = np.full_like(g, 1e200)
                elif mode == "zero":
                    g = np.zeros_like(g)
                p.grad = None if mode == "none" else T(g * manual_scale)
            world.events.append({
                "config": config.name, "plain": config.is_baseline,
                "backward_only": backward_only, "x": x,
                "layout": model.w.fmt,
                "benchmark": world.torch.backends.cudnn.benchmark,
                "grad": None if mode == "none" else np.concatenate(
                    [model.w.grad.a.ravel(), model.v.grad.a.ravel()]) / manual_scale,
            })
            if not backward_only and mode != "none":
                optimizer.step()

        return step


class FakeLoader:
    dataset = object()
    batch_size = 8
    sampler = object()
    num_workers = 0
    pin_memory = False
    persistent_workers = False
    prefetch_factor = None


CPU = Capabilities(
    torch_version="2.4.1", device_type="cpu", device_name="cpu",
    compute_capability=None, total_vram_bytes=0, cpu_count=16, os_name="Linux",
    supports_fp16=False, supports_bf16=False, supports_tf32=False,
    cudnn_available=False, compile_available=False,
)
BASE_S, FAST_S = 0.030, 0.018


def _timings(median, n=12):
    return [median * (1.0 + 0.001 * (i % 3)) for i in range(n)]


def run_tune(configs, hook=None, *, ambient_benchmark=False, world=None,
             time_hook=None, **tune_kwargs):
    """The real tune(), real state handling, stand-in torch.

    ``ambient_benchmark`` is the user's own ``cudnn.benchmark`` setting when
    ``tune()`` is called -- the thing a tuner must neither assume nor leave changed.
    Pass ``world`` to keep a handle on the process when ``tune()`` raises.
    ``time_hook(world, config)`` runs inside each candidate's timing block, where
    the candidate's global settings are in force; it may raise.

    The world also records ``timed`` -- ``(config name, cudnn.benchmark)`` for every
    timing run -- and ``enumerate_calls``, the keyword arguments tune() gave
    ``enumerate_configs``.
    """
    world = world or World(hook, benchmark=ambient_benchmark)
    world.timed, world.enumerate_calls = [], []

    def timed(m, o, l, d, dev, config, **kw):
        world.timed.append((config.name, world.torch.backends.cudnn.benchmark))
        if time_hook is not None:
            time_hook(world, config)
        return _timings(BASE_S if config.is_baseline else FAST_S)

    def enumerate_(caps, model, **kw):
        world.enumerate_calls.append(kw)
        return list(configs)

    with contextlib.ExitStack() as stack:
        stack.enter_context(mock.patch.dict(sys.modules, {"torch": world.torch}))
        patch = lambda target, name, **kw: stack.enter_context(  # noqa: E731
            mock.patch.object(target, name, **kw)
        )
        patch(tune_mod, "probe", return_value=CPU)
        patch(tune_mod, "_time_through_loader", side_effect=timed)
        patch(timing_mod, "fixed_batches",
              return_value=[(1.0, 0), (2.0, 0), (3.0, 0)])
        patch(timing_mod, "probe_blocks", side_effect=lambda *a, **k: ProbeResult(
            label="x", timings_s=tuple(_timings(
                BASE_S if k.get("label") == "compute" else FAST_S)),
            peak_vram_bytes=0, steps_completed=12))
        patch(cfg_mod, "make_step", side_effect=world.make_step)
        patch(cfg_mod, "enumerate_configs", side_effect=enumerate_)
        patch(dataflow_mod, "time_fetches", return_value=[0.002] * 20)
        patch(dataflow_mod, "rebuild", side_effect=lambda loader, spec: loader)
        before = world.ambient()
        result = tune_mod.tune(
            world.model, world.optimizer, lambda out, y: None, FakeLoader(),
            verbose=False, **tune_kwargs,
        )
        return result, world, before


def trial(result, config):
    return next(t for t in result.trials if t.name == config.name)


def references(world):
    """Every step that stood in for the original configuration."""
    return [e for e in world.events if e["plain"] and e["backward_only"]]


def assert_ambient_equal(a, b):
    assert a.keys() == b.keys()
    for key in a:
        assert np.array_equal(a[key], b[key]), f"{key} was left changed"


CHANNELS_LAST = TrainingConfig(channels_last=True)
BENCHMARK = TrainingConfig(cudnn_benchmark=True)
BOTH = TrainingConfig(channels_last=True, cudnn_benchmark=True)
BF16_ONLY = TrainingConfig(amp=BF16)
FP16_ONLY = TrainingConfig(amp=FP16)
ALL = [CHANNELS_LAST, BENCHMARK, BOTH, BF16_ONLY, FP16_ONLY]
