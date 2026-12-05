# Copyright 2026 Shaik.Areef
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


"""Timing probes and state restoration for real PyTorch training steps.

Two correctness concerns dominate this module.

**Asynchrony.** CUDA kernel launches return before the work completes, so a
timed region that does not synchronise measures Python's submission rate rather
than the GPU's execution time. Every measurement here is bracketed by
``torch.cuda.synchronize()``. We deliberately use wall clock plus synchronisation
rather than CUDA events: events time GPU work only, but on a laptop the
bottleneck is frequently data loading or Python overhead, which is precisely
what we need to be able to see.

**State leakage.** Trials mutate the model, the optimizer and the global RNG. If
a trial is not rolled back, every later trial starts from different weights and
the comparison is meaningless -- and worse, the user's model is left altered.
:class:`TrainingSnapshot` exists to make that impossible to forget.
"""

from __future__ import annotations

import gc
import time
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Callable, Iterator


def _is_channels_last(model) -> bool:
    """True if the model's 4D parameters are in channels_last layout.

    Checked on the first 4D parameter found: converting a model converts all of
    them together, so one is representative, and models with no 4D parameters
    cannot be in channels_last at all.
    """
    import torch

    for p in model.parameters():
        if p.dim() == 4:
            return bool(p.is_contiguous(memory_format=torch.channels_last))
    return False


def synchronize(device_type: str, device: Any = None) -> None:
    """Block until queued GPU work has finished. No-op on CPU."""
    if device_type == "cuda":
        import torch

        if device is not None:
            torch.cuda.synchronize(device)
        else:
            torch.cuda.synchronize()


def _release_cuda_cache(device_type: str, device: Any = None) -> None:
    gc.collect()
    if device_type == "cuda":
        import torch

        torch.cuda.empty_cache()
        if device is not None:
            torch.cuda.reset_peak_memory_stats(device)
        else:
            torch.cuda.reset_peak_memory_stats()


@contextmanager
def released_memory(device_type: str, device: Any = None) -> Iterator[None]:
    """Release cached allocations around a trial that may run out of memory.

    On a 4 GB card, a failed trial that leaves tensors reachable removes that
    memory from every subsequent trial's budget, so later trials report OOM at
    batch sizes that would actually have fit. Collecting and emptying the cache
    both before and after keeps trials independent.

    Note that ``empty_cache`` is a blunt instrument: it returns blocks to the
    driver, which is slow and defeats the caching allocator. We call it only at
    trial boundaries, never inside a timed region.
    """
    _release_cuda_cache(device_type, device)
    try:
        yield
    finally:
        _release_cuda_cache(device_type, device)


@dataclass
class TrainingSnapshot:
    """A restorable copy of everything a trial is allowed to disturb."""

    model_state: dict[str, Any]
    optimizer_state: dict[str, Any]
    cpu_rng_state: Any
    cuda_rng_states: list[Any] | None
    #: Whether the model's 4D parameters were in channels_last layout.
    #:
    #: This is tracked separately because it cannot be recovered from the state
    #: dict. `model.to(memory_format=...)` changes tensor *strides*, not values,
    #: and `load_state_dict` copies values into the existing tensors while
    #: keeping their current layout. So restoring a state dict leaves a layout
    #: change in place -- invisible to any value-based check, and enough to make
    #: every later trial measure a converted model while believing it is the
    #: baseline.
    was_channels_last: bool = False
    #: Global cuDNN flags. These are process-wide rather than per-model, so a
    #: trial that sets one leaks it into every later trial and into the user's
    #: own training afterwards. Like memory format, no value-based check would
    #: notice.
    cudnn_benchmark: bool = False
    cudnn_deterministic: bool = False
    was_checkpointed: bool = False
    training_modes: dict[str, bool] | None = None

    @classmethod
    def capture(cls, model, optimizer) -> "TrainingSnapshot":
        import copy

        import torch

        from novatensor.adapters import checkpointing

        was_ckpt = checkpointing.is_applied(model) if hasattr(model, "modules") else False
        modes: dict[str, bool] | None = None
        if hasattr(model, "named_modules"):
            modes = {
                name: bool(mod.training)
                for name, mod in model.named_modules()
                if hasattr(mod, "training")
            }
        elif hasattr(model, "training"):
            modes = {"": bool(model.training)}

        return cls(
            was_channels_last=_is_channels_last(model),
            cudnn_benchmark=bool(torch.backends.cudnn.benchmark),
            cudnn_deterministic=bool(torch.backends.cudnn.deterministic),
            was_checkpointed=was_ckpt,
            training_modes=modes,
            # deepcopy, not .state_dict(): state_dict returns references to the
            # live tensors, so without copying, "restoring" would write the
            # trial's own mutated weights back over themselves.
            model_state=copy.deepcopy(model.state_dict()),
            optimizer_state=copy.deepcopy(optimizer.state_dict()),
            cpu_rng_state=torch.get_rng_state(),
            cuda_rng_states=(
                torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
            ),
        )

    def restore(self, model, optimizer) -> None:
        import torch

        from novatensor.adapters import checkpointing

        if not self.was_checkpointed and hasattr(model, "modules"):
            checkpointing.restore_model(model)

        if self.training_modes is not None:
            if hasattr(model, "named_modules"):
                named = dict(model.named_modules())
                for name, mode in self.training_modes.items():
                    mod = named.get(name)
                    if mod is not None and hasattr(mod, "train"):
                        mod.train(mode)
            elif "" in self.training_modes and hasattr(model, "train"):
                model.train(self.training_modes[""])

        # Layout first: load_state_dict preserves the destination's strides, so
        # the conversion has to happen before the values are written back.
        if _is_channels_last(model) != self.was_channels_last:
            model.to(
                memory_format=torch.channels_last
                if self.was_channels_last
                else torch.contiguous_format
            )
        torch.backends.cudnn.benchmark = self.cudnn_benchmark
        torch.backends.cudnn.deterministic = self.cudnn_deterministic
        model.load_state_dict(self.model_state)
        optimizer.load_state_dict(self.optimizer_state)
        torch.set_rng_state(self.cpu_rng_state)
        if self.cuda_rng_states is not None:
            torch.cuda.set_rng_state_all(self.cuda_rng_states)


@contextmanager
def preserved(model, optimizer) -> Iterator[TrainingSnapshot]:
    """Run a trial and restore the model, optimizer and RNG afterwards.

    This is the guarantee behind the project rule "preserve original model
    weights": a trial that raises still restores, because the restore happens in
    a finally block.
    """
    snap = TrainingSnapshot.capture(model, optimizer)
    try:
        yield snap
    finally:
        snap.restore(model, optimizer)


@dataclass(frozen=True)
class ProbeResult:
    """Per-step timings from one configuration, plus what it cost in memory."""

    label: str
    timings_s: tuple[float, ...]
    peak_vram_bytes: int
    steps_completed: int
    out_of_memory: bool = False
    error: str | None = None
    peak_reserved_bytes: int = 0

    @property
    def peak_vram_gb(self) -> float:
        return self.peak_vram_bytes / 1024**3

    @property
    def peak_reserved_gb(self) -> float:
        return self.peak_reserved_bytes / 1024**3


def _peak_memory(device_type: str, device: Any = None) -> tuple[int, int]:
    """Return ``(peak_allocated_bytes, peak_reserved_bytes)`` safely."""
    if device_type != "cuda":
        return 0, 0
    import torch

    if device is not None:
        return (
            int(torch.cuda.max_memory_allocated(device)),
            int(torch.cuda.max_memory_reserved(device)),
        )
    return (
        int(torch.cuda.max_memory_allocated()),
        int(torch.cuda.max_memory_reserved()),
    )


def probe_steps(
    step_fn: Callable[[int], Any],
    n_steps: int,
    *,
    label: str,
    device_type: str = "cuda",
    device: Any = None,
) -> ProbeResult:
    """Time ``n_steps`` calls of ``step_fn``, one timing per step.

    ``step_fn`` receives the step index and should perform exactly one complete
    training step: forward, loss, backward, optimizer step, zero-grad. It must
    not synchronise internally, and in particular must not call ``.item()`` on
    the loss, because that forces a sync mid-step and distorts the measurement.

    Out-of-memory is caught and reported rather than raised: during batch-size
    search an OOM is an expected, informative outcome, not a failure.
    """
    import torch

    timings: list[float] = []

    with released_memory(device_type, device=device):
        if device_type == "cuda":
            if device is not None:
                torch.cuda.reset_peak_memory_stats(device)
            else:
                torch.cuda.reset_peak_memory_stats()
        try:
            for i in range(n_steps):
                synchronize(device_type, device=device)
                start = time.perf_counter()
                step_fn(i)
                synchronize(device_type, device=device)  # the step is not done until this returns
                timings.append(time.perf_counter() - start)
        except torch.cuda.OutOfMemoryError as exc:
            peak_alloc, peak_res = _peak_memory(device_type, device)
            return ProbeResult(
                label=label,
                timings_s=tuple(timings),
                peak_vram_bytes=peak_alloc,
                steps_completed=len(timings),
                out_of_memory=True,
                error=str(exc).splitlines()[0] if str(exc) else "CUDA out of memory",
                peak_reserved_bytes=peak_res,
            )
        except Exception as exc:
            peak_alloc, peak_res = _peak_memory(device_type, device)
            return ProbeResult(
                label=label,
                timings_s=tuple(timings),
                peak_vram_bytes=peak_alloc,
                steps_completed=len(timings),
                error=f"{type(exc).__name__}: {exc}",
                peak_reserved_bytes=peak_res,
            )

        peak_alloc, peak_res = _peak_memory(device_type, device)

    return ProbeResult(
        label=label,
        timings_s=tuple(timings),
        peak_vram_bytes=peak_alloc,
        steps_completed=len(timings),
        peak_reserved_bytes=peak_res,
    )


def fixed_batches(loader, n: int) -> list[Any]:
    """Materialise ``n`` batches once, to be reused across every trial.

    Trials must see identical data. Iterating the DataLoader afresh per trial
    would introduce shuffling differences and fold data-loading variance into a
    comparison that is meant to isolate compute.
    """
    batches: list[Any] = []
    for batch in loader:
        batches.append(batch)
        if len(batches) >= n:
            break
    if not batches:
        raise ValueError("DataLoader yielded no batches")
    return batches


def to_device(batch: Any, device: Any, non_blocking: bool = False) -> Any:
    """Move a batch to the device, preserving tuple/list/dict structure."""
    import torch

    if isinstance(batch, torch.Tensor):
        return batch.to(device, non_blocking=non_blocking)
    if isinstance(batch, (list, tuple)):
        moved = [to_device(b, device, non_blocking) for b in batch]
        return type(batch)(moved) if not isinstance(batch, tuple) else tuple(moved)
    if isinstance(batch, dict):
        return {k: to_device(v, device, non_blocking) for k, v in batch.items()}
    return batch


def probe_blocks(
    step_fn: Callable[[int], Any],
    *,
    n_blocks: int = 12,
    block_size: int = 5,
    warmup: int = 8,
    label: str,
    device_type: str = "cuda",
    device: Any = None,
) -> ProbeResult:
    """Time blocks of steps, synchronising only at block boundaries.

    Prefer this to :func:`probe_steps` for anything that involves the real
    training loop. It measures **throughput**, where ``probe_steps`` measures
    per-step **latency**, and the two differ for two reasons that both inflate
    the latency figure:

    1. ``torch.cuda.synchronize()`` spin-waits, occupying a CPU core. When data
       loading is CPU-bound -- image decoding, augmentation -- the instrument
       competes with the workload for cores. Measured on an RTX 3050, per-step
       synchronisation inflated a 30 ms fetch to 53.81 ms.
    2. Synchronising every step forbids pipelining. Normally the CPU queues step
       n+1 while the GPU executes step n; a sync after every step serialises
       them, so each step pays its full cost with no overlap.

    Together these made a baseline measure 87.28 ms/step where the real loop ran
    at 38.5 ms/step -- and because the distortion is larger when data loading
    happens in-process, it fell mostly on the untuned baseline and inflated a
    reported speedup from 2.08x to 4.86x.

    Returns one timing per block, already divided by ``block_size``, so the
    result is per-step seconds and can be fed to the same comparison machinery.
    Several blocks rather than one long run keeps the result robust: the median
    across blocks discards a block that caught a scheduler stall.
    """
    import torch

    timings: list[float] = []
    step = 0

    with released_memory(device_type, device=device):
        if device_type == "cuda":
            if device is not None:
                torch.cuda.reset_peak_memory_stats(device)
            else:
                torch.cuda.reset_peak_memory_stats()
        try:
            for _ in range(warmup):
                step_fn(step)
                step += 1
            synchronize(device_type, device=device)

            for _ in range(n_blocks):
                synchronize(device_type, device=device)
                start = time.perf_counter()
                for _ in range(block_size):
                    step_fn(step)
                    step += 1
                synchronize(device_type, device=device)
                timings.append((time.perf_counter() - start) / block_size)
        except torch.cuda.OutOfMemoryError as exc:
            peak_alloc, peak_res = _peak_memory(device_type, device)
            return ProbeResult(
                label=label, timings_s=tuple(timings),
                peak_vram_bytes=peak_alloc,
                steps_completed=step, out_of_memory=True,
                error=str(exc).splitlines()[0] if str(exc) else "CUDA out of memory",
                peak_reserved_bytes=peak_res,
            )
        except Exception as exc:
            peak_alloc, peak_res = _peak_memory(device_type, device)
            return ProbeResult(
                label=label, timings_s=tuple(timings),
                peak_vram_bytes=peak_alloc,
                steps_completed=step,
                error=f"{type(exc).__name__}: {exc}",
                peak_reserved_bytes=peak_res,
            )

        peak_alloc, peak_res = _peak_memory(device_type, device)

    return ProbeResult(
        label=label, timings_s=tuple(timings), peak_vram_bytes=peak_alloc,
        steps_completed=step, peak_reserved_bytes=peak_res,
    )
