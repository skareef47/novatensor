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
from typing import Any, Callable, Iterator, Sequence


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


def synchronize(device_type: str) -> None:
    """Block until queued GPU work has finished. No-op on CPU."""
    if device_type == "cuda":
        import torch

        torch.cuda.synchronize()


@contextmanager
def released_memory(device_type: str) -> Iterator[None]:
    """Release cached allocations around a trial that may run out of memory.

    On a 4 GB card, a failed trial that leaves tensors reachable removes that
    memory from every subsequent trial's budget, so later trials report OOM at
    batch sizes that would actually have fit. Collecting and emptying the cache
    both before and after keeps trials independent.

    Note that ``empty_cache`` is a blunt instrument: it returns blocks to the
    driver, which is slow and defeats the caching allocator. We call it only at
    trial boundaries, never inside a timed region.
    """
    try:
        yield
    finally:
        gc.collect()
        if device_type == "cuda":
            import torch

            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()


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

    @classmethod
    def capture(cls, model, optimizer) -> "TrainingSnapshot":
        import copy

        import torch

        return cls(
            was_channels_last=_is_channels_last(model),
            cudnn_benchmark=bool(torch.backends.cudnn.benchmark),
            cudnn_deterministic=bool(torch.backends.cudnn.deterministic),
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

    @property
    def peak_vram_gb(self) -> float:
        return self.peak_vram_bytes / 1024**3


def probe_steps(
    step_fn: Callable[[int], Any],
    n_steps: int,
    *,
    label: str,
    device_type: str = "cuda",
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

    with released_memory(device_type):
        if device_type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        try:
            for i in range(n_steps):
                synchronize(device_type)
                start = time.perf_counter()
                step_fn(i)
                synchronize(device_type)  # the step is not done until this returns
                timings.append(time.perf_counter() - start)
        except torch.cuda.OutOfMemoryError as exc:
            return ProbeResult(
                label=label,
                timings_s=tuple(timings),
                peak_vram_bytes=(
                    torch.cuda.max_memory_allocated() if device_type == "cuda" else 0
                ),
                steps_completed=len(timings),
                out_of_memory=True,
                error=str(exc).splitlines()[0] if str(exc) else "CUDA out of memory",
            )
        except Exception as exc:
            return ProbeResult(
                label=label,
                timings_s=tuple(timings),
                peak_vram_bytes=(
                    torch.cuda.max_memory_allocated() if device_type == "cuda" else 0
                ),
                steps_completed=len(timings),
                error=f"{type(exc).__name__}: {exc}",
            )

        peak = torch.cuda.max_memory_allocated() if device_type == "cuda" else 0

    return ProbeResult(
        label=label,
        timings_s=tuple(timings),
        peak_vram_bytes=peak,
        steps_completed=len(timings),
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
