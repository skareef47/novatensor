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


"""Measuring throughput at different batch sizes.

On a 4 GB GPU this search spends most of its time near the out-of-memory edge,
which makes cleanup the hard part rather than the search strategy. A trial that
fails and leaves tensors reachable removes that memory from every later trial's
budget, so subsequent sizes report OOM at values that would in fact have fitted.
The result is a search that finds a smaller optimum the second time it runs --
reproducibly wrong rather than obviously broken.

So every trial runs inside `timing.released_memory`, which collects and empties
the caching allocator on the way out, and the search continues past an OOM
rather than stopping, since a larger size failing says nothing about a smaller
one.
"""

from __future__ import annotations

from typing import Any, Callable

from novatensor.adapters.configs import TrainingConfig
from novatensor.measure.throughput import BatchResult


def rebuild_with_batch_size(loader: Any, batch_size: int) -> Any:
    """A DataLoader like ``loader`` but with a different batch size.

    The sampler is reused where possible so shuffling behaviour is preserved
    exactly. A batch_sampler encodes its own batch size, so when one is present
    it is replaced rather than reused -- the alternative is silently measuring
    the original batch size and reporting it under a different label.
    """
    from torch.utils.data import BatchSampler, DataLoader

    kwargs: dict[str, Any] = {
        "dataset": loader.dataset,
        "batch_size": batch_size,
        "collate_fn": loader.collate_fn,
        "drop_last": loader.drop_last,
        "num_workers": loader.num_workers,
        "pin_memory": loader.pin_memory,
        "timeout": loader.timeout,
        "worker_init_fn": loader.worker_init_fn,
    }
    if loader.num_workers > 0:
        kwargs["persistent_workers"] = loader.persistent_workers
        if getattr(loader, "prefetch_factor", None) is not None:
            kwargs["prefetch_factor"] = loader.prefetch_factor

    if isinstance(loader.batch_sampler, BatchSampler):
        kwargs["sampler"] = loader.batch_sampler.sampler
    else:
        kwargs["sampler"] = loader.sampler
    return DataLoader(**kwargs)


def batches_available(loader: Any, batch_size: int) -> int:
    """How many batches this dataset yields at a given batch size.

    Worth checking before trusting a large-batch measurement: with few batches
    per epoch, DataLoader prefetching covers a large fraction of them and the
    timing reflects prefetch coverage rather than batch size. Measured on a
    7,680-sample dataset, a batch of 1024 left only 7 batches per epoch and
    reported higher throughput than batches a quarter its size.
    """
    try:
        return max(0, len(loader.dataset) // batch_size)
    except TypeError:  # an iterable-style dataset has no length
        return -1


def trial_batch_size(
    model: Any,
    optimizer: Any,
    loss_fn: Callable[[Any, Any], Any],
    loader: Any,
    device: Any,
    batch_size: int,
    config: TrainingConfig | None = None,
    *,
    # At least as many blocks as `compare` needs samples, or every comparison
    # comes back UNRELIABLE and the search can never recommend anything.
    n_blocks: int = 12,
    block_size: int = 4,
    warmup: int = 6,
) -> BatchResult:
    """Time one batch size, surviving out-of-memory.

    Out-of-memory is an expected outcome here rather than a failure, so it is
    returned as data. Memory is released on every exit path, including the
    failing ones.
    """
    import time

    import torch

    from novatensor.adapters import checkpointing
    from novatensor.adapters import configs as cfg
    from novatensor.adapters import layout
    from novatensor.adapters.memory import snapshot_cuda_memory
    from novatensor.adapters.timing import preserved, released_memory, synchronize

    cfg_used = config or TrainingConfig()
    device_type = device.type if hasattr(device, "type") else str(device)

    with released_memory(device_type, device=device), preserved(model, optimizer):
        if cfg_used.channels_last:
            layout.apply_to_model(model)
        if cfg_used.activation_checkpointing:
            checkpointing.apply_to_model(model)
        cfg.apply_globals(cfg_used)
        if device_type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        try:
            trial_loader = rebuild_with_batch_size(loader, batch_size)
            step = cfg.make_step(
                model, optimizer, loss_fn, device, cfg_used,
                scaler=cfg_used.make_scaler(device_type),
            )
            it = iter(trial_loader)
            non_blocking = bool(trial_loader.pin_memory)

            def one_step() -> None:
                nonlocal it
                try:
                    batch = next(it)
                except StopIteration:
                    it = iter(trial_loader)
                    batch = next(it)
                x, y = batch
                x = x.to(device, non_blocking=non_blocking)
                y = y.to(device, non_blocking=non_blocking)
                if cfg_used.channels_last:
                    x = layout.apply_to_input(x)
                step((x, y))

            for _ in range(warmup):
                one_step()
            synchronize(device_type)

            timings: list[float] = []
            for _ in range(n_blocks):
                synchronize(device_type)
                start = time.perf_counter()
                for _ in range(block_size):
                    one_step()
                synchronize(device_type)
                timings.append((time.perf_counter() - start) / block_size)

            snap = snapshot_cuda_memory(device, label=f"batch_{batch_size}")
            return BatchResult(
                batch_size=batch_size,
                step_times_s=tuple(timings),
                peak_vram_bytes=snap.peak_allocated_bytes,
                peak_reserved_bytes=snap.peak_reserved_bytes,
                total_device_bytes=snap.total_device_bytes,
            )

        except torch.cuda.OutOfMemoryError:
            snap = snapshot_cuda_memory(device, label=f"batch_{batch_size}_oom")
            return BatchResult(
                batch_size=batch_size,
                step_times_s=(),
                peak_vram_bytes=snap.peak_allocated_bytes,
                out_of_memory=True,
                peak_reserved_bytes=snap.peak_reserved_bytes,
                total_device_bytes=snap.total_device_bytes,
            )
        except Exception as exc:
            return BatchResult(
                batch_size=batch_size,
                step_times_s=(),
                out_of_memory=False,
                error=f"{type(exc).__name__}: {exc}",
            )


def search_batch_sizes(
    model: Any,
    optimizer: Any,
    loss_fn: Callable[[Any, Any], Any],
    loader: Any,
    device: Any,
    config: TrainingConfig | None = None,
    *,
    min_batch_size: int = 1,
    max_batch_size: int | None = None,
    safety_margin_fraction: float = 0.10,
    n_blocks: int = 12,
    block_size: int = 4,
    warmup: int = 6,
) -> "BatchSizeFinding":
    """Evaluate bounded candidate batch sizes safely and return a :class:`BatchSizeFinding`."""
    from novatensor.measure.throughput import bounded_candidate_sizes, summarize_batch_search

    current = int(getattr(loader, "batch_size", 1) or 1)
    sizes = bounded_candidate_sizes(
        current, min_batch_size=min_batch_size, max_batch_size=max_batch_size,
    )
    results: list[BatchResult] = []
    for size in sizes:
        avail = batches_available(loader, size)
        if avail == 0:
            continue
        results.append(
            trial_batch_size(
                model, optimizer, loss_fn, loader, device, size, config,
                n_blocks=n_blocks, block_size=block_size, warmup=warmup,
            )
        )
    return summarize_batch_search(
        current, results, safety_margin_fraction=safety_margin_fraction,
    )
