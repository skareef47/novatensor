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


"""DataLoader configuration: workers, pinned memory, prefetching.

On a laptop this is frequently where the time actually goes, and PyTorch's
defaults are close to the worst available choice: ``num_workers=0`` loads every
batch synchronously on the training process, so the GPU idles for the whole
fetch and the fetch waits for the whole step.

Windows changes the arithmetic
------------------------------
Windows has no ``fork``, so each worker starts a fresh interpreter and re-imports
the calling module. Three consequences, all of which make Linux benchmarks
misleading here:

* Worker startup costs hundreds of milliseconds rather than microseconds, so the
  throughput-optimal worker count is typically *lower* than on an equivalent
  Linux machine.
* ``persistent_workers=True`` stops matter far more, since otherwise the whole
  spawn cost is paid again every epoch. It is therefore enabled for every
  worker-using candidate rather than searched over -- on Windows it is close to
  mandatory, and elsewhere it is not worse.
* The calling code must guard its entry point with
  ``if __name__ == "__main__":`` or the re-import re-runs the script. There is no
  reliable way to check this from inside a library, so the failure is caught and
  reported rather than allowed to look like a loader problem.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from novatensor.capabilities import Capabilities


@dataclass(frozen=True)
class LoaderSpec:
    """A DataLoader configuration to evaluate."""

    num_workers: int
    pin_memory: bool
    persistent_workers: bool = False
    prefetch_factor: int | None = None

    @property
    def name(self) -> str:
        bits = [f"workers={self.num_workers}"]
        if self.pin_memory:
            bits.append("pin_memory")
        if self.persistent_workers:
            bits.append("persistent")
        if self.prefetch_factor:
            bits.append(f"prefetch={self.prefetch_factor}")
        return ", ".join(bits)

    def kwargs(self) -> dict[str, Any]:
        """DataLoader keyword arguments for this spec.

        ``persistent_workers`` and ``prefetch_factor`` are only legal with at
        least one worker, so they are omitted otherwise rather than passed as
        False/None, which older torch versions reject outright.
        """
        out: dict[str, Any] = {
            "num_workers": self.num_workers,
            "pin_memory": self.pin_memory,
        }
        if self.num_workers > 0:
            out["persistent_workers"] = self.persistent_workers
            if self.prefetch_factor is not None:
                out["prefetch_factor"] = self.prefetch_factor
        return out


def describe(loader: Any) -> LoaderSpec:
    """Read the current configuration off an existing DataLoader."""
    return LoaderSpec(
        num_workers=int(getattr(loader, "num_workers", 0) or 0),
        pin_memory=bool(getattr(loader, "pin_memory", False)),
        persistent_workers=bool(getattr(loader, "persistent_workers", False)),
        prefetch_factor=getattr(loader, "prefetch_factor", None),
    )


def candidate_specs(caps: Capabilities, current: LoaderSpec) -> list[LoaderSpec]:
    """Worker counts and pinning options worth measuring on this machine.

    The worker counts are capped well below the CPU count. Beyond a handful,
    workers contend for memory bandwidth and, on a 4 GB GPU, their pinned
    staging buffers compete with the model for host memory. Searching up to
    ``cpu_count`` would spend most of the budget on configurations that cannot
    win.
    """
    cpus = max(1, caps.cpu_count)
    if caps.prefers_fewer_workers:
        # Windows spawn: starting a worker is expensive, so the useful range is
        # short and the optimum is often 2.
        counts = [0, 2, 4]
    else:
        counts = [0, 2, 4, 8]
    counts = sorted({c for c in counts if c <= cpus})

    specs: list[LoaderSpec] = []
    for n in counts:
        for pin in (False, True):
            if not pin and not caps.is_cuda:
                pass  # pinning is meaningless without a device to transfer to
            spec = LoaderSpec(
                num_workers=n,
                pin_memory=pin and caps.is_cuda,
                persistent_workers=n > 0,
                prefetch_factor=2 if n > 0 else None,
            )
            if spec not in specs:
                specs.append(spec)
    return [s for s in specs if s != current] or specs


def rebuild(loader: Any, spec: LoaderSpec) -> Any:
    """Make a new DataLoader like ``loader`` but with ``spec`` applied.

    Settings that are not part of the spec are carried across so the comparison
    isolates the loader configuration. ``shuffle`` cannot be read back directly
    -- it is encoded in the sampler -- so the original sampler is reused, which
    preserves the shuffling behaviour exactly rather than guessing at it.
    """
    from torch.utils.data import DataLoader

    kwargs: dict[str, Any] = {
        "dataset": loader.dataset,
        "batch_size": loader.batch_size,
        "collate_fn": loader.collate_fn,
        "drop_last": loader.drop_last,
        "timeout": loader.timeout,
        "worker_init_fn": loader.worker_init_fn,
    }
    # Reusing the sampler preserves shuffle, ordering and any custom sampling.
    # Passing shuffle= alongside a sampler is an error, so only one is given.
    if loader.batch_sampler is not None and not isinstance(
        loader.batch_sampler, _default_batch_sampler_type()
    ):
        kwargs["batch_sampler"] = loader.batch_sampler
        kwargs.pop("batch_size", None)
        kwargs.pop("drop_last", None)
    else:
        kwargs["sampler"] = loader.sampler

    kwargs.update(spec.kwargs())
    return DataLoader(**kwargs)


def _default_batch_sampler_type() -> type:
    from torch.utils.data import BatchSampler

    return BatchSampler


def time_fetches(loader: Any, n_batches: int, warmup: int = 2) -> list[float]:
    """Time fetching ``n_batches`` batches, with no model involved.

    The warmup matters more than usual here: with workers, the first fetches pay
    process startup, which on Windows is hundreds of milliseconds and would
    otherwise be charged to the steady-state figure.

    Batches are discarded immediately rather than accumulated, so this measures
    the pipeline rather than host memory filling up.
    """
    import time

    timings: list[float] = []
    it = iter(loader)
    for i in range(n_batches + warmup):
        start = time.perf_counter()
        try:
            batch = next(it)
        except StopIteration:
            it = iter(loader)
            batch = next(it)
        elapsed = time.perf_counter() - start
        del batch
        if i >= warmup:
            timings.append(elapsed)
    return timings
