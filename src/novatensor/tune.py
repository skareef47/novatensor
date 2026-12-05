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


"""The public entry point: tune a user's existing training setup.

Design constraints that shaped this API:

**It does not own the training loop.** `tune` inspects, measures and returns;
the user keeps their own loop. This is the difference between a tool someone
adds to an eighty-line script and a framework they must restructure their code
for. It also removes most of the compatibility burden -- NovaTensor never sees
forward or backward, so architectures it has never been tested against work by
construction.

**It returns something inert.** The result is a plain description of what was
decided plus a context manager and a scaler. Nothing is monkey-patched, no
global state changes, and declining to use the result leaves the user exactly
where they started.

**It never leaves the model altered.** Every trial runs inside
`timing.preserved`, so weights, optimizer state and RNG are restored even when a
trial raises.
"""

from __future__ import annotations

import collections.abc
import contextlib
import itertools
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator

from novatensor.capabilities import Capabilities, probe
from novatensor.measure import (
    Comparison,
    CompileCandidateConfig,
    CompileCandidateResult,
    CompileCapability,
    CompileResult,
    CompileVerdict,
    MemoryCandidateResult,
    MemoryProfile,
    MemoryReport,
    WallClockComparison,
    compare,
    compare_wall_clock,
    diagnose_memory,
    summarize,
)
from novatensor.policy import (
    MIN_WORTHWHILE_SPEEDUP,
    Decision,
    EquivalenceCheck,
    MemoryCheck,
    MemoryGoal,
    Risk,
    score_memory_candidate,
    should_accept,
    should_accept_memory,
)


@dataclass(frozen=True)
class Trial:
    """What was learned about one candidate optimization."""

    name: str
    decision: Decision
    steady: Comparison | None = None
    wall: WallClockComparison | None = None
    equivalence: EquivalenceCheck | None = None
    peak_vram_bytes: int = 0
    note: str | None = None
    peak_allocated_bytes: int = 0
    peak_reserved_bytes: int = 0
    memory_reduction_pct: float | None = None
    throughput_change_pct: float | None = None

    @property
    def accepted(self) -> bool:
        return self.decision.accept

    def describe(self) -> str:
        mark = "KEEP" if self.accepted else "SKIP"
        return f"[{mark}] {self.name}: {self.decision.reason}"


@dataclass
class TuneResult:
    """What `tune` decided, and the means to apply it.

    The user's loop changes in exactly two places: wrap the forward pass in
    ``result.autocast()``, and route backward through ``result.backward(loss)``.
    Both are no-ops when nothing was accepted, so the same code runs unchanged
    on a machine where no optimization helped.
    """

    capabilities: Capabilities
    trials: list[Trial] = field(default_factory=list)
    baseline_ms_per_step: float | None = None
    #: The winning compute configuration, or None when nothing was accepted.
    config: Any | None = None
    #: The DataLoader to iterate instead of the one passed in. Always set --
    #: the original when no loader configuration beat it, so the caller can use
    #: `result.loader` unconditionally.
    loader: Any | None = None
    #: What the loader change was worth on its own.
    loader_speedup: float = 1.0
    loader_description: str | None = None
    #: Step-time attribution before and after the loader change.
    bottleneck_before: Any | None = None
    bottleneck_after: Any | None = None
    #: Compute speedup measured in isolation, on batches already on the device.
    #: Reported separately from the delivered figure because the two differ
    #: whenever the data pipeline is the constraint, and the gap is the point.
    isolated_compute_speedup: float = 1.0
    memory_report: MemoryReport | None = None
    _autocast_dtype: Any | None = None
    _scaler: Any | None = None
    _checkpoint_targets: tuple[str, ...] = ()

    @property
    def accepted(self) -> list[Trial]:
        return [t for t in self.trials if t.accepted]

    @property
    def expected_speedup(self) -> float:
        """Measured speedup of the selected compute configuration.

        When :attr:`config` is set, returns the speedup measured for that exact
        selected configuration (which under ``MemoryGoal.MINIMUM_MEMORY`` may
        differ from the fastest accepted candidate). When ``config`` is unset,
        falls back to the fastest accepted trial.
        """
        if self.config is not None:
            for t in self.accepted:
                if t.name == self.config.name and t.steady is not None:
                    return t.steady.speedup
            return 1.0
        best = 1.0
        for t in self.accepted:
            if t.steady is not None:
                best = max(best, t.steady.speedup)
        return best

    @property
    def winning_name(self) -> str:
        return self.config.name if self.config is not None else "fp32 baseline"

    @property
    def total_speedup(self) -> float:
        """Combined gain of the loader change and the compute change.

        Both factors were measured in sequence rather than independently -- the
        compute figure comes from timing the tuned loader -- so multiplying them
        is reporting a chain of measurements, not composing two guesses.
        """
        return self.loader_speedup * self.expected_speedup

    @property
    def channels_last(self) -> bool:
        return bool(self.config is not None and self.config.channels_last)

    def prepare(self, model: Any) -> Any:
        """Apply the one-off parts of the winning configuration to a model.

        Converts memory format and enables the global backend flags the winner
        needs (it never disables one the caller already enabled). Call once before
        training; calling it twice is harmless. A no-op when nothing was
        accepted, so the same code runs on a machine where no optimization won.

        Kept separate from :meth:`input` because the model conversion is a
        one-off that belongs outside the training loop, while input conversion
        happens every step. Converting only one of the two is worse than
        converting neither: cuDNN then transposes every batch.
        """
        if self.config is None:
            return model
        import torch

        from novatensor.adapters import checkpointing, layout

        if self.config.channels_last:
            layout.apply_to_model(model)
        # Enable only. A winner that did not need the flag says nothing about it,
        # so a user who already turned it on keeps it.
        if self.config.cudnn_benchmark:
            torch.backends.cudnn.benchmark = True
        if getattr(self.config, "activation_checkpointing", False):
            checkpointing.apply_to_model(model, self._checkpoint_targets or None)
        return model

    def input(self, x: Any) -> Any:
        """Convert one batch's inputs to the winning layout. No-op otherwise."""
        if not self.channels_last:
            return x
        from novatensor.adapters import layout

        return layout.apply_to_input(x)

    @contextlib.contextmanager
    def autocast(self) -> Iterator[None]:
        """Wrap the forward pass. A no-op if no precision change was accepted."""
        if self._autocast_dtype is None:
            yield
            return
        import torch

        device_type = "cuda" if self.capabilities.is_cuda else "cpu"
        with torch.autocast(device_type=device_type, dtype=self._autocast_dtype):
            yield

    def backward(self, loss: Any) -> None:
        """Run backward, applying loss scaling if the accepted config needs it."""
        target = loss if self._scaler is None else self._scaler.scale(loss)
        if getattr(self.config, "activation_checkpointing", False):
            from novatensor.adapters.checkpointing import checkpoint_warning_guard

            with checkpoint_warning_guard():
                target.backward()
        else:
            target.backward()

    def step(self, optimizer: Any) -> None:
        """Step the optimizer, going through the scaler when one is in use.

        Routing the step through here matters: with loss scaling, the optimizer
        must be stepped via the scaler so that a step whose gradients overflowed
        is skipped rather than applied with corrupted values.
        """
        if self._scaler is None:
            optimizer.step()
        else:
            self._scaler.step(optimizer)
            self._scaler.update()

    def report(self) -> str:
        """Human-readable summary, suitable for printing or logging."""
        lines = [f"NovaTensor on {self.capabilities.summary()}"]
        if self.capabilities.compile_unavailable_reason:
            lines.append(f"  note: {self.capabilities.compile_unavailable_reason}")
        if self.baseline_ms_per_step is not None:
            lines.append(f"  baseline: {self.baseline_ms_per_step:.2f} ms/step")
        if not self.trials:
            lines.append("  no candidates were applicable on this machine")
        for t in self.trials:
            lines.append("  " + t.describe())
        if self.bottleneck_before is not None:
            lines.append(f"  before: {self.bottleneck_before.describe()}")
            lines.append(f"          {self.bottleneck_before.advice()}")
        if self.loader_description and self.loader_speedup > 1.0:
            lines.append(
                f"  loader: {self.loader_description} "
                f"({self.loader_speedup:.2f}x)"
            )
            if self.bottleneck_after is not None:
                lines.append(f"  after:  {self.bottleneck_after.describe()}")
        elif self.loader_description:
            lines.append(
                f"  loader: no configuration beat your current one "
                f"({self.loader_description})"
            )
        if self.accepted:
            lines.append(
                f"  compute: {self.winning_name} "
                f"({self.expected_speedup:.2f}x delivered)"
            )
            if self.isolated_compute_speedup > self.expected_speedup * 1.15:
                lines.append(
                    f"           note: worth {self.isolated_compute_speedup:.2f}x "
                    f"on compute alone, but the data pipeline caps what reaches "
                    f"your wall clock"
                )
        else:
            lines.append("  compute: nothing accepted")
            if self.isolated_compute_speedup > 1.05:
                lines.append(
                    f"           note: compute optimizations are worth "
                    f"{self.isolated_compute_speedup:.2f}x in isolation here but "
                    f"deliver nothing, because the step is waiting on data"
                )
        lines.append(f"  total: {self.total_speedup:.2f}x (measured here)")
        if self.memory_report is not None:
            lines.append("")
            lines.append(self.memory_report.describe())
        return "\n".join(lines)


def _check_batch_format(batch: Any) -> None:
    """Fail early, and clearly, when batches are not ``(inputs, targets)`` pairs.

    The measuring code unpacks every batch as ``x, y = batch`` and calls
    ``model(x)``, so a dict batch (the Hugging Face convention), a bare tensor or a
    longer tuple cannot work. Without this check they fail deep inside a trial
    with an unrelated-looking error, or are silently mangled by tuple conversion.
    """
    if isinstance(batch, (tuple, list)) and len(batch) == 2:
        return
    raise ValueError(
        "nt.tune() expects every batch to be an (inputs, targets) pair, as in "
        "`for x, y in loader`, because it measures `loss_fn(model(x), y)`. "
        f"Got {type(batch).__name__}"
        + (f" of length {len(batch)}" if isinstance(batch, (tuple, list)) else "")
        + ". Wrap your loader so it yields (inputs, targets), for example "
        "`(batch['input_ids'], batch['labels'])`."
    )


def _is_dataloader(obj: Any) -> bool:
    """Whether loader configuration can be tuned for this data source.

    Requires a real DataLoader: a plain iterable of batches has no dataset or
    sampler to rebuild from, so there is nothing to configure.
    """
    return all(hasattr(obj, a) for a in ("dataset", "batch_size", "sampler"))


def _is_out_of_memory(exc: BaseException) -> bool:
    """Whether ``exc`` is a GPU out-of-memory error.

    Recognised by name and message rather than by ``torch.cuda.OutOfMemoryError``
    so this stays importable and testable without torch, and so older torch
    versions that raised a plain ``RuntimeError("CUDA out of memory ...")`` are
    covered too.
    """
    return type(exc).__name__ == "OutOfMemoryError" or (
        isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower()
    )


def _attempt(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> tuple[Any, str | None, bool]:
    """Run one candidate measurement; return ``(value, error, out_of_memory)``.

    A candidate that fails -- out of memory, an operator that rejects a dtype, a
    compiler that cannot build -- is a result about that candidate, not a reason
    to abort the whole search and discard everything measured so far. Only
    ``Exception`` is caught, so Ctrl-C still stops the run. Model, optimizer, RNG
    and global flags are restored by the enclosing ``preserved`` block either way.
    """
    try:
        return fn(*args, **kwargs), None, False
    except Exception as exc:  # noqa: BLE001 - failure is data here, see above
        text = str(exc).splitlines()[0] if str(exc) else ""
        return None, f"{type(exc).__name__}: {text}".rstrip(": "), _is_out_of_memory(exc)


def _time_through_loader(
    model, optimizer, loss_fn, loader, device, config,
    n_blocks: int = 12, block_size: int = 5, warmup: int = 8,
) -> list[float]:
    """Per-step seconds through the real loader, measured as blocks.

    This is the only measurement that corresponds to what the user experiences,
    and it must not synchronise per step. A CUDA sync spin-waits on a CPU core,
    so with CPU-bound data loading the instrument competes with the workload;
    and syncing every step forbids the CPU from queueing the next step while the
    GPU runs the current one. Both inflate the figure, more so when loading
    happens in-process, which is exactly the untuned baseline -- so per-step
    timing overstated a speedup by more than a factor of two.

    See `adapters.timing.probe_blocks` for the measured details.
    """
    import time

    from novatensor.adapters import configs as cfg
    from novatensor.adapters import layout
    from novatensor.adapters.timing import synchronize

    step = cfg.make_step(
        model, optimizer, loss_fn, device, config,
        scaler=config.make_scaler(device.type if hasattr(device, "type") else "cpu"),
    )
    device_type = device.type if hasattr(device, "type") else "cpu"
    non_blocking = bool(getattr(loader, "pin_memory", False))
    it = iter(loader)

    def one_step() -> None:
        nonlocal it
        try:
            batch = next(it)
        except StopIteration:
            it = iter(loader)
            batch = next(it)
        x, y = batch
        x = x.to(device, non_blocking=non_blocking)
        y = y.to(device, non_blocking=non_blocking)
        if config.channels_last:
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
    return timings


def profile_memory(
    model: Any,
    optimizer: Any,
    loss_fn: Callable[[Any, Any], Any],
    data: Any,
    *,
    warmup_steps: int = 3,
    measure_steps: int = 5,
    profile_phases: bool = True,
    enabled: bool = True,
    n_batches: int = 8,
) -> MemoryProfile:
    """Profile GPU memory usage and attribution independently of optimization.

    Does not alter the model, optimizer, RNG, or process-wide flags.
    """
    from novatensor.adapters.memory import profile_workload
    from novatensor.adapters.timing import fixed_batches

    try:
        device = next(model.parameters()).device
    except StopIteration:
        raise ValueError(
            "profile_memory() needs a model with at least one parameter"
        ) from None

    batches = fixed_batches(data, n_batches)
    _check_batch_format(batches[0])
    return profile_workload(
        model,
        optimizer,
        loss_fn,
        batches,
        device=device,
        warmup_steps=warmup_steps,
        measure_steps=measure_steps,
        profile_phases=profile_phases,
        enabled=enabled,
    )


def tune(
    model: Any,
    optimizer: Any,
    loss_fn: Callable[[Any, Any], Any],
    data: Any,
    *,
    risk: Risk = Risk.BALANCED,
    planned_steps: int | None = None,
    warmup_steps: int = 20,
    measure_steps: int = 20,
    timing_warmup: int = 5,
    equivalence_batches: int = 6,
    n_batches: int = 8,
    tune_loader: bool = True,
    verbose: bool = True,
) -> TuneResult:
    """Measure which optimizations help this model on this machine, and return them.

    Three stages, in this order:

    1. **Attribution.** Time the data pipeline alone, compute alone, and the real
       loop, to establish which is the constraint and whether they overlap.
    2. **Pipeline.** Search DataLoader configurations, since on an untuned loop
       this is frequently the larger win and it changes no arithmetic.
    3. **Compute.** Measure the optimization lattice *through the tuned loader*,
       so the reported figure is what reaches the user's wall clock.

    The order is not cosmetic. Measured on an RTX 3050, the compute lattice is
    worth 1.95x on batches already resident on the device and about 1.16x
    through PyTorch's default loader, because fetch and compute are serialised
    and the GPU idles half of every step. Tuning the loader first makes the step
    genuinely compute-bound, after which the compute work delivers 1.88x. Same
    optimizations, same machine; the sequence decides whether the second stage
    does anything.

    ``data`` may be a DataLoader or any iterable of ``(inputs, targets)`` pairs;
    dict batches are not supported (a clear error is raised). A generator is
    handled: the batches read for measuring are replayed through
    ``result.loader``, so none are lost.
    Loader tuning needs a real DataLoader and is skipped for anything else.
    The model, optimizer, RNG, memory format and global cuDNN flags are restored
    after every trial, including trials that raise.
    """
    return _tune_impl(
        model,
        optimizer,
        loss_fn,
        data,
        risk=risk,
        planned_steps=planned_steps,
        warmup_steps=warmup_steps,
        measure_steps=measure_steps,
        timing_warmup=timing_warmup,
        equivalence_batches=equivalence_batches,
        n_batches=n_batches,
        tune_loader=tune_loader,
        verbose=verbose,
        optimize_memory=False,
    )


def _tune_impl(
    model: Any,
    optimizer: Any,
    loss_fn: Callable[[Any, Any], Any],
    data: Any,
    *,
    risk: Risk = Risk.BALANCED,
    planned_steps: int | None = None,
    warmup_steps: int = 20,
    measure_steps: int = 20,
    timing_warmup: int = 5,
    equivalence_batches: int = 6,
    n_batches: int = 8,
    tune_loader: bool = True,
    verbose: bool = True,
    optimize_memory: bool = False,
    memory_goal: MemoryGoal = MemoryGoal.BALANCED,
    checkpointing: bool = True,
    batch_size_search: bool = False,
    min_batch_size: int = 1,
    max_batch_size: int | None = None,
    memory_safety_margin: float = 0.10,
) -> TuneResult:
    """Measure which optimizations help this model on this machine, and return them.

    Three stages, in this order:

    1. **Attribution.** Time the data pipeline alone, compute alone, and the real
       loop, to establish which is the constraint and whether they overlap.
    2. **Pipeline.** Search DataLoader configurations, since on an untuned loop
       this is frequently the larger win and it changes no arithmetic.
    3. **Compute.** Measure the optimization lattice *through the tuned loader*,
       so the reported figure is what reaches the user's wall clock.

    When ``optimize_memory=True``, additionally profiles GPU memory, attributes
    measured vs estimated consumption, diagnoses memory bottlenecks, evaluates
    memory-saving candidates (including activation checkpointing when
    ``checkpointing=True``), selects under ``memory_goal``, and populates
    ``result.memory_report``.

    The order is not cosmetic. Measured on an RTX 3050, the compute lattice is
    worth 1.95x on batches already resident on the device and about 1.16x
    through PyTorch's default loader, because fetch and compute are serialised
    and the GPU idles half of every step. Tuning the loader first makes the step
    genuinely compute-bound, after which the compute work delivers 1.88x. Same
    optimizations, same machine; the sequence decides whether the second stage
    does anything.

    ``data`` may be a DataLoader or any iterable of ``(inputs, targets)`` pairs;
    dict batches are not supported (a clear error is raised). A generator is
    handled: the batches read for measuring are replayed through
    ``result.loader``, so none are lost.
    Loader tuning needs a real DataLoader and is skipped for anything else.
    The model, optimizer, RNG, memory format and global cuDNN flags are restored
    after every trial, including trials that raise.
    """
    import torch

    from novatensor.adapters import configs as cfg
    from novatensor.adapters import dataflow, layout
    from novatensor.adapters.configs import TrainingConfig
    from novatensor.adapters.timing import (
        fixed_batches,
        preserved,
        probe_blocks,
        released_memory,
    )
    from novatensor.measure import attribute

    try:
        device = next(model.parameters()).device
    except StopIteration:
        raise ValueError(
            "tune() needs a model with at least one parameter, to know which "
            "device it lives on and to have something to measure"
        ) from None
    # The model's device decides what applies; a GPU elsewhere in the machine
    # does not make CUDA candidates meaningful for a CPU model.
    caps = probe().for_device(getattr(device, "type", "cpu"))
    result = TuneResult(capabilities=caps)
    result.loader = data
    device_type = "cuda" if caps.is_cuda else "cpu"
    plain = TrainingConfig()

    def say(msg: str) -> None:
        if verbose:
            print(f"[novatensor] {msg}")

    say(caps.summary())

    batches = fixed_batches(data, n_batches)
    _check_batch_format(batches[0])
    if isinstance(data, collections.abc.Iterator):
        # A generator or other one-shot iterator has no start to return to:
        # reading the sample batches above consumed them from the user's stream.
        # Hand back a stream that replays them first, so training sees every batch
        # the user supplied. (Lists and DataLoaders can be iterated again and
        # need nothing.)
        result.loader = itertools.chain(batches, data)
    cached = [
        tuple(t.to(device) if hasattr(t, "to") else t for t in b)
        for b in batches
    ]

    # ---------------- stage 1: where does the time go ----------------
    with preserved(model, optimizer):
        warm = cfg.make_step(model, optimizer, loss_fn, device, plain)
        for i in range(warmup_steps):
            warm(cached[i % len(cached)])
        # Block-timed for the same reason as the loop: a per-step sync measures
        # latency, and the comparison would be mixing latency with throughput.
        compute_probe = probe_blocks(
            cfg.indexed(warm, cached),
            label="compute", device_type=device_type,
        )
    if (compute_probe.error or not compute_probe.timings_s) and not (
        optimize_memory and compute_probe.out_of_memory
    ):
        say(f"baseline measurement failed ({compute_probe.error}); "
            "leaving your setup alone")
        return result
    compute_s = (
        summarize(compute_probe.timings_s, label="compute").median_s
        if compute_probe.timings_s
        else 0.0
    )

    baseline_profile: MemoryProfile | None = None
    diagnostics = ()
    if optimize_memory:
        from novatensor.adapters.memory import profile_workload

        baseline_profile = profile_workload(
            model, optimizer, loss_fn, cached,
            device=device, config=plain,
            warmup_steps=max(1, min(warmup_steps, 3)),
            measure_steps=max(3, min(measure_steps, 6)),
            profile_phases=True, enabled=True,
        )
        diagnostics = diagnose_memory(
            baseline_profile,
            safety_margin_fraction=memory_safety_margin,
            oom_observed=compute_probe.out_of_memory or baseline_profile.oom_occurred,
        )

    can_tune_loader = tune_loader and _is_dataloader(data) and not compute_probe.out_of_memory
    if can_tune_loader:
        with preserved(model, optimizer):
            default_t, default_error, _ = _attempt(
                _time_through_loader, model, optimizer, loss_fn, data, device, plain
            )
        if default_error is not None or not default_t:
            say(f"baseline measurement through your loader failed "
                f"({default_error}); leaving your setup alone")
            return result
        default_s = summarize(default_t, label="default").median_s
        fetch_s = summarize(
            dataflow.time_fetches(data, measure_steps), label="fetch"
        ).median_s
        current_spec = dataflow.describe(data)
        # `attribute` wants the latency of ONE batch and divides by the worker
        # count itself. What was measured is the time the consumer waits per batch,
        # which with W workers already running in parallel is about latency / W.
        # Dividing that again would count the workers twice, understating the
        # data cost of any loader that already has workers. With none (the
        # default) the factor is 1 and nothing changes.
        data_s = fetch_s * max(1, current_spec.num_workers)
        result.bottleneck_before = attribute(
            data_s, compute_s, default_s, num_workers=current_spec.num_workers
        )
        result.baseline_ms_per_step = default_s * 1000
        say(result.bottleneck_before.describe())
        say(result.bottleneck_before.advice())
    else:
        default_t = list(compute_probe.timings_s)
        default_s = compute_s
        result.baseline_ms_per_step = compute_s * 1000 if compute_probe.timings_s else None
        if compute_probe.timings_s:
            say(f"baseline {compute_s * 1000:.2f} ms/step "
                "(no DataLoader to tune, so compute only)")

    # ---------------- stage 2: the data pipeline ----------------
    best_loader, best_t, best_spec = data, default_t, None
    if can_tune_loader:
        for spec in dataflow.candidate_specs(caps, current_spec):
            try:
                candidate_loader = dataflow.rebuild(data, spec)
                with preserved(model, optimizer):
                    t = _time_through_loader(
                        model, optimizer, loss_fn, candidate_loader, device, plain,
                        warmup=12 if spec.num_workers else 8,
                    )
            except Exception as exc:
                say(f"loader {spec.name}: failed ({type(exc).__name__}); "
                    "on Windows this usually means the caller needs an "
                    "`if __name__ == \"__main__\":` guard")
                continue
            r = compare(default_t, t, baseline_label="default",
                        candidate_label=spec.name)
            if r.is_improvement and r.speedup > result.loader_speedup:
                best_loader, best_t, best_spec = candidate_loader, t, spec
                result.loader_speedup = r.speedup

        if best_spec is not None:
            result.loader = best_loader
            result.loader_description = best_spec.name
            tuned_s = summarize(best_t, label="tuned").median_s
            result.bottleneck_after = attribute(
                data_s, compute_s, tuned_s, num_workers=best_spec.num_workers
            )
            say(f"loader: {best_spec.name} ({result.loader_speedup:.2f}x)")
            say(result.bottleneck_after.describe())
        else:
            result.loader_description = current_spec.name
            say("loader: no configuration beat your current one")

    # ---------------- stage 3: compute, through the tuned loader ----------------
    # cudnn.benchmark is only a candidate when the user has it off: with it already
    # on, "on" is the original, and there is nothing to measure.
    extra_enum = {"include_checkpointing": checkpointing} if optimize_memory else {}
    candidates = cfg.enumerate_configs(
        caps, model,
        include_cudnn_benchmark=not bool(torch.backends.cudnn.benchmark),
        **extra_enum,
    )
    if not candidates:
        say("no compute optimizations apply on this hardware")
        if optimize_memory and baseline_profile is not None:
            result.memory_report = _build_memory_report(
                baseline_profile=baseline_profile,
                diagnostics=diagnostics,
                mem_candidates=[],
                winner=None,
                goal=memory_goal,
                safety_margin=memory_safety_margin,
                batch_size_advice="",
            )
        return result
    say(f"measuring {len(candidates)} compute configurations")

    # Every candidate is judged against the untouched original, captured once,
    # here, before any candidate has changed a process-wide flag or the model's
    # layout. Rebuilding it per candidate let a candidate shape its own reference:
    # one that changed only channels_last or cudnn.benchmark was compared with
    # itself and read as "identical". The original runs in whatever state the
    # caller left things, so no candidate's flags are applied here. The capture
    # and the per-candidate comparison are `cfg.capture_original` and
    # `cfg.compare_candidate`, shared with the trial scripts. Warming up moves
    # the weights, so it happens inside `preserved`.
    with preserved(model, optimizer):
        reference, reference_error, _ = _attempt(
            cfg.capture_original, model, optimizer, loss_fn, device,
            cached[:equivalence_batches],
            warmup_steps=warmup_steps, warmup_batches=cached,
        )

    mem_candidates: list[MemoryCandidateResult] = []
    mem_checks: dict[str, MemoryCheck] = {}
    iso_speedups: dict[str, float] = {}
    base_alloc = 0
    base_res = 0
    total_vram = caps.total_vram_bytes
    if baseline_profile is not None:
        base_alloc = max(
            baseline_profile.peak_allocated_bytes,
            baseline_profile.baseline.peak_allocated_bytes,
            compute_probe.peak_vram_bytes,
        )
        base_res = max(
            baseline_profile.peak_reserved_bytes,
            baseline_profile.baseline.peak_reserved_bytes,
            compute_probe.peak_reserved_bytes,
        )
        if baseline_profile.baseline.total_device_bytes > 0:
            total_vram = baseline_profile.baseline.total_device_bytes

    def reject(cand: TrainingConfig, error: str | None, oom: bool) -> None:
        """Record a candidate that could not be measured, and free its memory."""
        reason = (
            "rejected: ran out of GPU memory" if oom
            else f"rejected: failed to run ({error})"
        )
        result.trials.append(Trial(name=cand.name, decision=Decision(False, reason)))
        if optimize_memory:
            mem_candidates.append(
                MemoryCandidateResult(
                    name=cand.name,
                    accepted=False,
                    reason=reason,
                    baseline_peak_allocated_bytes=base_alloc,
                    candidate_peak_allocated_bytes=0,
                    baseline_peak_reserved_bytes=base_res,
                    candidate_peak_reserved_bytes=0,
                    out_of_memory=oom,
                    error=error if not oom else None,
                )
            )
        say(result.trials[-1].describe())
        # Only now: the failed call's traceback, which pins its tensors, is gone.
        with released_memory(device_type):
            pass

    for cand in candidates:
        if reference is None:
            # Without the original's gradients no candidate can be verified, and
            # "could not check" must never be allowed to read as "no difference".
            msg = (
                "rejected: could not verify -- your original configuration's "
                f"reference gradients could not be computed ({reference_error})"
            )
            result.trials.append(Trial(name=cand.name, decision=Decision(False, msg)))
            if optimize_memory:
                mem_candidates.append(
                    MemoryCandidateResult(
                        name=cand.name,
                        accepted=False,
                        reason=msg,
                        baseline_peak_allocated_bytes=base_alloc,
                        candidate_peak_allocated_bytes=0,
                        baseline_peak_reserved_bytes=base_res,
                        candidate_peak_reserved_bytes=0,
                        error=reference_error,
                    )
                )
            say(result.trials[-1].describe())
            continue
        with preserved(model, optimizer):
            eq, eq_error, eq_oom = _attempt(
                cfg.compare_candidate,
                model, optimizer, loss_fn, device, cand, reference,
            )
        if eq_error is not None:
            reject(cand, eq_error, eq_oom)
            continue

        with preserved(model, optimizer):
            cfg.apply_globals(cand)
            if cand.channels_last:
                layout.apply_to_model(model)
            if getattr(cand, "activation_checkpointing", False):
                from novatensor.adapters import checkpointing as ckpt_mod

                ckpt_mod.apply_to_model(model)
            if can_tune_loader:
                t, res_error, res_oom = _attempt(
                    _time_through_loader,
                    model, optimizer, loss_fn, best_loader, device, cand,
                )
                peak = 0
                peak_res = 0
            else:
                probe_res = probe_blocks(
                    cfg.indexed(
                        cfg.make_step(
                            model, optimizer, loss_fn, device, cand,
                            scaler=cand.make_scaler(device_type),
                        ),
                        cached,
                    ),
                    label=cand.name, device_type=device_type,
                )
                t = list(probe_res.timings_s)
                res_error, res_oom, peak, peak_res = (
                    probe_res.error, probe_res.out_of_memory,
                    probe_res.peak_vram_bytes, probe_res.peak_reserved_bytes,
                )

            # Compute in isolation as well, so the report can distinguish "this
            # does not help" from "this helps but the pipeline caps it".
            isolated = probe_blocks(
                cfg.indexed(
                    cfg.make_step(
                        model, optimizer, loss_fn, device, cand,
                        scaler=cand.make_scaler(device_type),
                    ),
                    cached,
                ),
                label=f"{cand.name} (isolated)", device_type=device_type,
            )
            if can_tune_loader and not isolated.error:
                peak = max(peak, isolated.peak_vram_bytes)
                peak_res = max(peak_res, isolated.peak_reserved_bytes)

        if res_oom or res_error or not t:
            reject(cand, res_error, res_oom)
            continue

        steady = (
            compare(best_t, t, baseline_label="tuned",
                    candidate_label=cand.name, warmup=0)
            if best_t
            else None
        )
        wall = compare_wall_clock(best_t, t) if best_t else None

        if optimize_memory:
            mem_check = MemoryCheck(
                baseline_peak_allocated_bytes=base_alloc,
                candidate_peak_allocated_bytes=peak,
                baseline_peak_reserved_bytes=base_res,
                candidate_peak_reserved_bytes=peak_res,
                total_device_bytes=total_vram,
                out_of_memory=res_oom,
                safety_margin_fraction=memory_safety_margin,
                baseline_out_of_memory=bool(
                    compute_probe.out_of_memory
                    or (baseline_profile is not None and baseline_profile.oom_occurred)
                ),
            )
            decision = should_accept_memory(
                mem_check, eq, steady=steady, wall=wall,
                risk=risk, goal=memory_goal, planned_steps=planned_steps,
            )
            mem_checks[cand.name] = mem_check
            cand_ms = summarize(t, label=cand.name).median_s * 1000.0
            base_ms = summarize(best_t, label="base").median_s * 1000.0 if best_t else None
            cand_res = MemoryCandidateResult(
                name=cand.name,
                accepted=decision.accept,
                reason=decision.reason,
                baseline_peak_allocated_bytes=base_alloc,
                candidate_peak_allocated_bytes=peak,
                baseline_peak_reserved_bytes=base_res,
                candidate_peak_reserved_bytes=peak_res,
                baseline_step_ms=base_ms,
                candidate_step_ms=cand_ms,
                speedup=steady.speedup if steady is not None else None,
                equivalence_summary=(
                    f"dir_dev={eq.direction_deviation:.2e}, norm_ratio={eq.norm_ratio:.4f}"
                ),
            )
            mem_candidates.append(cand_res)
            trial = Trial(
                name=cand.name, decision=decision, steady=steady,
                wall=wall, equivalence=eq, peak_vram_bytes=peak,
                peak_allocated_bytes=peak, peak_reserved_bytes=peak_res,
                memory_reduction_pct=cand_res.allocated_reduction_pct,
                throughput_change_pct=cand_res.throughput_change_pct,
            )
        else:
            decision = should_accept(steady, wall, eq, risk, planned_steps=planned_steps)
            trial = Trial(name=cand.name, decision=decision, steady=steady,
                          wall=wall, equivalence=eq, peak_vram_bytes=peak)

        result.trials.append(trial)
        say(trial.describe())

        if not isolated.error and isolated.timings_s and compute_probe.timings_s:
            iso = compare(
                compute_probe.timings_s, isolated.timings_s,
                baseline_label="fp32 compute", candidate_label=cand.name,
            )
            if iso.is_improvement:
                iso_speedups[cand.name] = iso.speedup
                if not optimize_memory:
                    result.isolated_compute_speedup = max(
                        result.isolated_compute_speedup, iso.speedup
                    )

    reference = None  # free its snapshot before anything else is reported

    winners = [
        (t, c) for t in result.accepted for c in candidates if c.name == t.name
    ]
    best_cand: TrainingConfig | None = None
    if winners:
        if optimize_memory:
            best_trial, best_cand = max(
                winners,
                key=lambda tc: score_memory_candidate(
                    mem_checks[tc[0].name],
                    tc[0].steady.speedup if tc[0].steady else 1.0,
                    memory_goal,
                ),
            )
            if can_tune_loader and best_cand.name in iso_speedups:
                result.isolated_compute_speedup = iso_speedups[best_cand.name]
            elif best_trial.steady is not None:
                result.isolated_compute_speedup = best_trial.steady.speedup
        else:
            best_trial, best_cand = max(
                winners, key=lambda tc: tc[0].steady.speedup if tc[0].steady else 0.0
            )
        result.config = best_cand
        if best_cand.amp is not None:
            result._autocast_dtype = best_cand.amp.dtype()
            result._scaler = best_cand.make_scaler(device_type)
        if getattr(best_cand, "activation_checkpointing", False):
            from novatensor.adapters import checkpointing as ckpt_mod

            result._checkpoint_targets = ckpt_mod.inspect_model(model).eligible_modules
        sp_str = (
            f"{best_trial.steady.speedup:.2f}x on the tuned loader"
            if best_trial.steady is not None
            else "memory-safe winner"
        )
        say(f"compute: {best_cand.name} ({sp_str})")
    else:
        say("compute: nothing accepted")

    batch_advice = ""
    if optimize_memory and batch_size_search and _is_dataloader(data):
        from novatensor.adapters.batchsize import search_batch_sizes

        bs_loader = result.loader if _is_dataloader(result.loader) else data
        bs_finding = search_batch_sizes(
            model, optimizer, loss_fn, bs_loader, device, best_cand,
            min_batch_size=min_batch_size, max_batch_size=max_batch_size,
            safety_margin_fraction=memory_safety_margin,
        )
        batch_advice = bs_finding.memory_safe_recommendation
        if bs_finding.semantic_warning:
            batch_advice = f"{batch_advice} {bs_finding.semantic_warning}"

    if optimize_memory and baseline_profile is not None:
        result.memory_report = _build_memory_report(
            baseline_profile=baseline_profile,
            diagnostics=diagnostics,
            mem_candidates=mem_candidates,
            winner=best_cand,
            goal=memory_goal,
            safety_margin=memory_safety_margin,
            batch_size_advice=batch_advice,
        )

    say(f"total {result.total_speedup:.2f}x vs your original configuration")
    return result


def _build_memory_report(
    *,
    baseline_profile: MemoryProfile,
    diagnostics: tuple[Any, ...],
    mem_candidates: list[MemoryCandidateResult],
    winner: Any | None,
    goal: MemoryGoal,
    safety_margin: float,
    batch_size_advice: str,
) -> MemoryReport:
    """Assemble the structured MemoryReport from measured baseline and experiments."""
    accepted = [c for c in mem_candidates if c.accepted]
    user_actions: list[str] = []
    for d in diagnostics:
        if d.requires_process_restart:
            user_actions.append(d.recommendation)
    if winner is not None:
        user_actions.append(
            "Call result.prepare(model), result.input(x), result.autocast(), "
            "result.backward(loss), and result.step(optimizer) in your training loop."
        )
    if batch_size_advice:
        user_actions.append(batch_size_advice)

    limitations = [
        "No universal memory reduction is guaranteed; savings depend on model, "
        "optimizer, batch size, hardware, and precision support.",
    ]
    if not baseline_profile.baseline.cuda_available:
        limitations.append("CUDA was unavailable during profiling; VRAM metrics are zero.")

    safety_status = "safe"
    if baseline_profile.oom_occurred and winner is None:
        safety_status = "unsafe (OOM on baseline and no accepted mitigation)"
    elif any(d.code in ("low_vram_headroom", "high_peak_allocated") for d in diagnostics) and winner is None:
        safety_status = f"constrained (below {safety_margin:.0%} target VRAM margin)"
    elif winner is not None:
        safety_status = f"safe (selected configuration within {safety_margin:.0%} VRAM margin)"

    val_status = (
        f"verified ({len(accepted)} accepted, {len(mem_candidates) - len(accepted)} rejected)"
        if mem_candidates
        else "no candidates evaluated"
    )

    return MemoryReport(
        environment=dict(baseline_profile.environment),
        baseline_profile=baseline_profile,
        diagnostics=tuple(diagnostics),
        candidates=tuple(mem_candidates),
        selected_configuration=winner.name if winner is not None else "fp32 baseline",
        goal=goal.value,
        safety_status=safety_status,
        validation_status=val_status,
        limitations=tuple(limitations),
        user_actions=tuple(user_actions),
        batch_size_advice=batch_size_advice,
    )


def tune_memory(
    model: Any,
    optimizer: Any,
    loss_fn: Callable[[Any, Any], Any],
    data: Any,
    *,
    goal: MemoryGoal = MemoryGoal.BALANCED,
    risk: Risk = Risk.BALANCED,
    checkpointing: bool = True,
    batch_size_search: bool = False,
    min_batch_size: int = 1,
    max_batch_size: int | None = None,
    memory_safety_margin: float = 0.10,
    planned_steps: int | None = None,
    warmup_steps: int = 20,
    measure_steps: int = 20,
    equivalence_batches: int = 6,
    n_batches: int = 8,
    tune_loader: bool = True,
    verbose: bool = True,
) -> TuneResult:
    """Profile GPU memory, diagnose bottlenecks, and tune memory-aware configs."""
    return _tune_impl(
        model,
        optimizer,
        loss_fn,
        data,
        risk=risk,
        planned_steps=planned_steps,
        warmup_steps=warmup_steps,
        measure_steps=measure_steps,
        equivalence_batches=equivalence_batches,
        n_batches=n_batches,
        tune_loader=tune_loader,
        verbose=verbose,
        optimize_memory=True,
        memory_goal=goal,
        checkpointing=checkpointing,
        batch_size_search=batch_size_search,
        min_batch_size=min_batch_size,
        max_batch_size=max_batch_size,
        memory_safety_margin=memory_safety_margin,
    )


def tune_compile(
    model: Any,
    optimizer: Any,
    loss_fn: Callable[[Any, Any], Any],
    data: Any,
    *,
    backend: str = "inductor",
    mode: str | None = None,
    modes: collections.abc.Sequence[str | None] | None = None,
    fullgraph: bool = False,
    dynamic: bool | None = None,
    risk: Risk = Risk.BALANCED,
    planned_steps: int | None = None,
    warmup_steps: int = 10,
    compile_warmup: int = 3,
    steady_warmup: int = 5,
    n_blocks: int = 12,
    block_size: int = 5,
    equivalence_batches: int = 6,
    n_batches: int = 8,
    memory_safety_margin: float = 0.10,
    min_speedup: float = MIN_WORTHWHILE_SPEEDUP,
    verbose: bool = True,
) -> CompileResult:
    """Evaluate whether ``torch.compile`` helps this model on this machine.

    Measures eager execution, captures compiler diagnostics, isolates
    compilation overhead from steady-state step time, verifies numerical
    equivalence, checks VRAM safety margins, and estimates payback steps.
    Never modifies the caller's ``model`` or ``optimizer`` state; call
    ``result.prepare(model)`` to obtain a compiled model only when
    ``result.verdict is CompileVerdict.USE_COMPILED``.
    """
    from novatensor.adapters import configs as cfg
    from novatensor.adapters.compile import (
        collect_compiler_diagnostics,
        evaluate_compile_candidate,
        probe_compile_capability,
    )
    from novatensor.adapters.configs import TrainingConfig
    from novatensor.adapters.timing import (
        fixed_batches,
        preserved,
        probe_blocks,
        to_device,
    )

    try:
        device = next(model.parameters()).device
    except StopIteration:
        raise ValueError(
            "tune_compile() needs a model with at least one parameter"
        ) from None

    caps = probe().for_device(getattr(device, "type", "cpu"))
    device_type = "cuda" if caps.is_cuda else "cpu"

    def say(msg: str) -> None:
        if verbose:
            print(f"[novatensor] {msg}")

    batches = fixed_batches(data, n_batches)
    _check_batch_format(batches[0])
    result_loader = data
    if isinstance(data, collections.abc.Iterator):
        result_loader = itertools.chain(batches, data)
    cached = [to_device(b, device) for b in batches]

    cap = probe_compile_capability(
        backend=backend, mode=mode, device_type=device_type,
    )
    say(cap.describe())
    if not cap.available:
        return CompileResult(
            capabilities=caps,
            capability=cap,
            verdict=CompileVerdict.COMPILATION_UNAVAILABLE,
            reason=cap.reason or "torch.compile is unavailable in this environment",
            planned_steps=planned_steps,
            loader=result_loader,
        )

    plain = TrainingConfig()
    with preserved(model, optimizer):
        eager_step = cfg.make_step(model, optimizer, loss_fn, device, plain)
        for i in range(warmup_steps):
            eager_step(cached[i % len(cached)])
        eager_probe = probe_blocks(
            cfg.indexed(eager_step, cached),
            n_blocks=n_blocks,
            block_size=block_size,
            warmup=steady_warmup,
            label="eager",
            device_type=device_type,
            device=device,
        )

    if eager_probe.out_of_memory or eager_probe.error or not eager_probe.timings_s:
        reason = f"eager baseline measurement failed ({eager_probe.error or 'no timings'})"
        say(reason)
        return CompileResult(
            capabilities=caps,
            capability=cap,
            verdict=CompileVerdict.INSUFFICIENT_EVIDENCE,
            reason=reason,
            eager_peak_allocated_bytes=eager_probe.peak_vram_bytes,
            eager_peak_reserved_bytes=eager_probe.peak_reserved_bytes,
            planned_steps=planned_steps,
            loader=result_loader,
        )

    eager_summary = summarize(eager_probe.timings_s, label="eager")
    say(
        f"eager baseline: {eager_summary.median_s * 1000:.2f} ms/step "
        f"(MAD {eager_summary.mad_s * 1000:.2f} ms)"
    )

    with preserved(model, optimizer):
        reference, reference_error, _ = _attempt(
            cfg.capture_original, model, optimizer, loss_fn, device,
            cached[:equivalence_batches],
            warmup_steps=warmup_steps, warmup_batches=cached,
        )
    if reference is None and reference_error:
        say(f"reference capture note: {reference_error}")

    with preserved(model, optimizer):
        diagnostics = collect_compiler_diagnostics(model, cached[0][0])

    mode_list = tuple(modes) if modes is not None else (mode,)
    cand_configs = [
        CompileCandidateConfig(
            backend=backend, mode=m, fullgraph=fullgraph, dynamic=dynamic,
        )
        for m in mode_list
    ]

    cand_results: list[CompileCandidateResult] = []
    for cand in cand_configs:
        res = evaluate_compile_candidate(
            model, optimizer, loss_fn, device, cached, cand,
            eager_timings_s=eager_probe.timings_s,
            eager_peak_allocated_bytes=eager_probe.peak_vram_bytes,
            eager_peak_reserved_bytes=eager_probe.peak_reserved_bytes,
            reference=reference,
            total_device_bytes=caps.total_vram_bytes,
            safety_margin_fraction=memory_safety_margin,
            risk=risk,
            planned_steps=planned_steps,
            min_speedup=min_speedup,
            compile_warmup=compile_warmup,
            steady_warmup=steady_warmup,
            n_blocks=n_blocks,
            block_size=block_size,
            diagnostics=diagnostics,
        )
        cand_results.append(res)
        say(res.describe())

    reference = None

    accepted = [c for c in cand_results if c.verdict is CompileVerdict.USE_COMPILED]
    if accepted:
        winner = max(accepted, key=lambda c: c.speedup)
        return CompileResult(
            capabilities=caps,
            capability=cap,
            verdict=CompileVerdict.USE_COMPILED,
            reason=winner.decision.reason,
            eager_summary=eager_summary,
            eager_peak_allocated_bytes=eager_probe.peak_vram_bytes,
            eager_peak_reserved_bytes=eager_probe.peak_reserved_bytes,
            selected_config=winner.config,
            candidates=tuple(cand_results),
            planned_steps=planned_steps,
            loader=result_loader,
        )

    if cand_results and all(
        c.verdict is CompileVerdict.COMPILATION_UNAVAILABLE for c in cand_results
    ):
        final_verdict = CompileVerdict.COMPILATION_UNAVAILABLE
        final_reason = cand_results[0].decision.reason
    elif any(c.verdict is CompileVerdict.KEEP_EAGER for c in cand_results):
        final_verdict = CompileVerdict.KEEP_EAGER
        keeper = next(c for c in cand_results if c.verdict is CompileVerdict.KEEP_EAGER)
        final_reason = keeper.decision.reason
    else:
        final_verdict = CompileVerdict.INSUFFICIENT_EVIDENCE
        final_reason = (
            cand_results[0].decision.reason
            if cand_results
            else "no compilation candidates could be evaluated conclusively"
        )

    return CompileResult(
        capabilities=caps,
        capability=cap,
        verdict=final_verdict,
        reason=final_reason,
        eager_summary=eager_summary,
        eager_peak_allocated_bytes=eager_probe.peak_vram_bytes,
        eager_peak_reserved_bytes=eager_probe.peak_reserved_bytes,
        selected_config=None,
        candidates=tuple(cand_results),
        planned_steps=planned_steps,
        loader=result_loader,
    )
