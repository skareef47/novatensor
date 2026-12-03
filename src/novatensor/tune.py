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
from novatensor.measure import Comparison, WallClockComparison, compare, compare_wall_clock, summarize
from novatensor.policy import Decision, EquivalenceCheck, Risk, should_accept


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
    _autocast_dtype: Any | None = None
    _scaler: Any | None = None

    @property
    def accepted(self) -> list[Trial]:
        return [t for t in self.trials if t.accepted]

    @property
    def expected_speedup(self) -> float:
        """Combined speedup of the accepted optimizations, as measured.

        Only the best accepted precision candidate contributes, since the
        candidates are alternatives rather than additive. Where genuinely
        independent optimizations are added later, this is where their measured
        product belongs -- and it should remain a product of *measured* values,
        never of assumed ones.
        """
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

        from novatensor.adapters import layout

        if self.config.channels_last:
            layout.apply_to_model(model)
        # Enable only. A winner that did not need the flag says nothing about it,
        # so a user who already turned it on keeps it.
        if self.config.cudnn_benchmark:
            torch.backends.cudnn.benchmark = True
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
        if self._scaler is None:
            loss.backward()
        else:
            self._scaler.scale(loss).backward()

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
    if compute_probe.error or not compute_probe.timings_s:
        say(f"baseline measurement failed ({compute_probe.error}); "
            "leaving your setup alone")
        return result
    compute_s = summarize(compute_probe.timings_s, label="compute").median_s

    can_tune_loader = tune_loader and _is_dataloader(data)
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
        result.baseline_ms_per_step = compute_s * 1000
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
    candidates = cfg.enumerate_configs(
        caps, model,
        include_cudnn_benchmark=not bool(torch.backends.cudnn.benchmark),
    )
    if not candidates:
        say("no compute optimizations apply on this hardware")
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

    def reject(cand: TrainingConfig, error: str | None, oom: bool) -> None:
        """Record a candidate that could not be measured, and free its memory."""
        reason = (
            "rejected: ran out of GPU memory" if oom
            else f"rejected: failed to run ({error})"
        )
        result.trials.append(Trial(name=cand.name, decision=Decision(False, reason)))
        say(result.trials[-1].describe())
        # Only now: the failed call's traceback, which pins its tensors, is gone.
        with released_memory(device_type):
            pass

    for cand in candidates:
        if reference is None:
            # Without the original's gradients no candidate can be verified, and
            # "could not check" must never be allowed to read as "no difference".
            result.trials.append(Trial(name=cand.name, decision=Decision(
                False,
                "rejected: could not verify -- your original configuration's "
                f"reference gradients could not be computed ({reference_error})",
            )))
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
            if can_tune_loader:
                t, res_error, res_oom = _attempt(
                    _time_through_loader,
                    model, optimizer, loss_fn, best_loader, device, cand,
                )
                peak = 0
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
                res_error, res_oom, peak = (
                    probe_res.error, probe_res.out_of_memory,
                    probe_res.peak_vram_bytes,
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

        if res_oom or res_error or not t:
            reject(cand, res_error, res_oom)
            continue

        steady = compare(best_t, t, baseline_label="tuned",
                         candidate_label=cand.name, warmup=0)
        wall = compare_wall_clock(best_t, t)
        decision = should_accept(steady, wall, eq, risk, planned_steps=planned_steps)
        trial = Trial(name=cand.name, decision=decision, steady=steady,
                      wall=wall, equivalence=eq, peak_vram_bytes=peak)
        result.trials.append(trial)
        say(trial.describe())

        if not isolated.error and isolated.timings_s:
            iso = compare(
                compute_probe.timings_s, isolated.timings_s,
                baseline_label="fp32 compute", candidate_label=cand.name,
            )
            if iso.is_improvement:
                result.isolated_compute_speedup = max(
                    result.isolated_compute_speedup, iso.speedup
                )

    reference = None  # free its snapshot before anything else is reported

    winners = [
        (t, c) for t in result.accepted for c in candidates if c.name == t.name
    ]
    if winners:
        best_trial, best_cand = max(
            winners, key=lambda tc: tc[0].steady.speedup if tc[0].steady else 0.0
        )
        result.config = best_cand
        if best_cand.amp is not None:
            result._autocast_dtype = best_cand.amp.dtype()
            result._scaler = best_cand.make_scaler(device_type)
        say(f"compute: {best_cand.name} "
            f"({best_trial.steady.speedup:.2f}x on the tuned loader)")
    else:
        say("compute: nothing accepted")

    say(f"total {result.total_speedup:.2f}x vs your original configuration")
    return result
