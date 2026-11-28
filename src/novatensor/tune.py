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

import contextlib
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator, Sequence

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
    #: The winning configuration, or None when nothing was accepted.
    config: Any | None = None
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
    def channels_last(self) -> bool:
        return bool(self.config is not None and self.config.channels_last)

    def prepare(self, model: Any) -> Any:
        """Apply the one-off parts of the winning configuration to a model.

        Converts memory format and sets global backend flags. Call once before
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
        torch.backends.cudnn.benchmark = bool(self.config.cudnn_benchmark)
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
        if self.accepted:
            lines.append(
                f"  applying {self.winning_name}: "
                f"{self.expected_speedup:.2f}x (measured here)"
            )
        else:
            lines.append("  nothing accepted; your configuration is unchanged")
        return "\n".join(lines)


def tune(
    model: Any,
    optimizer: Any,
    loss_fn: Callable[[Any, Any], Any],
    data: Any,
    *,
    risk: Risk = Risk.BALANCED,
    planned_steps: int | None = None,
    warmup_steps: int = 20,
    measure_steps: int = 30,
    timing_warmup: int = 5,
    equivalence_batches: int = 6,
    n_batches: int = 8,
    verbose: bool = True,
) -> TuneResult:
    """Measure which optimizations help this model on this machine, and return them.

    ``data`` may be a DataLoader or any iterable of ``(inputs, targets)``
    batches; a few are materialised and reused so every trial sees identical
    data. ``planned_steps`` is the length of the real training run, used to
    decide whether an optimization with a one-off setup cost can repay it.

    The model, optimizer and RNG are restored after every trial, including
    trials that raise. Nothing about the caller's state is left modified.

    Why there is a warmup
    ---------------------
    ``warmup_steps`` real training steps are run before gradients are compared,
    inside the restore block. At random initialisation gradients are dominated
    by cancellation between large opposing terms, so numerical comparison there
    measures rounding rather than the optimization. Since `tune` is typically
    called before training starts, that is the normal case rather than an edge
    case, and skipping the warmup would make the equivalence check report "could
    not verify" for essentially every caller.
    """
    import torch

    from novatensor.adapters import configs as cfg
    from novatensor.adapters import layout
    from novatensor.adapters.configs import TrainingConfig
    from novatensor.adapters.equivalence import check_equivalence
    from novatensor.adapters.timing import fixed_batches, preserved, probe_steps

    caps = probe()
    result = TuneResult(capabilities=caps)
    device = next(model.parameters()).device
    device_type = "cuda" if caps.is_cuda else "cpu"

    def say(msg: str) -> None:
        if verbose:
            print(f"[novatensor] {msg}")

    say(caps.summary())

    batches = fixed_batches(data, n_batches)
    batches = [
        tuple(t.to(device) if hasattr(t, "to") else t for t in b)
        if isinstance(b, (list, tuple))
        else b
        for b in batches
    ]

    candidates = cfg.enumerate_configs(caps, model)
    if not candidates:
        say("no applicable optimizations on this hardware; nothing to change")
        return result
    say(f"measuring {len(candidates)} configurations")

    # ---- baseline, from a warmed-up state so it matches the candidates ----
    baseline_cfg = TrainingConfig()
    with preserved(model, optimizer):
        warm = cfg.make_step(model, optimizer, loss_fn, device, baseline_cfg)
        for i in range(warmup_steps):
            warm(batches[i % len(batches)])

        base = probe_steps(
            cfg.indexed(warm, batches),
            timing_warmup + measure_steps,
            label="fp32",
            device_type=device_type,
        )

    if base.error or not base.timings_s:
        say(f"baseline measurement failed ({base.error}); leaving your setup alone")
        return result

    base_summary = summarize(base.timings_s, label="fp32", warmup=timing_warmup)
    result.baseline_ms_per_step = base_summary.median_s * 1000
    say(f"baseline {result.baseline_ms_per_step:.2f} ms/step "
        f"(noise {base_summary.relative_dispersion:.1%})")

    # ---- candidates ----
    for cand in candidates:
        with preserved(model, optimizer):
            cfg.apply_globals(cand)
            if cand.channels_last:
                layout.apply_to_model(model)

            warm = cfg.make_step(model, optimizer, loss_fn, device, cand)
            for i in range(warmup_steps):
                warm(batches[i % len(batches)])

            eq = check_equivalence(
                model,
                optimizer,
                batches[:equivalence_batches],
                reference_step=cfg.make_step(
                    model, optimizer, loss_fn, device, baseline_cfg,
                    backward_only=True,
                ),
                candidate_step=cfg.make_step(
                    model, optimizer, loss_fn, device, cand,
                    backward_only=True, manual_scale=cand.equiv_scale,
                ),
                grad_scale=cand.equiv_scale,
                deviation_floor=cand.deviation_floor,
            )

        with preserved(model, optimizer):
            cfg.apply_globals(cand)
            if cand.channels_last:
                layout.apply_to_model(model)

            warm = cfg.make_step(model, optimizer, loss_fn, device, baseline_cfg)
            for i in range(warmup_steps):
                warm(batches[i % len(batches)])

            scaler = cand.make_scaler(device_type)
            res = probe_steps(
                cfg.indexed(
                    cfg.make_step(
                        model, optimizer, loss_fn, device, cand, scaler=scaler
                    ),
                    batches,
                ),
                timing_warmup + measure_steps,
                label=cand.name,
                device_type=device_type,
            )

        if res.out_of_memory:
            result.trials.append(Trial(
                name=cand.name,
                decision=Decision(False, "rejected: ran out of GPU memory"),
                note=f"after {res.steps_completed} steps",
            ))
            say(result.trials[-1].describe())
            continue
        if res.error or not res.timings_s:
            result.trials.append(Trial(
                name=cand.name,
                decision=Decision(False, f"rejected: failed to run ({res.error})"),
            ))
            say(result.trials[-1].describe())
            continue

        steady = compare(
            base.timings_s, res.timings_s,
            baseline_label="fp32", candidate_label=cand.name,
            warmup=timing_warmup,
        )
        wall = compare_wall_clock(base.timings_s, res.timings_s, warmup=timing_warmup)
        decision = should_accept(steady, wall, eq, risk, planned_steps=planned_steps)

        trial = Trial(
            name=cand.name, decision=decision, steady=steady, wall=wall,
            equivalence=eq, peak_vram_bytes=res.peak_vram_bytes,
        )
        result.trials.append(trial)
        say(trial.describe())

    # ---- pick the fastest accepted configuration ----
    winners = [
        (t, c) for t in result.accepted
        for c in candidates if c.name == t.name
    ]
    if winners:
        best_trial, best_cand = max(
            winners, key=lambda tc: tc[0].steady.speedup if tc[0].steady else 0.0
        )
        result.config = best_cand
        if best_cand.amp is not None:
            result._autocast_dtype = best_cand.amp.dtype()
            result._scaler = best_cand.make_scaler(device_type)
        say(f"applying {best_cand.name} "
            f"({best_trial.steady.speedup:.2f}x measured here)")
    else:
        say("nothing accepted; your configuration is unchanged")

    return result
