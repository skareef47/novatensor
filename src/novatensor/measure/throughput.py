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


"""Comparing configurations that process different numbers of samples per step.

Every other measurement in this package compares per-step times, which is valid
only while the step does the same amount of work. Batch size breaks that: a
larger batch takes longer per step and may still finish an epoch sooner.

The fix is to divide each step time by its batch size. Seconds-per-sample is
comparable across batch sizes, and it feeds the existing bootstrap comparison
unchanged -- so confidence intervals, the refusal to report indistinguishable
results, and the noise gating all carry over rather than being reimplemented.

Why batch size is reported rather than applied
----------------------------------------------
Mixed precision and memory layout compute the same function; only the arithmetic
precision differs, and training dynamics are untouched. Batch size is not like
that. Doubling it halves the number of optimizer updates per epoch, changes the
gradient noise scale, and effectively rescales the learning rate. The resulting
model is genuinely different, and no throughput measurement can tell you whether
it is as good.

So this module quantifies what throughput is available and leaves the decision
to the user, who knows whether their learning-rate schedule can absorb it.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class BatchResult:
    """Throughput measured at one batch size."""

    batch_size: int
    #: Per-step seconds, one entry per timing block.
    step_times_s: tuple[float, ...]
    peak_vram_bytes: int = 0
    out_of_memory: bool = False
    error: str | None = None
    peak_reserved_bytes: int = 0
    total_device_bytes: int = 0

    @property
    def ok(self) -> bool:
        return not self.out_of_memory and self.error is None and bool(
            self.step_times_s
        )

    def fits_safety_margin(self, safety_margin_fraction: float = 0.10) -> bool:
        """True if this batch size ran cleanly within the VRAM safety margin."""
        if not self.ok:
            return False
        if self.total_device_bytes <= 0:
            return True
        observed = max(self.peak_vram_bytes, self.peak_reserved_bytes)
        return observed <= self.total_device_bytes * (1.0 - safety_margin_fraction)

    @property
    def per_sample_s(self) -> tuple[float, ...]:
        """Step times divided by batch size: the comparable quantity."""
        return tuple(t / self.batch_size for t in self.step_times_s)

    @property
    def samples_per_second(self) -> float:
        if not self.step_times_s:
            return 0.0
        ordered = sorted(self.per_sample_s)
        mid = len(ordered) // 2
        median = (
            ordered[mid]
            if len(ordered) % 2
            else (ordered[mid - 1] + ordered[mid]) / 2.0
        )
        return 1.0 / median if median > 0 else 0.0

    @property
    def peak_vram_gb(self) -> float:
        return self.peak_vram_bytes / 1024**3


@dataclass(frozen=True)
class BatchSizeFinding:
    """What batch sizes were measurable, and what changing one would mean."""

    current: int
    results: list[BatchResult] = field(default_factory=list)
    #: Best measurable batch size by throughput, which may be the current one.
    best: int = 0
    #: Throughput ratio of `best` over `current`, in samples per second.
    speedup: float = 1.0
    largest_that_fit: int = 0
    #: Batch sizes whose comparison against the current one could not support a
    #: verdict. Tracked separately because "nothing was better" and "nothing
    #: could be judged" are different claims, and conflating them lets a broken
    #: search report success. An earlier version collected too few timing blocks
    #: for the comparison to be possible at all, and reported the current batch
    #: size as optimal every time -- including when a measured size was 17%
    #: faster.
    unreliable: tuple[int, ...] = field(default_factory=tuple)
    notes: tuple[str, ...] = field(default_factory=tuple)
    safe_best: int = 0
    safety_margin_fraction: float = 0.10

    @property
    def could_compare(self) -> bool:
        """Whether any candidate was actually judged against the current size."""
        usable = [r.batch_size for r in self.results if r.ok]
        judged = [b for b in usable if b != self.current and b not in self.unreliable]
        return bool(judged)

    @property
    def worth_changing(self) -> bool:
        return self.best != self.current and self.speedup > 1.05

    @property
    def semantic_warning(self) -> str:
        """Why this is not applied automatically.

        Note the direction carefully: a *larger* batch means *fewer* optimizer
        updates per epoch, and a smaller batch means more. An earlier version
        had this inverted, which would have told the user to rescale their
        learning rate the wrong way -- an error no timing measurement could
        catch, since the throughput figures were correct and only the prose was
        wrong.
        """
        if not self.worth_changing:
            return ""
        ratio = self.best / self.current
        larger = ratio > 1.0
        factor = ratio if larger else 1.0 / ratio
        updates = (
            f"divides the number of optimizer updates per epoch by {factor:.0f}"
            if larger
            else f"multiplies the number of optimizer updates per epoch by "
                 f"{factor:.0f}"
        )
        lr_hint = (
            f" A common starting point is to scale the learning rate "
            f"{'up' if larger else 'down'} by about {factor:.0f}x, or by "
            f"sqrt({factor:.0f}) if you prefer the more conservative rule."
        )
        return (
            f"Changing batch size from {self.current} to {self.best} is not a "
            f"transparent optimization. It {updates} and changes the gradient "
            f"noise scale, so the learning rate and gradient accumulation usually "
            f"need rescaling.{lr_hint} "
            f"Throughput says nothing about whether the resulting model is as "
            f"good, so NovaTensor reports this rather than applying it."
        )

    @property
    def memory_safe_recommendation(self) -> str:
        """Guidance on choosing a memory-safe batch size without altering user config."""
        target = self.safe_best or self.best or self.largest_that_fit
        if target <= 0:
            return (
                f"No tested batch size fit safely within the {self.safety_margin_fraction:.0%} "
                f"VRAM margin."
            )
        if target == self.current:
            return (
                f"Current batch size {self.current} already fits within the "
                f"{self.safety_margin_fraction:.0%} VRAM safety margin."
            )
        return (
            f"Safe batch size within {self.safety_margin_fraction:.0%} VRAM margin: "
            f"{target} (vs current {self.current}). Changing batch size alters "
            f"optimization dynamics and may require adjusting gradient accumulation "
            f"steps or learning rate."
        )

    def describe(self) -> str:
        if not self.results:
            return f"batch size {self.current}: nothing measurable"
        lines = []
        for r in sorted(self.results, key=lambda x: x.batch_size):
            if r.out_of_memory:
                lines.append(f"  {r.batch_size:>5}: out of memory")
            elif r.error:
                lines.append(f"  {r.batch_size:>5}: {r.error[:48]}")
            else:
                mark = " <- current" if r.batch_size == self.current else ""
                best = " <- best" if r.batch_size == self.best else ""
                lines.append(
                    f"  {r.batch_size:>5}: {r.samples_per_second:8.0f} samples/s, "
                    f"{r.peak_vram_gb:.2f} GB{mark}{best}"
                )
        if self.unreliable:
            lines.append(
                f"  could not judge: "
                f"{', '.join(str(b) for b in self.unreliable)} "
                f"(timings too few or too noisy to compare)"
            )
        if self.worth_changing:
            lines.append(
                f"  best throughput at {self.best} "
                f"({self.speedup:.2f}x samples/s vs {self.current})"
            )
        elif not self.could_compare:
            lines.append(
                f"  no verdict: nothing could be compared against your current "
                f"batch size of {self.current}, so this says nothing about "
                f"whether a better one exists"
            )
        else:
            lines.append(
                f"  your current batch size of {self.current} is already at or "
                f"near the best measurable throughput"
            )
        return "\n".join(lines)


def candidate_sizes(
    current: int, *, max_multiple: int = 8, min_size: int = 1
) -> list[int]:
    """Batch sizes worth measuring around ``current``.

    A geometric ladder, because throughput responds to batch size roughly
    logarithmically: the step from 32 to 64 matters far more than 480 to 512.
    Both directions are included -- a smaller batch sometimes wins on a memory
    constrained GPU, where a large one spills into slower allocation paths.
    """
    if current < 1:
        raise ValueError("current batch size must be >= 1")
    sizes = {current}
    size = current
    while size // 2 >= min_size and size // 2 >= current // 4:
        size //= 2
        sizes.add(size)
    size = current
    while size * 2 <= current * max_multiple:
        size *= 2
        sizes.add(size)
    return sorted(s for s in sizes if s >= min_size)


def bounded_candidate_sizes(
    current: int,
    *,
    min_batch_size: int = 1,
    max_batch_size: int | None = None,
    max_multiple: int = 8,
) -> list[int]:
    """Generate candidate batch sizes clamped to ``[min_batch_size, max_batch_size]``."""
    if min_batch_size < 1:
        raise ValueError("min_batch_size must be >= 1")
    if max_batch_size is not None and max_batch_size < min_batch_size:
        raise ValueError("max_batch_size must be >= min_batch_size")
    raw = set(candidate_sizes(current, max_multiple=max_multiple, min_size=min_batch_size))
    raw.add(min_batch_size)
    if max_batch_size is not None:
        raw.add(max_batch_size)
    return sorted(
        s for s in raw
        if s >= min_batch_size and (max_batch_size is None or s <= max_batch_size)
    )


def summarize_batch_search(
    current: int,
    results: list[BatchResult],
    *,
    min_gain: float = 1.05,
    safety_margin_fraction: float = 0.10,
) -> BatchSizeFinding:
    """Pick the best batch size from measured results, with significance.

    Throughput is compared on seconds-per-sample through the same bootstrap
    machinery as every other comparison in this package, so a difference that
    the data cannot support is reported as no difference rather than as a win.
    Without that gate, the largest batch that fits almost always appears to win
    by a percent or two of noise.
    """
    from novatensor.measure.stats import compare

    usable = [r for r in results if r.ok]
    oom = [r for r in results if r.out_of_memory]
    notes: list[str] = []
    if oom:
        notes.append(
            f"out of memory at {', '.join(str(r.batch_size) for r in sorted(oom, key=lambda x: x.batch_size))}"
        )

    largest = max((r.batch_size for r in usable), default=0)
    baseline = next((r for r in usable if r.batch_size == current), None)
    if baseline is None:
        notes.append(
            f"the current batch size ({current}) could not be measured, so "
            f"there is nothing to compare against"
        )
        return BatchSizeFinding(
            current=current, results=results, best=current,
            largest_that_fit=largest, notes=tuple(notes),
        )

    from novatensor.measure.stats import Verdict

    best, best_gain = current, 1.0
    unreliable: list[int] = []
    for r in usable:
        if r.batch_size == current:
            continue
        try:
            verdict = compare(
                baseline.per_sample_s, r.per_sample_s,
                baseline_label=f"batch {current}",
                candidate_label=f"batch {r.batch_size}",
            )
        except ValueError:
            unreliable.append(r.batch_size)
            continue
        if verdict.verdict is Verdict.UNRELIABLE:
            unreliable.append(r.batch_size)
            continue
        if verdict.is_improvement and verdict.speedup > max(best_gain, min_gain):
            best, best_gain = r.batch_size, verdict.speedup

    if unreliable and len(unreliable) == len([r for r in usable
                                             if r.batch_size != current]):
        notes.append(
            "no candidate could be compared against the current batch size; "
            "collect more timing blocks per trial before trusting this search"
        )

    safe_usable = [r for r in usable if r.fits_safety_margin(safety_margin_fraction)]
    if safe_usable:
        if any(r.batch_size == best for r in safe_usable):
            safe_best = best
        else:
            safe_best = max(safe_usable, key=lambda r: r.samples_per_second).batch_size
    else:
        safe_best = 0

    return BatchSizeFinding(
        current=current, results=results, best=best, speedup=best_gain,
        largest_that_fit=largest, unreliable=tuple(sorted(unreliable)),
        notes=tuple(notes), safe_best=safe_best,
        safety_margin_fraction=safety_margin_fraction,
    )
