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


"""Robust timing statistics.

This module is intentionally free of any PyTorch dependency. It operates on
plain sequences of floats (seconds), which means the correctness of every
speedup claim NovaTensor makes can be unit-tested on a machine with no GPU.

Design notes
------------
Timing noise is *one-sided*: OS scheduling, thermal throttling and GPU clock
transitions can only ever make an iteration slower than the hardware's best
case, never faster. Measured iteration times are therefore right-skewed with
long tails, so we use the median (location) and the scaled median absolute
deviation (dispersion) rather than mean/stdev, which a single 3x outlier drags
badly.

A speedup is reported only when a bootstrap confidence interval on the ratio of
medians excludes 1.0. Otherwise the verdict is INDISTINGUISHABLE. This is how
the project rule "never claim speedups without experimental evidence" is
enforced mechanically rather than by good intentions.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Sequence

import numpy as np

# Scale factor making MAD comparable to the standard deviation for normally
# distributed data: 1 / Phi^-1(0.75).
_MAD_TO_SIGMA = 1.4826


class Verdict(str, Enum):
    """Outcome of comparing a candidate configuration against a baseline."""

    FASTER = "faster"
    SLOWER = "slower"
    INDISTINGUISHABLE = "indistinguishable"
    #: Measurements were too few or too noisy to support any verdict at all.
    UNRELIABLE = "unreliable"


@dataclass(frozen=True)
class Summary:
    """Outlier-robust summary of one configuration's iteration timings."""

    label: str
    n: int
    median_s: float
    mad_s: float
    p05_s: float
    p95_s: float
    min_s: float
    warmup_discarded: int = 0

    @property
    def relative_dispersion(self) -> float:
        """Robust analogue of the coefficient of variation (MAD / median).

        Values above roughly 0.10 mean the machine was too noisy during the run
        for small differences to be detectable at all.
        """
        if self.median_s <= 0.0:
            return float("inf")
        return self.mad_s / self.median_s


@dataclass(frozen=True)
class Comparison:
    """Result of an A/B timing comparison, with an explicit honesty gate."""

    baseline: Summary
    candidate: Summary
    #: Point estimate: baseline median / candidate median. >1 means faster.
    speedup: float
    #: Bootstrap confidence interval on that ratio.
    ci_low: float
    ci_high: float
    confidence: float
    verdict: Verdict
    notes: tuple[str, ...] = field(default_factory=tuple)

    @property
    def is_improvement(self) -> bool:
        return self.verdict is Verdict.FASTER

    def describe(self) -> str:
        """One-line human-readable result safe to print in a report."""
        if self.verdict is Verdict.UNRELIABLE:
            return (
                f"{self.candidate.label}: measurement unreliable "
                f"({'; '.join(self.notes) or 'insufficient data'})"
            )
        if self.verdict is Verdict.INDISTINGUISHABLE:
            return (
                f"{self.candidate.label}: no measurable difference "
                f"({self.speedup:.3f}x, {self.confidence:.0%} CI "
                f"[{self.ci_low:.3f}, {self.ci_high:.3f}] includes 1.0)"
            )
        direction = "faster" if self.verdict is Verdict.FASTER else "SLOWER"
        return (
            f"{self.candidate.label}: {self.speedup:.3f}x {direction} "
            f"({self.confidence:.0%} CI [{self.ci_low:.3f}, {self.ci_high:.3f}])"
        )


def drop_warmup(timings_s: Sequence[float], warmup: int) -> list[float]:
    """Discard the first ``warmup`` iterations.

    The first iterations of any GPU workload include one-off costs that are not
    representative of steady state: lazy CUDA context creation, cuDNN autotuning
    for a new shape, allocator growth and (with torch.compile) the entire
    compilation. Leaving them in makes a slow configuration look catastrophic
    and a compiled configuration look useless.
    """
    if warmup < 0:
        raise ValueError("warmup must be >= 0")
    return list(timings_s[warmup:])


def summarize(
    timings_s: Sequence[float],
    label: str = "config",
    warmup: int = 0,
) -> Summary:
    """Build a robust :class:`Summary` from raw per-iteration timings."""
    kept = drop_warmup(timings_s, warmup)
    arr = np.asarray(kept, dtype=np.float64)

    if arr.size == 0:
        raise ValueError(
            f"no timings left for {label!r} after discarding {warmup} warmup iterations"
        )
    if np.any(arr <= 0.0):
        raise ValueError(f"non-positive timing recorded for {label!r}; clock is unusable")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"non-finite timing recorded for {label!r}")

    median = float(np.median(arr))
    mad = float(_MAD_TO_SIGMA * np.median(np.abs(arr - median)))
    return Summary(
        label=label,
        n=int(arr.size),
        median_s=median,
        mad_s=mad,
        p05_s=float(np.percentile(arr, 5)),
        p95_s=float(np.percentile(arr, 95)),
        min_s=float(arr.min()),
        warmup_discarded=warmup,
    )


def compare(
    baseline_s: Sequence[float],
    candidate_s: Sequence[float],
    *,
    baseline_label: str = "baseline",
    candidate_label: str = "candidate",
    warmup: int = 0,
    confidence: float = 0.95,
    n_boot: int = 10_000,
    min_samples: int = 10,
    max_relative_dispersion: float = 0.25,
    seed: int | None = 0,
) -> Comparison:
    """Compare two timing samples and return an evidence-gated verdict.

    The speedup is the ratio of medians, and its uncertainty is estimated by
    bootstrapping: each sample is resampled with replacement many times and the
    ratio recomputed, giving an empirical distribution of the ratio. A
    percentile interval on that distribution tells us the range of speedups
    consistent with the data.

    Crucially, if that interval straddles 1.0 we report
    :attr:`Verdict.INDISTINGUISHABLE` rather than the point estimate. A measured
    "1.03x" whose interval runs from 0.95 to 1.11 is not a 3% win; it is noise,
    and reporting it as a win is how benchmark suites start lying.
    """
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be in (0, 1)")
    if n_boot < 1000:
        raise ValueError("n_boot < 1000 gives unstable interval endpoints")

    base = summarize(baseline_s, label=baseline_label, warmup=warmup)
    cand = summarize(candidate_s, label=candidate_label, warmup=warmup)

    notes: list[str] = []
    if base.n < min_samples or cand.n < min_samples:
        notes.append(
            f"need >= {min_samples} post-warmup iterations per configuration "
            f"(got {base.n} and {cand.n})"
        )
    if base.relative_dispersion > max_relative_dispersion:
        notes.append(
            f"{base.label} timings too noisy "
            f"(MAD/median = {base.relative_dispersion:.2f})"
        )
    if cand.relative_dispersion > max_relative_dispersion:
        notes.append(
            f"{cand.label} timings too noisy "
            f"(MAD/median = {cand.relative_dispersion:.2f})"
        )

    point = base.median_s / cand.median_s

    if notes:
        return Comparison(
            baseline=base,
            candidate=cand,
            speedup=point,
            ci_low=float("nan"),
            ci_high=float("nan"),
            confidence=confidence,
            verdict=Verdict.UNRELIABLE,
            notes=tuple(notes),
        )

    rng = np.random.default_rng(seed)
    b = np.asarray(drop_warmup(baseline_s, warmup), dtype=np.float64)
    c = np.asarray(drop_warmup(candidate_s, warmup), dtype=np.float64)

    # Vectorised bootstrap: (n_boot, n) index matrices in one shot.
    b_boot = np.median(rng.choice(b, size=(n_boot, b.size), replace=True), axis=1)
    c_boot = np.median(rng.choice(c, size=(n_boot, c.size), replace=True), axis=1)
    ratios = b_boot / c_boot

    alpha = (1.0 - confidence) / 2.0
    lo = float(np.quantile(ratios, alpha))
    hi = float(np.quantile(ratios, 1.0 - alpha))

    if lo > 1.0:
        verdict = Verdict.FASTER
    elif hi < 1.0:
        verdict = Verdict.SLOWER
    else:
        verdict = Verdict.INDISTINGUISHABLE

    return Comparison(
        baseline=base,
        candidate=cand,
        speedup=point,
        ci_low=lo,
        ci_high=hi,
        confidence=confidence,
        verdict=verdict,
        notes=(),
    )

@dataclass(frozen=True)
class WallClockComparison:
    """Amortised comparison over a whole run, warmup costs included.

    :func:`compare` answers "is each step faster once things settle?". That is
    the right question when deciding whether an optimization works, but it is
    not the question the user asked, which is "did my training finish sooner?".

    One-off costs -- torch.compile tracing, cuDNN autotuning, worker process
    startup -- are deliberately excluded from the steady-state median. Over a
    short run they dominate, so an optimization can be genuinely faster per step
    and still lose on wall clock. A 40-step run with a 12 s compile is the
    classic case. This dataclass keeps that distinction visible instead of
    letting the flattering number stand alone.
    """

    baseline_total_s: float
    candidate_total_s: float
    speedup: float
    overhead_s: float
    #: Steps after which the per-step win repays the one-off cost; None if never.
    breakeven_steps: int | None

    @property
    def is_improvement(self) -> bool:
        return self.speedup > 1.0

    def describe(self) -> str:
        verb = "faster" if self.is_improvement else "SLOWER"
        base = (
            f"wall clock {self.speedup:.3f}x {verb} "
            f"({self.baseline_total_s:.2f}s -> {self.candidate_total_s:.2f}s)"
        )
        if self.overhead_s > 0.0:
            if self.breakeven_steps is None:
                return f"{base}; {self.overhead_s:.2f}s one-off cost never repaid"
            return (
                f"{base}; {self.overhead_s:.2f}s one-off cost, "
                f"breaks even after {self.breakeven_steps} steps"
            )
        return base


def compare_wall_clock(
    baseline_s: Sequence[float],
    candidate_s: Sequence[float],
    *,
    warmup: int = 0,
) -> WallClockComparison:
    """Compare total elapsed time for the runs as actually executed.

    ``warmup`` is used only to locate the one-off cost, never to hide it: every
    recorded iteration counts towards both totals.
    """
    b = np.asarray(list(baseline_s), dtype=np.float64)
    c = np.asarray(list(candidate_s), dtype=np.float64)
    if b.size == 0 or c.size == 0:
        raise ValueError("both runs must contain at least one iteration")

    b_total = float(b.sum())
    c_total = float(c.sum())

    # One-off cost: how much the candidate's warmup iterations exceeded its own
    # steady-state rate. Clamped at zero so a quiet warmup is not credited.
    steady = c[warmup:] if c.size > warmup else c
    steady_median = float(np.median(steady))
    raw_overhead = float(max(0.0, c[:warmup].sum() - warmup * steady_median))

    # Noise floor: ordinary jitter makes the first iterations differ from the
    # median by microseconds, which is not a startup cost and must not be
    # reported as one. Anything smaller than a quarter of a single step is
    # indistinguishable from jitter at this timescale.
    overhead = raw_overhead if raw_overhead > 0.25 * steady_median else 0.0

    b_steady = float(np.median(b[warmup:] if b.size > warmup else b))
    per_step_gain = b_steady - steady_median
    if per_step_gain > 0.0 and overhead > 0.0:
        breakeven: int | None = int(np.ceil(overhead / per_step_gain))
    elif overhead > 0.0:
        breakeven = None  # candidate is not faster per step, so it never repays
    else:
        breakeven = 0

    return WallClockComparison(
        baseline_total_s=b_total,
        candidate_total_s=c_total,
        speedup=b_total / c_total,
        overhead_s=overhead,
        breakeven_steps=breakeven,
    )
