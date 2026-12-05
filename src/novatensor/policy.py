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


"""Acceptance policy: deciding whether a candidate optimization is kept.

Every optimization NovaTensor tries produces three pieces of evidence:

1. a steady-state timing comparison  (did each step get faster?)
2. a wall-clock comparison           (did this run finish sooner?)
3. a numerical equivalence check     (did the model's maths change?)

This module turns that evidence into a keep/reject decision. It is deliberately
free of PyTorch so the policy can be unit-tested exhaustively without a GPU --
which matters, because this is the module that decides whether a user's training
run is allowed to be altered.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum

from novatensor.measure.compile import CompileVerdict, estimate_payback_steps
from novatensor.measure.stats import Comparison, Verdict, WallClockComparison


class Risk(str, Enum):
    """How much numerical deviation the user is willing to trade for speed."""

    #: Bit-level caution. Reject anything that perturbs gradients measurably.
    #: Appropriate for research runs where a result must be reproducible.
    CONSERVATIVE = "conservative"
    #: The sensible default: accept deviations consistent with mixed precision.
    BALANCED = "balanced"
    #: Accept anything that trains, for throughput-bound experimentation.
    AGGRESSIVE = "aggressive"


@dataclass(frozen=True)
class EquivalenceCheck:
    """Result of comparing gradients before and after an optimization.

    The primary measure is ``direction_deviation``: one minus the cosine
    similarity between the FP32 gradient vector and the candidate's, taken over
    all parameters concatenated. Direction is what determines where training
    goes; a single small gradient element flipping sign from rounding does not
    matter, whereas the update vector rotating does.

    Max elementwise deviation was tried first and abandoned. At random
    initialisation, gradients are dominated by catastrophic cancellation --
    large opposing terms summing to near zero -- so elementwise relative error
    explodes while conveying nothing about whether training would converge. It
    is retained below as a diagnostic only.
    """

    #: 1 - cosine similarity of the global gradient vector. 0 is identical
    #: direction, 1 is orthogonal. Reference points measured on an RTX 3050:
    #:   ~1e-7  float32 round-off
    #:   ~1e-5  bf16 autocast on a converging model
    #:   ~1e-1  structurally broken
    direction_deviation: float
    #: ||candidate|| / ||reference||. Far from 1.0 means the step size changed
    #: even where the direction held, which alters the effective learning rate.
    norm_ratio: float
    #: True if any gradient or loss became NaN or Inf under the optimization.
    produced_non_finite: bool
    #: Number of batches successfully compared. Few batches means weak evidence.
    batches_compared: int
    #: Diagnostic only: largest elementwise relative deviation seen.
    max_elementwise_deviation: float = 0.0
    #: True if the *original* configuration's own gradients were NaN or Inf, so
    #: there was nothing trustworthy to compare against. This is "could not
    #: verify", not a fault of the candidate: it is reported separately from
    #: ``produced_non_finite``. Defaults to False so existing callers are unchanged.
    reference_non_finite: bool = False
    #: Batches skipped because the GradScaler was still calibrating its scale.
    #: Expected to be non-zero on the first FP16 batches and is not a fault.
    scaler_overflow_batches: int = 0
    #: L2 norm of the reference gradient vector, and of the parameters.
    #: Their ratio says whether the comparison was even meaningful: at
    #: convergence gradients approach zero and any direction comparison is
    #: dominated by rounding, exactly as at random initialisation it is
    #: dominated by cancellation. Both make the measurement, not the
    #: optimization, the thing being observed.
    reference_grad_norm: float = 1.0
    param_norm: float = 1.0
    #: Direction deviation attributable to the candidate precision's mantissa
    #: alone, i.e. the best any correct implementation could achieve. Set by the
    #: adapter that knows the dtype; 0.0 means the optimization is not expected
    #: to change precision at all.
    expected_deviation_floor: float = 0.0

    @property
    def deviation_over_floor(self) -> float:
        """How many times worse than the format's own precision limit.

        Near 1.0 means the deviation is entirely explained by the requested
        precision. Large values mean something beyond rounding is happening.
        """
        if self.expected_deviation_floor <= 0.0:
            return float("inf") if self.direction_deviation > 0 else 1.0
        return self.direction_deviation / self.expected_deviation_floor

    @property
    def gradient_to_param_ratio(self) -> float:
        if self.param_norm <= 0.0:
            return 0.0
        return self.reference_grad_norm / self.param_norm

    @property
    def is_well_conditioned(self) -> bool:
        """True when gradients are large enough for the comparison to mean something.

        Below roughly 1e-6 of the parameter scale, the gradient vector is small
        enough that float32 rounding alone rotates it by more than any
        optimization would, so a measured deviation says nothing.
        """
        return self.gradient_to_param_ratio >= 1e-6

    @property
    def is_bitwise_identical(self) -> bool:
        """True only if batches were actually compared and every one matched.

        A check that compared nothing (``batches_compared == 0``) or whose
        reference was unusable carries the dataclass defaults -- zero deviation,
        unit norm ratio -- which are indistinguishable from a perfect match
        unless the evidence behind them is checked too.
        """
        return (
            self.batches_compared > 0
            and not self.reference_non_finite
            and not self.produced_non_finite
            and self.direction_deviation == 0.0
            and self.norm_ratio == 1.0
        )


@dataclass(frozen=True)
class Decision:
    """The outcome of applying policy to one optimization's evidence."""

    accept: bool
    reason: str

    def __bool__(self) -> bool:  # lets callers write `if decision:`
        return self.accept


# Absolute direction-deviation tolerances, as 1 - cosine similarity.
#
# CONSERVATIVE is absolute and deliberately unreachable by any reduced
# precision: that risk level means bit-level reproducibility, so declining all
# mixed precision is the correct behaviour rather than an oversight.
TOLERANCE: dict[Risk, float] = {
    Risk.CONSERVATIVE: 1e-6,
    Risk.BALANCED: 1e-3,
    Risk.AGGRESSIVE: 1e-1,
}

#: Above CONSERVATIVE, a candidate is judged against its *own* format's
#: precision limit rather than a fixed number, because a fixed number cannot be
#: fair to two formats at once.
#:
#: Measured on an RTX 3050: bf16 (8 significant bits, floor 2**-8 = 3.9e-3) showed
#: 6.2e-3, about 1.6x its floor; fp16 (11 significant bits, floor 2**-11 = 4.9e-4)
#: showed 7.8e-4, also about 1.6x. Both are healthy. A fixed 1e-3 limit admitted fp16 and
#: made bf16 impossible to accept at any threshold -- which was a mis-calibration
#: of the gate, not a finding about bf16.
FLOOR_MULTIPLE: dict[Risk, float] = {
    Risk.BALANCED: 5.0,
    Risk.AGGRESSIVE: 50.0,
}


def deviation_limit(risk: Risk, floor: float) -> float:
    """Largest direction deviation acceptable at this risk for this format.

    CONSERVATIVE ignores the floor entirely: changing numerics at all is the
    thing it refuses. Other levels take whichever is more permissive, the
    absolute limit or a multiple of what the format can achieve, so a coarse
    format is not punished for being coarse.
    """
    absolute = TOLERANCE[risk]
    if risk is Risk.CONSERVATIVE or floor <= 0.0:
        return absolute
    return max(absolute, floor * FLOOR_MULTIPLE[risk])

#: How far ||candidate|| / ||reference|| may stray from 1.0 before the effective
#: learning rate is considered changed. Loose at aggressive, since a scaled-down
#: gradient merely trains more slowly rather than incorrectly.
NORM_RATIO_TOLERANCE: dict[Risk, float] = {
    Risk.CONSERVATIVE: 0.001,
    Risk.BALANCED: 0.05,
    Risk.AGGRESSIVE: 0.50,
}

#: An optimization must beat this to be worth its complexity and risk.
MIN_WORTHWHILE_SPEEDUP = 1.02

#: Below this many compared batches, equivalence evidence is too thin to trust.
MIN_EQUIVALENCE_BATCHES = 3


def _check_equivalence(equivalence: EquivalenceCheck, risk: Risk) -> Decision | None:
    """Return a rejecting Decision if equivalence checks fail, or None if they pass."""
    tolerance = deviation_limit(risk, equivalence.expected_deviation_floor)

    # 0. If the reference itself is NaN/Inf there is nothing to compare against.
    if equivalence.reference_non_finite:
        return Decision(
            False,
            "rejected: could not verify -- your original configuration's own "
            "gradients are NaN or Inf, so there is nothing to compare against; "
            "fix the original training run first",
        )

    # 1. Correctness is not tradeable. A NaN or Inf gradient means the run is
    #    already dead; no measured speedup can offset that.
    if equivalence.produced_non_finite:
        return Decision(
            False,
            "rejected: produced NaN or Inf gradients, which would corrupt training",
        )

    # 1b. A deviation or norm ratio that is itself NaN/Inf measures nothing.
    if not (
        math.isfinite(equivalence.direction_deviation)
        and math.isfinite(equivalence.norm_ratio)
    ):
        return Decision(
            False,
            "rejected: could not verify -- the equivalence measurement was not a "
            "finite number, so it cannot show the maths is unchanged",
        )

    # 2a. No evidence at all is never acceptable, at any risk level.
    if equivalence.batches_compared <= 0:
        return Decision(
            False,
            "rejected: could not verify -- 0 batch(es) were compared for numerical "
            "equivalence, so nothing was checked; at least one verified batch is "
            "required at every risk level, aggressive included",
        )

    # 2. Unverified is not the same as verified.
    if (
        equivalence.batches_compared < MIN_EQUIVALENCE_BATCHES
        and risk is not Risk.AGGRESSIVE
    ):
        return Decision(
            False,
            f"rejected: only {equivalence.batches_compared} batch(es) checked for "
            f"numerical equivalence, need at least {MIN_EQUIVALENCE_BATCHES} to be "
            f"confident the maths is unchanged",
        )

    # 2b. The equivalence measurement itself may be uninformative.
    if not equivalence.is_well_conditioned and risk is not Risk.AGGRESSIVE:
        return Decision(
            False,
            f"could not verify: reference gradients are only "
            f"{equivalence.gradient_to_param_ratio:.1e} of the parameter scale, "
            f"so rounding alone would move them more than this optimization "
            f"does; compare at a point where the model is still learning",
        )

    # 3. Deviation beyond what this risk level tolerates.
    if equivalence.direction_deviation > tolerance:
        floor = equivalence.expected_deviation_floor
        detail = (
            f" ({equivalence.deviation_over_floor:.1f}x this precision's own "
            f"floor of {floor:.1e})"
            if floor > 0.0 and risk is not Risk.CONSERVATIVE
            else ""
        )
        return Decision(
            False,
            f"rejected: gradient direction rotated by "
            f"{equivalence.direction_deviation:.2e}{detail}, above the "
            f"{risk.value} limit of {tolerance:.1e} "
            f"(raise the risk level to accept this trade)",
        )

    # 3b. Direction held but magnitude moved.
    norm_drift = abs(equivalence.norm_ratio - 1.0)
    if norm_drift > NORM_RATIO_TOLERANCE[risk]:
        return Decision(
            False,
            f"rejected: gradient magnitude changed by {norm_drift * 100:.1f}% "
            f"(norm ratio {equivalence.norm_ratio:.4f}), which would alter your "
            f"effective learning rate",
        )

    return None


def should_accept(
    steady: Comparison,
    wall: WallClockComparison,
    equivalence: EquivalenceCheck,
    risk: Risk = Risk.BALANCED,
    planned_steps: int | None = None,
) -> Decision:
    """Decide whether to keep an optimization, given all three forms of evidence.

    The checks run cheapest-and-most-fatal first, so the reason string the user
    reads names the *first* disqualifying fact rather than an incidental one.

    ``planned_steps`` is the length of the user's real training run, when known.
    It matters because the tuning probe is only a few dozen steps, so a one-off
    cost like torch.compile tracing looks ruinous during tuning and is trivial
    across a real run. Judging amortisation on the probe alone would wrongly
    discard the single most effective optimization available.
    """
    eq_rejection = _check_equivalence(equivalence, risk)
    if eq_rejection is not None:
        return eq_rejection

    # 4. Measured regressions and non-results. Rewriting a working training loop
    #    has a real cost in fragility and surprise, so "no proven gain" is a
    #    rejection rather than a coin flip.
    if steady.verdict is Verdict.SLOWER:
        return Decision(
            False,
            f"rejected: measurably slower ({steady.speedup:.3f}x, "
            f"{steady.confidence:.0%} CI [{steady.ci_low:.3f}, {steady.ci_high:.3f}])",
        )

    if steady.verdict is Verdict.INDISTINGUISHABLE:
        return Decision(
            False,
            f"rejected: no measurable difference ({steady.speedup:.3f}x, "
            f"{steady.confidence:.0%} CI [{steady.ci_low:.3f}, {steady.ci_high:.3f}] "
            f"includes 1.0), so changing your loop would buy nothing",
        )

    # 5. Unmeasurable machine. The promise of this tool is that every change was
    #    proven on the user's own hardware; applying an unproven one would break
    #    exactly the guarantee that makes it worth installing.
    if steady.verdict is Verdict.UNRELIABLE:
        # Aggressive applies what it could not verify, but not what its own best
        # estimate says is slower: "too noisy to prove" still leaves a point
        # estimate, and it points the wrong way.
        if risk is Risk.AGGRESSIVE and steady.speedup < 1.0:
            return Decision(
                False,
                f"rejected: machine too noisy to measure reliably "
                f"({'; '.join(steady.notes) or 'insufficient samples'}), and the "
                f"best estimate is slower ({steady.speedup:.3f}x), so not applied "
                f"even at aggressive",
            )
        if risk is Risk.AGGRESSIVE:
            return Decision(
                True,
                "accepted unproven: machine too noisy to measure "
                f"({'; '.join(steady.notes) or 'insufficient samples'}), applied "
                f"because risk is set to aggressive",
            )
        return Decision(
            False,
            "rejected: machine was too noisy to measure reliably "
            f"({'; '.join(steady.notes) or 'insufficient samples'}); keeping your "
            f"original configuration rather than guessing",
        )

    # 6. Real but trivial. Not worth the added surface for breakage on a
    #    PyTorch upgrade.
    if steady.speedup < MIN_WORTHWHILE_SPEEDUP:
        return Decision(
            False,
            f"rejected: gain of {(steady.speedup - 1) * 100:.1f}% is below the "
            f"{(MIN_WORTHWHILE_SPEEDUP - 1) * 100:.0f}% worth-doing threshold",
        )

    # 7. Faster per step, but does it pay back its one-off cost? A cost that is
    #    never repaid is a straightforward loss. A cost with a finite breakeven
    #    is a loss only on runs shorter than that, which is a fact to report
    #    rather than a reason to discard the optimization.
    if not wall.is_improvement:
        if wall.breakeven_steps is None:
            return Decision(
                False,
                f"rejected: {wall.overhead_s:.1f}s of startup cost that never pays "
                f"back, since each step is no faster",
            )
        if wall.breakeven_steps == 0:
            # No startup cost was recorded, so nothing explains why a candidate
            # that is faster per step lost over the whole run. The two
            # measurements disagree; trusting either would be a guess.
            return Decision(
                False,
                f"rejected: each step is faster ({steady.speedup:.2f}x) but the "
                f"whole run was not ({wall.speedup:.3f}x, "
                f"{wall.baseline_total_s:.2f}s -> {wall.candidate_total_s:.2f}s) "
                f"and no startup cost explains the difference, so the two "
                f"measurements disagree; keeping your original configuration "
                f"rather than guessing",
            )
        if planned_steps is not None and wall.breakeven_steps > planned_steps:
            return Decision(
                False,
                f"rejected: needs {wall.breakeven_steps} steps to repay "
                f"{wall.overhead_s:.1f}s of startup cost, but your run is only "
                f"{planned_steps} steps",
            )
        return Decision(
            True,
            f"accepted: {steady.speedup:.2f}x faster per step after "
            f"{wall.overhead_s:.1f}s of one-off setup, which pays for itself after "
            f"{wall.breakeven_steps} steps",
        )

    # 8. Proven, safe and worthwhile.
    deviation = (
        "bit-identical results"
        if equivalence.is_bitwise_identical
        else (
            f"gradient direction within {equivalence.direction_deviation:.2e}"
            + (
                f" ({equivalence.deviation_over_floor:.1f}x this precision's floor)"
                if equivalence.expected_deviation_floor > 0.0
                else ""
            )
            + f", magnitude within {abs(equivalence.norm_ratio - 1) * 100:.2f}%"
        )
    )
    return Decision(
        True,
        f"accepted: {steady.speedup:.2f}x faster "
        f"({steady.confidence:.0%} CI [{steady.ci_low:.3f}, {steady.ci_high:.3f}]), "
        f"{deviation} across {equivalence.batches_compared} batches",
    )


class MemoryGoal(str, Enum):
    """Optimization objective when evaluating memory and throughput trade-offs."""

    MINIMUM_MEMORY = "minimum_memory"
    BALANCED = "balanced"
    MAXIMUM_THROUGHPUT = "maximum_throughput"


@dataclass(frozen=True)
class MemoryCheck:
    """Memory outcome of a candidate configuration relative to the baseline."""

    baseline_peak_allocated_bytes: int
    candidate_peak_allocated_bytes: int
    baseline_peak_reserved_bytes: int = 0
    candidate_peak_reserved_bytes: int = 0
    total_device_bytes: int = 0
    out_of_memory: bool = False
    safety_margin_fraction: float = 0.10
    baseline_out_of_memory: bool = False

    @property
    def allocated_reduction_bytes(self) -> int:
        return self.baseline_peak_allocated_bytes - self.candidate_peak_allocated_bytes

    @property
    def allocated_reduction_fraction(self) -> float:
        if self.baseline_peak_allocated_bytes <= 0:
            return 0.0
        return self.allocated_reduction_bytes / self.baseline_peak_allocated_bytes

    @property
    def reserved_reduction_bytes(self) -> int:
        return self.baseline_peak_reserved_bytes - self.candidate_peak_reserved_bytes

    @property
    def within_safety_margin(self) -> bool:
        if self.out_of_memory:
            return False
        if self.total_device_bytes <= 0:
            return True
        limit = self.total_device_bytes * (1.0 - self.safety_margin_fraction)
        observed = max(
            self.candidate_peak_allocated_bytes,
            self.candidate_peak_reserved_bytes,
        )
        return observed <= limit

    @property
    def baseline_exceeded_margin(self) -> bool:
        if self.baseline_out_of_memory:
            return True
        if self.total_device_bytes <= 0:
            return False
        limit = self.total_device_bytes * (1.0 - self.safety_margin_fraction)
        observed = max(
            self.baseline_peak_allocated_bytes,
            self.baseline_peak_reserved_bytes,
        )
        return observed > limit


#: Minimum relative peak allocated memory reduction considered meaningful.
MIN_WORTHWHILE_MEMORY_REDUCTION = 0.05

#: Maximum throughput slowdown tolerated under MINIMUM_MEMORY before rejecting.
MIN_MEMORY_MAX_SLOWDOWN_SPEEDUP = 0.60


def should_accept_memory(
    memory: MemoryCheck,
    equivalence: EquivalenceCheck,
    steady: Comparison | None = None,
    wall: WallClockComparison | None = None,
    *,
    risk: Risk = Risk.BALANCED,
    goal: MemoryGoal = MemoryGoal.BALANCED,
    planned_steps: int | None = None,
    min_memory_reduction: float = MIN_WORTHWHILE_MEMORY_REDUCTION,
    min_speedup_for_memory_goal: float = MIN_MEMORY_MAX_SLOWDOWN_SPEEDUP,
) -> Decision:
    """Decide whether to keep a candidate under a memory optimization policy.

    A candidate is never accepted solely because a memory metric decreased: it
    must also pass numerical equivalence and VRAM safety margin checks, and
    satisfy the configured ``goal`` trade-off.
    """
    if memory.out_of_memory:
        return Decision(False, "rejected: candidate ran out of GPU memory")

    if not memory.within_safety_margin:
        return Decision(
            False,
            f"rejected: candidate peak memory exceeds the device VRAM safety "
            f"margin ({memory.safety_margin_fraction:.0%} headroom required)",
        )

    eq_rejection = _check_equivalence(equivalence, risk)
    if eq_rejection is not None:
        return eq_rejection

    rescued_safety = memory.baseline_exceeded_margin and memory.within_safety_margin
    red_frac = memory.allocated_reduction_fraction
    red_pct = red_frac * 100.0

    if goal is MemoryGoal.MAXIMUM_THROUGHPUT:
        if steady is None or wall is None:
            if rescued_safety:
                return Decision(
                    True,
                    f"accepted: restored VRAM safety headroom ({red_pct:+.1f}% peak allocated)",
                )
            return Decision(
                False,
                "rejected: throughput evidence missing for maximum_throughput policy",
            )
        base_dec = should_accept(
            steady, wall, equivalence, risk=risk, planned_steps=planned_steps,
        )
        if not base_dec.accept and not rescued_safety:
            return base_dec
        if not base_dec.accept and rescued_safety:
            if steady.verdict is Verdict.SLOWER and steady.speedup < min_speedup_for_memory_goal:
                return base_dec
            return Decision(
                True,
                f"accepted: restored VRAM safety headroom ({red_pct:+.1f}% peak allocated)",
            )
        return Decision(
            True,
            f"{base_dec.reason}; peak allocated {red_pct:+.1f}%",
        )

    if goal is MemoryGoal.MINIMUM_MEMORY:
        if steady is not None and steady.verdict is Verdict.UNRELIABLE and risk is not Risk.AGGRESSIVE:
            if not rescued_safety:
                return Decision(
                    False,
                    f"rejected: throughput measurement unreliable ({'; '.join(steady.notes) or 'noisy'}), "
                    f"cannot verify trade-off at {risk.value} risk",
                )
        if steady is not None and steady.verdict is Verdict.SLOWER:
            if steady.speedup < min_speedup_for_memory_goal and not rescued_safety:
                return Decision(
                    False,
                    f"rejected: peak memory fell {red_pct:.1f}%, but step slowed to "
                    f"{steady.speedup:.2f}x (below {min_speedup_for_memory_goal:.2f}x floor)",
                )
        if red_frac < min_memory_reduction and not rescued_safety:
            return Decision(
                False,
                f"rejected: peak allocated reduction of {red_pct:.1f}% is below the "
                f"{min_memory_reduction:.0%} threshold",
            )
        tp_note = (
            f", throughput {steady.speedup:.2f}x"
            if steady is not None
            else ""
        )
        return Decision(
            True,
            f"accepted (minimum_memory): peak allocated reduced by {red_pct:.1f}%{tp_note}, "
            f"equivalence verified across {equivalence.batches_compared} batches",
        )

    # MemoryGoal.BALANCED: balance memory savings and throughput.
    if steady is not None and steady.verdict is Verdict.UNRELIABLE and risk is not Risk.AGGRESSIVE:
        if not rescued_safety:
            return Decision(
                False,
                f"rejected: measurement too noisy to verify memory/throughput balance "
                f"({'; '.join(steady.notes) or 'insufficient samples'})",
            )

    speedup = steady.speedup if steady is not None else 1.0
    tp_faster = (
        steady is not None
        and steady.verdict is Verdict.FASTER
        and speedup >= MIN_WORTHWHILE_SPEEDUP
        and (wall is None or wall.is_improvement or (planned_steps is not None and wall.breakeven_steps is not None and wall.breakeven_steps <= planned_steps))
    )
    mem_better = red_frac >= min_memory_reduction

    if rescued_safety:
        if steady is not None and steady.verdict is Verdict.SLOWER and speedup < min_speedup_for_memory_goal:
            return Decision(
                False,
                f"rejected: restored safety margin but slowed to {speedup:.2f}x",
            )
        return Decision(
            True,
            f"accepted (balanced): restored VRAM safety margin ({red_pct:+.1f}% peak allocated, "
            f"{speedup:.2f}x throughput)",
        )

    if tp_faster and red_frac >= -0.05:
        return Decision(
            True,
            f"accepted (balanced): {speedup:.2f}x faster and {red_pct:+.1f}% peak allocated "
            f"across {equivalence.batches_compared} batches",
        )

    if mem_better and (
        steady is None
        or steady.verdict is not Verdict.SLOWER
        or (speedup >= 0.80 and red_frac >= 0.15)
    ):
        return Decision(
            True,
            f"accepted (balanced): {red_pct:.1f}% lower peak allocated memory at "
            f"{speedup:.2f}x throughput across {equivalence.batches_compared} batches",
        )

    return Decision(
        False,
        f"rejected (balanced): {red_pct:+.1f}% peak allocated and {speedup:.2f}x throughput "
        f"did not provide a clear balanced improvement",
    )


def score_memory_candidate(
    memory: MemoryCheck,
    speedup: float,
    goal: MemoryGoal,
) -> float:
    """Higher score is better under ``goal`` for ranking accepted candidates."""
    alloc = max(1, memory.candidate_peak_allocated_bytes)
    if goal is MemoryGoal.MINIMUM_MEMORY:
        # Primarily minimize peak allocated memory; break ties with throughput.
        return -float(alloc) + speedup * 1e-3
    if goal is MemoryGoal.MAXIMUM_THROUGHPUT:
        return speedup
    # BALANCED: combine memory savings ratio and speedup.
    savings_factor = 1.0 + max(-0.5, memory.allocated_reduction_fraction)
    return savings_factor * max(0.1, speedup)


def decide_compile(
    steady: Comparison | None,
    equivalence: EquivalenceCheck | None,
    *,
    available: bool = True,
    unavailable_reason: str | None = None,
    compile_overhead_s: float = 0.0,
    compiled_peak_allocated_bytes: int = 0,
    compiled_peak_reserved_bytes: int = 0,
    total_device_bytes: int = 0,
    safety_margin_fraction: float = 0.10,
    out_of_memory: bool = False,
    error: str | None = None,
    risk: Risk = Risk.BALANCED,
    planned_steps: int | None = None,
    min_speedup: float = MIN_WORTHWHILE_SPEEDUP,
) -> tuple[CompileVerdict, Decision, int | None]:
    """Evaluate a compiled candidate against eager execution and return ``(verdict, decision, payback_steps)``."""
    if not available:
        return (
            CompileVerdict.COMPILATION_UNAVAILABLE,
            Decision(False, unavailable_reason or "compilation unavailable on this machine"),
            None,
        )

    if out_of_memory:
        return (
            CompileVerdict.KEEP_EAGER,
            Decision(False, "rejected: compiled execution ran out of GPU memory"),
            None,
        )

    if error is not None:
        return (
            CompileVerdict.KEEP_EAGER,
            Decision(False, f"rejected: compilation or execution failed ({error})"),
            None,
        )

    if total_device_bytes > 0:
        limit = total_device_bytes * (1.0 - safety_margin_fraction)
        observed = max(compiled_peak_allocated_bytes, compiled_peak_reserved_bytes)
        if observed > limit:
            return (
                CompileVerdict.KEEP_EAGER,
                Decision(
                    False,
                    f"rejected: compiled peak memory exceeds the device VRAM safety "
                    f"margin ({safety_margin_fraction:.0%} headroom required)",
                ),
                None,
            )

    if equivalence is None:
        return (
            CompileVerdict.INSUFFICIENT_EVIDENCE,
            Decision(False, "inconclusive: numerical equivalence could not be evaluated"),
            None,
        )

    eq_rejection = _check_equivalence(equivalence, risk)
    if eq_rejection is not None:
        tolerance = deviation_limit(risk, equivalence.expected_deviation_floor)
        norm_drift = abs(equivalence.norm_ratio - 1.0)
        failed_numerics = (
            equivalence.produced_non_finite
            or (
                math.isfinite(equivalence.direction_deviation)
                and equivalence.direction_deviation > tolerance
            )
            or (
                math.isfinite(equivalence.norm_ratio)
                and norm_drift > NORM_RATIO_TOLERANCE[risk]
            )
        )
        verdict = (
            CompileVerdict.KEEP_EAGER
            if failed_numerics
            else CompileVerdict.INSUFFICIENT_EVIDENCE
        )
        return verdict, eq_rejection, None

    if steady is None:
        return (
            CompileVerdict.INSUFFICIENT_EVIDENCE,
            Decision(False, "inconclusive: steady-state timing comparison is missing"),
            None,
        )

    if steady.verdict is Verdict.UNRELIABLE:
        return (
            CompileVerdict.INSUFFICIENT_EVIDENCE,
            Decision(
                False,
                f"inconclusive: steady-state timings unreliable "
                f"({'; '.join(steady.notes) or 'insufficient samples'})",
            ),
            None,
        )

    if steady.verdict is Verdict.SLOWER:
        return (
            CompileVerdict.KEEP_EAGER,
            Decision(
                False,
                f"rejected: compiled execution is measurably slower ({steady.speedup:.3f}x, "
                f"{steady.confidence:.0%} CI [{steady.ci_low:.3f}, {steady.ci_high:.3f}])",
            ),
            None,
        )

    if steady.verdict is Verdict.INDISTINGUISHABLE:
        return (
            CompileVerdict.KEEP_EAGER,
            Decision(
                False,
                f"rejected: no measurable steady-state speedup ({steady.speedup:.3f}x, "
                f"{steady.confidence:.0%} CI [{steady.ci_low:.3f}, {steady.ci_high:.3f}] "
                f"includes 1.0)",
            ),
            None,
        )

    if steady.speedup < min_speedup:
        return (
            CompileVerdict.KEEP_EAGER,
            Decision(
                False,
                f"rejected: steady-state gain of {(steady.speedup - 1) * 100:.1f}% "
                f"is below the {(min_speedup - 1) * 100:.0f}% threshold",
            ),
            None,
        )

    payback = estimate_payback_steps(
        compile_overhead_s,
        steady.baseline.median_s,
        steady.candidate.median_s,
    )
    if planned_steps is not None and payback is not None and payback > planned_steps:
        return (
            CompileVerdict.KEEP_EAGER,
            Decision(
                False,
                f"rejected: compilation overhead ({compile_overhead_s:.2f}s) needs "
                f"{payback} steps to break even, exceeding planned_steps={planned_steps}",
            ),
            payback,
        )

    payback_note = (
        f", breaks even after {payback} steps"
        if payback is not None and compile_overhead_s > 0.0
        else ""
    )
    return (
        CompileVerdict.USE_COMPILED,
        Decision(
            True,
            f"accepted: {steady.speedup:.2f}x faster steady-state "
            f"({steady.confidence:.0%} CI [{steady.ci_low:.3f}, {steady.ci_high:.3f}]), "
            f"compile overhead {compile_overhead_s:.2f}s{payback_note}",
        ),
        payback,
    )
