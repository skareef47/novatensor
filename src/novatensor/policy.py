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
    tolerance = deviation_limit(risk, equivalence.expected_deviation_floor)

    # 0. If the reference itself is NaN/Inf there is nothing to compare against.
    #    That is "could not verify" at every risk level -- a model that does not
    #    train does not become safe to alter because the user asked for
    #    aggressive -- and it is not the candidate's fault, so it is checked
    #    before the candidate's own non-finite flag (which it would also cause).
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

    # 1b. A deviation or norm ratio that is itself NaN/Inf measures nothing, and
    #     NaN in particular compares false against every limit below, so it would
    #     fall through them all and read as a pass.
    if not (
        math.isfinite(equivalence.direction_deviation)
        and math.isfinite(equivalence.norm_ratio)
    ):
        return Decision(
            False,
            "rejected: could not verify -- the equivalence measurement was not a "
            "finite number, so it cannot show the maths is unchanged",
        )

    # 2a. No evidence at all is never acceptable, at any risk level. Aggressive
    #     waives *thin* evidence (rule 2), not *absent* evidence: with zero
    #     verified batches the deviation fields hold their defaults, which read
    #     as a perfect match, so accepting would approve a check that never ran.
    if equivalence.batches_compared <= 0:
        return Decision(
            False,
            "rejected: could not verify -- 0 batch(es) were compared for numerical "
            "equivalence, so nothing was checked; at least one verified batch is "
            "required at every risk level, aggressive included",
        )

    # 2. Unverified is not the same as verified. Accepting on one or two batches
    #    means the equivalence check was theatre.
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

    # 2b. The equivalence measurement itself may be uninformative. Rejecting
    #     here says "could not verify", which is different from "verified
    #     unsafe" -- and the reason string says so, because a user who sees a
    #     rejection deserves to know which of the two it was.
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

    # 3b. Direction held but magnitude moved: the update points the right way at
    #     the wrong size, which silently rescales the learning rate.
    norm_drift = abs(equivalence.norm_ratio - 1.0)
    if norm_drift > NORM_RATIO_TOLERANCE[risk]:
        return Decision(
            False,
            f"rejected: gradient magnitude changed by {norm_drift * 100:.1f}% "
            f"(norm ratio {equivalence.norm_ratio:.4f}), which would alter your "
            f"effective learning rate",
        )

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
