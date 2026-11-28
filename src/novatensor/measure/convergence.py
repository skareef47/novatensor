"""Did an optimization change where training ends up?

Gradient equivalence over a handful of batches is a necessary condition for
safety, not a sufficient one. An optimization can produce acceptable gradients
at every individual step and still drift over thousands of steps, through
accumulated rounding in optimizer state or through a loss scale that repeatedly
skips updates. Only training actually converging can settle that.

The yardstick
-------------
The useful question is not "did the candidate reach the same final loss?" -- two
baseline runs with different seeds do not reach the same final loss either. It
is **whether changing precision mattered less than changing the seed**. If the
precision effect is smaller than the spread the baseline already shows across
seeds, then precision is not what limits this model, and that is a claim the
data can support. A single run per configuration cannot distinguish a precision
effect from ordinary run-to-run variation however carefully it is timed.

This module is free of any PyTorch dependency: it consumes loss numbers.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Sequence

import numpy as np


class ConvergenceVerdict(str, Enum):
    #: The precision change moved final loss less than the seed does.
    INDISTINGUISHABLE = "indistinguishable"
    #: Candidate reliably ends at a worse (higher) loss.
    DEGRADED = "degraded"
    #: Candidate reliably ends at a better (lower) loss. Usually means the
    #: comparison is not controlled rather than that lower precision helps.
    IMPROVED = "improved"
    #: Not enough seeds, or a run failed, so no verdict is supportable.
    UNRELIABLE = "unreliable"


@dataclass(frozen=True)
class ConvergenceComparison:
    """Whether a candidate configuration converges like the baseline."""

    baseline_finals: tuple[float, ...]
    candidate_finals: tuple[float, ...]
    baseline_mean: float
    candidate_mean: float
    #: Spread of baseline final losses across seeds: the natural unit of
    #: "difference that does not mean anything".
    seed_spread: float
    #: Difference in mean final loss. Positive means the candidate ended worse.
    precision_effect: float
    #: precision_effect measured in units of seed_spread. Below 1.0 means the
    #: optimization mattered less than the seed.
    effect_over_spread: float
    verdict: ConvergenceVerdict
    #: Largest relative gap between the two loss curves, measured only while the
    #: baseline loss is still meaningfully above its floor. Late in training the
    #: loss approaches zero and any relative comparison there is division by
    #: almost nothing -- the same pathology that broke two earlier metrics in
    #: this project, so the denominator is bounded away from zero by design.
    max_curve_divergence: float = 0.0
    #: Recorded points each configuration needed to first reach the target loss,
    #: averaged over seeds. Scale-free, and meaningful even when both runs end
    #: at the same place: it asks whether they got there at the same rate.
    baseline_points_to_target: float | None = None
    candidate_points_to_target: float | None = None
    #: True when every run converged so far that final loss cannot discriminate.
    #: The verdict is then about rate, not endpoint, and says so.
    endpoint_uninformative: bool = False
    #: Smallest regression in final loss this comparison could have detected.
    #: A passing verdict means only that the effect was below this, which is a
    #: weaker statement than "no effect" and must not be reported as one. It
    #: shrinks as seeds are added, which is the only way to strengthen the claim.
    min_detectable_effect: float = 0.0
    notes: tuple[str, ...] = field(default_factory=tuple)

    @property
    def is_safe(self) -> bool:
        return self.verdict is ConvergenceVerdict.INDISTINGUISHABLE

    @property
    def sensitivity_note(self) -> str:
        """How to read a pass, stated so it cannot be rounded up to 'no effect'."""
        return (
            f"could only detect a regression larger than "
            f"{self.min_detectable_effect:.4f} in final loss "
            f"({len(self.baseline_finals)} seeds); add seeds to tighten this"
        )

    @property
    def rate_ratio(self) -> float | None:
        """Candidate points-to-target over baseline's. >1 means it learned slower."""
        if not self.baseline_points_to_target or not self.candidate_points_to_target:
            return None
        return self.candidate_points_to_target / self.baseline_points_to_target

    def describe(self) -> str:
        if self.verdict is ConvergenceVerdict.UNRELIABLE:
            return f"convergence unverified ({'; '.join(self.notes) or 'no data'})"
        base = (
            f"final loss {self.baseline_mean:.4f} -> {self.candidate_mean:.4f}; "
            f"precision effect {self.precision_effect:+.4f} vs seed spread "
            f"{self.seed_spread:.4f} ({self.effect_over_spread:.2f}x)"
        )
        if self.endpoint_uninformative:
            base += "; endpoint uninformative (both runs fully converged)"
        rr = self.rate_ratio
        if rr is not None:
            base += f"; learning rate-to-target {rr:.2f}x baseline"
        if self.verdict is ConvergenceVerdict.INDISTINGUISHABLE:
            return f"convergence preserved: {base}"
        return f"convergence {self.verdict.value}: {base}"


def compare_convergence(
    baseline_finals: Sequence[float],
    candidate_finals: Sequence[float],
    *,
    baseline_curves: Sequence[Sequence[float]] | None = None,
    candidate_curves: Sequence[Sequence[float]] | None = None,
    min_seeds: int = 3,
    tolerance_in_spreads: float = 1.0,
    target_loss: float | None = None,
    curve_floor_fraction: float = 0.05,
    endpoint_floor: float = 1e-3,
) -> ConvergenceComparison:
    """Compare where two configurations' training runs ended up.

    ``baseline_finals`` and ``candidate_finals`` hold one final loss per seed.
    ``tolerance_in_spreads`` is how many baseline seed-spreads of difference
    count as indistinguishable; 1.0 means "no larger than the seed's own
    influence".

    ``target_loss`` enables a rate comparison: how many recorded points each
    configuration needed to first reach it. This matters because endpoints stop
    discriminating once every run converges -- a model that memorises its data
    reaches loss zero under any precision, so an endpoint test on such a task
    passes regardless of whether the optimization is sound.

    ``curve_floor_fraction`` bounds the denominator of the curve comparison: only
    points where the baseline is still above this fraction of its starting loss
    are compared. ``endpoint_floor`` is the loss below which the final-loss
    comparison is flagged as uninformative.
    """
    b = np.asarray(list(baseline_finals), dtype=np.float64)
    c = np.asarray(list(candidate_finals), dtype=np.float64)

    notes: list[str] = []
    if b.size < min_seeds or c.size < min_seeds:
        notes.append(
            f"need >= {min_seeds} seeds per configuration (got {b.size} and {c.size})"
        )
    if b.size and not np.all(np.isfinite(b)):
        notes.append("a baseline run produced a non-finite loss")
    if c.size and not np.all(np.isfinite(c)):
        notes.append("a candidate run produced a non-finite loss")

    b_mean = float(b.mean()) if b.size else float("nan")
    c_mean = float(c.mean()) if c.size else float("nan")

    # Peak-to-peak rather than standard deviation: with three or four seeds the
    # standard deviation is itself badly estimated, while the observed range is
    # exactly the question being asked -- how far apart do baseline runs land.
    # np.ptp, not b.ptp(): numpy 2.0 removed the ndarray method form.
    spread = float(np.ptp(b)) if b.size > 1 else 0.0
    effect = c_mean - b_mean

    divergence = 0.0
    b_to_target: list[float] = []
    c_to_target: list[float] = []
    if baseline_curves and candidate_curves:
        for bc, cc in zip(baseline_curves, candidate_curves):
            if not bc:
                continue
            # Only compare while the baseline is still well above its floor.
            # Below that, both runs are effectively done and the ratio is noise
            # amplified by a shrinking denominator.
            floor = abs(bc[0]) * curve_floor_fraction
            n = min(len(bc), len(cc))
            for i in range(n):
                if abs(bc[i]) < floor:
                    continue
                divergence = max(divergence, abs(cc[i] - bc[i]) / abs(bc[i]))

        if target_loss is not None:
            for curves, out in ((baseline_curves, b_to_target),
                                (candidate_curves, c_to_target)):
                for curve in curves:
                    hit = next(
                        (i for i, v in enumerate(curve) if v <= target_loss), None
                    )
                    if hit is not None:
                        out.append(float(hit))

    b_pts = float(np.mean(b_to_target)) if b_to_target else None
    c_pts = float(np.mean(c_to_target)) if c_to_target else None
    uninformative = bool(b.size and abs(b_mean) < endpoint_floor)
    if uninformative and b_pts is None:
        notes.append(
            "every baseline run converged to near-zero loss, so final loss cannot "
            "discriminate; pass target_loss, or use a task with a non-trivial floor"
        )

    if notes:
        return ConvergenceComparison(
            baseline_finals=tuple(b.tolist()), candidate_finals=tuple(c.tolist()),
            baseline_mean=b_mean, candidate_mean=c_mean, seed_spread=spread,
            precision_effect=effect, effect_over_spread=float("nan"),
            verdict=ConvergenceVerdict.UNRELIABLE,
            max_curve_divergence=divergence, notes=tuple(notes),
            baseline_points_to_target=b_pts, candidate_points_to_target=c_pts,
            endpoint_uninformative=uninformative,
            min_detectable_effect=spread * tolerance_in_spreads,
        )

    # A spread of zero means every baseline seed landed on the same loss, which
    # is possible on a deterministic toy problem. Fall back to a small relative
    # floor so the comparison stays defined rather than dividing by zero.
    effective_spread = spread if spread > 0 else max(abs(b_mean), 1e-8) * 0.01
    ratio = abs(effect) / effective_spread

    if ratio <= tolerance_in_spreads:
        verdict = ConvergenceVerdict.INDISTINGUISHABLE
    elif effect > 0:
        verdict = ConvergenceVerdict.DEGRADED
    else:
        verdict = ConvergenceVerdict.IMPROVED

    # When endpoints cannot discriminate, the rate is the only real evidence,
    # so a slower candidate must not pass on the strength of a tied endpoint.
    if uninformative and b_pts and c_pts and c_pts > b_pts * 1.25:
        verdict = ConvergenceVerdict.DEGRADED

    return ConvergenceComparison(
        baseline_finals=tuple(b.tolist()), candidate_finals=tuple(c.tolist()),
        baseline_mean=b_mean, candidate_mean=c_mean, seed_spread=spread,
        precision_effect=effect, effect_over_spread=ratio, verdict=verdict,
        max_curve_divergence=divergence,
        baseline_points_to_target=b_pts, candidate_points_to_target=c_pts,
        endpoint_uninformative=uninformative,
        min_detectable_effect=effective_spread * tolerance_in_spreads,
    )
