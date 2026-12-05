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
is whether the precision effect is distinguishable from run-to-run variation.

The yardstick is the **standard error of the mean**, not the spread of
individual runs. This distinction was learned by getting it wrong: an earlier
version used peak-to-peak spread, and going from three seeds to seven made the
reported sensitivity *worse* (0.3219 to 0.3653). A range can only grow as
observations are added, because more draws mean more chance of an extreme value,
so a range-based threshold loosens with more data and the advice "add seeds to
tighten this" was exactly backwards.

Since the quantities being compared are means, the uncertainty that matters is
the uncertainty in those means, which falls as 1/sqrt(n). On the same seven-seed
data the pooled standard error is 0.061, giving a minimum detectable effect of
0.12 rather than 0.37 -- and it improves with every seed added.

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
    #: Peak-to-peak spread of baseline final losses. Descriptive only: it
    #: reports how variable individual runs are, and must not be used as a
    #: decision threshold, since it grows with the number of seeds.
    seed_spread: float
    #: Difference in mean final loss. Positive means the candidate ended worse.
    precision_effect: float
    #: Retained for continuity: precision_effect in units of seed_spread.
    #: Descriptive; see pooled_sem for the quantity decisions are made on.
    effect_over_spread: float
    verdict: ConvergenceVerdict
    #: Standard error of the difference in means, combining both configurations.
    #: This is the actual decision threshold, and it shrinks as 1/sqrt(n) --
    #: unlike seed_spread above, which grows with the number of seeds.
    pooled_sem: float = 0.0
    #: precision_effect expressed in pooled standard errors. Below about 2 the
    #: effect is not distinguishable from run-to-run variation.
    effect_in_sems: float = 0.0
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
        margin = (
            "comfortably" if abs(self.effect_in_sems) < 1.0
            else "marginally" if abs(self.effect_in_sems) < 2.0
            else "not"
        )
        return (
            f"could only detect a regression larger than "
            f"{self.min_detectable_effect:.4f} in final loss "
            f"({len(self.baseline_finals)} seeds); this result passes {margin}. "
            f"Expected sensitivity improves as 1/sqrt(seeds), though the estimate "
            f"itself wobbles at small seed counts"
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
            f"precision effect {self.precision_effect:+.4f} "
            f"= {self.effect_in_sems:.2f} standard errors "
            f"(SE {self.pooled_sem:.4f}, run-to-run spread {self.seed_spread:.4f})"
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
    tolerance_in_sems: float = 2.0,
    target_loss: float | None = None,
    curve_floor_fraction: float = 0.05,
    endpoint_floor: float = 1e-3,
) -> ConvergenceComparison:
    """Compare where two configurations' training runs ended up.

    ``baseline_finals`` and ``candidate_finals`` hold one final loss per seed.
    ``tolerance_in_sems`` is how many pooled standard errors of difference count
    as indistinguishable; 2.0 corresponds roughly to a 95% criterion.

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

    per_seed_divergence: list[float] = []
    b_to_target: list[float] = []
    c_to_target: list[float] = []
    if baseline_curves and candidate_curves:
        for bc, cc in zip(baseline_curves, candidate_curves):
            if not bc:
                continue
            # Only compare while the baseline is still well above its floor.
            # Below that, both runs are effectively done and the ratio is noise
            # amplified by a shrinking denominator.
            curve_floor = abs(bc[0]) * curve_floor_fraction
            worst_here = 0.0
            for i in range(min(len(bc), len(cc))):
                if abs(bc[i]) < curve_floor:
                    continue
                worst_here = max(worst_here, abs(cc[i] - bc[i]) / abs(bc[i]))
            per_seed_divergence.append(worst_here)

        if target_loss is not None:
            for curves, out in ((baseline_curves, b_to_target),
                                (candidate_curves, c_to_target)):
                for curve in curves:
                    hit = next(
                        (i for i, v in enumerate(curve) if v <= target_loss), None
                    )
                    if hit is not None:
                        out.append(float(hit))

    # Median across seeds, not maximum: a maximum over seeds grows with the
    # number of seeds for the same reason a range does, so it would report
    # worse agreement the more evidence was gathered.
    divergence = (
        float(np.median(per_seed_divergence)) if per_seed_divergence else 0.0
    )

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
        )

    # Standard error of the difference between the two means. Each group's SEM
    # is std/sqrt(n); the SEM of their difference is the root of the sum of
    # squares. Unlike a range, this falls as seeds are added.
    def _sem(a: np.ndarray) -> float:
        if a.size < 2:
            return 0.0
        return float(a.std(ddof=1) / np.sqrt(a.size))

    pooled = float(np.hypot(_sem(b), _sem(c)))
    # A deterministic toy problem can give zero variance in both groups, which
    # would divide by zero. Floor it at a small fraction of the loss scale.
    floor = max(abs(b_mean), 1e-8) * 1e-3
    effective_sem = max(pooled, floor)
    sems = abs(effect) / effective_sem
    ratio = abs(effect) / (spread if spread > 0 else floor)

    if sems <= tolerance_in_sems:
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
        pooled_sem=pooled,
        effect_in_sems=effect / effective_sem,
        min_detectable_effect=effective_sem * tolerance_in_sems,
    )
