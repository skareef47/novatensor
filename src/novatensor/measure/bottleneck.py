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


"""Where does a training step's time actually go?

A speedup to compute is worthless if the GPU spends its time waiting for data,
so before recommending anything it is worth knowing which half is the
constraint. Three measurements answer that:

* **data** -- time per batch to fetch and collate, with no model involved
* **compute** -- time per step on a batch already resident on the device
* **combined** -- time per step of the real loop

The interesting information is in how those three relate rather than in any one
of them. If ``combined`` is close to ``max(data, compute)``, the loader is
prefetching successfully and the two overlap. If it is close to
``data + compute``, they are serialised: the GPU sits idle during every fetch
and the fetch waits during every step. The data cost is identical in both cases
and the remedy is completely different, which is why a single "data takes 12 ms"
figure cannot be acted on.

This module is free of any PyTorch dependency; it consumes timings.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class Constraint(str, Enum):
    #: Fetching a batch costs more than computing on it.
    DATA_BOUND = "data-bound"
    #: Computing costs more than fetching; the loader is keeping up.
    COMPUTE_BOUND = "compute-bound"
    #: Neither dominates, within measurement noise.
    BALANCED = "balanced"


@dataclass(frozen=True)
class Bottleneck:
    """Attribution of step time between the data pipeline and compute."""

    data_s: float
    compute_s: float
    combined_s: float
    constraint: Constraint
    #: Worker processes fetching in parallel. Decisive, because ``data_s`` is the
    #: latency of one batch while what limits a training loop is the *rate* at
    #: which batches arrive. With W workers overlapping, that rate is data_s / W.
    #: Treating latency as the floor understates how much compute work is worth:
    #: measured here, it put the cap at 1.16x when the true figure was near 2x.
    num_workers: int = 0

    @property
    def effective_data_s(self) -> float:
        """Sustainable seconds per batch, accounting for parallel workers."""
        return self.data_s / max(1, self.num_workers)

    @property
    def inputs_consistent(self) -> bool:
        """Whether the three timings can describe the same configuration.

        A step cannot take less time than its slower half alone, so
        ``combined_s < ideal_s`` means the inputs came from different
        configurations -- typically an fp32 compute measurement paired with a
        mixed-precision step time, which is exactly the mistake that produced a
        "compute 33.73 ms, step 18.36 ms" line and a pipeline headroom of 0.54x.
        A small tolerance absorbs measurement noise.
        """
        return self.combined_s >= self.ideal_s * 0.95

    @property
    def serial_s(self) -> float:
        """Step time if fetch and compute never overlapped at all."""
        return self.data_s + self.compute_s

    @property
    def ideal_s(self) -> float:
        """Step time with perfect prefetching: the slower half, alone.

        Uses the effective (worker-adjusted) data rate, not single-batch
        latency, since parallel workers are exactly what makes the fetch keep up.
        """
        return max(self.effective_data_s, self.compute_s)

    @property
    def overlappable_s(self) -> float:
        """Time that could in principle be hidden: the cheaper half."""
        return min(self.effective_data_s, self.compute_s)

    @property
    def overlap_is_meaningful(self) -> bool:
        """Whether there is enough to overlap for the efficiency to mean anything.

        When one half is negligible there is almost nothing available to hide,
        so the efficiency ratio divides by a near-zero span and reports a figure
        that is arithmetic rather than information. Guarding the denominator
        explicitly is the rule here: the fourth ratio in this project to need it.
        """
        return self.combined_s > 0.0 and (
            self.overlappable_s / self.combined_s >= 0.02
        )

    @property
    def overlap_efficiency(self) -> float:
        """How much of the available overlap the loader is achieving.

        1.0 means the fetch is entirely hidden behind compute; 0.0 means the two
        run strictly one after the other. Returns 1.0 when there is nothing
        meaningful to overlap -- no time is being wasted, so there is nothing to
        recover. Check :attr:`overlap_is_meaningful` before quoting the number.
        """
        if not self.overlap_is_meaningful:
            return 1.0
        span = self.serial_s - self.ideal_s
        if span <= 0.0:
            return 1.0
        achieved = (self.serial_s - self.combined_s) / span
        return max(0.0, min(1.0, achieved))

    @property
    def waiting_fraction(self) -> float:
        """Share of each step not spent computing.

        This is the number worth quoting to a user. It is the time the GPU is
        idle, which is also the time any compute optimization cannot touch.
        """
        if self.combined_s <= 0.0:
            return 0.0
        idle = max(0.0, self.combined_s - self.compute_s)
        return min(1.0, idle / self.combined_s)

    @property
    def pipeline_headroom(self) -> float:
        """Best speedup available from fixing the data pipeline alone.

        Achieved by hiding the fetch entirely behind compute. An upper bound
        rather than a forecast: it assumes perfect prefetching, which more
        workers may not deliver. Never below 1.0 -- a value under one would mean
        fixing the pipeline made things slower, which is not what this measures;
        it means the inputs are inconsistent.
        """
        if self.ideal_s <= 0.0 or not self.inputs_consistent:
            return 1.0
        return max(1.0, self.combined_s / self.ideal_s)

    @property
    def compute_headroom(self) -> float:
        """Best speedup available from making compute infinitely fast.

        When this is near 1.0, no amount of mixed precision or kernel tuning
        will help, because compute is not what the step is waiting on. Stating
        this before recommending a compute optimization is the difference
        between a tool that measures and one that guesses.
        """
        if self.combined_s <= 0.0:
            return 1.0
        return self.combined_s / max(self.effective_data_s, 1e-12)

    def describe(self) -> str:
        if not self.inputs_consistent:
            return (
                f"timings inconsistent: a step of "
                f"{self.combined_s * 1000:.2f} ms cannot contain "
                f"{self.compute_s * 1000:.2f} ms of compute and "
                f"{self.effective_data_s * 1000:.2f} ms of data. The compute "
                f"figure was most likely measured under a different "
                f"configuration -- re-measure it under the one being reported."
            )
        rate = (
            f"data {self.data_s * 1000:.2f} ms"
            if self.num_workers <= 1
            else (
                f"data {self.data_s * 1000:.2f} ms latency / "
                f"{self.effective_data_s * 1000:.2f} ms with "
                f"{self.num_workers} workers"
            )
        )
        base = (
            f"{self.constraint.value}: {rate}, "
            f"compute {self.compute_s * 1000:.2f} ms, "
            f"step {self.combined_s * 1000:.2f} ms; "
            f"{self.waiting_fraction:.0%} of each step is not compute"
        )
        if self.overlap_is_meaningful:
            return f"{base}, overlap {self.overlap_efficiency:.0%}"
        return f"{base} (too little to overlap for that to be meaningful)"

    def advice(self) -> str:
        """What to do about it, in one sentence the user can act on.

        Branches on overlap before constraint. Which half is larger says nothing
        about whether the fetch is hidden behind the compute, and conflating the
        two produced a real contradiction in an earlier version: a step measured
        at 63.74 ms against 29.61 ms of data and 33.58 ms of compute -- perfectly
        serialised -- was described as "compute dominates and the loader is
        keeping up", dismissing a 1.90x available win.
        """
        if not self.inputs_consistent:
            return (
                "No advice: the three timings do not describe the same "
                "configuration, so any headroom computed from them would be "
                "arithmetic rather than information."
            )
        if not self.overlap_is_meaningful:
            if self.constraint is Constraint.DATA_BOUND:
                return (
                    f"Compute is negligible here, so this is a data pipeline "
                    f"problem: {self.data_s * 1000:.2f} ms per batch against "
                    f"{self.compute_s * 1000:.2f} ms of compute. Compute "
                    f"optimizations cannot help."
                )
            return (
                f"Data loading is negligible here ({self.data_s * 1000:.2f} ms "
                f"against {self.compute_s * 1000:.2f} ms of compute), so compute "
                f"optimizations get essentially their full measured benefit. Note "
                f"this also means the measurement says nothing about a real data "
                f"pipeline."
            )

        # Poor overlap is the finding whenever both halves are substantial,
        # whichever of them is larger: the cheaper half is being paid for twice.
        if self.overlap_efficiency < 0.6:
            return (
                f"Fetch and compute are barely overlapping "
                f"({self.overlap_efficiency:.0%}), so each step pays for both in "
                f"sequence. Fixing the loader is worth up to "
                f"{self.pipeline_headroom:.2f}x and should come before any "
                f"compute change -- this is true even though compute is the "
                f"larger half."
                if self.constraint is Constraint.COMPUTE_BOUND
                else
                f"Fetch and compute are barely overlapping "
                f"({self.overlap_efficiency:.0%}), and fetching is the larger "
                f"half. More workers or prefetching is worth up to "
                f"{self.pipeline_headroom:.2f}x before any compute change."
            )

        # Overlap is working; now the larger half is genuinely the constraint.
        if self.constraint is Constraint.DATA_BOUND:
            return (
                f"The loader overlaps well ({self.overlap_efficiency:.0%}) but "
                f"fetching is simply slower than computing, so compute "
                f"optimizations are capped at {self.compute_headroom:.2f}x. "
                f"Faster storage, caching or cheaper transforms would move the "
                f"needle instead."
            )
        if self.constraint is Constraint.COMPUTE_BOUND:
            return (
                f"The loader overlaps well ({self.overlap_efficiency:.0%}) and "
                f"compute is the larger half, so compute optimizations are worth "
                f"doing -- though still capped at {self.compute_headroom:.2f}x by "
                f"the data floor, and further pipeline work only "
                f"{self.pipeline_headroom:.2f}x."
            )
        return (
            f"Neither half dominates and overlap is "
            f"{self.overlap_efficiency:.0%}. Compute work is worth up to "
            f"{self.compute_headroom:.2f}x and pipeline work up to "
            f"{self.pipeline_headroom:.2f}x; do the cheaper one first."
        )

def attribute(
    data_s: float,
    compute_s: float,
    combined_s: float,
    *,
    num_workers: int = 0,
    tolerance: float = 0.1,
) -> Bottleneck:
    """Classify a step's constraint from the three timings.

    ``num_workers`` is how many processes fetch in parallel, and it changes the
    answer: the constraint is decided on the effective rate ``data_s /
    num_workers`` rather than on single-batch latency, because parallel workers
    are what let a slow fetch keep up with a fast step.

    ``tolerance`` is the relative margin by which one half must exceed the other
    before it is called the constraint; within it, the verdict is BALANCED
    rather than a coin flip on noise.

    Note that the constraint names which half is *larger*, which is a different
    question from whether they overlap. See :meth:`Bottleneck.advice`.
    """
    for name, value in (("data_s", data_s), ("compute_s", compute_s),
                        ("combined_s", combined_s)):
        if value < 0.0:
            raise ValueError(f"{name} must be non-negative")

    effective = data_s / max(1, num_workers)
    if effective > compute_s * (1.0 + tolerance):
        constraint = Constraint.DATA_BOUND
    elif compute_s > effective * (1.0 + tolerance):
        constraint = Constraint.COMPUTE_BOUND
    else:
        constraint = Constraint.BALANCED

    return Bottleneck(
        data_s=data_s,
        compute_s=compute_s,
        combined_s=combined_s,
        constraint=constraint,
        num_workers=num_workers,
    )
