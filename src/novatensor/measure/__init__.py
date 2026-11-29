"""Measurement layer: timing collection and evidence-gated comparison."""

from novatensor.measure.bottleneck import Bottleneck, Constraint, attribute
from novatensor.measure.throughput import (
    BatchResult,
    BatchSizeFinding,
    candidate_sizes,
    summarize_batch_search,
)
from novatensor.measure.convergence import (
    ConvergenceComparison,
    ConvergenceVerdict,
    compare_convergence,
)

from novatensor.measure.stats import (
    Comparison,
    Summary,
    WallClockComparison,
    Verdict,
    compare,
    compare_wall_clock,
    drop_warmup,
    summarize,
)

__all__ = [
    "BatchResult",
    "BatchSizeFinding",
    "Bottleneck",
    "candidate_sizes",
    "summarize_batch_search",
    "Comparison",
    "Constraint",
    "attribute",
    "ConvergenceComparison",
    "ConvergenceVerdict",
    "compare_convergence",
    "Summary",
    "WallClockComparison",
    "Verdict",
    "compare",
    "compare_wall_clock",
    "drop_warmup",
    "summarize",
]
