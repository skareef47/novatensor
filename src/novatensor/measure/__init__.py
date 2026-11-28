"""Measurement layer: timing collection and evidence-gated comparison."""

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
    "Comparison",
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
