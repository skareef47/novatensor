"""Measurement layer: timing collection and evidence-gated comparison."""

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
    "Summary",
    "WallClockComparison",
    "Verdict",
    "compare",
    "compare_wall_clock",
    "drop_warmup",
    "summarize",
]
