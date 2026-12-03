"""NovaTensor: automatic, verified training-configuration discovery for PyTorch.

NovaTensor does not invent new ways to make PyTorch fast. Every optimization it
applies already ships with PyTorch -- automatic mixed precision, channels_last
memory format, cuDNN autotuning, and DataLoader worker and prefetch tuning. It
also reports whether torch.compile can build on the machine, but does not apply
or tune it. What NovaTensor adds is finding the right combination for *your*
hardware, proving on your machine that each one actually helped, and refusing to
apply the ones that did not.

The decision core (`novatensor.measure`, `novatensor.policy`) deliberately does
not import torch, so the logic deciding whether to alter someone's training run
is testable without a GPU.
"""

from novatensor.measure import (
    Comparison,
    Summary,
    Verdict,
    WallClockComparison,
    compare,
    compare_wall_clock,
    summarize,
)
from novatensor.policy import Decision, EquivalenceCheck, Risk, should_accept
from novatensor.tune import Trial, TuneResult, tune

#: Single source of truth for the version; pyproject.toml reads this.
__version__ = "0.1.2"

__all__ = [
    "Comparison",
    "Decision",
    "EquivalenceCheck",
    "Risk",
    "Summary",
    "Verdict",
    "WallClockComparison",
    "compare",
    "compare_wall_clock",
    "should_accept",
    "summarize",
    "Trial",
    "TuneResult",
    "tune",
    "__version__",
]
