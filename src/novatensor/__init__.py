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
    AttributedMemory,
    AttributionKind,
    Comparison,
    CompileCandidateConfig,
    CompileCandidateResult,
    CompileCapability,
    CompileResult,
    CompileVerdict,
    CompilerDiagnostics,
    DiagnosticConfidence,
    DiagnosticSeverity,
    MemoryAttribution,
    MemoryCandidateResult,
    MemoryDiagnostic,
    MemoryProfile,
    MemoryReport,
    MemorySnapshot,
    Summary,
    Verdict,
    WallClockComparison,
    compare,
    compare_wall_clock,
    diagnose_memory,
    estimate_payback_steps,
    summarize,
)
from novatensor.policy import (
    Decision,
    EquivalenceCheck,
    MemoryCheck,
    MemoryGoal,
    Risk,
    decide_compile,
    should_accept,
    should_accept_memory,
)
from novatensor.tune import (
    Trial,
    TuneResult,
    profile_memory,
    tune,
    tune_compile,
    tune_memory,
)

#: Single source of truth for the version; pyproject.toml reads this.
__version__ = "0.2.0"

__all__ = [
    "AttributedMemory",
    "AttributionKind",
    "Comparison",
    "CompileCandidateConfig",
    "CompileCandidateResult",
    "CompileCapability",
    "CompileResult",
    "CompileVerdict",
    "CompilerDiagnostics",
    "Decision",
    "DiagnosticConfidence",
    "DiagnosticSeverity",
    "EquivalenceCheck",
    "MemoryAttribution",
    "MemoryCandidateResult",
    "MemoryCheck",
    "MemoryDiagnostic",
    "MemoryGoal",
    "MemoryProfile",
    "MemoryReport",
    "MemorySnapshot",
    "Risk",
    "Summary",
    "Verdict",
    "WallClockComparison",
    "compare",
    "compare_wall_clock",
    "decide_compile",
    "diagnose_memory",
    "estimate_payback_steps",
    "profile_memory",
    "should_accept",
    "should_accept_memory",
    "summarize",
    "Trial",
    "TuneResult",
    "tune",
    "tune_compile",
    "tune_memory",
    "__version__",
]
