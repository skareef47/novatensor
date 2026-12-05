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


"""Measurement layer: timing collection and evidence-gated comparison."""

from novatensor.measure.bottleneck import Bottleneck, Constraint, attribute
from novatensor.measure.compile import (
    CompileCandidateConfig,
    CompileCandidateResult,
    CompileCapability,
    CompileResult,
    CompileVerdict,
    CompilerDiagnostics,
    estimate_payback_steps,
)
from novatensor.measure.memory import (
    BYTES_PER_GIB,
    BYTES_PER_KIB,
    BYTES_PER_MIB,
    AttributedMemory,
    AttributionKind,
    DiagnosticConfidence,
    DiagnosticSeverity,
    MemoryAttribution,
    MemoryCandidateResult,
    MemoryDiagnostic,
    MemoryProfile,
    MemoryReport,
    MemorySnapshot,
    PhaseMemoryProfile,
    bytes_to_gib,
    bytes_to_mib,
    diagnose_memory,
    estimate_step_growth_bytes,
    format_bytes,
)
from novatensor.measure.throughput import (
    BatchResult,
    BatchSizeFinding,
    bounded_candidate_sizes,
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
    "AttributedMemory",
    "AttributionKind",
    "BYTES_PER_GIB",
    "BYTES_PER_KIB",
    "BYTES_PER_MIB",
    "BatchResult",
    "BatchSizeFinding",
    "Bottleneck",
    "CompileCandidateConfig",
    "CompileCandidateResult",
    "CompileCapability",
    "CompileResult",
    "CompileVerdict",
    "CompilerDiagnostics",
    "DiagnosticConfidence",
    "DiagnosticSeverity",
    "MemoryAttribution",
    "MemoryCandidateResult",
    "MemoryDiagnostic",
    "MemoryProfile",
    "MemoryReport",
    "MemorySnapshot",
    "PhaseMemoryProfile",
    "bounded_candidate_sizes",
    "bytes_to_gib",
    "bytes_to_mib",
    "candidate_sizes",
    "diagnose_memory",
    "estimate_payback_steps",
    "estimate_step_growth_bytes",
    "format_bytes",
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
