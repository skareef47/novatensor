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


"""Pure-Python compilation evaluation models, payback analysis, and reporting.

This module deliberately has NO PyTorch dependency (only standard library and
``numpy`` via sibling ``measure`` modules), matching :mod:`novatensor.measure.stats`
and :mod:`novatensor.measure.memory` so all payback arithmetic, verdict rules,
and report formatting are unit-testable without PyTorch or a GPU.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Any

from novatensor.measure.memory import format_bytes

if TYPE_CHECKING:
    from novatensor.capabilities import Capabilities
    from novatensor.measure.stats import Comparison, Summary, WallClockComparison
    from novatensor.policy import Decision, EquivalenceCheck


class CompileVerdict(str, Enum):
    """Recommendation produced by the Intelligent Compilation Engine."""

    USE_COMPILED = "USE_COMPILED"
    KEEP_EAGER = "KEEP_EAGER"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"
    COMPILATION_UNAVAILABLE = "COMPILATION_UNAVAILABLE"


@dataclass(frozen=True)
class CompileCapability:
    """Whether ``torch.compile`` can evaluate the requested backend on this machine."""

    available: bool
    torch_version: str
    backend: str
    mode: str | None = None
    device_type: str = "cpu"
    reason: str | None = None
    available_backends: tuple[str, ...] = ()

    def describe(self) -> str:
        target = f"backend={self.backend}" + (f", mode={self.mode}" if self.mode else "")
        if self.available:
            return f"torch.compile available ({target}, {self.device_type}, torch {self.torch_version})"
        return (
            f"torch.compile unavailable ({target}, {self.device_type}, "
            f"torch {self.torch_version}): {self.reason or 'unsupported environment'}"
        )


@dataclass(frozen=True)
class CompilerDiagnostics:
    """Graph-break and compiler diagnostic summary captured during evaluation.

    ``complete_detection`` is explicitly False whenever the underlying tracer
    cannot guarantee full coverage (for example ``torch._dynamo.explain`` only
    inspects a single sample forward pass).
    """

    available: bool
    graph_count: int | None = None
    graph_breaks: int | None = None
    break_reasons: tuple[str, ...] = ()
    ops_count: int | None = None
    warnings: tuple[str, ...] = ()
    unsupported_reason: str | None = None
    complete_detection: bool = False
    limitation_note: str = (
        "Diagnostics reflect sample-batch forward tracing only; complete "
        "graph-break detection across dynamic shapes, control flow, or backward "
        "hooks cannot be guaranteed."
    )

    def describe(self) -> str:
        if not self.available:
            reason = self.unsupported_reason or "compiler diagnostics unavailable"
            return f"diagnostics unavailable ({reason})"
        parts: list[str] = []
        if self.graph_count is not None:
            parts.append(f"graphs={self.graph_count}")
        if self.graph_breaks is not None:
            parts.append(f"graph_breaks={self.graph_breaks}")
        if self.ops_count is not None:
            parts.append(f"traced_ops={self.ops_count}")
        if self.warnings:
            parts.append(f"warnings={len(self.warnings)}")
        if not self.complete_detection:
            parts.append("partial detection only")
        base = ", ".join(parts) if parts else "diagnostics collected"
        if self.break_reasons:
            base += f"; breaks: {'; '.join(self.break_reasons[:3])}"
        return base


@dataclass(frozen=True)
class CompileCandidateConfig:
    """One ``torch.compile`` configuration candidate to evaluate."""

    backend: str = "inductor"
    mode: str | None = None
    fullgraph: bool = False
    dynamic: bool | None = None

    @property
    def name(self) -> str:
        bits = [f"backend={self.backend}"]
        if self.mode is not None:
            bits.append(f"mode={self.mode}")
        if self.fullgraph:
            bits.append("fullgraph=True")
        if self.dynamic is not None:
            bits.append(f"dynamic={self.dynamic}")
        return f"torch.compile({', '.join(bits)})"

    def compile_kwargs(self) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "backend": self.backend,
            "fullgraph": self.fullgraph,
        }
        if self.mode is not None:
            kwargs["mode"] = self.mode
        if self.dynamic is not None:
            kwargs["dynamic"] = self.dynamic
        return kwargs


def estimate_payback_steps(
    overhead_s: float,
    eager_step_s: float,
    compiled_step_s: float,
) -> int | None:
    """Estimate training steps required to recover compilation overhead.

    Returns ``None`` whenever compiled steady-state execution is not faster
    than eager execution (``compiled_step_s >= eager_step_s``) or inputs are
    non-finite.
    """
    if not (
        math.isfinite(overhead_s)
        and math.isfinite(eager_step_s)
        and math.isfinite(compiled_step_s)
    ):
        return None
    per_step_gain = eager_step_s - compiled_step_s
    if per_step_gain <= 0.0:
        return None
    if overhead_s <= 0.0:
        return 0
    return int(math.ceil(overhead_s / per_step_gain))


@dataclass(frozen=True)
class CompileCandidateResult:
    """Complete evaluation outcome for one compiled candidate configuration."""

    config: CompileCandidateConfig
    verdict: CompileVerdict
    decision: Decision
    compile_overhead_s: float = 0.0
    steady: Comparison | None = None
    wall: WallClockComparison | None = None
    equivalence: EquivalenceCheck | None = None
    eager_median_ms: float | None = None
    compiled_median_ms: float | None = None
    eager_peak_allocated_bytes: int = 0
    compiled_peak_allocated_bytes: int = 0
    eager_peak_reserved_bytes: int = 0
    compiled_peak_reserved_bytes: int = 0
    payback_steps: int | None = None
    diagnostics: CompilerDiagnostics | None = None
    out_of_memory: bool = False
    error: str | None = None

    @property
    def accepted(self) -> bool:
        return self.verdict is CompileVerdict.USE_COMPILED

    @property
    def speedup(self) -> float:
        return self.steady.speedup if self.steady is not None else 1.0

    @property
    def memory_delta_bytes(self) -> int:
        return self.compiled_peak_allocated_bytes - self.eager_peak_allocated_bytes

    def describe(self) -> str:
        mark = "KEEP" if self.accepted else "SKIP"
        if self.out_of_memory:
            return f"[{mark}] {self.config.name}: out of GPU memory ({self.decision.reason})"
        if self.error:
            return f"[{mark}] {self.config.name}: {self.error} ({self.decision.reason})"
        parts = [f"verdict={self.verdict.value}"]
        if self.steady is not None:
            parts.append(f"speedup={self.steady.speedup:.2f}x")
        if self.compile_overhead_s > 0.0:
            parts.append(f"compile_overhead={self.compile_overhead_s:.2f}s")
        if self.payback_steps is not None:
            parts.append(f"payback={self.payback_steps} steps")
        if self.eager_peak_allocated_bytes > 0 or self.compiled_peak_allocated_bytes > 0:
            parts.append(
                f"peak_alloc={format_bytes(self.eager_peak_allocated_bytes)}->"
                f"{format_bytes(self.compiled_peak_allocated_bytes)}"
            )
        return f"[{mark}] {self.config.name}: {', '.join(parts)} -- {self.decision.reason}"


@dataclass
class CompileResult:
    """Recommendation and evidence produced by :func:`novatensor.tune_compile`."""

    capabilities: Capabilities
    capability: CompileCapability
    verdict: CompileVerdict
    reason: str
    eager_summary: Summary | None = None
    eager_peak_allocated_bytes: int = 0
    eager_peak_reserved_bytes: int = 0
    selected_config: CompileCandidateConfig | None = None
    candidates: tuple[CompileCandidateResult, ...] = ()
    planned_steps: int | None = None
    loader: Any | None = None

    @property
    def should_compile(self) -> bool:
        return self.verdict is CompileVerdict.USE_COMPILED

    @property
    def winning_candidate(self) -> CompileCandidateResult | None:
        if self.selected_config is None:
            return None
        for c in self.candidates:
            if c.config.name == self.selected_config.name and c.accepted:
                return c
        return None

    @property
    def speedup(self) -> float:
        win = self.winning_candidate
        return win.speedup if win is not None else 1.0

    @property
    def payback_steps(self) -> int | None:
        win = self.winning_candidate
        return win.payback_steps if win is not None else None

    def prepare(self, model: Any) -> Any:
        """Return a compiled model only when :attr:`verdict` is ``USE_COMPILED``.

        Leaves ``model`` untouched and returns it unchanged otherwise.
        """
        if not self.should_compile or self.selected_config is None:
            return model
        import torch

        return torch.compile(model, **self.selected_config.compile_kwargs())

    def compile_model(self, model: Any) -> Any:
        """Alias for :meth:`prepare`."""
        return self.prepare(model)

    def report(self) -> str:
        """Human-readable compilation evaluation report."""
        lines = [
            f"NovaTensor Compile Evaluation on {self.capabilities.summary()}",
            f"  capability: {self.capability.describe()}",
        ]
        if self.eager_summary is not None:
            lines.append(
                f"  eager baseline: {self.eager_summary.median_s * 1000:.2f} ms/step "
                f"(MAD {self.eager_summary.mad_s * 1000:.2f} ms, n={self.eager_summary.n}), "
                f"peak alloc {format_bytes(self.eager_peak_allocated_bytes)}, "
                f"peak reserved {format_bytes(self.eager_peak_reserved_bytes)}"
            )
        else:
            lines.append("  eager baseline: not measured")

        if self.planned_steps is not None:
            lines.append(f"  planned training steps: {self.planned_steps}")

        if self.candidates:
            lines.append("  candidates:")
            for cand in self.candidates:
                lines.append(f"    {cand.describe()}")
                if cand.compiled_median_ms is not None and cand.eager_median_ms is not None:
                    lines.append(
                        f"      timing: eager {cand.eager_median_ms:.2f} ms/step -> "
                        f"compiled {cand.compiled_median_ms:.2f} ms/step "
                        f"(overhead {cand.compile_overhead_s:.2f}s)"
                    )
                if cand.equivalence is not None:
                    eq = cand.equivalence
                    lines.append(
                        f"      equivalence: direction_deviation={eq.direction_deviation:.2e}, "
                        f"norm_ratio={eq.norm_ratio:.4f}, batches={eq.batches_compared}, "
                        f"non_finite={eq.produced_non_finite}"
                    )
                if cand.diagnostics is not None:
                    lines.append(f"      diagnostics: {cand.diagnostics.describe()}")
                    if cand.diagnostics.available and not cand.diagnostics.complete_detection:
                        lines.append(f"      note: {cand.diagnostics.limitation_note}")
        else:
            lines.append("  candidates: none evaluated")

        win = self.winning_candidate
        if win is not None:
            payback_str = (
                f"{win.payback_steps} steps"
                if win.payback_steps is not None
                else "N/A"
            )
            lines.append(
                f"  selected: {win.config.name} | speedup={win.speedup:.2f}x | "
                f"compile_overhead={win.compile_overhead_s:.2f}s | "
                f"payback={payback_str}"
            )
        lines.append(f"  recommendation: {self.verdict.value} -- {self.reason}")
        return "\n".join(lines)
