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


"""Pure-Python GPU memory profiling models, attribution, diagnostics, and reporting.

This module deliberately has NO PyTorch dependency (only ``numpy`` and the
standard library), matching :mod:`novatensor.measure.stats` and
:mod:`novatensor.measure.bottleneck` so all attribution rules, diagnostic
classification, and report generation can be unit-tested without CUDA or torch.

Every quantity carries explicit provenance: directly measured values are marked
``measured`` and derived/inferred quantities are marked ``estimated``. Aggregate
allocator counters are never presented as exact per-category attribution, and
high allocator-reserved memory is never mislabelled as a memory leak.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Mapping, Sequence

import numpy as np

BYTES_PER_KIB = 1024
BYTES_PER_MIB = 1024**2
BYTES_PER_GIB = 1024**3


def bytes_to_mib(num_bytes: int | float) -> float:
    """Convert bytes to binary mebibytes (MiB)."""
    return float(num_bytes) / BYTES_PER_MIB


def bytes_to_gib(num_bytes: int | float) -> float:
    """Convert bytes to binary gibibytes (GiB)."""
    return float(num_bytes) / BYTES_PER_GIB


def format_bytes(num_bytes: int | float) -> str:
    """Human-readable binary memory string (B, KiB, MiB, or GiB)."""
    val = float(num_bytes)
    abs_val = abs(val)
    if abs_val >= BYTES_PER_GIB:
        return f"{val / BYTES_PER_GIB:.2f} GiB"
    if abs_val >= BYTES_PER_MIB:
        return f"{val / BYTES_PER_MIB:.1f} MiB"
    if abs_val >= BYTES_PER_KIB:
        return f"{val / BYTES_PER_KIB:.1f} KiB"
    return f"{int(val)} B"


class AttributionKind(str, Enum):
    """Provenance of a reported memory quantity."""

    MEASURED = "measured"
    ESTIMATED = "estimated"
    UNAVAILABLE = "unavailable"


@dataclass(frozen=True)
class AttributedMemory:
    """A memory breakdown item with explicit measured-vs-estimated labelling."""

    name: str
    bytes_value: int
    kind: AttributionKind
    method: str
    note: str = ""

    @property
    def mib(self) -> float:
        return bytes_to_mib(self.bytes_value)

    @property
    def gib(self) -> float:
        return bytes_to_gib(self.bytes_value)

    @property
    def is_measured(self) -> bool:
        return self.kind is AttributionKind.MEASURED

    @property
    def is_estimated(self) -> bool:
        return self.kind is AttributionKind.ESTIMATED

    def describe(self) -> str:
        tag = self.kind.value
        base = f"{self.name}: {format_bytes(self.bytes_value)} [{tag}] ({self.method})"
        if self.note:
            return f"{base} -- {self.note}"
        return base


@dataclass(frozen=True)
class MemorySnapshot:
    """Point-in-time and window-peak CUDA memory telemetry."""

    allocated_bytes: int = 0
    reserved_bytes: int = 0
    peak_allocated_bytes: int = 0
    peak_reserved_bytes: int = 0
    free_device_bytes: int = 0
    total_device_bytes: int = 0
    allocator_stats: dict[str, int] = field(default_factory=dict)
    cuda_available: bool = True
    device_index: int | None = None
    device_name: str = ""
    label: str = ""

    @property
    def allocated_mib(self) -> float:
        return bytes_to_mib(self.allocated_bytes)

    @property
    def reserved_mib(self) -> float:
        return bytes_to_mib(self.reserved_bytes)

    @property
    def peak_allocated_mib(self) -> float:
        return bytes_to_mib(self.peak_allocated_bytes)

    @property
    def peak_reserved_mib(self) -> float:
        return bytes_to_mib(self.peak_reserved_bytes)

    @property
    def peak_allocated_gib(self) -> float:
        return bytes_to_gib(self.peak_allocated_bytes)

    @property
    def peak_reserved_gib(self) -> float:
        return bytes_to_gib(self.peak_reserved_bytes)

    @property
    def free_device_gib(self) -> float:
        return bytes_to_gib(self.free_device_bytes)

    @property
    def total_device_gib(self) -> float:
        return bytes_to_gib(self.total_device_bytes)

    @property
    def reserved_overhead_bytes(self) -> int:
        """Allocator-held but currently unallocated bytes at snapshot time."""
        return max(0, self.reserved_bytes - self.allocated_bytes)

    @property
    def peak_reserved_overhead_bytes(self) -> int:
        """Difference between peak reserved and peak allocated bytes."""
        return max(0, self.peak_reserved_bytes - self.peak_allocated_bytes)

    @property
    def peak_allocated_fraction(self) -> float:
        if self.total_device_bytes <= 0:
            return 0.0
        return self.peak_allocated_bytes / self.total_device_bytes

    @property
    def peak_reserved_fraction(self) -> float:
        if self.total_device_bytes <= 0:
            return 0.0
        return self.peak_reserved_bytes / self.total_device_bytes

    @property
    def headroom_bytes(self) -> int:
        """Estimated remaining capacity relative to peak reserved memory."""
        if self.total_device_bytes > 0:
            return max(0, self.total_device_bytes - self.peak_reserved_bytes)
        return max(0, self.free_device_bytes)


@dataclass(frozen=True)
class PhaseMemoryProfile:
    """Memory snapshots captured across training step phases."""

    before_step: MemorySnapshot | None = None
    after_forward: MemorySnapshot | None = None
    after_backward: MemorySnapshot | None = None
    after_optimizer: MemorySnapshot | None = None
    forward_peak_allocated_bytes: int = 0
    backward_peak_allocated_bytes: int = 0
    optimizer_peak_allocated_bytes: int = 0

    @property
    def forward_delta_bytes(self) -> int:
        if self.before_step is None or self.after_forward is None:
            return 0
        return self.after_forward.allocated_bytes - self.before_step.allocated_bytes

    @property
    def backward_delta_bytes(self) -> int:
        if self.after_forward is None or self.after_backward is None:
            return 0
        return self.after_backward.allocated_bytes - self.after_forward.allocated_bytes

    @property
    def optimizer_delta_bytes(self) -> int:
        if self.after_backward is None or self.after_optimizer is None:
            return 0
        return self.after_optimizer.allocated_bytes - self.after_backward.allocated_bytes


@dataclass(frozen=True)
class MemoryAttribution:
    """Workload-level attribution separating directly measured vs estimated buckets."""

    parameters: AttributedMemory
    buffers: AttributedMemory
    gradients: AttributedMemory
    optimizer_state: AttributedMemory
    activations: AttributedMemory
    temporary: AttributedMemory
    reserved: AttributedMemory
    free_device: AttributedMemory
    uncertainty_notes: tuple[str, ...] = field(default_factory=tuple)

    def items(self) -> tuple[AttributedMemory, ...]:
        return (
            self.parameters,
            self.buffers,
            self.gradients,
            self.optimizer_state,
            self.activations,
            self.temporary,
            self.reserved,
            self.free_device,
        )

    def describe(self) -> str:
        lines = [item.describe() for item in self.items()]
        for note in self.uncertainty_notes:
            lines.append(f"  limitation: {note}")
        return "\n".join(lines)


@dataclass(frozen=True)
class MemoryProfile:
    """Complete profiling outcome for a workload over a measurement window."""

    baseline: MemorySnapshot
    environment: dict[str, Any] = field(default_factory=dict)
    window_snapshots: tuple[MemorySnapshot, ...] = field(default_factory=tuple)
    peak_allocated_bytes: int = 0
    peak_reserved_bytes: int = 0
    step_peak_allocated_bytes: tuple[int, ...] = field(default_factory=tuple)
    step_end_allocated_bytes: tuple[int, ...] = field(default_factory=tuple)
    step_times_s: tuple[float, ...] = field(default_factory=tuple)
    phase_profile: PhaseMemoryProfile | None = None
    attribution: MemoryAttribution | None = None
    warmup_steps: int = 0
    measure_steps: int = 0
    growth_bytes_per_step: float = 0.0
    oom_occurred: bool = False
    error: str | None = None
    notes: tuple[str, ...] = field(default_factory=tuple)

    @property
    def ok(self) -> bool:
        return not self.oom_occurred and self.error is None

    @property
    def median_step_time_s(self) -> float | None:
        if not self.step_times_s:
            return None
        return float(np.median(np.asarray(self.step_times_s, dtype=np.float64)))

    @property
    def step_time_mad_s(self) -> float | None:
        if not self.step_times_s:
            return None
        arr = np.asarray(self.step_times_s, dtype=np.float64)
        med = float(np.median(arr))
        return float(1.4826 * np.median(np.abs(arr - med)))

    @property
    def peak_allocated_variability_bytes(self) -> int:
        if len(self.step_peak_allocated_bytes) < 2:
            return 0
        arr = np.asarray(self.step_peak_allocated_bytes, dtype=np.int64)
        return int(arr.max() - arr.min())

    def report(self, *, safety_margin_fraction: float = 0.10) -> str:
        """Human-readable standalone memory profile, attribution, and diagnostics."""
        diags = diagnose_memory(self, safety_margin_fraction=safety_margin_fraction)
        lines = ["Memory Profile"]
        lines.extend(_format_profile_lines(self, self.environment, diags))
        for note in self.notes:
            lines.append(f"  note: {note}")
        if self.error:
            lines.append(f"  error: {self.error}")
        return "\n".join(lines)


def _format_profile_lines(
    profile: MemoryProfile,
    environment: Mapping[str, Any],
    diagnostics: Sequence[MemoryDiagnostic],
) -> list[str]:
    """Shared formatter for environment, baseline metrics, attribution, and diagnostics."""
    b = profile.baseline
    gpu = environment.get("device_name", b.device_name or "unknown")
    total = environment.get("total_vram_bytes", b.total_device_bytes)
    free = environment.get("free_vram_bytes", b.free_device_bytes)
    torch_v = environment.get("torch_version", "unknown")
    cuda_v = environment.get("cuda_version") or "N/A"
    lines: list[str] = [
        f"  environment: {gpu} | VRAM {format_bytes(total)} total, "
        f"{format_bytes(free)} free | torch {torch_v}, CUDA {cuda_v}"
    ]
    med_s = profile.median_step_time_s
    mad_s = profile.step_time_mad_s
    tp_str = (
        f"{med_s * 1000:.2f} ms/step (MAD {mad_s * 1000:.2f} ms)"
        if med_s is not None and mad_s is not None
        else "N/A"
    )
    peak_alloc = max(profile.peak_allocated_bytes, b.peak_allocated_bytes)
    peak_res = max(profile.peak_reserved_bytes, b.peak_reserved_bytes)
    lines.append(
        f"  baseline [measured]: peak allocated {format_bytes(peak_alloc)}, "
        f"peak reserved {format_bytes(peak_res)}, "
        f"current allocated {format_bytes(b.allocated_bytes)}, "
        f"current reserved {format_bytes(b.reserved_bytes)}, "
        f"step {tp_str} (window: {profile.warmup_steps} warmup + "
        f"{profile.measure_steps} measured steps)"
    )
    if profile.attribution is not None:
        lines.append("  attribution:")
        for line in profile.attribution.describe().splitlines():
            lines.append(f"    {line}")
    if diagnostics:
        lines.append("  diagnostics:")
        for d in diagnostics:
            lines.append(f"    - {d.describe()}")
    else:
        lines.append("  diagnostics: no memory pressure issues detected")
    return lines


def estimate_step_growth_bytes(end_allocated_bytes: Sequence[int]) -> float:
    """Estimate linear per-step allocated memory growth (bytes/step) after warmup.

    Uses ordinary least squares slope across steady-state end-of-step allocated
    bytes. Returns 0.0 if fewer than 3 samples are present.
    """
    if len(end_allocated_bytes) < 3:
        return 0.0
    y = np.asarray(end_allocated_bytes, dtype=np.float64)
    x = np.arange(y.size, dtype=np.float64)
    x_mean = float(x.mean())
    denom = float(np.sum((x - x_mean) ** 2))
    if denom <= 0.0:
        return 0.0
    slope = float(np.sum((x - x_mean) * (y - y.mean())) / denom)
    return slope


class DiagnosticSeverity(str, Enum):
    INFO = "info"
    WARNING = "warning"
    CRITICAL = "critical"


class DiagnosticConfidence(str, Enum):
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


@dataclass(frozen=True)
class MemoryDiagnostic:
    """One evidence-backed memory bottleneck or allocator finding."""

    code: str
    title: str
    severity: DiagnosticSeverity
    confidence: DiagnosticConfidence
    evidence: str
    recommendation: str
    limitations: str = ""
    requires_process_restart: bool = False

    def describe(self) -> str:
        restart = " [requires process restart / pre-CUDA init]" if self.requires_process_restart else ""
        base = (
            f"[{self.severity.value.upper()} | {self.confidence.value} confidence] "
            f"{self.title}: {self.evidence} -> {self.recommendation}{restart}"
        )
        if self.limitations:
            return f"{base} (note: {self.limitations})"
        return base


def diagnose_memory(
    profile: MemoryProfile,
    *,
    safety_margin_fraction: float = 0.10,
    oom_observed: bool = False,
) -> tuple[MemoryDiagnostic, ...]:
    """Identify memory pressure, allocator behavior, spikes, and growth patterns.

    Never labels high reserved memory alone as a leak: PyTorch's CUDA caching
    allocator retains freed blocks for reuse.
    """
    findings: list[MemoryDiagnostic] = []
    snap = profile.baseline
    peak_alloc = max(profile.peak_allocated_bytes, snap.peak_allocated_bytes)
    peak_res = max(profile.peak_reserved_bytes, snap.peak_reserved_bytes)
    total = snap.total_device_bytes

    if oom_observed or profile.oom_occurred:
        findings.append(
            MemoryDiagnostic(
                code="oom_observed",
                title="CUDA Out-of-Memory occurred",
                severity=DiagnosticSeverity.CRITICAL,
                confidence=DiagnosticConfidence.HIGH,
                evidence=(
                    f"Workload ran out of GPU memory (peak allocated "
                    f"{format_bytes(peak_alloc)}, device total {format_bytes(total)})"
                ),
                recommendation=(
                    "Enable mixed precision (BF16/FP16), activation checkpointing, "
                    "or reduce batch size with gradient accumulation."
                ),
            )
        )

    if not snap.cuda_available:
        findings.append(
            MemoryDiagnostic(
                code="cuda_unavailable",
                title="CUDA memory profiling unavailable",
                severity=DiagnosticSeverity.INFO,
                confidence=DiagnosticConfidence.HIGH,
                evidence="Workload ran without an active CUDA device.",
                recommendation="Run on a CUDA-capable GPU to collect VRAM measurements.",
            )
        )
        return tuple(findings)

    # 1. Peak utilization & VRAM headroom
    if total > 0:
        alloc_frac = peak_alloc / total
        headroom = max(0, total - peak_res)
        headroom_frac = headroom / total
        if alloc_frac >= 0.85:
            findings.append(
                MemoryDiagnostic(
                    code="high_peak_allocated",
                    title="High peak allocated memory relative to VRAM",
                    severity=DiagnosticSeverity.CRITICAL,
                    confidence=DiagnosticConfidence.HIGH,
                    evidence=(
                        f"Peak allocated {format_bytes(peak_alloc)} is "
                        f"{alloc_frac:.1%} of {format_bytes(total)} device VRAM."
                    ),
                    recommendation=(
                        "Reduce activation/parameter precision via AMP or apply "
                        "activation checkpointing to restore safety headroom."
                    ),
                )
            )
        elif alloc_frac >= 0.70:
            findings.append(
                MemoryDiagnostic(
                    code="elevated_peak_allocated",
                    title="Elevated peak allocated memory",
                    severity=DiagnosticSeverity.WARNING,
                    confidence=DiagnosticConfidence.HIGH,
                    evidence=(
                        f"Peak allocated {format_bytes(peak_alloc)} is "
                        f"{alloc_frac:.1%} of {format_bytes(total)} device VRAM."
                    ),
                    recommendation=(
                        "Evaluate mixed precision or activation checkpointing "
                        "before increasing model or batch size."
                    ),
                )
            )

        if headroom_frac < safety_margin_fraction:
            findings.append(
                MemoryDiagnostic(
                    code="low_vram_headroom",
                    title="Insufficient VRAM safety headroom",
                    severity=(
                        DiagnosticSeverity.CRITICAL
                        if headroom_frac < 0.03
                        else DiagnosticSeverity.WARNING
                    ),
                    confidence=DiagnosticConfidence.HIGH,
                    evidence=(
                        f"Remaining headroom above peak reserved is "
                        f"{format_bytes(headroom)} ({headroom_frac:.1%}), below "
                        f"target margin {safety_margin_fraction:.0%}."
                    ),
                    recommendation=(
                        "Adopt a memory-reducing optimization or lower batch size "
                        "to keep a safety buffer against shape/input spikes."
                    ),
                )
            )

    # 2. Allocated vs reserved gap (explicitly NOT labelled as a leak!)
    gap = max(0, peak_res - peak_alloc)
    if peak_res > 0 and gap > max(64 * BYTES_PER_MIB, int(0.25 * peak_res)):
        findings.append(
            MemoryDiagnostic(
                code="reserved_allocated_gap",
                title="Large gap between allocator-reserved and tensor-allocated memory",
                severity=DiagnosticSeverity.INFO,
                confidence=DiagnosticConfidence.HIGH,
                evidence=(
                    f"Peak reserved {format_bytes(peak_res)} exceeds peak allocated "
                    f"{format_bytes(peak_alloc)} by {format_bytes(gap)} "
                    f"({gap / peak_res:.1%})."
                ),
                recommendation=(
                    "Note that PyTorch's CUDA caching allocator intentionally retains "
                    "freed blocks for fast reuse; high reserved memory alone is NOT a "
                    "memory leak. Only investigate fragmentation if alloc retries or OOMs occur."
                ),
                limitations=(
                    "Reserved-vs-allocated difference reflects caching behavior and "
                    "block granularity, not necessarily wasted or leaked memory."
                ),
            )
        )

    # 3. Allocator fragmentation signals from supported memory_stats() counters
    stats: Mapping[str, int] = snap.allocator_stats
    retries = int(stats.get("num_alloc_retries", 0))
    ooms = int(stats.get("num_ooms", 0))
    inactive_split = int(stats.get("inactive_split_bytes.all.current", 0))
    inactive_split_peak = int(stats.get("inactive_split_bytes.all.peak", 0))
    split_bytes = max(inactive_split, inactive_split_peak)
    if retries > 0 or ooms > 0 or (
        peak_res > 0 and split_bytes > max(32 * BYTES_PER_MIB, int(0.20 * peak_res))
    ):
        findings.append(
            MemoryDiagnostic(
                code="allocator_fragmentation",
                title="CUDA allocator fragmentation or allocation pressure",
                severity=(
                    DiagnosticSeverity.WARNING
                    if retries > 0 or ooms > 0
                    else DiagnosticSeverity.INFO
                ),
                confidence=(
                    DiagnosticConfidence.HIGH
                    if retries > 0 or ooms > 0
                    else DiagnosticConfidence.MEDIUM
                ),
                evidence=(
                    f"num_alloc_retries={retries}, num_ooms={ooms}, "
                    f"inactive_split_bytes={format_bytes(split_bytes)}."
                ),
                recommendation=(
                    "Consider configuring PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "
                    "(or tuning max_split_size_mb) before launching Python/initializing CUDA."
                ),
                limitations=(
                    "NovaTensor never mutates process-wide allocator environment settings "
                    "during an active run."
                ),
                requires_process_restart=True,
            )
        )

    # 4. Phase spikes (forward / backward / optimizer)
    phase = profile.phase_profile
    if phase is not None and phase.before_step is not None:
        base_live = max(1, phase.before_step.allocated_bytes)
        phase_peaks = [
            ("forward", phase.forward_peak_allocated_bytes),
            ("backward", phase.backward_peak_allocated_bytes),
            ("optimizer", phase.optimizer_peak_allocated_bytes),
        ]
        max_phase, max_val = max(phase_peaks, key=lambda kv: kv[1])
        spike = max_val - phase.before_step.allocated_bytes
        if max_val > 0 and spike > max(32 * BYTES_PER_MIB, int(0.5 * base_live)):
            rec = {
                "forward": (
                    "Forward activation storage dominates the spike; evaluate "
                    "mixed precision (AMP) and activation checkpointing."
                ),
                "backward": (
                    "Backward temporary/gradient buffers dominate the spike; evaluate "
                    "AMP, activation checkpointing, or smaller micro-batches."
                ),
                "optimizer": (
                    "Optimizer-step spike detected (likely lazy state init or temporary "
                    "parameter buffers); verify steady-state steps after first optimizer update."
                ),
            }[max_phase]
            findings.append(
                MemoryDiagnostic(
                    code=f"phase_spike_{max_phase}",
                    title=f"Memory spike during {max_phase} phase",
                    severity=DiagnosticSeverity.INFO,
                    confidence=DiagnosticConfidence.MEDIUM,
                    evidence=(
                        f"{max_phase.capitalize()} peak allocated reached "
                        f"{format_bytes(max_val)} (+{format_bytes(spike)} over "
                        f"pre-step {format_bytes(phase.before_step.allocated_bytes)})."
                    ),
                    recommendation=rec,
                    limitations=(
                        "Phase peak reflects allocator active bytes across the phase "
                        "window and may combine activations with temporary workspace tensors."
                    ),
                )
            )

    # 5. Steady-state allocated memory growth across iterations
    if len(profile.step_end_allocated_bytes) >= 3:
        first = profile.step_end_allocated_bytes[0]
        last = profile.step_end_allocated_bytes[-1]
        total_growth = last - first
        # Require substantial net growth beyond minor fragmentation/rounding (> 1 MiB and > 5% of baseline)
        threshold = max(BYTES_PER_MIB, int(0.05 * max(1, first)))
        if profile.growth_bytes_per_step > 0 and total_growth > threshold:
            findings.append(
                MemoryDiagnostic(
                    code="iteration_memory_growth",
                    title="Allocated memory grew across steady-state iterations",
                    severity=DiagnosticSeverity.WARNING,
                    confidence=DiagnosticConfidence.MEDIUM,
                    evidence=(
                        f"Post-warmup end-of-step allocated memory increased from "
                        f"{format_bytes(first)} to {format_bytes(last)} "
                        f"(~{format_bytes(profile.growth_bytes_per_step)}/step over "
                        f"{len(profile.step_end_allocated_bytes)} steps)."
                    ),
                    recommendation=(
                        "Check for retained computation graphs (e.g. storing loss tensors "
                        "without .detach()/.item()), growing history lists, or dynamic caches."
                    ),
                    limitations=(
                        "Observed over a short profiling window; confirm over more steps "
                        "if dynamic sequence lengths or lazy caches are used."
                    ),
                )
            )

    return tuple(findings)


@dataclass(frozen=True)
class MemoryCandidateResult:
    """Outcome of evaluating one candidate memory optimization strategy."""

    name: str
    accepted: bool
    reason: str
    baseline_peak_allocated_bytes: int
    candidate_peak_allocated_bytes: int
    baseline_peak_reserved_bytes: int
    candidate_peak_reserved_bytes: int
    baseline_step_ms: float | None = None
    candidate_step_ms: float | None = None
    speedup: float | None = None
    equivalence_summary: str = ""
    out_of_memory: bool = False
    error: str | None = None

    @property
    def allocated_reduction_bytes(self) -> int:
        return self.baseline_peak_allocated_bytes - self.candidate_peak_allocated_bytes

    @property
    def allocated_reduction_pct(self) -> float:
        if self.baseline_peak_allocated_bytes <= 0:
            return 0.0
        return (self.allocated_reduction_bytes / self.baseline_peak_allocated_bytes) * 100.0

    @property
    def reserved_reduction_bytes(self) -> int:
        return self.baseline_peak_reserved_bytes - self.candidate_peak_reserved_bytes

    @property
    def reserved_reduction_pct(self) -> float:
        if self.baseline_peak_reserved_bytes <= 0:
            return 0.0
        return (self.reserved_reduction_bytes / self.baseline_peak_reserved_bytes) * 100.0

    @property
    def throughput_change_pct(self) -> float | None:
        if self.speedup is None:
            return None
        return (self.speedup - 1.0) * 100.0

    def describe(self) -> str:
        mark = "KEEP" if self.accepted else "SKIP"
        if self.out_of_memory:
            return f"[{mark}] {self.name}: out of memory ({self.reason})"
        if self.error:
            return f"[{mark}] {self.name}: {self.error} ({self.reason})"
        mem_part = (
            f"peak alloc {format_bytes(self.baseline_peak_allocated_bytes)} -> "
            f"{format_bytes(self.candidate_peak_allocated_bytes)} "
            f"({self.allocated_reduction_pct:+.1f}%)"
        )
        tp_part = (
            f", throughput {self.throughput_change_pct:+.1f}% ({self.speedup:.2f}x)"
            if self.speedup is not None and self.throughput_change_pct is not None
            else ""
        )
        return f"[{mark}] {self.name}: {mem_part}{tp_part} -- {self.reason}"


@dataclass(frozen=True)
class MemoryReport:
    """Structured memory profiling, diagnostic, and optimization report."""

    environment: dict[str, Any]
    baseline_profile: MemoryProfile
    diagnostics: tuple[MemoryDiagnostic, ...] = field(default_factory=tuple)
    candidates: tuple[MemoryCandidateResult, ...] = field(default_factory=tuple)
    selected_configuration: str = "fp32 baseline"
    goal: str = "balanced"
    safety_status: str = "unknown"
    validation_status: str = "not run"
    limitations: tuple[str, ...] = field(default_factory=tuple)
    user_actions: tuple[str, ...] = field(default_factory=tuple)
    batch_size_advice: str = ""

    def describe(self) -> str:
        lines: list[str] = ["Memory Optimization Report"]
        lines.extend(
            _format_profile_lines(
                self.baseline_profile, self.environment, self.diagnostics
            )
        )

        # Optimization results
        if self.candidates:
            lines.append(f"  experiments (goal={self.goal}):")
            for c in self.candidates:
                lines.append(f"    {c.describe()}")
        else:
            lines.append("  experiments: no candidate strategies tested")

        if self.batch_size_advice:
            lines.append(f"  batch-size note: {self.batch_size_advice}")

        # Final status
        lines.append(
            f"  selected: {self.selected_configuration} | "
            f"safety: {self.safety_status} | validation: {self.validation_status}"
        )
        for lim in self.limitations:
            lines.append(f"  limitation: {lim}")
        for act in self.user_actions:
            lines.append(f"  action required: {act}")
        return "\n".join(lines)
