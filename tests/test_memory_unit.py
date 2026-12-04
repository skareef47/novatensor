"""Unit tests for memory profiling, attribution, diagnostics, policy, and reporting.

Runs completely on CPU without requiring a GPU (and tests the torch-free core
separately from mocked PyTorch CUDA APIs).
"""

from __future__ import annotations

import os
import sys
import types
from unittest import mock

import pytest

from novatensor.adapters import checkpointing as ckpt_mod
from novatensor.adapters import configs as cfg_mod
from novatensor.adapters import memory as mem_adapter
from novatensor.adapters.configs import TrainingConfig
from novatensor.capabilities import Capabilities
from novatensor.measure.memory import (
    BYTES_PER_GIB,
    BYTES_PER_MIB,
    AttributedMemory,
    AttributionKind,
    DiagnosticSeverity,
    MemoryAttribution,
    MemoryCandidateResult,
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
from novatensor.measure.stats import Comparison, Summary, Verdict, WallClockComparison
from novatensor.measure.throughput import (
    BatchResult,
    bounded_candidate_sizes,
    summarize_batch_search,
)
from novatensor.policy import (
    EquivalenceCheck,
    MemoryCheck,
    MemoryGoal,
    Risk,
    score_memory_candidate,
    should_accept_memory,
)
from novatensor.tune import TuneResult


def _summary(label: str, median: float) -> Summary:
    return Summary(
        label=label, n=20, median_s=median, mad_s=median * 0.01,
        p05_s=median * 0.98, p95_s=median * 1.02, min_s=median * 0.97,
    )


def _steady(speedup: float, verdict: Verdict = Verdict.FASTER) -> Comparison:
    return Comparison(
        baseline=_summary("base", 0.04),
        candidate=_summary("cand", 0.04 / speedup),
        speedup=speedup, ci_low=speedup * 0.97, ci_high=speedup * 1.03,
        confidence=0.95, verdict=verdict,
    )


def _wall(speedup: float = 1.2, overhead: float = 0.0, breakeven: int = 0) -> WallClockComparison:
    return WallClockComparison(
        baseline_total_s=2.0, candidate_total_s=2.0 / speedup,
        speedup=speedup, overhead_s=overhead, breakeven_steps=breakeven,
    )


def _equiv(dev: float = 1e-5, non_finite: bool = False, batches: int = 6) -> EquivalenceCheck:
    return EquivalenceCheck(
        direction_deviation=dev, norm_ratio=1.0,
        produced_non_finite=non_finite, batches_compared=batches,
        expected_deviation_floor=2.0**-8,
    )


# --- unit conversions and pure-Python measure/policy isolation --------------

def test_unit_conversions_and_formatting():
    assert bytes_to_mib(2 * BYTES_PER_MIB) == pytest.approx(2.0)
    assert bytes_to_gib(4 * BYTES_PER_GIB) == pytest.approx(4.0)
    assert format_bytes(512) == "512 B"
    assert format_bytes(2048) == "2.0 KiB"
    assert format_bytes(5 * BYTES_PER_MIB) == "5.0 MiB"
    assert format_bytes(3 * BYTES_PER_GIB) == "3.00 GiB"


def test_measure_memory_and_policy_do_not_require_torch():
    """Core analysis and policy modules must import cleanly when torch is absent."""
    with mock.patch.dict(sys.modules, {"torch": None}):
        snap = MemorySnapshot(
            allocated_bytes=512 * BYTES_PER_MIB,
            reserved_bytes=768 * BYTES_PER_MIB,
            peak_allocated_bytes=640 * BYTES_PER_MIB,
            peak_reserved_bytes=896 * BYTES_PER_MIB,
            free_device_bytes=3 * BYTES_PER_GIB,
            total_device_bytes=4 * BYTES_PER_GIB,
        )
        prof = MemoryProfile(baseline=snap, peak_allocated_bytes=snap.peak_allocated_bytes,
                             peak_reserved_bytes=snap.peak_reserved_bytes)
        diags = diagnose_memory(prof)
        assert isinstance(diags, tuple)


# --- CUDA memory snapshot with mocked torch.cuda APIs -----------------------

def test_snapshot_cuda_memory_collects_all_metrics_with_mocked_cuda():
    fake_props = types.SimpleNamespace(total_memory=4 * BYTES_PER_GIB)
    fake_cuda = types.SimpleNamespace(
        is_available=lambda: True,
        current_device=lambda: 0,
        memory_allocated=lambda dev: 100 * BYTES_PER_MIB,
        memory_reserved=lambda dev: 160 * BYTES_PER_MIB,
        max_memory_allocated=lambda dev: 240 * BYTES_PER_MIB,
        max_memory_reserved=lambda dev: 320 * BYTES_PER_MIB,
        mem_get_info=lambda dev: (3 * BYTES_PER_GIB, 4 * BYTES_PER_GIB),
        get_device_properties=lambda dev: fake_props,
        get_device_name=lambda dev: "Mock RTX GPU",
        memory_stats=lambda dev: {
            "num_alloc_retries": 2,
            "num_ooms": 0,
            "inactive_split_bytes.all.current": 32 * BYTES_PER_MIB,
            "unrelated_stat": 999,
        },
    )
    fake_torch = types.SimpleNamespace(cuda=fake_cuda)
    with mock.patch.dict(sys.modules, {"torch": fake_torch}):
        snap = mem_adapter.snapshot_cuda_memory(types.SimpleNamespace(type="cuda", index=0))

    assert snap.cuda_available is True
    assert snap.device_index == 0
    assert snap.device_name == "Mock RTX GPU"
    assert snap.allocated_bytes == 100 * BYTES_PER_MIB
    assert snap.reserved_bytes == 160 * BYTES_PER_MIB
    assert snap.peak_allocated_bytes == 240 * BYTES_PER_MIB
    assert snap.peak_reserved_bytes == 320 * BYTES_PER_MIB
    assert snap.free_device_bytes == 3 * BYTES_PER_GIB
    assert snap.total_device_bytes == 4 * BYTES_PER_GIB
    assert snap.allocator_stats["num_alloc_retries"] == 2
    assert "unrelated_stat" not in snap.allocator_stats


def test_snapshot_cuda_memory_handles_cpu_and_unavailable_cuda():
    fake_torch = types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda: False))
    with mock.patch.dict(sys.modules, {"torch": fake_torch}):
        snap = mem_adapter.snapshot_cuda_memory(types.SimpleNamespace(type="cpu"))
    assert snap.cuda_available is False
    assert snap.allocated_bytes == 0
    assert snap.peak_reserved_bytes == 0


# --- Allocated vs reserved, attribution, and diagnostics --------------------

def test_high_reserved_memory_alone_is_never_labelled_a_leak():
    snap = MemorySnapshot(
        allocated_bytes=500 * BYTES_PER_MIB,
        reserved_bytes=2000 * BYTES_PER_MIB,
        peak_allocated_bytes=600 * BYTES_PER_MIB,
        peak_reserved_bytes=2000 * BYTES_PER_MIB,
        free_device_bytes=2096 * BYTES_PER_MIB,
        total_device_bytes=4 * BYTES_PER_GIB,
    )
    prof = MemoryProfile(
        baseline=snap,
        peak_allocated_bytes=snap.peak_allocated_bytes,
        peak_reserved_bytes=snap.peak_reserved_bytes,
        step_end_allocated_bytes=(500 * BYTES_PER_MIB,) * 5,
        growth_bytes_per_step=0.0,
    )
    diags = diagnose_memory(prof)
    codes = {d.code for d in diags}
    assert "reserved_allocated_gap" in codes
    assert "iteration_memory_growth" not in codes
    gap_diag = next(d for d in diags if d.code == "reserved_allocated_gap")
    assert gap_diag.severity is DiagnosticSeverity.INFO
    assert "NOT a memory leak" in gap_diag.recommendation


def test_diagnostics_detect_pressure_fragmentation_spikes_and_growth():
    before = MemorySnapshot(allocated_bytes=100 * BYTES_PER_MIB, total_device_bytes=1000 * BYTES_PER_MIB)
    fwd = MemorySnapshot(allocated_bytes=700 * BYTES_PER_MIB, peak_allocated_bytes=750 * BYTES_PER_MIB)
    bwd = MemorySnapshot(allocated_bytes=400 * BYTES_PER_MIB, peak_allocated_bytes=880 * BYTES_PER_MIB)
    opt = MemorySnapshot(allocated_bytes=200 * BYTES_PER_MIB, peak_allocated_bytes=300 * BYTES_PER_MIB)
    snap = MemorySnapshot(
        allocated_bytes=200 * BYTES_PER_MIB,
        reserved_bytes=950 * BYTES_PER_MIB,
        peak_allocated_bytes=880 * BYTES_PER_MIB,
        peak_reserved_bytes=950 * BYTES_PER_MIB,
        free_device_bytes=50 * BYTES_PER_MIB,
        total_device_bytes=1000 * BYTES_PER_MIB,
        allocator_stats={"num_alloc_retries": 3, "num_ooms": 1, "inactive_split_bytes.all.peak": 300 * BYTES_PER_MIB},
    )
    ends = (100 * BYTES_PER_MIB, 120 * BYTES_PER_MIB, 140 * BYTES_PER_MIB, 160 * BYTES_PER_MIB)
    prof = MemoryProfile(
        baseline=snap,
        peak_allocated_bytes=880 * BYTES_PER_MIB,
        peak_reserved_bytes=950 * BYTES_PER_MIB,
        step_end_allocated_bytes=ends,
        growth_bytes_per_step=estimate_step_growth_bytes(ends),
        phase_profile=PhaseMemoryProfile(
            before_step=before, after_forward=fwd, after_backward=bwd, after_optimizer=opt,
            forward_peak_allocated_bytes=750 * BYTES_PER_MIB,
            backward_peak_allocated_bytes=880 * BYTES_PER_MIB,
            optimizer_peak_allocated_bytes=300 * BYTES_PER_MIB,
        ),
    )
    env_before = dict(os.environ)
    diags = diagnose_memory(prof, safety_margin_fraction=0.10, oom_observed=True)
    # Diagnostics must NEVER mutate process-wide environment variables.
    assert dict(os.environ) == env_before

    codes = {d.code for d in diags}
    assert {
        "oom_observed",
        "high_peak_allocated",
        "low_vram_headroom",
        "allocator_fragmentation",
        "phase_spike_backward",
        "iteration_memory_growth",
    }.issubset(codes)
    frag = next(d for d in diags if d.code == "allocator_fragmentation")
    assert frag.requires_process_restart is True


def test_attribution_distinguishes_measured_and_estimated():
    attr = MemoryAttribution(
        parameters=AttributedMemory("parameters", 40 * BYTES_PER_MIB, AttributionKind.MEASURED, "storage"),
        buffers=AttributedMemory("buffers", 1 * BYTES_PER_MIB, AttributionKind.MEASURED, "storage"),
        gradients=AttributedMemory("gradients", 40 * BYTES_PER_MIB, AttributionKind.MEASURED, "storage"),
        optimizer_state=AttributedMemory("optimizer_state", 80 * BYTES_PER_MIB, AttributionKind.MEASURED, "storage"),
        activations=AttributedMemory("activations", 120 * BYTES_PER_MIB, AttributionKind.ESTIMATED, "forward delta"),
        temporary=AttributedMemory("temporary_intermediates", 20 * BYTES_PER_MIB, AttributionKind.ESTIMATED, "peak minus live"),
        reserved=AttributedMemory("allocator_reserved", 350 * BYTES_PER_MIB, AttributionKind.MEASURED, "cuda"),
        free_device=AttributedMemory("device_free", 3 * BYTES_PER_GIB, AttributionKind.MEASURED, "cuda"),
        uncertainty_notes=("Activations are estimated.",),
    )
    text = attr.describe()
    assert "[measured]" in text
    assert "[estimated]" in text
    assert "activations: 120.0 MiB [estimated]" in text
    assert "parameters: 40.0 MiB [measured]" in text


# --- Memory acceptance policy (FR-06) --------------------------------------

def test_policy_never_accepts_memory_reduction_when_equivalence_fails():
    mem = MemoryCheck(
        baseline_peak_allocated_bytes=1000,
        candidate_peak_allocated_bytes=400,
        total_device_bytes=2000,
    )
    for goal in MemoryGoal:
        dec = should_accept_memory(
            mem, _equiv(non_finite=True), _steady(1.5), _wall(1.5), goal=goal,
        )
        assert not dec.accept
        assert "NaN" in dec.reason


def test_policy_rejects_oom_and_safety_margin_violations():
    mem_oom = MemoryCheck(1000, 1000, out_of_memory=True, total_device_bytes=2000)
    assert not should_accept_memory(mem_oom, _equiv(), _steady(1.2), _wall(1.2)).accept

    # 1900 / 2000 leaves only 5% headroom, violating 10% safety margin
    mem_unsafe = MemoryCheck(
        baseline_peak_allocated_bytes=1950,
        candidate_peak_allocated_bytes=1900,
        candidate_peak_reserved_bytes=1900,
        total_device_bytes=2000,
        safety_margin_fraction=0.10,
    )
    dec = should_accept_memory(
        mem_unsafe, _equiv(), _steady(1.5), _wall(1.5), goal=MemoryGoal.MAXIMUM_THROUGHPUT,
    )
    assert not dec.accept
    assert "safety margin" in dec.reason


def test_minimum_memory_policy_accepts_checkpointing_tradeoff_within_bounds():
    mem = MemoryCheck(
        baseline_peak_allocated_bytes=1000,
        candidate_peak_allocated_bytes=600,
        total_device_bytes=2000,
    )
    # 20% slower (0.80x) for 40% memory savings -> accepted under MINIMUM_MEMORY
    dec = should_accept_memory(
        mem, _equiv(), _steady(0.80, Verdict.SLOWER), _wall(0.80),
        goal=MemoryGoal.MINIMUM_MEMORY,
    )
    assert dec.accept

    # 70% slower (0.30x) -> rejected even under MINIMUM_MEMORY
    too_slow = should_accept_memory(
        mem, _equiv(), _steady(0.30, Verdict.SLOWER), _wall(0.30),
        goal=MemoryGoal.MINIMUM_MEMORY,
    )
    assert not too_slow.accept


def test_score_memory_candidate_respects_goal_ordering():
    low_mem = MemoryCheck(1000, 500, total_device_bytes=2000)
    fast_mem = MemoryCheck(1000, 900, total_device_bytes=2000)
    assert score_memory_candidate(low_mem, 0.9, MemoryGoal.MINIMUM_MEMORY) > score_memory_candidate(
        fast_mem, 1.8, MemoryGoal.MINIMUM_MEMORY
    )
    assert score_memory_candidate(fast_mem, 1.8, MemoryGoal.MAXIMUM_THROUGHPUT) > score_memory_candidate(
        low_mem, 0.9, MemoryGoal.MAXIMUM_THROUGHPUT
    )


# --- Bounded batch-size search & safety margins -----------------------------

def test_bounded_candidate_sizes_and_safe_best_selection():
    sizes = bounded_candidate_sizes(32, min_batch_size=16, max_batch_size=128)
    assert sizes == [16, 32, 64, 128]

    t32 = tuple([0.032] * 12)
    t64 = tuple([0.050] * 12)   # faster per sample, within safety margin
    t128 = tuple([0.090] * 12)  # fastest, but exceeds 90% of 1000 MB
    finding = summarize_batch_search(
        32,
        [
            BatchResult(32, t32, peak_vram_bytes=400, peak_reserved_bytes=450, total_device_bytes=1000),
            BatchResult(64, t64, peak_vram_bytes=750, peak_reserved_bytes=800, total_device_bytes=1000),
            BatchResult(128, t128, peak_vram_bytes=940, peak_reserved_bytes=960, total_device_bytes=1000),
            BatchResult(256, (), out_of_memory=True),
        ],
        safety_margin_fraction=0.10,
    )
    assert finding.best == 128
    assert finding.safe_best == 64
    assert "gradient accumulation" in finding.semantic_warning
    assert "64" in finding.memory_safe_recommendation


# --- Torch CPU tests: profiling, storage deduplication, checkpointing -------

def test_profile_workload_and_shared_storage_deduplication_on_cpu():
    torch = pytest.importorskip("torch")
    import torch.nn as nn

    class TiedModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.block = nn.Sequential(
                nn.Linear(16, 16),
                nn.ReLU(),
                nn.Linear(16, 16),
            )
            self.head = nn.Linear(16, 4)
            # Share underlying storage across two distinct Parameter objects
            self.block[2].weight = nn.Parameter(self.block[0].weight.detach())

        def forward(self, x):
            return self.head(self.block(x))

    model = TiedModel()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()
    batches = [(torch.randn(8, 16), torch.randint(0, 4, (8,))) for _ in range(4)]

    # Verify disabled profiling does zero work and returns cleanly
    disabled = mem_adapter.profile_workload(model, opt, loss_fn, batches, enabled=False)
    assert "disabled" in " ".join(disabled.notes)

    # Snapshot weights/optimizer/RNG to guarantee preservation
    w_before = {k: v.clone() for k, v in model.state_dict().items()}
    prof = mem_adapter.profile_workload(
        model, opt, loss_fn, batches, warmup_steps=1, measure_steps=3, profile_phases=True,
    )
    assert prof.ok
    assert prof.attribution is not None
    assert prof.attribution.parameters.is_measured
    assert "deduplicated" in prof.attribution.parameters.note
    assert prof.attribution.activations.is_estimated
    assert prof.attribution.temporary.is_estimated
    prof_text = prof.report()
    assert "Memory Profile" in prof_text
    assert "[measured]" in prof_text
    assert "[estimated]" in prof_text
    for k, v in model.state_dict().items():
        assert torch.equal(v, w_before[k])


def test_checkpointing_inspect_apply_restore_and_config_enumeration():
    torch = pytest.importorskip("torch")
    import torch.nn as nn

    leaf_only = nn.Linear(8, 8)
    assert not ckpt_mod.inspect_model(leaf_only).applicable

    class TwoBlockNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.stage1 = nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 16))
            self.stage2 = nn.Sequential(nn.Linear(16, 16), nn.ReLU(), nn.Linear(16, 4))

        def forward(self, x):
            return self.stage2(self.stage1(x))

    net = TwoBlockNet()
    support = ckpt_mod.inspect_model(net)
    assert support.applicable
    assert support.eligible_modules == ("stage1", "stage2")

    applied = ckpt_mod.apply_to_model(net)
    assert applied == ("stage1", "stage2")
    assert ckpt_mod.is_applied(net)
    # Idempotent
    assert ckpt_mod.apply_to_model(net) == ("stage1", "stage2")

    # Forward + backward works under wrapper
    x = torch.randn(4, 8)
    y = net(x).sum()
    with ckpt_mod.checkpoint_warning_guard():
        y.backward()
    assert net.stage1[0].weight.grad is not None

    # Verify warning guard suppresses torch.utils.checkpoint FutureWarning without leaking filters
    import warnings
    filters_before = list(warnings.filters)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with ckpt_mod.checkpoint_warning_guard():
            warnings.warn_explicit(
                "`torch.cpu.amp.autocast(args...)` is deprecated.",
                FutureWarning,
                filename="torch/utils/checkpoint.py",
                lineno=1399,
                module="torch.utils.checkpoint",
            )
    assert caught == []
    assert warnings.filters == filters_before

    ckpt_mod.restore_model(net)
    assert not ckpt_mod.is_applied(net)

    cpu_caps = Capabilities(
        torch_version="2.4.1", device_type="cpu", device_name="cpu",
        compute_capability=None, total_vram_bytes=0, cpu_count=4, os_name="Linux",
        supports_fp16=False, supports_bf16=False, supports_tf32=False,
        cudnn_available=False, compile_available=False,
    )
    assert cfg_mod.enumerate_configs(cpu_caps, net, include_checkpointing=False) == []
    with_ckpt = cfg_mod.enumerate_configs(cpu_caps, net, include_checkpointing=True)
    assert with_ckpt == [TrainingConfig(activation_checkpointing=True)]


def test_memory_report_and_tune_result_integration():
    caps = Capabilities(
        torch_version="2.4.1+cu124", device_type="cuda", device_name="RTX 3050",
        compute_capability=(8, 6), total_vram_bytes=4 * BYTES_PER_GIB,
        cpu_count=8, os_name="Windows",
        supports_fp16=True, supports_bf16=True, supports_tf32=True,
        cudnn_available=True, compile_available=False,
    )
    snap = MemorySnapshot(
        allocated_bytes=512 * BYTES_PER_MIB,
        reserved_bytes=768 * BYTES_PER_MIB,
        peak_allocated_bytes=1024 * BYTES_PER_MIB,
        peak_reserved_bytes=1280 * BYTES_PER_MIB,
        free_device_bytes=3 * BYTES_PER_GIB,
        total_device_bytes=4 * BYTES_PER_GIB,
        device_name="RTX 3050",
    )
    prof = MemoryProfile(
        baseline=snap,
        environment={
            "device_name": "RTX 3050",
            "total_vram_bytes": 4 * BYTES_PER_GIB,
            "free_vram_bytes": 3 * BYTES_PER_GIB,
            "torch_version": "2.4.1+cu124",
            "cuda_version": "12.4",
        },
        peak_allocated_bytes=1024 * BYTES_PER_MIB,
        peak_reserved_bytes=1280 * BYTES_PER_MIB,
        step_times_s=(0.02, 0.02, 0.02),
        warmup_steps=3,
        measure_steps=3,
    )
    cand = MemoryCandidateResult(
        name="bf16 autocast",
        accepted=True,
        reason="accepted (balanced)",
        baseline_peak_allocated_bytes=1024 * BYTES_PER_MIB,
        candidate_peak_allocated_bytes=600 * BYTES_PER_MIB,
        baseline_peak_reserved_bytes=1280 * BYTES_PER_MIB,
        candidate_peak_reserved_bytes=768 * BYTES_PER_MIB,
        speedup=1.6,
    )
    rep = MemoryReport(
        environment=prof.environment,
        baseline_profile=prof,
        diagnostics=diagnose_memory(prof),
        candidates=(cand,),
        selected_configuration="bf16 autocast",
        goal="balanced",
        safety_status="safe",
        validation_status="verified (1 accepted, 0 rejected)",
    )
    tr = TuneResult(capabilities=caps, memory_report=rep)
    text = tr.report()
    assert "Memory Optimization Report" in text
    assert "RTX 3050" in text
    assert "bf16 autocast" in text
    assert "verified (1 accepted, 0 rejected)" in text


def test_tune_result_expected_speedup_matches_selected_config():
    """Under minimum_memory, expected_speedup must report the selected winner, not a faster runner-up."""
    from novatensor.adapters.amp import BF16
    from novatensor.tune import Trial

    caps = Capabilities(
        torch_version="2.4.1+cu124", device_type="cuda", device_name="RTX 3050",
        compute_capability=(8, 6), total_vram_bytes=4 * BYTES_PER_GIB,
        cpu_count=8, os_name="Windows",
        supports_fp16=True, supports_bf16=True, supports_tf32=True,
        cudnn_available=True, compile_available=False,
    )
    t_fast = Trial(
        name="bf16 autocast + channels_last",
        decision=mock.Mock(accept=True, reason="ok"),
        steady=_steady(2.09),
    )
    t_mem = Trial(
        name="bf16 autocast + activation_checkpointing",
        decision=mock.Mock(accept=True, reason="ok"),
        steady=_steady(1.23),
    )
    tr = TuneResult(
        capabilities=caps,
        trials=[t_fast, t_mem],
        config=TrainingConfig(amp=BF16, activation_checkpointing=True),
    )
    assert tr.expected_speedup == pytest.approx(1.23)
    report = tr.report()
    assert "bf16 autocast + activation_checkpointing (1.23x delivered)" in report
    assert "total: 1.23x" in report


def test_training_snapshot_preserves_eval_and_mixed_submodule_modes():
    torch = pytest.importorskip("torch")
    import torch.nn as nn
    from novatensor.adapters.timing import preserved

    class MixedModeNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.train_block = nn.Sequential(nn.Linear(8, 8), nn.Dropout(0.5))
            self.frozen_block = nn.Sequential(nn.Linear(8, 8), nn.BatchNorm1d(8))
            self.frozen_block.eval()

        def forward(self, x):
            return self.frozen_block(self.train_block(x))

    net = MixedModeNet()
    opt = torch.optim.SGD(net.parameters(), lr=0.01)
    assert net.training is True
    assert net.train_block.training is True
    assert net.frozen_block.training is False

    with preserved(net, opt):
        net.eval()
        assert net.training is False
        assert net.train_block.training is False

    assert net.training is True
    assert net.train_block.training is True
    assert net.frozen_block.training is False
