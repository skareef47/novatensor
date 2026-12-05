"""Unit tests for NovaTensor v0.2.0 Intelligent Compilation Engine.

Covers pure-Python payback arithmetic, decision engine verdicts, report
formatting, mocked compiler capability/diagnostic probes, and real CPU PyTorch
compilation behavior (including graceful handling of unsupported backends and
graph-break failures).
"""

from __future__ import annotations

import copy
import sys
import types
from unittest import mock

import pytest

import novatensor as nt
from novatensor.adapters import compile as compile_adapter
from novatensor.capabilities import Capabilities
from novatensor.measure.compile import (
    CompileCandidateConfig,
    CompileCandidateResult,
    CompileCapability,
    CompilerDiagnostics,
    CompileResult,
    CompileVerdict,
    estimate_payback_steps,
)
from novatensor.measure.stats import Comparison, Summary, Verdict, WallClockComparison
from novatensor.policy import Decision, EquivalenceCheck, Risk, decide_compile


def _summary(label: str, median_s: float) -> Summary:
    return Summary(
        label=label, n=20, median_s=median_s, mad_s=median_s * 0.01,
        p05_s=median_s * 0.98, p95_s=median_s * 1.02, min_s=median_s * 0.97,
    )


def _steady(
    eager_s: float = 0.050,
    compiled_s: float = 0.030,
    verdict: Verdict = Verdict.FASTER,
    notes: tuple[str, ...] = (),
) -> Comparison:
    speedup = eager_s / compiled_s
    return Comparison(
        baseline=_summary("eager", eager_s),
        candidate=_summary("compiled", compiled_s),
        speedup=speedup, ci_low=speedup * 0.97, ci_high=speedup * 1.03,
        confidence=0.95, verdict=verdict, notes=notes,
    )


def _equiv(dev: float = 1e-6, non_finite: bool = False, batches: int = 6) -> EquivalenceCheck:
    return EquivalenceCheck(
        direction_deviation=dev, norm_ratio=1.0,
        produced_non_finite=non_finite, batches_compared=batches,
    )


def _caps(cuda: bool = False) -> Capabilities:
    return Capabilities(
        torch_version="2.4.1", device_type="cuda" if cuda else "cpu",
        device_name="Mock GPU" if cuda else "cpu",
        compute_capability=(8, 6) if cuda else None,
        total_vram_bytes=4 * 1024**3 if cuda else 0,
        cpu_count=8, os_name="Linux",
        supports_fp16=cuda, supports_bf16=cuda, supports_tf32=cuda,
        cudnn_available=cuda, compile_available=True,
    )


# --- pure-Python core (zero torch dependency) -------------------------------

def test_compile_models_and_policy_work_without_torch():
    with mock.patch.dict(sys.modules, {"torch": None}):
        payback = estimate_payback_steps(10.0, 0.050, 0.030)
        assert payback == 500
        verdict, decision, pb = decide_compile(
            _steady(0.050, 0.030), _equiv(), compile_overhead_s=10.0, planned_steps=1000,
        )
        assert verdict is CompileVerdict.USE_COMPILED
        assert decision.accept
        assert pb == 500


def test_estimate_payback_steps_edge_cases():
    assert estimate_payback_steps(5.0, 0.040, 0.040) is None
    assert estimate_payback_steps(5.0, 0.040, 0.050) is None
    assert estimate_payback_steps(0.0, 0.050, 0.030) == 0
    assert estimate_payback_steps(1.0, 0.050, 0.030) == 50
    assert estimate_payback_steps(float("nan"), 0.050, 0.030) is None


def test_decide_compile_covers_all_four_verdicts_and_gates():
    # 1. Compilation unavailable
    v, d, pb = decide_compile(None, None, available=False, unavailable_reason="no cl.exe")
    assert v is CompileVerdict.COMPILATION_UNAVAILABLE
    assert not d.accept and pb is None

    # 2. Compilation failure / OOM -> KEEP_EAGER
    v, d, _ = decide_compile(None, None, error="InductorError: failed")
    assert v is CompileVerdict.KEEP_EAGER
    v_oom, _, _ = decide_compile(None, None, out_of_memory=True)
    assert v_oom is CompileVerdict.KEEP_EAGER

    # 3. VRAM safety margin violation -> KEEP_EAGER
    v_mem, d_mem, _ = decide_compile(
        _steady(), _equiv(),
        compiled_peak_allocated_bytes=950,
        total_device_bytes=1000,
        safety_margin_fraction=0.10,
    )
    assert v_mem is CompileVerdict.KEEP_EAGER
    assert "safety margin" in d_mem.reason

    # 4. Numerical equivalence failure -> KEEP_EAGER
    v_nan, _, _ = decide_compile(_steady(), _equiv(non_finite=True))
    assert v_nan is CompileVerdict.KEEP_EAGER
    v_dev, _, _ = decide_compile(_steady(), _equiv(dev=1e-2), risk=Risk.BALANCED)
    assert v_dev is CompileVerdict.KEEP_EAGER

    # 5. Missing/unreliable evidence -> INSUFFICIENT_EVIDENCE
    v_unrel, _, _ = decide_compile(
        _steady(verdict=Verdict.UNRELIABLE, notes=("noisy",)), _equiv(),
    )
    assert v_unrel is CompileVerdict.INSUFFICIENT_EVIDENCE
    v_zero, _, _ = decide_compile(_steady(), _equiv(batches=0))
    assert v_zero is CompileVerdict.INSUFFICIENT_EVIDENCE

    # 6. Slower or indistinguishable -> KEEP_EAGER
    v_slow, _, _ = decide_compile(_steady(0.030, 0.050, Verdict.SLOWER), _equiv())
    assert v_slow is CompileVerdict.KEEP_EAGER
    v_ind, _, _ = decide_compile(_steady(0.050, 0.049, Verdict.INDISTINGUISHABLE), _equiv())
    assert v_ind is CompileVerdict.KEEP_EAGER

    # 7. Payback period longer than planned_steps -> KEEP_EAGER
    v_pb, d_pb, pb = decide_compile(
        _steady(0.050, 0.030), _equiv(),
        compile_overhead_s=10.0, planned_steps=200,
    )
    assert v_pb is CompileVerdict.KEEP_EAGER
    assert pb == 500
    assert "200" in d_pb.reason

    # 8. Valid win -> USE_COMPILED
    v_win, d_win, pb = decide_compile(
        _steady(0.050, 0.030), _equiv(),
        compile_overhead_s=10.0, planned_steps=1000,
    )
    assert v_win is CompileVerdict.USE_COMPILED
    assert d_win.accept and pb == 500


def test_compile_result_report_and_prepare_behavior():
    cfg = CompileCandidateConfig(backend="inductor", mode="reduce-overhead")
    steady = _steady(0.050, 0.025)
    cand = CompileCandidateResult(
        config=cfg,
        verdict=CompileVerdict.USE_COMPILED,
        decision=Decision(True, "accepted: 2.00x faster"),
        compile_overhead_s=5.0,
        steady=steady,
        wall=WallClockComparison(3.0, 1.5, 2.0, 5.0, 200),
        equivalence=_equiv(),
        eager_median_ms=50.0,
        compiled_median_ms=25.0,
        eager_peak_allocated_bytes=100 * 1024**2,
        compiled_peak_allocated_bytes=120 * 1024**2,
        payback_steps=200,
        diagnostics=CompilerDiagnostics(
            available=True, graph_count=2, graph_breaks=1,
            break_reasons=("data-dependent branch",), ops_count=14,
            complete_detection=False,
        ),
    )
    res = CompileResult(
        capabilities=_caps(cuda=True),
        capability=CompileCapability(True, "2.4.1", "inductor", "reduce-overhead", "cuda"),
        verdict=CompileVerdict.USE_COMPILED,
        reason=cand.decision.reason,
        eager_summary=steady.baseline,
        eager_peak_allocated_bytes=100 * 1024**2,
        eager_peak_reserved_bytes=128 * 1024**2,
        selected_config=cfg,
        candidates=(cand,),
        planned_steps=1000,
    )
    assert res.should_compile
    assert res.speedup == pytest.approx(2.0)
    assert res.payback_steps == 200
    text = res.report()
    assert "USE_COMPILED" in text
    assert "50.00 ms/step" in text
    assert "25.00 ms/step" in text
    assert "payback=200 steps" in text
    assert "graph_breaks=1" in text
    assert "partial detection only" in text

    # When verdict is KEEP_EAGER, prepare() returns the exact original object untouched
    eager_res = CompileResult(
        capabilities=_caps(),
        capability=CompileCapability(True, "2.4.1", "inductor"),
        verdict=CompileVerdict.KEEP_EAGER,
        reason="slower",
    )
    sentinel = object()
    assert eager_res.prepare(sentinel) is sentinel


# --- mocked capability & diagnostics adapters -------------------------------

def test_probe_compile_capability_handles_missing_and_unsupported_environments():
    no_compile_torch = types.SimpleNamespace(__version__="1.13.0")
    with mock.patch.dict(sys.modules, {"torch": no_compile_torch}):
        cap = compile_adapter.probe_compile_capability()
        assert not cap.available
        assert "1.13.0" in cap.reason

    fake_dynamo = types.SimpleNamespace(list_backends=lambda: ["inductor", "cudagraphs"])
    fake_inductor = types.SimpleNamespace(config=object())
    fake_torch = types.SimpleNamespace(
        __version__="2.4.1", compile=lambda m, **k: m,
        _dynamo=fake_dynamo, _inductor=fake_inductor,
    )
    with mock.patch.dict(sys.modules, {
        "torch": fake_torch,
        "torch._dynamo": fake_dynamo,
        "torch._inductor": fake_inductor,
    }):
        # cudagraphs requires CUDA
        cap_cg = compile_adapter.probe_compile_capability(backend="cudagraphs", device_type="cpu")
        assert not cap_cg.available
        assert "CUDA" in cap_cg.reason

        # unknown backend
        cap_bad = compile_adapter.probe_compile_capability(backend="unknown_backend", device_type="cpu")
        assert not cap_bad.available

        # inductor on Windows CPU without MSVC
        with mock.patch.object(compile_adapter.platform, "system", return_value="Windows"), \
             mock.patch.object(compile_adapter.shutil, "which", return_value=None):
            cap_win = compile_adapter.probe_compile_capability(backend="inductor", device_type="cpu")
            assert not cap_win.available
            assert "MSVC" in cap_win.reason

        # inductor on Windows CUDA without triton
        with mock.patch.object(compile_adapter.platform, "system", return_value="Windows"), \
             mock.patch.dict(sys.modules, {"triton": None}):
            cap_triton = compile_adapter.probe_compile_capability(backend="inductor", device_type="cuda")
            assert not cap_triton.available
            assert "Triton" in cap_triton.reason


def test_collect_compiler_diagnostics_never_claims_complete_detection():
    fake_explain_result = types.SimpleNamespace(
        graph_count=2,
        break_reasons=["print() inside forward"],
        ops_per_graph=[["linear", "relu"], ["linear"]],
    )
    fake_dynamo = types.SimpleNamespace(
        reset=lambda: None,
        explain=lambda fn: (lambda x: fake_explain_result),
    )
    fake_torch = types.SimpleNamespace(_dynamo=fake_dynamo)
    with mock.patch.dict(sys.modules, {"torch": fake_torch, "torch._dynamo": fake_dynamo}):
        diag = compile_adapter.collect_compiler_diagnostics(lambda x: x, "sample")
    assert diag.available
    assert diag.graph_count == 2
    assert diag.graph_breaks == 1
    assert diag.ops_count == 3
    assert diag.complete_detection is False
    assert "cannot be guaranteed" in diag.limitation_note


# --- real PyTorch CPU integration tests -------------------------------------

def test_tune_compile_cpu_aot_eager_preserves_state_and_handles_generator():
    torch = pytest.importorskip("torch")
    import torch.nn as nn

    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 4))
    opt = torch.optim.SGD(model.parameters(), lr=0.05)
    loss_fn = nn.CrossEntropyLoss()
    source = [(torch.randn(8, 8), torch.randint(0, 4, (8,))) for _ in range(6)]
    # Step once so gradients/weights are well-conditioned
    loss_fn(model(source[0][0]), source[0][1]).backward()
    opt.step()
    opt.zero_grad(set_to_none=True)

    sd_before = copy.deepcopy(model.state_dict())
    opt_before = copy.deepcopy(opt.state_dict())
    rng_before = torch.get_rng_state()
    mode_before = model.training

    res = nt.tune_compile(
        model, opt, loss_fn, iter(source),
        backend="aot_eager",
        warmup_steps=2,
        compile_warmup=2,
        steady_warmup=2,
        n_blocks=10,
        block_size=2,
        equivalence_batches=3,
        n_batches=3,
        verbose=False,
    )

    assert res.verdict in (
        CompileVerdict.USE_COMPILED,
        CompileVerdict.KEEP_EAGER,
        CompileVerdict.INSUFFICIENT_EVIDENCE,
    )
    assert list(res.loader) and len(list(nt.tune_compile(
        model, opt, loss_fn, iter(source),
        backend="aot_eager", warmup_steps=1, compile_warmup=1,
        steady_warmup=1, n_blocks=10, block_size=1, n_batches=2, verbose=False,
    ).loader)) == len(source)
    for k, v in sd_before.items():
        assert torch.equal(model.state_dict()[k], v)
    assert opt.state_dict() == opt_before
    assert torch.equal(torch.get_rng_state(), rng_before)
    assert model.training is mode_before
    report = res.report()
    assert "NovaTensor Compile Evaluation" in report
    assert res.verdict.value in report


def test_tune_compile_handles_fullgraph_break_without_crashing():
    torch = pytest.importorskip("torch")
    import torch.nn as nn

    class GraphBreakModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.l1 = nn.Linear(8, 8)
            self.l2 = nn.Linear(8, 4)

        def forward(self, x):
            h = torch.relu(self.l1(x))
            if h.sum().item() > -1e9:  # explicit data-dependent graph break
                h = h * 1.0
            return self.l2(h)

    model = GraphBreakModel()
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    batches = [(torch.randn(4, 8), torch.randint(0, 4, (4,))) for _ in range(4)]

    res = nt.tune_compile(
        model, opt, nn.CrossEntropyLoss(), batches,
        backend="aot_eager",
        fullgraph=True,
        warmup_steps=1,
        compile_warmup=1,
        steady_warmup=1,
        n_blocks=10,
        block_size=1,
        verbose=False,
    )
    assert res.verdict is CompileVerdict.KEEP_EAGER
    assert not res.should_compile
    assert res.candidates[0].error is not None
    assert res.prepare(model) is model
