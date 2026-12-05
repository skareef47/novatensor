"""CUDA integration tests for NovaTensor v0.2.0 Intelligent Compilation Engine.

Cleanly skips on CPU-only / CUDA-unavailable environments.
"""

from __future__ import annotations

import copy
import gc

import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("no CUDA device available", allow_module_level=True)

import torch.nn as nn  # noqa: E402

import novatensor as nt  # noqa: E402
from novatensor.measure.compile import CompileVerdict  # noqa: E402

DEVICE = torch.device("cuda")


@pytest.fixture(autouse=True)
def _clean_cuda():
    gc.collect()
    torch.cuda.empty_cache()
    yield
    try:
        import torch._dynamo as dynamo

        dynamo.reset()
    except Exception:
        pass
    gc.collect()
    torch.cuda.empty_cache()


def _make_cuda_workload():
    torch.manual_seed(7)
    torch.cuda.manual_seed_all(7)
    model = nn.Sequential(
        nn.Conv2d(3, 16, 3, padding=1),
        nn.BatchNorm2d(16),
        nn.ReLU(),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(16, 4),
    ).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()
    batches = [
        (
            torch.randn(8, 3, 16, 16, device=DEVICE),
            torch.randint(0, 4, (8,), device=DEVICE),
        )
        for _ in range(4)
    ]
    for bx, by in batches[:2]:
        opt.zero_grad(set_to_none=True)
        loss_fn(model(bx), by).backward()
        opt.step()
    opt.zero_grad(set_to_none=True)
    return model, opt, loss_fn, batches


def test_cuda_tune_compile_evaluates_and_preserves_full_state():
    model, opt, loss_fn, batches = _make_cuda_workload()
    sd_before = copy.deepcopy(model.state_dict())
    cpu_rng_before = torch.get_rng_state()
    cuda_rng_before = torch.cuda.get_rng_state_all()

    res = nt.tune_compile(
        model, opt, loss_fn, batches,
        backend="aot_eager",
        warmup_steps=3,
        compile_warmup=2,
        steady_warmup=3,
        n_blocks=10,
        block_size=3,
        equivalence_batches=3,
        verbose=False,
    )

    assert res.eager_summary is not None
    assert res.eager_peak_allocated_bytes > 0
    assert res.candidates
    assert res.candidates[0].compiled_peak_allocated_bytes > 0
    assert res.candidates[0].equivalence is not None
    assert res.candidates[0].equivalence.batches_compared == 3

    for k, v in sd_before.items():
        assert torch.equal(model.state_dict()[k], v)
    assert torch.equal(torch.get_rng_state(), cpu_rng_before)
    for a, b in zip(torch.cuda.get_rng_state_all(), cuda_rng_before):
        assert torch.equal(a, b)

    text = res.report()
    assert "NovaTensor Compile Evaluation" in text
    assert res.verdict.value in text


def test_cuda_tune_compile_inductor_reports_honestly_on_unsupported_toolchain():
    model, opt, loss_fn, batches = _make_cuda_workload()
    res = nt.tune_compile(
        model, opt, loss_fn, batches,
        backend="inductor",
        warmup_steps=2,
        compile_warmup=2,
        steady_warmup=2,
        n_blocks=10,
        block_size=2,
        verbose=False,
    )
    # On Windows without Triton/MSVC, returns COMPILATION_UNAVAILABLE cleanly;
    # on Linux/supported hosts, returns a measured verdict. Never crashes.
    assert res.verdict in tuple(CompileVerdict)
    if not res.capability.available:
        assert res.verdict is CompileVerdict.COMPILATION_UNAVAILABLE
        assert res.prepare(model) is model
