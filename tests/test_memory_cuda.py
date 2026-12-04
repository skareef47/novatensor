"""CUDA integration and benchmark tests for Intelligent Memory Optimization.

Cleanly skips on CPU-only / CUDA-unavailable environments so CPU CI continues
to pass while real GPU environments validate actual CUDA allocator metrics,
AMP, activation checkpointing, bounded batch-size search, and state integrity.
"""

from __future__ import annotations

import copy
import gc

import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available():
    pytest.skip("no CUDA device available", allow_module_level=True)

import torch.nn as nn  # noqa: E402
from torch.utils.data import DataLoader, TensorDataset  # noqa: E402

import novatensor as nt  # noqa: E402
from novatensor.adapters import checkpointing as ckpt_mod  # noqa: E402
from novatensor.adapters.configs import TrainingConfig  # noqa: E402
from novatensor.adapters.memory import profile_workload  # noqa: E402
from novatensor.measure.memory import AttributionKind  # noqa: E402
from novatensor.policy import MemoryGoal, Risk  # noqa: E402

DEVICE = torch.device("cuda")


@pytest.fixture(autouse=True)
def _clean_cuda():
    saved = (torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic)
    gc.collect()
    torch.cuda.empty_cache()
    yield
    torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic = saved
    gc.collect()
    torch.cuda.empty_cache()


class MultiBlockCNN(nn.Module):
    """Multi-stage CNN with sizable activations so AMP & checkpointing show real effects."""

    def __init__(self, width: int = 64) -> None:
        super().__init__()
        self.stage1 = nn.Sequential(
            nn.Conv2d(3, width, 3, padding=1, bias=False),
            nn.BatchNorm2d(width),
            nn.ReLU(),
            nn.Conv2d(width, width, 3, padding=1, bias=False),
            nn.BatchNorm2d(width),
            nn.ReLU(),
        )
        self.stage2 = nn.Sequential(
            nn.Conv2d(width, width, 3, padding=1, bias=False),
            nn.BatchNorm2d(width),
            nn.ReLU(),
            nn.Conv2d(width, width, 3, padding=1, bias=False),
            nn.BatchNorm2d(width),
            nn.ReLU(),
        )
        self.stage3 = nn.Sequential(
            nn.Conv2d(width, width, 3, padding=1, bias=False),
            nn.BatchNorm2d(width),
            nn.ReLU(),
            nn.Conv2d(width, width, 3, padding=1, bias=False),
            nn.BatchNorm2d(width),
            nn.ReLU(),
        )
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(width, 10),
        )

    def forward(self, x):
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        return self.head(x)


def _make_workload(batch_size: int = 16, img_size: int = 64, width: int = 64, n_batches: int = 6):
    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    model = MultiBlockCNN(width=width).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()
    batches = [
        (
            torch.randn(batch_size, 3, img_size, img_size, device=DEVICE),
            torch.randint(0, 10, (batch_size,), device=DEVICE),
        )
        for _ in range(n_batches)
    ]
    return model, opt, loss_fn, batches


def test_cuda_profile_memory_phases_attribution_and_state_preservation():
    model, opt, loss_fn, batches = _make_workload()
    # Initialize optimizer state once before capturing baseline snapshot comparison
    x0, y0 = batches[0]
    loss0 = loss_fn(model(x0), y0)
    loss0.backward()
    opt.step()
    opt.zero_grad(set_to_none=True)

    sd_before = copy.deepcopy(model.state_dict())
    opt_before = copy.deepcopy(opt.state_dict())
    cpu_rng_before = torch.get_rng_state()
    cuda_rng_before = torch.cuda.get_rng_state_all()

    prof = nt.profile_memory(
        model, opt, loss_fn, batches,
        warmup_steps=2, measure_steps=4, profile_phases=True,
    )

    assert prof.ok
    assert prof.baseline.cuda_available
    assert prof.peak_allocated_bytes > 0
    assert prof.peak_reserved_bytes >= prof.peak_allocated_bytes
    assert prof.baseline.total_device_bytes > 0
    assert prof.phase_profile is not None
    assert prof.phase_profile.forward_peak_allocated_bytes > 0
    assert prof.phase_profile.backward_peak_allocated_bytes > 0

    attr = prof.attribution
    assert attr is not None
    assert attr.parameters.kind is AttributionKind.MEASURED
    assert attr.parameters.bytes_value > 0
    assert attr.gradients.kind is AttributionKind.MEASURED
    assert attr.gradients.bytes_value > 0
    assert attr.optimizer_state.kind is AttributionKind.MEASURED
    assert attr.optimizer_state.bytes_value > 0
    assert attr.activations.kind is AttributionKind.ESTIMATED
    assert attr.temporary.kind is AttributionKind.ESTIMATED

    for k, v in sd_before.items():
        assert torch.equal(model.state_dict()[k], v)
    assert len(opt.state_dict()["state"]) == len(opt_before["state"])
    assert torch.equal(torch.get_rng_state(), cpu_rng_before)
    for a, b in zip(torch.cuda.get_rng_state_all(), cuda_rng_before):
        assert torch.equal(a, b)


def test_cuda_tune_memory_evaluates_strategies_and_preserves_state():
    model, opt, loss_fn, batches = _make_workload(batch_size=8, img_size=32, width=32, n_batches=4)
    # Warm up weights away from exact zero-grad cancellation
    for bx, by in batches[:2]:
        opt.zero_grad(set_to_none=True)
        loss_fn(model(bx), by).backward()
        opt.step()
    opt.zero_grad(set_to_none=True)

    sd_before = copy.deepcopy(model.state_dict())
    cpu_rng_before = torch.get_rng_state()
    cuda_rng_before = torch.cuda.get_rng_state_all()

    res = nt.tune_memory(
        model, opt, loss_fn, batches,
        goal=MemoryGoal.MINIMUM_MEMORY,
        risk=Risk.BALANCED,
        warmup_steps=4,
        measure_steps=10,
        equivalence_batches=4,
        tune_loader=False,
        verbose=False,
    )

    assert res.memory_report is not None
    assert not ckpt_mod.is_applied(model)
    for k, v in sd_before.items():
        assert torch.equal(model.state_dict()[k], v)
    assert torch.equal(torch.get_rng_state(), cpu_rng_before)
    for a, b in zip(torch.cuda.get_rng_state_all(), cuda_rng_before):
        assert torch.equal(a, b)

    names = {c.name for c in res.memory_report.candidates}
    assert "activation_checkpointing" in names
    assert any("autocast" in n for n in names)

    report_text = res.report()
    assert "Memory Optimization Report" in report_text
    assert "baseline [measured]:" in report_text
    assert "selected:" in report_text

    # Applying result.prepare(model) and stepping one iteration must work cleanly
    res.prepare(model)
    bx, by = batches[0]
    opt.zero_grad(set_to_none=True)
    bx_in = res.input(bx)
    with res.autocast():
        loss = loss_fn(model(bx_in), by)
    res.backward(loss)
    res.step(opt)


def test_cuda_bounded_batch_size_search_preserves_user_loader():
    torch.manual_seed(0)
    model = MultiBlockCNN(width=16).to(DEVICE)
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    loss_fn = nn.CrossEntropyLoss()
    ds = TensorDataset(
        torch.randn(192, 3, 16, 16),
        torch.randint(0, 10, (192,)),
    )
    loader = DataLoader(ds, batch_size=16, shuffle=False, num_workers=0)

    res = nt.tune_memory(
        model, opt, loss_fn, loader,
        goal=MemoryGoal.BALANCED,
        warmup_steps=3,
        measure_steps=6,
        equivalence_batches=3,
        tune_loader=False,
        batch_size_search=True,
        min_batch_size=8,
        max_batch_size=32,
        verbose=False,
    )

    assert res.memory_report is not None
    assert res.memory_report.batch_size_advice
    assert loader.batch_size == 16


def test_cuda_benchmark_comparison_and_existing_tune_compatibility():
    model, opt, loss_fn, batches = _make_workload(batch_size=24, img_size=64, width=64)
    for bx, by in batches[:2]:
        opt.zero_grad(set_to_none=True)
        loss_fn(model(bx), by).backward()
        opt.step()
    opt.zero_grad(set_to_none=True)

    # Controlled baseline vs activation checkpointing vs AMP profiles
    base_prof = profile_workload(
        model, opt, loss_fn, batches, device=DEVICE, config=TrainingConfig(),
        warmup_steps=2, measure_steps=4, profile_phases=False,
    )
    ckpt_prof = profile_workload(
        model, opt, loss_fn, batches, device=DEVICE,
        config=TrainingConfig(activation_checkpointing=True),
        warmup_steps=2, measure_steps=4, profile_phases=False,
    )
    assert base_prof.ok and ckpt_prof.ok
    assert ckpt_prof.peak_allocated_bytes < base_prof.peak_allocated_bytes

    # Existing tune() without optimize_memory must still work unchanged
    small_model, small_opt, small_loss, small_batches = _make_workload(
        batch_size=8, img_size=32, width=32, n_batches=4,
    )
    classic = nt.tune(
        small_model, small_opt, small_loss, small_batches,
        warmup_steps=4, measure_steps=10, equivalence_batches=3,
        tune_loader=False, verbose=False,
    )
    assert classic.memory_report is None
    assert classic.capabilities.is_cuda
