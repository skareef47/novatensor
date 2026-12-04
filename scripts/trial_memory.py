"""Controlled memory optimization benchmark across strategies on real hardware.

    python scripts/trial_memory.py

Compares:
1. Original PyTorch baseline
2. BF16 automatic mixed precision
3. FP16 automatic mixed precision
4. Activation checkpointing
5. Channels-last memory format
6. Combined compatible optimizations
7. NovaTensor-selected configuration via ``nt.tune_memory()``
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import torch
import torch.nn as nn

import novatensor as nt
from novatensor.adapters import checkpointing as ckpt_mod
from novatensor.adapters import configs as cfg
from novatensor.adapters import layout
from novatensor.adapters.amp import BF16, FP16
from novatensor.adapters.configs import TrainingConfig, capture_original, compare_candidate
from novatensor.adapters.timing import preserved, probe_blocks
from novatensor.capabilities import probe
from novatensor.measure.memory import format_bytes
from novatensor.policy import MemoryCheck, MemoryGoal, Risk, should_accept_memory

BATCH, IMG, WIDTH, N_BATCHES = 32, 64, 64, 6
WARMUP_STEPS, MEASURE_STEPS = 4, 10


class BenchmarkCNN(nn.Module):
    def __init__(self, width: int = WIDTH, n_classes: int = 10) -> None:
        super().__init__()

        def stage(cin: int, cout: int) -> nn.Sequential:
            return nn.Sequential(
                nn.Conv2d(cin, cout, 3, padding=1, bias=False),
                nn.BatchNorm2d(cout),
                nn.ReLU(),
                nn.Conv2d(cout, cout, 3, padding=1, bias=False),
                nn.BatchNorm2d(cout),
                nn.ReLU(),
            )

        self.stage1 = stage(3, width)
        self.stage2 = stage(width, width)
        self.stage3 = stage(width, width)
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(width, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        return self.head(x)


def main() -> int:
    caps = probe()
    print("=" * 88)
    print(f"  {caps.summary()}")
    print("=" * 88)
    device = torch.device("cuda" if caps.is_cuda else "cpu")
    device_type = "cuda" if caps.is_cuda else "cpu"

    torch.manual_seed(0)
    model = BenchmarkCNN().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    loss_fn = nn.CrossEntropyLoss()
    batches = [
        (
            torch.randn(BATCH, 3, IMG, IMG, device=device),
            torch.randint(0, 10, (BATCH,), device=device),
        )
        for _ in range(N_BATCHES)
    ]

    # Pre-step away from exact zero-gradient initialization so equivalence checks are well-conditioned
    for i in range(4):
        bx, by = batches[i % len(batches)]
        optimizer.zero_grad(set_to_none=True)
        loss_fn(model(bx), by).backward()
        optimizer.step()
    optimizer.zero_grad(set_to_none=True)

    # 1. Standalone read-only memory profile
    profile = nt.profile_memory(model, optimizer, loss_fn, batches, warmup_steps=2, measure_steps=4)
    print("\n" + profile.report())

    # 2. Controlled per-strategy benchmark
    strategies: list[tuple[str, TrainingConfig]] = [
        ("1. Original PyTorch baseline", TrainingConfig()),
    ]
    if caps.supports_bf16:
        strategies.append(("2. BF16", TrainingConfig(amp=BF16)))
    if caps.supports_fp16:
        strategies.append(("3. FP16", TrainingConfig(amp=FP16)))
    strategies.append(("4. Activation Checkpointing", TrainingConfig(activation_checkpointing=True)))
    strategies.append(("5. Channels-last", TrainingConfig(channels_last=True)))
    best_amp = BF16 if caps.supports_bf16 else (FP16 if caps.supports_fp16 else None)
    strategies.append((
        "6. Combined (AMP + CL + Ckpt)",
        TrainingConfig(amp=best_amp, channels_last=True, activation_checkpointing=True),
    ))

    with preserved(model, optimizer):
        reference = capture_original(model, optimizer, loss_fn, device, batches[:4])

    base_alloc = 0
    base_res = 0
    base_timings: list[float] = []

    print("\n" + "=" * 88)
    print("CONTROLLED STRATEGY BENCHMARK (n_blocks=12, block_size=5, warmup=8)")
    print("=" * 88)
    for idx, (label, cand) in enumerate(strategies):
        with preserved(model, optimizer):
            eq = compare_candidate(model, optimizer, loss_fn, device, cand, reference)
        with preserved(model, optimizer):
            cfg.apply_globals(cand)
            if cand.channels_last:
                layout.apply_to_model(model)
            if cand.activation_checkpointing:
                ckpt_mod.apply_to_model(model)
            pr = probe_blocks(
                cfg.indexed(
                    cfg.make_step(
                        model, optimizer, loss_fn, device, cand,
                        scaler=cand.make_scaler(device_type),
                    ),
                    batches,
                ),
                n_blocks=12, block_size=5, warmup=8,
                label=label, device_type=device_type,
            )
        if pr.error or not pr.timings_s:
            print(f"{label:32s} | FAILED: {pr.error}")
            continue
        if idx == 0:
            base_alloc = pr.peak_vram_bytes
            base_res = pr.peak_reserved_bytes
            base_timings = list(pr.timings_s)
        summ = nt.summarize(pr.timings_s, label=label)
        med_ms = summ.median_s * 1000.0
        mad_ms = summ.mad_s * 1000.0
        sps = (BATCH / summ.median_s) if summ.median_s > 0 else 0.0
        red_pct = ((base_alloc - pr.peak_vram_bytes) / base_alloc * 100.0) if base_alloc > 0 else 0.0
        speedup = (nt.summarize(base_timings).median_s / summ.median_s) if base_timings and summ.median_s > 0 else 1.0
        mc = MemoryCheck(
            baseline_peak_allocated_bytes=base_alloc,
            candidate_peak_allocated_bytes=pr.peak_vram_bytes,
            baseline_peak_reserved_bytes=base_res,
            candidate_peak_reserved_bytes=pr.peak_reserved_bytes,
            total_device_bytes=caps.total_vram_bytes,
            out_of_memory=pr.out_of_memory,
        )
        safety = "SAFE" if mc.within_safety_margin else "UNSAFE"
        print(
            f"{label:32s} | alloc {format_bytes(pr.peak_vram_bytes):>10s} ({red_pct:+5.1f}%) | "
            f"res {format_bytes(pr.peak_reserved_bytes):>10s} | "
            f"{med_ms:6.2f}+/-{mad_ms:4.2f} ms ({speedup:4.2f}x, {sps:6.0f} samp/s) | "
            f"dir_dev {eq.direction_deviation:.2e} | {safety}"
        )

    # 3. NovaTensor-selected configurations (BALANCED and MINIMUM_MEMORY)
    for goal in (MemoryGoal.BALANCED, MemoryGoal.MINIMUM_MEMORY):
        print("\n" + "=" * 88)
        print(f"7. NOVATENSOR SELECTED (goal={goal.value})")
        print("=" * 88)
        res = nt.tune_memory(
            model, optimizer, loss_fn, batches,
            goal=goal, risk=Risk.BALANCED,
            warmup_steps=WARMUP_STEPS, measure_steps=MEASURE_STEPS,
            equivalence_batches=4, tune_loader=False, verbose=False,
        )
        print(res.report())

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
