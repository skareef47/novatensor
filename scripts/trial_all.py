"""Measure every optimization combination on this machine.

    python scripts/trial_all.py

Mixed precision and channels_last compose, so they are enumerated as a lattice
and each point measured. Multiplying two separately-measured speedups would be a
guess: optimizations interact, sometimes negatively, and the only way to know is
to run the combination.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import torch
import torch.nn as nn

from novatensor.adapters import configs as cfg
from novatensor.adapters import layout
from novatensor.adapters.configs import TrainingConfig
from novatensor.adapters.equivalence import check_equivalence
from novatensor.adapters.timing import preserved, probe_steps
from novatensor.capabilities import probe
from novatensor.measure import compare, compare_wall_clock, summarize
from novatensor.policy import Risk, should_accept

# Warmup must cover cuDNN's algorithm search: with cudnn.benchmark on, the
# first call for each new shape times every candidate algorithm before picking
# one, which is slow and one-off. Five steps was not reliably enough.
WARMUP, MEASURE = 12, 30
BATCH, IMG, N_BATCHES = 128, 32, 8
PRETRAIN_MAX, PRETRAIN_TARGET = 200, 0.4
EQUIV_BATCHES = 6
PLANNED_STEPS = 5000


class SmallCNN(nn.Module):
    def __init__(self, n_classes: int = 10) -> None:
        super().__init__()

        def block(cin, cout):
            return nn.Sequential(
                nn.Conv2d(cin, cout, 3, padding=1, bias=False),
                nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                nn.Conv2d(cout, cout, 3, padding=1, bias=False),
                nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                nn.MaxPool2d(2),
            )

        self.features = nn.Sequential(block(3, 64), block(64, 128), block(128, 256))
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(256, n_classes)
        )

    def forward(self, x):
        return self.head(self.features(x))


def make_batches(device):
    g = torch.Generator().manual_seed(1234)
    teacher = torch.randn(10, 3 * 4 * 4, generator=g)
    out = []
    for _ in range(N_BATCHES):
        x = torch.randn(BATCH, 3, IMG, IMG, generator=g)
        feat = torch.nn.functional.adaptive_avg_pool2d(x, 4).flatten(1)
        y = (feat @ teacher.T).argmax(dim=1)
        out.append((x.to(device), y.to(device)))
    return out


def main() -> int:
    caps = probe()
    print("=" * 76)
    print(f"  {caps.summary()}")
    if caps.compile_unavailable_reason:
        print(f"  note: {caps.compile_unavailable_reason}")
    print("=" * 76)
    if not caps.is_cuda:
        print("No CUDA device; nothing here applies.")
        return 0

    device = torch.device("cuda")
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)

    model = SmallCNN().to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9)
    loss_fn = nn.CrossEntropyLoss()
    batches = make_batches(device)

    support = layout.inspect_model(model)
    print(f"\nchannels_last applicability: {support.reason}")

    # --- pre-train to mid-descent so gradients are structured ---
    pre = cfg.make_step(model, optimizer, loss_fn, device, TrainingConfig())
    with torch.no_grad():
        start = loss_fn(model(batches[0][0]), batches[0][1]).item()
    target, steps = start * PRETRAIN_TARGET, 0
    for i in range(PRETRAIN_MAX):
        pre(batches[i % len(batches)])
        steps = i + 1
        if steps % 5 == 0:
            with torch.no_grad():
                if loss_fn(model(batches[0][0]), batches[0][1]).item() <= target:
                    break
    with torch.no_grad():
        end = loss_fn(model(batches[0][0]), batches[0][1]).item()
    print(f"pre-trained {steps} steps: loss {start:.4f} -> {end:.4f}")

    initial = {k: v.detach().clone() for k, v in model.state_dict().items()}
    baseline_benchmark = bool(torch.backends.cudnn.benchmark)
    baseline_was_cl = any(
        p.is_contiguous(memory_format=torch.channels_last)
        for p in model.parameters() if p.dim() == 4
    )

    # --- baseline ---
    with preserved(model, optimizer):
        base = probe_steps(
            cfg.indexed(
                cfg.make_step(model, optimizer, loss_fn, device, TrainingConfig()),
                batches,
            ),
            WARMUP + MEASURE, label="fp32", device_type="cuda",
        )
    if base.error:
        print(f"baseline failed: {base.error}")
        return 1
    bs = summarize(base.timings_s, label="fp32", warmup=WARMUP)
    print(f"\nbaseline fp32: {bs.median_s * 1000:.2f} ms/step, "
          f"{base.peak_vram_gb:.2f} GB peak, noise {bs.relative_dispersion:.1%}")

    # --- the lattice ---
    print("\n" + "=" * 76)
    print(f"{'configuration':<62}{'ms/step':>9}{'speedup':>9}")
    print("=" * 76)

    rows = []
    for config in cfg.enumerate_configs(caps, model):
        with preserved(model, optimizer):
            cfg.apply_globals(config)
            if config.channels_last:
                layout.apply_to_model(model)  # outside the timed region
            scaler = config.make_scaler("cuda")
            res = probe_steps(
                cfg.indexed(
                    cfg.make_step(
                        model, optimizer, loss_fn, device, config, scaler=scaler
                    ),
                    batches,
                ),
                WARMUP + MEASURE, label=config.name, device_type="cuda",
            )

        with preserved(model, optimizer):
            cfg.apply_globals(config)
            if config.channels_last:
                layout.apply_to_model(model)
            eq = check_equivalence(
                model, optimizer, batches[:EQUIV_BATCHES],
                reference_step=cfg.make_step(
                    model, optimizer, loss_fn, device, TrainingConfig(),
                    backward_only=True,
                ),
                candidate_step=cfg.make_step(
                    model, optimizer, loss_fn, device, config,
                    backward_only=True, manual_scale=config.equiv_scale,
                ),
                grad_scale=config.equiv_scale,
                deviation_floor=config.deviation_floor,
            )

        if res.out_of_memory or res.error:
            print(f"{config.name:<62}{'--':>9}  "
                  f"{'OOM' if res.out_of_memory else 'error'}")
            continue

        s = summarize(res.timings_s, label=config.name, warmup=WARMUP)
        steady = compare(base.timings_s, res.timings_s, warmup=WARMUP,
                         baseline_label="fp32", candidate_label=config.name)
        wall = compare_wall_clock(base.timings_s, res.timings_s, warmup=WARMUP)
        vram = (res.peak_vram_gb / max(base.peak_vram_gb, 1e-9) - 1) * 100
        print(f"{config.name:<62}{s.median_s * 1000:9.2f}"
              f"{steady.speedup:8.3f}x")
        rows.append((config, steady, wall, eq))

    # --- equivalence and decisions ---
    print("\n" + "=" * 76)
    print("NUMERICAL EQUIVALENCE")
    print("=" * 76)
    for config, _, _, eq in rows:
        if eq.produced_non_finite:
            print(f"  {config.name:<62} NON-FINITE")
            continue
        print(f"  {config.name:<62} dev {eq.direction_deviation:.2e} "
              f"= {eq.deviation_over_floor:.2f}x floor, norm {eq.norm_ratio:.5f}")

    print("\n" + "=" * 76)
    print("DECISIONS")
    print("=" * 76)
    for risk in (Risk.CONSERVATIVE, Risk.BALANCED, Risk.AGGRESSIVE):
        print(f"\n  risk = {risk.value}")
        kept = []
        for config, steady, wall, eq in rows:
            d = should_accept(steady, wall, eq, risk, planned_steps=PLANNED_STEPS)
            if d.accept:
                kept.append((config, steady))
            print(f"    [{'KEEP' if d.accept else 'SKIP'}] {config.name}")
            print(f"           {d.reason}")
        if kept:
            best, bsteady = max(kept, key=lambda cs: cs[1].speedup)
            print(f"    -> best: {best.name} at {bsteady.speedup:.3f}x")
        else:
            print("    -> nothing accepted; configuration unchanged")

    # --- state restoration, including the invisible kind ---
    final = model.state_dict()
    drifted = [k for k, v in initial.items()
               if not torch.equal(final[k].detach(), v)]
    now_cl = any(
        p.is_contiguous(memory_format=torch.channels_last)
        for p in model.parameters() if p.dim() == 4
    )
    print("\n" + "=" * 76)
    ok = True
    if drifted:
        print(f"FAIL: {len(drifted)} weight tensors changed, first {drifted[0]}")
        ok = False
    else:
        print(f"Weights byte-identical ({len(initial)} tensors verified)")
    if now_cl != baseline_was_cl:
        print(f"FAIL: memory format leaked (channels_last={now_cl}, "
              f"expected {baseline_was_cl})")
        ok = False
    else:
        print(f"Memory format restored (channels_last={now_cl})")
    now_bench = bool(torch.backends.cudnn.benchmark)
    if now_bench != baseline_benchmark:
        print(f"FAIL: cudnn.benchmark leaked ({now_bench}, "
              f"expected {baseline_benchmark})")
        ok = False
    else:
        print(f"Global cuDNN flags restored (benchmark={now_bench})")
    print("=" * 76)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
