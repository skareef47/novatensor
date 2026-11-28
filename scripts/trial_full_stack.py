"""Everything together: fix the pipeline first, then optimize compute.

    python scripts/trial_full_stack.py

The order is the finding. Measured separately on an RTX 3050, loader
configuration was worth 1.861x and the compute lattice 1.948x -- but the compute
win only materialises once the fetch is overlapped, and the pipeline win only
matters because the default is serialised. Doing compute first and declaring
victory would have reported a speedup the user could not reproduce on a real
dataset.

So: measure where the time goes, tune the loader, re-measure, then run the
compute lattice against the *tuned* baseline, and finally verify the whole stack
end to end against PyTorch's defaults.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from novatensor.adapters import configs as cfg
from novatensor.adapters import dataflow, layout
from novatensor.adapters.configs import TrainingConfig
from novatensor.adapters.equivalence import check_equivalence
from novatensor.adapters.timing import (
    preserved,
    probe_blocks,
    synchronize,
)
from novatensor.capabilities import probe
from novatensor.measure import attribute, compare, summarize
from novatensor.policy import Risk, should_accept

BATCH, IMG = 128, 32
N_SAMPLES = BATCH * 40
MEASURE, WARMUP = 20, 4
EQUIV_BATCHES = 6


class SyntheticImageDataset(Dataset):
    """Per-sample CPU cost resembling image decode plus augmentation."""

    def __init__(self, n: int) -> None:
        self.n = n
        self.teacher = np.random.default_rng(1).normal(size=(10, 3 * 4 * 4))

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, idx: int):
        rng = np.random.default_rng(idx)
        x = rng.integers(0, 256, size=(IMG, IMG, 3), dtype=np.uint8).astype(
            np.float32
        ) / 255.0
        for _ in range(3):
            x = (
                x + np.roll(x, 1, 0) + np.roll(x, -1, 0)
                + np.roll(x, 1, 1) + np.roll(x, -1, 1)
            ) / 5.0
        x = (x - x.mean()) / (x.std() + 1e-6)
        chw = np.transpose(x, (2, 0, 1)).copy()
        pooled = chw.reshape(3, 4, IMG // 4, 4, IMG // 4).mean(axis=(2, 4)).reshape(-1)
        return torch.from_numpy(chw), int(np.argmax(self.teacher @ pooled))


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


def time_loop(model, opt, loss_fn, loader, device, config,
              n_blocks=12, block_size=5, warmup=10):
    """Per-step seconds through a real loader, timed in blocks.

    Blocks rather than individual steps because a CUDA sync after every step
    both spin-waits on a CPU core (competing with CPU-bound data loading) and
    forbids the CPU from queueing the next step while the GPU runs the current
    one. Measured on an RTX 3050, per-step timing reported 87.28 ms/step where
    the real loop ran at 38.5 ms/step, and the distortion was larger for the
    untuned baseline -- inflating a reported 2.08x speedup to 4.86x.
    """
    step = cfg.make_step(
        model, opt, loss_fn, device, config, scaler=config.make_scaler(device.type)
    )
    it = iter(loader)
    non_blocking = bool(getattr(loader, "pin_memory", False))

    def one_step():
        nonlocal it
        try:
            x, y = next(it)
        except StopIteration:
            it = iter(loader)
            x, y = next(it)
        x = x.to(device, non_blocking=non_blocking)
        y = y.to(device, non_blocking=non_blocking)
        if config.channels_last:
            x = layout.apply_to_input(x)
        step((x, y))

    for _ in range(warmup):
        one_step()
    synchronize(device.type)

    timings = []
    for _ in range(n_blocks):
        synchronize(device.type)
        start = time.perf_counter()
        for _ in range(block_size):
            one_step()
        synchronize(device.type)
        timings.append((time.perf_counter() - start) / block_size)
    return timings


def main() -> int:
    caps = probe()
    print("=" * 76)
    print(f"  {caps.summary()}")
    print("=" * 76)

    device = torch.device("cuda" if caps.is_cuda else "cpu")
    torch.manual_seed(0)
    model = SmallCNN().to(device)
    opt = torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9)
    loss_fn = nn.CrossEntropyLoss()
    dataset = SyntheticImageDataset(N_SAMPLES)
    base_loader = DataLoader(dataset, batch_size=BATCH, shuffle=True)
    plain = TrainingConfig()

    # ---------- 1. where does the time go ----------
    fetch = dataflow.time_fetches(base_loader, MEASURE)
    data_s = summarize(fetch, label="fetch").median_s
    cached = next(iter(DataLoader(dataset, batch_size=BATCH)))
    cached = (cached[0].to(device), cached[1].to(device))
    comp = probe_blocks(
        lambda i: cfg.make_step(model, opt, loss_fn, device, plain)(cached),
        label="compute", device_type=device.type,
    )
    compute_s = summarize(comp.timings_s, label="compute").median_s
    default = time_loop(model, opt, loss_fn, base_loader, device, plain)
    default_s = summarize(default, label="default").median_s

    print("\n" + "=" * 76)
    print("STEP 1 - WHERE THE TIME GOES (PyTorch defaults)")
    print("=" * 76)
    b0 = attribute(data_s, compute_s, default_s, num_workers=0)
    print(f"  {b0.describe()}")
    print(f"  {b0.advice()}")

    # ---------- 2. tune the loader ----------
    print("\n" + "=" * 76)
    print("STEP 2 - LOADER CONFIGURATION")
    print("=" * 76)
    print(f"  {'(default) workers=0':<52}{default_s * 1000:9.2f} ms  1.000x")

    best_loader, best_spec, best_t = base_loader, dataflow.describe(base_loader), default
    for spec in dataflow.candidate_specs(caps, dataflow.describe(base_loader)):
        try:
            loader = dataflow.rebuild(base_loader, spec)
            t = time_loop(model, opt, loss_fn, loader, device, plain,
                          warmup=14 if spec.num_workers else 10)
        except Exception as exc:
            print(f"  {spec.name:<52}{'--':>9}     {type(exc).__name__}")
            continue
        r = compare(default, t, baseline_label="default", candidate_label=spec.name)
        mark = "" if r.is_improvement else "  (not significant)"
        print(f"  {spec.name:<52}"
              f"{summarize(t, label='x').median_s * 1000:9.2f} ms  "
              f"{r.speedup:.3f}x{mark}")
        if r.is_improvement and r.speedup > compare(
            default, best_t, baseline_label="d", candidate_label="b"
        ).speedup:
            best_loader, best_spec, best_t = loader, spec, t

    tuned_s = summarize(best_t, label="tuned").median_s
    loader_gain = default_s / tuned_s
    print(f"\n  best loader: {best_spec.name}  ({loader_gain:.3f}x)")
    b1 = attribute(data_s, compute_s, tuned_s, num_workers=best_spec.num_workers)
    print(f"  {b1.describe()}")
    print(f"  {b1.advice()}")

    # ---------- 3. compute lattice against the TUNED loader ----------
    print("\n" + "=" * 76)
    print("STEP 3 - COMPUTE LATTICE (measured on the tuned loader)")
    print("=" * 76)

    winner, winner_gain, winner_t = plain, 1.0, best_t
    for config in cfg.enumerate_configs(caps, model):
        if config.cudnn_benchmark:
            continue  # measured harmful on this machine; skip to save time
        with preserved(model, opt):
            cfg.apply_globals(config)
            if config.channels_last:
                layout.apply_to_model(model)
            t = time_loop(model, opt, loss_fn, best_loader, device, config)
            eq = check_equivalence(
                model, opt, [cached] * EQUIV_BATCHES,
                reference_step=cfg.make_step(
                    model, opt, loss_fn, device, plain, backward_only=True
                ),
                candidate_step=cfg.make_step(
                    model, opt, loss_fn, device, config, backward_only=True,
                    manual_scale=config.equiv_scale,
                ),
                grad_scale=config.equiv_scale,
                deviation_floor=config.deviation_floor,
            )
        r = compare(best_t, t, baseline_label="tuned", candidate_label=config.name)
        w = __import__("novatensor.measure", fromlist=["compare_wall_clock"])
        decision = should_accept(
            r, w.compare_wall_clock(best_t, t), eq, Risk.BALANCED,
            planned_steps=5000,
        )
        print(f"  [{'KEEP' if decision.accept else 'SKIP'}] {config.name:<54}"
              f"{summarize(t, label='x').median_s * 1000:8.2f} ms  {r.speedup:.3f}x")
        if decision.accept and r.speedup > winner_gain:
            winner, winner_gain, winner_t = config, r.speedup, t

    # ---------- 4. the whole stack ----------
    final_s = summarize(winner_t, label="final").median_s

    # Re-measure compute under the winning configuration. Reusing the fp32
    # figure here described a different configuration entirely, and produced a
    # step that appeared to contain more compute than it took.
    with preserved(model, opt):
        cfg.apply_globals(winner)
        if winner.channels_last:
            layout.apply_to_model(model)
        cached_w = (
            layout.apply_to_input(cached[0]) if winner.channels_last else cached[0],
            cached[1],
        )
        comp2 = probe_blocks(
            lambda i: cfg.make_step(
                model, opt, loss_fn, device, winner,
                scaler=winner.make_scaler(device.type),
            )(cached_w),
            label="compute-final", device_type=device.type,
        )
    final_compute_s = summarize(comp2.timings_s, label="compute-final").median_s
    print("\n" + "=" * 76)
    print("FULL STACK vs PYTORCH DEFAULTS")
    print("=" * 76)
    print(f"  defaults         : {default_s * 1000:7.2f} ms/step")
    print(f"  + loader tuning  : {tuned_s * 1000:7.2f} ms/step   "
          f"({loader_gain:.3f}x)")
    print(f"  + {winner.name:<15}: {final_s * 1000:7.2f} ms/step   "
          f"({winner_gain:.3f}x on top)")
    print(f"\n  total            : {default_s / final_s:.3f}x")
    print(f"  loader config    : {best_spec.name}")
    print(f"  compute config   : {winner.name}")
    print(f"\n  compute under the winning config: "
          f"{final_compute_s * 1000:.2f} ms (was {compute_s * 1000:.2f} ms at fp32)")
    b2 = attribute(data_s, final_compute_s, final_s,
                   num_workers=best_spec.num_workers)
    print(f"\n  {b2.describe()}")
    print(f"  {b2.advice()}")
    print("=" * 76)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
