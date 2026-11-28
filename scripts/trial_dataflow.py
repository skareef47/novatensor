"""Where does the time go, and does loader configuration help?

    python scripts/trial_dataflow.py

Unlike the other trials, this one uses a dataset with real per-sample CPU cost
rather than tensors already resident on the GPU. That choice is the point: with
GPU-resident data the pipeline measures nothing, and every compute speedup looks
like it will translate to wall clock. A laptop loading from disk and running
transforms is the case that actually decides whether a compute optimization is
worth anything.

The entry point is guarded with `if __name__ == "__main__":` because Windows
spawns workers by re-importing this module. Without the guard, each worker would
re-run the script.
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
from novatensor.adapters import dataflow
from novatensor.adapters import layout
from novatensor.adapters.configs import TrainingConfig
from novatensor.adapters.timing import probe_blocks, synchronize
from novatensor.capabilities import probe
from novatensor.measure import attribute, compare, summarize

BATCH = 128
IMG = 32
N_SAMPLES = BATCH * 40
MEASURE_BATCHES = 20
WARMUP = 3


class SyntheticImageDataset(Dataset):
    """A dataset with per-sample CPU cost resembling image decode + transform.

    The work is deliberately real -- array allocation, a float conversion, a
    normalisation and a small convolution-like blur -- rather than a sleep. A
    sleep releases the GIL and would make worker scaling look better than it is;
    actual CPU work contends the way real decoding and augmentation do.
    """

    def __init__(self, n: int) -> None:
        self.n = n
        self.rng = np.random.default_rng(0)
        self.teacher = np.random.default_rng(1).normal(size=(10, 3 * 4 * 4))

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, idx: int):
        rng = np.random.default_rng(idx)
        raw = rng.integers(0, 256, size=(IMG, IMG, 3), dtype=np.uint8)
        x = raw.astype(np.float32) / 255.0
        # a cheap separable blur, standing in for a resize/augment pass
        for _ in range(3):
            x = (
                x
                + np.roll(x, 1, axis=0)
                + np.roll(x, -1, axis=0)
                + np.roll(x, 1, axis=1)
                + np.roll(x, -1, axis=1)
            ) / 5.0
        x = (x - x.mean()) / (x.std() + 1e-6)
        chw = np.transpose(x, (2, 0, 1)).copy()
        pooled = chw.reshape(3, 4, IMG // 4, 4, IMG // 4).mean(axis=(2, 4)).reshape(-1)
        y = int(np.argmax(self.teacher @ pooled))
        return torch.from_numpy(chw), y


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


def time_real_loop(model, opt, loss_fn, loader, device, config,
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
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9)
    loss_fn = nn.CrossEntropyLoss()

    dataset = SyntheticImageDataset(N_SAMPLES)
    baseline_loader = DataLoader(dataset, batch_size=BATCH, shuffle=True)
    current = dataflow.describe(baseline_loader)
    print(f"\nPyTorch defaults: {current.name}")

    # --- the three measurements ---
    fetch = dataflow.time_fetches(baseline_loader, MEASURE_BATCHES)
    data_s = summarize(fetch, label="fetch").median_s

    cached = next(iter(DataLoader(dataset, batch_size=BATCH)))
    cached = (cached[0].to(device), cached[1].to(device))
    comp = probe_blocks(
        lambda i: cfg.make_step(
            model, optimizer, loss_fn, device, TrainingConfig()
        )((cached[0], cached[1])),
        label="compute", device_type=device.type,
    )
    compute_s = summarize(comp.timings_s, label="compute").median_s

    real = time_real_loop(
        model, optimizer, loss_fn, baseline_loader, device, TrainingConfig()
    )
    combined_s = summarize(real, label="step").median_s

    bottleneck = attribute(data_s, compute_s, combined_s)
    print("\n" + "=" * 76)
    print("WHERE THE TIME GOES")
    print("=" * 76)
    print(f"  {bottleneck.describe()}")
    print(f"\n  {bottleneck.advice()}")
    print(f"\n  compute optimizations capped at {bottleneck.compute_headroom:.2f}x")
    print(f"  pipeline work worth up to      {bottleneck.pipeline_headroom:.2f}x")

    # --- loader configurations ---
    print("\n" + "=" * 76)
    print(f"{'loader configuration':<48}{'ms/step':>10}{'speedup':>10}")
    print("=" * 76)
    print(f"{'(default) ' + current.name:<48}{combined_s * 1000:10.2f}"
          f"{1.0:9.3f}x")

    best_spec, best_timings, best_speedup = current, real, 1.0
    for spec in dataflow.candidate_specs(caps, current):
        try:
            loader = dataflow.rebuild(baseline_loader, spec)
            timings = time_real_loop(
                model, optimizer, loss_fn, loader, device, TrainingConfig(),
                warmup=14 if spec.num_workers else 10,
            )
        except Exception as exc:  # worker startup failures land here
            print(f"{spec.name:<48}{'--':>10}  {type(exc).__name__}: "
                  f"{str(exc)[:40]}")
            continue

        s = summarize(timings, label=spec.name)
        result = compare(real, timings, baseline_label="default",
                         candidate_label=spec.name)
        flag = "" if result.is_improvement else "  (not significant)"
        print(f"{spec.name:<48}{s.median_s * 1000:10.2f}"
              f"{result.speedup:9.3f}x{flag}")
        if result.is_improvement and result.speedup > best_speedup:
            best_spec, best_timings, best_speedup = spec, timings, result.speedup

    print("\n" + "=" * 76)
    if best_spec is current:
        print("No loader configuration beat the default measurably.")
    else:
        final = attribute(
            data_s, compute_s, summarize(best_timings, label="best").median_s
        )
        print(f"Best: {best_spec.name} at {best_speedup:.3f}x")
        print(f"  {final.describe()}")
        print(f"  compute optimizations now capped at "
              f"{final.compute_headroom:.2f}x "
              f"(was {bottleneck.compute_headroom:.2f}x)")
    print("=" * 76)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
