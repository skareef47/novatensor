"""What using NovaTensor looks like from the outside.

    python examples/quickstart.py

The point of this file is the diff between BEFORE and AFTER. NovaTensor never
takes over the loop, so anything that works in plain PyTorch -- custom
architectures, gradient accumulation, schedulers, callbacks -- keeps working,
because NovaTensor never sees it.

BEFORE                              AFTER
------                              -----
                                    result = nt.tune(model, opt, loss_fn, loader)
                                    loader = result.loader
                                    result.prepare(model)

for x, y in loader:                 for x, y in loader:
                                        x = result.input(x)
    opt.zero_grad()                     opt.zero_grad()
    out = model(x)                      with result.autocast():
    loss = loss_fn(out, y)                  loss = loss_fn(model(x), y)
    loss.backward()                     result.backward(loss)
    opt.step()                          result.step(opt)

`result.loader` is the tuned DataLoader, or the original one if no configuration
beat it, so it can be used unconditionally. `prepare` applies the one-off parts
(memory format, global backend flags) and `input` the per-batch part.

The dataset here does real per-sample CPU work rather than handing over tensors
already resident on the GPU. That matters: with device-resident data the
pipeline stage has nothing to find, and the compute speedup looks like it will
translate to wall clock when on a real dataset it may not.

Note the `if __name__ == "__main__":` guard. Windows spawns DataLoader workers by
re-importing this module, so without it each worker would re-run the script.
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

import novatensor as nt

EPOCHS = 2
BATCH = 128
IMG = 32
N_SAMPLES = BATCH * 30


class ImageLikeDataset(Dataset):
    """Synthetic data with per-sample cost resembling decode plus augmentation."""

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


def build(device):
    torch.manual_seed(0)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(0)
    model = SmallCNN().to(device)
    return model, torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9)


def train(model, optimizer, loss_fn, loader, device, result=None):
    """Run EPOCHS of training; with `result`, the tuned configuration applies."""
    if result is not None:
        result.prepare(model)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    start = time.perf_counter()
    last = None

    for _ in range(EPOCHS):
        for x, y in loader:
            x = x.to(device, non_blocking=getattr(loader, "pin_memory", False))
            y = y.to(device, non_blocking=getattr(loader, "pin_memory", False))
            optimizer.zero_grad(set_to_none=True)
            if result is None:
                loss = loss_fn(model(x), y)
                loss.backward()
                optimizer.step()
            else:
                x = result.input(x)
                with result.autocast():
                    loss = loss_fn(model(x), y)
                result.backward(loss)
                result.step(optimizer)
            last = loss

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    # .item() only after synchronising, so it never forces a mid-loop sync
    return time.perf_counter() - start, float(last.item())


def main() -> int:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    loss_fn = nn.CrossEntropyLoss()
    dataset = ImageLikeDataset(N_SAMPLES)

    print("=" * 72)
    print("TUNING")
    print("=" * 72)
    model, optimizer = build(device)
    plain_loader = DataLoader(dataset, batch_size=BATCH, shuffle=True)
    result = nt.tune(
        model, optimizer, loss_fn, plain_loader,
        risk=nt.Risk.BALANCED,
        planned_steps=EPOCHS * len(plain_loader),
    )
    print()
    print(result.report())

    print()
    print("=" * 72)
    print(f"TRAINING ({EPOCHS} epochs, {len(plain_loader)} steps per epoch)")
    print("=" * 72)

    model, optimizer = build(device)
    plain_s, plain_loss = train(
        model, optimizer, loss_fn,
        DataLoader(dataset, batch_size=BATCH, shuffle=True), device,
    )
    print(f"  plain PyTorch : {plain_s:6.2f}s   final loss {plain_loss:.4f}")

    model, optimizer = build(device)
    tuned_s, tuned_loss = train(
        model, optimizer, loss_fn, result.loader, device, result=result
    )
    print(f"  + NovaTensor  : {tuned_s:6.2f}s   final loss {tuned_loss:.4f}")

    actual = plain_s / tuned_s
    print()
    print(f"  loader applied  : {result.loader_description or 'unchanged'}")
    print(f"  compute applied : {result.winning_name}")
    print(f"  end-to-end      : {actual:.2f}x")
    print(f"  predicted       : {result.total_speedup:.2f}x")
    # Relative, not absolute: a 0.3x miss on a 2x prediction is a 13% error,
    # while the same 0.3x on a 1.1x prediction would be a 27% one. An absolute
    # threshold flags the larger speedups unfairly.
    relative = abs(actual - result.total_speedup) / result.total_speedup
    print(f"  prediction error: {relative:.0%}", end="")
    if relative < 0.15:
        print("   (the tuning measurement held up end to end)")
    else:
        print()
        print("     The per-step measurement did not predict the full run.")
        print("     Likely sources, in order: worker startup paid once over two")
        print("     epochs, the epoch boundary re-creating iterators, and the")
        print("     block-timing sync still costing a little the real loop avoids.")

    if tuned_loss != tuned_loss or tuned_loss > plain_loss * 3:
        print("\n  WARNING: final loss diverged from the baseline")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
