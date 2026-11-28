"""What using NovaTensor looks like from the outside.

    python examples/quickstart.py

The point of this file is the diff between BEFORE and AFTER below: three lines.
NovaTensor never takes over the loop, so anything that works in plain PyTorch --
custom architectures, gradient accumulation, schedulers, callbacks -- keeps
working, because NovaTensor never sees it.

BEFORE                                  AFTER
------                                  -----
                                        result = nt.tune(model, opt, loss_fn, loader)
                                        result.prepare(model)

for x, y in loader:                     for x, y in loader:
                                            x = result.input(x)
    opt.zero_grad()                         opt.zero_grad()
    out = model(x)                          with result.autocast():
    loss = loss_fn(out, y)                      loss = loss_fn(model(x), y)
    loss.backward()                         result.backward(loss)
    opt.step()                              result.step(opt)

`prepare` applies the one-off parts: memory format and global backend flags.
`input` applies the per-batch part. Both are needed, and applying only one is
worse than applying neither -- a model in channels_last fed NCHW batches makes
cuDNN transpose every input.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

import novatensor as nt

EPOCHS = 2
BATCH = 128
N_SAMPLES = 128 * 20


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
    optimizer = torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9)
    return model, optimizer


def make_loader(device):
    g = torch.Generator().manual_seed(1234)
    x = torch.randn(N_SAMPLES, 3, 32, 32, generator=g)
    teacher = torch.randn(10, 3 * 4 * 4, generator=g)
    feat = torch.nn.functional.adaptive_avg_pool2d(x, 4).flatten(1)
    y = (feat @ teacher.T).argmax(dim=1)
    # num_workers=0 deliberately: on Windows, workers spawn fresh interpreters,
    # and their startup cost would be charged to whichever run happened first.
    return DataLoader(
        TensorDataset(x.to(device), y.to(device)), batch_size=BATCH, shuffle=False
    )


def train(model, optimizer, loss_fn, loader, result=None) -> tuple[float, float]:
    """Run EPOCHS of training. With `result`, the three-line diff is applied."""
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    start = time.perf_counter()
    last = 0.0

    if result is not None:
        result.prepare(model)

    for _ in range(EPOCHS):
        for x, y in loader:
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
    loader = make_loader(device)
    steps_per_run = EPOCHS * len(loader)

    print("=" * 72)
    print("TUNING")
    print("=" * 72)
    model, optimizer = build(device)
    result = nt.tune(
        model, optimizer, loss_fn, loader,
        risk=nt.Risk.BALANCED,
        planned_steps=steps_per_run,
    )
    print()
    print(result.report())

    # Both runs start from identical fresh state, so the comparison is fair.
    print()
    print("=" * 72)
    print(f"TRAINING ({EPOCHS} epochs, {steps_per_run} steps each run)")
    print("=" * 72)

    model, optimizer = build(device)
    plain_s, plain_loss = train(model, optimizer, loss_fn, loader)
    print(f"  plain PyTorch : {plain_s:6.2f}s   final loss {plain_loss:.4f}")

    model, optimizer = build(device)
    tuned_s, tuned_loss = train(model, optimizer, loss_fn, loader, result=result)
    print(f"  + NovaTensor  : {tuned_s:6.2f}s   final loss {tuned_loss:.4f}")

    print()
    print(f"  configuration applied : {result.winning_name}")
    print(f"  end-to-end wall clock: {plain_s / tuned_s:.2f}x")
    print(f"  predicted from tuning: {result.expected_speedup:.2f}x")
    delta = abs(plain_s / tuned_s - result.expected_speedup)
    print(f"  prediction error: {delta:.2f}x", end="")
    if delta < 0.15:
        print("  (the tuning measurement held up end to end)")
    else:
        print("  -- the per-step measurement did NOT predict the full run;")
        print("     most likely the data pipeline, not compute, is the bottleneck")

    if tuned_loss > plain_loss * 3 or tuned_loss != tuned_loss:
        print("\n  WARNING: final loss diverged from the baseline; "
              "the equivalence check passed but convergence did not")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
