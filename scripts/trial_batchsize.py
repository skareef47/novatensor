"""What batch size gives the best throughput on this machine?

    python scripts/trial_batchsize.py

Measured in samples per second, not milliseconds per step: a larger batch
necessarily takes longer per step and may still finish an epoch sooner. Every
other trial in this project compares step times, which is only valid while the
step does a fixed amount of work.

The result is reported, never applied. Batch size changes the number of
optimizer updates per epoch and the gradient noise scale, so it changes the
model you end up with -- unlike mixed precision or memory layout, which compute
the same function. Throughput cannot tell you whether the resulting model is as
good, so the decision stays with the person who knows their learning-rate
schedule.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from novatensor.adapters import configs as cfg
from novatensor.adapters.amp import BF16
from novatensor.adapters.batchsize import batches_available, trial_batch_size
from novatensor.adapters.configs import TrainingConfig
from novatensor.capabilities import probe
from novatensor.measure import candidate_sizes, summarize_batch_search

CURRENT_BATCH = 128
IMG = 32
# Large enough that prefetching cannot cover an epoch even at the top of the
# ladder. With 7,680 samples a batch of 1024 left 7 batches per epoch, and with
# two workers prefetching two each, most steps hit already-fetched data -- the
# timing reflected prefetch coverage rather than batch size.
N_SAMPLES = 1024 * 16
MIN_BATCHES_PER_EPOCH = 12


class ImageLikeDataset(Dataset):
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


def main() -> int:
    caps = probe()
    print("=" * 76)
    print(f"  {caps.summary()}")
    if caps.is_memory_constrained:
        print(f"  note: {caps.total_vram_gb:.1f} GB, so this search runs near the "
              "OOM edge; failed trials release memory before the next one")
    print("=" * 76)

    device = torch.device("cuda" if caps.is_cuda else "cpu")
    torch.manual_seed(0)
    model = SmallCNN().to(device)
    opt = torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9)
    loss_fn = nn.CrossEntropyLoss()
    dataset = ImageLikeDataset(N_SAMPLES)
    loader = DataLoader(
        dataset, batch_size=CURRENT_BATCH, shuffle=True,
        num_workers=2, pin_memory=caps.is_cuda, persistent_workers=True,
    )

    initial = {k: v.detach().clone() for k, v in model.state_dict().items()}
    sizes = candidate_sizes(CURRENT_BATCH)

    # The winning compute configuration from the lattice, since VRAM headroom
    # depends on precision: half precision roughly doubles the batch that fits,
    # so searching at fp32 would find the wrong answer for how you will train.
    config = TrainingConfig(amp=BF16, channels_last=True) if caps.is_cuda else None

    for label, cfg_used in (
        ("fp32", TrainingConfig()),
        ("bf16 + channels_last", config),
    ):
        if cfg_used is None:
            continue
        print(f"\n{'=' * 76}")
        print(f"BATCH SIZE SEARCH ({label})")
        print("=" * 76)
        results = []
        for size in sizes:
            available = batches_available(loader, size)
            if 0 <= available < MIN_BATCHES_PER_EPOCH:
                print(f"  {size:>5}: skipped -- only {available} batches per "
                      f"epoch, so prefetching would dominate the timing")
                continue
            r = trial_batch_size(
                model, opt, loss_fn, loader, device, size, cfg_used
            )
            results.append(r)
            if r.out_of_memory:
                print(f"  {size:>5}: out of memory")
            elif r.error:
                print(f"  {size:>5}: {r.error[:60]}")
            else:
                print(f"  {size:>5}: {r.samples_per_second:8.0f} samples/s, "
                      f"{r.peak_vram_gb:.2f} GB peak")

        finding = summarize_batch_search(CURRENT_BATCH, results)
        print()
        print(finding.describe())
        if finding.semantic_warning:
            print()
            for line in _wrap(finding.semantic_warning, 72):
                print(f"  {line}")

    final = model.state_dict()
    drifted = [k for k, v in initial.items()
               if not torch.equal(final[k].detach(), v)]
    print("\n" + "=" * 76)
    if drifted:
        print(f"FAIL: {len(drifted)} weight tensors changed, first {drifted[0]}")
        return 1
    print(f"Weights byte-identical ({len(initial)} tensors verified)")
    print("=" * 76)
    return 0


def _wrap(text: str, width: int) -> list[str]:
    words, lines, line = text.split(), [], ""
    for w in words:
        if len(line) + len(w) + 1 > width:
            lines.append(line)
            line = w
        else:
            line = f"{line} {w}".strip()
    if line:
        lines.append(line)
    return lines


if __name__ == "__main__":
    raise SystemExit(main())
