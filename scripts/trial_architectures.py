"""Does NovaTensor behave correctly on architectures other than a conv net?

    python scripts/trial_architectures.py

Everything measured so far used one small CNN. The project rule is "do not claim
universal compatibility without tests", so this exercises the paths that only a
different architecture reaches:

* **MLP** -- no 4D parameters, so channels_last must be skipped rather than
  applied. That branch has only ever run against stand-in objects in unit tests.
* **LSTM** -- cuDNN's fused RNN kernels have their own dtype handling, so
  gradient equivalence through them is a different code path entirely.
* **Transformer encoder** -- softmax over attention logits can overflow in fp16.
  This is the classic case where a model is fine in bf16 and diverges in fp16,
  and where autocast's per-op dtype policy decides the outcome.
* **ViT-style** -- a conv patch embedding feeding a transformer, so
  channels_last is applicable but only to part of the network.
* **Autoencoder with transposed convolutions** -- ConvTranspose2d has 4D weights
  with a different layout convention from Conv2d.

Pass means: applicability detected correctly, equivalence measured without
producing infinities, a decision reached, and all state restored. It does not
mean every optimization helps -- a rejection is a valid outcome and often the
right one.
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
from novatensor.adapters.timing import preserved, probe_blocks
from novatensor.capabilities import probe
from novatensor.measure import compare, compare_wall_clock, summarize
from novatensor.policy import Risk, should_accept

BATCH = 32
PRETRAIN = 25
EQUIV_BATCHES = 5


class MLP(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(256, 512), nn.ReLU(),
            nn.Linear(512, 512), nn.ReLU(),
            nn.Linear(512, 10),
        )

    def forward(self, x):
        return self.net(x)


class LSTMClassifier(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.lstm = nn.LSTM(64, 128, num_layers=2, batch_first=True)
        self.head = nn.Linear(128, 10)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.head(out[:, -1])


class TransformerClassifier(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        layer = nn.TransformerEncoderLayer(
            d_model=128, nhead=4, dim_feedforward=256,
            batch_first=True, dropout=0.0,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=2)
        self.head = nn.Linear(128, 10)

    def forward(self, x):
        return self.head(self.encoder(x).mean(dim=1))


class TinyViT(nn.Module):
    """Conv patch embedding into a transformer: channels_last applies partly."""

    def __init__(self) -> None:
        super().__init__()
        self.patch = nn.Conv2d(3, 128, kernel_size=8, stride=8)
        layer = nn.TransformerEncoderLayer(
            d_model=128, nhead=4, dim_feedforward=256,
            batch_first=True, dropout=0.0,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=2)
        self.head = nn.Linear(128, 10)

    def forward(self, x):
        t = self.patch(x).flatten(2).transpose(1, 2)
        return self.head(self.encoder(t).mean(dim=1))


class ConvAutoencoder(nn.Module):
    """ConvTranspose2d weights are 4D with a different layout convention."""

    def __init__(self) -> None:
        super().__init__()
        self.enc = nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.ReLU(),
        )
        self.dec = nn.Sequential(
            nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1), nn.ReLU(),
            nn.ConvTranspose2d(32, 3, 4, stride=2, padding=1),
        )

    def forward(self, x):
        return self.dec(self.enc(x))


def batches_for(name: str, device, n: int = 8):
    g = torch.Generator().manual_seed(7)
    out = []
    for _ in range(n):
        if name == "MLP":
            x = torch.randn(BATCH, 256, generator=g)
            y = torch.randint(0, 10, (BATCH,), generator=g)
        elif name == "LSTM":
            x = torch.randn(BATCH, 24, 64, generator=g)
            y = torch.randint(0, 10, (BATCH,), generator=g)
        elif name in ("Transformer",):
            x = torch.randn(BATCH, 24, 128, generator=g)
            y = torch.randint(0, 10, (BATCH,), generator=g)
        elif name == "TinyViT":
            x = torch.randn(BATCH, 3, 32, 32, generator=g)
            y = torch.randint(0, 10, (BATCH,), generator=g)
        else:  # autoencoder: the target is the input
            x = torch.randn(BATCH, 3, 32, 32, generator=g)
            y = x.clone()
        out.append((x.to(device), y.to(device)))
    return out


ARCHITECTURES = [
    ("MLP", MLP, nn.CrossEntropyLoss(), False),
    ("LSTM", LSTMClassifier, nn.CrossEntropyLoss(), False),
    ("Transformer", TransformerClassifier, nn.CrossEntropyLoss(), False),
    ("TinyViT", TinyViT, nn.CrossEntropyLoss(), True),
    ("ConvAutoencoder", ConvAutoencoder, nn.MSELoss(), True),
]


def main() -> int:
    caps = probe()
    print("=" * 78)
    print(f"  {caps.summary()}")
    print("=" * 78)
    device = torch.device("cuda" if caps.is_cuda else "cpu")
    failures: list[str] = []

    for name, factory, loss_fn, expect_channels_last in ARCHITECTURES:
        print(f"\n{'=' * 78}\n{name}\n{'=' * 78}")
        torch.manual_seed(0)
        if caps.is_cuda:
            torch.cuda.manual_seed_all(0)

        model = factory().to(device)
        opt = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
        batches = batches_for(name, device)

        # applicability: this is the branch only a non-conv model reaches
        support = layout.inspect_model(model)
        ok = support.applicable == expect_channels_last
        print(f"  channels_last applicable: {support.applicable} "
              f"(expected {expect_channels_last}) "
              f"{'OK' if ok else 'MISMATCH'}")
        print(f"    reason: {support.reason}")
        if not ok:
            failures.append(f"{name}: channels_last applicability wrong")

        # pre-train so gradients are structured rather than cancellation noise
        pre = cfg.make_step(model, opt, loss_fn, device, TrainingConfig())
        with torch.no_grad():
            start = loss_fn(model(batches[0][0]), batches[0][1]).item()
        for i in range(PRETRAIN):
            pre(batches[i % len(batches)])
        with torch.no_grad():
            end = loss_fn(model(batches[0][0]), batches[0][1]).item()
        print(f"  pre-train: loss {start:.4f} -> {end:.4f}")

        initial = {k: v.detach().clone() for k, v in model.state_dict().items()}
        was_cl = any(
            p.is_contiguous(memory_format=torch.channels_last)
            for p in model.parameters() if p.dim() == 4
        )

        with preserved(model, opt):
            base = probe_blocks(
                cfg.indexed(
                    cfg.make_step(model, opt, loss_fn, device, TrainingConfig()),
                    batches,
                ),
                label="fp32", device_type=device.type,
            )
        if base.error:
            print(f"  baseline FAILED: {base.error}")
            failures.append(f"{name}: baseline failed")
            continue
        bs = summarize(base.timings_s, label="fp32")
        print(f"  baseline: {bs.median_s * 1000:.2f} ms/step")

        for config in cfg.enumerate_configs(
            caps, model, include_cudnn_benchmark=False
        ):
            with preserved(model, opt):
                cfg.apply_globals(config)
                if config.channels_last:
                    layout.apply_to_model(model)
                eq = check_equivalence(
                    model, opt, batches[:EQUIV_BATCHES],
                    reference_step=cfg.make_step(
                        model, opt, loss_fn, device, TrainingConfig(),
                        backward_only=True,
                    ),
                    candidate_step=cfg.make_step(
                        model, opt, loss_fn, device, config,
                        backward_only=True, manual_scale=config.equiv_scale,
                    ),
                    grad_scale=config.equiv_scale,
                    deviation_floor=config.deviation_floor,
                )
                res = probe_blocks(
                    cfg.indexed(
                        cfg.make_step(
                            model, opt, loss_fn, device, config,
                            scaler=config.make_scaler(device.type),
                        ),
                        batches,
                    ),
                    label=config.name, device_type=device.type,
                )

            if res.error or not res.timings_s:
                print(f"    [FAIL] {config.name}: {res.error}")
                failures.append(f"{name}/{config.name}: {res.error}")
                continue

            steady = compare(base.timings_s, res.timings_s,
                             baseline_label="fp32", candidate_label=config.name)
            d = should_accept(
                steady, compare_wall_clock(base.timings_s, res.timings_s),
                eq, Risk.BALANCED, planned_steps=5000,
            )
            detail = (
                "NON-FINITE" if eq.produced_non_finite
                else f"dev {eq.direction_deviation:.2e}, norm {eq.norm_ratio:.4f}"
            )
            print(f"    [{'KEEP' if d.accept else 'SKIP'}] {config.name:<44}"
                  f"{steady.speedup:6.3f}x  {detail}")

        final = model.state_dict()
        drifted = [k for k, v in initial.items()
                   if not torch.equal(final[k].detach(), v)]
        now_cl = any(
            p.is_contiguous(memory_format=torch.channels_last)
            for p in model.parameters() if p.dim() == 4
        )
        if drifted:
            print(f"  STATE LEAK: {len(drifted)} tensors changed")
            failures.append(f"{name}: weights changed")
        elif now_cl != was_cl:
            print(f"  STATE LEAK: memory format not restored")
            failures.append(f"{name}: layout leaked")
        else:
            print(f"  state restored ({len(initial)} tensors, layout intact)")

    print("\n" + "=" * 78)
    if failures:
        print(f"{len(failures)} problem(s):")
        for f in failures:
            print(f"  - {f}")
        return 1
    print(f"All {len(ARCHITECTURES)} architectures handled correctly")
    print("=" * 78)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
