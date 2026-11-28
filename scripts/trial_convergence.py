"""Does the accepted optimization still converge like fp32?

    python scripts/trial_convergence.py

Gradient equivalence over six batches is a necessary condition, not a sufficient
one: rounding can accumulate in optimizer state, and a loss scale can
repeatedly skip updates, in ways that only appear over hundreds of steps.

The comparison is against the baseline's own seed-to-seed spread. Two fp32 runs
with different seeds do not end at the same loss either, so the question worth
asking is whether changing precision moved the result further than changing the
seed does.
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
from novatensor.capabilities import probe
from novatensor.measure import compare_convergence

# More seeds shrink the minimum detectable effect, which is the only way to
# strengthen the claim. Pass a count on the command line: `... 7`.
SEEDS = tuple(range(int(sys.argv[1]) if len(sys.argv) > 1 else 3))
STEPS = 300
BATCH = 128
IMG = 32
N_BATCHES = 40
RECORD_EVERY = 10
#: Fraction of labels replaced with noise, to give the task a loss floor well
#: above zero. Without it the model memorises its data, every configuration
#: reaches loss ~0.0004, and the endpoint comparison passes for anything --
#: including an optimization that is genuinely broken.
LABEL_NOISE = 0.25
#: Loss used for the rate comparison: how many recorded points to first reach it.
TARGET_LOSS = 1.0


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


def make_batches(device, seed: int) -> list:
    """Data is identical across seeds; only model init and shuffling differ.

    Keeping the data fixed isolates the thing being measured. If each seed also
    got different data, the observed spread would mix initialisation variance
    with data variance -- and since that spread is the yardstick everything is
    judged against, a contaminated yardstick makes the comparison meaningless.

    A quarter of the labels are replaced with noise. That is the important part:
    it puts an irreducible floor under the loss, so the final loss actually
    discriminates between configurations instead of every run reaching zero.
    """
    g = torch.Generator().manual_seed(1234)
    teacher = torch.randn(10, 3 * 4 * 4, generator=g)
    out = []
    for _ in range(N_BATCHES):
        x = torch.randn(BATCH, 3, IMG, IMG, generator=g)
        feat = torch.nn.functional.adaptive_avg_pool2d(x, 4).flatten(1)
        y = (feat @ teacher.T).argmax(dim=1)
        noisy = torch.rand(BATCH, generator=g) < LABEL_NOISE
        y[noisy] = torch.randint(0, 10, (int(noisy.sum()),), generator=g)
        out.append((x.to(device), y.to(device)))
    return out


def run(device, seed: int, config: TrainingConfig, batches) -> tuple[list[float], float]:
    """Train one configuration from one seed; return its loss curve and final.

    A fresh model is built per run, so there is nothing to restore afterwards --
    but the global cuDNN flag is process-wide, so it is set and cleared here
    rather than left behind for the next configuration to inherit.
    """
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    previous_benchmark = bool(torch.backends.cudnn.benchmark)
    try:
        cfg.apply_globals(config)
        model = SmallCNN().to(device)
        if config.channels_last:
            layout.apply_to_model(model)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9)
        loss_fn = nn.CrossEntropyLoss()
        scaler = config.make_scaler(device.type)
        step = cfg.make_step(
            model, optimizer, loss_fn, device, config, scaler=scaler
        )

        curve: list[float] = []
        for i in range(STEPS):
            loss = step(batches[i % len(batches)])
            if i % RECORD_EVERY == 0 or i == STEPS - 1:
                curve.append(float(loss.item()))
        return curve, curve[-1]
    finally:
        torch.backends.cudnn.benchmark = previous_benchmark


def main() -> int:
    caps = probe()
    print("=" * 72)
    print("CONVERGENCE CHECK")
    print("=" * 72)
    print(f"  {caps.summary()}")
    if not caps.is_cuda:
        print("  CPU only; mixed precision is not applicable here.")
        return 0

    device = torch.device("cuda")
    batches = make_batches(device, 0)

    # Only verify what would actually be recommended. The lattice has eleven
    # points but most are rejected on speed, and spending seven training runs
    # each on configurations nobody will use buys nothing. Equally, the
    # combination that wins must be verified -- checking its components
    # separately is not the same claim, which is the gap this closes.
    probe_model = SmallCNN().to(device)
    candidates = [
        c for c in cfg.enumerate_configs(caps, probe_model)
        if c.amp is not None and not c.cudnn_benchmark
    ]
    del probe_model
    print(f"  {len(SEEDS)} seeds x {STEPS} steps per configuration, "
          f"{LABEL_NOISE:.0%} label noise")
    print(f"  verifying {len(candidates)} configuration(s): "
          f"{', '.join(c.name for c in candidates)}\n")

    print("  fp32 baseline")
    base_curves, base_finals = [], []
    for seed in SEEDS:
        curve, final = run(device, seed, TrainingConfig(), batches)
        base_curves.append(curve)
        base_finals.append(final)
        print(f"    seed {seed}: {curve[0]:.4f} -> {final:.4f}")
    import numpy as np
    spread = max(base_finals) - min(base_finals)
    sem = float(np.std(base_finals, ddof=1) / np.sqrt(len(base_finals)))
    print(f"    run-to-run spread: {spread:.4f} (descriptive)")
    print(f"    standard error of the mean: {sem:.4f} (the decision threshold)")
    if min(base_finals) < 1e-3:
        print("    warning: baseline converged to near-zero loss; the endpoint")
        print("    comparison cannot discriminate and only the rate will count")

    failures = 0
    for cand in candidates:
        print(f"\n  {cand.name}")
        curves, finals = [], []
        for seed in SEEDS:
            curve, final = run(device, seed, cand, batches)
            curves.append(curve)
            finals.append(final)
            print(f"    seed {seed}: {curve[0]:.4f} -> {final:.4f}")

        result = compare_convergence(
            base_finals, finals,
            baseline_curves=base_curves, candidate_curves=curves,
            target_loss=TARGET_LOSS,
        )
        print(f"    {result.describe()}")
        print(f"    max divergence along the curve: "
              f"{result.max_curve_divergence * 100:.1f}%"
              f"  (measured only above 5% of starting loss)")
        print(f"    sensitivity: {result.sensitivity_note}")
        print(f"    => {'SAFE' if result.is_safe else 'NOT SAFE'}")
        if not result.is_safe:
            failures += 1

    print("\n" + "=" * 72)
    if failures:
        print(f"{failures} configuration(s) did not preserve convergence")
        return 1
    print("All accepted configurations converge indistinguishably from fp32,")
    print("at the sensitivity reported above -- which is a weaker claim than")
    print("'no effect', and the distinction matters.")
    print("=" * 72)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
