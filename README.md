# NovaTensor

**Automatic, verified training-configuration discovery for PyTorch.**

NovaTensor does not invent new ways to make PyTorch fast. Every optimization it
applies already ships with PyTorch: automatic mixed precision, `channels_last`
memory format, cuDNN autotuning, `torch.compile`, and DataLoader worker and
prefetch tuning.

What NovaTensor adds is three things PyTorch does not:

1. **It finds the right combination for your hardware.** The best batch size and
   worker count on a 4 GB laptop GPU are not the ones from a blog post written
   on an A100.
2. **It proves each change helped on your machine.** Every optimization is
   measured against your real baseline with a bootstrap confidence interval. If
   the interval includes 1.0, the result is reported as *no measurable
   difference* rather than as a win.
3. **It refuses changes that alter your model's maths.** Gradients are compared
   before and after; anything beyond your chosen tolerance is rejected.

## Honest expectations

The speedup you get is a measure of how untuned your loop was, not of how fast
NovaTensor is:

| Your current loop | Realistic gain |
| --- | --- |
| `num_workers=0`, FP32, arbitrary batch size | **2–3x** |
| Some tuning, no AMP | 1.3–1.8x |
| Already using AMP + `torch.compile` + tuned loader | ~1.0x (nothing left to find) |

If you already know what `channels_last` and `prefetch_factor` do, NovaTensor is
a diagnostic tool for you, not a speedup. It will tell you so rather than
inventing a number.

NovaTensor does **not** contain custom CUDA kernels and does not intend to.
cuBLAS, cuDNN and Inductor represent an enormous amount of tuning for exactly
the operations your models use; beating them is not a realistic goal, and
pretending otherwise would be the fastest way to waste a year.

## Measured results

Mixed precision on an **RTX 3050 Laptop GPU** (4 GB, sm_86, Windows, torch
2.4.1+cu124), small conv net, batch 128 at 32x32, 30 timed steps after 5 warmup:

| configuration | ms/step | speedup (95% CI) | peak VRAM | gradient direction deviation |
| --- | --- | --- | --- | --- |
| fp32 baseline | 33.50 | -- | 0.32 GB | -- |
| bf16 autocast | 20.59 | 1.627x [1.623, 1.631] | 0.20 GB (-38%) | 6.21e-03 (1.6x its floor) |
| fp16 autocast + loss scaling | 20.08 | **1.668x** [1.656, 1.674] | 0.20 GB (-38%) | 7.83e-04 (0.8x its floor) |

Two findings worth recording:

**FP16 beat BF16 on both speed and numerical fidelity here.** BF16 has 8
mantissa bits against FP16's 10, buying FP32's exponent range by spending
precision. Once loss scaling removes FP16's underflow problem, FP16 is simply
the more accurate of the two. The common advice to prefer BF16 on Ampere comes
from large-scale training, where gradient magnitudes span a range no single loss
scale can cover; at this scale that pressure does not exist.

**torch.compile is unavailable on this machine** -- no MSVC `cl.exe` on PATH, so
Inductor cannot build kernels. This is detected up front rather than surfacing
as a crash several minutes into a run.

**Reproducibility.** Across four independent runs the bf16 speedup measured
1.620x, 1.629x, 1.627x and 1.632x -- a spread of 0.7% -- and the fp16 gradient
direction deviation reproduced to three significant figures (7.83e-04, 7.84e-04).
Run-to-run stability of that order is what makes the confidence intervals above
meaningful rather than decorative.

These are measurements from one model at one batch size on one GPU. They are not
a general claim, and NovaTensor's whole point is that the same measurement is
repeated on whatever machine it runs on.

## Status

Early development. What exists and is tested:

- `novatensor.measure` — robust timing statistics, bootstrap confidence
  intervals on the speedup ratio, separate steady-state and wall-clock metrics
  with breakeven analysis.
- `novatensor.policy` — the acceptance rules deciding whether an optimization is
  kept, including risk levels and numerical-equivalence gating.
- `novatensor.capabilities` — hardware and software probing, including whether
  `torch.compile` can actually build on this machine.
- `novatensor.adapters` — timing probes with correct CUDA synchronisation,
  state snapshot/restore, gradient-equivalence checking, and the AMP candidates.
- `scripts/trial_amp.py` — an end-to-end trial producing the table above.

Not yet built: batch-size search, DataLoader tuning, `channels_last`, and the
`nt.tune()` entry point that applies winning configurations to a user's own loop.

## What measuring correctly turned out to require

Three successive versions of the equivalence check produced three wrong answers,
each for a different reason, and all three are documented in the code and pinned
by tests:

1. **Maximum elementwise deviation at random initialisation** reported 0.415 for
   healthy bf16. Gradients at initialisation are sums of large opposing terms
   that nearly cancel, so absolute rounding differences become enormous relative
   ones. Replaced by cosine similarity of the global gradient vector.
2. **Comparing at convergence** reported 5e-3 for the same bf16 configuration,
   this time because training to loss 0.0008 drove gradients towards zero, where
   float32 rounding alone rotates them more than any optimization does. Fixed by
   stopping pre-training mid-descent and by refusing to issue a verdict when
   gradients fall below 1e-6 of the parameter scale.
3. **GradScaler's statefulness** raised on the second comparison batch, since
   `unscale_` may be called only once between `update()` calls and a
   backward-only check never steps. The exception was being reported as
   corrupted gradients. Replaced with a fixed, deterministic loss scale.

A fourth issue was a mis-calibrated threshold rather than a bug: a fixed
deviation limit cannot be fair to two formats of different precision, so
candidates are now judged against their own mantissa floor.

## Design: why the core has no torch dependency

The modules that decide whether to alter someone's training run import only
`numpy`. That is deliberate. It means the correctness of every speedup claim and
every accept/reject decision is unit-testable on a laptop, in CI, with no GPU
and no PyTorch installed. PyTorch appears only in thin adapter layers that
collect timings and apply settings.

## Development

```bash
pip install -e ".[dev]"
pytest            # 48 tests, no GPU required
```

## Licence

Apache-2.0
