# NovaTensor

**Automatic, verified training-configuration discovery for PyTorch.**

NovaTensor does not invent new ways to make PyTorch fast. Every optimization it
applies already ships with PyTorch: automatic mixed precision, `channels_last`
memory format, cuDNN autotuning, and DataLoader worker and prefetch tuning. It
also reports whether `torch.compile` can build on your machine, but it does not
apply or tune it.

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

## Install

```bash
pip install novatensor            # numpy only; use the PyTorch you already have
pip install "novatensor[torch]"   # also pulls in PyTorch (see pytorch.org for CUDA builds)
```

Then wrap your existing loop; NovaTensor never takes it over:

```python
import novatensor as nt

result = nt.tune(model, optimizer, loss_fn, loader)   # measures, then decides
loader = result.loader                                # tuned (or your original)
result.prepare(model)
# in your loop: x = result.input(x); with result.autocast(): ...;
#               result.backward(loss); result.step(optimizer)
print(result.report())
```

`examples/quickstart.py` shows the before and after side by side. Nothing is
changed unless it measured faster *and* kept your gradients within tolerance, and
your model, optimizer state and RNG are restored after every trial.

Releases before 0.1.1 predate the reference-gradient fix (a candidate that changed
only `channels_last` or `cudnn.benchmark` used to be compared with itself) and the
real-GPU validation described below. Use 0.1.1 or later.
0.1.2 additionally fixes `nt.tune()` dropping batches when given a generator, counting
loader workers twice when estimating fetch time, and giving an unclear error for batches
that are not `(inputs, targets)` pairs. Use 0.1.2 or later.

## Honest expectations

The speedup you get is a measure of how untuned your loop was, not of how fast
NovaTensor is:

| Your current loop | Extra gain NovaTensor found (RTX 3050, synthetic benchmark) |
| --- | --- |
| PyTorch defaults: `num_workers=0`, fp32 | **~2x** end to end |
| Loader tuned, fp32 | ~1.9x |
| AMP already on, default loader | ~1.15x |
| AMP + `channels_last` + tuned loader | ~1.0x (nothing left to find) |

How that gain splits between the loader and compute depends on how expensive
your data pipeline is, so treat the split as a property of the benchmark rather
than of NovaTensor. In the "full stack" measurement below the loader was worth
1.15x and mixed precision plus `channels_last` 1.94x. In a later run (2 December
2026, the 0.1.0 source tree) on a heavier synthetic pipeline -- 62 ms to fetch
one batch in-process -- the loader was worth 1.72x and compute 1.91x, 3.29x in
all. See the note on synchronisation below for why an earlier version of this
table over-stated the loader's share. Neither split is a promise about your loop. The last row is the honest floor: if
you already know what `persistent_workers` and `channels_last` do, there is
nothing here for you but the diagnostic.

If you already know what `channels_last` and `prefetch_factor` do, NovaTensor is
a diagnostic tool for you, not a speedup. It will tell you so rather than
inventing a number.

NovaTensor does **not** contain custom CUDA kernels and does not intend to.
cuBLAS, cuDNN and Inductor represent an enormous amount of tuning for exactly
the operations your models use; beating them is not a realistic goal, and
pretending otherwise would be the fastest way to waste a year.

## About the figures below

Every speed, memory and convergence figure in this README is a measurement made
by the author on the one machine named beside it. None were re-measured when the
equivalence check was reworked (see "What measuring correctly turned out to
require", items 9 and 10), and this repository's test suite cannot reproduce them:
it runs without a GPU. The timing figures do not depend on that rework. The
**numerical-equivalence** figures do: any deviation recorded before it for a
`channels_last` or `cudnn.benchmark` candidate compared that candidate with itself
rather than with the original. Re-run `scripts/trial_all.py`,
`scripts/trial_architectures.py` and `scripts/trial_full_stack.py` on your own
hardware to get figures you can rely on; they now use the same reference-capture
code as `nt.tune()`.

## Limitations

* **Batches must be `(inputs, targets)` pairs.** `nt.tune()` measures
  `loss_fn(model(x), y)`, so dict batches (the Hugging Face convention), bare
  tensors and longer tuples are rejected with an error. Wrap your loader so it
  yields a pair.
* **`torch.compile` is reported, not applied.** NovaTensor tunes mixed
  precision, `channels_last`, `cudnn.benchmark` and DataLoader settings only.
* **Loader tuning needs a real `DataLoader`.** For any other iterable (a list or
  a generator) only the compute settings are tuned. Generators are supported:
  the batches read for measuring are replayed through `result.loader`.
* **The published figures come from synthetic benchmarks** on one RTX 3050 laptop
  GPU. Run `scripts/trial_full_stack.py` or `nt.tune()` on your own workload to
  get numbers that mean something for you.

## Measured results: the full stack

**RTX 3050 Laptop GPU** (4 GB, sm_86, Windows, torch 2.4.1+cu124), small conv
net, batch 128 at 32x32, synthetic dataset with realistic per-sample CPU cost,
measured through a real DataLoader. Timing is block-based: synchronisation only
at block boundaries, never per step (see below for why that matters).

| stage | ms/step | gain |
| --- | --- | --- |
| PyTorch defaults (`num_workers=0`, fp32) | 39.57 | -- |
| + `workers=2, pin_memory, persistent_workers` | 34.36 | 1.15x |
| + bf16 autocast + channels_last | 17.7 | 1.94x on top |
| **predicted total** | | **2.23x** |
| **measured end to end**, two full epochs | | **1.95x** |

The 13% gap between prediction and end-to-end comes from worker startup paid
once across two epochs, iterators re-created at the epoch boundary, and the
residual cost of block synchronisation that a real loop does not pay.

### Synchronising every step measures the wrong thing

This was the most expensive mistake in the project, and it invalidated every
speed figure taken before it was found.

Timing a step as `synchronize(); t0; step(); synchronize(); t1` measures per-step
**latency**. Training throughput is a different quantity, and the gap between
them is large for two reasons:

* `torch.cuda.synchronize()` spin-waits, occupying a CPU core. When data loading
  is CPU-bound -- decoding, augmentation -- the instrument competes with the
  workload for cores. A 28.66 ms fetch measured 53.81 ms under per-step timing.
* More importantly, CUDA execution is **asynchronous**. Without a sync, the CPU
  fetches batch n+1 while the GPU is still executing batch n, so PyTorch
  pipelines data loading against compute for free. Synchronising every step
  forbids that.

The consequence was a baseline measured at 87.28 ms/step where the real loop ran
at 38.5 ms/step, and a reported speedup of 4.86x against a true 2.08x. Because
the distortion is worse when loading happens in-process, it fell mainly on the
untuned baseline and inflated the ratio.

It also produced a wrong conclusion that survived for some time: that DataLoader
configuration was worth more than the entire compute effort. Under correct
timing, `num_workers=0` already achieves **78% overlap** through the CUDA queue
alone, so worker tuning is worth 1.15x rather than 1.82x, and mixed precision
plus `channels_last` is the dominant win at 1.94x.

Notably, this is the one bug the project's own discipline did not catch. Every
other error was found by a printed diagnostic contradicting itself; this one was
internally consistent -- data 53.81 + compute 33.16 was very close to the
measured step of 87.28, because all three figures were perturbed by the same
mechanism. Only comparing the prediction against an independent end-to-end
training run exposed it. Self-consistency checks catch errors in a measurement;
only an independent measurement catches an error in the instrument.

## Measured results: compute in isolation

**RTX 3050 Laptop GPU** (4 GB, sm_86, Windows, torch 2.4.1+cu124), small conv
net, batch 128 at 32x32, 30 timed steps after warmup. Baseline fp32: 33.4-34.3
ms/step, measurement noise 0.2-0.4%.

| configuration | ms/step | speedup | peak VRAM |
| --- | --- | --- | --- |
| fp32 baseline | 34.31 | -- | 0.32 GB |
| channels_last alone | 128.10 | **0.268x** | 0.32 GB |
| bf16 autocast | 20.79 | 1.650x | 0.20 GB (-37%) |
| **bf16 autocast + channels_last** | **17.61** | **1.948x** | 0.20 GB (-37%) |
| fp16 autocast + loss scaling | 20.15 | 1.702x | 0.20 GB (-37%) |
| fp16 + channels_last | 105.54 | 0.325x | 0.20 GB (-37%) |
| cudnn.benchmark alone | 34.01 | 0.979-1.009x | 0.32 GB |

End-to-end through a real DataLoader, two epochs, `nt.tune()` choosing
automatically: **1.94x wall clock against a 1.93x prediction** -- a 0.00x
prediction error.

### Optimizations do not compose arithmetically

This is the result that shaped the package's design. Measured alone,
`channels_last` is a severe regression at 0.268x. Combined with bf16 it is the
best configuration available at 1.948x. The product of the two separately
measured speedups predicts **0.42x** -- wrong by a factor of 4.5, and it would
have discarded the winner.

The cause is that `channels_last` is not an independent speedup but a
precondition. NHWC layout exists to feed tensor-core kernels; without reduced
precision there are no tensor-core kernels to feed, so cuDNN takes a poor NHWC
fp32 path and the layout conversion is paid for nothing.

Interactions like this cannot be inferred from component measurements, which is
why NovaTensor enumerates the combination lattice and measures each point rather
than composing results.

### Two findings we could not explain

**fp16 + channels_last is 6x slower than bf16 + channels_last** (105.5 ms vs
17.6 ms) with identical memory layout. The hypothesis was cuDNN algorithm
selection, since `cudnn.benchmark` is off by default and uses a heuristic. That
was tested and **rejected**: enabling autotuning changed nothing (105.5 ms ->
107.0 ms). The cause remains unknown. It does not affect correctness -- the
measurement rejects the configuration -- but it is unexplained.

**`cudnn.benchmark` is slightly harmful here**, measuring 0.979-1.009x alone and
consistently ~0.7% worse in every combination, with non-overlapping confidence
intervals. With fixed input shapes cuDNN's heuristic already chooses well, and
autotuning only adds overhead.

### Batch size

Measured in samples per second, since a larger batch takes longer per step and
may still finish an epoch sooner. 16,384-sample dataset, two workers.

| batch | fp32 samples/s | bf16 + channels_last samples/s | peak VRAM (bf16) |
| --- | --- | --- | --- |
| 32 | 3337 | 5142 | 0.07 GB |
| 64 | 3575 | 6625 | 0.11 GB |
| **128** | **3754** | **7245** | 0.19 GB |
| 256 | 3791 | 7564 | 0.34 GB |
| 512 | 3815 | 7555 | 0.64 GB |
| 1024 | 3830 | 7550 | 1.24 GB |

Throughput saturates: above 128 the gain is 2-4%, below the 5% threshold for
recommending a change, and batch size is the one knob here that alters training
dynamics. So nothing is recommended, and nothing is applied.

The search runs at both precisions because VRAM headroom depends on which is
used -- half precision roughly halves the footprint, so a search at fp32 would
recommend a batch size below what the card can actually hold during training.

This table also serves as an independent check on the compute result: at batch
128, bf16 + channels_last is 7245/3754 = **1.93x** faster in samples per second,
against the 1.94x measured earlier by block-timed step comparison. Two
measurements sharing no code agreeing to 1% is evidence of a kind no internal
consistency check can provide -- which is the lesson the synchronisation bug
taught the hard way.

### Batch size is reported, never applied

Mixed precision and memory layout compute the same function with different
arithmetic; training dynamics are untouched. Batch size is not like that.
Changing it changes the number of optimizer updates per epoch and the gradient
noise scale, so the model you end up with is different, and the learning rate
usually needs rescaling. A throughput measurement is silent on whether that
model is as good. The project rule "do not silently change training objectives"
draws the line exactly here, and batch size is the only knob in the package that
crosses it.

### Architecture compatibility

Five architectures beyond the conv net, on the same RTX 3050. Pass means the
package behaved correctly -- applicability detected right, equivalence measured
without infinities, a decision reached, all state restored. It does not mean the
optimizations helped.

| architecture | baseline | channels_last offered | best candidate |
| --- | --- | --- | --- |
| MLP | 2.11 ms | no (correct) | all rejected, 0.57-0.62x |
| LSTM | 3.74 ms | no (correct) | all rejected, 0.44-0.65x |
| Transformer encoder | 10.08 ms | no (correct) | all rejected, 0.75-0.84x |
| ViT (conv patch embed) | 14.27 ms | yes (correct) | all rejected, 0.72-0.97x |
| Conv autoencoder | 4.67 ms | yes (correct) | all rejected, 0.52-0.88x |

**Mixed precision has a minimum problem size.** Every one of these was slower
under autocast. At 2-14 ms per step these models are kernel-launch bound rather
than compute bound: the GPU waits on Python to queue work rather than on
arithmetic, and autocast adds a cast before and after each operation. The
conv net that gained 1.94x ran at 33 ms per step, comfortably above that
threshold.

This is the clearest argument for measuring rather than recommending. A static
rule like "enable AMP on Ampere hardware" is wrong for every model in this
table, and NovaTensor rejects it on all five without being told to.

`channels_last` on `ConvTranspose2d` is worth noting specifically: transposed
convolutions store weights as `(in, out, H, W)`, the reverse of `Conv2d`, and
the layout change was expected to be a risk. An earlier figure for it (1.79e-07)
came from a run that compared the `channels_last` model with itself (see items 9
and 10 below) and is withdrawn. After the reference was fixed,
`scripts/trial_architectures.py` was re-run on an RTX 3050 Laptop GPU (PyTorch
2.4.1+cu124, cuDNN 9.1, Windows 10), and the `ConvAutoencoder` (two `Conv2d`, two
`ConvTranspose2d`) measured a direction deviation of 2.98e-07 with a norm ratio of
1.0000 against the untouched original, with `channels_last` accepted at 1.494x
(one run on a laptop GPU, so the speedup is indicative only). That is one small
model on one GPU, not a general guarantee.

Also detected on this machine: PyTorch's Windows build ships without flash
attention, so transformer attention falls back to the math implementation. That
is part of why the transformer baseline is slow and why autocast does not
recover it.

### Convergence

5 seeds x 300 steps per configuration, 25% label noise to give the loss a
non-trivial floor. Judged against the standard error of the mean, not the range.

| configuration | effect on final loss | in standard errors | rate to target |
| --- | --- | --- | --- |
| bf16 + channels_last | -0.0317 | -0.42 | 1.03x |
| fp16 | +0.0365 | +0.46 | 1.04x |
| fp16 + channels_last | +0.0452 | +0.62 | 1.05x |
| bf16 | -0.0658 | -1.02 | 1.00x |

All four are indistinguishable from fp32 at a sensitivity of roughly 0.13-0.16
in final loss. That is a weaker claim than "no effect", and the two should not
be conflated: effects smaller than that would not have been detected.

Note that these estimates are unstable at this seed count. An earlier 7-seed run
put fp16 at +1.62 standard errors and bf16 at -0.24; here they are +0.46 and
-1.02. The ordering reversed, so neither reading distinguishes these
configurations on convergence. bf16 + channels_last is the default because it is
the fastest, not because it converges better.

These are measurements from one model at one batch size on one GPU. They are not
a general claim -- the point of the package is that the same measurement is
repeated wherever it runs.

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
  state snapshot/restore (weights, optimizer, RNG, memory format and global
  cuDNN flags), gradient-equivalence checking, and the optimization lattice.
- `novatensor.tune` — the `nt.tune()` entry point, which measures every
  configuration and returns the winner applied to the user's own loop.
- `novatensor.measure.bottleneck` — attribution of step time between the data
  pipeline and compute, with worker-throughput awareness and explicit refusal
  when the inputs cannot describe one configuration.
- `novatensor.adapters.dataflow` — DataLoader configuration search, with
  Windows spawn semantics accounted for.
- `scripts/` — `trial_full_stack.py` (pipeline then compute, end to end),
  `trial_all.py` (the compute lattice), `trial_dataflow.py` (pipeline alone),
  `trial_convergence.py` (multi-seed convergence), `trial_amp.py`.
- `examples/quickstart.py` — the five-line integration, end to end.

- `novatensor.measure.throughput` and `novatensor.adapters.batchsize` —
  samples-per-second comparison across batch sizes, with out-of-memory treated
  as data rather than failure.

Deliberately not built: native CUDA kernels. cuBLAS, cuDNN and Inductor
represent an enormous amount of tuning for exactly the operations these models
use, and a solo implementation beating them is not a realistic goal. The
project's own rule was to write none until profiling demonstrated a need; that
gate never opened, and on this evidence it should not.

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

The convergence comparison repeated the pattern twice more:

5. **Comparing against the run-to-run range** made the test *less* sensitive as
   seeds were added, because a range can only grow with sample size. Going from
   3 to 7 seeds moved the reported sensitivity from 0.3219 to 0.3653, making the
   advice "add seeds to tighten this" exactly backwards. Replaced with the
   standard error of the mean, which falls as 1/sqrt(n). The curve-divergence
   statistic had the same defect as a maximum over seeds, and is now a median.
6. **A task that everything converges on proves nothing.** The first convergence
   run had every configuration reach loss 0.0004 by memorising its data, and
   returned SAFE -- as it would have for a broken optimization. Label noise now
   gives the loss a non-trivial floor, and the comparison refuses to issue a
   verdict when the baseline converges below 1e-3.

And two in how the original was captured and judged:

9. **The reference was not the original.** Each candidate's gradients were
   compared with a reference rebuilt after that candidate's process-wide settings
   (`cudnn.benchmark`) and memory layout (`channels_last`) had already been
   applied, so a candidate that changed only those was compared with itself and
   read as bit-identical. The reference is now captured once, from the untouched
   original, and every candidate is compared with it, whatever order they run in.
10. **A check that did not run looked like a pass.** With no verified batches,
    or a reference that was empty, NaN, or so large its norm overflowed, the
    deviation fields kept their defaults of zero deviation and a norm ratio of one,
    which read as a perfect match. Zero verified batches is now rejected at every
    risk level, including aggressive.

The common thread: **every one of these was a flaw in the measurement, not in
the optimization.** Mixed precision worked correctly from the first run and
reported ~1.62x every time. What took six iterations was building something
trustworthy enough to say so.

Two more surfaced in the pipeline work:

7. **Overlap efficiency divided by a near-zero span.** With data at 0.2 ms
   against 33.4 ms of compute there is almost nothing available to hide, so the
   ratio reported 0% overlap -- arithmetic rather than information. The fourth
   vanishing-denominator bug in this project, and the point at which it became a
   design rule: every ratio of measured quantities needs an explicit guard for
   when its denominator stops being meaningful, and the guard should suppress
   the number rather than print a misleading one.
8. **Advice branched on the wrong variable.** Which half is larger says nothing
   about whether they overlap. A step measured at 62.32 ms against 29.73 ms of
   data and 33.48 ms of compute -- perfectly serialised -- was described as
   "compute dominates and the loader is keeping up", dismissing a 1.86x
   available win. The advice now branches on overlap first.

And one from pairing measurements taken under different configurations: an fp32
compute figure was reported against a bf16 step time, claiming a step contained
more compute than it took and yielding a pipeline headroom of 0.54x. The
analysis now refuses to compute headroom when `combined < max(data, compute)`,
since that is physically impossible and therefore a measurement error.

A related class of bug, found while adding `channels_last`: state that no
value-based check can see. `model.to(memory_format=...)` changes tensor strides,
and `load_state_dict` preserves the destination's layout, so restoring a state
dict does not undo a layout change. `torch.backends.cudnn.benchmark` is
process-global and leaks into the user's own training after tuning returns. Both
are snapshotted explicitly and restored after every trial, including trials that
raise. Tuning only ever turns `cudnn.benchmark` on, for the one candidate being
measured: a user who already has it on keeps it, both while tuning (so candidates
are judged against their real setting) and after `TuneResult.prepare()`.

## Design: why the core has no torch dependency

The modules that decide whether to alter someone's training run import only
`numpy`. That is deliberate. It means the correctness of every speedup claim and
every accept/reject decision is unit-testable on a laptop, in CI, with no GPU
and no PyTorch installed. PyTorch appears only in thin adapter layers that
collect timings and apply settings.

## Intelligent Memory Optimization (opt-in)

NovaTensor can also profile GPU memory usage, attribute memory across parameters, buffers, gradients, optimizer state (measured) and activations/temporary intermediates (estimated), diagnose memory pressure or allocator fragmentation, and evaluate memory-saving configurations (`bf16`/`fp16` AMP, activation checkpointing, `channels_last`, and bounded batch-size search):

```python
import novatensor as nt

# Standalone profiling (read-only; preserves weights, optimizer state, and RNG):
profile = nt.profile_memory(model, optimizer, loss_fn, loader)

# Opt-in memory-aware tuning (existing nt.tune(...) behavior is unchanged by default):
result = nt.tune_memory(model, optimizer, loss_fn, loader, goal=nt.MemoryGoal.BALANCED)
result.prepare(model)
print(result.report())
```

Memory-reduction percentages depend on the model, optimizer, batch size, hardware, and precision support; NovaTensor never accepts a candidate solely because memory decreased if numerical equivalence or VRAM safety margins fail, and never mutates `PYTORCH_CUDA_ALLOC_CONF` in-process.

## Intelligent Compilation Engine (`nt.tune_compile`)

NovaTensor v0.2.0 adds controlled `torch.compile` evaluation through `nt.tune_compile(...)`:

```python
import novatensor as nt

result = nt.tune_compile(
    model,
    optimizer,
    loss_fn,
    loader,
    backend="inductor",
    planned_steps=2000,
)
print(result.report())

# Returns a compiled model only when verdict is USE_COMPILED; returns model unchanged otherwise
model = result.prepare(model)
```

`nt.tune_compile(...)` probes compiler/backend support (`inductor`, `aot_eager`, `cudagraphs`, `eager`), measures eager baseline throughput and peak VRAM, separates compilation warm-up overhead from steady-state step time, checks gradient equivalence, estimates payback steps (`compile_overhead / (eager_step - compiled_step)`), captures `torch._dynamo.explain` graph-break diagnostics when available (labelled partial detection only), and recommends `USE_COMPILED`, `KEEP_EAGER`, `INSUFFICIENT_EVIDENCE`, or `COMPILATION_UNAVAILABLE`. On Windows without MSVC (`cl.exe`) or Triton, `inductor` cleanly reports `COMPILATION_UNAVAILABLE`.

## Verified on

| platform | Python | torch | numpy |
| --- | --- | --- | --- |
| Windows, RTX 3050 | 3.8 | 2.4.1+cu124 | -- |
| Windows, CPU only | 3.12 | 2.13.0+cpu | 2.5.2 |
| Linux | 3.10 | -- | 2.2.6 |
| Linux | 3.13 | -- | 2.5.3 |

The two torch versions are nine minor releases apart, and the CPU-only path is
tested separately because it is the first thing a user without a GPU hits.

## Development

```bash
pip install -e ".[dev]"
pytest              # a few seconds; no GPU needed
```

The test suite needs neither a GPU nor PyTorch: the tests that exercise real
tensors skip themselves when PyTorch is not installed, and none of them need CUDA.
Behaviour that depends on a GPU (cuDNN, tensor-core kernels, autocast on CUDA) is
checked only by the hardware trials in `scripts/`. That is the payoff of keeping
the decision core free of torch: the logic that decides whether to alter
someone's training run is testable on a free CI runner, and only the thin
adapter layers need hardware.

The hardware trials live in `scripts/` and are not part of CI -- see
CONTRIBUTING.md for what each one measures.

## Licence

Apache-2.0
