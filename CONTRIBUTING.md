# Contributing to NovaTensor

## The one rule that matters

**No performance claim without a measurement that could have refused it.**

This is not a style preference. During development, ten bugs were found in the
measurement machinery and zero in the optimizations themselves. Mixed precision
worked correctly the first time it ran and reported the same figure every time
since; what took the entire effort was building something trustworthy enough to
say so. At one point a broken instrument reported 4.86x where the true figure
was 2.08x, and it was internally consistent enough that every self-check agreed
with it.

So, concretely:

- A speedup is reported only when a bootstrap confidence interval on the ratio
  excludes 1.0. If it straddles 1.0, the result is *no measurable difference*.
- "Could not tell" is a distinct outcome from "no better option" and from
  "verified unsafe". Any three-valued result that collapses to two is a bug.
- Print the inputs next to the verdict, even when they look redundant. Eight of
  those ten bugs were caught by a diagnostic contradicting the conclusion
  printed beside it.
- Ratios of measured quantities need an explicit guard for when the denominator
  stops being meaningful. Four separate bugs in this project were a vanishing
  denominator.

## Running the tests

```bash
pip install -e ".[dev]"
pytest
```

No GPU and no PyTorch required: a few seconds. Tests that need real tensors
skip themselves when PyTorch is absent. The decision
core imports only numpy, which is what makes that possible. Keep it that way --
if a change makes `novatensor.measure` or `novatensor.policy` import torch, the
correctness of every accept/reject decision becomes untestable in CI.

## Running the hardware trials

These need a GPU and PyTorch, and are not part of CI:

```bash
python scripts/trial_full_stack.py      # pipeline then compute, end to end
python scripts/trial_all.py             # the compute lattice
python scripts/trial_convergence.py 5   # multi-seed convergence
python scripts/trial_architectures.py   # five non-conv architectures
python scripts/trial_batchsize.py       # samples/sec across batch sizes
python scripts/smoke_cpu.py             # the no-GPU path
```

`scripts/validate_hardware.py` runs the whole sequence (environment check, the
real-torch CPU tests, `tests/test_cuda_hardware.py`, the three main trial
scripts and the full suite) and writes a log per step plus `summary.md` under
`hw_validation/<timestamp>/`. That folder is local evidence, not source.

**TF32 and `channels_last`.** On Ampere and newer GPUs PyTorch runs cuDNN
convolutions in TF32 by default. The NHWC (`channels_last`) kernels then round
differently from the NCHW ones: on an RTX 3050 Laptop the fp32 `channels_last`
direction deviation measured about 2e-6 on a plain conv stack and 3e-5 with
max-pool, against about 1e-7 with `torch.backends.cudnn.allow_tf32 = False`.
A `channels_last` candidate is therefore judged against `TF32_REORDER_FLOOR`
(2**-11) when cuDNN would run TF32 (CUDA device, compute capability 8.0+,
`cudnn.allow_tf32`), and against `FP32_REORDER_FLOOR` otherwise; see
`TrainingConfig.floor_for`. This only moves the BALANCED and AGGRESSIVE limits,
which take the larger of an absolute value and a multiple of the floor.
CONSERVATIVE ignores floors, so it still rejects any numerical change.

## Adding an optimization

1. Add it to the lattice in `adapters/configs.py` rather than measuring it
   alone. Optimizations interact: measured separately, `channels_last` was
   0.268x and bf16 was 1.650x, but together 1.948x. The product of the two
   predicts 0.42x and would have discarded the best configuration available.
2. Declare what numerical deviation it can cause. Reduced precision gets its
   mantissa floor; a reordering gets float32 round-off; something that should
   change nothing gets zero.
3. Snapshot any state it touches that a value comparison cannot see. Memory
   format and global cuDNN flags both leak invisibly through `load_state_dict`.
4. Verify convergence over multiple seeds, judged against the standard error of
   the mean -- never the run-to-run range, which grows with sample size and
   makes the test *less* sensitive as evidence accumulates.

## Things deliberately not in scope

- **Native CUDA kernels.** cuBLAS, cuDNN and Inductor represent an enormous
  amount of tuning for exactly the operations these models use. The project
  rule was to write none until profiling demonstrated a need; that gate never
  opened and on this evidence should not.
- **Owning the training loop.** NovaTensor returns settings and the user keeps
  their loop. This is what lets it work inside anyone's code, including
  Lightning's, and it removes most of the compatibility burden -- forward and
  backward are never intercepted.
