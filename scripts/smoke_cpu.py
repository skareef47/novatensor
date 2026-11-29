"""Fast check that the no-GPU path works. Seconds, not minutes.

    python scripts/smoke_cpu.py

Every other trial in this project has run with CUDA available, so the CPU
branches have never been executed against real torch: `capabilities.probe()`
reporting no device, `candidates_for` returning nothing, and `tune()` degrading
to "nothing applies" rather than crashing. That is the first path a user without
a GPU hits, which makes it the worst one to leave untested.

Deliberately tiny -- a 3-layer MLP on 256 samples -- because the point is to
exercise the code paths, not to measure anything. Runs in seconds even on CPU.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

import novatensor as nt
from novatensor.adapters import configs as cfg
from novatensor.adapters import layout
from novatensor.capabilities import probe

FAILURES: list[str] = []


def check(label: str, condition: bool, detail: str = "") -> None:
    print(f"  [{'OK  ' if condition else 'FAIL'}] {label}"
          + (f"  -- {detail}" if detail else ""))
    if not condition:
        FAILURES.append(label)


def main() -> int:
    print("=" * 72)
    print("CPU PATH SMOKE TEST")
    print("=" * 72)

    caps = probe()
    print(f"  {caps.summary()}\n")
    on_cpu = not caps.is_cuda
    if not on_cpu:
        print("  note: CUDA is available here, so this exercises the GPU path")
        print("  instead. Run with CUDA_VISIBLE_DEVICES= to force CPU.\n")

    check("probe() returns a usable Capabilities", bool(caps.torch_version))
    check("summary() is non-empty", len(caps.summary()) > 20)
    if on_cpu:
        check("device_type is cpu", caps.device_type == "cpu")
        check("no half precision claimed without a device",
              not caps.supports_fp16 and not caps.supports_bf16)
        check("not flagged memory-constrained without VRAM",
              not caps.is_memory_constrained)

    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(32, 64), nn.ReLU(), nn.Linear(64, 10))
    opt = torch.optim.SGD(model.parameters(), lr=0.01)
    loss_fn = nn.CrossEntropyLoss()
    x = torch.randn(256, 32)
    y = torch.randint(0, 10, (256,))
    loader = DataLoader(TensorDataset(x, y), batch_size=32)

    print()
    support = layout.inspect_model(model)
    check("channels_last correctly skipped for a linear model",
          not support.applicable, support.reason[:44])

    configs = cfg.enumerate_configs(caps, model)
    if on_cpu:
        check("no compute candidates offered without a device",
              configs == [], f"{len(configs)} offered")

    print()
    before = [p.detach().clone() for p in model.parameters()]
    result = nt.tune(
        model, opt, loss_fn, loader,
        measure_steps=4, warmup_steps=2, n_batches=4,
        tune_loader=False, verbose=False,
    )
    check("tune() returns without raising", isinstance(result, nt.TuneResult))
    check("result.loader is always set", result.loader is not None)
    check("report() renders", len(result.report()) > 20)
    if on_cpu:
        check("nothing accepted on CPU", result.accepted == [])
        check("total_speedup is 1.0", result.total_speedup == 1.0)

    after = [p.detach().clone() for p in model.parameters()]
    check("weights unchanged by tuning",
          all(torch.equal(a, b) for a, b in zip(before, after)))

    print()
    # the no-op path: code written against tune() must run unchanged
    result.prepare(model)
    steps = 0
    for bx, by in result.loader:
        bx = result.input(bx)
        opt.zero_grad(set_to_none=True)
        with result.autocast():
            loss = loss_fn(model(bx), by)
        result.backward(loss)
        result.step(opt)
        steps += 1
    check("a full training loop runs through the result API", steps > 0,
          f"{steps} steps")
    check("loss is finite after training", torch.isfinite(loss).all().item())

    print("\n" + "=" * 72)
    print(result.report())
    print("=" * 72)
    if FAILURES:
        print(f"\n{len(FAILURES)} failure(s): {', '.join(FAILURES)}")
        return 1
    print("\nCPU path works")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
