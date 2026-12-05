# Copyright 2026 Shaik.Areef
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


"""Automatic mixed precision: the single largest win available on most GPUs.

Why this is first: on tensor-core hardware, running matmuls and convolutions in
half precision roughly halves the arithmetic cost and the memory traffic, which
on a memory-bound laptop GPU is usually the dominant term. Nothing else in the
toolbox offers a comparable return for as little risk.

Two half-precision formats exist and the choice is not cosmetic:

* **FP16** has 10 mantissa bits and a narrow exponent range. It is the faster
  option on most hardware but gradients can underflow to zero, so it requires a
  GradScaler that multiplies the loss by a large factor before backward and
  divides the gradients afterwards.
* **BF16** has 7 mantissa bits but the same exponent range as FP32, so
  underflow is not a practical concern and no scaler is needed. It is less
  precise per-value and needs Ampere (sm_80) or newer.

BF16 is tried first where available, because a configuration with no loss
scaling has strictly fewer ways to go wrong.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from novatensor.capabilities import Capabilities


@dataclass(frozen=True)
class AmpCandidate:
    """One mixed-precision configuration to evaluate."""

    name: str
    dtype_name: str  # "bfloat16" | "float16"
    needs_scaler: bool
    #: Fixed loss scale used during equivalence checking, in place of the
    #: stateful GradScaler. FP16 needs one or small gradients underflow to zero;
    #: BF16 keeps FP32's exponent range and needs none.
    equiv_scale: float = 1.0
    #: Stored mantissa bits, excluding the implicit leading one: bf16 has 7,
    #: fp16 has 10, fp32 has 23. bf16 buys fp32's exponent range by spending
    #: precision, so it is the coarser of the two despite being the more robust.
    mantissa_bits: int = 23

    @property
    def deviation_floor(self) -> float:
        """Smallest gradient-direction deviation this format can achieve.

        The format's unit round-off, 2**-p with p = mantissa_bits + 1 (the
        implicit leading one counts towards precision): 2**-8 for bf16, 2**-11
        for fp16, 2**-24 for fp32. No correct implementation can resolve a
        single value better. Judging a format against this rather than a fixed
        constant is what lets one threshold be fair to both bf16 and fp16.

        The same convention must be used for every format. Mixing "with" and
        "without" the implicit bit once made fp16's floor twice too loose.
        """
        return 2.0 ** -(self.mantissa_bits + 1)

    def dtype(self) -> Any:
        import torch

        return getattr(torch, self.dtype_name)

    def make_scaler(self, device_type: str) -> Any | None:
        if not self.needs_scaler:
            return None
        import torch

        # torch.cuda.amp.GradScaler is deprecated from torch 2.4; the
        # device-generic form is the current API.
        try:
            return torch.amp.GradScaler(device_type)
        except (AttributeError, TypeError):  # pragma: no cover - older torch
            return torch.cuda.amp.GradScaler()


BF16 = AmpCandidate(
    "bf16 autocast", "bfloat16", needs_scaler=False, mantissa_bits=7
)
FP16 = AmpCandidate(
    "fp16 autocast + GradScaler", "float16", needs_scaler=True,
    equiv_scale=1024.0, mantissa_bits=10,
)


def candidates_for(caps: Capabilities) -> list[AmpCandidate]:
    """Which AMP configurations are worth trying on this machine.

    Returns an empty list rather than a guess when the hardware has no
    tensor cores: autocast on such a device adds cast overhead for no
    arithmetic benefit and reliably makes training slower.
    """
    if not caps.is_cuda:
        return []
    out: list[AmpCandidate] = []
    if caps.supports_bf16:
        out.append(BF16)
    if caps.supports_fp16:
        out.append(FP16)
    return out


def make_batch_step(
    model,
    optimizer,
    loss_fn: Callable[[Any, Any], Any],
    device: Any,
    *,
    candidate: AmpCandidate | None = None,
    scaler: Any | None = None,
    backward_only: bool = False,
    manual_scale: float = 1.0,
) -> Callable[[Any], Any]:
    """Build a closure performing one training step on a given batch.

    ``candidate=None`` gives the FP32 baseline. ``backward_only=True`` stops
    before the optimizer step, which is what the equivalence check needs: the
    gradients stay available for inspection and the weights never move.

    ``manual_scale`` multiplies the loss before backward, replacing GradScaler
    for equivalence checking. GradScaler is stateful: ``unscale_`` may be called
    only once between ``update()`` calls, so a check that does backward without
    stepping raises on its second batch. A fixed scale applied here, and divided
    out by the caller, is the same arithmetic with none of the bookkeeping -- and
    being deterministic, it is what a correctness check should use anyway.
    """
    import torch

    device_type = device.type if hasattr(device, "type") else str(device)

    def step(batch: Any) -> Any:
        x, y = batch
        optimizer.zero_grad(set_to_none=True)

        if candidate is None:
            loss = loss_fn(model(x), y)
            loss.backward()
            if not backward_only:
                optimizer.step()
            return loss

        with torch.autocast(device_type=device_type, dtype=candidate.dtype()):
            loss = loss_fn(model(x), y)

        if scaler is None:
            (loss * manual_scale if manual_scale != 1.0 else loss).backward()
            if not backward_only:
                optimizer.step()
        else:
            scaler.scale(loss).backward()
            if not backward_only:
                scaler.step(optimizer)
                scaler.update()
        return loss

    return step


def make_step_fn(
    model,
    optimizer,
    loss_fn: Callable[[Any, Any], Any],
    batches: list[Any],
    device: Any,
    *,
    candidate: AmpCandidate | None = None,
    scaler: Any | None = None,
    backward_only: bool = False,
) -> Callable[[int], Any]:
    """Index-taking form of :func:`make_batch_step`, for `timing.probe_steps`.

    Cycling by index rather than iterating keeps every trial on exactly the same
    sequence of batches, and avoids identifying a batch by value -- comparing
    tensors for equality raises rather than returning a bool.
    """
    inner = make_batch_step(
        model, optimizer, loss_fn, device,
        candidate=candidate, scaler=scaler, backward_only=backward_only,
    )
    return lambda i: inner(batches[i % len(batches)])
