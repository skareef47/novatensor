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


"""channels_last memory format.

PyTorch stores 4D activations as NCHW by default: all of channel 0's pixels,
then all of channel 1's, and so on. Tensor-core convolution kernels want NHWC --
every channel's value for one pixel adjacent in memory -- so with the default
layout cuDNN inserts transposes around each convolution. Converting the model
and inputs once removes those transposes for the whole network.

Two properties make this a good second optimization:

* It composes with mixed precision rather than competing with it. The transposes
  it removes are specifically those feeding tensor-core kernels, so the two are
  worth more together than apart.
* It changes no arithmetic, only memory order. Convolution reductions may
  accumulate in a different sequence, so results are not bit-identical, but the
  deviation should sit at float32 round-off -- which makes this the first
  candidate with any prospect of passing at conservative risk.

It is also narrow: with no 4D parameters there is nothing to convert, and
applying it anyway costs a conversion for no benefit.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class LayoutSupport:
    """Whether channels_last is worth trying for a particular model."""

    applicable: bool
    reason: str
    conv_layers: int = 0


def inspect_model(model) -> LayoutSupport:
    """Decide whether this model can benefit from channels_last.

    The test is for 4D parameters rather than for `nn.Conv2d` specifically, so
    custom layers holding 4D weights are detected too -- this package should not
    assume the user's architecture is built from standard modules.
    """
    four_d = sum(1 for p in model.parameters() if p.dim() == 4)
    if four_d == 0:
        return LayoutSupport(
            False,
            "no 4D parameters, so there is no spatial layout to change "
            "(channels_last applies to convolutional models)",
        )
    return LayoutSupport(True, f"{four_d} 4D parameter tensors found", four_d)


#: Expected direction deviation from reordering float32 reductions. Convolution
#: accumulates in a different sequence under NHWC, so results differ at the
#: level of float32 round-off rather than being bit-identical.
FP32_REORDER_FLOOR = 2.0**-23

#: The same, when cuDNN runs the convolutions in TF32 (10 mantissa bits, unit
#: round-off 2**-11) -- the PyTorch default on Ampere and newer. NHWC kernels round
#: TF32 differently from NCHW ones, so a layout change deviates at TF32 round-off,
#: not float32 round-off. Measured on an RTX 3050 Laptop: ~2e-6 on a plain conv
#: stack, 3.3e-5 with max-pool and 5.9e-4 on a six-conv network, against ~1e-7 with
#: `torch.backends.cudnn.allow_tf32 = False`.
TF32_REORDER_FLOOR = 2.0**-11


def apply_to_model(model) -> None:
    """Convert a model's 4D parameters to channels_last, in place."""
    import torch

    model.to(memory_format=torch.channels_last)


def restore_model(model) -> None:
    """Convert a model back to the default contiguous layout, in place."""
    import torch

    model.to(memory_format=torch.contiguous_format)


def apply_to_input(x: Any) -> Any:
    """Return a channels_last view of a 4D input tensor; other inputs unchanged.

    Both the model and its inputs must be converted. Converting only the model
    leaves cuDNN transposing every input batch, which can be slower than not
    converting at all -- a partial application is worse than none.
    """
    import torch

    if hasattr(x, "dim") and x.dim() == 4:
        return x.contiguous(memory_format=torch.channels_last)
    return x
