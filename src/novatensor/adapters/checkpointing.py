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


"""Activation checkpointing: trading recomputation for activation memory.

Checkpointing is only evaluated for compatible multi-layer submodules with
trainable parameters and never silently rewrites arbitrary model code. Every
temporary wrapper applied during controlled experiments is reversible via
:func:`restore_model`.
"""

from __future__ import annotations

import contextlib
import functools
import warnings
from dataclasses import dataclass
from typing import Any, Iterator, Sequence


@contextlib.contextmanager
def checkpoint_warning_guard() -> Iterator[None]:
    """Suppress PyTorch 2.4's internal ``torch.cpu.amp.autocast`` FutureWarning.

    PyTorch 2.4's ``torch.utils.checkpoint`` invokes the deprecated
    ``torch.cpu.amp.autocast`` inside its non-reentrant recomputation hook.
    Scoping the filter to the backward call and ``torch.utils.checkpoint``
    keeps global warning state and user warnings untouched across PyTorch 2.1+.
    """
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=r".*torch\.cpu\.amp\.autocast.*",
            category=FutureWarning,
            module=r"torch\.utils\.checkpoint",
        )
        yield


@dataclass(frozen=True)
class CheckpointingSupport:
    """Whether activation checkpointing applies to a particular model."""

    applicable: bool
    reason: str
    eligible_modules: tuple[str, ...] = ()


def _trainable_param_count(module: Any) -> int:
    return sum(1 for p in module.parameters() if getattr(p, "requires_grad", False))


def _leaf_parameterized_count(module: Any) -> int:
    count = 0
    for sub in module.modules():
        if len(list(sub.children())) == 0 and any(True for _ in sub.parameters(recurse=False)):
            count += 1
    return count


def inspect_model(
    model: Any,
    *,
    targets: Sequence[str] | None = None,
) -> CheckpointingSupport:
    """Identify compatible non-overlapping submodules for activation checkpointing."""
    import torch.nn as nn

    if not isinstance(model, nn.Module):
        return CheckpointingSupport(False, "model is not a torch.nn.Module")

    named = dict(model.named_modules())
    if targets is not None:
        chosen: list[str] = []
        for t in targets:
            if t not in named or t == "":
                return CheckpointingSupport(
                    False, f"requested checkpoint target {t!r} was not found on model"
                )
            sub = named[t]
            if _trainable_param_count(sub) == 0:
                return CheckpointingSupport(
                    False, f"requested checkpoint target {t!r} has no trainable parameters"
                )
            chosen.append(t)
        if not chosen:
            return CheckpointingSupport(False, "no checkpoint targets specified")
        return CheckpointingSupport(
            True,
            f"{len(chosen)} explicit checkpoint target(s) verified",
            tuple(chosen),
        )

    # Auto-detect non-overlapping multi-layer parameterized submodules.
    # Walk depth-first; once a child module is selected, do not descend into it
    # so checkpointed wrappers are never nested unintentionally.
    eligible: list[str] = []

    def walk(parent: Any, prefix: str) -> None:
        for name, child in parent.named_children():
            full = f"{prefix}.{name}" if prefix else name
            if len(list(child.children())) == 0:
                continue
            if _trainable_param_count(child) == 0:
                continue
            # Require at least 2 parameterized leaf layers so checkpointing
            # actually discards intermediate activations rather than wrapping a
            # single trivial layer.
            if _leaf_parameterized_count(child) >= 2:
                # If this child is an nn.Sequential of multi-layer blocks (e.g.
                # ResNet stages / Transformer layer stack), prefer wrapping its
                # individual blocks for finer-grained memory reduction.
                sub_blocks = [
                    (f"{full}.{cname}", c)
                    for cname, c in child.named_children()
                    if len(list(c.children())) > 0
                    and _trainable_param_count(c) > 0
                    and _leaf_parameterized_count(c) >= 2
                ]
                if sub_blocks and len(sub_blocks) >= 2:
                    for bname, _ in sub_blocks:
                        eligible.append(bname)
                else:
                    eligible.append(full)
            else:
                walk(child, full)

    walk(model, "")

    if len(eligible) < 2 and _leaf_parameterized_count(model) >= 2 and eligible:
        pass  # single eligible multi-layer block inside a larger model is still valid

    if not eligible:
        return CheckpointingSupport(
            False,
            "no compatible multi-layer parameterized submodules found for "
            "safe activation checkpointing",
        )

    return CheckpointingSupport(
        True,
        f"{len(eligible)} compatible submodule region(s) found",
        tuple(eligible),
    )


_ORIG_FORWARD_ATTR = "_novatensor_orig_forward"


def is_applied(model: Any) -> bool:
    """True if any submodule currently carries a NovaTensor checkpoint wrapper."""
    for mod in model.modules():
        if hasattr(mod, _ORIG_FORWARD_ATTR):
            return True
    return False


def apply_to_model(
    model: Any,
    targets: Sequence[str] | None = None,
    *,
    preserve_rng_state: bool = True,
) -> tuple[str, ...]:
    """Wrap eligible submodules' ``forward`` with non-reentrant checkpointing.

    Idempotent: calling twice does not double-wrap. Returns the module names
    that were wrapped.
    """
    from torch.utils.checkpoint import checkpoint

    if targets is None:
        support = inspect_model(model)
        if not support.applicable:
            return ()
        target_names = support.eligible_modules
    else:
        target_names = tuple(targets)

    named = dict(model.named_modules())
    applied: list[str] = []
    for name in target_names:
        mod = named.get(name)
        if mod is None:
            continue
        if hasattr(mod, _ORIG_FORWARD_ATTR):
            applied.append(name)
            continue
        orig_forward = mod.forward
        setattr(mod, _ORIG_FORWARD_ATTR, orig_forward)

        @functools.wraps(orig_forward)
        def wrapped_forward(*args: Any, _orig=orig_forward, **kwargs: Any) -> Any:
            return checkpoint(
                _orig,
                *args,
                use_reentrant=False,
                preserve_rng_state=preserve_rng_state,
                **kwargs,
            )

        mod.forward = wrapped_forward
        applied.append(name)

    return tuple(applied)


def restore_model(model: Any) -> None:
    """Remove any NovaTensor checkpoint wrappers from ``model`` in place."""
    for mod in model.modules():
        if hasattr(mod, _ORIG_FORWARD_ATTR):
            orig = getattr(mod, _ORIG_FORWARD_ATTR)
            mod.forward = orig
            delattr(mod, _ORIG_FORWARD_ATTR)
