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


"""Verifying that an optimization did not change the model's mathematics.

The check runs the same batches through the original configuration and the
candidate, from identical weights and identical RNG state, and compares the
resulting gradients.

What is compared, and why
-------------------------
The global gradient vector -- every parameter's gradient flattened and
concatenated -- is compared by **cosine similarity** and by **norm ratio**.
Direction decides where training goes; magnitude decides how far each step
travels, which is effectively the learning rate.

An earlier version used maximum elementwise relative deviation and was
abandoned after it rejected bf16 with a deviation of 0.415 on a healthy model.
The cause was catastrophic cancellation: at random initialisation, gradients are
sums of large opposing terms that nearly annul, so tiny absolute rounding
differences become enormous relative ones while saying nothing about
convergence. Direction is insensitive to that and is the quantity that matters.

Loss scaling during the check
-----------------------------
FP16 needs its loss scaled up before backward or small gradients underflow to
zero. In training that is :class:`torch.amp.GradScaler`'s job, but the scaler is
stateful: ``unscale_`` may be called only once between ``update()`` calls, and
a backward-only check never steps, so the second batch raises. Worse, the
exception is easy to mistake for genuinely corrupt gradients -- which is exactly
what happened on the first two runs of this project.

So checking applies a **fixed** scale to the loss and divides it back out here.
Same arithmetic, no bookkeeping, and deterministic, which is what a correctness
check wants in any case.

When the comparison is meaningless
----------------------------------
Gradients must be large enough for the comparison to say anything. At random
initialisation they are dominated by cancellation; at convergence they approach
zero and float32 rounding alone rotates them further than any optimization
would. Both were hit in practice here, in that order. The reference gradient
norm and the parameter norm are therefore recorded, and
``EquivalenceCheck.is_well_conditioned`` reports whether the check was
informative at all -- a distinct outcome from "verified unsafe".

What the reference is
---------------------
Always the **untouched original configuration**, captured once, up front, by
:func:`capture_reference`, and then compared against every candidate by
:func:`compare_to_reference`. Two things used to go wrong when the reference was
rebuilt per candidate: a candidate's process-wide flags (``cudnn.benchmark``)
and its layout (channels_last) were applied first, so a candidate that changed
only those was compared with itself and read as "identical"; and the reference
then depended on which candidate happened to be under test. Before every
comparison the original state is restored in full, and only then is the
candidate configured on top of it, so nothing a candidate does can reach the
reference or the next candidate.

A reference that cannot be compared against is a third outcome, never a pass.
If its gradients are NaN, Inf, or finite but large enough that the norm
overflows (the cosine would then be NaN, and ``max(0.0, nan)`` is 0.0), the check
stops and sets ``reference_non_finite``. If it produced no gradients at all, or
all-zero ones, no batch is compared and ``batches_compared`` is 0. Policy reports
both as "could not verify" at every risk level, rather than blaming the candidate
or, worse, reading the empty check's default 0.0 deviation as "identical".

Memory
------
Per tuning run this holds one snapshot of the model and optimizer state on the
model's device for the whole candidate loop -- roughly 2x the parameters for SGD
with momentum, 3x for Adam -- and, on the host, the reference gradients:
4 bytes x parameters x ``equivalence_batches`` (6 by default). The snapshot is
deliberately not offloaded to the CPU. Restoring from the host before every batch
would copy it across PCIe each time, and a change of storage device might alter
what "restored" means for the optimizer (whether ``load_state_dict`` copies or
aliases tensors can depend on device, dtype and torch version). That has not been
shown either way, and cannot be without real torch and a GPU, so the simpler
arrangement stands.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Sequence

from novatensor.policy import EquivalenceCheck


def _global_grad_vector(model) -> Any:
    """Flatten every parameter gradient into one float32 vector."""
    import torch

    parts = [
        p.grad.detach().reshape(-1).float()
        for p in model.parameters()
        if p.grad is not None
    ]
    if not parts:
        return None
    return torch.cat(parts)


def _max_elementwise_deviation(model, reference: dict[str, Any]) -> float:
    """Diagnostic only; see the module docstring for why it is not the gate."""
    worst = 0.0
    for name, p in model.named_parameters():
        if p.grad is None or name not in reference:
            continue
        ref = reference[name].to(p.grad.device)
        if ref.shape != p.grad.shape:
            return float("inf")
        denom = ref.abs().max().clamp(min=1e-8)
        worst = max(worst, ((p.grad.detach().float() - ref).abs().max() / denom).item())
    return worst


@dataclass(frozen=True)
class ReferenceGradients:
    """What the original configuration produces, captured once.

    Holds the exact state every comparison starts from (``snapshot``) and the
    gradients the original produced from it, so a candidate can be judged
    without the original being run again -- and without anything a previous
    candidate did being able to change what it is judged against.

    The gradients are kept on the host, not the GPU: on a small card the memory
    is better left to the candidates, which is where out-of-memory is a live
    risk. The snapshot, like the one ``preserved`` already holds, is kept on the
    model's device.
    """

    snapshot: Any
    batches: tuple
    #: Per compared batch, ``{parameter name: float32 gradient}``.
    named_grads: tuple
    param_norm: float
    #: The original's own gradients were NaN or Inf: nothing to compare against.
    non_finite: bool = False


def capture_reference(
    model,
    optimizer,
    batches: Sequence[Any],
    reference_step: Callable[[Any], Any],
) -> ReferenceGradients:
    """Run the original configuration over ``batches`` and keep its gradients.

    Call this before any candidate has changed anything process-wide or in the
    model. ``reference_step`` must do forward and backward only. The model is
    returned to the state it was captured in, even if the step raises.
    """
    import torch

    from novatensor.adapters.timing import TrainingSnapshot

    snap = TrainingSnapshot.capture(model, optimizer)
    param_norm = float(
        torch.cat([p.detach().reshape(-1).float() for p in model.parameters()])
        .norm()
        .item()
    )
    kept_batches: list[Any] = []
    kept_grads: list[dict[str, Any]] = []
    non_finite = False
    try:
        for batch in batches:
            snap.restore(model, optimizer)
            optimizer.zero_grad(set_to_none=True)
            reference_step(batch)
            named = {
                n: p.grad.detach().float().cpu().clone()
                for n, p in model.named_parameters()
                if p.grad is not None
            }
            if not named:
                continue
            vec = torch.cat([g.reshape(-1) for g in named.values()])
            # Finite elements are not enough: their squares can still overflow,
            # making the norm inf and the cosine NaN. `max(0.0, nan)` is 0.0, so
            # either a NaN element or an overflowing norm used to be scored as
            # "zero deviation" and read as identical. Say so instead.
            if not torch.isfinite(vec).all() or not torch.isfinite(vec.norm()).all():
                non_finite = True
                break
            kept_batches.append(batch)
            kept_grads.append(named)
    finally:
        snap.restore(model, optimizer)
        optimizer.zero_grad(set_to_none=True)

    return ReferenceGradients(
        snapshot=snap,
        batches=tuple(kept_batches),
        named_grads=tuple(kept_grads),
        param_norm=param_norm,
        non_finite=non_finite,
    )


def compare_to_reference(
    model,
    optimizer,
    reference: ReferenceGradients,
    candidate_step: Callable[[Any], Any],
    *,
    configure: Callable[[], Any] | None = None,
    grad_scale: float = 1.0,
    deviation_floor: float = 0.0,
) -> EquivalenceCheck:
    """Compare one candidate's gradients with the captured original's.

    Before every batch the original state is restored in full -- weights,
    buffers, optimizer, RNG, memory format and cuDNN flags -- and only then is
    ``configure`` called to put the candidate's process-wide flags and layout in
    place. ``candidate_step`` must do forward and backward only.

    ``grad_scale`` is the fixed factor the candidate multiplied its loss by, and
    is divided back out here (see ``amp.make_batch_step``). The model is
    returned to the original state afterwards, even if the candidate raises.
    """
    import torch

    if reference.non_finite:
        return EquivalenceCheck(
            direction_deviation=0.0,
            norm_ratio=1.0,
            produced_non_finite=False,
            reference_non_finite=True,
            batches_compared=0,
            param_norm=reference.param_norm,
            expected_deviation_floor=deviation_floor,
        )

    snap = reference.snapshot
    worst_direction = 0.0
    worst_norm_drift = 0.0
    norm_ratio_at_worst = 1.0
    worst_elementwise = 0.0
    ref_norm_total = 0.0
    compared = 0
    non_finite = False

    try:
        for batch, ref_named in zip(reference.batches, reference.named_grads):
            # The original state, then the candidate on top of it -- never the
            # other way round, and never carrying over a previous pass.
            snap.restore(model, optimizer)
            if configure is not None:
                configure()
            optimizer.zero_grad(set_to_none=True)
            candidate_step(batch)

            cand_vec = _global_grad_vector(model)
            if cand_vec is None:
                non_finite = True
                break
            if grad_scale != 1.0:
                cand_vec = cand_vec / grad_scale

            if not torch.isfinite(cand_vec).all():
                non_finite = True
                break

            ref_vec = torch.cat([g.reshape(-1) for g in ref_named.values()]).to(
                cand_vec.device
            )
            ref_norm = ref_vec.norm()
            cand_norm = cand_vec.norm()
            if ref_norm == 0:
                continue

            cos = torch.dot(ref_vec, cand_vec) / (ref_norm * cand_norm).clamp(min=1e-30)
            # Every element was finite, but the norm or the cosine can still be
            # inf/NaN (overflow); never let that reach `max`, which drops NaN.
            if not (
                torch.isfinite(cand_norm).all() and torch.isfinite(cos).all()
            ):
                non_finite = True
                break
            worst_direction = max(worst_direction, float((1.0 - cos).abs().item()))

            ratio = float((cand_norm / ref_norm).item())
            if abs(ratio - 1.0) > worst_norm_drift:
                worst_norm_drift = abs(ratio - 1.0)
                norm_ratio_at_worst = ratio

            if grad_scale == 1.0:
                worst_elementwise = max(
                    worst_elementwise, _max_elementwise_deviation(model, ref_named)
                )
            ref_norm_total += float(ref_norm.item())
            compared += 1
    finally:
        snap.restore(model, optimizer)
        optimizer.zero_grad(set_to_none=True)

    return EquivalenceCheck(
        direction_deviation=worst_direction,
        norm_ratio=norm_ratio_at_worst,
        produced_non_finite=non_finite,
        batches_compared=compared,
        max_elementwise_deviation=worst_elementwise,
        reference_grad_norm=(ref_norm_total / compared) if compared else 0.0,
        param_norm=reference.param_norm,
        expected_deviation_floor=deviation_floor,
    )


def check_equivalence(
    model,
    optimizer,
    batches: Sequence[Any],
    reference_step: Callable[[Any], Any],
    candidate_step: Callable[[Any], Any],
    *,
    grad_scale: float = 1.0,
    deviation_floor: float = 0.0,
) -> EquivalenceCheck:
    """Compare gradients produced by two step functions on identical batches.

    Kept for callers that have one reference and one candidate and no
    process-wide state to configure between them. It is
    :func:`capture_reference` followed by :func:`compare_to_reference`.

    Both step functions run in whatever process-wide state the caller has set up,
    so this cannot tell apart two configurations that differ only in that state
    (``cudnn.benchmark``, channels_last): use the two functions with ``configure``
    for those, as ``tune()`` does.

    Both step functions must perform forward and backward only -- no optimizer
    step -- so gradients stay inspectable and weights never move.
    """
    reference = capture_reference(model, optimizer, batches, reference_step)
    return compare_to_reference(
        model, optimizer, reference, candidate_step,
        grad_scale=grad_scale, deviation_floor=deviation_floor,
    )
