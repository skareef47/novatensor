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
"""

from __future__ import annotations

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
        ref = reference[name]
        if ref.shape != p.grad.shape:
            return float("inf")
        denom = ref.abs().max().clamp(min=1e-8)
        worst = max(worst, ((p.grad.detach().float() - ref).abs().max() / denom).item())
    return worst


def warmup_scaler(
    scaler: Any,
    step_fn: Callable[[Any], Any],
    optimizer,
    batches: Sequence[Any],
    max_steps: int = 12,
) -> int:
    """Run steps until the GradScaler's loss scale stops changing.

    Returns the number of steps taken. Without this, the first comparison batch
    lands mid-calibration and reports infinities that are an artefact of the
    scaler's own search, not of the optimization.
    """
    previous = scaler.get_scale()
    stable = 0
    for i in range(max_steps):
        step_fn(batches[i % len(batches)])
        current = scaler.get_scale()
        stable = stable + 1 if current == previous else 0
        previous = current
        if stable >= 3:
            return i + 1
    return max_steps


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

    Both step functions must perform forward and backward only -- no optimizer
    step -- so gradients stay inspectable and weights never move.

    ``grad_scale`` is the fixed factor the candidate multiplied its loss by, and
    is divided back out here. This replaces GradScaler during checking: the
    scaler permits only one ``unscale_`` per ``update()`` cycle, so a
    backward-only check raises on its second batch. See ``amp.make_batch_step``.
    """
    import torch

    from novatensor.adapters.timing import TrainingSnapshot

    snap = TrainingSnapshot.capture(model, optimizer)
    worst_direction = 0.0
    worst_norm_drift = 0.0
    norm_ratio_at_worst = 1.0
    worst_elementwise = 0.0
    ref_norm_total = 0.0
    compared = 0
    non_finite = False

    param_norm = float(
        torch.cat([p.detach().reshape(-1).float() for p in model.parameters()])
        .norm()
        .item()
    )

    for batch in batches:
        # Reference pass from the captured state.
        snap.restore(model, optimizer)
        optimizer.zero_grad(set_to_none=True)
        reference_step(batch)
        ref_vec = _global_grad_vector(model)
        if ref_vec is None:
            continue
        ref_named = {
            n: p.grad.detach().float().clone()
            for n, p in model.named_parameters()
            if p.grad is not None
        }

        # Candidate pass from the *same* state, so any difference is the
        # optimization's doing rather than the previous step's weight update.
        snap.restore(model, optimizer)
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

        ref_norm = ref_vec.norm()
        cand_norm = cand_vec.norm()
        if ref_norm == 0:
            continue

        cos = torch.dot(ref_vec, cand_vec) / (ref_norm * cand_norm).clamp(min=1e-30)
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

    snap.restore(model, optimizer)
    optimizer.zero_grad(set_to_none=True)

    return EquivalenceCheck(
        direction_deviation=worst_direction,
        norm_ratio=norm_ratio_at_worst,
        produced_non_finite=non_finite,
        batches_compared=compared,
        max_elementwise_deviation=worst_elementwise,
        reference_grad_norm=(ref_norm_total / compared) if compared else 0.0,
        param_norm=param_norm,
        expected_deviation_floor=deviation_floor,
    )
