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


"""PyTorch CUDA memory profiling and tensor-storage attribution adapter.

This module is the thin PyTorch-facing layer for memory profiling. It collects
directly measured CUDA allocator metrics via documented ``torch.cuda`` APIs,
inspects unique tensor storages for parameters/buffers/gradients/optimizer
states, and feeds pure-Python analysis models in :mod:`novatensor.measure.memory`.
"""

from __future__ import annotations

import contextlib
import time
from typing import Any, Callable, Sequence

from novatensor.measure.memory import (
    AttributionKind,
    AttributedMemory,
    MemoryAttribution,
    MemoryProfile,
    MemorySnapshot,
    PhaseMemoryProfile,
    estimate_step_growth_bytes,
)

_STATS_KEYS = (
    "num_alloc_retries",
    "num_ooms",
    "inactive_split_bytes.all.current",
    "inactive_split_bytes.all.peak",
    "active_bytes.all.current",
    "active_bytes.all.peak",
    "reserved_bytes.all.current",
    "reserved_bytes.all.peak",
    "segment.all.current",
    "segment.all.peak",
)


def _resolve_device_index(device: Any) -> int | None:
    import torch

    if not torch.cuda.is_available():
        return None
    if device is None:
        return int(torch.cuda.current_device())
    if isinstance(device, int):
        return device
    dev_type = getattr(device, "type", str(device).split(":")[0])
    if dev_type != "cuda":
        return None
    idx = getattr(device, "index", None)
    return int(idx) if idx is not None else int(torch.cuda.current_device())


def _is_cuda_device(device: Any) -> bool:
    if device is None:
        import torch

        return bool(torch.cuda.is_available())
    if isinstance(device, int):
        import torch

        return bool(torch.cuda.is_available())
    dev_type = getattr(device, "type", str(device).split(":")[0])
    if dev_type != "cuda":
        return False
    import torch

    return bool(torch.cuda.is_available())


def snapshot_cuda_memory(device: Any = None, *, label: str = "") -> MemorySnapshot:
    """Capture a point-in-time and peak-window snapshot from PyTorch CUDA APIs.

    Returns a graceful CPU/unavailable snapshot when CUDA is unavailable or
    ``device`` is not a CUDA device.
    """
    import torch

    if not _is_cuda_device(device):
        return MemorySnapshot(
            cuda_available=False,
            device_name="cpu",
            label=label,
        )

    idx = _resolve_device_index(device)
    target = idx if idx is not None else torch.cuda.current_device()

    allocated = int(torch.cuda.memory_allocated(target))
    reserved = int(torch.cuda.memory_reserved(target))
    peak_alloc = int(torch.cuda.max_memory_allocated(target))
    peak_res = int(torch.cuda.max_memory_reserved(target))

    free_bytes = 0
    total_bytes = 0
    if hasattr(torch.cuda, "mem_get_info"):
        try:
            free_v, total_v = torch.cuda.mem_get_info(target)
            free_bytes, total_bytes = int(free_v), int(total_v)
        except Exception:  # pragma: no cover - driver/mock fallback
            free_bytes, total_bytes = 0, 0
    if total_bytes <= 0:
        try:
            total_bytes = int(torch.cuda.get_device_properties(target).total_memory)
        except Exception:  # pragma: no cover
            total_bytes = 0

    try:
        dev_name = str(torch.cuda.get_device_name(target))
    except Exception:  # pragma: no cover
        dev_name = f"cuda:{target}"

    parsed_stats: dict[str, int] = {}
    if hasattr(torch.cuda, "memory_stats"):
        try:
            raw_stats = torch.cuda.memory_stats(target)
            for k in _STATS_KEYS:
                if k in raw_stats:
                    parsed_stats[k] = int(raw_stats[k])
        except Exception:  # pragma: no cover - backend may omit stats
            parsed_stats = {}

    return MemorySnapshot(
        allocated_bytes=allocated,
        reserved_bytes=reserved,
        peak_allocated_bytes=peak_alloc,
        peak_reserved_bytes=peak_res,
        free_device_bytes=free_bytes,
        total_device_bytes=total_bytes,
        allocator_stats=parsed_stats,
        cuda_available=True,
        device_index=target,
        device_name=dev_name,
        label=label,
    )


def _storage_key(tensor: Any) -> tuple[str, int | None, int] | None:
    """Return a deduplication key for a tensor's underlying storage."""
    try:
        dev = tensor.device
        dev_key = (str(getattr(dev, "type", "cpu")), getattr(dev, "index", None))
        if hasattr(tensor, "untyped_storage"):
            ptr = int(tensor.untyped_storage().data_ptr())
            return (dev_key[0], dev_key[1], ptr)
        if hasattr(tensor, "storage"):
            ptr = int(tensor.storage().data_ptr())
            return (dev_key[0], dev_key[1], ptr)
    except Exception:
        pass
    return None


def _storage_nbytes(tensor: Any) -> int:
    try:
        if hasattr(tensor, "untyped_storage"):
            return int(tensor.untyped_storage().nbytes())
        return int(tensor.numel() * tensor.element_size())
    except Exception:
        return 0


def _sum_unique_tensor_bytes(
    tensors: Sequence[Any],
    *,
    cuda_only: bool = False,
) -> tuple[int, int]:
    """Sum unique storage bytes across ``tensors``, returning ``(bytes, shared_skipped)``."""
    seen: set[tuple[str, int | None, int]] = set()
    total = 0
    shared_skipped = 0
    for t in tensors:
        if t is None or not hasattr(t, "numel"):
            continue
        if cuda_only and getattr(getattr(t, "device", None), "type", "cpu") != "cuda":
            continue
        key = _storage_key(t)
        if key is not None:
            if key in seen:
                shared_skipped += 1
                continue
            seen.add(key)
            total += _storage_nbytes(t)
        else:
            total += int(t.numel() * t.element_size())
    return total, shared_skipped


def _collect_optimizer_tensors(optimizer: Any) -> list[Any]:
    import torch

    tensors: list[Any] = []
    state = getattr(optimizer, "state", None)
    if isinstance(state, dict):
        for entry in state.values():
            if isinstance(entry, dict):
                for val in entry.values():
                    if isinstance(val, torch.Tensor):
                        tensors.append(val)
            elif isinstance(entry, torch.Tensor):
                tensors.append(entry)
    return tensors


def inspect_tensor_memory(
    model: Any,
    optimizer: Any,
    *,
    cuda_only: bool = True,
) -> dict[str, AttributedMemory]:
    """Measure live tensor storage bytes for parameters, buffers, grads, and optimizer state."""
    params = list(model.parameters())
    buffers = list(model.buffers()) if hasattr(model, "buffers") else []
    grads = [p.grad for p in params if getattr(p, "grad", None) is not None]
    opt_tensors = _collect_optimizer_tensors(optimizer)

    param_bytes, param_shared = _sum_unique_tensor_bytes(params, cuda_only=cuda_only)
    buf_bytes, _ = _sum_unique_tensor_bytes(buffers, cuda_only=cuda_only)
    grad_bytes, grad_shared = _sum_unique_tensor_bytes(grads, cuda_only=cuda_only)
    opt_bytes, _ = _sum_unique_tensor_bytes(opt_tensors, cuda_only=cuda_only)

    param_note = (
        f"deduplicated {param_shared} shared/aliased parameter tensor(s)"
        if param_shared
        else ""
    )
    grad_note = (
        "no gradients currently populated (e.g. before backward or after zero_grad)"
        if not grads
        else (f"deduplicated {grad_shared} shared grad(s)" if grad_shared else "")
    )
    opt_note = (
        "optimizer state is empty (optimizer state is lazily initialized on first step)"
        if not opt_tensors
        else f"{len(opt_tensors)} optimizer state tensor(s) inspected"
    )

    return {
        "parameters": AttributedMemory(
            name="parameters",
            bytes_value=param_bytes,
            kind=AttributionKind.MEASURED,
            method="unique parameter storage inspection",
            note=param_note,
        ),
        "buffers": AttributedMemory(
            name="buffers",
            bytes_value=buf_bytes,
            kind=AttributionKind.MEASURED,
            method="unique model buffer storage inspection",
        ),
        "gradients": AttributedMemory(
            name="gradients",
            bytes_value=grad_bytes,
            kind=AttributionKind.MEASURED if grads else AttributionKind.ESTIMATED,
            method="unique p.grad storage inspection" if grads else "no active .grad tensors",
            note=grad_note,
        ),
        "optimizer_state": AttributedMemory(
            name="optimizer_state",
            bytes_value=opt_bytes,
            kind=AttributionKind.MEASURED,
            method="unique optimizer.state storage inspection",
            note=opt_note,
        ),
    }


def _build_environment_metadata(
    device: Any,
    snap: MemorySnapshot,
    *,
    config_name: str = "fp32 baseline",
) -> dict[str, Any]:
    import torch

    return {
        "device_type": getattr(device, "type", str(device).split(":")[0]),
        "device_index": snap.device_index,
        "device_name": snap.device_name or "cpu",
        "total_vram_bytes": snap.total_device_bytes,
        "free_vram_bytes": snap.free_device_bytes,
        "torch_version": torch.__version__,
        "cuda_version": getattr(torch.version, "cuda", None),
        "precision": config_name,
    }


def profile_workload(
    model: Any,
    optimizer: Any,
    loss_fn: Callable[[Any, Any], Any],
    batches: Sequence[Any],
    *,
    device: Any = None,
    config: Any = None,
    warmup_steps: int = 3,
    measure_steps: int = 5,
    profile_phases: bool = True,
    enabled: bool = True,
) -> MemoryProfile:
    """Profile GPU memory behavior for a PyTorch training workload.

    Runs inside :func:`novatensor.adapters.timing.preserved` and
    :func:`novatensor.adapters.timing.released_memory` so model weights,
    buffers, optimizer state, RNG, and memory format are always restored.
    Can be used standalone or disabled via ``enabled=False``.
    """
    import torch

    from novatensor.adapters import checkpointing
    from novatensor.adapters import configs as cfg
    from novatensor.adapters import layout
    from novatensor.adapters.configs import TrainingConfig
    from novatensor.adapters.timing import (
        preserved,
        released_memory,
        synchronize,
        to_device,
    )

    if device is None:
        try:
            device = next(model.parameters()).device
        except StopIteration:
            device = torch.device("cpu")

    device_type = getattr(device, "type", str(device).split(":")[0])
    cfg_used = config if config is not None else TrainingConfig()

    if not enabled:
        snap = snapshot_cuda_memory(device, label="disabled")
        return MemoryProfile(
            baseline=snap,
            environment=_build_environment_metadata(device, snap, config_name=cfg_used.name),
            notes=("profiling disabled by configuration",),
        )

    if not batches:
        raise ValueError("profile_workload requires at least one batch")

    cached = [to_device(b, device) for b in batches]
    cuda_active = _is_cuda_device(device)
    target = _resolve_device_index(device)

    with released_memory(device_type, device=device), preserved(model, optimizer):
        cfg.apply_globals(cfg_used)
        if cfg_used.channels_last:
            layout.apply_to_model(model)
        if getattr(cfg_used, "activation_checkpointing", False):
            checkpointing.apply_to_model(model)

        scaler = cfg_used.make_scaler(device_type)
        step = cfg.make_step(
            model, optimizer, loss_fn, device, cfg_used, scaler=scaler,
        )

        try:
            # Warmup initializes CUDA context, lazy optimizer state, and allocator pools.
            for i in range(warmup_steps):
                step(cached[i % len(cached)])
            synchronize(device_type, device=device)

            if cuda_active:
                torch.cuda.reset_peak_memory_stats(target)

            window_snaps: list[MemorySnapshot] = []
            step_peaks: list[int] = []
            step_ends: list[int] = []
            step_times: list[float] = []
            overall_peak_alloc = 0
            overall_peak_res = 0

            for i in range(measure_steps):
                if cuda_active:
                    torch.cuda.reset_peak_memory_stats(target)
                synchronize(device_type, device=device)
                t0 = time.perf_counter()
                step(cached[(warmup_steps + i) % len(cached)])
                synchronize(device_type, device=device)
                step_times.append(time.perf_counter() - t0)

                s = snapshot_cuda_memory(device, label=f"step_{i}")
                window_snaps.append(s)
                step_peaks.append(s.peak_allocated_bytes)
                step_ends.append(s.allocated_bytes)
                overall_peak_alloc = max(overall_peak_alloc, s.peak_allocated_bytes)
                overall_peak_res = max(overall_peak_res, s.peak_reserved_bytes)

            phase_prof: PhaseMemoryProfile | None = None
            attribution: MemoryAttribution | None = None

            if profile_phases:
                dtype = cfg_used.amp.dtype() if cfg_used.amp is not None else None
                optimizer.zero_grad(set_to_none=True)
                synchronize(device_type, device=device)
                if cuda_active:
                    torch.cuda.reset_peak_memory_stats(target)
                before_snap = snapshot_cuda_memory(device, label="before_step")

                bx, by = cached[(warmup_steps + measure_steps) % len(cached)]
                if cfg_used.channels_last:
                    bx = layout.apply_to_input(bx)

                # Forward phase
                if cuda_active:
                    torch.cuda.reset_peak_memory_stats(target)
                if dtype is None:
                    loss = loss_fn(model(bx), by)
                else:
                    with torch.autocast(device_type=device_type, dtype=dtype):
                        loss = loss_fn(model(bx), by)
                synchronize(device_type, device=device)
                fwd_snap = snapshot_cuda_memory(device, label="after_forward")

                # Backward phase
                if cuda_active:
                    torch.cuda.reset_peak_memory_stats(target)
                use_ckpt_guard = bool(
                    getattr(cfg_used, "activation_checkpointing", False)
                )
                bwd_ctx = (
                    checkpointing.checkpoint_warning_guard()
                    if use_ckpt_guard
                    else contextlib.nullcontext()
                )
                with bwd_ctx:
                    if scaler is None:
                        loss.backward()
                    else:
                        scaler.scale(loss).backward()
                synchronize(device_type, device=device)
                bwd_snap = snapshot_cuda_memory(device, label="after_backward")

                # Measure gradient storages while grads are live before optimizer step / release
                live_after_bwd = inspect_tensor_memory(
                    model, optimizer, cuda_only=cuda_active,
                )

                # Release loss graph reference before optimizer step
                del loss

                # Optimizer phase
                if cuda_active:
                    torch.cuda.reset_peak_memory_stats(target)
                if scaler is None:
                    optimizer.step()
                else:
                    scaler.step(optimizer)
                    scaler.update()
                synchronize(device_type, device=device)
                opt_snap = snapshot_cuda_memory(device, label="after_optimizer")

                live_after_opt = inspect_tensor_memory(
                    model, optimizer, cuda_only=cuda_active,
                )

                phase_prof = PhaseMemoryProfile(
                    before_step=before_snap,
                    after_forward=fwd_snap,
                    after_backward=bwd_snap,
                    after_optimizer=opt_snap,
                    forward_peak_allocated_bytes=fwd_snap.peak_allocated_bytes,
                    backward_peak_allocated_bytes=bwd_snap.peak_allocated_bytes,
                    optimizer_peak_allocated_bytes=opt_snap.peak_allocated_bytes,
                )

                overall_peak_alloc = max(
                    overall_peak_alloc,
                    fwd_snap.peak_allocated_bytes,
                    bwd_snap.peak_allocated_bytes,
                    opt_snap.peak_allocated_bytes,
                )
                overall_peak_res = max(
                    overall_peak_res,
                    fwd_snap.peak_reserved_bytes,
                    bwd_snap.peak_reserved_bytes,
                    opt_snap.peak_reserved_bytes,
                )

                act_est = max(0, fwd_snap.allocated_bytes - before_snap.allocated_bytes)
                max_phase_end = max(
                    before_snap.allocated_bytes,
                    fwd_snap.allocated_bytes,
                    bwd_snap.allocated_bytes,
                    opt_snap.allocated_bytes,
                )
                temp_est = max(0, overall_peak_alloc - max_phase_end)

                uncertainty = [
                    "Activation memory is estimated from the forward-phase allocated delta; "
                    "in-place operations, view aliasing, and non-saved intermediates can shift this value.",
                    "Temporary/intermediate workspace memory is estimated from peak allocated minus "
                    "the highest phase-boundary allocated memory and is not an exact kernel-level trace.",
                ]
                if not cuda_active:
                    uncertainty.append(
                        "CUDA was unavailable; allocator reserved/peak/free device metrics are zero."
                    )

                attribution = MemoryAttribution(
                    parameters=live_after_opt["parameters"],
                    buffers=live_after_opt["buffers"],
                    gradients=live_after_bwd["gradients"],
                    optimizer_state=live_after_opt["optimizer_state"],
                    activations=AttributedMemory(
                        name="activations",
                        bytes_value=act_est,
                        kind=AttributionKind.ESTIMATED,
                        method="forward phase allocated delta (after_forward - before_step)",
                    ),
                    temporary=AttributedMemory(
                        name="temporary_intermediates",
                        bytes_value=temp_est,
                        kind=AttributionKind.ESTIMATED,
                        method="peak allocated minus max phase-boundary live memory",
                    ),
                    reserved=AttributedMemory(
                        name="allocator_reserved",
                        bytes_value=overall_peak_res,
                        kind=AttributionKind.MEASURED if cuda_active else AttributionKind.UNAVAILABLE,
                        method="torch.cuda.max_memory_reserved()",
                    ),
                    free_device=AttributedMemory(
                        name="device_free",
                        bytes_value=opt_snap.free_device_bytes,
                        kind=AttributionKind.MEASURED if cuda_active else AttributionKind.UNAVAILABLE,
                        method="torch.cuda.mem_get_info()",
                    ),
                    uncertainty_notes=tuple(uncertainty),
                )

            baseline_snap = window_snaps[-1] if window_snaps else snapshot_cuda_memory(device, label="baseline")
            # Ensure baseline carries the overall window peaks
            baseline_snap = MemorySnapshot(
                allocated_bytes=baseline_snap.allocated_bytes,
                reserved_bytes=baseline_snap.reserved_bytes,
                peak_allocated_bytes=max(overall_peak_alloc, baseline_snap.peak_allocated_bytes),
                peak_reserved_bytes=max(overall_peak_res, baseline_snap.peak_reserved_bytes),
                free_device_bytes=baseline_snap.free_device_bytes,
                total_device_bytes=baseline_snap.total_device_bytes,
                allocator_stats=baseline_snap.allocator_stats,
                cuda_available=baseline_snap.cuda_available,
                device_index=baseline_snap.device_index,
                device_name=baseline_snap.device_name,
                label="baseline",
            )
            growth = estimate_step_growth_bytes(step_ends)
            env = _build_environment_metadata(device, baseline_snap, config_name=cfg_used.name)

            return MemoryProfile(
                baseline=baseline_snap,
                environment=env,
                window_snapshots=tuple(window_snaps),
                peak_allocated_bytes=overall_peak_alloc,
                peak_reserved_bytes=overall_peak_res,
                step_peak_allocated_bytes=tuple(step_peaks),
                step_end_allocated_bytes=tuple(step_ends),
                step_times_s=tuple(step_times),
                phase_profile=phase_prof,
                attribution=attribution,
                warmup_steps=warmup_steps,
                measure_steps=measure_steps,
                growth_bytes_per_step=growth,
            )

        except torch.cuda.OutOfMemoryError as exc:
            snap = snapshot_cuda_memory(device, label="oom")
            return MemoryProfile(
                baseline=snap,
                environment=_build_environment_metadata(device, snap, config_name=cfg_used.name),
                peak_allocated_bytes=snap.peak_allocated_bytes,
                peak_reserved_bytes=snap.peak_reserved_bytes,
                warmup_steps=warmup_steps,
                measure_steps=measure_steps,
                oom_occurred=True,
                error=str(exc).splitlines()[0] if str(exc) else "CUDA out of memory",
            )
        except Exception as exc:
            snap = snapshot_cuda_memory(device, label="error")
            return MemoryProfile(
                baseline=snap,
                environment=_build_environment_metadata(device, snap, config_name=cfg_used.name),
                peak_allocated_bytes=snap.peak_allocated_bytes,
                peak_reserved_bytes=snap.peak_reserved_bytes,
                warmup_steps=warmup_steps,
                measure_steps=measure_steps,
                error=f"{type(exc).__name__}: {exc}",
            )
