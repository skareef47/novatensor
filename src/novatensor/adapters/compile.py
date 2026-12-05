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


"""PyTorch ``torch.compile`` capability detection, diagnostics, and evaluation.

This module is the thin PyTorch-facing adapter for the Intelligent Compilation
Engine. Decision rules, payback estimation, and reporting live in
:mod:`novatensor.measure.compile` and :mod:`novatensor.policy` (torch-free).
"""

from __future__ import annotations

import platform
import shutil
import time
import warnings
from typing import Any, Callable, Sequence

from novatensor.measure.compile import (
    CompileCandidateConfig,
    CompileCandidateResult,
    CompileCapability,
    CompilerDiagnostics,
    CompileVerdict,
)
from novatensor.measure.stats import compare, compare_wall_clock
from novatensor.policy import MIN_WORTHWHILE_SPEEDUP, Risk, decide_compile

_BUILTIN_DYNAMO_BACKENDS = ("eager", "aot_eager")


def _reset_dynamo() -> None:
    try:
        import torch._dynamo as dynamo

        dynamo.reset()
    except Exception:
        pass


def _available_backends() -> tuple[str, ...]:
    try:
        import torch._dynamo as dynamo

        listed = tuple(dynamo.list_backends())
    except Exception:
        listed = ()
    seen: list[str] = []
    for name in (*_BUILTIN_DYNAMO_BACKENDS, *listed):
        if name not in seen:
            seen.append(name)
    return tuple(seen)


def probe_compile_capability(
    *,
    backend: str = "inductor",
    mode: str | None = None,
    device_type: str = "cpu",
) -> CompileCapability:
    """Detect whether ``torch.compile`` supports ``backend`` on this machine."""
    import torch

    torch_v = str(torch.__version__)
    if not hasattr(torch, "compile"):
        return CompileCapability(
            available=False,
            torch_version=torch_v,
            backend=backend,
            mode=mode,
            device_type=device_type,
            reason=f"PyTorch {torch_v} does not provide torch.compile",
        )

    backends = _available_backends()
    if backends and backend not in backends:
        return CompileCapability(
            available=False,
            torch_version=torch_v,
            backend=backend,
            mode=mode,
            device_type=device_type,
            reason=f"requested backend {backend!r} is not registered (available: {', '.join(backends)})",
            available_backends=backends,
        )

    if backend == "cudagraphs" and device_type != "cuda":
        return CompileCapability(
            available=False,
            torch_version=torch_v,
            backend=backend,
            mode=mode,
            device_type=device_type,
            reason="cudagraphs backend requires a CUDA device",
            available_backends=backends,
        )

    if backend == "inductor":
        try:
            from torch._inductor import config as _inductor_cfg  # noqa: F401
        except Exception as exc:
            return CompileCapability(
                available=False,
                torch_version=torch_v,
                backend=backend,
                mode=mode,
                device_type=device_type,
                reason=f"TorchInductor unavailable ({type(exc).__name__})",
                available_backends=backends,
            )

        os_name = platform.system()
        if os_name == "Windows":
            if device_type == "cuda":
                try:
                    import triton  # noqa: F401
                except Exception:
                    return CompileCapability(
                        available=False,
                        torch_version=torch_v,
                        backend=backend,
                        mode=mode,
                        device_type=device_type,
                        reason=(
                            "no working Triton installation found for CUDA Inductor "
                            "on Windows"
                        ),
                        available_backends=backends,
                    )
            if not any(shutil.which(c) for c in ("cl", "cl.exe", "clang-cl")):
                return CompileCapability(
                    available=False,
                    torch_version=torch_v,
                    backend=backend,
                    mode=mode,
                    device_type=device_type,
                    reason=(
                        "no MSVC compiler (cl.exe) on PATH; Inductor cannot build "
                        "native kernels on Windows without one"
                    ),
                    available_backends=backends,
                )

    return CompileCapability(
        available=True,
        torch_version=torch_v,
        backend=backend,
        mode=mode,
        device_type=device_type,
        available_backends=backends,
    )


def collect_compiler_diagnostics(
    model: Any,
    sample_input: Any,
) -> CompilerDiagnostics:
    """Capture graph-break and Dynamo tracing diagnostics on a sample input.

    Never claims complete graph-break detection: ``torch._dynamo.explain`` only
    inspects the forward pass on ``sample_input``.
    """
    try:
        import torch._dynamo as dynamo
    except Exception as exc:
        return CompilerDiagnostics(
            available=False,
            unsupported_reason=f"torch._dynamo unavailable ({type(exc).__name__})",
            complete_detection=False,
        )

    if not hasattr(dynamo, "explain"):
        return CompilerDiagnostics(
            available=False,
            unsupported_reason="torch._dynamo.explain is not available in this PyTorch version",
            complete_detection=False,
        )

    captured_warnings: list[str] = []
    try:
        _reset_dynamo()
        with warnings.catch_warnings(record=True) as w_list:
            warnings.simplefilter("always")
            exp = dynamo.explain(lambda x: model(x))(sample_input)
        for w in w_list:
            msg = str(w.message).splitlines()[0]
            if msg and msg not in captured_warnings:
                captured_warnings.append(msg)
        graph_count = int(getattr(exp, "graph_count", 0) or 0)
        raw_breaks = getattr(exp, "break_reasons", None) or []
        break_reasons = tuple(str(r).splitlines()[0] for r in raw_breaks if str(r).strip())
        # When graph_count >= 1, breaks = max(graph_count - 1, len(break_reasons)).
        # When break_reasons is present with graph_count == 0, still report them.
        graph_breaks = max(max(0, graph_count - 1), len(break_reasons))
        ops_per_graph = getattr(exp, "ops_per_graph", None)
        ops_count = (
            sum(len(g) for g in ops_per_graph)
            if isinstance(ops_per_graph, (list, tuple))
            else None
        )
        return CompilerDiagnostics(
            available=True,
            graph_count=graph_count,
            graph_breaks=graph_breaks,
            break_reasons=break_reasons,
            ops_count=ops_count,
            warnings=tuple(captured_warnings[:5]),
            complete_detection=False,
        )
    except Exception as exc:
        return CompilerDiagnostics(
            available=False,
            unsupported_reason=f"diagnostics capture failed ({type(exc).__name__}: {str(exc).splitlines()[0]})",
            warnings=tuple(captured_warnings[:5]),
            complete_detection=False,
        )
    finally:
        _reset_dynamo()


def evaluate_compile_candidate(
    model: Any,
    optimizer: Any,
    loss_fn: Callable[[Any, Any], Any],
    device: Any,
    batches: Sequence[Any],
    cand: CompileCandidateConfig,
    *,
    eager_timings_s: Sequence[float],
    eager_peak_allocated_bytes: int,
    eager_peak_reserved_bytes: int,
    reference: Any,
    total_device_bytes: int = 0,
    safety_margin_fraction: float = 0.10,
    risk: Risk = Risk.BALANCED,
    planned_steps: int | None = None,
    min_speedup: float = MIN_WORTHWHILE_SPEEDUP,
    compile_warmup: int = 3,
    steady_warmup: int = 5,
    n_blocks: int = 12,
    block_size: int = 5,
    diagnostics: CompilerDiagnostics | None = None,
) -> CompileCandidateResult:
    """Compile ``model`` under ``cand``, measure overhead & steady-state, and decide."""
    import torch

    from novatensor.adapters import configs as cfg
    from novatensor.adapters import equivalence
    from novatensor.adapters.configs import TrainingConfig
    from novatensor.adapters.timing import (
        preserved,
        probe_blocks,
        released_memory,
        synchronize,
    )

    device_type = device.type if hasattr(device, "type") else str(device)
    plain = TrainingConfig()
    eager_median_ms = (
        float(sorted(eager_timings_s)[len(eager_timings_s) // 2]) * 1000.0
        if eager_timings_s
        else None
    )

    cap = probe_compile_capability(
        backend=cand.backend, mode=cand.mode, device_type=device_type,
    )
    if not cap.available:
        verdict, decision, _ = decide_compile(
            None, None,
            available=False,
            unavailable_reason=cap.reason,
            risk=risk,
            planned_steps=planned_steps,
            min_speedup=min_speedup,
        )
        return CompileCandidateResult(
            config=cand,
            verdict=verdict,
            decision=decision,
            eager_median_ms=eager_median_ms,
            eager_peak_allocated_bytes=eager_peak_allocated_bytes,
            eager_peak_reserved_bytes=eager_peak_reserved_bytes,
            diagnostics=diagnostics,
        )

    eq = None
    compile_overhead_s = 0.0
    compiled_timings_s: list[float] = []
    comp_alloc = 0
    comp_res = 0

    try:
        # 1. Measure compilation + cold warmup overhead, then steady-state blocks
        with released_memory(device_type, device=device), preserved(model, optimizer):
            _reset_dynamo()
            synchronize(device_type, device=device)
            t0 = time.perf_counter()
            compiled_model = torch.compile(model, **cand.compile_kwargs())
            compiled_step = cfg.make_step(
                compiled_model, optimizer, loss_fn, device, plain,
            )
            for i in range(compile_warmup):
                compiled_step(batches[i % len(batches)])
            synchronize(device_type, device=device)
            compile_plus_warmup_s = time.perf_counter() - t0

            probe_res = probe_blocks(
                cfg.indexed(compiled_step, list(batches)),
                n_blocks=n_blocks,
                block_size=block_size,
                warmup=steady_warmup,
                label=cand.name,
                device_type=device_type,
                device=device,
            )
            if probe_res.out_of_memory or probe_res.error or not probe_res.timings_s:
                verdict, decision, _ = decide_compile(
                    None, None,
                    out_of_memory=probe_res.out_of_memory,
                    error=probe_res.error or "no compiled timings collected",
                    risk=risk,
                    planned_steps=planned_steps,
                    min_speedup=min_speedup,
                )
                return CompileCandidateResult(
                    config=cand,
                    verdict=verdict,
                    decision=decision,
                    eager_median_ms=eager_median_ms,
                    eager_peak_allocated_bytes=eager_peak_allocated_bytes,
                    eager_peak_reserved_bytes=eager_peak_reserved_bytes,
                    compiled_peak_allocated_bytes=probe_res.peak_vram_bytes,
                    compiled_peak_reserved_bytes=probe_res.peak_reserved_bytes,
                    diagnostics=diagnostics,
                    out_of_memory=probe_res.out_of_memory,
                    error=probe_res.error,
                )

            compiled_timings_s = list(probe_res.timings_s)
            comp_alloc = probe_res.peak_vram_bytes
            comp_res = probe_res.peak_reserved_bytes

        # 2. Numerical equivalence against the captured eager reference
        if reference is not None:
            with released_memory(device_type, device=device), preserved(model, optimizer):
                _reset_dynamo()
                compiled_for_eq = torch.compile(model, **cand.compile_kwargs())
                # Warm one forward+backward on dummy clone? No, compare_to_reference
                # runs inside preserved state per batch from the exact reference snapshot.
                eq = equivalence.compare_to_reference(
                    model,
                    optimizer,
                    reference,
                    candidate_step=cfg.make_step(
                        compiled_for_eq, optimizer, loss_fn, device, plain,
                        backward_only=True,
                    ),
                )

        steady = compare(
            eager_timings_s,
            compiled_timings_s,
            baseline_label="eager",
            candidate_label=cand.name,
            warmup=0,
        )
        compile_overhead_s = max(
            0.0,
            compile_plus_warmup_s - compile_warmup * steady.candidate.median_s,
        )
        wall = compare_wall_clock(eager_timings_s, compiled_timings_s, warmup=0)

        verdict, decision, payback = decide_compile(
            steady,
            eq,
            available=True,
            compile_overhead_s=compile_overhead_s,
            compiled_peak_allocated_bytes=comp_alloc,
            compiled_peak_reserved_bytes=comp_res,
            total_device_bytes=total_device_bytes,
            safety_margin_fraction=safety_margin_fraction,
            risk=risk,
            planned_steps=planned_steps,
            min_speedup=min_speedup,
        )
        return CompileCandidateResult(
            config=cand,
            verdict=verdict,
            decision=decision,
            compile_overhead_s=compile_overhead_s,
            steady=steady,
            wall=wall,
            equivalence=eq,
            eager_median_ms=steady.baseline.median_s * 1000.0,
            compiled_median_ms=steady.candidate.median_s * 1000.0,
            eager_peak_allocated_bytes=eager_peak_allocated_bytes,
            compiled_peak_allocated_bytes=comp_alloc,
            eager_peak_reserved_bytes=eager_peak_reserved_bytes,
            compiled_peak_reserved_bytes=comp_res,
            payback_steps=payback,
            diagnostics=diagnostics,
        )

    except Exception as exc:
        is_oom = type(exc).__name__ == "OutOfMemoryError" or (
            isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower()
        )
        err_msg = f"{type(exc).__name__}: {str(exc).splitlines()[0]}"
        verdict, decision, _ = decide_compile(
            None, eq,
            out_of_memory=is_oom,
            error=None if is_oom else err_msg,
            risk=risk,
            planned_steps=planned_steps,
            min_speedup=min_speedup,
        )
        return CompileCandidateResult(
            config=cand,
            verdict=verdict,
            decision=decision,
            eager_median_ms=eager_median_ms,
            eager_peak_allocated_bytes=eager_peak_allocated_bytes,
            eager_peak_reserved_bytes=eager_peak_reserved_bytes,
            diagnostics=diagnostics,
            out_of_memory=is_oom,
            error=None if is_oom else err_msg,
        )
    finally:
        _reset_dynamo()
