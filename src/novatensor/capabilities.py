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


"""Hardware and software capability detection.

The :class:`Capabilities` dataclass is plain data with no torch dependency, so
policy and reporting code can be tested against synthetic capability sets.
:func:`probe` is the only function here that imports torch, and it is the single
place where assumptions about the machine are turned into facts.
"""

from __future__ import annotations

import platform
from dataclasses import dataclass, replace


@dataclass(frozen=True)
class Capabilities:
    """What this machine can actually do, as measured rather than assumed."""

    torch_version: str
    device_type: str  # "cuda" | "cpu"
    device_name: str
    #: CUDA compute capability as (major, minor); None on CPU.
    compute_capability: tuple[int, int] | None
    total_vram_bytes: int
    cpu_count: int
    os_name: str  # "Windows" | "Linux" | "Darwin"
    supports_fp16: bool
    supports_bf16: bool
    supports_tf32: bool
    cudnn_available: bool
    #: torch.compile needs a working C++ toolchain, which is often absent on
    #: Windows. False here means Inductor will fail at runtime, not merely be slow.
    compile_available: bool
    compile_unavailable_reason: str | None = None
    cuda_version: str | None = None

    @property
    def is_cuda(self) -> bool:
        return self.device_type == "cuda"

    @property
    def total_vram_gb(self) -> float:
        return self.total_vram_bytes / 1024**3

    @property
    def is_memory_constrained(self) -> bool:
        """True on small GPUs, where batch-size search runs near the OOM edge.

        Below roughly 6 GB, trial allocations must be released aggressively or
        each failed trial poisons the next one's memory headroom.
        """
        return self.is_cuda and self.total_vram_gb < 6.0

    @property
    def prefers_fewer_workers(self) -> bool:
        """True on Windows, where DataLoader workers are expensive to start.

        Windows has no fork(), so each worker spawns a fresh interpreter and
        re-imports the user's module. The throughput-optimal worker count is
        therefore typically lower than the same machine would want on Linux,
        and advice copied from Linux benchmarks tends to be wrong here.
        """
        return self.os_name == "Windows"

    def for_device(self, device_type: str) -> "Capabilities":
        """What applies to a model that lives on ``device_type``.

        :func:`probe` describes the machine, but a model sitting on the CPU of a
        machine that also has a GPU cannot use the GPU's tensor cores, cuDNN or
        autocast. Offering those candidates would measure CUDA configurations
        against a CPU model. Anything that is a fact about the machine rather
        than the device (core count, OS, torch version, compiler) is kept.
        """
        if device_type == self.device_type:
            return self
        return replace(
            self,
            device_type="cpu",
            device_name=f"CPU (model is on {device_type or 'cpu'}; GPU not used)",
            compute_capability=None,
            total_vram_bytes=0,
            supports_fp16=False,
            supports_bf16=False,
            supports_tf32=False,
            cudnn_available=False,
            cuda_version=None,
        )

    def summary(self) -> str:
        if not self.is_cuda:
            return (
                f"CPU only ({self.cpu_count} cores, {self.os_name}), "
                f"torch {self.torch_version}"
            )
        cc = (
            f"sm_{self.compute_capability[0]}{self.compute_capability[1]}"
            if self.compute_capability
            else "unknown"
        )
        precisions = [p for p, ok in
                      (("fp16", self.supports_fp16), ("bf16", self.supports_bf16),
                       ("tf32", self.supports_tf32)) if ok]
        return (
            f"{self.device_name} ({self.total_vram_gb:.1f} GB, {cc}), "
            f"{self.cpu_count} CPU cores, {self.os_name}, torch {self.torch_version}; "
            f"precision: {', '.join(precisions) or 'fp32 only'}; "
            f"torch.compile: {'available' if self.compile_available else 'unavailable'}"
        )


def _probe_compile_support() -> tuple[bool, str | None]:
    """Check whether torch.compile can actually build, not just be imported.

    Inductor generates and compiles C++ at runtime. On Windows that needs MSVC
    on PATH, which is frequently missing, and the failure only appears on the
    first compiled step -- potentially minutes into a training run. Probing it
    up front turns a late crash into an early, legible fact.
    """
    import torch

    if not hasattr(torch, "compile"):
        return False, f"torch {torch.__version__} has no torch.compile"
    try:
        from torch._inductor import config  # noqa: F401
    except Exception as exc:  # pragma: no cover - depends on install
        return False, f"inductor unavailable: {type(exc).__name__}"

    if platform.system() == "Windows":
        import shutil

        if not any(shutil.which(c) for c in ("cl", "cl.exe", "clang-cl")):
            return False, (
                "no MSVC compiler (cl.exe) on PATH; Inductor cannot build kernels "
                "on Windows without one"
            )
    return True, None


def probe() -> Capabilities:
    """Measure this machine's capabilities. Requires torch to be installed."""
    import torch

    os_name = platform.system()
    cpu_count = __import__("os").cpu_count() or 1
    compile_ok, compile_why = _probe_compile_support()

    if not torch.cuda.is_available():
        return Capabilities(
            torch_version=torch.__version__,
            device_type="cpu",
            device_name=platform.processor() or "unknown CPU",
            compute_capability=None,
            total_vram_bytes=0,
            cpu_count=cpu_count,
            os_name=os_name,
            supports_fp16=False,
            supports_bf16=False,
            supports_tf32=False,
            cudnn_available=False,
            compile_available=compile_ok,
            compile_unavailable_reason=compile_why,
        )

    idx = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(idx)
    cc = (props.major, props.minor)

    # bf16 needs Ampere (sm_80) or newer. torch exposes a direct check, but it
    # can report True on hardware where it is emulated and slow, so we also
    # require the architecture.
    bf16 = cc >= (8, 0) and getattr(torch.cuda, "is_bf16_supported", lambda: False)()
    # TF32 is an Ampere+ tensor-core path for fp32 matmuls: free accuracy/speed
    # trade with no code change.
    tf32 = cc >= (8, 0)

    return Capabilities(
        torch_version=torch.__version__,
        device_type="cuda",
        device_name=props.name,
        compute_capability=cc,
        total_vram_bytes=props.total_memory,
        cpu_count=cpu_count,
        os_name=os_name,
        supports_fp16=cc >= (7, 0),  # tensor cores from Volta onwards
        supports_bf16=bool(bf16),
        supports_tf32=tf32,
        cudnn_available=bool(torch.backends.cudnn.is_available()),
        compile_available=compile_ok,
        compile_unavailable_reason=compile_why,
        cuda_version=getattr(torch.version, "cuda", None),
    )
