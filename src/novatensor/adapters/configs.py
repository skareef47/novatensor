"""Combinations of optimizations, and the training step they produce.

Once there is more than one optimization, candidates stop being a list and
become a lattice: mixed precision and channels_last are not alternatives, they
compose, and the combination can be worth more than either alone. This module
represents a point in that lattice and builds the training step it implies.

Keeping combination explicit matters for honesty. Measuring A, measuring B, and
multiplying their speedups is a guess -- optimizations interact, sometimes
negatively. Enumerating the combinations and measuring each one costs more GPU
time and tells the truth.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from novatensor.adapters import layout
from novatensor.adapters.amp import AmpCandidate, candidates_for
from novatensor.capabilities import Capabilities


@dataclass(frozen=True)
class TrainingConfig:
    """One combination of optimizations to evaluate."""

    amp: AmpCandidate | None = None
    channels_last: bool = False
    #: torch.backends.cudnn.benchmark. Off by default in PyTorch, which means
    #: cuDNN picks a convolution algorithm from a heuristic rather than timing
    #: the candidates. The heuristic can choose badly for unusual
    #: layout/precision combinations, and when it does the cost is large.
    cudnn_benchmark: bool = False

    @property
    def name(self) -> str:
        parts = []
        if self.amp is not None:
            parts.append(self.amp.name)
        if self.channels_last:
            parts.append("channels_last")
        if self.cudnn_benchmark:
            parts.append("cudnn.benchmark")
        return " + ".join(parts) if parts else "fp32 baseline"

    @property
    def is_baseline(self) -> bool:
        return (
            self.amp is None
            and not self.channels_last
            and not self.cudnn_benchmark
        )

    @property
    def equiv_scale(self) -> float:
        return self.amp.equiv_scale if self.amp is not None else 1.0

    @property
    def deviation_floor(self) -> float:
        """Smallest gradient deviation this combination could achieve.

        The coarsest component sets the floor: reordering float32 reductions
        contributes round-off at 2**-23, which is swamped by any reduced
        precision, so a combination is judged by whichever is looser.
        """
        # cuDNN autotuning can select a different algorithm, which accumulates
        # in a different order -- float32 round-off, same as a layout change.
        floors = (
            [layout.FP32_REORDER_FLOOR]
            if (self.channels_last or self.cudnn_benchmark)
            else []
        )
        if self.amp is not None:
            floors.append(self.amp.deviation_floor)
        return max(floors) if floors else 0.0

    def make_scaler(self, device_type: str) -> Any | None:
        return self.amp.make_scaler(device_type) if self.amp is not None else None


def enumerate_configs(
    caps: Capabilities, model: Any, *, include_cudnn_benchmark: bool = True
) -> list[TrainingConfig]:
    """Which combinations are worth measuring on this machine and model.

    Every component is offered alone as well as combined. This is not
    thoroughness for its own sake: measured on an RTX 3050, channels_last alone
    was 0.262x (badly slower) while bf16 + channels_last was 1.894x, the best
    configuration available. Multiplying the separately-measured speedups would
    have predicted 0.42x and discarded the winner. channels_last is not an
    independent speedup but a precondition -- NHWC exists to feed tensor-core
    kernels, and without reduced precision there are none to feed.

    Interactions like that cannot be inferred, only measured, which is why the
    lattice is enumerated rather than composed.
    """
    amps = candidates_for(caps)
    cl_ok = layout.inspect_model(model).applicable and caps.is_cuda
    bench_options = (
        (False, True) if (include_cudnn_benchmark and caps.cudnn_available)
        else (False,)
    )

    configs: list[TrainingConfig] = []
    for bench in bench_options:
        if bench:
            configs.append(TrainingConfig(cudnn_benchmark=True))
        if cl_ok:
            configs.append(
                TrainingConfig(channels_last=True, cudnn_benchmark=bench)
            )
        for a in amps:
            configs.append(TrainingConfig(amp=a, cudnn_benchmark=bench))
            if cl_ok:
                configs.append(
                    TrainingConfig(
                        amp=a, channels_last=True, cudnn_benchmark=bench
                    )
                )
    return configs


def apply_globals(config: TrainingConfig) -> None:
    """Set the process-wide flags a config needs.

    Must be called inside a `timing.preserved` block, which snapshots and
    restores these flags -- they are global, so a leak would silently change
    every later trial and the user's own training afterwards.
    """
    import torch

    torch.backends.cudnn.benchmark = config.cudnn_benchmark


def make_step(
    model,
    optimizer,
    loss_fn: Callable[[Any, Any], Any],
    device: Any,
    config: TrainingConfig,
    *,
    scaler: Any | None = None,
    backward_only: bool = False,
    manual_scale: float = 1.0,
) -> Callable[[Any], Any]:
    """Build a closure performing one training step under ``config``.

    The model must already have been converted by the caller if
    ``config.channels_last`` is set; this function converts the *inputs* only.
    Separating the two is deliberate: the model conversion is a one-off that
    belongs outside any timed region, while input conversion happens per step
    and must be inside it, since the user's loop would pay that cost too.
    """
    import torch

    device_type = device.type if hasattr(device, "type") else str(device)
    dtype = config.amp.dtype() if config.amp is not None else None

    def step(batch: Any) -> Any:
        x, y = batch
        if config.channels_last:
            x = layout.apply_to_input(x)

        optimizer.zero_grad(set_to_none=True)

        if dtype is None:
            loss = loss_fn(model(x), y)
            (loss * manual_scale if manual_scale != 1.0 else loss).backward()
            if not backward_only:
                optimizer.step()
            return loss

        with torch.autocast(device_type=device_type, dtype=dtype):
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


def indexed(step: Callable[[Any], Any], batches: list[Any]) -> Callable[[int], Any]:
    """Adapt a batch-taking step to the index-taking form `probe_steps` wants."""
    return lambda i: step(batches[i % len(batches)])
