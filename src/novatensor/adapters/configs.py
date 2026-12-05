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
from typing import TYPE_CHECKING, Any, Callable, Sequence

from novatensor.adapters import checkpointing, layout
from novatensor.adapters.amp import AmpCandidate, candidates_for
from novatensor.capabilities import Capabilities

if TYPE_CHECKING:  # annotations only; equivalence is imported where it is used
    from novatensor.adapters.equivalence import ReferenceGradients
    from novatensor.policy import EquivalenceCheck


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
    #: Wrap compatible multi-layer submodules with activation checkpointing.
    activation_checkpointing: bool = False

    @property
    def name(self) -> str:
        parts = []
        if self.amp is not None:
            parts.append(self.amp.name)
        if self.channels_last:
            parts.append("channels_last")
        if self.cudnn_benchmark:
            parts.append("cudnn.benchmark")
        if self.activation_checkpointing:
            parts.append("activation_checkpointing")
        return " + ".join(parts) if parts else "fp32 baseline"

    @property
    def is_baseline(self) -> bool:
        return (
            self.amp is None
            and not self.channels_last
            and not self.cudnn_benchmark
            and not self.activation_checkpointing
        )

    @property
    def equiv_scale(self) -> float:
        return self.amp.equiv_scale if self.amp is not None else 1.0

    @property
    def deviation_floor(self) -> float:
        """Smallest gradient deviation this combination could achieve.

        Assumes float32 convolutions; see :meth:`floor_for` for GPUs that run them
        in TF32.
        """
        return self.floor_for(tf32_convolutions=False)

    def floor_for(self, *, tf32_convolutions: bool) -> float:
        """The deviation floor, given whether cuDNN convolutions run in TF32.

        The coarsest component sets the floor: reordering float32 reductions
        contributes round-off at 2**-23, which is swamped by any reduced
        precision, so a combination is judged by whichever is looser.

        A layout change reorders the convolution's reductions, so with TF32
        convolutions it deviates at TF32 round-off (2**-11), not float32's. Only
        `channels_last` gets that: `cudnn.benchmark` picks another algorithm under
        the same TF32 setting as the baseline and measured ~1e-7.
        """
        floors = []
        if self.channels_last:
            floors.append(
                layout.TF32_REORDER_FLOOR if tf32_convolutions
                else layout.FP32_REORDER_FLOOR
            )
        elif self.cudnn_benchmark:
            # cuDNN autotuning can select a different algorithm, which accumulates
            # in a different order -- float32 round-off.
            floors.append(layout.FP32_REORDER_FLOOR)
        if self.amp is not None:
            floors.append(self.amp.deviation_floor)
        return max(floors) if floors else 0.0

    def make_scaler(self, device_type: str) -> Any | None:
        return self.amp.make_scaler(device_type) if self.amp is not None else None


def enumerate_configs(
    caps: Capabilities,
    model: Any,
    *,
    include_cudnn_benchmark: bool = True,
    include_checkpointing: bool = False,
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
    ckpt_ok = include_checkpointing and checkpointing.inspect_model(model).applicable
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

    if ckpt_ok:
        configs.append(TrainingConfig(activation_checkpointing=True))
        if cl_ok:
            configs.append(
                TrainingConfig(channels_last=True, activation_checkpointing=True)
            )
        for a in amps:
            configs.append(TrainingConfig(amp=a, activation_checkpointing=True))
            if cl_ok:
                configs.append(
                    TrainingConfig(
                        amp=a, channels_last=True, activation_checkpointing=True
                    )
                )
    return configs


def apply_globals(config: TrainingConfig) -> None:
    """Turn on the process-wide flags a config asks for; never turn one off.

    A config's ``cudnn_benchmark=False`` means "this candidate does not enable
    it", not "force it off". The user's own setting is the baseline everything is
    judged against, so a candidate that silently disabled a flag the user had
    enabled would be compared with an original running a different cuDNN
    configuration, and would credit or blame the wrong change.

    Must be called inside a `timing.preserved` block, which snapshots and
    restores these flags -- they are global, so a leak would silently change
    every later trial and the user's own training afterwards.
    """
    import torch

    if config.cudnn_benchmark:
        torch.backends.cudnn.benchmark = True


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
    use_ckpt_guard = bool(getattr(config, "activation_checkpointing", False))

    def _run_backward(target_loss: Any) -> None:
        if use_ckpt_guard:
            with checkpointing.checkpoint_warning_guard():
                target_loss.backward()
        else:
            target_loss.backward()

    def step(batch: Any) -> Any:
        x, y = batch
        if config.channels_last:
            x = layout.apply_to_input(x)

        optimizer.zero_grad(set_to_none=True)

        if dtype is None:
            loss = loss_fn(model(x), y)
            _run_backward(loss * manual_scale if manual_scale != 1.0 else loss)
            if not backward_only:
                optimizer.step()
            return loss

        with torch.autocast(device_type=device_type, dtype=dtype):
            loss = loss_fn(model(x), y)

        if scaler is None:
            _run_backward(loss * manual_scale if manual_scale != 1.0 else loss)
            if not backward_only:
                optimizer.step()
        else:
            _run_backward(scaler.scale(loss))
            if not backward_only:
                scaler.step(optimizer)
                scaler.update()
        return loss

    return step


def indexed(step: Callable[[Any], Any], batches: list[Any]) -> Callable[[int], Any]:
    """Adapt a batch-taking step to the index-taking form `probe_steps` wants."""
    return lambda i: step(batches[i % len(batches)])


# ---- judging a candidate against the untouched original -----------------------
#
# These live here, not in `equivalence`, because they need `TrainingConfig`,
# `make_step` and `apply_globals`, and `equivalence` is deliberately ignorant of
# all three: it compares whatever step functions it is handed. `equivalence` is
# imported inside each function, which keeps the import graph one-way
# (configs -> equivalence -> policy) and lets tests substitute its functions.
#
# `tune()` and the trial scripts all call these two functions. They were once
# written out separately in each place, and the same mistake -- applying the
# candidate's flags before building the reference -- was made in every copy.


def capture_original(
    model,
    optimizer,
    loss_fn: Callable[[Any, Any], Any],
    device: Any,
    batches: Sequence[Any],
    *,
    warmup_steps: int = 0,
    warmup_batches: Sequence[Any] | None = None,
) -> "ReferenceGradients":
    """Capture the untouched original configuration's gradients, once.

    Call this before any candidate has applied a flag or changed the model's
    layout: the original runs in whatever state the caller left things.

    ``warmup_steps`` full training steps (default none) run first, cycling
    through ``warmup_batches`` (default ``batches``), so the reference is taken
    from weights that have left random initialisation. They move the weights, and
    the reference is captured from that moved state, so a caller that warms up
    must wrap the call in ``preserved`` to get its model back. With no warmup the
    model is returned exactly as found, even if a step raises.
    """
    from novatensor.adapters import equivalence

    plain = TrainingConfig()
    if warmup_steps:
        pool = batches if warmup_batches is None else warmup_batches
        warm = make_step(model, optimizer, loss_fn, device, plain)
        for i in range(warmup_steps):
            warm(pool[i % len(pool)])
    return equivalence.capture_reference(
        model, optimizer, batches,
        reference_step=make_step(
            model, optimizer, loss_fn, device, plain, backward_only=True
        ),
    )


def _cudnn_runs_tf32(device: Any) -> bool:
    """Whether cuDNN convolutions on ``device`` would run in TF32.

    That needs a CUDA device of compute capability 8.0+ and `cudnn.allow_tf32`
    (on by default). Read, never changed: it is the user's setting. Any doubt --
    a torch without the flag, a failing driver query -- answers False, which keeps
    the stricter float32 floor.
    """
    import torch

    if str(getattr(device, "type", device)).split(":")[0] != "cuda":
        return False
    try:
        if not getattr(torch.backends.cudnn, "allow_tf32", False):
            return False
        return torch.cuda.get_device_capability(device)[0] >= 8
    except Exception:  # noqa: BLE001 - uncertainty must not loosen a check
        return False


def compare_candidate(
    model,
    optimizer,
    loss_fn: Callable[[Any, Any], Any],
    device: Any,
    config: TrainingConfig,
    reference: "ReferenceGradients",
) -> "EquivalenceCheck":
    """Compare ``config`` with the original captured by :func:`capture_original`.

    The original state is restored in full before every batch, and only then are
    the candidate's process-wide flags and layout applied, so nothing a candidate
    does can reach the reference or the next candidate. The original is restored
    again afterwards, even if the candidate raises.
    """
    from novatensor.adapters import equivalence

    def configure() -> None:
        apply_globals(config)
        if config.channels_last:
            layout.apply_to_model(model)
        if config.activation_checkpointing:
            checkpointing.apply_to_model(model)

    return equivalence.compare_to_reference(
        model, optimizer, reference,
        candidate_step=make_step(
            model, optimizer, loss_fn, device, config,
            backward_only=True, manual_scale=config.equiv_scale,
        ),
        configure=configure,
        grad_scale=config.equiv_scale,
        deviation_floor=config.floor_for(
            tf32_convolutions=_cudnn_runs_tf32(device)
        ),
    )
