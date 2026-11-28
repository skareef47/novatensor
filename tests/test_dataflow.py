"""Tests for DataLoader specification and candidate generation.

Torch-free: the spec logic is plain data, and only `rebuild` and `time_fetches`
touch torch.
"""

from __future__ import annotations

import pytest

from novatensor.adapters.dataflow import LoaderSpec, candidate_specs
from novatensor.capabilities import Capabilities


def caps(os_name="Windows", cpus=16, cuda=True):
    return Capabilities(
        torch_version="2.4.1+cu124",
        device_type="cuda" if cuda else "cpu",
        device_name="RTX 3050" if cuda else "cpu",
        compute_capability=(8, 6) if cuda else None,
        total_vram_bytes=4 * 1024**3 if cuda else 0,
        cpu_count=cpus, os_name=os_name,
        supports_fp16=cuda, supports_bf16=cuda, supports_tf32=cuda,
        cudnn_available=cuda, compile_available=False,
    )


DEFAULT = LoaderSpec(num_workers=0, pin_memory=False)


# --- the kwargs contract --------------------------------------------------

def test_worker_only_options_are_omitted_without_workers():
    """persistent_workers and prefetch_factor are illegal with num_workers=0.

    Passing them as False/None is rejected outright by some torch versions, so
    they are left out rather than passed as falsy values.
    """
    k = LoaderSpec(0, True).kwargs()
    assert k == {"num_workers": 0, "pin_memory": True}
    assert "persistent_workers" not in k
    assert "prefetch_factor" not in k


def test_worker_options_are_included_with_workers():
    k = LoaderSpec(2, True, persistent_workers=True, prefetch_factor=2).kwargs()
    assert k["num_workers"] == 2
    assert k["persistent_workers"] is True
    assert k["prefetch_factor"] == 2


# --- Windows differs, and the search reflects it --------------------------

def test_windows_searches_a_shorter_worker_range():
    """Spawn makes workers expensive, so the optimum is lower than on Linux.

    Searching the same range on both would spend most of a Windows budget on
    configurations that cannot win, and copying Linux advice is exactly the
    mistake this package exists to avoid.
    """
    win = {s.num_workers for s in candidate_specs(caps("Windows"), DEFAULT)}
    lin = {s.num_workers for s in candidate_specs(caps("Linux"), DEFAULT)}
    assert max(win) < max(lin)
    assert 8 in lin and 8 not in win


def test_persistent_workers_is_always_on_when_workers_are_used():
    """Not searched over: on Windows it is close to mandatory, elsewhere free.

    Without it the full spawn cost is paid again at every epoch boundary.
    """
    for spec in candidate_specs(caps("Windows"), DEFAULT):
        assert spec.persistent_workers == (spec.num_workers > 0)


def test_worker_counts_never_exceed_cpu_count():
    for spec in candidate_specs(caps("Linux", cpus=2), DEFAULT):
        assert spec.num_workers <= 2


def test_pinning_is_not_offered_without_a_device():
    """Pinned host memory exists to speed transfers; with no device there are none."""
    for spec in candidate_specs(caps("Linux", cuda=False), DEFAULT):
        assert spec.pin_memory is False


# --- search hygiene -------------------------------------------------------

def test_the_current_configuration_is_not_re_measured():
    """It is the baseline, so measuring it again as a candidate wastes a trial."""
    specs = candidate_specs(caps(), DEFAULT)
    assert DEFAULT not in specs
    assert len(specs) >= 4


def test_candidates_are_unique():
    specs = candidate_specs(caps(), DEFAULT)
    assert len(specs) == len(set(specs))


def test_names_are_readable():
    assert LoaderSpec(0, False).name == "workers=0"
    assert LoaderSpec(0, True).name == "workers=0, pin_memory"
    assert LoaderSpec(4, True, True, 2).name == (
        "workers=4, pin_memory, persistent, prefetch=2"
    )
