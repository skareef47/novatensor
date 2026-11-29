"""Tests for batch-size throughput comparison.

Torch-free: the comparison and the advice are plain data, and only the trial
itself touches torch.
"""

from __future__ import annotations

import numpy as np
import pytest

from novatensor.measure import (
    BatchResult,
    candidate_sizes,
    summarize_batch_search,
)


def blocks(ms, n=12, jitter=0.01, seed=0):
    rng = np.random.default_rng(seed)
    return tuple((ms / 1000) * np.exp(rng.normal(0, jitter, n)))


def result(size, ms, gb=0.3, **kw):
    return BatchResult(
        batch_size=size, step_times_s=blocks(ms, seed=size),
        peak_vram_bytes=int(gb * 1024**3), **kw
    )


# --- the metric must be per sample, not per step -------------------------

def test_larger_batches_are_not_penalised_for_longer_steps():
    """The error that reusing per-step machinery would cause.

    A batch of 256 taking 68 ms per step is faster per sample than a batch of
    128 taking 35.4 ms. Compared on step time, the larger batch looks almost
    twice as slow.
    """
    small = result(128, 35.4)
    large = result(256, 68.0)
    assert large.step_times_s[0] > small.step_times_s[0]      # slower per step
    assert large.samples_per_second > small.samples_per_second  # faster per sample


def test_samples_per_second_is_robust_to_a_spike():
    r = BatchResult(batch_size=64, step_times_s=(0.02,) * 11 + (0.5,))
    assert r.samples_per_second == pytest.approx(3200, rel=0.01)


def test_out_of_memory_results_are_not_usable_but_are_retained():
    r = BatchResult(batch_size=1024, step_times_s=(), out_of_memory=True)
    assert not r.ok
    assert r.samples_per_second == 0.0


# --- selection is significance-gated ------------------------------------

def test_a_marginal_throughput_gain_is_rejected():
    """Without a gate the largest batch that fits almost always 'wins' by noise."""
    finding = summarize_batch_search(128, [
        result(128, 35.4), result(256, 68.0),  # ~3% better per sample
    ])
    assert finding.best == 128
    assert not finding.worth_changing
    assert "already at or near" in finding.describe()


def test_a_real_throughput_gain_is_accepted():
    finding = summarize_batch_search(32, [
        result(32, 12.0), result(128, 35.4),  # ~1.36x better per sample
    ])
    assert finding.best == 128
    assert finding.worth_changing
    assert finding.speedup > 1.3


def test_oom_sizes_are_reported_not_hidden():
    finding = summarize_batch_search(128, [
        result(128, 35.4),
        BatchResult(512, (), out_of_memory=True),
        BatchResult(1024, (), out_of_memory=True),
    ])
    assert "out of memory at 512, 1024" in finding.notes[0]
    assert "out of memory" in finding.describe()


def test_unmeasurable_current_size_is_refused():
    """With no baseline there is nothing to compare against."""
    finding = summarize_batch_search(128, [result(64, 20.0)])
    assert finding.best == 128
    assert not finding.worth_changing
    assert any("nothing to compare" in n for n in finding.notes)


# --- the semantic warning, and its direction ----------------------------

def test_larger_batch_means_fewer_updates():
    """Direction matters: this advice could wreck a training run if inverted.

    An earlier version branched the wrong way and told the user that halving
    the batch size reduced the number of updates. No timing measurement can
    catch that -- the throughput figures were correct and only the prose wrong.
    """
    finding = summarize_batch_search(32, [result(32, 12.0), result(128, 35.4)])
    warning = finding.semantic_warning
    assert "divides the number of optimizer updates" in warning
    assert "scale the learning rate up" in warning


def test_smaller_batch_means_more_updates():
    finding = summarize_batch_search(128, [result(128, 40.0), result(32, 8.0)])
    assert finding.best == 32
    warning = finding.semantic_warning
    assert "multiplies the number of optimizer updates" in warning
    assert "scale the learning rate down" in warning


def test_no_warning_when_nothing_should_change():
    finding = summarize_batch_search(128, [result(128, 35.4)])
    assert finding.semantic_warning == ""


def test_warning_explains_why_it_is_not_applied():
    finding = summarize_batch_search(32, [result(32, 12.0), result(128, 35.4)])
    w = finding.semantic_warning
    assert "not a transparent optimization" in w
    assert "gradient noise scale" in w
    assert "reports this rather than applying it" in w


# --- the search ladder --------------------------------------------------

def test_ladder_spans_both_directions_geometrically():
    assert candidate_sizes(128) == [32, 64, 128, 256, 512, 1024]
    assert candidate_sizes(32) == [8, 16, 32, 64, 128, 256]


def test_ladder_respects_a_minimum():
    assert min(candidate_sizes(4, min_size=2)) >= 2


def test_ladder_rejects_a_nonsensical_current_size():
    with pytest.raises(ValueError):
        candidate_sizes(0)


# --- "could not tell" is not "nothing better" ---------------------------

def test_too_few_blocks_yields_no_verdict_rather_than_false_confidence():
    """The integration bug this distinction exists for.

    The batch trial collected 8 timing blocks while `compare` requires 10
    samples, so every comparison returned UNRELIABLE, nothing could be
    selected, and the search reported the current batch size as optimal -- while
    a measured size was 18% faster. Both components were individually correct;
    the seam between them turned "could not judge" into "nothing is better".
    """
    few = [
        BatchResult(128, blocks(19.6, n=8, seed=1)),
        BatchResult(1024, blocks(134.0, n=8, seed=2)),
    ]
    finding = summarize_batch_search(128, few)

    assert finding.unreliable == (1024,)
    assert not finding.could_compare
    assert not finding.worth_changing
    assert "no verdict" in finding.describe()
    assert "says nothing about whether a better one exists" in finding.describe()
    assert any("more timing blocks" in n for n in finding.notes)


def test_enough_blocks_finds_the_faster_size():
    """The same data with 12 blocks resolves, and 1024 wins."""
    many = [
        BatchResult(128, blocks(19.6, n=12, seed=1)),
        BatchResult(1024, blocks(134.0, n=12, seed=2)),
    ]
    finding = summarize_batch_search(128, many)

    assert finding.unreliable == ()
    assert finding.could_compare
    assert finding.best == 1024
    assert finding.speedup == pytest.approx(1.18, abs=0.02)


def test_a_genuine_no_better_option_is_stated_differently():
    """When candidates *were* judged and none won, say so plainly."""
    finding = summarize_batch_search(128, [
        result(128, 35.4), result(256, 68.0),
    ])
    assert finding.could_compare
    assert "already at or near" in finding.describe()
    assert "no verdict" not in finding.describe()


def test_partially_unreliable_results_still_allow_a_verdict():
    mixed = [
        BatchResult(128, blocks(19.6, n=12, seed=1)),
        BatchResult(512, blocks(70.0, n=8, seed=3)),   # too few blocks
        BatchResult(1024, blocks(134.0, n=12, seed=2)),
    ]
    finding = summarize_batch_search(128, mixed)
    assert finding.unreliable == (512,)
    assert finding.could_compare
    assert finding.best == 1024
