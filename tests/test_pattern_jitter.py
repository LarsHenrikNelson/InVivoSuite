"""Tests for the pattern-jitter null (``PatternJitterNull``).

Phase 4 of roadmap/structure-aware-surrogates.md: exactness of the sampler
(brute-force enumeration), invariants of both anchors, then STTC level/power
sims for the question the null exists for: do bursts co-occur beyond a shared
slow rate?
"""

import itertools
import warnings

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter1d

from invivosuite.functions import surrogates
from invivosuite.functions.spike_functions.sttc_methods import (
    IntervalJitterNull,
    PatternJitterNull,
    sttc_significance,
    sttc_surrogate_dist,
    surrogate_support,
)
from invivosuite.functions.surrogates.pattern import _pattern_chunk, pattern_prep

START, STOP = 0.0, 100.0
HISTORY = 0.02


def _bursts(rng, onsets):
    """Five spikes ~4 ms apart at every onset."""
    trains = [o + np.cumsum(rng.uniform(0.5, 1.5, 5) * 0.004) for o in onsets]
    times = np.sort(np.concatenate(trains))
    return times[(times >= START) & (times <= STOP)]


def _onsets(rng, rate):
    return np.sort(rng.uniform(START, STOP, rng.poisson(rate * STOP)))


def _slow_onsets(rng, slow, rate):
    """Onsets of a Poisson process following ``slow`` (10 ms bins)."""
    counts = rng.poisson(slow / slow.mean() * rate * 0.01)
    bins = np.repeat(np.arange(counts.size), counts)
    return (bins + rng.random(bins.size)) * 0.01


def _rejections(pairs, null, dt, seed):
    rng = np.random.default_rng(seed)
    count = 0
    for x, y in pairs:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = sttc_significance(
                x, y, dt=dt, start=START, stop=STOP, null=null,
                max_reps=2000, min_reps=50, rng=int(rng.integers(10**9)),
            )
        count += res.decision == "reject"
    return count


def _runs(times, history=HISTORY):
    """First and last spike index of every run."""
    breaks = np.flatnonzero(np.diff(times) > history)
    return np.r_[0, breaks + 1], np.r_[breaks, times.size - 1]


# ------------------------------------------------------------- dispatch


def test_history_is_required_and_parameters_are_validated():
    t = np.array([1.0, 2.0, 3.0])
    kwargs: dict = {"default_jitter_window": 0.1}
    for null in ("pattern_jitter", PatternJitterNull()):
        with pytest.raises(ValueError, match="needs history"):
            surrogates.prepare_null(t, t, START, STOP, null, **kwargs)
    with pytest.raises(ValueError, match="needs width"):
        surrogates.prepare_null(t, t, START, STOP, PatternJitterNull(0.1))
    for bad, match in (
        (PatternJitterNull(history=-1.0), "history"),
        (PatternJitterNull(history=np.inf), "history"),
        (PatternJitterNull(history=0.1, width=0.0), "width"),
        (PatternJitterNull(history=0.1, width=np.inf), "width"),
        (PatternJitterNull(history=0.1, anchor="x"), "anchor"),  # ty: ignore[invalid-argument-type]
    ):
        with pytest.raises(ValueError, match=match):
            surrogates.prepare_null(t, t, START, STOP, bad, **kwargs)


def test_default_width_is_four_dt():
    rng = np.random.default_rng(1)
    x, y = _bursts(rng, _onsets(rng, 1.0)), _bursts(rng, _onsets(rng, 1.0))
    a, b = (
        sttc_surrogate_dist(
            x, y, dt=0.025, start=START, stop=STOP, null=null, reps=20, rng=2
        )
        for null in (PatternJitterNull(HISTORY), PatternJitterNull(HISTORY, 0.1))
    )
    np.testing.assert_array_equal(a, b)


# ------------------------------------------------------------ exactness


@pytest.mark.parametrize("anchor", ["onset", "spike"])
def test_draws_are_uniform_over_all_admissible_configurations(anchor):
    # integer lattice (step 1): runs {2, 3}, {7}, {9, 11}, {15} for history 1.5
    # and 2 respectively, bins of 6, window end truncating the last bin
    times = np.array([2.0, 3.0, 7.0, 9.0, 11.0, 15.0])
    stop, width, history = 16.0, 6.0, 2.0
    first, last = _runs(times, history)
    bins = times // width
    allowed = set()
    for shift in itertools.product(range(-5, 6), repeat=first.size):
        cand = times + np.repeat(shift, last - first + 1)
        if cand[0] < 0 or cand[-1] > stop:
            continue
        if np.any(cand[first[1:]] - cand[last[:-1]] <= history):
            continue
        keep = first if anchor == "onset" else np.arange(times.size)
        if np.array_equal(cand[keep] // width, bins[keep]):
            allowed.add(tuple(cand))
    assert len(allowed) > 20
    assert tuple(times) in allowed

    prep = pattern_prep(times, 0.0, stop, history, width, anchor, steps=6)
    assert round(np.exp(prep.log_count)) == len(allowed)
    rows = 400 * len(allowed)
    mat = _pattern_chunk(rows, prep, 0.0, stop, np.random.default_rng(3))
    seen, counts = np.unique(mat, axis=0, return_counts=True)
    assert {tuple(row) for row in seen} == allowed
    chi2 = np.sum((counts - 400.0) ** 2 / 400.0)
    dof = len(allowed) - 1
    assert abs(chi2 - dof) < 4 * np.sqrt(2 * dof)


def test_zero_history_matches_interval_jitter():
    # same null up to the lattice: compare mean and spread of the STTC null
    rng = np.random.default_rng(5)
    x, y = _onsets(rng, 5.0), _onsets(rng, 5.0)
    a, b = (
        sttc_surrogate_dist(
            x, y, dt=0.02, start=START, stop=STOP, null=null, reps=4000, rng=6
        )
        for null in (PatternJitterNull(0.0, 0.3), IntervalJitterNull(0.3))
    )
    assert abs(a.mean() - b.mean()) < 4 * np.hypot(a.std(), b.std()) / np.sqrt(4000)
    assert a.std() == pytest.approx(b.std(), rel=0.06)


# ----------------------------------------------------------- invariants


@pytest.mark.parametrize("anchor", ["onset", "spike"])
@pytest.mark.parametrize("start, unit", [(0.0, 1.0), (-7.3, 1.0), (0.0, 30000.0)])
def test_invariants(anchor, start, unit):
    rng = np.random.default_rng(7)
    times = np.r_[0.0, _bursts(rng, _onsets(rng, 2.0)), _onsets(rng, 1.0), STOP]
    times = (np.sort(times) + start) * unit
    lo, hi, history, width = (
        v * unit for v in (start, start + STOP, HISTORY, 0.13)
    )
    prep = pattern_prep(times, lo, hi, history, width, anchor)
    mat = _pattern_chunk(200, prep, lo, hi, np.random.default_rng(8))
    tol = 1e-9 * unit
    first, last = _runs(times, history)
    assert mat.shape == (200, times.size)
    assert mat.min() >= lo and mat.max() <= hi
    gaps, observed = np.diff(mat, axis=1), np.diff(times)
    short = observed <= history
    assert np.all(gaps >= 0)
    np.testing.assert_allclose(gaps[:, short], np.tile(observed[short], (200, 1)), atol=tol)
    assert np.all(gaps[:, ~short] > history - tol)
    keep = first if anchor == "onset" else np.arange(times.size)
    left = lo + np.minimum((times[keep] - lo) // width, (hi - lo) // width) * width
    assert np.all(mat[:, keep] >= left - tol)
    assert np.all(mat[:, keep] < left + width + tol)
    # the runs do move
    assert np.mean(np.std(mat[:, first], axis=0)) > 0.1 * width


def test_frozen_train_is_reported_by_the_support():
    # every ISI of a regular train is below history: one immovable-shape run
    regular = np.arange(0.0, STOP, 0.05)
    support = surrogate_support(
        regular, regular, dt=0.005, start=START, stop=STOP,
        null=PatternJitterNull(history=0.1),
    )
    assert 1 <= support <= 200**2
    rng = np.random.default_rng(9)
    x = _bursts(rng, _onsets(rng, 1.0))
    assert surrogate_support(
        x, x, dt=0.005, start=START, stop=STOP, null=PatternJitterNull(HISTORY)
    ) == np.inf


# ---------------------------------------------------------- level/power


@pytest.mark.parametrize("anchor", ["onset", "spike"])
def test_level_on_bursts_with_shared_slow_rate(anchor):
    # independent given a shared slow rate: interval jitter scatters the
    # bursts and rejects, pattern jitter must not
    rng = np.random.default_rng(10)
    pairs = []
    for _ in range(40):
        noise = gaussian_filter1d(rng.normal(size=int(STOP * 100)), 200)
        slow = np.exp(0.8 * noise / noise.std())
        pairs.append(
            tuple(_bursts(rng, _slow_onsets(rng, slow, 2.0)) for _ in range(2))
        )
    null = PatternJitterNull(HISTORY, anchor=anchor)
    assert _rejections(pairs, null, 0.025, seed=11) <= 7  # expected 2
    if anchor == "onset":
        assert _rejections(pairs[:20], "interval_jitter", 0.025, seed=12) >= 14


def test_detects_co_timed_bursts_where_isi_bounded_nulls_are_blind():
    rng = np.random.default_rng(13)
    pairs = []
    for _ in range(12):
        shared, own_x, own_y = (_onsets(rng, r) for r in (0.7, 1.3, 1.3))
        lag = rng.uniform(-0.02, 0.02, shared.size)
        pairs.append(
            (
                _bursts(rng, np.r_[shared, own_x]),
                _bursts(rng, np.r_[shared + lag, own_y]),
            )
        )
    for dt in (0.025, 0.075):
        assert _rejections(pairs, PatternJitterNull(HISTORY), dt, seed=14) >= 11
        assert _rejections(pairs, "adaptive_dither", dt, seed=15) <= 2
