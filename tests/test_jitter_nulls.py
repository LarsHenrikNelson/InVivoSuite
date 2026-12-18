"""Tests for the structure-aware jitter nulls (interval jitter, adaptive dither).

Phase 1 of roadmap/structure-aware-surrogates.md: generation invariants on
the generic stream, then STTC level/power sims, including the burst flagship
(co-timed bursts with independent fine timing must not be flagged by the
ISI-adaptive null, while rate-only nulls flag them).
"""

import warnings

import numpy as np
import pytest

from invivosuite.functions import surrogates
from invivosuite.functions.spike_functions.sttc_methods import (
    AdaptiveDitherNull,
    IntervalJitterNull,
    JitterNull,
    sttc,
    sttc_significance,
    sttc_surrogate_dist,
    surrogate_p_value,
    surrogate_support,
)
from invivosuite.functions.spike_functions.synthetic_spike_train import (
    gen_spike_train,
)

START, STOP = 0.0, 100.0
DT = 0.005


def _bursty(rng, onsets=None, burst_rate=2.0, n_in=5, isi_in=0.004):
    """Bursts of ~n_in spikes, ~isi_in apart, at Poisson (or given) onsets."""
    if onsets is None:
        onsets = gen_spike_train(STOP, burst_rate, rng=int(rng.integers(10**9)))
    bursts = []
    for onset in onsets:
        k = int(rng.integers(n_in - 1, n_in + 2))
        bursts.append(onset + np.cumsum(rng.uniform(0.5, 1.5, k) * isi_in) - isi_in)
    times = np.sort(np.concatenate(bursts))
    return times[(times >= START) & (times < STOP)]


def _draw(t1, t2, null, rows=50, seed=1):
    prep = surrogates.prepare_null(
        t1, t2, START, STOP, null, default_jitter_window=4 * DT
    )
    return prep, surrogates.SurrogateStream(prep, seed).draw(rows)


def _decisions(pairs, null, seed):
    rng = np.random.default_rng(seed)
    rejects = 0
    for x, y in pairs:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # nan surrogates on sparse pairs
            res = sttc_significance(
                x, y, dt=DT, start=START, stop=STOP, null=null,
                max_reps=2000, min_reps=50, rng=int(rng.integers(10**9)),
            )
        rejects += res.decision == "reject"
    return rejects


# ------------------------------------------------------------- dispatch


@pytest.mark.parametrize(
    "name, config",
    [
        ("interval_jitter", IntervalJitterNull()),
        ("adaptive_dither", AdaptiveDitherNull()),
    ],
)
def test_names_and_configs_agree(name, config):
    rng = np.random.default_rng(3)
    t1, t2 = _bursty(rng), _bursty(rng)
    assert isinstance(surrogates.as_null_model(name), type(config))
    a = sttc_surrogate_dist(
        t1, t2, dt=DT, start=START, stop=STOP, null=name, reps=15, rng=9
    )
    b = sttc_surrogate_dist(
        t1, t2, dt=DT, start=START, stop=STOP, null=config, reps=15, rng=9
    )
    np.testing.assert_array_equal(a, b)
    assert surrogate_support(
        t1, t2, dt=DT, start=START, stop=STOP, null=name
    ) == np.inf


def test_interval_jitter_default_width_is_four_dt():
    rng = np.random.default_rng(4)
    t1, t2 = _bursty(rng), _bursty(rng)
    a = sttc_surrogate_dist(
        t1, t2, dt=DT, start=START, stop=STOP, null="interval_jitter",
        reps=20, rng=5,
    )
    b = sttc_surrogate_dist(
        t1, t2, dt=DT, start=START, stop=STOP,
        null=IntervalJitterNull(width=4 * DT), reps=20, rng=5,
    )
    np.testing.assert_array_equal(a, b)


def test_interval_jitter_validates_width():
    t = np.array([1.0, 2.0, 3.0])
    with pytest.raises(ValueError, match="needs width"):
        surrogates.prepare_null(t, t, START, STOP, "interval_jitter")
    for width in (0.0, -1.0):
        with pytest.raises(ValueError, match="positive"):
            surrogates.prepare_null(
                t, t, START, STOP, IntervalJitterNull(width=width)
            )
    with pytest.raises(TypeError):
        IntervalJitterNull(window=0.1)  # ty: ignore[unknown-argument]
    with pytest.raises(TypeError):
        AdaptiveDitherNull(width=0.1)  # ty: ignore[unknown-argument]


def test_configs_reexported_from_one_place():
    assert surrogates.IntervalJitterNull is IntervalJitterNull
    assert surrogates.AdaptiveDitherNull is AdaptiveDitherNull
    assert surrogates.jitter.AdaptiveDitherNull is AdaptiveDitherNull


# ----------------------------------------------------------- invariants


def test_interval_jitter_preserves_bin_counts():
    rng = np.random.default_rng(6)
    width = 0.3
    t1 = _bursty(rng)
    # spikes on a bin edge and at exactly stop (31 bins tile [0, 9.3]: the
    # last bin is a full bin; 9.4 makes the last one truncated)
    t2 = np.array([0.0, 0.3, 0.6, 2.95, 9.3])
    for stop in (9.3, 9.4):
        a = t1[t1 <= stop]
        prep = surrogates.prepare_null(
            a, t2, START, stop, IntervalJitterNull(width=width)
        )
        draw = surrogates.SurrogateStream(prep, 7).draw(40)
        n_bins = int(np.ceil(stop / width))
        edges = np.minimum(np.arange(n_bins + 1) * width, stop)
        for obs, mat in ((a, draw.mat1), (t2, draw.mat2)):
            assert mat is not None
            assert mat.shape == (40, obs.size)
            assert np.all(np.diff(mat, axis=1) >= 0)
            assert mat.min() >= START and mat.max() <= stop
            # closed last bin so that a spike at exactly stop is counted
            expected = np.histogram(obs, edges)[0]
            for row in mat:
                np.testing.assert_array_equal(np.histogram(row, edges)[0], expected)


def test_adaptive_dither_invariants():
    rng = np.random.default_rng(8)
    t = _bursty(rng)
    prep, draw = _draw(t, t, "adaptive_dither", rows=60)
    mat = draw.mat1
    assert mat is not None
    assert mat.shape == (60, t.size)
    assert mat.min() >= START and mat.max() <= STOP
    # order is preserved without needing the sort: the k-th surrogate spike
    # stays within +/- half the smaller adjacent ISI of the k-th spike
    gaps = np.diff(t)
    left = np.concatenate([[t[0] - START], gaps])
    right = np.concatenate([gaps, [STOP - t[-1]]])
    half = 0.5 * np.minimum(left, right)
    disp = mat - t
    assert np.all(np.abs(disp) <= half + 1e-12)
    # every surrogate ISI stays within [0, 2 * ISI]
    isi = np.diff(mat, axis=1)
    assert np.all(isi >= 0) and np.all(isi <= 2 * gaps + 1e-12)
    # displacements are zero-mean (uniform within a symmetric range)
    z = disp.mean() / (disp.std() / np.sqrt(disp.size))
    assert abs(z) < 4


def test_adaptive_dither_spike_on_window_edge_stays_put():
    t = np.array([0.0, 1.0, 2.5, 10.0])
    _, draw = _draw(t, t, "adaptive_dither", rows=20)
    assert draw.mat1 is not None
    assert np.all(draw.mat1[:, 0] == 0.0)
    prep = surrogates.prepare_null(t, t, START, 10.0, "adaptive_dither")
    mat = surrogates.SurrogateStream(prep, 2).draw(20).mat1
    assert mat is not None
    assert np.all(mat[:, -1] == 10.0)


def test_adaptive_dither_keeps_bursts_uniform_jitter_does_not():
    # fraction of within-burst ISIs (< 10 ms) on bursty trains: the ISI
    # dither keeps it, uniform jitter and interval jitter at matched
    # (burst-scale) windows scatter it
    rng = np.random.default_rng(0)
    t = _bursty(rng)
    observed = np.mean(np.diff(t) < 0.01)
    assert observed > 0.7

    def short_fraction(null):
        _, draw = _draw(t, t, null, rows=50)
        assert draw.mat1 is not None
        return np.mean(np.diff(draw.mat1, axis=1) < 0.01)

    assert abs(short_fraction("adaptive_dither") - observed) < 0.02
    assert short_fraction(JitterNull(window=0.05)) < observed - 0.2
    assert short_fraction(IntervalJitterNull(width=0.05)) < observed - 0.2


# ---------------------------------------------------------- level/power


@pytest.mark.parametrize(
    "null", [IntervalJitterNull(width=0.02), AdaptiveDitherNull()]
)
def test_level_on_independent_bursty_trains(null):
    # bursty pairs are the harder case for the level (a rate-only null is
    # anti-conservative on them); Poisson pairs are covered by the shared
    # parametrized checks in tests/test_sttc_surrogates.py
    rng = np.random.default_rng(78)
    pairs = [(_bursty(rng), _bursty(rng)) for _ in range(60)]
    assert _decisions(pairs, null, seed=1) <= 8  # expected ~ alpha * 60 = 3


@pytest.mark.parametrize("null", ["interval_jitter", "adaptive_dither"])
def test_power_against_planted_synchrony(null):
    # bursty trains plus 30 % of train 1's spikes copied into train 2 with
    # +/- 1 ms offsets (well inside dt)
    rng = np.random.default_rng(80)
    pairs = []
    for _ in range(8):
        x, y = _bursty(rng), _bursty(rng)
        pick = x[rng.random(x.size) < 0.3]
        y = np.sort(np.concatenate([y, pick + rng.uniform(-0.001, 0.001, pick.size)]))
        pairs.append((x, y[(y >= START) & (y < STOP)]))
    assert _decisions(pairs, null, seed=3) == len(pairs)


def test_power_on_identical_trains():
    t = gen_spike_train(STOP, 5.0, rng=11)
    observed = sttc(t, t.copy(), dt=0.02, start=START, stop=STOP)[0]
    for null in ("interval_jitter", "adaptive_dither"):
        dist = sttc_surrogate_dist(
            t, t.copy(), dt=0.02, start=START, stop=STOP, null=null,
            reps=200, rng=41,
        )
        assert surrogate_p_value(observed, dist) <= 2 / 201 + 1e-12


def test_burst_flagship():
    # co-timed bursts (shared onsets, +/- 10 ms) with independent within-
    # burst timing: the STTC elevation is burst-driven. The adaptive dither keeps
    # burst placement and shape, so it reproduces the elevation and does
    # not flag it beyond the nominal level; the rate-only Poisson null and
    # uniform jitter flag nearly every pair.
    rng = np.random.default_rng(79)
    pairs = []
    for _ in range(60):
        onsets = gen_spike_train(STOP, 2.0, rng=int(rng.integers(10**9)))
        x = _bursty(rng, onsets)
        y = _bursty(rng, onsets + rng.uniform(-0.01, 0.01, onsets.size))
        pairs.append((x, y))
    assert _decisions(pairs, "adaptive_dither", seed=4) <= 8  # ~ alpha * 60 = 3
    assert _decisions(pairs[:12], "poisson", seed=5) >= 11
    assert _decisions(pairs[:12], "jitter", seed=6) >= 11
