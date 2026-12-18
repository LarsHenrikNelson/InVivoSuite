"""Tests for the joint-ISI dither null (``JointISINull``, ``"joint_isi"``).

Phase 2 of roadmap/structure-aware-surrogates.md: dispatch, generation
invariants, preservation of the joint ISI histogram and of serial ISI
correlations, then STTC level/power sims and the burst flagship.
"""

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter

from invivosuite.functions import surrogates
from invivosuite.functions.spike_functions.sttc_methods import (
    JointISINull,
    sttc,
    sttc_surrogate_dist,
    surrogate_p_value,
    surrogate_support,
)
from invivosuite.functions.spike_functions.synthetic_spike_train import (
    gen_spike_train,
)
from invivosuite.functions.surrogates.joint_isi import joint_isi_prep

from .test_jitter_nulls import DT, START, STOP, _bursty, _decisions, _draw


def _serially_correlated(seed=5, phi=0.85):
    """Train whose log-ISIs follow an AR(1) process (mean ISI ~ 0.1)."""
    rng = np.random.default_rng(seed)
    z = np.zeros(1200)
    for i in range(1, z.size):
        z[i] = phi * z[i - 1] + rng.normal() * np.sqrt(1 - phi**2)
    times = np.cumsum(np.exp(np.log(0.1) + 0.6 * z))
    return times[times < STOP]


def _lag1(mat):
    """Mean lag-1 autocorrelation of the log-ISIs over the rows of ``mat``."""
    log_isi = np.log(np.diff(np.atleast_2d(mat), axis=1))
    return np.mean([np.corrcoef(r[:-1], r[1:])[0, 1] for r in log_isi])


def _joint_tv(times, mat, sigma=0.15):
    """Total variation between the smoothed joint-ISI histograms of the
    observed train and of the pooled surrogate rows (on the null's grid)."""
    ref = joint_isi_prep(times, 4 * DT, sigma, False, True)
    edges = ref.log_lo + ref.bin_width * np.arange(ref.grid.shape[0] + 1)
    isi = np.diff(mat, axis=1)
    hist = np.histogram2d(
        np.log(isi[:, :-1].ravel()), np.log(isi[:, 1:].ravel()), (edges, edges)
    )[0]
    sur = gaussian_filter(hist, sigma / ref.bin_width, mode="constant")
    return 0.5 * np.abs(sur / sur.sum() - ref.grid / ref.grid.sum()).sum()


# ------------------------------------------------------------- dispatch


def test_name_and_config_agree_and_default_dither_is_four_dt():
    rng = np.random.default_rng(3)
    t1, t2 = _bursty(rng), _bursty(rng)
    assert isinstance(surrogates.as_null_model("joint_isi"), JointISINull)

    def dist(null):
        return sttc_surrogate_dist(
            t1, t2, dt=DT, start=START, stop=STOP, null=null, reps=15, rng=9
        )

    a = dist("joint_isi")
    b = dist(JointISINull())
    c = dist(JointISINull(dither=4 * DT))
    np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(a, c)
    support = surrogate_support(
        t1, t2, dt=DT, start=START, stop=STOP, null="joint_isi"
    )
    assert support == np.inf
    assert surrogates.JointISINull is JointISINull


def test_validation():
    t = np.array([1.0, 2.0, 3.5, 4.0])
    with pytest.raises(ValueError, match="needs dither"):
        surrogates.prepare_null(t, t, START, STOP, "joint_isi")
    for dither in (0.0, -1.0):
        with pytest.raises(ValueError, match="positive"):
            surrogates.prepare_null(t, t, START, STOP, JointISINull(dither=dither))
    for sigma in (0.0, -0.1, np.nan):
        with pytest.raises(ValueError, match="sigma"):
            surrogates.prepare_null(
                t, t, START, STOP, JointISINull(dither=0.1, sigma=sigma)
            )
    for short in (np.array([1.0, 2.0]), np.array([1.0, 1.0, 2.0])):
        with pytest.raises(ValueError, match="three distinct spikes"):
            surrogates.prepare_null(
                short, t, START, STOP, JointISINull(dither=0.1)
            )
    with pytest.raises(TypeError):
        JointISINull(window=0.1)  # ty: ignore[unknown-argument]


# ----------------------------------------------------------- invariants


@pytest.mark.parametrize("cutoff", [True, False])
def test_invariants(cutoff):
    rng = np.random.default_rng(8)
    t = _bursty(rng)
    null = JointISINull(cutoff=cutoff)
    _, draw = _draw(t, t, null, rows=60)
    mat = draw.mat1
    assert mat is not None
    assert mat.shape == (60, t.size)
    assert mat.min() >= START and mat.max() <= STOP
    isi = np.diff(mat, axis=1)
    assert np.all(isi >= 0)  # order kept, no sort needed
    # no spike moves farther than the dither
    assert np.all(np.abs(mat - t) <= 4 * DT + 1e-12)
    if cutoff:  # the dead time survives
        assert isi.min() >= np.diff(t).min() - 1e-12
    # the spikes really move
    assert np.mean(np.abs(mat - t) > 1e-6) > 0.95


def test_edge_spikes_stay_inside_the_window():
    t = np.array([0.0, 0.3, 0.5, 0.9, 1.2, 10.0])
    prep = surrogates.prepare_null(t, t, START, 10.0, JointISINull(dither=0.5))
    mat = surrogates.SurrogateStream(prep, 2).draw(50).mat1
    assert mat is not None
    assert mat.min() >= START and mat.max() <= 10.0
    assert np.all(mat[:, 0] <= 0.5) and np.all(mat[:, -1] >= 9.5)


# --------------------------------------------- preserved ISI structure


def test_joint_isi_histogram_matches_observed():
    t = _serially_correlated()
    tv = {}
    for null in ("joint_isi", "adaptive_dither", "isi_shuffle"):
        _, draw = _draw(t, t, null, rows=40)
        assert draw.mat1 is not None
        tv[null] = _joint_tv(t, draw.mat1)
    # measured: 0.04 vs 0.35 (adaptive dither) and 0.42 (ISI shuffle)
    assert tv["joint_isi"] < 0.07
    assert tv["joint_isi"] < tv["adaptive_dither"] / 4
    assert tv["joint_isi"] < tv["isi_shuffle"] / 4


def test_serial_isi_correlation_preserved():
    t = _serially_correlated()
    observed = _lag1(t)
    assert observed > 0.8

    def lag1(null):
        _, draw = _draw(t, t, null, rows=30)
        return _lag1(draw.mat1)

    # measured: 0.84 vs observed 0.87; adaptive dither 0.40; shuffle 0.00
    assert abs(lag1("joint_isi") - observed) < 0.06
    assert lag1("adaptive_dither") < observed - 0.3
    assert abs(lag1("isi_shuffle")) < 0.1


def test_bursts_preserved():
    rng = np.random.default_rng(0)
    t = _bursty(rng)
    observed = np.mean(np.diff(t) < 0.01)
    assert observed > 0.7
    _, draw = _draw(t, t, "joint_isi", rows=50)
    assert draw.mat1 is not None
    assert abs(np.mean(np.diff(draw.mat1, axis=1) < 0.01) - observed) < 0.02


# ---------------------------------------------------------- level/power


def test_level_on_independent_bursty_trains():
    rng = np.random.default_rng(78)
    pairs = [(_bursty(rng), _bursty(rng)) for _ in range(30)]
    # measured 0/60 on the Phase 1 pair set: the null is conservative here
    assert _decisions(pairs, "joint_isi", seed=1) <= 5  # ~ alpha * 30 = 1.5


def test_power_against_planted_synchrony():
    rng = np.random.default_rng(80)
    pairs = []
    for _ in range(8):
        x, y = _bursty(rng), _bursty(rng)
        pick = x[rng.random(x.size) < 0.3]
        y = np.sort(np.concatenate([y, pick + rng.uniform(-0.001, 0.001, pick.size)]))
        pairs.append((x, y[(y >= START) & (y < STOP)]))
    assert _decisions(pairs, "joint_isi", seed=3) == len(pairs)


def test_power_on_identical_trains():
    t = gen_spike_train(STOP, 5.0, rng=11)
    observed = sttc(t, t.copy(), dt=0.02, start=START, stop=STOP)[0]
    dist = sttc_surrogate_dist(
        t, t.copy(), dt=0.02, start=START, stop=STOP, null="joint_isi",
        reps=200, rng=41,
    )
    assert surrogate_p_value(observed, dist) <= 2 / 201 + 1e-12


def test_burst_flagship():
    # co-timed bursts with independent within-burst timing (as in
    # test_jitter_nulls): the default (bounded) joint-ISI dither keeps the
    # bursts in place, so the observed STTC sits near its null (mean z
    # ~ +1.8, like the adaptive dither's ~ +1.6; Poisson is far off).
    # dither=inf lets a burst's edge spike jump to the (short, long) mode
    # at the end of the previous burst, which dissolves the bursts.
    rng = np.random.default_rng(79)
    pairs = []
    for _ in range(8):
        onsets = gen_spike_train(STOP, 2.0, rng=int(rng.integers(10**9)))
        x = _bursty(rng, onsets)
        y = _bursty(rng, onsets + rng.uniform(-0.01, 0.01, onsets.size))
        pairs.append((x, y))

    def mean_z(null):
        zs = []
        for x, y in pairs:
            obs = sttc(x, y, dt=DT, start=START, stop=STOP)[0]
            dist = sttc_surrogate_dist(
                x, y, dt=DT, start=START, stop=STOP, null=null, reps=200, rng=3
            )
            zs.append((obs - dist.mean()) / dist.std())
        return np.mean(zs)

    assert mean_z("joint_isi") < 2.5
    assert mean_z(JointISINull(dither=np.inf)) > 5.0


# ------------------------------------------------- sparse-unit limitation


def _sparse_bursty_pairs(n_pairs=20):
    # ~0.2 bursts/s (~120 spikes per 100 s): almost no chance coincidences,
    # so the STTC sits on its coverage floor -(T_A + T_B) / 2 and the null
    # spread collapses to ~1e-4
    rng = np.random.default_rng(7)
    return [
        (_bursty(rng, burst_rate=0.2), _bursty(rng, burst_rate=0.2))
        for _ in range(n_pairs)
    ]


def test_adaptive_dither_level_on_sparse_bursty_trains():
    # exactly zero-mean displacements keep the coverage unbiased (0/40)
    assert _decisions(_sparse_bursty_pairs(), "adaptive_dither", seed=2) <= 4


@pytest.mark.xfail(
    strict=True,
    reason="known limitation (roadmap/structure-aware-surrogates.md, Phase "
    "2b): drawing from the smoothed population density shifts the burst "
    "span, hence the coverage T, by 1-2 null SDs on sparse bursty units; "
    "measured 22/40 rejects. Remove this marker when the observed-anchored "
    "variant fixes it.",
)
def test_joint_isi_level_on_sparse_bursty_trains():
    assert _decisions(_sparse_bursty_pairs(), "joint_isi", seed=2) <= 4
