"""Tests for the joint-ISI dither null (``JointISINull``, ``"joint_isi"``).

Phases 2 and 2b of roadmap/structure-aware-surrogates.md: dispatch,
generation invariants, preservation of the joint ISI histogram and of
serial ISI correlations, then STTC level/power sims and the burst flagship,
for both the symmetrized default and the published draw
(``symmetric=False``), which must stay bit-identical to its Phase 2 form.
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

PUBLISHED = JointISINull(symmetric=False)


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
    c = dist(JointISINull(dither=4 * DT, symmetric=True))
    np.testing.assert_array_equal(a, b)
    np.testing.assert_array_equal(a, c)
    assert not np.array_equal(a, dist(PUBLISHED))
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


@pytest.mark.parametrize("symmetric", [True, False])
@pytest.mark.parametrize("cutoff", [True, False])
def test_invariants(cutoff, symmetric):
    rng = np.random.default_rng(8)
    t = _bursty(rng)
    null = JointISINull(cutoff=cutoff, symmetric=symmetric)
    _, draw = _draw(t, t, null, rows=60)
    mat = draw.mat1
    assert mat is not None
    assert mat.shape == (60, t.size)
    assert mat.min() >= START and mat.max() <= STOP
    isi = np.diff(mat, axis=1)
    assert np.all(isi >= 0)  # order kept, no sort needed
    # no spike moves farther than the dither
    disp = mat - t
    assert np.all(np.abs(disp) <= 4 * DT + 1e-12)
    floor = np.diff(t).min() if cutoff else 0.0
    if cutoff:  # the dead time survives
        assert isi.min() >= floor - 1e-12
    if symmetric:
        # even-indexed interior spikes move first, between fixed observed
        # neighbors: at most half the room to the nearer one
        room = np.minimum(np.diff(t)[:-1], np.diff(t)[1:]) - floor
        even = np.arange(2, t.size - 1, 2)
        assert np.all(np.abs(disp[:, even]) <= 0.5 * room[even - 1] + 1e-12)
    # the spikes really move
    assert np.mean(np.abs(disp) > 1e-6) > 0.95


@pytest.mark.parametrize("symmetric", [True, False])
def test_edge_spikes_stay_inside_the_window(symmetric):
    t = np.array([0.0, 0.3, 0.5, 0.9, 1.2, 10.0])
    null = JointISINull(dither=0.5, symmetric=symmetric)
    prep = surrogates.prepare_null(t, t, START, 10.0, null)
    mat = surrogates.SurrogateStream(prep, 2).draw(50).mat1
    assert mat is not None
    assert mat.min() >= START and mat.max() <= 10.0
    assert np.all(mat[:, 0] <= 0.5) and np.all(mat[:, -1] >= 9.5)
    if symmetric:  # spikes on the window edge have no room to move
        assert np.all(mat[:, 0] == 0.0) and np.all(mat[:, -1] == 10.0)


def test_published_draw_is_bit_identical_to_phase_2():
    # symmetric=False reproduces the published method; these values were
    # drawn by the Phase 2 kernel (commit 0c28ef1) and must not change
    t = np.array([0.1, 0.5, 0.504, 0.509, 0.512, 1.7, 1.705, 1.711, 2.4, 2.9])
    prep = surrogates.prepare_null(t, t, 0.0, 3.0, PUBLISHED._replace(dither=0.02))
    jp1 = prep.params[0]
    mat = surrogates.joint_isi._joint_isi_chunk(
        2, jp1, 0.0, 3.0, np.random.default_rng(2026)
    )
    expected = np.array([
        [0.08715739254701745, 0.5004764484444727, 0.5042054056533024,
         0.5080597180663262, 0.5122528518683266, 1.7014017068859975,
         1.705716336799712, 1.711001094972391, 2.4057165967924092,
         2.891932110694223],
        [0.11867848800649564, 0.501333246790191, 0.5045872436062356,
         0.5091165527105541, 0.51238825993975, 1.7005884106614633,
         1.704809308061357, 1.7105291778577671, 2.390827776786546,
         2.8890533222737362],
    ])
    np.testing.assert_allclose(mat, expected, rtol=0, atol=1e-12)


def test_symmetrized_displacements_are_zero_mean():
    # the published draw pulls a burst's edge spikes outward and so widens
    # the bursts (here by ~0.23 ms each; -0.18 / +0.14 ms for first / last
    # spikes over 10 trains), the symmetrized draw does not
    rng = np.random.default_rng(7)
    t = _bursty(rng, burst_rate=0.2)
    isi = np.diff(t)
    first = np.r_[True, isi > 0.05] & np.r_[isi <= 0.05, False]
    last = np.r_[False, isi <= 0.05] & np.r_[isi > 0.05, True]
    first[0] = last[-1] = False

    def edge_means(null):
        _, draw = _draw(t, t, null, rows=2000)
        disp = draw.mat1 - t
        return disp[:, first].mean(), disp[:, last].mean()

    f_sym, l_sym = edge_means("joint_isi")
    assert abs(f_sym) < 5e-5 and abs(l_sym) < 5e-5
    f_pub, l_pub = edge_means(PUBLISHED)
    assert l_pub - f_pub > 1e-4  # mean burst-span change


# --------------------------------------------- preserved ISI structure


def test_joint_isi_histogram_matches_observed():
    t = _serially_correlated()
    tv = {}
    for key, null in (
        ("sym", "joint_isi"),
        ("pub", PUBLISHED),
        ("adaptive", "adaptive_dither"),
        ("shuffle", "isi_shuffle"),
    ):
        _, draw = _draw(t, t, null, rows=40)
        assert draw.mat1 is not None
        tv[key] = _joint_tv(t, draw.mat1)
    # measured: published 0.03, symmetrized 0.10, adaptive dither 0.34,
    # ISI shuffle 0.42
    assert tv["pub"] < 0.07
    assert tv["pub"] < tv["adaptive"] / 4
    assert tv["pub"] < tv["shuffle"] / 4
    assert tv["sym"] < 0.14
    assert tv["sym"] < tv["adaptive"] / 2.5
    assert tv["sym"] < tv["shuffle"] / 3


def test_serial_isi_correlation_preserved():
    t = _serially_correlated()
    observed = _lag1(t)
    assert observed > 0.8

    def lag1(null):
        _, draw = _draw(t, t, null, rows=30)
        return _lag1(draw.mat1)

    # measured vs observed 0.87: published 0.85, symmetrized 0.79,
    # adaptive dither 0.43, shuffle 0.00
    assert abs(lag1(PUBLISHED) - observed) < 0.06
    assert abs(lag1("joint_isi") - observed) < 0.12
    assert lag1("adaptive_dither") < observed - 0.3
    assert abs(lag1("isi_shuffle")) < 0.1


@pytest.mark.parametrize("null", ["joint_isi", PUBLISHED], ids=["sym", "pub"])
def test_bursts_preserved(null):
    rng = np.random.default_rng(0)
    t = _bursty(rng)
    observed = np.mean(np.diff(t) < 0.01)
    assert observed > 0.7
    _, draw = _draw(t, t, null, rows=50)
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
    # test_jitter_nulls): the bounded joint-ISI dither keeps the bursts in
    # place, so the observed STTC sits near its null (mean z ~ +1.2
    # symmetrized, ~ +1.8 published, like the adaptive dither's ~ +1.4;
    # Poisson is far off). With the published window, dither=inf lets a
    # burst's edge spike jump to the (short, long) mode at the end of the
    # previous burst, which dissolves the bursts; the symmetrized window is
    # bounded by half the shorter ISI and is unaffected.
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

    assert mean_z("joint_isi") < 2.0
    assert mean_z(PUBLISHED) < 2.5
    assert mean_z(PUBLISHED._replace(dither=np.inf)) > 5.0
    assert mean_z(JointISINull(dither=np.inf)) < 2.0


# ------------------------------------------------------- sparse units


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


def test_joint_isi_level_on_sparse_bursty_trains():
    # the symmetrized default: 0/20 (the published draw rejects 12/20 here,
    # its burst-widening drift is pinned by
    # test_symmetrized_displacements_are_zero_mean)
    assert _decisions(_sparse_bursty_pairs(), "joint_isi", seed=2) <= 4
