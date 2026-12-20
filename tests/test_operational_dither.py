"""Tests for the operational-time dither null (``OperationalDitherNull``).

Phase 3 of roadmap/structure-aware-surrogates.md: dispatch and validation,
the round trip at zero dither, generation invariants, the homogeneous limit
(uniform jitter), rate-profile preservation with a supplied rate, the
conservative self-estimated fallback, then STTC level/power sims including
shared fast rate modulation and the burst flagship.
"""

import numpy as np
import pytest
from scipy.stats import kstest

from invivosuite.functions import surrogates
from invivosuite.functions.spike_functions.sttc_methods import (
    JitterNull,
    OperationalDitherNull,
    sttc,
    sttc_surrogate_dist,
    surrogate_p_value,
    surrogate_support,
)
from invivosuite.functions.spike_functions.synthetic_spike_train import (
    gen_spike_train,
)

from .test_jitter_nulls import DT, START, STOP, _bursty, _decisions, _draw

#: Sample grid of the supplied rate profiles (0.25 ms).
GRID = np.linspace(START, STOP, 400_001)


def _bump_rate(events, width, base=3.0, peak=60.0):
    """Rate profile: baseline plus Gaussian bumps at shared events."""
    lam = np.full(GRID.size, base)
    for e in events:
        sl = slice(
            np.searchsorted(GRID, e - 6 * width), np.searchsorted(GRID, e + 6 * width)
        )
        lam[sl] += peak * np.exp(-0.5 * ((GRID[sl] - e) / width) ** 2)
    return lam


def _from_rate(rng, lam):
    """Inhomogeneous Poisson train with profile ``lam`` on ``GRID`` (thinning)."""
    lam_max = lam.max()
    cand = np.sort(rng.uniform(START, STOP, rng.poisson(lam_max * (STOP - START))))
    return cand[rng.random(cand.size) * lam_max < np.interp(cand, GRID, lam)]


def _bump_pairs(n_pairs, width=0.015, seed=5):
    """Independent pairs sharing a fast rate modulation (100 bumps of SD
    ``width``), with the true rate profile of each pair."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n_pairs):
        lam = _bump_rate(np.sort(rng.uniform(START, STOP, 100)), width)
        out.append((_from_rate(rng, lam), _from_rate(rng, lam), lam))
    return out


def _supplied(lam, **kwargs):
    return OperationalDitherNull(rate_1=(GRID, lam), rate_2=(GRID, lam), **kwargs)


# ------------------------------------------------------------- dispatch


def test_name_and_config_agree_and_default_dither_is_four_dt():
    t1 = gen_spike_train(STOP, 5.0, rng=1)
    t2 = gen_spike_train(STOP, 5.0, rng=2)

    def dist(null):
        return sttc_surrogate_dist(
            t1, t2, dt=DT, start=START, stop=STOP, null=null, reps=30, rng=4
        )

    ref = dist("operational_dither")
    np.testing.assert_array_equal(ref, dist(OperationalDitherNull()))
    np.testing.assert_array_equal(
        ref, dist(OperationalDitherNull(dither=4 * DT, bandwidth=4 * DT))
    )
    assert surrogate_support(t1, t2, DT, START, STOP, "operational_dither") == np.inf
    assert surrogates.OperationalDitherNull is OperationalDitherNull


def test_validation():
    t = gen_spike_train(STOP, 5.0, rng=1)
    flat = np.ones(GRID.size)

    def prep(null):
        return surrogates.prepare_null(
            t, t, START, STOP, null, default_jitter_window=4 * DT
        )

    for dither in (-0.01, np.inf, np.nan):
        with pytest.raises(ValueError, match="dither"):
            prep(OperationalDitherNull(dither=dither))
    with pytest.raises(ValueError, match="bandwidth"):
        prep(OperationalDitherNull(bandwidth=0.0))
    with pytest.raises(ValueError, match="bandwidth"):
        prep(OperationalDitherNull(dither=0.0))
    with pytest.raises(ValueError, match="needs dither"):
        surrogates.prepare_null(t, t, START, STOP, "operational_dither")
    bad_rates = {
        "pair of arrays": 5.0,
        "equal length": (GRID, flat[:-1]),
        "finite": (GRID, np.where(GRID > 50, np.nan, 1.0)),
        "increasing": (GRID[::-1], flat),
        "negative": (GRID, flat - 2.0),
        "cover": (GRID[GRID > 1.0], flat[GRID > 1.0]),
        "zero": (GRID, 0 * flat),
    }
    for match, rate in bad_rates.items():
        with pytest.raises(ValueError, match=match):
            prep(OperationalDitherNull(rate_2=rate))  # ty: ignore[invalid-argument-type]


# ---------------------------------------------------------- generation


@pytest.mark.parametrize("supplied", [False, True])
def test_zero_dither_is_the_identity(supplied):
    rng = np.random.default_rng(3)
    lam = _bump_rate(np.sort(rng.uniform(START, STOP, 100)), 0.015)
    t = _from_rate(rng, lam)
    null = OperationalDitherNull(dither=0.0, bandwidth=4 * DT)
    if supplied:
        null = _supplied(lam, dither=0.0)
    _, draw = _draw(t, t, null, rows=3)
    assert draw.mat1 is not None and draw.mat2 is not None
    np.testing.assert_allclose(draw.mat1, np.broadcast_to(t, (3, t.size)), atol=1e-9)
    np.testing.assert_allclose(draw.mat2, np.broadcast_to(t, (3, t.size)), atol=1e-9)


@pytest.mark.parametrize("supplied", [False, True])
def test_invariants(supplied):
    rng = np.random.default_rng(4)
    lam = _bump_rate(np.sort(rng.uniform(START, STOP, 100)), 0.015)
    # spikes on both window edges exercise the reflection
    t = np.unique(np.concatenate([[START, STOP], _from_rate(rng, lam)]))
    null = _supplied(lam, dither=0.5) if supplied else OperationalDitherNull(0.5)
    _, draw = _draw(t, t, null, rows=40)
    mat = draw.mat1
    assert mat is not None and mat.shape == (40, t.size)
    assert mat.min() >= START and mat.max() <= STOP
    assert np.all(np.diff(mat, axis=1) >= 0)


def test_constant_rate_gives_uniform_jitter():
    # a homogeneous profile makes the map linear: each interior spike is
    # displaced uniformly within +/- dither, whatever the train looks like
    t = _bursty(np.random.default_rng(0))
    dither = 0.02
    null = OperationalDitherNull(
        dither=dither, rate_1=(GRID, np.ones(GRID.size)),
        rate_2=(GRID, np.ones(GRID.size)),
    )
    prep = surrogates.prepare_null(t, t, START, STOP, null)
    (op1, _) = prep.params
    u = op1.u_obs + np.random.default_rng(1).uniform(-op1.width, op1.width, (20, t.size))
    disp = np.interp(u, op1.u_grid, op1.t_grid) - t
    interior = (t > START + dither) & (t < STOP - dither)
    disp = disp[:, interior].ravel()
    assert np.max(np.abs(disp)) <= dither * (1 + 1e-6)
    assert kstest(disp, "uniform", args=(-dither, 2 * dither)).pvalue > 0.01


def test_supplied_rate_profile_is_preserved():
    # spikes in the 15 ms rate bumps stay in them under a 50 ms reach,
    # while uniform jitter of the same reach smears them out
    rng = np.random.default_rng(6)
    events = np.sort(rng.uniform(START, STOP, 100))
    lam = _bump_rate(events, 0.015)
    t = _from_rate(rng, lam)

    def in_bumps(mat):
        near = np.abs(mat[..., None] - events).min(axis=-1)
        return np.mean(near < 0.03)

    observed = in_bumps(t)
    _, draw = _draw(t, t, _supplied(lam, dither=0.05), rows=50)
    _, jit = _draw(t, t, JitterNull(window=0.1), rows=50)
    assert abs(in_bumps(draw.mat1) - observed) < 0.02
    assert in_bumps(jit.mat1) < observed - 0.1  # measured drop 0.15


def test_self_estimated_rate_keeps_bursts_and_is_conservative():
    # the train's own kernel bump pins each spike: bursts survive exactly,
    # but a Poisson spike moves ~0.12 * dither (uniform jitter: 0.58)
    t = _bursty(np.random.default_rng(0))
    observed = np.mean(np.diff(t) < 0.01)
    _, draw = _draw(t, t, "operational_dither", rows=50)
    assert abs(np.mean(np.diff(draw.mat1, axis=1) < 0.01) - observed) < 0.01

    pois = gen_spike_train(STOP, 5.0, rng=3)
    _, draw = _draw(pois, pois, "operational_dither", rows=50)
    assert np.std(draw.mat1 - pois) < 0.2 * 4 * DT


# ---------------------------------------------------------- level/power


def test_level_under_shared_fast_rate_modulation():
    # independent trains whose rates share 15 ms bumps: given the rate
    # profile they are independent, so the null must not flag them
    pairs = _bump_pairs(20)
    supplied = sum(
        _decisions([(x, y)], _supplied(lam), seed=i) for i, (x, y, lam) in enumerate(pairs)
    )
    assert supplied <= 3  # measured 0/30
    assert _decisions([p[:2] for p in pairs], "operational_dither", seed=1) <= 3


def test_level_on_independent_bursty_trains():
    rng = np.random.default_rng(78)
    dense = [(_bursty(rng), _bursty(rng)) for _ in range(30)]
    assert _decisions(dense, "operational_dither", seed=1) <= 5  # measured 0/30
    rng = np.random.default_rng(7)
    sparse = [
        (_bursty(rng, burst_rate=0.2), _bursty(rng, burst_rate=0.2))
        for _ in range(20)
    ]
    assert _decisions(sparse, "operational_dither", seed=2) <= 4  # measured 0/20


def test_power_against_planted_synchrony():
    # 30 % of train 1's spikes copied into train 2 with +/- 1 ms offsets,
    # on bursty trains (self-estimated) and on shared-bump trains (supplied)
    rng = np.random.default_rng(80)

    def plant(x, y):
        pick = x[rng.random(x.size) < 0.3]
        y = np.sort(np.concatenate([y, pick + rng.uniform(-0.001, 0.001, pick.size)]))
        return x, y[(y >= START) & (y < STOP)]

    bursty = [plant(_bursty(rng), _bursty(rng)) for _ in range(8)]
    assert _decisions(bursty, "operational_dither", seed=3) == 8
    hits = sum(
        _decisions([plant(x, y)], _supplied(lam), seed=100 + i)
        for i, (x, y, lam) in enumerate(_bump_pairs(8, seed=9))
    )
    assert hits == 8


def test_power_on_identical_trains():
    t = gen_spike_train(STOP, 5.0, rng=11)
    observed = sttc(t, t.copy(), dt=0.02, start=START, stop=STOP)[0]
    dist = sttc_surrogate_dist(
        t, t.copy(), dt=0.02, start=START, stop=STOP, null="operational_dither",
        reps=200, rng=41,
    )
    assert surrogate_p_value(observed, dist) <= 2 / 201 + 1e-12


def test_burst_flagship():
    # co-timed bursts with independent within-burst timing (as in
    # test_jitter_nulls): the self-estimated map resolves the bursts at the
    # default bandwidth (mean z ~ +1.3, like joint_isi's ~ +1.2); a kernel
    # wider than the bursts no longer does (2.5 * dither: ~ +3.1)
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

    assert mean_z("operational_dither") < 2.0
    assert mean_z(OperationalDitherNull(bandwidth=10 * DT)) > 2.5
