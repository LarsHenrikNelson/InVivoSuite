"""Tests for the operational-time joint-ISI dither (``OperationalJointISINull``).

Phase 3b of roadmap/structure-aware-surrogates.md: dispatch and validation,
the real-time window, the constant-rate limit (the plain joint-ISI dither),
preservation of the rate profile and of the ISI structure, then STTC
level/power sims.
"""

import numpy as np
import pytest

from invivosuite.functions import surrogates
from invivosuite.functions.spike_functions.sttc_methods import (
    JointISINull,
    OperationalJointISINull,
    sttc,
    sttc_surrogate_dist,
    surrogate_support,
)
from invivosuite.functions.spike_functions.synthetic_spike_train import (
    gen_spike_train,
)

from .test_jitter_nulls import DT, START, STOP, _bursty, _decisions, _draw
from .test_joint_isi_null import (
    _joint_tv,
    _lag1,
    _serially_correlated,
    _sparse_bursty_pairs,
)
from .test_operational_dither import GRID, _bump_pairs, _bump_rate, _from_rate


def _supplied(lam, **kwargs):
    return OperationalJointISINull(rate_1=(GRID, lam), rate_2=(GRID, lam), **kwargs)


def _bump_train(seed=6):
    rng = np.random.default_rng(seed)
    events = np.sort(rng.uniform(START, STOP, 100))
    lam = _bump_rate(events, 0.015)
    return _from_rate(rng, lam), lam, events


# ------------------------------------------------------------- dispatch


def test_name_and_config_agree_and_default_dither_is_four_dt():
    t1 = gen_spike_train(STOP, 5.0, rng=1)
    t2 = gen_spike_train(STOP, 5.0, rng=2)

    def dist(null):
        return sttc_surrogate_dist(
            t1, t2, dt=DT, start=START, stop=STOP, null=null, reps=30, rng=4
        )

    ref = dist("operational_joint_isi")
    np.testing.assert_array_equal(ref, dist(OperationalJointISINull()))
    np.testing.assert_array_equal(
        ref, dist(OperationalJointISINull(dither=4 * DT, bandwidth=4 * DT))
    )
    assert surrogate_support(t1, t2, DT, START, STOP, "operational_joint_isi") == np.inf
    assert surrogates.OperationalJointISINull is OperationalJointISINull


def test_validation():
    t = np.array([1.0, 2.0, 3.5, 4.0])

    def prep(null, x=t):
        return surrogates.prepare_null(
            x, t, START, STOP, null, default_jitter_window=4 * DT
        )

    for dither in (0.0, -0.01, np.nan):
        with pytest.raises(ValueError, match="dither"):
            prep(OperationalJointISINull(dither=dither))
    for sigma in (0.0, np.nan):
        with pytest.raises(ValueError, match="sigma"):
            prep(OperationalJointISINull(sigma=sigma))
    for null in (
        OperationalJointISINull(bandwidth=0.0),
        OperationalJointISINull(dither=np.inf),  # bandwidth follows dither
    ):
        with pytest.raises(ValueError, match="bandwidth"):
            prep(null)
    with pytest.raises(ValueError, match="three distinct spikes"):
        prep("operational_joint_isi", np.array([1.0, 2.0]))
    with pytest.raises(ValueError, match="cover"):
        prep(OperationalJointISINull(rate_2=(np.array([1.0, 5.0]), np.ones(2))))
    with pytest.raises(ValueError, match="needs dither"):
        surrogates.prepare_null(t, t, START, STOP, "operational_joint_isi")


# ---------------------------------------------------------- generation


@pytest.mark.parametrize("symmetric", [True, False])
@pytest.mark.parametrize("supplied", [True, False])
def test_invariants(supplied, symmetric):
    t, lam, _ = _bump_train()
    # spikes on both window edges exercise the one-sided reach
    t = np.unique(np.concatenate([[START, STOP], t]))
    dither = 0.05
    if supplied:
        null = _supplied(lam, dither=dither, symmetric=symmetric)
    else:
        null = OperationalJointISINull(dither=dither, symmetric=symmetric)
    _, draw = _draw(t, t, null, rows=40)
    mat = draw.mat1
    assert mat is not None and mat.shape == (40, t.size)
    assert mat.min() >= START and mat.max() <= STOP
    assert np.all(np.diff(mat, axis=1) >= 0)  # order kept, no sort needed
    # the window is fixed in real time, whatever the local rate
    disp = np.abs(mat - t)
    assert disp.max() <= dither + 1e-9
    assert np.mean(disp > 1e-6) > 0.95


@pytest.mark.parametrize("symmetric", [True, False])
def test_constant_rate_reduces_to_joint_isi(symmetric):
    # a constant rate makes the map linear, and the joint-ISI dither is
    # unit-free: same seed, same surrogates
    t = _bursty(np.random.default_rng(0))
    flat = np.ones(GRID.size)
    _, op = _draw(t, t, _supplied(flat, symmetric=symmetric), rows=10)
    _, plain = _draw(t, t, JointISINull(symmetric=symmetric), rows=10)
    assert op.mat1 is not None and plain.mat1 is not None
    np.testing.assert_allclose(op.mat1, plain.mat1, atol=1e-6)


def test_supplied_rate_profile_is_preserved():
    # with the published window at a 50 ms reach the real-time joint-ISI
    # dither smears the 15 ms bumps, the operational-time one does not
    t, lam, events = _bump_train()

    def in_bumps(null):
        _, draw = _draw(t, t, null, rows=50)
        near = np.abs(draw.mat1[..., None] - events).min(axis=-1)
        return np.mean(near < 0.03)

    observed = np.mean(np.abs(t[:, None] - events).min(axis=-1) < 0.03)
    # measured vs observed 0.459: 0.447 symmetrized, 0.445 published,
    # real-time published 0.370
    for symmetric in (True, False):
        null = _supplied(lam, dither=0.05, symmetric=symmetric)
        assert abs(in_bumps(null) - observed) < 0.03
    assert in_bumps(JointISINull(dither=0.05, symmetric=False)) < observed - 0.06


def test_isi_structure_preserved():
    t = _serially_correlated()
    _, draw = _draw(t, t, "operational_joint_isi", rows=40)
    assert draw.mat1 is not None
    # measured: TV 0.027, lag-1 0.855 vs observed 0.871
    assert _joint_tv(t, draw.mat1) < 0.06
    assert abs(_lag1(draw.mat1) - _lag1(t)) < 0.05

    t = _bursty(np.random.default_rng(0))
    _, draw = _draw(t, t, "operational_joint_isi", rows=50)
    assert draw.mat1 is not None
    observed = np.mean(np.diff(t) < 0.01)
    assert abs(np.mean(np.diff(draw.mat1, axis=1) < 0.01) - observed) < 0.01


# ---------------------------------------------------------- level/power


def test_level_on_independent_bursty_trains():
    rng = np.random.default_rng(78)
    dense = [(_bursty(rng), _bursty(rng)) for _ in range(30)]
    assert _decisions(dense, "operational_joint_isi", seed=1) <= 5  # measured 0/30
    # the published window rejects 6/20 here (burst widening)
    sparse = _sparse_bursty_pairs()
    assert _decisions(sparse, "operational_joint_isi", seed=2) <= 4  # measured 0/20


def test_level_under_shared_fast_rate_modulation():
    pairs = _bump_pairs(20)
    supplied = sum(
        _decisions([(x, y)], _supplied(lam), seed=i)
        for i, (x, y, lam) in enumerate(pairs)
    )
    assert supplied <= 4  # measured 1/20
    # measured 0/20
    assert _decisions([p[:2] for p in pairs], "operational_joint_isi", seed=1) <= 4


def test_power_against_planted_synchrony():
    rng = np.random.default_rng(80)

    def plant(x, y):
        pick = x[rng.random(x.size) < 0.3]
        y = np.sort(np.concatenate([y, pick + rng.uniform(-0.001, 0.001, pick.size)]))
        return x, y[(y >= START) & (y < STOP)]

    bursty = [plant(_bursty(rng), _bursty(rng)) for _ in range(8)]
    assert _decisions(bursty, "operational_joint_isi", seed=3) == 8
    hits = sum(
        _decisions([plant(x, y)], _supplied(lam), seed=100 + i)
        for i, (x, y, lam) in enumerate(_bump_pairs(8, seed=9))
    )
    assert hits == 8


def test_burst_flagship():
    # co-timed bursts with independent within-burst timing (as in
    # test_jitter_nulls): mean z ~ +1.2, like joint_isi
    rng = np.random.default_rng(79)
    zs = []
    for _ in range(8):
        onsets = gen_spike_train(STOP, 2.0, rng=int(rng.integers(10**9)))
        x = _bursty(rng, onsets)
        y = _bursty(rng, onsets + rng.uniform(-0.01, 0.01, onsets.size))
        obs = sttc(x, y, dt=DT, start=START, stop=STOP)[0]
        dist = sttc_surrogate_dist(
            x, y, dt=DT, start=START, stop=STOP, null="operational_joint_isi",
            reps=200, rng=3,
        )
        zs.append((obs - dist.mean()) / dist.std())
    assert np.mean(zs) < 2.0
