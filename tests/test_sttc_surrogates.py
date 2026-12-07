"""Tests for the STTC surrogate null distributions and surrogate generators.

All kernels run without any HDF5 fixture; spike times are plain numpy arrays
in one consistent (arbitrary) time unit.
"""

import numpy as np
import pytest

from invivosuite.functions.spike_functions.sttc_methods import (
    _gen_bootstrap_sttc,
    _jitter_bootstrap_sttc,
    _shift_bootstrap_sttc,
    _shuffle_bootstrap_sttc,
    _sttc_sig,
    sttc,
    sttc_significance,
    sttc_python,
    sttc_surrogate_dist,
    surrogate_p_value,
    surrogate_support,
)
from invivosuite.functions.spike_functions.synthetic_spike_train import (
    circular_shift_train,
    gen_spike_train,
    jitter_train,
    shuffle_ieis,
)

DT = 0.02
START = 0.0
STOP = 100.0
METHODS = ("poisson", "isi_shuffle", "circular_shift", "jitter")


def _two_trains(seed: int = 11):
    """Two independent 5 Hz trains on [0, 100)."""
    t1 = gen_spike_train(STOP, 5.0, rng=seed)
    t2 = gen_spike_train(STOP, 5.0, rng=seed + 1)
    return t1, t2


def _cyclic_gaps(spk_times: np.ndarray, start: float, stop: float) -> np.ndarray:
    """Gaps between consecutive spikes on the periodic [start, stop) circle."""
    times = np.sort(np.asarray(spk_times, dtype=np.float64))
    return np.diff(np.concatenate([times, [times[0] + (stop - start)]]))


def test_gen_spike_train_reproducible_and_rate():
    a = gen_spike_train(STOP, 5.0, rng=101)
    b = gen_spike_train(STOP, 5.0, rng=101)
    c = gen_spike_train(STOP, 5.0, rng=102)
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, c)
    assert a[0] >= 0.0 and a[-1] < STOP
    # mean IEI must match 1 / rate
    assert np.isclose(np.mean(np.diff(a)), 1 / 5.0, rtol=0.1)


def test_gen_spike_train_refractory():
    refractory = 0.05
    train = gen_spike_train(STOP, 10.0, refractory=refractory, rng=7)
    assert np.min(np.diff(train)) >= refractory - 1e-12
    # dead time is compensated so the mean IEI stays at 1 / rate
    assert np.isclose(np.mean(np.diff(train)), 1 / 10.0, rtol=0.1)
    expected = 10.0 * STOP
    assert abs(train.size - expected) < 5 * np.sqrt(expected)


def test_gen_spike_train_refractory_too_large():
    with pytest.raises(ValueError, match="refractory"):
        gen_spike_train(STOP, 10.0, refractory=0.2, rng=1)


def test_gen_spike_train_tuple_shape_is_honored():
    # a (loc, scale) tuple from _fit_iei must not be silently dropped
    train = gen_spike_train(STOP, 10.0, shape=(0.02, 0.08), rng=3)
    assert np.min(np.diff(train)) >= 0.02 - 1e-12
    assert np.isclose(np.mean(np.diff(train)), 0.1, rtol=0.1)


def test_gen_spike_train_lognormal():
    train = gen_spike_train(STOP, 5.0, shape=0.5, gen_type="lognormal", rng=5)
    assert np.isclose(np.mean(np.diff(train)), 1 / 5.0, rtol=0.1)
    with pytest.raises(ValueError, match="float"):
        gen_spike_train(STOP, 5.0, shape=(1.0, 2.0), gen_type="lognormal", rng=5)


def test_shuffle_ieis_invariants():
    t1, _ = _two_trains()
    shuffled = shuffle_ieis(t1, rng=13)
    assert shuffled.size == t1.size
    assert shuffled[0] == t1[0]
    # the total span is preserved (float round-off aside, the summation order
    # changes with the permutation)
    assert shuffled[-1] == pytest.approx(t1[-1], abs=1e-9)
    # the IEI multiset is preserved (up to float round-off from re-deriving
    # the diffs through the cumsum; exact for integer spike times)
    np.testing.assert_allclose(
        np.sort(np.diff(shuffled)), np.sort(np.diff(t1)), rtol=1e-9, atol=1e-12
    )
    assert not np.array_equal(shuffled, t1)


def test_shuffle_ieis_exact_for_integer_times():
    times = np.array([3, 10, 11, 40, 55, 90], dtype=np.int64)
    shuffled = shuffle_ieis(times, rng=2)
    assert shuffled.dtype == np.int64
    np.testing.assert_array_equal(np.sort(np.diff(shuffled)), np.sort(np.diff(times)))
    assert shuffled[0] == times[0] and shuffled[-1] == times[-1]


def test_shuffle_ieis_needs_two_spikes():
    with pytest.raises(ValueError, match="two"):
        shuffle_ieis(np.array([1.0]), rng=1)


def test_circular_shift_small_case():
    train = np.array([5.0, 15.0, 25.0])
    shifted = circular_shift_train(train, 0.0, 30.0, 10.0)
    np.testing.assert_allclose(np.sort(shifted), [5.0, 15.0, 25.0])
    # wrap-around moves spikes past the window edge back to the start
    # (the function returns the sorted train, so the order matches shift=10)
    wrapped = circular_shift_train(train, 0.0, 30.0, 20.0)
    np.testing.assert_allclose(wrapped, [5.0, 15.0, 25.0])


def test_circular_shift_preserves_cyclic_gaps():
    rng = np.random.default_rng(21)
    times = np.sort(rng.uniform(0.0, 30000.0, 400)).astype(np.int64)
    for shift in (7, 1234, 55555):
        shifted = circular_shift_train(times, 0, 30000, shift)
        assert shifted.size == times.size
        assert shifted.min() >= 0 and shifted.max() < 30000
        np.testing.assert_allclose(
            np.sort(_cyclic_gaps(shifted, 0, 30000)),
            np.sort(_cyclic_gaps(times, 0, 30000)),
            rtol=0,
            atol=0,
        )


def test_circular_shift_zero_is_identity():
    t1, _ = _two_trains()
    np.testing.assert_array_equal(circular_shift_train(t1, START, STOP, 0.0), t1)


def test_circular_shift_needs_valid_window():
    with pytest.raises(ValueError, match="larger"):
        circular_shift_train(np.array([1.0]), 5.0, 5.0, 1.0)


def test_jitter_invariants():
    t1, _ = _two_trains()
    jittered = jitter_train(t1, 0.5, START, STOP, rng=17)
    assert jittered.size == t1.size
    assert jittered.min() >= START and jittered.max() <= STOP
    # window = 0 leaves the (sorted) train unchanged
    np.testing.assert_array_equal(jitter_train(t1, 0.0, START, STOP, rng=17), t1)
    with pytest.raises(ValueError, match="larger"):
        jitter_train(t1, 0.5, 5.0, 5.0, rng=1)


@pytest.mark.parametrize(
    "spikes_1, spikes_2, dt, expected",
    [
        # fully synchronous partner spikes, no edge effects
        (
            np.array([10.0, 30.0, 50.0, 70.0, 90.0]),
            np.array([11.0, 31.0, 51.0, 71.0, 91.0]),
            2.0,
            (1.0, (5, 5, 5, 0)),
        ),
        # no coincidences at all
        (
            np.array([10.0, 30.0, 50.0, 70.0, 90.0]),
            np.array([20.0, 40.0, 60.0, 80.0]),
            2.0,
            (-0.18, (0, 0, 0, 0)),
        ),
    ],
)
def test_sttc_analytic_micro_cases(spikes_1, spikes_2, dt, expected):
    index, pa, ka, pb, kb = sttc(spikes_1, spikes_2, dt=dt, start=0.0, stop=100.0)
    assert index == pytest.approx(expected[0], abs=1e-12)
    assert (pa, ka, pb, kb) == expected[1]


def test_sttc_guard_against_division_by_zero():
    # dt large enough that both trains tile the whole window; the naive
    # formula divides 0/0 while the numba version returns the limit value 1.
    train = np.array([10.0, 90.0])
    index = sttc(train, train.copy(), dt=60.0, start=0.0, stop=100.0)[0]
    assert index == 1.0
    with pytest.raises(ZeroDivisionError):
        sttc_python(
            train, train.copy(), train.size, train.size, dt=60.0, start=0.0, stop=100.0
        )


def test_sttc_matches_python_reference():
    t1, t2 = _two_trains()
    index, _, _, _, _ = sttc(t1, t2, dt=DT, start=START, stop=STOP)
    reference = sttc_python(t1, t2, t1.size, t2.size, dt=DT, start=START, stop=STOP)
    assert index == pytest.approx(reference, abs=1e-9)


@pytest.mark.parametrize("method", METHODS)
def test_null_centered_for_independent_trains(method):
    t1, t2 = _two_trains()
    dist = sttc_surrogate_dist(
        t1, t2, dt=DT, start=START, stop=STOP, method=method, reps=200, rng=31
    )
    assert dist.shape == (200,)
    assert np.all(np.abs(dist) <= 1.0 + 1e-12)
    assert abs(dist.mean()) < 0.1


@pytest.mark.parametrize("method", METHODS)
def test_detects_synchrony(method):
    t1, _ = _two_trains()
    observed = sttc(t1, t1.copy(), dt=DT, start=START, stop=STOP)[0]
    assert observed > 0.99
    kwargs = {"jitter_window": 10 * DT} if method == "jitter" else {}
    dist = sttc_surrogate_dist(
        t1,
        t1.copy(),
        dt=DT,
        start=START,
        stop=STOP,
        method=method,
        reps=200,
        rng=41,
        **kwargs,
    )
    p_value = surrogate_p_value(observed, dist)
    assert p_value <= 2 / 201 + 1e-12


def test_poisson_refractory_autofit_matches_explicit():
    # None must auto-fit the minimum IEI, giving the same null as passing it
    t1, t2 = _two_trains()
    dist_auto = sttc_surrogate_dist(
        t1, t2, dt=DT, start=START, stop=STOP, reps=50, rng=51
    )
    dist_explicit = sttc_surrogate_dist(
        t1,
        t2,
        dt=DT,
        start=START,
        stop=STOP,
        reps=50,
        rng=51,
        refractory_1=float(np.min(np.diff(t1))),
        refractory_2=float(np.min(np.diff(t2))),
    )
    np.testing.assert_array_equal(dist_auto, dist_explicit)


def test_unit_invariance_of_the_null():
    # ms-scaled inputs must give the same null as second-scaled inputs
    t1, t2 = _two_trains()
    scale = 1000.0
    for method in METHODS:
        dist_sec = sttc_surrogate_dist(
            t1, t2, dt=DT, start=START, stop=STOP, method=method, reps=40, rng=61
        )
        dist_ms = sttc_surrogate_dist(
            t1 * scale,
            t2 * scale,
            dt=DT * scale,
            start=START * scale,
            stop=STOP * scale,
            method=method,
            reps=40,
            rng=61,
        )
        np.testing.assert_allclose(dist_sec, dist_ms, rtol=1e-12, atol=1e-12)


def test_poisson_lognormal_null():
    t1, t2 = _two_trains()
    dist = sttc_surrogate_dist(
        t1, t2, dt=DT, start=START, stop=STOP, gen_type="lognormal", reps=50, rng=71
    )
    assert np.isfinite(dist).all()
    with pytest.raises(ValueError, match="poisson"):
        sttc_surrogate_dist(
            t1,
            t2,
            dt=DT,
            start=START,
            stop=STOP,
            gen_type="lognormal",
            refractory_1=0.01,
            reps=10,
            rng=1,
        )


def test_seeded_reproducibility_of_the_null():
    t1, t2 = _two_trains()
    for method in METHODS:
        kwargs = {"jitter_window": 0.2} if method == "jitter" else {}
        a = sttc_surrogate_dist(
            t1, t2, dt=DT, start=START, stop=STOP, method=method, reps=30,
            rng=81, **kwargs,
        )
        b = sttc_surrogate_dist(
            t1, t2, dt=DT, start=START, stop=STOP, method=method, reps=30,
            rng=81, **kwargs,
        )
        c = sttc_surrogate_dist(
            t1, t2, dt=DT, start=START, stop=STOP, method=method, reps=30,
            rng=82, **kwargs,
        )
        np.testing.assert_array_equal(a, b)
        assert not np.array_equal(a, c)


def test_surrogate_p_value_edges():
    dist = np.arange(100.0)
    # extreme observation: the add-one floor, never zero
    assert surrogate_p_value(1000.0, dist) == pytest.approx(2 / 101)
    assert surrogate_p_value(-1000.0, dist) == pytest.approx(2 / 101)
    # central observation: close to one
    assert 0.9 < surrogate_p_value(50.5, dist) <= 1.0
    # ties count as at least as extreme
    assert surrogate_p_value(50.0, dist) <= 1.0
    with pytest.raises(ValueError):
        surrogate_p_value(np.nan, dist)
    with pytest.raises(ValueError):
        surrogate_p_value(0.0, np.array([]))


def test_surrogate_dist_invalid_inputs():
    t1, t2 = _two_trains()
    base = dict(dt=DT, start=START, stop=STOP, reps=10, rng=1)
    with pytest.raises(ValueError, match="reps"):
        sttc_surrogate_dist(t1, t2, reps=0, **{k: v for k, v in base.items() if k != "reps"})
    with pytest.raises(ValueError, match="dt"):
        sttc_surrogate_dist(t1, t2, dt=0.0, **{k: v for k, v in base.items() if k != "dt"})
    with pytest.raises(ValueError, match="larger"):
        sttc_surrogate_dist(t1, t2, stop=START, **{k: v for k, v in base.items() if k != "stop"})
    with pytest.raises(ValueError, match="at least one spike"):
        sttc_surrogate_dist(t1, np.array([]), **base)
    with pytest.raises(ValueError, match="within"):
        sttc_surrogate_dist(t1, np.append(t2, STOP + 1.0), **base)
    with pytest.raises(ValueError, match="two spikes"):
        sttc_surrogate_dist(
            np.array([1.0]),
            t2,
            method="isi_shuffle",
            **{k: v for k, v in base.items() if k != "method"},
        )
    with pytest.raises(ValueError, match="Unknown method"):
        sttc_surrogate_dist(
            t1, t2, method="bogus", **{k: v for k, v in base.items() if k != "method"}
        )
    with pytest.raises(ValueError, match="min_shift"):
        sttc_surrogate_dist(
            t1, t2, method="circular_shift", min_shift=60.0,
            **{k: v for k, v in base.items() if k != "method"},
        )
    with pytest.raises(ValueError, match="refractory"):
        sttc_surrogate_dist(
            t1, t2, refractory_1=0.5,
            **{k: v for k, v in base.items() if k != "refractory_1"},
        )


def test_parallel_kernels_match_single_sttc():
    # the chunked parallel kernels must reproduce per-train sttc exactly
    from invivosuite.functions.spike_functions.sttc_methods import (
        _sttc_ragged_kernel,
        _sttc_rows_kernel,
        _sttc_shift_kernel,
    )

    rng = np.random.default_rng(91)
    mat1 = np.sort(rng.uniform(0.0, 100.0, (6, 40)), axis=1)
    mat2 = np.sort(rng.uniform(0.0, 100.0, (6, 35)), axis=1)
    out = np.empty(6)
    _sttc_rows_kernel(mat1, mat2, DT, START, STOP, out)
    for r in range(6):
        expected = sttc(mat1[r], mat2[r], dt=DT, start=START, stop=STOP)[0]
        assert out[r] == expected

    counts1 = (mat1 < 90.0).sum(axis=1)
    counts2 = (mat2 < 90.0).sum(axis=1)
    out = np.empty(6)
    _sttc_ragged_kernel(mat1, counts1, mat2, counts2, DT, START, STOP, out)
    for r in range(6):
        expected = sttc(
            mat1[r, : counts1[r]], mat2[r, : counts2[r]], dt=DT, start=START, stop=STOP
        )[0]
        assert out[r] == expected

    out = np.empty(6)
    _sttc_shift_kernel(mat1[0], mat2, DT, START, STOP, out)
    for r in range(6):
        expected = sttc(mat1[0], mat2[r], dt=DT, start=START, stop=STOP)[0]
        assert out[r] == expected


@pytest.mark.parametrize(
    "test_version", ["distribution", "shuffle", "shift", "jitter"]
)
def test_sttc_sig_returns_p_value_and_dist(test_version):
    t1, t2 = _two_trains()
    observed = sttc(t1, t2, dt=DT, start=START, stop=STOP)[0]
    p_value, dist = _sttc_sig(
        observed, t1, t2, dt=DT, start=START, end=STOP, reps=50, rng=95,
        test_version=test_version,
    )
    assert 0.0 < p_value <= 1.0
    assert dist.shape == (50,)


def test_legacy_poisson_wrapper():
    # rates + shapes directly; a (loc, scale) tuple shape must be honored
    dist = _gen_bootstrap_sttc(5.0, 5.0, 0.02, 0.02, DT, START, STOP, reps=40, rng=97)
    assert dist.shape == (40,) and np.isfinite(dist).all()
    dist_tup = _gen_bootstrap_sttc(
        5.0, 5.0, (0.01, 0.19), (0.01, 0.19), DT, START, STOP, reps=20, rng=98
    )
    assert np.isfinite(dist_tup).all()
    with pytest.raises(ValueError, match="refractory"):
        _gen_bootstrap_sttc(5.0, 5.0, 0.5, None, DT, START, STOP, reps=10, rng=1)


def test_legacy_wrappers_run():
    t1, t2 = _two_trains()
    dist = _shuffle_bootstrap_sttc(
        np.diff(t1), np.diff(t2), DT, START, STOP, reps=20, rng=99
    )
    assert dist.shape == (20,) and np.isfinite(dist).all()
    dist = _shift_bootstrap_sttc(t1, t2, DT, START, STOP, reps=20, rng=100)
    assert dist.shape == (20,) and np.isfinite(dist).all()
    dist = _jitter_bootstrap_sttc(t1, t2, DT, START, STOP, reps=20, rng=101)
    assert dist.shape == (20,) and np.isfinite(dist).all()


def test_iei_rotation_equals_circular_time_shift():
    # rotating the cyclic IEI sequence by k intervals is exactly a circular
    # time shift onto one of the train's own spike times: a train with n
    # spikes therefore has only n distinct rotation surrogates
    rng = np.random.default_rng(123)
    span = 10_000
    times = np.sort(rng.choice(np.arange(span), size=40, replace=False))
    n = times.size
    gaps = np.diff(np.concatenate([times, [times[0] + span]]))
    shifts = set()
    for i in range(n):
        rotated = np.sort((times[0] + np.cumsum(np.roll(gaps, -i))) % span)
        shift = int((times[0] - times[i]) % span)
        shifts.add(shift)
        shifted = circular_shift_train(times, 0, span, shift)
        np.testing.assert_array_equal(rotated.astype(shifted.dtype), shifted)
    assert len(shifts) == n  # all rotations are distinct surrogates


def test_surrogate_support_values():
    t1 = np.array([0, 30, 100, 250, 480, 700, 950], dtype=np.int64)
    t2 = np.array([25, 75, 200, 410, 640, 830, 975], dtype=np.int64)
    # integer circular shifts: floor(span - min_shift) - ceil(min_shift) + 1
    support = surrogate_support(
        t1, t2, dt=5.0, start=0, stop=1000, method="circular_shift", min_shift=5
    )
    assert support == 991
    # float spike times: a continuum of shifts
    assert surrogate_support(
        t1.astype(float), t2.astype(float), dt=5.0, start=0.0, stop=1000.0
    ) == np.inf
    # continuous nulls
    assert surrogate_support(t1, t2, dt=5.0, start=0, stop=1000, method="poisson") == np.inf
    assert surrogate_support(t1, t2, dt=5.0, start=0, stop=1000, method="jitter") == np.inf
    # isi_shuffle: multiset permutation counts of both IEI sequences
    a = np.array([0, 1, 2, 4], dtype=np.int64)  # IEIs [1, 1, 2] -> 3! / 2! = 3
    b = np.array([0, 1, 3, 6], dtype=np.int64)  # IEIs [1, 2, 3] -> 3! = 6
    assert (
        surrogate_support(a, b, dt=1.0, start=0, stop=10, method="isi_shuffle") == 18
    )


def test_surrogate_dist_warns_when_reps_exceed_support():
    t1 = np.array([0, 3, 10, 25, 48, 70, 95], dtype=np.int64)
    t2 = np.array([2, 15, 33, 51, 66, 84, 99], dtype=np.int64)
    with pytest.warns(UserWarning, match="distinct surrogates"):
        sttc_surrogate_dist(
            t1, t2, dt=2.0, start=0, stop=100, method="circular_shift",
            reps=200, rng=1,
        )
    # support-satisfying draws and continuous nulls must stay silent
    import warnings as _warnings

    with _warnings.catch_warnings():
        _warnings.simplefilter("error")
        sttc_surrogate_dist(
            t1, t2, dt=2.0, start=0, stop=100, method="circular_shift",
            reps=50, rng=1,
        )
        sttc_surrogate_dist(
            t1, t2, dt=2.0, start=0, stop=100, method="poisson", reps=200, rng=1
        )


def test_csm_tail_boundaries():
    from invivosuite.functions.spike_functions.sttc_methods import _CSMTail

    # all-zero exceedances: the CSM rule (n+1) b(n, alpha, S_n) <= eps fires
    # around n ~ 380 for alpha = eps = 0.025 and decides "reject"
    tail = _CSMTail(0.025, 0.025, min_reps=1)
    decision = tail.update(np.zeros(1000, dtype=np.int64))
    assert decision == "reject"
    assert 350 <= tail.tau_n <= 420
    assert tail.tau_s == 0
    # a fired tail is frozen
    assert tail.update(np.ones(10, dtype=np.int64)) is None
    # frequent exceedances stop immediately as "not_reject"
    tail = _CSMTail(0.025, 0.025, min_reps=1)
    rng = np.random.default_rng(7)
    decision = tail.update(rng.uniform(0, 1, 2000) < 0.5)
    assert decision == "not_reject"
    assert tail.tau_n <= 50
    # min_reps delays the decision
    tail = _CSMTail(0.025, 0.025, min_reps=10_000)
    assert tail.update(np.zeros(999, dtype=np.int64)) is None
    assert tail.state == "running"


def test_csm_tail_error_rates():
    # empirical resampling risk of the CSM tail rule at the threshold and away
    # from it (Ding, Gandy & Hahn 2020, Theorem 1: RR < eps uniformly)
    from invivosuite.functions.spike_functions.sttc_methods import _CSMTail

    alpha, eps, sims = 0.025, 0.025, 400
    rng = np.random.default_rng(31)

    def rate(p):
        decisions = []
        for _ in range(sims):
            tail = _CSMTail(alpha, eps, min_reps=1)
            indicators = rng.uniform(0.0, 1.0, 20_000) < p
            out = tail.update(indicators)
            decisions.append(out if out is not None else "inconclusive")
        return {d: decisions.count(d) / sims for d in ("reject", "not_reject")}

    at_threshold = rate(alpha)
    assert at_threshold["reject"] <= 0.06  # RR bound: < eps = 0.025 (+ slack)
    assert rate(0.5)["reject"] <= 0.06  # far above the threshold
    assert rate(0.01)["not_reject"] <= 0.06  # below the threshold
    assert rate(0.5)["not_reject"] > 0.9  # power on the not-reject side


def test_sttc_significance_rejects_synchrony():
    t1, _ = _two_trains()
    res = sttc_significance(t1, t1.copy(), dt=DT, start=START, stop=STOP, rng=201)
    assert res.decision == "reject"
    assert res.reps < 5_000  # early stop well before the cap
    assert res.p_value <= 0.05
    assert res.ci_high <= 0.025 + 1e-12  # interval certified below alpha / 2
    assert res.tail in ("right", "left")
    assert res.surrogates.shape == (res.reps,)


def test_sttc_significance_null_pair_not_rejected():
    t1, t2 = _two_trains()
    res = sttc_significance(t1, t2, dt=DT, start=START, stop=STOP, rng=202)
    assert res.decision in ("fail_to_reject", "inconclusive")
    assert res.reps <= 10_000
    if res.decision == "fail_to_reject":
        assert res.p_value > 0.05
        assert res.ci_low >= 0.025 - 1e-12
    assert res.tail == "none"


def test_sttc_significance_reproducible():
    t1, t2 = _two_trains()
    a = sttc_significance(t1, t2, dt=DT, start=START, stop=STOP, rng=203)
    b = sttc_significance(t1, t2, dt=DT, start=START, stop=STOP, rng=203)
    c = sttc_significance(t1, t2, dt=DT, start=START, stop=STOP, rng=204)
    assert (a.decision, a.reps, a.p_value, a.tail) == (
        b.decision,
        b.reps,
        b.p_value,
        b.tail,
    )
    np.testing.assert_array_equal(a.surrogates, b.surrogates)
    assert not np.array_equal(a.surrogates, c.surrogates)


def test_sttc_significance_invalid_params():
    t1, t2 = _two_trains()
    base = dict(dt=DT, start=START, stop=STOP, rng=1)
    with pytest.raises(ValueError, match="alpha"):
        sttc_significance(t1, t2, alpha=0.0, **base)
    with pytest.raises(ValueError, match="risk_eps"):
        sttc_significance(t1, t2, risk_eps=1.0, **base)
    with pytest.raises(ValueError, match="max_reps"):
        sttc_significance(t1, t2, max_reps=0, **base)
    with pytest.raises(ValueError, match="min_reps"):
        sttc_significance(t1, t2, min_reps=100, max_reps=50, **base)
    with pytest.raises(ValueError, match="chunk_reps"):
        sttc_significance(t1, t2, chunk_reps=0, **base)


def test_sttc_significance_power_on_synchronized_pairs():
    rng = np.random.default_rng(55)
    for _ in range(5):
        a = gen_spike_train(STOP, 5.0, rng=int(rng.integers(1e9)))
        b = np.sort(a + rng.uniform(0.0, DT / 2, a.size))
        res = sttc_significance(
            a, b, dt=DT, start=START, stop=STOP, rng=int(rng.integers(1e9))
        )
        assert res.decision == "reject"


def test_sttc_significance_unconditional_level():
    # under truly independent trains the empirical "reject" rate must match
    # alpha (the sequential guarantee keeps the level intact)
    rng = np.random.default_rng(77)
    rejects = 0
    sims = 100
    for _ in range(sims):
        a = gen_spike_train(STOP, 3.0, rng=int(rng.integers(1e9)))
        b = gen_spike_train(STOP, 3.0, rng=int(rng.integers(1e9)))
        res = sttc_significance(
            a, b, dt=0.02, start=START, stop=STOP,
            max_reps=2000, min_reps=50, rng=int(rng.integers(1e9)),
        )
        rejects += res.decision == "reject"
    assert rejects <= 12  # expected ~ alpha * sims = 5