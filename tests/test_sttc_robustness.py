"""Regression tests for the STTC robustness review (2026-12).

Each test pins one defect that was found and fixed:

* ``sequential_mc_test`` only reported "fail_to_reject" when both tails
  certified in the same chunk, so clear non-significant observations ran to
  ``max_reps`` and came back "inconclusive".
* ``run_T`` returned negative coverage for spikes outside the window and
  ``sttc`` did not validate its inputs.
* An empty train returned STTC 0 ("uncorrelated") instead of ``nan``.
* Non-finite surrogates were counted in the p-value denominator.
* ``min_shift=0`` double-counted the identity circular shift.
* One empty renewal surrogate aborted a whole ``sttc_surrogate_dist`` call.
* ``cluster_spike_ids`` dropped a spike exactly at ``start``.
* ``SExpDecay.fit`` raised on data without a positive decay.
* ``create_sttc_graph`` crashed on isolated nodes and turned ``nan`` into
  edge weights.
"""

import warnings

import numpy as np
import pytest
from scipy import stats

from invivosuite.functions import surrogates
from invivosuite.functions.spike_functions.intrinsic_timescale import (
    SExpDecay,
    _sttc_positive_lags,
)
from invivosuite.functions.spike_functions.network_functions import (
    create_sttc_graph,
)
from invivosuite.functions.spike_functions.sttc_methods import (
    CircularShiftNull,
    PoissonNull,
    run_T,
    sttc,
    sttc_surrogate_dist,
    surrogate_support,
)

# --------------------------------------------------------------------------
# sequential_mc_test
# --------------------------------------------------------------------------


@pytest.mark.parametrize("seed", range(10))
def test_sequential_fail_to_reject_when_tails_certify_in_different_chunks(seed):
    # one-tail p = 0.06 (two-sided 0.12): the far tail certifies in the
    # first chunk, the near tail several chunks later. The old loop needed
    # both in the same chunk and returned "inconclusive" after 10000 draws.
    observed = stats.norm.isf(0.06)
    rng = np.random.default_rng(seed)
    res = surrogates.sequential_mc_test(observed, rng.standard_normal)
    assert res.decision == "fail_to_reject"
    assert res.reps < 10_000
    assert res.tail == "none"
    # the reported interval is the one that certified the decision
    assert res.ci_low > 0.025


def test_sequential_reported_interval_backs_the_decision():
    # reject: the deciding tail's interval lies below alpha / 2
    rng = np.random.default_rng(1)
    res = surrogates.sequential_mc_test(stats.norm.isf(0.002), rng.standard_normal)
    assert res.decision == "reject" and res.tail == "right"
    assert res.ci_high < 0.025
    rng = np.random.default_rng(1)
    res = surrogates.sequential_mc_test(stats.norm.ppf(0.002), rng.standard_normal)
    assert res.decision == "reject" and res.tail == "left"
    assert res.ci_high < 0.025


def test_sequential_ignores_nan_surrogates():
    # nan surrogates belong to neither tail; counting them as non-exceedances
    # would push towards "reject"
    rng = np.random.default_rng(0)

    def half_nan(rows):
        out = rng.standard_normal(rows)
        out[::2] = np.nan
        return out

    with pytest.warns(UserWarning, match="non-finite"):
        res = surrogates.sequential_mc_test(0.0, half_nan)
    assert res.decision == "fail_to_reject"
    assert res.surrogates.size == res.reps
    assert np.isnan(res.surrogates).any()
    assert np.isfinite(res.p_value) and res.p_value > 0.05


def test_sequential_rejects_nonfinite_observed_and_all_nan_null():
    with pytest.raises(ValueError, match="observed"):
        surrogates.sequential_mc_test(np.nan, np.zeros)
    with pytest.raises(ValueError, match="unmeasurable"):
        surrogates.sequential_mc_test(
            0.0, lambda rows: np.full(rows, np.nan), max_reps=50, min_reps=10
        )


def test_csm_interval_without_draws_is_uninformative():
    assert surrogates.csm_interval(0, 0, 0.025) == (0.0, 1.0)


# --------------------------------------------------------------------------
# surrogate_p_value
# --------------------------------------------------------------------------


def test_p_value_excludes_nan_surrogates():
    dist = np.array([0.0, 1.0, 2.0, 3.0, np.nan, np.nan])
    with pytest.warns(UserWarning, match="2 of 6"):
        p = surrogates.surrogate_p_value(2.5, dist)
    assert p == pytest.approx(surrogates.surrogate_p_value(2.5, dist[:4]))
    with pytest.raises(ValueError, match="finite"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            surrogates.surrogate_p_value(0.0, np.array([np.nan]))


# --------------------------------------------------------------------------
# run_T / sttc input handling
# --------------------------------------------------------------------------


def test_run_T_ignores_tiles_outside_window():
    # the old chain logic returned -385 here
    assert run_T(np.array([10.0, 500.0]), 5.0, 0.0, 100.0) == pytest.approx(10.0)
    assert run_T(np.array([-50.0, 10.0]), 5.0, 0.0, 100.0) == pytest.approx(10.0)
    assert run_T(np.array([200.0, 300.0]), 5.0, 0.0, 100.0) == 0.0
    assert run_T(np.array([], dtype=np.float64), 5.0, 0.0, 100.0) == 0.0
    # integer trains and an integer dt
    assert run_T(np.array([10, 20], dtype=np.int64), 2, 0, 100) == pytest.approx(8.0)


@pytest.mark.parametrize(
    "train",
    [
        np.array([10.0, 500.0]),  # past stop
        np.array([-1.0, 10.0]),  # before start
        np.array([20.0, 10.0]),  # unsorted
        np.array([10.0, np.nan]),  # non-finite
    ],
)
def test_sttc_rejects_invalid_trains(train):
    other = np.array([5.0, 50.0])
    with pytest.raises(ValueError, match="sorted"):
        sttc(train, other, 1.0, 0.0, 100.0)
    with pytest.raises(ValueError, match="sorted"):
        sttc(other, train, 1.0, 0.0, 100.0)


def test_sttc_rejects_bad_dt_and_window():
    a = np.array([1.0, 2.0])
    with pytest.raises(ValueError, match="dt"):
        sttc(a, a, 0.0, 0.0, 10.0)
    with pytest.raises(ValueError, match="dt"):
        sttc(a, a, -1.0, 0.0, 10.0)
    with pytest.raises(ValueError, match="stop"):
        sttc(a, a, 1.0, 10.0, 10.0)


def test_sttc_accepts_spikes_on_window_edges_and_uint_times():
    a = np.array([0, 50, 100], dtype=np.uint64)
    b = np.array([1, 49, 99], dtype=np.uint64)
    index = sttc(a, b, 2, 0, 100)[0]
    assert np.isfinite(index) and index > 0.9


def test_sttc_empty_train_is_unmeasurable():
    empty = np.array([], dtype=np.float64)
    full = np.array([1.0, 2.0])
    for out in (sttc(empty, full, 1.0, 0.0, 10.0), sttc(full, empty, 1.0, 0.0, 10.0)):
        assert np.isnan(out[0])
        assert out[1:] == (0, 0, 0, 0)


# --------------------------------------------------------------------------
# surrogate nulls
# --------------------------------------------------------------------------


def test_circular_shift_support_has_no_duplicate_identity_shift():
    t1 = np.array([10, 20])
    t2 = np.array([30, 40])
    support = surrogate_support(t1, t2, 1, 0, 100, CircularShiftNull(min_shift=0))
    assert support == 100  # shifts 0..99; 100 == 0 modulo the span
    # positive min_shift is unaffected: floor(span - m) - ceil(m) + 1
    support = surrogate_support(t1, t2, 1, 0, 100, CircularShiftNull(min_shift=5))
    assert support == 91


def test_circular_shift_min_shift_zero_draws_distinct_realizations():
    t1 = np.array([1, 5])
    t2 = np.array([3])
    prep = surrogates.prepare_null(t1, t2, 0, 10, CircularShiftNull(min_shift=0))
    draw = surrogates.SurrogateStream(prep, 0).draw(4000)
    assert draw.mat2 is not None
    values, counts = np.unique(draw.mat2[:, 0], return_counts=True)
    assert values.size == 10  # 0..9: the duplicated identity is gone
    assert counts.min() > 300  # roughly uniform over the 10 shifts


def test_renewal_null_redraws_empty_surrogates():
    # one spike in a long window: ~37% of renewal surrogates are empty; the
    # old generator raised for the whole call
    t1 = np.array([50.0])
    t2 = np.array([40.0, 60.0])
    null = PoissonNull(refractory_1=0.0, refractory_2=0.0)
    dist = sttc_surrogate_dist(t1, t2, 1.0, 0.0, 100.0, null=null, reps=500, rng=3)
    assert dist.shape == (500,)
    # no empty train is left, so every value is a defined STTC
    assert np.isfinite(dist).all()


# --------------------------------------------------------------------------
# iSTTC lags and the decay fit
# --------------------------------------------------------------------------


def test_positive_lags_tolerate_rounding_at_window_edges():
    # lags and timestamps that are not exactly representable must not be
    # rejected by the validating sttc after the window shift
    rng = np.random.default_rng(2)
    times = np.sort(rng.uniform(0.1, 0.7, 100))
    lags, vals = _sttc_positive_lags(times, times, 0.001, 25, 0.3, 0.1, 0.7)
    assert lags.shape == vals.shape == (25,)
    assert vals[0] == 1.0  # identical trains at lag 0
    assert np.isfinite(vals).all()


def test_positive_lags_with_no_spikes_are_nan():
    times = np.array([1.0, 2.0])
    _, vals = _sttc_positive_lags(times, times, 0.1, 3, 5.0, 0.0, 10.0)
    assert np.isnan(vals[-1])  # lag 5: no spike of train 1 in [5, 10]


def test_sexpdecay_fits_a_decay():
    x = np.linspace(0, 100, 30)
    y = 0.8 * np.exp(-x / 20.0) + 0.05
    fit = SExpDecay()
    params = fit.fit(x, y)
    assert fit.fit_success
    assert params.tau == pytest.approx(20.0, rel=1e-3)
    np.testing.assert_allclose(fit.predict(x), y, atol=1e-6)


@pytest.mark.parametrize(
    "x, y",
    [
        (np.linspace(0, 10, 10), -np.ones(10)),  # no positive value
        (np.zeros(10), np.ones(10)),  # no positive lag
        (np.array([1.0, 2.0, 3.0]), np.array([1.0, 0.5, 0.2])),  # too few
        (np.full(5, np.nan), np.full(5, np.nan)),  # nothing finite
    ],
)
def test_sexpdecay_degenerate_data_gives_nan(x, y):
    fit = SExpDecay()
    params = fit.fit(x, y)
    assert not fit.fit_success
    assert np.isnan(params.tau)
    assert np.isnan(fit.predict(np.array([1.0, 2.0]))).all()


def test_sexpdecay_drops_nonfinite_points():
    x = np.linspace(0, 100, 30)
    y = 0.8 * np.exp(-x / 20.0)
    y[[3, 7]] = np.nan
    fit = SExpDecay()
    assert fit.fit(x, y).tau == pytest.approx(20.0, rel=1e-3)


# --------------------------------------------------------------------------
# graph and manager wiring
# --------------------------------------------------------------------------


def test_sttc_graph_skips_nan_and_keeps_isolated_units():
    c1 = np.array([1, 1, 2])
    c2 = np.array([2, 3, 3])
    values = np.array([0.4, np.nan, 0.1])
    graph = create_sttc_graph(
        c1,
        c2,
        values,
        node_args={"cluster_id": np.array([1, 2, 3, 4]), "rate": np.arange(4.0)},
    )
    assert graph.number_of_nodes() == 4
    assert graph.graph["n_units"] == 4
    assert not graph.has_edge(1, 3)
    assert graph.edges[1, 2]["weight"] == 0.4
    assert graph.nodes[4]["rate"] == 3.0  # isolated node: used to raise


def test_cluster_spike_ids_includes_spike_at_window_start(synthetic_manager):
    mgr = synthetic_manager
    cid = mgr.cluster_ids[0]
    first = np.flatnonzero(mgr.spike_clusters == cid)[0]
    start = int(mgr.spike_times[first])
    ids = mgr.cluster_spike_ids(cid, start=start, end=start + 10_000)
    assert first in ids


def test_compute_sttc_unit_without_spikes_is_nan(synthetic_manager):
    mgr = synthetic_manager
    # a window holding spikes of only some units leaves the others empty
    first = int(mgr.spike_times.min())
    counts = {
        cid: mgr.cluster_spike_ids(cid, start=first, end=first + 1).size
        for cid in mgr.cluster_ids
    }
    if all(counts.values()):
        pytest.skip("every unit fires in the first sample")
    data = mgr.compute_sttc(dt=10.0, start=first, end=first + 1, output_type="sample")
    empty = {cid for cid, n in counts.items() if n == 0}
    for i in range(data["sttc"].size):
        if data["cluster1_id"][i] in empty or data["cluster2_id"][i] in empty:
            assert np.isnan(data["sttc"][i])
