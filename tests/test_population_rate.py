"""Tests for the population rate profiles (``PopulationRate``).

Phase 3c of roadmap/structure-aware-surrogates.md: profile construction
(leave-out, weighting, groups, units), the coupling fit, then STTC level and
power on simulated populations with a shared drive.
"""

from typing import Any

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter1d

from invivosuite.functions.spike_functions.sttc_methods import (
    OperationalDitherNull,
    sttc,
    sttc_surrogate_dist,
    surrogate_p_value,
)
from invivosuite.functions.surrogates import PopulationRate

STOP = 200.0
STEP = 0.01
EDGES = np.linspace(0.0, STOP, int(STOP / STEP) + 1)


def _drive(rng, tau):
    """Shared log-normal modulation of timescale ``tau``: >= -1, mean 0."""
    g = gaussian_filter1d(rng.standard_normal(EDGES.size - 1), tau / STEP, mode="wrap")
    x = np.exp(0.8 * g / g.std())
    return x / x.mean() - 1.0


def _train(rng, rate):
    k = rng.poisson(rate * STEP)
    return np.sort(np.repeat(EDGES[:-1], k) + rng.uniform(0.0, STEP, k.sum()))


def _population(rng, n_units, tau, coupling, rate=5.0):
    x = _drive(rng, tau)
    return [_train(rng, rate * (1.0 + c * x)) for c in np.broadcast_to(coupling, n_units)]


# -------------------------------------------------------- construction


def test_tested_pair_and_excluded_units_do_not_shape_the_profile():
    rng = np.random.default_rng(1)
    trains = _population(rng, 12, 0.2, 0.8)
    ref = PopulationRate(trains, 0.0, STOP).pair(0, 1, exclude=[2])
    # replacing the left-out trains leaves the population rate unchanged
    other = [*(np.sort(rng.uniform(0, STOP, 900)) for _ in range(3)), *trains[3:]]
    pop = PopulationRate(other, 0.0, STOP)
    new = pop.pair(0, 1, exclude=[2])
    dev = (ref.rate_1[1] - 1.0) / ref.coupling_1
    np.testing.assert_allclose((new.rate_1[1] - 1.0) / new.coupling_1, dev, atol=1e-9)
    # and unit 2 does contribute when it is not excluded
    kept = pop.pair(0, 1)
    assert np.abs((kept.rate_1[1] - 1.0) / kept.coupling_1 - dev).max() > 0.01


@pytest.mark.parametrize("weighting", ["spikes", "equal"])
def test_subtracted_totals_equal_a_population_built_without_the_pair(weighting):
    trains = _population(np.random.default_rng(2), 10, 0.2, 0.8)
    a = PopulationRate(trains, 0.0, STOP, weighting=weighting).pair(0, 1)
    silent = [np.empty(0)] * 2 + trains[2:]
    dev = PopulationRate(silent, 0.0, STOP, weighting=weighting)._deviation(None, set())
    np.testing.assert_allclose(a.rate_1[1], 1.0 + a.coupling_1 * dev, atol=1e-9)


def test_equal_weighting_stops_fast_units_from_dominating():
    rng = np.random.default_rng(3)
    x = _drive(rng, 0.5)
    # one fast unit without modulation, many slow units that follow the drive
    trains = [_train(rng, 2.0 * (1.0 + x)) for _ in range(20)]
    trains.append(_train(rng, np.full(x.size, 200.0)))

    def corr(weighting):
        r = PopulationRate(trains, 0.0, STOP, smoothing=0.2, weighting=weighting)
        return np.corrcoef(r.pair(0, 1).rate_1[1][1:-1],
                           np.interp(r._times[1:-1], EDGES[:-1], x))[0, 1]

    assert corr("equal") > corr("spikes") + 0.05


def test_min_rate_drops_contributors_but_they_can_be_tested():
    rng = np.random.default_rng(4)
    trains = _population(rng, 6, 0.2, 0.8)
    slow = np.sort(rng.uniform(0, STOP, 10))  # 0.05 Hz
    ref = PopulationRate(trains, 0.0, STOP).pair(0, 1)
    pop = PopulationRate([*trains, slow], 0.0, STOP)
    np.testing.assert_array_equal(pop.pair(0, 1).rate_1[1], ref.rate_1[1])
    assert np.isfinite(pop.pair(0, 6).coupling_2)
    with pytest.raises(ValueError, match="No unit is left"):
        PopulationRate(trains, 0.0, STOP, min_rate=1000.0).pair(0, 1)


def test_groups_use_their_own_population():
    rng = np.random.default_rng(5)
    a, b = _population(rng, 15, 0.3, 0.9), _population(rng, 15, 0.3, 0.9)
    pop = PopulationRate(a + b, 0.0, STOP, groups=["CA1"] * 15 + ["CA3"] * 15)
    res = pop.pair(0, 15)
    alone_a = PopulationRate(a, 0.0, STOP).pair(0, 1, exclude=[])
    assert abs(res.coupling_1 - 1.0) < 0.3 and abs(res.coupling_2 - 1.0) < 0.3
    assert np.corrcoef(res.rate_1[1], alone_a.rate_1[1])[0, 1] > 0.95
    assert abs(np.corrcoef(res.rate_1[1], res.rate_2[1])[0, 1]) < 0.2


def test_time_unit_does_not_matter():
    trains = _population(np.random.default_rng(6), 8, 0.2, 0.8)
    sec = PopulationRate(trains, 0.0, STOP).pair(0, 1)
    ms = PopulationRate([t * 1e3 for t in trains], 0.0, STOP * 1e3, fs=1e3).pair(0, 1)
    np.testing.assert_allclose(ms.rate_1[0], sec.rate_1[0] * 1e3)
    np.testing.assert_allclose(ms.coupling_1, sec.coupling_1, atol=1e-3)


def test_invalid_input():
    trains = _population(np.random.default_rng(7), 4, 0.2, 0.5)
    invalid: list[dict[str, Any]] = [
        {"fs": 0.0}, {"smoothing": 0.0}, {"min_rate": -1.0}, {"weighting": "x"},
        {"groups": [0, 1]},
    ]
    for kwargs in invalid:
        with pytest.raises(ValueError):
            PopulationRate(trains, 0.0, STOP, **kwargs)
    with pytest.raises(ValueError, match="lie in"):
        PopulationRate([*trains, np.array([STOP + 1.0])], 0.0, STOP)
    with pytest.raises(ValueError, match="lie in"):
        PopulationRate([*trains, np.array([np.nan])], 0.0, STOP)
    with pytest.raises(ValueError, match="sample rate"):  # samples without fs
        PopulationRate([t * 40_000 for t in trains], 0.0, STOP * 40_000)
    with pytest.raises(IndexError):
        PopulationRate(trains, 0.0, STOP).pair(0, 4)


# ------------------------------------------------------------ coupling


def test_coupling_is_recovered_including_negative_and_zero():
    rng = np.random.default_rng(8)
    x = _drive(rng, 0.5)
    x = np.clip(x, -1.0, 1.5)
    x -= x.mean()
    true = np.array([-0.5, 0.0, 0.4, 0.8])
    tested = [_train(rng, 10.0 * (1.0 + c * x)) for c in true]
    others = [_train(rng, 5.0 * (1.0 + x)) for _ in range(150)]  # coupling 1
    pop = PopulationRate(tested + others, 0.0, STOP)
    fitted = [pop.pair(i, 4).coupling_1 for i in range(4)]
    np.testing.assert_allclose(fitted, true, atol=0.15)
    for i in range(4):
        assert pop.pair(i, 4).rate_1[1].min() >= 0.0


# --------------------------------------------------------- level / power


def _rejections(rng, dt, n_pairs, planted, smoothing=0.05):
    rejects = 0
    for _ in range(n_pairs):
        trains = _population(rng, 60, 0.05, rng.uniform(0.3, 1.0, 60))
        a, b = trains[:2]
        if planted:
            m = a.size // 10
            shared = rng.choice(a, m, replace=False) + rng.uniform(-dt, dt, m)
            b = np.concatenate([rng.choice(b, b.size - m, replace=False), shared])
            b = trains[1] = np.sort(np.clip(b, 0.0, STOP))
        rates = PopulationRate(trains, 0.0, STOP, smoothing=smoothing).pair(0, 1)
        null = OperationalDitherNull(rate_1=rates.rate_1, rate_2=rates.rate_2)
        dist = sttc_surrogate_dist(a, b, dt, 0.0, STOP, null, reps=199, rng=rng)
        rejects += surrogate_p_value(float(sttc(a, b, dt, 0.0, STOP)[0]), dist) <= 0.05
    return rejects


def test_level_under_shared_fast_drive_needs_a_narrow_kernel():
    default = _rejections(np.random.default_rng(9), 0.075, 30, planted=False)
    wide = _rejections(np.random.default_rng(9), 0.075, 30, False, smoothing=1.0)
    assert default <= 5  # measured 4/30
    assert wide >= default + 10  # measured 24/30


def test_power_on_synchrony_beyond_the_population_rate():
    got = _rejections(np.random.default_rng(10), 0.025, 10, planted=True)
    assert got >= 8  # measured 10/10
