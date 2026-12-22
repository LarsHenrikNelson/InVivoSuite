"""Tests for the point-process GLM null (``GLMNull``) with the STTC.

Phase 5 of roadmap/structure-aware-surrogates.md: dispatch, then level and
power on the questions the null exists for: synchrony beyond the units'
firing patterns, and beyond a drive supplied as covariate.
"""

from typing import Any

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter1d

from invivosuite.functions import surrogates
from invivosuite.functions.spike_functions.sttc_methods import (
    GLMNull,
    sttc,
    sttc_significance,
    sttc_surrogate_dist,
    surrogate_p_value,
    surrogate_support,
)

START, STOP = 0.0, 200.0
GRID = np.arange(0.0, STOP + 0.005, 0.01)
HISTORY = 0.1


def _bursts(rng, onsets):
    """Five spikes ~4 ms apart at every onset."""
    trains = [o + np.cumsum(rng.uniform(0.5, 1.5, 5) * 0.004) for o in onsets]
    times = np.sort(np.concatenate(trains))
    return times[times <= STOP]


def _onsets(rng, rate):
    return np.sort(rng.uniform(START, STOP, rng.poisson(rate * STOP)))


def _drive(rng, tau):
    """Log of a log-normal rate modulation of timescale ``tau``."""
    noise = gaussian_filter1d(rng.standard_normal(GRID.size), tau / 0.01)
    return noise / noise.std()


def _driven_onsets(rng, log_rate, rate):
    weight = np.exp(log_rate[:-1])
    counts = rng.poisson(weight / weight.mean() * rate * 0.01)
    bins = np.repeat(np.arange(counts.size), counts)
    return (bins + rng.random(bins.size)) * 0.01


def _p_value(x, y, null, dt, seed, reps=100):
    observed = sttc(x, y, dt=dt, start=START, stop=STOP)[0]
    dist = sttc_surrogate_dist(
        x, y, dt=dt, start=START, stop=STOP, null=null, reps=reps, rng=seed
    )
    return surrogate_p_value(observed, dist)


# ------------------------------------------------------------- dispatch


def test_history_is_required_and_support_is_unbounded():
    t = np.array([1.0, 2.0, 3.0])
    for null in ("glm", GLMNull()):
        with pytest.raises(ValueError, match="GLMNull needs history"):
            surrogates.prepare_null(t, t, START, STOP, null)
    null = GLMNull(history=HISTORY)
    assert surrogate_support(t, t, 0.01, START, STOP, null) == np.inf


def test_parameters_reach_the_fits():
    rng = np.random.default_rng(0)
    x, y = _onsets(rng, 5.0), _onsets(rng, 3.0)
    drive = (GRID, _drive(rng, 1.0))
    options: dict[str, Any] = dict(
        history=0.05, bin_size=0.002, recent_spikes=3, lag_dependent=False,
        n_basis=5, ridge=2.0,
    )
    null = GLMNull(covariates_2=drive, **options)
    prep = surrogates.prepare_null(x, y, START, STOP, null)
    for fit, times, covariates in zip(prep.params, (x, y), (None, drive)):
        expected = surrogates.fit_glm(
            times, START, STOP, covariates=covariates, **options
        )
        np.testing.assert_array_equal(fit.intensity, expected.intensity)
        assert fit.history.shape == (3, 25)
    assert not prep.params[0].drive.any()
    assert prep.params[1].drive.any()


def test_seeded_significance_is_reproducible():
    rng = np.random.default_rng(1)
    x, y = _bursts(rng, _onsets(rng, 1.0)), _onsets(rng, 5.0)
    results = [
        sttc_significance(
            x, y, dt=0.01, start=START, stop=STOP, null=GLMNull(history=HISTORY),
            max_reps=300, rng=7,
        )
        for _ in range(2)
    ]
    assert results[0].p_value == results[1].p_value
    assert results[0].decision == results[1].decision


# ------------------------------------------------------- level and power


@pytest.mark.parametrize("history", [0.0, HISTORY])
def test_level_on_poisson_trains(history):
    rng = np.random.default_rng(2)
    null = GLMNull(history=history, bin_size=0.001)
    rejected = sum(
        _p_value(_onsets(rng, 5.0), _onsets(rng, 5.0), null, 0.01, i) <= 0.05
        for i in range(40)
    )
    assert rejected <= 6


@pytest.mark.parametrize("dt", [0.005, 0.05])
def test_level_and_power_on_bursty_trains(dt):
    rng = np.random.default_rng(3)
    null = GLMNull(history=HISTORY)
    independent = synchronous = 0
    for i in range(30):
        x, y = _onsets(rng, 1.0), _onsets(rng, 1.0)
        shared = _onsets(rng, 0.25)
        x2, y2 = (np.sort(np.r_[shared, o[o.size // 4 :]]) for o in (x, y))
        pairs = [[_bursts(rng, o) for o in pair] for pair in ((x, y), (x2, y2))]
        independent += _p_value(*pairs[0], null, dt, i) <= 0.05
        synchronous += _p_value(*pairs[1], null, dt, i) <= 0.05
    assert independent <= 5
    assert synchronous >= 28


def test_supplied_drive_is_explained():
    # bursts of both units follow the same 100 ms drive; only the default,
    # lag-dependent covariate effect explains the resulting co-occurrence
    rng = np.random.default_rng(4)
    nulls = {"none": 0, "additive": 0, "lag-dependent": 0}
    for i in range(20):
        log_rate = _drive(rng, 0.1)
        x, y = (_bursts(rng, _driven_onsets(rng, log_rate, 1.0)) for _ in "ab")
        null = GLMNull(
            history=HISTORY,
            covariates_1=(GRID, log_rate), covariates_2=(GRID, log_rate),
        )
        for name, model in (
            ("none", GLMNull(history=HISTORY)),
            ("additive", null._replace(lag_dependent=False)),
            ("lag-dependent", null),
        ):
            nulls[name] += _p_value(x, y, model, 0.025, i) <= 0.05
    assert nulls["none"] >= 17
    assert nulls["additive"] >= 14
    assert nulls["lag-dependent"] <= 4
