"""Tests for the point-process GLM (``functions.surrogates.glm``).

Phase 5 of roadmap/structure-aware-surrogates.md: the likelihood kernel
against a dense reference, parameter recovery, goodness of fit, and what the
simulated trains keep.
"""

from typing import Any

import numpy as np
import pytest

from invivosuite.functions.surrogates import fit_glm, simulate_glm
from invivosuite.functions.surrogates.glm import _glm_pass, _raised_cosines

START, STOP = 0.0, 200.0


def _poisson(rng, rate):
    return np.sort(rng.uniform(START, STOP, rng.poisson(rate * (STOP - START))))


def _regular_bursts(rng, onsets):
    trains = [o + np.cumsum(rng.uniform(0.5, 1.5, 5) * 0.004) for o in onsets]
    times = np.sort(np.concatenate(trains))
    return times[times <= STOP]


def _messy_bursts(rng, onsets):
    """2-8 spikes with log-normal ISIs, plus 2 Hz single spikes."""
    trains = [
        o + np.r_[0, np.cumsum(0.008 * np.exp(0.6 * rng.standard_normal(k)))]
        for o, k in zip(onsets, rng.integers(1, 8, onsets.size))
    ]
    times = np.sort(np.concatenate([*trains, _poisson(rng, 2.0)]))
    return times[times <= STOP]


def _short_isis(times):
    return np.mean(np.diff(times) < 0.01)


def _dense_design(bins, basis, n_filters, shared, cov, n_bands, n):
    n_lags, n_basis = basis.shape
    hist = np.zeros((n, n_filters, n_basis))
    bands = np.zeros((n, n_bands))
    for t in range(n):
        past = bins[bins < t][::-1]
        lags = t - past - 1
        for r, lag in enumerate(lags):
            if lag < n_lags and (shared or r < n_filters):
                hist[t, 0 if shared else r] += basis[lag]
        if n_bands > 1 and lags.size and lags[0] < n_lags:
            bands[t, :-1] = basis[lags[0]]
        else:
            bands[t, -1] = 1.0
    drive = (bands[:, :, None] * cov[:, None, :]).reshape(n, -1)
    return np.column_stack([np.ones(n), hist.reshape(n, -1), drive])


@pytest.mark.parametrize("shared", [False, True])
@pytest.mark.parametrize("lag_dependent", [False, True])
@pytest.mark.parametrize("n_cov", [0, 3])
def test_likelihood_matches_dense_design(shared, lag_dependent, n_cov):
    rng = np.random.default_rng(3)
    n, n_filters = 400, 1 if shared else 2
    basis = _raised_cosines(20, 4)
    np.testing.assert_allclose(basis.sum(axis=1), 1.0)
    bins = np.flatnonzero(rng.random(n) < 0.08)
    cov = rng.standard_normal((n, n_cov))
    n_bands = 5 if lag_dependent else 1
    x = _dense_design(bins, basis, n_filters, shared, cov, n_bands, n)
    coef = 0.3 * rng.standard_normal(x.shape[1])
    coef[0] = -2.0
    intensity = np.empty(n)
    ll, grad, info = _glm_pass(
        coef, bins, basis, n_filters, shared, cov, n_bands, intensity
    )
    mu = np.exp(x @ coef)
    prob = 1 - np.exp(-mu)
    y = np.isin(np.arange(n), bins)
    np.testing.assert_allclose(intensity, mu)
    np.testing.assert_allclose(ll, np.log(np.where(y, prob, 1 - prob)).sum())
    slope = mu * (1 - prob) / prob
    np.testing.assert_allclose(grad, x.T @ np.where(y, slope, -mu), atol=1e-9)
    np.testing.assert_allclose(info, (x.T * (mu * slope)) @ x, atol=1e-9)


def test_recovers_a_known_rate():
    rng = np.random.default_rng(0)
    grid = np.linspace(START, STOP, 20001)
    log_rate = np.log(20.0) + 0.8 * np.sin(2 * np.pi * grid / 5)
    candidates = np.sort(rng.uniform(START, STOP, rng.poisson(50 * STOP)))
    keep = rng.random(candidates.size) < (
        np.exp(np.interp(candidates, grid, log_rate)) / 50
    )
    fit = fit_glm(
        candidates[keep], START, STOP, history=0, bin_size=0.001,
        covariates=(grid, log_rate),
    )
    mids = (np.arange(fit.intensity.size) + 0.5) * fit.bin_size
    ratio = fit.intensity / fit.bin_size / np.exp(np.interp(mids, grid, log_rate))
    assert np.abs(ratio - 1).max() < 0.1
    assert fit.ks_pvalue > 0.05
    mat, counts = simulate_glm(fit, 200, rng=1)
    assert abs(counts.mean() / keep.sum() - 1) < 0.02
    pooled = np.concatenate([row[:c] for row, c in zip(mat, counts)])
    hist, edges = np.histogram(pooled % 5, bins=20)
    expected = np.exp(0.8 * np.sin(2 * np.pi * (edges[:-1] + 0.125) / 5))
    np.testing.assert_allclose(
        hist / hist.mean(), expected / expected.mean(), rtol=0.08
    )


def test_refractory_period_is_recovered():
    rng = np.random.default_rng(1)
    times = np.cumsum(0.004 + rng.exponential(0.046, 6000))
    times = times[times < STOP]
    fit = fit_glm(times, START, STOP, history=0.05)
    gain = np.exp(fit.history.sum(axis=0))
    assert gain[:2].max() < 0.15
    assert fit.ks_pvalue > 0.05
    mat, counts = simulate_glm(fit, 50, rng=2)
    isis = np.concatenate([np.diff(row[:c]) for row, c in zip(mat, counts)])
    assert np.mean(isis < 0.003) < 0.01  # 6 % for a Poisson train
    assert abs(counts.mean() / times.size - 1) < 0.03


@pytest.mark.parametrize("bursts", [_regular_bursts, _messy_bursts])
def test_bursts_are_reproduced(bursts):
    rng = np.random.default_rng(2)
    times = bursts(rng, _poisson(rng, 1.0))
    fit = fit_glm(times, START, STOP, history=0.1)
    assert fit.ks_pvalue > 0.01
    mat, counts = simulate_glm(fit, 100, rng=3)
    assert abs(counts.mean() / times.size - 1) < 0.08
    short = np.mean([_short_isis(row[:c]) for row, c in zip(mat, counts)])
    assert abs(short - _short_isis(times)) < 0.04
    # without history the model is wrong, and the diagnostic says so
    poor = fit_glm(times, START, STOP, history=0, bin_size=0.001)
    assert poor.ks_pvalue < 1e-6


def test_published_history_runs_away_on_bursty_trains():
    rng = np.random.default_rng(2)
    times = _messy_bursts(rng, _poisson(rng, 1.0))
    fit = fit_glm(times, START, STOP, history=0.1, recent_spikes=None)
    assert fit.history.shape == (1, 100)
    with pytest.raises(RuntimeError, match="ran away.*recent_spikes=2"):
        simulate_glm(fit, 50, rng=3)
    # it is fine for a Poisson train
    fit = fit_glm(_poisson(rng, 5.0), START, STOP, 0.1, recent_spikes=None)
    _, counts = simulate_glm(fit, 100, rng=3)
    assert abs(counts.mean() / fit.n_spikes - 1) < 0.05


def test_simulated_trains_are_valid_and_seeded():
    rng = np.random.default_rng(4)
    times = 1000 + 30 * _regular_bursts(rng, _poisson(rng, 0.1))
    start, stop = 1000.0, 1000.0 + 30 * STOP
    fit = fit_glm(times, start, stop, history=3.0)
    mat, counts = simulate_glm(fit, 40, rng=5)
    again, counts_again = simulate_glm(fit, 40, rng=5)
    np.testing.assert_array_equal(mat, again)
    np.testing.assert_array_equal(counts, counts_again)
    for row, c in zip(mat, counts):
        assert c >= 1
        assert start <= row[0] and row[c - 1] <= stop
        assert (np.diff(row[:c]) > 0).all()


def test_very_few_spikes():
    fit = fit_glm(np.array([50.0]), START, STOP, history=0.1)
    assert np.isnan(fit.ks_pvalue)
    _, counts = simulate_glm(fit, 200, rng=0)
    assert counts.min() >= 1


def test_invalid_input():
    times = np.array([1.0, 2.0, 3.0])
    grid = np.linspace(START, STOP, 50)
    bad: list[tuple[dict[str, Any], str]] = [
        (dict(history=-1.0), "history"),
        (dict(history=0.0), "bin_size when history is 0"),
        (dict(history=0.1, bin_size=0.05), "n_basis bins"),
        (dict(history=0.1, bin_size=-1.0), "bin_size"),
        (dict(history=0.1, recent_spikes=0), "recent_spikes"),
        (dict(history=0.1, n_basis=1), "n_basis"),
        (dict(history=0.1, ridge=0.0), "ridge"),
        (dict(history=0.1, covariates=(grid, grid[:-1])), "Covariates must be"),
        (dict(history=0.1, covariates=(grid[::-1], grid)), "increasing"),
        (dict(history=0.1, covariates=(grid / 2, grid)), "cover"),
        (dict(history=0.1, covariates=(grid, np.full(50, -np.inf))), "finite"),
    ]
    for kwargs, match in bad:
        with pytest.raises(ValueError, match=match):
            fit_glm(times, START, STOP, **kwargs)
    with pytest.raises(ValueError, match="at least one spike"):
        fit_glm(np.array([]), START, STOP, history=0.1)
    with pytest.raises(ValueError, match="within"):
        fit_glm(np.array([-1.0]), START, STOP, history=0.1)
