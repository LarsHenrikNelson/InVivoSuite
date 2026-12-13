"""Tests for the PPC implementations in circular_stats.

``ppc`` is the exact O(n) closed form; ``ppc_numba`` is kept as the slow,
transparent pairwise-definition oracle that pins it, following the same
kernel-vs-oracle pattern as the STTC in tests/test_sttc_surrogates.py.
"""

import numpy as np
import pytest

from invivosuite.functions.circular_stats import (
    mean_vector_length,
    ppc,
    ppc_dot_product,
    ppc_numba,
)


def _oracle_ppc(phases: np.ndarray) -> float:
    """Brute-force mean over all pairwise unit-vector dot products."""
    phases = np.asarray(phases, dtype=np.float64)
    unit = np.stack([np.cos(phases), np.sin(phases)], axis=1)
    dots = unit @ unit.T
    iu = np.triu_indices(phases.size, k=1)
    return float(dots[iu].mean())


def test_ppc_matches_pairwise_oracle():
    rng = np.random.default_rng(11)
    for n in (2, 3, 5, 17, 50, 137, 500):
        phases = rng.uniform(-np.pi, np.pi, n)
        expected = _oracle_ppc(phases)
        assert ppc(phases) == pytest.approx(expected, abs=1e-12)
        assert ppc_numba(np.ascontiguousarray(phases)) == pytest.approx(
            expected, abs=1e-12
        )


def test_ppc_analytic_cases():
    # identical phases: every pair dot product is 1, and the closed form
    # attains it exactly for phases = 0
    assert ppc(np.zeros(10)) == 1.0
    # two spikes: the pairwise mean is a single dot product = cos(delta)
    for delta in (0.0, 0.5, 2.0, np.pi):
        phases = np.array([0.0, delta])
        assert ppc(phases) == pytest.approx(np.cos(delta), abs=1e-15)
    # two opposite spikes attain the minimum -1
    assert ppc(np.array([0.0, np.pi])) == -1.0


def test_ppc_dot_product_delegates_to_ppc():
    rng = np.random.default_rng(5)
    for n in (2, 9, 120):
        phases = rng.uniform(-np.pi, np.pi, n)
        # same function object, so the outputs are bit-identical
        assert ppc_dot_product(phases) == ppc(phases)


def test_ppc_unbiased_under_uniformity():
    # E[PPC] = 0 for n >= 2, unlike the squared mean resultant length,
    # which carries a +1/n bias (the reason PPC exists)
    rng = np.random.default_rng(23)
    n, sims = 50, 400
    values = np.empty(sims)
    r2 = np.empty(sims)
    for i in range(sims):
        phases = rng.uniform(-np.pi, np.pi, n)
        values[i] = ppc(phases)
        r2[i] = mean_vector_length(phases)[0] ** 2
    assert abs(values.mean()) < 0.002
    assert 0.5 / n < r2.mean() < 2.0 / n  # E[R^2] ~ 1/n under uniformity


def test_ppc_needs_two_phases():
    assert np.isnan(ppc(np.array([0.5])))
    assert np.isnan(ppc(np.array([], dtype=np.float64)))


def test_ppc_large_n_smoke():
    # the O(n) path must handle large spike counts without O(n^2) work
    rng = np.random.default_rng(7)
    phases = rng.uniform(-np.pi, np.pi, 200_000)
    value = ppc(phases)
    assert np.isfinite(value)
    assert abs(value) < 0.01