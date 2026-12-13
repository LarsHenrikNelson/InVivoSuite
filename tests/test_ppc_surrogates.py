"""Tests for the PPC circular-shift surrogate null.

The null shifts the whole spike train rigidly against a fixed phase trace,
so it preserves the firing pattern (bursts, rate co-modulation) and the
trace's phase marginal and only randomizes the alignment. The tests pin the
shift semantics (bin shift == trace roll), the finite support, the power
against genuine phase locking, the empirical level under independence, and
the property that makes the circular shift the right null: within-burst
phase similarity - which inflates PPC far above naive iid-phase thresholds -
is reproduced by the null and therefore not flagged as coupling.

The traces are modulated sinusoids on purpose: for a pure stationary tone
every circular shift is an exact re-alignment (pairwise phase differences
are shift-invariant), which would degenerate the null; the slow frequency
drift of a real LFP phase trace is what gives the null its spread.
"""

import numpy as np
import pytest

from invivosuite.functions.circular_stats import ppc
from invivosuite.functions.surrogates import CircularShiftNull, surrogate_p_value
from invivosuite.functions.spike_lfp_functions.spike_phase import (
    ppc_significance,
    ppc_support,
    ppc_surrogate_dist,
)


def _modulated_trace(
    n_bins: int,
    cycles: float,
    mod_period: float = 600.0,
    mod_strength: float = 0.4,
):
    """Phase trace of a sinusoid with slowly drifting instantaneous frequency.

    Returns:
        tuple[np.ndarray, np.ndarray]: The wrapped phase trace (what the
        surrogate functions consume) and the unwrapped phase (for placing
        phase-locked spikes in the tests).
    """
    t = np.arange(n_bins, dtype=np.float64)
    inst = 2.0 * np.pi * cycles / n_bins * (
        1.0 + mod_strength * np.sin(2.0 * np.pi * t / mod_period)
    )
    unwrapped = np.cumsum(inst)
    return np.angle(np.exp(1j * unwrapped)), unwrapped


def _phase_locked_bins(
    unwrapped: np.ndarray,
    n_bins: int,
    phase0: float,
    jitter_std: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Spike bins near ``phase0`` on every cycle of the unwrapped phase."""
    two_pi = 2.0 * np.pi
    k_max = int((unwrapped[-1] - phase0) // two_pi)
    targets = phase0 + two_pi * np.arange(1, k_max + 1)
    idx = np.searchsorted(unwrapped, targets)
    bins = np.mod(
        idx + np.round(rng.normal(0.0, jitter_std, idx.size)).astype(np.int64),
        n_bins,
    )
    return np.sort(bins.astype(np.int64))


def test_bin_shift_equals_trace_roll():
    # shifting the spike bins by k is exactly reading the trace rolled by -k
    trace, _ = _modulated_trace(1000, 25.0)
    bins = np.array([3, 40, 155, 600, 999], dtype=np.int64)
    k = 7
    shifted = ppc(trace[(bins + k) % trace.size])
    rolled = ppc(np.roll(trace, -k)[bins])
    assert shifted == rolled  # identical sampled phases, bit-identical result


def test_auto_min_shift_tracks_phase_decorrelation():
    # the auto rule is the first lag where the trace stops predicting its own
    # phase (shifted-self coherence below 0.5). Because real traces are
    # mixed-frequency signals, a nearly periodic trace stays coherent with
    # its own shifts for several cycles and needs a LARGER minimum shift
    # than a richly modulated one
    from invivosuite.functions.spike_lfp_functions.spike_phase import (
        _auto_min_shift,
        _shifted_self_coherence,
    )

    n_bins, cycles = 2000, 50.0
    strongly, _ = _modulated_trace(n_bins, cycles, mod_strength=0.4)
    weakly, _ = _modulated_trace(n_bins, cycles, mod_strength=0.1)
    bins = np.array([10, 500, 900], dtype=np.int64)
    ms_strong = _auto_min_shift(strongly)
    ms_weak = _auto_min_shift(weakly)
    # one mean cycle is 40 bins: the strongly modulated trace decorrelates
    # within about a cycle, the near-periodic one needs several
    assert 15 <= ms_strong <= 40
    assert 60 <= ms_weak <= 150
    assert ms_weak > ms_strong
    # the returned bound is exactly the first coherence crossing ...
    coherence = _shifted_self_coherence(strongly)
    assert coherence[ms_strong] < 0.5
    assert coherence[ms_strong - 1] >= 0.5
    # ... and the support follows from it on the integer bin grid
    assert ppc_support(strongly, bins) == n_bins - 2 * ms_strong + 1
    assert ppc_support(weakly, bins) == n_bins - 2 * ms_weak + 1


def test_pure_tone_and_constant_traces_need_explicit_min_shift():
    # a pure stationary tone re-aligns with itself under every shift (the
    # shifted-self coherence never drops), so no data-driven minimum shift
    # exists and the degenerate null is refused loudly
    n_bins = 1000
    t = np.arange(n_bins, dtype=np.float64)
    pure = np.angle(np.exp(1j * 2.0 * np.pi * 25.0 * t / n_bins))
    bins = np.array([10, 100, 400], dtype=np.int64)
    with pytest.raises(ValueError, match="explicit min_shift"):
        ppc_support(pure, bins)
    with pytest.raises(ValueError, match="explicit min_shift"):
        ppc_support(np.zeros(n_bins), bins)
    # an explicit min_shift bypasses the data-driven rule; the degeneracy is
    # then the caller's informed choice (support = n - 2 * min_shift + 1)
    assert ppc_support(pure, bins, CircularShiftNull(min_shift=25)) == n_bins - 50 + 1


def test_support_and_limited_warning():
    n_bins = 100
    trace, _ = _modulated_trace(n_bins, 5.0)
    rng = np.random.default_rng(1)
    bins = rng.integers(0, n_bins, 30).astype(np.int64)
    assert ppc_support(trace, bins, CircularShiftNull(min_shift=10)) == 81
    with pytest.warns(UserWarning, match="distinct surrogates"):
        dist = ppc_surrogate_dist(
            trace, bins, null=CircularShiftNull(min_shift=10), reps=200, rng=3
        )
    assert dist.size == 200
    # only 81 distinct shifts exist, so the draws must repeat realizations
    assert np.unique(dist).size <= 81

def test_detects_phase_locking():
    # spikes land near one fixed phase on every cycle: the alignment carries
    # information the shifts destroy, so the null must reject
    n_bins, cycles = 2000, 50.0
    trace, unwrapped = _modulated_trace(n_bins, cycles)
    rng = np.random.default_rng(13)
    bins = _phase_locked_bins(unwrapped, n_bins, 0.25 * 2.0 * np.pi, 2.0, rng)
    observed = ppc(trace[bins])
    assert observed > 0.5
    dist = ppc_surrogate_dist(trace, bins, reps=300, rng=17)
    assert abs(dist.mean()) < 0.1  # the null is centered near zero
    assert surrogate_p_value(observed, dist) <= 2.0 / 301 + 1e-12
    res = ppc_significance(
        trace, bins, max_reps=2000, min_reps=32, chunk_reps=64, rng=19
    )
    assert res.decision == "reject"
    assert res.tail == "right"
    assert res.reps < 2000


def test_level_under_independence():
    # under the null the observed alignment is exchangeable with the shifted
    # ones, so the empirical "reject" rate must match alpha
    rng = np.random.default_rng(77)
    n_bins, cycles, n = 2000, 50.0, 100
    trace, _ = _modulated_trace(n_bins, cycles)
    rejects = 0
    sims = 60
    for _ in range(sims):
        bins = rng.integers(0, n_bins, n).astype(np.int64)
        res = ppc_significance(
            trace, bins, max_reps=384, min_reps=32, chunk_reps=64,
            rng=int(rng.integers(1e9)),
        )
        rejects += res.decision == "reject"
    assert rejects <= 8  # expected ~ alpha * sims = 3


def test_within_burst_similarity_is_not_flagged():
    # the flagship property: bursts of tightly clustered spikes at RANDOM
    # phases inflate PPC far above the iid-phase scale (every within-burst
    # pair contributes ~1), but the rigid circular shift reproduces that
    # structure in the null, so the coupling test does not reject
    n_bins, cycles = 4000, 50.0
    trace, _ = _modulated_trace(n_bins, cycles)
    rng = np.random.default_rng(29)
    n_bursts, per_burst = 40, 10
    starts = rng.integers(0, n_bins, n_bursts)
    offsets = np.arange(per_burst)
    bins = np.sort((starts[:, None] + offsets[None, :]).ravel() % n_bins)
    bins = bins.astype(np.int64)
    n = bins.size
    observed = ppc(trace[bins])
    # naive iid-phase scale: under uniform independent phases PPC ~ 1/(n-1)
    assert observed > 3.0 / (n - 1)
    dist = ppc_surrogate_dist(trace, bins, reps=500, rng=31)
    # the null reproduces the within-burst clustering
    assert dist.mean() > 0.5 * observed
    assert surrogate_p_value(observed, dist) > 0.2


def test_ppc_null_reproducible():
    n_bins = 1000
    trace, _ = _modulated_trace(n_bins, 25.0)
    rng = np.random.default_rng(5)
    bins = rng.integers(0, n_bins, 80).astype(np.int64)
    a = ppc_surrogate_dist(trace, bins, reps=50, rng=41)
    b = ppc_surrogate_dist(trace, bins, reps=50, rng=41)
    c = ppc_surrogate_dist(trace, bins, reps=50, rng=42)
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, c)
    ra = ppc_significance(trace, bins, max_reps=256, min_reps=16, rng=43)
    rb = ppc_significance(trace, bins, max_reps=256, min_reps=16, rng=43)
    assert (ra.decision, ra.reps, ra.tail) == (rb.decision, rb.reps, rb.tail)
    np.testing.assert_array_equal(ra.surrogates, rb.surrogates)


def test_ppc_invalid_inputs():
    n_bins = 1000
    trace, _ = _modulated_trace(n_bins, 25.0)
    rng = np.random.default_rng(9)
    bins = rng.integers(0, n_bins, 50).astype(np.int64)
    with pytest.raises(ValueError, match="reps"):
        ppc_surrogate_dist(trace, bins, reps=0, rng=1)
    with pytest.raises(ValueError, match="integer bin indices"):
        ppc_surrogate_dist(trace, bins.astype(np.float64), rng=1)
    with pytest.raises(ValueError, match="within"):
        ppc_surrogate_dist(trace, bins + n_bins, rng=1)
    with pytest.raises(ValueError, match="at least two spikes"):
        ppc_surrogate_dist(trace, bins[:1], rng=1)
    with pytest.raises(ValueError, match="CircularShiftNull"):
        ppc_surrogate_dist(trace, bins, null="poisson", rng=1)
    with pytest.raises(ValueError, match="explicit min_shift"):
        ppc_surrogate_dist(np.zeros(n_bins), bins, rng=1)
    with pytest.raises(ValueError, match="too short"):
        ppc_surrogate_dist(
            trace, bins, null=CircularShiftNull(min_shift=600.0), rng=1
        )
    with pytest.raises(ValueError, match="alpha"):
        ppc_significance(trace, bins, alpha=0.0, rng=1)
    with pytest.raises(ValueError, match="risk_eps"):
        ppc_significance(trace, bins, risk_eps=1.0, rng=1)