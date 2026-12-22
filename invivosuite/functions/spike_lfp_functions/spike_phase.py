from typing import Literal, TypedDict

import numpy as np

from ..circular_stats import (
    h_test,
    mean_vector_length,
    periodic_mean,
    periodic_mean_std,
    ppc,
    ppc_dot_product,
    ppc_numba,
    rayleightest,
)
from ..surrogates import (
    TARGET_BYTES,
    CircularShiftNull,
    NullModel,
    NullPrep,
    SignificanceResult,
    SurrogateStream,
    as_generator,
    as_null_model,
    prepare_null,
    sequential_mc_test,
    support_from_prep,
    warn_limited_support,
)


class CircStats(TypedDict):
    rayleigh_pval: float
    circ_mean: float
    circ_std: float
    h: float
    m: float
    fpp: float
    vector_length: float
    vector_pval: float
    ppc: float

def cwt_phase_best_frequency(f0, f1, frequencies, phases):
    band_phase = phases[(frequencies >= f0) & (frequencies <= f1),:]
    phases = np.apply_along_axis(periodic_mean, 0, band_phase)
    ppc = np.apply_along_axis(ppc_dot_product, 0, band_phase)
    phase_output = analyze_spike_phase(phases)
    phase_output["grand_ppc"] = np.mean(ppc)
    p, s = periodic_mean_std(phases)
    phase_output["grand_phase_mean"] = p
    phase_output["grand_phase_std"] = s
    return phase_output

def analyze_spike_phase(phases: np.ndarray) -> CircStats:
    cm, stdev = periodic_mean_std(phases)
    h, m, fpp = h_test(phases)
    p = rayleightest(phases)
    vlen, vp = mean_vector_length(phases)
    ppc = ppc_dot_product(phases)
    
    stats = CircStats(
        rayleigh_pval=p,
        circ_mean=cm,
        circ_std=stdev,
        h=h,
        m=m,
        fpp=fpp,
        vector_length=vlen,
        vector_pval=vp,
        ppc=ppc
    )
    return stats

def extract_spike_phase_data(
    phase_dict: dict[str, np.ndarray],
    spike_times: np.ndarray,
) -> tuple[dict[str, float], dict[str, np.ndarray]]:
    output_dict = {}
    output_stats: dict[str, float] = {}
    for b_name, phase in phase_dict.items():
        b_phases = phase[spike_times]
        output_dict[b_name] = b_phases
        stats = analyze_spike_phase(b_phases)
        temp = {f"{b_name}_{key}": value for key, value in stats.items()}
        output_stats.update(
            temp
        )
    return output_stats, output_dict


# ---------------------------------------------------------------------
# Surrogate null for spike-LFP phase coupling (PPC). The phase a spike
# samples is read from a fixed phase trace at bin resolution
# (``phase_trace[spike_times // nperseg]``), so shifting the spike train by
# ``k * nperseg`` wideband samples is EXACTLY looking the spikes up in the
# trace rolled by ``k`` bins - which is what the circular-shift null below
# draws. Shifting keeps the spike train (ISIs, bursts, rate) and the trace
# rigid and only randomizes their relative alignment, making it the
# appropriate null for fine-timing phase coupling: within-burst phase
# similarity is preserved by construction and therefore cannot inflate
# significance (the failure mode of naive iid-phase thresholds on the
# leptokurtotic PPC distribution). Co-modulation of the firing rate with
# the LFP envelope is NOT preserved, since the shift breaks that alignment
# too; the PPC reads only phases, and in simulations such co-modulation
# without phase coupling did not raise the rejection rate
# (``roadmap/surrogate-guide.md``).
# ---------------------------------------------------------------------


#: A circular shift only decorrelates the surrogate from the observation once
#: the trace stops predicting its own phase; this is the coherence threshold
#: of that criterion (see ``_auto_min_shift``).
_COHERENCE_THRESHOLD = 0.5


def _shifted_self_coherence(phase_trace: np.ndarray) -> np.ndarray:
    """Circular coherence of a phase trace with its own shifted self.

    ``R[k] = |mean(exp(1j * (phase[(t + k) % n] - phase[t])))|`` for every
    lag ``k``, from one FFT: ``R = |ifft(|fft(exp(1j * phase))**2)| / n``.
    It is the fraction of the trace's spectral power that survives a rigid
    shift by ``k`` bins: 1.0 for a perfectly periodic (pure-tone) trace at
    every multiple of its period, decaying towards 0 as the shift
    randomizes the sampled phases. Because the curve sees the whole
    spectrum, it summarizes the mixed-frequency structure of a real phase
    trace rather than a single dominant cycle.
    """
    z = np.exp(1j * np.asarray(phase_trace, dtype=np.float64).ravel())
    spectrum = np.fft.fft(z)
    return np.abs(np.fft.ifft(spectrum * np.conj(spectrum))) / z.size


def _auto_min_shift(phase_trace: np.ndarray) -> int:
    """Minimum circular shift at which the trace stops predicting its own phase.

    Real LFP/CSD phase traces are mixed-frequency signals: their
    instantaneous rotation drifts and they carry secondary components, so
    the minimum shift distance that protects the null from near-identical
    surrogates is set by the whole spectrum, not by one dominant cycle. The
    auto rule takes the first lag at which the shifted-self coherence (see
    ``_shifted_self_coherence``) drops below ``_COHERENCE_THRESHOLD``: a
    strongly modulated trace decorrelates within about a cycle, while a
    nearly periodic trace needs several cycles - precisely the regimes
    where a too-small minimum shift would fill the null with surrogates
    that still look like the observation.

    Returns:
        int: Smallest admissible shift in bins (>= 1).

    Raises:
        ValueError: If the coherence never drops below the threshold within
            half the trace (a pure stationary tone or a constant trace).
            The circular-shift null would be degenerate for such a trace;
            pass an explicit ``min_shift`` in bins.
    """
    coherence = _shifted_self_coherence(phase_trace)
    n = coherence.size
    crosses = np.nonzero(coherence[1 : n // 2 + 1] < _COHERENCE_THRESHOLD)[0]
    if crosses.size == 0:
        raise ValueError(
            "The phase trace stays coherent with its own shifts (a pure "
            "stationary tone or a constant trace), so no data-driven "
            "minimum shift exists and the circular-shift null would be "
            "degenerate; pass an explicit min_shift in bins."
        )
    return int(crosses[0]) + 1


def _prepare_ppc(
    phase_trace: np.ndarray,
    spike_bins: np.ndarray,
    null: NullModel,
) -> tuple[NullPrep, np.ndarray, np.ndarray]:
    """Validate the PPC surrogate inputs and resolve the null model.

    Shared by ``ppc_surrogate_dist`` and ``ppc_significance`` so both entry
    points raise identical errors for invalid input.
    """
    trace = np.asarray(phase_trace, dtype=np.float64).ravel()
    if trace.size < 2:
        raise ValueError("phase_trace must contain at least two samples.")
    bins = np.asarray(spike_bins)
    if bins.dtype.kind not in "iu":
        raise ValueError(
            "spike_bins must contain integer bin indices into phase_trace "
            "(spike_times // nperseg)."
        )
    bins = np.sort(bins.ravel().astype(np.int64))
    if bins.size < 2:
        raise ValueError("PPC needs at least two spikes.")
    n_bins = trace.size
    if bins[0] < 0 or bins[-1] >= n_bins:
        raise ValueError("spike_bins must lie within [0, len(phase_trace)).")
    null_model = as_null_model(null)
    if not isinstance(null_model, CircularShiftNull):
        raise ValueError(
            "The PPC surrogate null supports CircularShiftNull only "
            "('circular_shift'): the renewal, ISI-shuffle and jitter nulls "
            "regenerate or dither the spike train, which confounds phase "
            "coupling with the cell's firing pattern."
        )
    if null_model.min_shift is None:
        null_model = CircularShiftNull(min_shift=_auto_min_shift(trace))
    prep = prepare_null(bins, bins, 0, n_bins, null_model)
    return prep, trace, bins


def _ppc_row_bytes(n_spikes: int) -> int:
    """Approximate working-set bytes per surrogate row (for chunk sizing)."""
    # shifted-bin matrix (float64), integer cast, phase gather, cos, sin
    return 5 * 8 * n_spikes + 256


def _ppc_draw_chunk(
    stream: SurrogateStream,
    trace: np.ndarray,
    n_spikes: int,
    rows: int,
) -> np.ndarray:
    """Draw ``rows`` circular-shift surrogates and evaluate their PPC.

    The drawn rows are shifted bin positions on the periodic trace; the
    shifted phases are gathered in one fancy-index and the PPC is evaluated
    with the exact O(n) closed form, vectorized over the rows.
    """
    drawn = stream.draw(rows)
    shifted = drawn.mat2.astype(np.intp)
    sampled = trace[shifted]
    c = np.cos(sampled).sum(axis=1)
    s = np.sin(sampled).sum(axis=1)
    return (c * c + s * s - n_spikes) / (n_spikes * (n_spikes - 1.0))


def ppc_support(
    phase_trace: np.ndarray,
    spike_bins: np.ndarray,
    null: NullModel = "circular_shift",
) -> int | float:
    """Number of distinct surrogate realizations the PPC null can produce.

    On the bin grid the shifts are integers, so the support is exactly
    ``len(phase_trace) - 2 * min_shift + 1`` (always finite, unlike the
    STTC's float-time case). Monte-Carlo p-values cannot resolve tails
    finer than ``2 / (support + 1)`` no matter how many reps are drawn.

    Args:
        phase_trace (np.ndarray): Phase trace (radians) over the analysis
            window.
        spike_bins (np.ndarray): Integer bin indices of the spikes into the
            trace (``spike_times // nperseg``).
        null (NullModel, optional): Only the circular-shift null is
            supported. Defaults to "circular_shift".

    Returns:
        int | float: Number of distinct admissible shifts.
    """
    prep, _, _ = _prepare_ppc(phase_trace, spike_bins, null)
    return support_from_prep(prep)


def ppc_surrogate_dist(
    phase_trace: np.ndarray,
    spike_bins: np.ndarray,
    null: NullModel = "circular_shift",
    reps: int = 1000,
    rng: int | np.random.Generator | None = None,
) -> np.ndarray:
    """Null distribution of the PPC of a spike train against a phase trace.

    Every surrogate shifts the whole spike train rigidly by a random
    (integer) number of bins on the periodic trace and re-samples the phases
    at the shifted positions, so the spike train and the trace are preserved
    exactly and only their relative alignment is randomized. This is the
    shift-predictor null for spike-LFP phase coupling: it preserves the
    cell's firing pattern (bursts, its own rate modulation) and the trace's
    non-uniform phase marginal, so neither can inflate significance - the
    failure mode of naive thresholds on the leptokurtotic PPC distribution.
    Co-modulation of the firing rate with the LFP envelope is not
    preserved, but the PPC reads only phases: in simulations such
    co-modulation without phase coupling did not raise the rejection rate.

    Two equivalences worth knowing: shifting the spikes by ``k * nperseg``
    wideband samples is exactly this null with shift ``k`` bins (the
    statistic only ever reads the trace at bin resolution), and shifting the
    spikes by ``k`` bins equals rolling the trace by ``-k`` bins. Because
    real traces are mixed-frequency signals, the auto ``min_shift`` is the
    first lag at which the shifted-self coherence drops below 0.5 - the
    distance at which the oscillation stops predicting its own phase. A
    nearly periodic trace stays coherent with its own shifts for several
    cycles and therefore needs a larger minimum shift, while for a pure
    stationary tone no admissible data-driven minimum exists at all (every
    shift re-aligns the trace with itself) and an error asks for an
    explicit ``min_shift``.

    Args:
        phase_trace (np.ndarray): Phase trace (radians) over the analysis
            window, e.g. a per-band phase trace from
            ``get_sxx_freq_bands(..., output_type="phase")``.
        spike_bins (np.ndarray): Integer bin indices of the spikes into the
            trace (``spike_times // nperseg``).
        null (NullModel, optional): Only ``CircularShiftNull`` /
            ``"circular_shift"`` is supported; a ``None`` ``min_shift``
            auto-fits the distance at which the trace stops predicting its
            own phase (first lag with shifted-self coherence below 0.5).
            Defaults to "circular_shift".
        reps (int, optional): Number of surrogate PPC values. Defaults to
            1000.
        rng (int | np.random.Generator | None, optional): Seed or generator
            for the shifts. Defaults to None.

    Returns:
        np.ndarray: ``reps`` surrogate PPC values.
    """
    if reps < 1:
        raise ValueError("reps must be at least 1.")
    prep, trace, bins = _prepare_ppc(phase_trace, spike_bins, null)
    n = bins.size
    support = support_from_prep(prep)
    if reps > support:
        warn_limited_support(support, prep.method, "reps", reps)
    rng = as_generator(rng)
    stream = SurrogateStream(prep, rng)
    chunk = int(min(reps, max(1, TARGET_BYTES // _ppc_row_bytes(n))))
    dist = np.empty(reps, dtype=np.float64)
    pos = 0
    while pos < reps:
        rows = min(chunk, reps - pos)
        dist[pos : pos + rows] = _ppc_draw_chunk(stream, trace, n, rows)
        pos += rows
    return dist


def ppc_significance(
    phase_trace: np.ndarray,
    spike_bins: np.ndarray,
    null: NullModel = "circular_shift",
    alpha: float = 0.05,
    risk_eps: float = 0.05,
    max_reps: int = 10_000,
    min_reps: int = 100,
    rng: int | np.random.Generator | None = None,
    chunk_reps: int = 128,
) -> SignificanceResult:
    """Sequential significance decision for spike-LFP phase coupling.

    Same contract as ``sttc_significance`` (the guarantee is documented in
    ``surrogates.sequential_mc_test``): draws circular-shift surrogates of
    the spike train against the fixed phase trace and stops as soon as the
    confidence sequence method can certify the two-sided decision at
    ``alpha``. The observed PPC is ``ppc(phase_trace[spike_bins])``.

    Args:
        phase_trace (np.ndarray): Phase trace (radians) over the analysis
            window.
        spike_bins (np.ndarray): Integer bin indices of the spikes into the
            trace (``spike_times // nperseg``).
        null (NullModel, optional): Only the circular-shift null is
            supported; a ``None`` ``min_shift`` auto-fits the distance at
            which the trace stops predicting its own phase (first lag with
            shifted-self coherence below 0.5). Defaults to
            "circular_shift".
        alpha (float, optional): Significance threshold of the two-sided
            test. Pre-registered: changing it requires re-running.
            Defaults to 0.05.
        risk_eps (float, optional): Uniform bound on the resampling risk.
            Defaults to 0.05.
        max_reps (int, optional): Truncation point; "inconclusive" beyond
            it. Defaults to 10000.
        min_reps (int, optional): Draws accumulated before any decision is
            checked. Defaults to 100.
        rng (int | np.random.Generator | None, optional): Seed or generator
            for the shifts. Defaults to None.
        chunk_reps (int, optional): Surrogates drawn per vectorized chunk.
            Defaults to 128.

    Returns:
        SignificanceResult: Named tuple with the add-one p-value, the
        confidence interval for the smaller-tail exceedance probability,
        the certified decision, the number of draws, the tail that drove a
        "reject" decision and the surrogates themselves.

    Warns:
        UserWarning: If ``max_reps`` exceeds the number of distinct shifts
        the null can produce (see ``ppc_support``); the exact two-sided
        p-value is then bounded below by ``2 / (support + 1)``.
    """
    prep, trace, bins = _prepare_ppc(phase_trace, spike_bins, null)
    n = bins.size
    observed = float(ppc(trace[bins]))
    support = support_from_prep(prep)
    if max_reps > support:
        warn_limited_support(support, prep.method, "max_reps", max_reps)
    rng = as_generator(rng)
    stream = SurrogateStream(prep, rng)

    def draw(rows: int) -> np.ndarray:
        return _ppc_draw_chunk(stream, trace, n, rows)

    return sequential_mc_test(
        observed,
        draw,
        alpha=alpha,
        risk_eps=risk_eps,
        max_reps=max_reps,
        min_reps=min_reps,
        chunk_reps=chunk_reps,
    )