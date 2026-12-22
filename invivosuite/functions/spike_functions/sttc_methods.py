from typing import Union

import numpy as np
from numba import njit, prange

from ..surrogates import (
    CSMTail as _CSMTail,
    CircularShiftNull,
    AdaptiveDitherNull,
    GLMNull,
    ISIShuffleNull,
    IntervalJitterNull,
    JitterNull,
    JointISINull,
    NullModel,
    NullName,
    NullPrep,
    OperationalDitherNull,
    OperationalJointISINull,
    PatternJitterNull,
    PoissonNull,
    SignificanceResult,
    SurrogateStream,
    TARGET_BYTES,
    as_generator as _as_generator,
    csm_interval as _csm_interval,
    null_prep,
    prepare_trains,
    sequential_mc_test,
    support_from_prep as _support_from_prep,
    surrogate_p_value,
    warn_limited_support as _warn_limited_support,
)

__all__ = [
    "CircularShiftNull",
    "AdaptiveDitherNull",
    "GLMNull",
    "ISIShuffleNull",
    "IntervalJitterNull",
    "JitterNull",
    "JointISINull",
    "NullModel",
    "NullName",
    "OperationalDitherNull",
    "OperationalJointISINull",
    "PatternJitterNull",
    "PoissonNull",
    "SttcSignificanceResult",
    "sttc",
    "sttc_significance",
    "sttc_surrogate_dist",
    "surrogate_p_value",
    "surrogate_support",
]


@njit(cache=True)
def run_P(
    spk_times_1: np.ndarray, spk_times_2: np.ndarray, dt: Union[int, float]
) -> tuple[int, int]:
    Nab = 0
    j = 0
    k = 0
    add_spk = 0
    for i in range(0, spk_times_1.size):
        while j < spk_times_2.size:
            # Need this for unsigned ints to work with numba
            if spk_times_1[i] < spk_times_2[j]:
                temp = spk_times_2[j] - spk_times_1[i]
                add_spk = 1
            else:
                temp = spk_times_1[i] - spk_times_2[j]
                add_spk = 0
            if np.abs(temp) <= dt:
                Nab = Nab + 1
                k += add_spk
                break
            elif spk_times_2[j] > spk_times_1[i]:
                break
            else:
                j += 1
    return Nab, k


@njit(cache=True)
def run_T(
    spk_train: np.ndarray,
    dt: Union[float, int],
    start: Union[float, int],
    stop: Union[float, int],
) -> float:
    """Total time inside ``[start, stop]`` covered by the spikes' tiles.

    Each spike tiles ``[t - dt, t + dt]``; the return value is the exact
    measure of the union of all tiles clipped to the analysis window, i.e.
    the numerator of the T statistic of Cutts & Eglen (2014). Overlapping
    tiles are counted once and tiles hanging past the window edges are
    clipped, so the result never exceeds ``stop - start`` (the original C
    port applied only one edge clamp for single-spike trains and could
    return more than the window length). Tiles lying entirely outside the
    window contribute nothing, so the result is never negative.
    ``spk_train`` must be sorted ascending, as every caller in this package
    guarantees.
    """
    width = float(dt)
    lo = float(start)
    hi = float(stop)
    total = 0.0
    have_chain = False
    chain_start = 0.0
    chain_end = 0.0
    for i in range(spk_train.size):
        tile_start = spk_train[i] - width
        tile_end = spk_train[i] + width
        if tile_end < lo or tile_start > hi:
            continue
        if tile_start < lo:
            tile_start = lo
        if tile_end > hi:
            tile_end = hi
        if not have_chain:
            chain_start = tile_start
            chain_end = tile_end
            have_chain = True
        elif tile_start > chain_end:
            total += chain_end - chain_start
            chain_start = tile_start
            chain_end = tile_end
        elif tile_end > chain_end:
            chain_end = tile_end
    if have_chain:
        total += chain_end - chain_start
    return total


@njit(cache=True)
def _sttc_core(
    spk_times_1: np.ndarray,
    spk_times_2: np.ndarray,
    dt: float | int,
    start: float | int,
    stop: float | int,
) -> tuple[float, int, int, int, int]:
    """Unchecked STTC kernel; see ``sttc`` for the definition and policies.

    Used directly by the parallel surrogate kernels, whose rows are valid
    by construction; everything else goes through the validating ``sttc``.
    """
    if spk_times_1.size == 0 or spk_times_2.size == 0:
        return np.nan, 0, 0, 0, 0
    dt = float(dt)
    t = stop - start
    tA = run_T(spk_times_1, dt, start, stop)
    tA = float(tA) / float(t)
    tB = run_T(spk_times_2, dt, start, stop)
    tB = float(tB) / float(t)
    pA_a, kA = run_P(spk_times_1, spk_times_2, dt)
    pA = float(pA_a) / float(spk_times_1.size)
    pB_b, kB = run_P(spk_times_2, spk_times_1, dt)
    pB = float(pB_b) / float(spk_times_2.size)
    # A saturated T forces the opposite P to 1, which turns that half of
    # the index into 0/0. One saturated half is dropped (the other half is
    # informative); two saturated halves are unmeasurable except for
    # identical trains, whose limiting value is 1.
    if pA * tB == 1 and pB * tA == 1:
        same = spk_times_1.size == spk_times_2.size
        if same:
            for i in range(spk_times_1.size):
                if spk_times_1[i] != spk_times_2[i]:
                    same = False
                    break
        if same:
            index = 1.0
        else:
            index = np.nan
    elif pA * tB == 1:
        index = (pB - tA) / (1 - pB * tA)
    elif pB * tA == 1:
        index = (pA - tB) / (1 - pA * tB)
    else:
        index = 0.5 * (pA - tB) / (1 - tB * pA) + 0.5 * (pB - tA) / (1 - tA * pB)
    return index, pA_a, kA, pB_b, kB


@njit(cache=True)
def _check_train(spk_times: np.ndarray, start: float, stop: float) -> bool:
    """True if the train is finite, sorted ascending and inside the window."""
    for i in range(spk_times.size):
        x = spk_times[i]
        if not (x >= start and x <= stop):  # also rejects nan
            return False
        if i > 0 and x < spk_times[i - 1]:
            return False
    return True


@njit(cache=True)
def sttc(
    spk_times_1: np.ndarray,
    spk_times_2: np.ndarray,
    dt: float | int,
    start: float | int,
    stop: float | int,
) -> tuple[float, int, int, int, int]:
    """Numba-accelerated spike time tiling coefficient (Cutts & Eglen 2014).

    About 50x faster than the Elephant implementation, which matters when
    thousands of unit pairs are compared. Both spike trains must be sorted
    ascending and lie inside ``[start, stop]``; this is checked (O(n)) and a
    ``ValueError`` is raised otherwise, because either violation silently
    corrupts the tile coverage and the coincidence counts.

    The index is
    ``0.5 * (PA - TB) / (1 - PA * TB) + 0.5 * (PB - TA) / (1 - PB * TA)``
    where PA is the proportion of spikes in train 1 within ``dt`` of ANY
    spike in train 2 (each spike counted at most once, as in the original C
    code) and TA the proportion of the window covered by train 1's ``dt``
    tiles (exact union, see ``run_T``).

    Saturation policy: when a train's tiles cover the whole window (T = 1),
    the partner's P is forced to 1 and the affected half of the index is
    0/0; that half is dropped and the informative half returned alone. When
    both halves saturate, the coefficient is unmeasurable and ``nan`` is
    returned - except for identical trains, which return the limiting value
    1. Keep ``dt`` small enough that both trains tile well under half of
    the window; near saturation the index amplifies sampling noise.

    Empty trains: the coefficient is undefined (P has no spikes to average
    over), so ``nan`` is returned with zero coincidence counts. ``nan``
    therefore always means "unmeasurable", never "uncorrelated".

    Args:
        spk_times_1 (np.ndarray): Sorted spike times of train 1.
        spk_times_2 (np.ndarray): Sorted spike times of train 2.
        dt (int, float): Largest time difference at which two spikes can be
            considered to co-occur.
        start (int, float): Start of the time span to assess.
        stop (int, float): End of the time span to assess, usually the
            length of the recording.

    Returns:
        float: Spike time tiling coefficient (``nan`` if unmeasurable).
        int: Number of spikes in spk_times_1 within dt of spikes in
            spk_times_2.
        int: Number of spikes in spk_times_1 that occur before their matched
            spike in spk_times_2.
        int: Number of spikes in spk_times_2 within dt of spikes in
            spk_times_1.
        int: Number of spikes in spk_times_2 that occur before their matched
            spike in spk_times_1.

    Raises:
        ValueError: If ``dt`` is not positive, ``stop <= start``, or a train
            is unsorted, non-finite or outside ``[start, stop]``.
    """
    if not dt > 0:
        raise ValueError("dt must be positive.")
    if not stop > start:
        raise ValueError("stop must be larger than start.")
    lo = float(start)
    hi = float(stop)
    if not _check_train(spk_times_1, lo, hi) or not _check_train(
        spk_times_2, lo, hi
    ):
        raise ValueError(
            "Spike trains must be finite, sorted ascending and lie within "
            "[start, stop]."
        )
    return _sttc_core(spk_times_1, spk_times_2, dt, start, stop)


@njit(cache=True, parallel=True)
def _sttc_rows_kernel(mat1, mat2, dt, start, stop, out):
    """STTC for every row pair of two equally shaped (reps, n) matrices."""
    for r in prange(mat1.shape[0]):
        index, _, _, _, _ = _sttc_core(mat1[r], mat2[r], dt, start, stop)
        out[r] = index


@njit(cache=True, parallel=True)
def _sttc_shift_kernel(spk_times_1, mat2, dt, start, stop, out):
    """STTC between a fixed 1d train and every row of a (reps, n) matrix."""
    for r in prange(mat2.shape[0]):
        index, _, _, _, _ = _sttc_core(spk_times_1, mat2[r], dt, start, stop)
        out[r] = index


@njit(cache=True, parallel=True)
def _sttc_ragged_kernel(mat1, counts1, mat2, counts2, dt, start, stop, out):
    """STTC between the variable-length rows of two (reps, n) cumsum matrices."""
    for r in prange(mat1.shape[0]):
        index, _, _, _, _ = _sttc_core(
            mat1[r, : counts1[r]], mat2[r, : counts2[r]], dt, start, stop
        )
        out[r] = index


def _prepare_surrogates(
    spk_times_1: np.ndarray,
    spk_times_2: np.ndarray,
    dt: float | int,
    start: float | int,
    stop: float | int,
    null: NullModel,
) -> NullPrep:
    """Validate surrogate arguments and precompute the per-null constants.

    Shared by ``sttc_surrogate_dist`` and ``sttc_significance`` so both entry
    points raise identical errors for invalid input. The generic validation
    and null resolution live in ``surrogates``; the STTC-specific pieces are
    the positive-``dt`` check and the tile-saturation guard, which must run
    before the null-model dispatch (a saturated pair has no meaningful null
    under any model).
    """
    if dt <= 0:
        raise ValueError("dt must be positive.")
    trains = prepare_trains(spk_times_1, spk_times_2, start, stop)
    # A train whose tiles cover the whole window forces the partner train's
    # P to 1, which makes the STTC itself 0/0; surrogate nulls built on such
    # a pair are meaningless. Fail fast instead of returning degenerate
    # values (run_T computes the coverage).
    if (
        run_T(trains.t1, dt, trains.start, trains.stop) >= trains.span
        or run_T(trains.t2, dt, trains.start, trains.stop) >= trains.span
    ):
        raise ValueError(
            "Tile coverage saturates the analysis window (T = 1) for at "
            "least one train: the STTC is unmeasurable at this dt. Use a "
            "smaller dt or a shorter analysis window."
        )
    return null_prep(
        trains,
        null,
        scale=float(dt),
        default_min_shift=float(dt),
        default_jitter_window=4.0 * float(dt),
    )


def surrogate_support(
    spk_times_1: np.ndarray,
    spk_times_2: np.ndarray,
    dt: float | int,
    start: float | int,
    stop: float | int,
    null: NullModel,
) -> int | float:
    """Number of distinct surrogate realizations the null model can produce.

    Monte-Carlo p-values cannot resolve tails finer than the support of the
    null: with only ``m`` distinct surrogates, the smallest attainable exact
    two-sided p-value is ``2 / (m + 1)`` no matter how many reps are drawn, and
    additional draws merely repeat realizations.

    The count is of distinct *realizations* (surrogate spike trains); for very
    short trains the number of distinct STTC values can be smaller, since
    different surrogates can yield the same coefficient.

    Args:
        spk_times_1 (np.ndarray): Spike times of train 1 within ``[start, stop]``.
        spk_times_2 (np.ndarray): Spike times of train 2 within ``[start, stop]``.
        dt (float | int): Coincidence window of the STTC.
        start (float | int): Start of the analysis window.
        stop (float | int): End of the analysis window.
        null (NullModel): Null model; see ``sttc_surrogate_dist``
            and the null config classes. "poisson", "glm" and the jitter family
            ("jitter", "interval_jitter", "adaptive_dither", "joint_isi",
            "operational_dither", "operational_joint_isi") draw continuous
            ensembles (unbounded support); "isi_shuffle" support
            is the product of the multiset permutation counts of both trains'
            IEIs; "pattern_jitter" support is the number of admissible run
            placements (``inf`` once it is too large to matter);
            "circular_shift" support is the number of admissible
            integer shifts for integer spike times and unbounded for float
            spike times.

    Returns:
        int | float: Exact number of distinct surrogates (a Python int, which
        can be astronomically large for "isi_shuffle"), or ``np.inf`` when the
        null has continuous degrees of freedom.
    """
    prep = _prepare_surrogates(spk_times_1, spk_times_2, dt, start, stop, null)
    return _support_from_prep(prep)


def _row_bytes(prep: NullPrep) -> int:
    """Approximate working-set bytes per surrogate row (for chunk sizing)."""
    if prep.method == "poisson":
        _, _, n_est_1, n_est_2 = prep.params
        return 24 * (n_est_1 + n_est_2) + 256
    if prep.method == "glm":
        return 24 * sum(fit.max_spikes for fit in prep.params) + 256
    if prep.method == "circular_shift":
        return 24 * prep.t2.size + 256
    return 24 * (prep.t1.size + prep.t2.size) + 256


#: Nulls whose draws are two fixed-width (rows, n_spikes) matrices.
_FIXED_WIDTH_NULLS = frozenset(
    {
        "isi_shuffle", "jitter", "interval_jitter", "adaptive_dither",
        "joint_isi", "operational_dither", "operational_joint_isi",
        "pattern_jitter",
    }
)


class _SurrogateStream:
    """Draw surrogate STTC values from a prepared null in adjustable chunks.

    Thin evaluator over the generic ``surrogates.SurrogateStream``: the
    generation of the surrogate train matrices (and the random consumption
    pattern) lives there; this class only runs the numba STTC kernels over
    the drawn rows. The chunk sizes are chosen by the caller, so
    ``sttc_surrogate_dist`` (fixed ``reps``) and ``sttc_significance``
    (sequential, early-stopping) share the exact same per-method code path.
    """

    def __init__(self, prep: NullPrep, rng: np.random.Generator):
        self._prep = prep
        self._gen = SurrogateStream(prep, rng)

    def draw(self, rows: int) -> np.ndarray:
        """Evaluate the STTC of exactly ``rows`` newly drawn surrogate pairs."""
        rows = int(rows)
        if rows < 1:
            raise ValueError("rows must be at least 1.")
        drawn = self._gen.draw(rows)
        prep = self._prep
        dt, start, stop = prep.scale, prep.start, prep.stop
        out = np.empty(rows, dtype=np.float64)
        if prep.method in ("poisson", "glm"):
            _sttc_ragged_kernel(
                drawn.mat1, drawn.counts1, drawn.mat2, drawn.counts2,
                dt, start, stop, out,
            )
        elif prep.method == "circular_shift":
            _sttc_shift_kernel(prep.t1, drawn.mat2, dt, start, stop, out)
        elif prep.method in _FIXED_WIDTH_NULLS:
            _sttc_rows_kernel(drawn.mat1, drawn.mat2, dt, start, stop, out)
        else:  # pragma: no cover - null_prep already rejects these
            raise ValueError(f"Unknown method '{prep.method}'.")
        return out


def sttc_surrogate_dist(
    spk_times_1: np.ndarray,
    spk_times_2: np.ndarray,
    dt: float | int,
    start: float | int,
    stop: float | int,
    null: NullModel,
    reps: int = 1000,
    rng: int | np.random.Generator | None = None,
) -> np.ndarray:
    """Null distribution of the STTC between two spike trains.

    All times (spike times, ``dt``, ``start``, ``stop`` and the optional
    windows) must be given in one consistent unit - samples, seconds or
    milliseconds, anything works as long as it is the same for every argument.
    Surrogates are generated in vectorized chunks and evaluated with the numba
    STTC in parallel over reps. Both trains must contain spikes and lie
    inside ``[start, stop]``. Simulated ("poisson" and "glm") surrogate trains that
    come out empty are redrawn (the null is conditioned on at least one spike,
    since the STTC of an empty train is undefined). A surrogate pair whose
    STTC is unmeasurable (``nan``, both halves saturated) is kept in the
    returned array; ``surrogate_p_value`` excludes such values with a
    warning.

    Args:
        spk_times_1 (np.ndarray): Spike times of train 1 within ``[start, stop]``.
        spk_times_2 (np.ndarray): Spike times of train 2 within ``[start, stop]``.
        dt (float | int): Coincidence window of the STTC.
        start (float | int): Start of the analysis window.
        stop (float | int): End of the analysis window.
        null (NullModel): Null model for the surrogates: one of the
            config classes ``PoissonNull`` (rate-matched renewal),
            ``ISIShuffleNull``, ``CircularShiftNull``,
            ``JitterNull``, ``IntervalJitterNull``, ``AdaptiveDitherNull``,
            ``JointISINull``, ``OperationalDitherNull``,
            ``OperationalJointISINull``, ``PatternJitterNull`` or ``GLMNull``,
            or the name string of one of them. The class docstrings describe the models
            and their parameters; ``JitterNull.window``,
            ``IntervalJitterNull.width``, ``JointISINull.dither``,
            ``OperationalDitherNull.dither``,
            ``OperationalJointISINull.dither`` and
            ``PatternJitterNull.width`` default to ``4 * dt``. That
            is a full width for the jitters (``+/- 2 * dt`` for
            ``JitterNull``, the bin width for ``IntervalJitterNull`` and
            ``PatternJitterNull``) but
            a half-width for the dithers (up to ``+/- 4 * dt``). Required:
            the null is the hypothesis being tested.
            ``PatternJitterNull`` and ``GLMNull`` need an explicit
            ``history``, so their name strings alone are rejected.
        reps (int, optional): Number of surrogate pairs. Defaults to 1000.
        rng (int | np.random.Generator | None, optional): Seed or generator for
            the surrogates. Defaults to None.

    Returns:
        np.ndarray: ``reps`` surrogate STTC values.
    """
    if reps < 1:
        raise ValueError("reps must be at least 1.")
    prep = _prepare_surrogates(spk_times_1, spk_times_2, dt, start, stop, null)
    rng = _as_generator(rng)
    support = _support_from_prep(prep)
    if reps > support:
        _warn_limited_support(support, prep.method, "reps", reps)
    chunk = int(min(reps, max(1, TARGET_BYTES // _row_bytes(prep))))
    stream = _SurrogateStream(prep, rng)
    dist = np.empty(reps, dtype=np.float64)
    pos = 0
    while pos < reps:
        rows = min(chunk, reps - pos)
        dist[pos : pos + rows] = stream.draw(rows)
        pos += rows
    return dist


#: Result of ``sttc_significance``; the generic surrogate-test result type
#: (field documentation in ``surrogates.SignificanceResult``).
SttcSignificanceResult = SignificanceResult


def sttc_significance(
    spk_times_1: np.ndarray,
    spk_times_2: np.ndarray,
    dt: float | int,
    start: float | int,
    stop: float | int,
    null: NullModel,
    alpha: float = 0.05,
    risk_eps: float = 0.05,
    max_reps: int = 10_000,
    min_reps: int = 100,
    rng: int | np.random.Generator | None = None,
    chunk_reps: int = 128,
) -> SttcSignificanceResult:
    """Sequential significance decision for an STTC pair with early stopping.

    Draws surrogates one chunk at a time and stops as soon as the confidence
    sequence method (CSM; Ding, Gandy & Hahn 2020, in the sequential
    Monte-Carlo testing lineage of Besag & Clifford 1991) can certify the
    two-sided decision at ``alpha``: "reject" once the exceedance probability
    of the more extreme tail is certified below ``alpha / 2``, "fail_to_reject"
    once both tails are certified above ``alpha / 2``, and "inconclusive" if
    neither happens within ``max_reps`` draws (borderline pairs can run to the
    cap; the expected stopping time diverges as the true p-value approaches
    ``alpha``, which is why a cap is mandatory). Clear pairs typically need
    tens to a few hundred draws instead of thousands.

    This is a *decision* function: ``alpha`` is part of the contract and the
    error guarantee applies to the returned ``decision`` only. When a reusable
    null distribution is needed (post-hoc thresholds, z-scores, FDR over a
    pair matrix), use ``sttc_surrogate_dist`` + ``surrogate_p_value`` instead.

    Guarantee: the probability that ``decision`` differs from the decision
    based on the true (exhaustive) p-value is uniformly below ``risk_eps``
    (resampling risk; Theorem 1 of Ding, Gandy & Hahn 2020, split evenly
    between the two tails and the two decision directions via the union
    bound). Under a true null the unconditional false-"reject" rate is
    approximately ``alpha``.


    Args:
        spk_times_1 (np.ndarray): Spike times of train 1 within ``[start, stop]``.
        spk_times_2 (np.ndarray): Spike times of train 2 within ``[start, stop]``.
        dt (float | int): Coincidence window of the STTC, in the same unit as
            the spike times.
        start (float | int): Start of the analysis window.
        stop (float | int): End of the analysis window.
        null (NullModel): Null model for the surrogates; see
            ``sttc_surrogate_dist`` and the null config classes. Required,
            because it defines what a "reject" means: "circular_shift"
            tests for any relation between the trains, including shared
            slow rate modulation, while "interval_jitter" tests for
            synchrony beyond rate changes slower than its width.
        alpha (float, optional): Significance threshold of the two-sided test.
            Pre-registered: changing it requires re-running. Defaults to 0.05.
        risk_eps (float, optional): Uniform bound on the resampling risk
            (probability of a decision differing from the exhaustive one).
            Defaults to 0.05.
        max_reps (int, optional): Truncation point; "inconclusive" beyond it.
            Defaults to 10000.
        min_reps (int, optional): Draws accumulated before any decision is
            checked (purely practical; the guarantee holds for any value).
            Defaults to 100.
        rng (int | np.random.Generator | None, optional): Seed or generator
            for the surrogates. Defaults to None.
        chunk_reps (int, optional): Surrogates drawn per vectorized chunk;
            larger values amortize overhead but delay stopping. Defaults to 128.

    Returns:
        SttcSignificanceResult: Named tuple with the add-one p-value of the
        drawn surrogates, a confidence interval for the smaller-tail
        exceedance probability, the certified decision, the number of draws,
        the tail that drove a "reject" decision and the surrogates themselves.

    Warns:
        UserWarning: If ``max_reps`` exceeds the number of distinct
        surrogates the null can produce (see ``surrogate_support``); the
        exact two-sided p-value is then bounded below by ``2 / (support + 1)``.
    """
    prep = _prepare_surrogates(spk_times_1, spk_times_2, dt, start, stop, null)
    observed = float(sttc(prep.t1, prep.t2, prep.scale, prep.start, prep.stop)[0])
    support = _support_from_prep(prep)
    if max_reps > support:
        _warn_limited_support(support, prep.method, "max_reps", max_reps)

    rng = _as_generator(rng)
    stream = _SurrogateStream(prep, rng)
    return sequential_mc_test(
        observed,
        stream.draw,
        alpha=alpha,
        risk_eps=risk_eps,
        max_reps=max_reps,
        min_reps=min_reps,
        chunk_reps=chunk_reps,
    )
