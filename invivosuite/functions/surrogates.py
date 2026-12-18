"""Statistic-agnostic surrogate machinery for spike-train null models.

Null-model configuration objects (``PoissonNull``, ``ISIShuffleNull``,
``CircularShiftNull``, ``JitterNull``), batched surrogate-train generation,
support counting, add-one Monte-Carlo p-values and the sequential
confidence-sequence (CSM) significance machinery live here, independent of
any statistic. Consumers generate surrogate trains with ``SurrogateStream``
and evaluate their own statistic on the drawn rows: the STTC wraps this in
``spike_functions.sttc_methods``, the PPC circular-shift null in
``spike_lfp_functions.spike_phase``.

The generation code was moved verbatim from ``sttc_methods.py``, so the
random consumption pattern (and therefore every seeded null distribution)
is unchanged; ``tests/test_surrogates.py`` pins this against a fixture
generated with the pre-refactor API.
"""

import math
import warnings
from typing import Literal, NamedTuple

import numpy as np
from scipy import stats

__all__ = [
    "CSMTail",
    "CircularShiftNull",
    "ISIShuffleNull",
    "JitterNull",
    "NullModel",
    "NullName",
    "NullPrep",
    "PoissonNull",
    "SignificanceResult",
    "SurrogateDraw",
    "SurrogateStream",
    "TARGET_BYTES",
    "Trains",
    "as_generator",
    "as_null_model",
    "csm_interval",
    "multiset_permutations",
    "null_prep",
    "prepare_null",
    "prepare_trains",
    "sequential_mc_test",
    "support_from_prep",
    "surrogate_p_value",
    "warn_limited_support",
]


#: Maximum working-set size (bytes) of the temporary matrices built per chunk
#: of surrogate draws/evaluations; consumers size their chunks with it.
TARGET_BYTES = 2**26

#: Rounds of redrawing empty renewal-null surrogate trains before giving up.
_MAX_EMPTY_REDRAWS = 1000


def as_generator(rng: int | np.random.Generator | None) -> np.random.Generator:
    """Normalize an ``rng`` argument to a ``numpy.random.Generator``.

    Args:
        rng (int | np.random.Generator | None): Seed for a fresh generator, an
            existing generator (passed through unchanged) or None for an
            unseeded generator.

    Returns:
        np.random.Generator: Generator to draw random values from.
    """
    if isinstance(rng, np.random.Generator):
        return rng
    return np.random.default_rng(rng)


def multiset_permutations(values: np.ndarray) -> int:
    """Number of distinct permutations of a sequence (multinomial count)."""
    _, counts = np.unique(values, return_counts=True)
    total = math.factorial(int(values.size))
    for count in counts:
        total //= math.factorial(int(count))
    return total


class PoissonNull(NamedTuple):
    """Rate-matched renewal null with shifted-exponential inter-event intervals.

    Both trains are regenerated as independent renewal processes with the
    observed rates: inter-event intervals are ``refractory + Exp(scale)``
    with ``scale = 1 / rate - refractory``, so the mean IEI is exactly
    ``1 / rate``. A ``None`` refractory auto-fits the dead time as the
    minimum observed IEI of that train (the exact location MLE of the
    shifted exponential); an explicit value keeps the mean IEI at
    ``1 / rate``. Surrogate trains with no spike inside the window are
    redrawn, i.e. the null is conditioned on at least one spike.

    Attributes:
        refractory_1 (float | None): Dead time of train 1; ``None`` auto-fits
            the minimum IEI. Must be smaller than ``1 / rate``.
            Defaults to None.
        refractory_2 (float | None): Dead time of train 2; ``None`` auto-fits
            the minimum IEI. Defaults to None.
    """

    refractory_1: float | None = None
    refractory_2: float | None = None


class ISIShuffleNull(NamedTuple):
    """IEI-permutation null.

    Both trains keep their observed inter-event intervals, permuted
    independently and anchored at the observed first spike. Destroys
    synchrony but not the IEI distribution; does not preserve rate
    co-modulation, which makes this null anti-conservative under slow rate
    drift.
    """


class CircularShiftNull(NamedTuple):
    """Circular time-shift null, the most conservative option.

    Train 1 is kept fixed and train 2 is rotated by a random shift in
    ``[min_shift, (stop - start) - min_shift]``, which preserves spike counts
    and inter-event intervals exactly, including rate co-modulation. Integer
    spike times receive integer shifts, so about
    ``span - 2 * min_shift + 1`` distinct surrogates exist on the sample
    grid (see ``surrogate_support``); float spike times admit a continuum.

    Attributes:
        min_shift (float | None): Smallest circular shift; ``None`` falls
            back to the caller's dependence time scale (for the STTC
            ``dt``). Defaults to None.
    """

    min_shift: float | None = None


class JitterNull(NamedTuple):
    """Uniform-jitter null.

    Both trains are displaced independently by uniform draws within
    ``window`` with wrap-around on the analysis window. Use a window of at
    least a few times the dependence time scale (for the STTC ``dt``).

    Attributes:
        window (float | None): Width of the jitter window; ``None`` falls
            back to the caller's default (for the STTC ``4 * dt``).
            Defaults to None.
    """

    window: float | None = None


#: Accepted name strings for a ``null`` argument.
NullName = Literal["poisson", "isi_shuffle", "circular_shift", "jitter"]
#: A null model: one of the config classes above or its name string.
NullModel = NullName | PoissonNull | ISIShuffleNull | CircularShiftNull | JitterNull

# Name -> config type. The names double as the internal ``NullPrep.method``
# tags and as the accepted ``null=`` shorthand.
_NULL_MODELS: dict[str, type] = {
    "poisson": PoissonNull,
    "isi_shuffle": ISIShuffleNull,
    "circular_shift": CircularShiftNull,
    "jitter": JitterNull,
}


def as_null_model(
    null: NullModel,
) -> PoissonNull | ISIShuffleNull | CircularShiftNull | JitterNull:
    """Normalize a ``null`` argument to a null-model config instance."""
    if isinstance(null, str):
        if null not in _NULL_MODELS:
            raise ValueError(
                f"Unknown null model '{null}'. Use one of {sorted(_NULL_MODELS)}."
            )
        return _NULL_MODELS[null]()
    if not isinstance(null, tuple(_NULL_MODELS.values())):
        raise TypeError(
            "null must be a null-model config (PoissonNull, ISIShuffleNull, "
            "CircularShiftNull or JitterNull) or one of its names: "
            f"{sorted(_NULL_MODELS)}."
        )
    return null


class Trains(NamedTuple):
    """Two sorted spike trains on a shared, validated analysis window.

    Attributes:
        t1, t2 (np.ndarray): Sorted float64 spike times.
        start, stop (float): Analysis window bounds; ``span = stop - start``.
        was_int (bool): Whether train 2 arrived with an integer dtype. The
            circular-shift null then draws integer shifts on the sample grid
            (see ``support_from_prep``).
    """

    t1: np.ndarray
    t2: np.ndarray
    start: float
    stop: float
    span: float
    was_int: bool


def prepare_trains(
    spk_times_1: np.ndarray,
    spk_times_2: np.ndarray,
    start: float | int,
    stop: float | int,
) -> Trains:
    """Sort, convert and validate two spike trains on a common window.

    Args:
        spk_times_1 (np.ndarray): Spike times of train 1 within ``[start, stop]``.
        spk_times_2 (np.ndarray): Spike times of train 2 within ``[start, stop]``.
        start (float | int): Start of the analysis window.
        stop (float | int): End of the analysis window.

    Returns:
        Trains: Normalized trains and window constants.
    """
    if stop <= start:
        raise ValueError("stop must be larger than start.")
    was_int = np.asarray(spk_times_2).dtype.kind in "iu"
    t1 = np.sort(np.asarray(spk_times_1, dtype=np.float64).ravel())
    t2 = np.sort(np.asarray(spk_times_2, dtype=np.float64).ravel())
    if t1.size == 0 or t2.size == 0:
        raise ValueError("Both spike trains must contain at least one spike.")
    start = float(start)
    stop = float(stop)
    if t1[0] < start or t1[-1] > stop or t2[0] < start or t2[-1] > stop:
        raise ValueError("Spike times must lie within [start, stop].")
    return Trains(t1, t2, start, stop, stop - start, was_int)


class NullPrep(NamedTuple):
    """Validated inputs and per-null constants for surrogate generation.

    Attributes:
        method (str): Null-model tag (``poisson``, ``isi_shuffle``,
            ``circular_shift`` or ``jitter``).
        t1, t2 (np.ndarray): Sorted float64 spike times.
        scale (float | None): The caller's dependence time scale (for the
            STTC the coincidence window ``dt``); consumers without one pass
            ``None``. The generation code does not use it.
        start, stop, span (float): Analysis window and its width.
        was_int (bool): Whether train 2 arrived with an integer dtype.
        params (tuple): Per-null constants consumed by ``SurrogateStream``.
    """

    method: str
    t1: np.ndarray
    t2: np.ndarray
    scale: float | None
    start: float
    stop: float
    span: float
    was_int: bool
    params: tuple


def null_prep(
    trains: Trains,
    null: NullModel,
    scale: float | None = None,
    default_min_shift: float | None = None,
    default_jitter_window: float | None = None,
) -> NullPrep:
    """Resolve a null model on prepared trains into generation constants.

    ``None`` parameters of the config classes fall back to the
    caller-supplied defaults (``default_min_shift`` /
    ``default_jitter_window``); a consumer whose statistic has no natural
    default must pass the values explicitly.

    Args:
        trains (Trains): Output of ``prepare_trains``.
        null (NullModel): Null-model config or name string.
        scale (float | None, optional): Dependence time scale stored on the
            prep. Defaults to None.
        default_min_shift (float | None, optional): Fallback for
            ``CircularShiftNull(min_shift=None)``. Defaults to None.
        default_jitter_window (float | None, optional): Fallback for
            ``JitterNull(window=None)``. Defaults to None.

    Returns:
        NullPrep: Constants consumed by ``SurrogateStream``.
    """
    t1, t2, start, stop, span, was_int = trains
    null = as_null_model(null)

    if isinstance(null, PoissonNull):
        params = []
        for times, refractory in ((t1, null.refractory_1), (t2, null.refractory_2)):
            rate = times.size / span
            if refractory is None:
                if times.size < 2:
                    raise ValueError(
                        "Auto-fitting the refractory period needs at least "
                        "two spikes per train; pass it explicitly via "
                        "PoissonNull(refractory_1=..., refractory_2=...)."
                    )
                loc = float(np.min(np.diff(times)))
            else:
                loc = float(refractory)
            if loc < 0:
                raise ValueError("The refractory period cannot be negative.")
            if loc >= 1.0 / rate:
                raise ValueError(
                    f"The refractory period ({loc}) must be smaller than "
                    f"1 / rate ({1.0 / rate}) to keep a positive scale."
                )
            params.append((loc, 1.0 / rate - loc))
        n_est_1 = int(np.ceil(t1.size + 4 * np.sqrt(max(t1.size, 1.0))) + 10)
        n_est_2 = int(np.ceil(t2.size + 4 * np.sqrt(max(t2.size, 1.0))) + 10)
        return NullPrep(
            "poisson", t1, t2, scale, start, stop, span, was_int,
            (params[0], params[1], n_est_1, n_est_2),
        )

    if isinstance(null, ISIShuffleNull):
        if t1.size < 2 or t2.size < 2:
            raise ValueError("ISI shuffling needs at least two spikes per train.")
        return NullPrep(
            "isi_shuffle", t1, t2, scale, start, stop, span, was_int,
            (np.diff(t1), np.diff(t2)),
        )

    if isinstance(null, CircularShiftNull):
        min_shift = null.min_shift
        if min_shift is None:
            if default_min_shift is None:
                raise ValueError(
                    "CircularShiftNull needs min_shift; the caller supplied "
                    "no default_min_shift."
                )
            min_shift = default_min_shift
        if min_shift < 0:
            raise ValueError("min_shift cannot be negative.")
        if span < 2 * min_shift:
            raise ValueError(
                "The analysis window is too short: circular shifts need "
                "stop - start >= 2 * min_shift."
            )
        lo = float(min_shift)
        hi = span - lo
        lo_i = int(np.ceil(lo))
        hi_i = int(np.floor(hi))
        # Shifts are taken modulo span: on an integer-length window the
        # shifts k and k + span give the same train, which happens when the
        # range covers more than span integers (min_shift = 0 includes both
        # 0 and span). Keep one representative so draws stay uniform over
        # distinct realizations and the support count is exact.
        if was_int and float(span).is_integer() and hi_i - lo_i + 1 > span:
            hi_i = lo_i + int(span) - 1
        if was_int and lo_i > hi_i:
            raise ValueError(
                "The min_shift range contains no integer shift for "
                "integer spike times."
            )
        return NullPrep(
            "circular_shift", t1, t2, scale, start, stop, span, was_int,
            (lo, hi, lo_i, hi_i),
        )

    # JitterNull is the only remaining null model.
    window = default_jitter_window if null.window is None else float(null.window)
    if window is None:
        raise ValueError(
            "JitterNull needs window; the caller supplied no "
            "default_jitter_window."
        )
    if window < 0:
        raise ValueError("The jitter window cannot be negative.")
    return NullPrep("jitter", t1, t2, scale, start, stop, span, was_int, (window,))


def prepare_null(
    spk_times_1: np.ndarray,
    spk_times_2: np.ndarray,
    start: float | int,
    stop: float | int,
    null: NullModel,
    **kwargs,
) -> NullPrep:
    """One-shot ``prepare_trains`` + ``null_prep`` (see ``null_prep``)."""
    return null_prep(
        prepare_trains(spk_times_1, spk_times_2, start, stop), null, **kwargs
    )


def _renewal_chunk(rows, n_est, params, start, stop, rng):
    """Draw one chunk of renewal-process trains cumulatively summed from start.

    Args:
        rows (int): Number of surrogate trains to draw.
        n_est (int): Column budget of the draw matrix. Generously above the
            expected spike count; rows that never reach ``stop`` are redrawn
            with a larger budget.
        params (tuple[float, float]): ``(loc, scale)`` IEI parameters from
            ``null_prep``: intervals are ``loc + Exp(scale)``.
        start (float): Start of the analysis window.
        stop (float): End of the analysis window.
        rng (np.random.Generator): Generator for the draws.

    Returns:
        tuple[np.ndarray, np.ndarray]: The ``(rows, n_est)`` matrix of cumsum
        spike times and the number of spikes inside ``[start, stop)`` per row.
    """
    loc, scale = params

    def _draw(n_rows, n_cols):
        mat = np.cumsum(rng.exponential(scale, (n_rows, n_cols)), axis=1)
        if loc > 0.0:
            mat += loc * np.arange(1, n_cols + 1)
        mat += start
        return mat, (mat < stop).sum(axis=1)

    for _ in range(60):
        mat, counts = _draw(rows, n_est)
        # A surrogate train with no spikes has an undefined statistic (the
        # observed trains are non-empty by requirement), so empty rows are
        # redrawn: the null is conditioned on at least one spike. With the
        # observed rate the expected count is >= 1, so the chance of an
        # empty row is at most about exp(-1) and this converges quickly.
        # Rows are only redrawn when empty ones occur, which leaves the
        # random stream of all previously valid draws unchanged.
        for _ in range(_MAX_EMPTY_REDRAWS):
            empty = counts == 0
            if not empty.any():
                break
            sub, sub_counts = _draw(int(empty.sum()), n_est)
            mat[empty] = sub
            counts[empty] = sub_counts
        else:
            raise RuntimeError(
                "Could not draw non-empty surrogate trains; the firing rate "
                "is too low for the analysis window."
            )
        if counts.max() < n_est:
            return mat, counts
        n_est = 2 * n_est + 10
    raise RuntimeError("Could not fit surrogate trains into the analysis window.")


def _shuffle_chunk(rows, iei, t0, rng):
    """Build one chunk of IEI-shuffled trains, anchored at the first spike.

    Args:
        rows (int): Number of surrogate trains to build.
        iei (np.ndarray): Inter-event intervals to permute per row.
        t0 (float): First spike time all trains are anchored at.
        rng (np.random.Generator): Generator for the permutations.

    Returns:
        np.ndarray: ``(rows, iei.size + 1)`` matrix of sorted surrogate trains.
    """
    tile = np.tile(iei, (rows, 1))
    rng.permuted(tile, axis=1, out=tile)
    tile = np.cumsum(tile, axis=1)
    tile += t0
    return np.concatenate([np.full((rows, 1), t0, dtype=np.float64), tile], axis=1)


def _jitter_chunk(rows, times, start, span, window, rng):
    """Build one chunk of uniformly jittered trains with wrap-around.

    Args:
        rows (int): Number of surrogate trains to build.
        times (np.ndarray): Sorted spike times of the observed train.
        start (float): Start of the analysis window.
        span (float): Width of the analysis window (``stop - start``).
        window (float): Width of the jitter window.
        rng (np.random.Generator): Generator for the displacements.

    Returns:
        np.ndarray: ``(rows, times.size)`` matrix of sorted surrogate trains.
    """
    offsets = rng.uniform(-window / 2, window / 2, (rows, times.size))
    mat = start + np.mod(times - start + offsets, span)
    mat.sort(axis=1)
    return mat


class SurrogateDraw(NamedTuple):
    """Surrogate spike trains for one chunk of draws.

    Which fields are populated depends on the null model: the renewal null
    (``poisson``) returns ragged rows as ``mat``/``counts`` pairs (``mat``
    holds the full cumsum draw, ``counts`` the spikes inside the window);
    ``isi_shuffle`` and ``jitter`` return fixed-width matrices with
    ``counts = None``; the circular-shift null shifts only train 2 and
    leaves ``mat1 = None`` (train 1 is kept fixed by definition).
    """

    mat1: np.ndarray | None
    counts1: np.ndarray | None
    mat2: np.ndarray | None
    counts2: np.ndarray | None


class SurrogateStream:
    """Draw surrogate spike trains from a prepared null model in chunks.

    Generation only: ``draw`` returns train matrices (see ``SurrogateDraw``)
    and the caller evaluates its own statistic on them, so the same
    generation code serves any statistic. The chunk sizes are chosen by the
    caller, so fixed-``reps`` consumers and sequential (early-stopping)
    consumers share the exact same per-method generation code and random
    consumption pattern.

    Attributes:
        prep (NullPrep): The prepared null the stream draws from.
    """

    def __init__(self, prep: NullPrep, rng: int | np.random.Generator | None):
        self.prep = prep
        self._rng = as_generator(rng)

    def draw(self, rows: int) -> SurrogateDraw:
        """Draw exactly ``rows`` new surrogate trains."""
        rows = int(rows)
        if rows < 1:
            raise ValueError("rows must be at least 1.")
        prep = self.prep
        rng = self._rng
        start, stop, span = prep.start, prep.stop, prep.span
        if prep.method == "poisson":
            params_1, params_2, n_est_1, n_est_2 = prep.params
            mat1, counts1 = _renewal_chunk(rows, n_est_1, params_1, start, stop, rng)
            mat2, counts2 = _renewal_chunk(rows, n_est_2, params_2, start, stop, rng)
            return SurrogateDraw(mat1, counts1, mat2, counts2)
        if prep.method == "isi_shuffle":
            iei1, iei2 = prep.params
            mat1 = _shuffle_chunk(rows, iei1, prep.t1[0], rng)
            mat2 = _shuffle_chunk(rows, iei2, prep.t2[0], rng)
            return SurrogateDraw(mat1, None, mat2, None)
        if prep.method == "circular_shift":
            lo, hi, lo_i, hi_i = prep.params
            if prep.was_int:
                shifts = rng.integers(lo_i, hi_i + 1, size=rows).astype(np.float64)
            else:
                shifts = rng.uniform(lo, hi, size=rows)
            mat2 = start + np.mod(prep.t2 - start + shifts[:, None], span)
            mat2.sort(axis=1)
            return SurrogateDraw(None, None, mat2, None)
        if prep.method == "jitter":
            (window,) = prep.params
            mat1 = _jitter_chunk(rows, prep.t1, start, span, window, rng)
            mat2 = _jitter_chunk(rows, prep.t2, start, span, window, rng)
            return SurrogateDraw(mat1, None, mat2, None)
        # pragma: no cover - null_prep already rejects these
        raise ValueError(f"Unknown method '{prep.method}'.")


def support_from_prep(prep: NullPrep) -> int | float:
    """Distinct surrogate realizations available under the prepared null."""
    if prep.method == "circular_shift":
        if not prep.was_int:
            return np.inf
        _, _, lo_i, hi_i = prep.params
        return max(hi_i - lo_i + 1, 0)
    if prep.method == "isi_shuffle":
        return multiset_permutations(np.diff(prep.t1)) * multiset_permutations(
            np.diff(prep.t2)
        )
    # "poisson" and "jitter" have continuous degrees of freedom
    return np.inf


def warn_limited_support(
    support: int | float, method: str, label: str, value: int
) -> None:
    """Warn that the requested number of draws exceeds the null's support."""
    warnings.warn(
        f"The '{method}' null only supports {support} distinct surrogates for "
        f"these spike trains; {label}={value} exceeds it, so surrogates will "
        f"repeat realizations and exact p-values cannot go below "
        f"2 / ({support} + 1). Consider fewer draws, a different null, or "
        "exhaustive enumeration of the support.",
        UserWarning,
        stacklevel=2,
    )


def surrogate_p_value(observed: float, dist: np.ndarray) -> float:
    """Two-sided Monte-Carlo p-value of ``observed`` against a null distribution.

    Uses the add-one correction (Phipson & Smyth 2010): each tail is estimated
    as ``(1 + count) / (reps + 1)``, so the p-value is never zero and the
    smallest attainable value is ``2 / (reps + 1)``.

    Non-finite surrogates (an unmeasurable statistic, e.g. a saturated STTC)
    belong to neither tail; counting them in ``reps`` would shrink both
    tails and make the test anti-conservative. They are dropped with a
    warning, so the null is conditioned on the statistic being defined.

    Args:
        observed (float): Observed statistic value.
        dist (np.ndarray): Null distribution of the statistic from surrogates.

    Returns:
        float: Two-sided p-value in ``(0, 1]``.

    Warns:
        UserWarning: If ``dist`` contains non-finite values.
    """
    dist = np.asarray(dist, dtype=np.float64).ravel()
    if not np.isfinite(observed):
        raise ValueError("observed must be finite.")
    finite = np.isfinite(dist)
    if not finite.all():
        n_bad = int(dist.size - np.count_nonzero(finite))
        warnings.warn(
            f"{n_bad} of {dist.size} surrogate values are non-finite "
            "(unmeasurable) and were excluded from the p-value.",
            UserWarning,
            stacklevel=2,
        )
        dist = dist[finite]
    if dist.size == 0:
        raise ValueError("dist must contain at least one finite surrogate value.")
    right = (np.count_nonzero(dist >= observed) + 1) / (dist.size + 1)
    left = (np.count_nonzero(dist <= observed) + 1) / (dist.size + 1)
    return float(min(1.0, 2.0 * min(left, right)))


class CSMTail:
    """One tail of a CSM sequential Monte-Carlo test.

    Implements the confidence sequence method of Ding, Gandy & Hahn (2020)
    for a stream of exceedance indicators ``X_i = 1{surrogate_i is at least
    as extreme as the observation}``, which are iid Bernoulli(p) with ``p``
    the true tail probability. The stream is consumed until
    ``tau = inf{n : (n + 1) b(n, alpha, S_n) <= eps}`` with
    ``b(n, alpha, k) = C(n, k) alpha**k (1 - alpha)**(n - k)`` (Robbins 1970),
    after which the tail is decided: "reject" if ``S_tau / tau < alpha`` (the
    confidence sequence lies below ``alpha``, so ``p <= alpha``) and
    "not_reject" otherwise. By Theorem 1 of Ding, Gandy & Hahn (2020) the
    probability that this decision differs from the decision based on the
    true tail probability is uniformly below ``eps``.

    Attributes:
        state (str): "running", "reject" or "not_reject".
        tau_n, tau_s (int): Sample count and exceedance count at stopping.
    """

    def __init__(self, alpha: float, eps: float, min_reps: int = 1):
        self.alpha = float(alpha)
        self.log_eps = math.log(eps)
        self.min_reps = int(min_reps)
        self.n = 0
        self.s = 0
        self.state = "running"
        self.tau_n = 0
        self.tau_s = 0

    def update(self, indicators: np.ndarray) -> str | None:
        """Feed exceedance indicators; return the tail decision or None.

        The decision is taken at the first sample where the CSM stopping rule
        fires; later samples of the same chunk do not change it.
        """
        if self.state != "running" or indicators.size == 0:
            return None
        s = self.s + np.cumsum(np.asarray(indicators, dtype=np.int64))
        n = self.n + np.arange(1, indicators.size + 1, dtype=np.int64)
        with np.errstate(invalid="ignore", divide="ignore"):
            log_pmf = stats.binom.logpmf(s, n, self.alpha)
            fires = (n >= self.min_reps) & (
                np.log(n + 1.0) + log_pmf <= self.log_eps
            )
        if not fires.any():
            self.n = int(n[-1])
            self.s = int(s[-1])
            return None
        idx = int(np.argmax(fires))
        self.tau_n = int(n[idx])
        self.tau_s = int(s[idx])
        if self.tau_s < self.alpha * self.tau_n:
            self.state = "reject"
        else:
            self.state = "not_reject"
        return self.state


def csm_interval(n: int, s: int, eps: float) -> tuple[float, float]:
    """Endpoints of the CSM confidence interval ``{p : (n + 1) b(n, p, s) > eps}``.

    Robbins' (1970) confidence sequence for the true exceedance probability
    ``p`` given ``s`` exceedances in ``n`` draws; each member ``I_n`` of the
    sequence covers ``p`` with probability at least ``1 - eps``.
    """
    n = int(n)
    s = int(s)
    if n <= 0:  # no information: the interval is the whole unit interval
        return 0.0, 1.0
    log_target = math.log(eps) - math.log(n + 1.0)

    if s == 0:
        return 0.0, 1.0 - math.exp(log_target / n)
    if s == n:
        return math.exp(log_target / n), 1.0

    def log_b(p: float) -> float:
        with np.errstate(all="ignore"):
            value = float(stats.binom.logpmf(s, n, p))
        return value if np.isfinite(value) else -np.inf

    p0 = s / n
    if log_b(p0) <= log_target:  # defensive; unreachable for 0 < s < n < inf
        return 0.0, 1.0
    lower, upper = 0.0, p0
    for _ in range(100):  # lower root: log_b increases on (0, p0)
        mid = 0.5 * (lower + upper)
        if log_b(mid) < log_target:
            lower = mid
        else:
            upper = mid
    low = upper
    lower, upper = p0, 1.0
    for _ in range(100):  # upper root: log_b decreases on (p0, 1)
        mid = 0.5 * (lower + upper)
        if log_b(mid) > log_target:
            lower = mid
        else:
            upper = mid
    return low, lower


class SignificanceResult(NamedTuple):
    """Result of a sequential surrogate significance test.

    Attributes:
        p_value (float): Conventional two-sided add-one Monte-Carlo p-value
            (Phipson & Smyth 2010) computed from the drawn surrogates.
        ci_low (float): Lower end of the confidence interval for the
            exceedance probability of the smaller tail (the quantity the
            decision is based on). For a certified decision it is the
            deciding tail's interval at its stopping time, so it lies
            entirely below ("reject") or above ("fail_to_reject")
            ``alpha / 2``; for "inconclusive" it uses all drawn surrogates.
        ci_high (float): Upper end of that interval.
        decision (Literal["reject", "fail_to_reject", "inconclusive"]):
            "reject" = significant at ``alpha``; "fail_to_reject" = both tails
            certified above ``alpha / 2``; "inconclusive" = truncated at
            ``max_reps`` without a certified decision.
        reps (int): Number of surrogates that were drawn.
        tail (Literal["right", "left", "none"]): Which tail drove a "reject"
            decision ("right" = surrogates at least as large as the
            observation, "left" = at most as large; "none" otherwise).
        surrogates (np.ndarray): The drawn surrogate statistic values
            (length ``reps``).
    """

    p_value: float
    ci_low: float
    ci_high: float
    decision: Literal["reject", "fail_to_reject", "inconclusive"]
    reps: int
    tail: Literal["right", "left", "none"]
    surrogates: np.ndarray


def sequential_mc_test(
    observed: float,
    draw,
    alpha: float = 0.05,
    risk_eps: float = 0.05,
    max_reps: int = 10_000,
    min_reps: int = 100,
    chunk_reps: int = 128,
) -> SignificanceResult:
    """Sequential two-sided significance decision for a surrogate test.

    Draws surrogate statistic values in chunks via ``draw(rows) -> ndarray``
    and stops as soon as the confidence sequence method (CSM; Ding, Gandy &
    Hahn 2020, in the sequential Monte-Carlo testing lineage of Besag &
    Clifford 1991) can certify the two-sided decision at ``alpha``: "reject"
    once the exceedance probability of the more extreme tail is certified
    below ``alpha / 2``, "fail_to_reject" once both tails are certified above
    ``alpha / 2``, and "inconclusive" if neither happens within ``max_reps``
    draws (borderline observations can run to the cap; the expected stopping
    time diverges as the true p-value approaches ``alpha``, which is why a
    cap is mandatory).

    This is a *decision* function: ``alpha`` is part of the contract and the
    error guarantee applies to the returned ``decision`` only. When a reusable
    null distribution is needed (post-hoc thresholds, z-scores, FDR over a
    matrix of statistics), draw the null with the consumer's
    ``*_surrogate_dist`` function and use ``surrogate_p_value`` instead.

    Guarantee: the probability that ``decision`` differs from the decision
    based on the true (exhaustive) p-value is uniformly below ``risk_eps``
    (resampling risk; Theorem 1 of Ding, Gandy & Hahn 2020, split evenly
    between the two tails and the two decision directions via the union
    bound). Under a true null the unconditional false-"reject" rate is
    approximately ``alpha``.

    Non-finite surrogate values (an unmeasurable statistic) are kept in
    ``surrogates`` and counted in ``reps`` but excluded from the exceedance
    streams, the p-value and the interval, i.e. the test is conditional on
    the statistic being defined.

    Args:
        observed (float): Observed statistic value (must be finite).
        draw (callable): ``draw(rows) -> np.ndarray`` returning ``rows`` new
            surrogate statistic values; it must consume its random source in a
            reproducible order for seeded reproducibility.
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
        chunk_reps (int, optional): Surrogates drawn per vectorized chunk;
            larger values amortize overhead but delay stopping. Defaults to
            128.

    Returns:
        SignificanceResult: Named tuple with the add-one p-value of the
        drawn surrogates, a confidence interval for the smaller-tail
        exceedance probability, the certified decision, the number of draws,
        the tail that drove a "reject" decision and the surrogates themselves.
    """
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must lie in (0, 1).")
    if not 0.0 < risk_eps < 1.0:
        raise ValueError("risk_eps must lie in (0, 1).")
    if max_reps < 1:
        raise ValueError("max_reps must be at least 1.")
    if not 1 <= min_reps <= max_reps:
        raise ValueError("min_reps must satisfy 1 <= min_reps <= max_reps.")
    if chunk_reps < 1:
        raise ValueError("chunk_reps must be at least 1.")
    if not np.isfinite(observed):
        raise ValueError(
            "observed must be finite; the statistic is unmeasurable for this "
            "input, so no significance decision exists."
        )
    alpha_tail = alpha / 2.0
    eps_tail = risk_eps / 2.0
    tail_right = CSMTail(alpha_tail, eps_tail, min_reps)
    tail_left = CSMTail(alpha_tail, eps_tail, min_reps)
    chunks: list[np.ndarray] = []
    n_drawn = 0
    decision = "inconclusive"
    tail = "none"
    while n_drawn < max_reps:
        chunk = np.asarray(
            draw(min(chunk_reps, max_reps - n_drawn)), dtype=np.float64
        ).ravel()
        chunks.append(chunk)
        n_drawn += chunk.size
        # Unmeasurable (nan) surrogates are excluded from the exceedance
        # stream: the null is conditioned on the statistic being defined.
        valid = chunk[np.isfinite(chunk)]
        d_right = tail_right.update(valid >= observed)
        d_left = tail_left.update(valid <= observed)
        if d_right == "reject" or d_left == "reject":
            decision = "reject"
            if d_right == "reject" and (
                d_left != "reject"
                or tail_right.tau_s / tail_right.tau_n
                <= tail_left.tau_s / tail_left.tau_n
            ):
                tail = "right"
            else:
                tail = "left"
            break
        # Each tail reports its decision only in the chunk where it fires,
        # so "fail_to_reject" must be judged on the persistent states: the
        # two tails routinely certify in different chunks.
        if tail_right.state == "not_reject" and tail_left.state == "not_reject":
            decision = "fail_to_reject"
            break
    surrogates = (
        np.concatenate(chunks) if chunks else np.empty(0, dtype=np.float64)
    )
    finite = surrogates[np.isfinite(surrogates)]
    if finite.size == 0:
        raise ValueError(
            "Every surrogate was unmeasurable (non-finite); the null "
            "distribution is empty."
        )
    if finite.size < surrogates.size:
        warnings.warn(
            f"{surrogates.size - finite.size} of {surrogates.size} surrogate "
            "values are non-finite (unmeasurable) and were excluded from the "
            "test.",
            UserWarning,
            stacklevel=2,
        )
    p_value = surrogate_p_value(observed, finite)
    # Report the interval that certified the decision: the deciding tail's
    # confidence-sequence member at its stopping time, which excludes
    # alpha / 2 by construction. Recomputing it over all draws (including
    # those after the stop within the last chunk, or from a tail that
    # stopped earlier) can contradict the certified decision.
    if decision == "reject":
        decider = tail_right if tail == "right" else tail_left
        ci_low, ci_high = csm_interval(decider.tau_n, decider.tau_s, eps_tail)
    elif decision == "fail_to_reject":
        decider = min(
            (tail_right, tail_left), key=lambda t: t.tau_s / t.tau_n
        )
        ci_low, ci_high = csm_interval(decider.tau_n, decider.tau_s, eps_tail)
    else:
        s_min = min(
            int((finite >= observed).sum()), int((finite <= observed).sum())
        )
        ci_low, ci_high = csm_interval(finite.size, s_min, eps_tail)
    return SignificanceResult(
        float(p_value),
        float(ci_low),
        float(ci_high),
        decision,
        int(n_drawn),
        tail,
        surrogates,
    )