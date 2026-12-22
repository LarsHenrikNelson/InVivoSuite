"""Null-model dispatch and batched surrogate-train generation.

Holds the null-model registry (name strings -> config classes), train
preparation (``prepare_trains``), the per-null constant resolution
(``null_prep``), the chunked generator (``SurrogateStream``) and support
counting. The renewal (``PoissonNull``), IEI-permutation
(``ISIShuffleNull``) and circular-shift (``CircularShiftNull``) nulls are
defined here; the jitter family (``JitterNull``, ``IntervalJitterNull``,
``AdaptiveDitherNull``) lives in ``surrogates.jitter``, the joint-ISI
dither (``JointISINull``) in ``surrogates.joint_isi`` and the
operational-time dithers (``OperationalDitherNull``,
``OperationalJointISINull``) in ``surrogates.operational``, the pattern
jitter (``PatternJitterNull``) in ``surrogates.pattern`` and the
point-process GLM (``GLMNull``) in ``surrogates.glm``.

The generation code was moved verbatim from ``sttc_methods.py``, so the
random consumption pattern (and therefore every seeded null distribution)
is unchanged; ``tests/test_surrogates.py`` pins this against a fixture
generated with the pre-refactor API.
"""

import math
import warnings
from typing import Literal, NamedTuple

import numpy as np

from .glm import GLMNull, fit_glm, simulate_glm
from .jitter import (
    AdaptiveDitherNull,
    IntervalJitterNull,
    JitterNull,
    _bounded_chunk,
    _interval_jitter_bounds,
    _adaptive_dither_bounds,
    _jitter_chunk,
)
from .joint_isi import JointISINull, _joint_isi_chunk, joint_isi_prep
from .operational import (
    OperationalDitherNull,
    OperationalJointISINull,
    _operational_chunk,
    _operational_joint_isi_chunk,
    operational_joint_isi_prep,
    operational_prep,
)
from .pattern import PatternJitterNull, _pattern_chunk, pattern_prep

__all__ = [
    "CircularShiftNull",
    "ISIShuffleNull",
    "NullConfig",
    "NullModel",
    "NullName",
    "NullPrep",
    "PoissonNull",
    "SurrogateDraw",
    "SurrogateStream",
    "TARGET_BYTES",
    "Trains",
    "as_generator",
    "as_null_model",
    "multiset_permutations",
    "null_prep",
    "prepare_null",
    "prepare_trains",
    "support_from_prep",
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
    synchrony but not the IEI distribution. Rate modulation is not preserved
    either, neither each train's own nor what the trains share, so shared
    slow drift is flagged as synchrony.
    """


class CircularShiftNull(NamedTuple):
    """Circular time-shift null: tests for any relation between the trains.

    Train 1 is kept fixed and train 2 is rotated by a random shift in
    ``[min_shift, (stop - start) - min_shift]``, which preserves spike counts
    and, except at the wrap point, inter-event intervals, bursts and each
    train's own rate modulation. The alignment between the trains is
    destroyed at every time scale, so rate modulation *shared* by the
    trains (slow drift, state changes) is not preserved and is flagged like
    fine synchrony; use ``IntervalJitterNull`` to test for synchrony beyond
    slow co-modulation. Integer
    spike times receive integer shifts, so about
    ``span - 2 * min_shift + 1`` distinct surrogates exist on the sample
    grid (see ``surrogate_support``); float spike times admit a continuum.

    Attributes:
        min_shift (float | None): Smallest circular shift; ``None`` falls
            back to the caller's dependence time scale (for the STTC
            ``dt``). Defaults to None.
    """

    min_shift: float | None = None


#: Accepted name strings for a ``null`` argument.
NullName = Literal[
    "poisson", "isi_shuffle", "circular_shift", "jitter", "interval_jitter",
    "adaptive_dither", "joint_isi", "operational_dither",
    "operational_joint_isi", "pattern_jitter", "glm",
]
#: A null-model config instance.
NullConfig = (
    PoissonNull
    | ISIShuffleNull
    | CircularShiftNull
    | JitterNull
    | IntervalJitterNull
    | AdaptiveDitherNull
    | JointISINull
    | OperationalDitherNull
    | OperationalJointISINull
    | PatternJitterNull
    | GLMNull
)
#: A null model: one of the config classes or its name string.
NullModel = NullName | NullConfig

# Name -> config type. The names double as the internal ``NullPrep.method``
# tags and as the accepted ``null=`` shorthand.
_NULL_MODELS: dict[str, type] = {
    "poisson": PoissonNull,
    "isi_shuffle": ISIShuffleNull,
    "circular_shift": CircularShiftNull,
    "jitter": JitterNull,
    "interval_jitter": IntervalJitterNull,
    "adaptive_dither": AdaptiveDitherNull,
    "joint_isi": JointISINull,
    "operational_dither": OperationalDitherNull,
    "operational_joint_isi": OperationalJointISINull,
    "pattern_jitter": PatternJitterNull,
    "glm": GLMNull,
}


def as_null_model(null: NullModel) -> NullConfig:
    """Normalize a ``null`` argument to a null-model config instance."""
    if isinstance(null, str):
        if null not in _NULL_MODELS:
            raise ValueError(
                f"Unknown null model '{null}'. Use one of {sorted(_NULL_MODELS)}."
            )
        return _NULL_MODELS[null]()
    if not isinstance(null, tuple(_NULL_MODELS.values())):
        raise TypeError(
            "null must be a null-model config ("
            f"{', '.join(cls.__name__ for cls in _NULL_MODELS.values())}) "
            f"or one of its names: {sorted(_NULL_MODELS)}."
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
        method (str): Null-model tag: the name string of the null (see
            ``NullName``).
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


def _check_joint_isi_train(times):
    """Reject trains without a single pair of successive positive ISIs."""
    isi = np.diff(times)
    if np.count_nonzero((isi[:-1] > 0) & (isi[1:] > 0)) < 1:
        raise ValueError(
            "Joint-ISI dithering needs at least one pair of successive "
            "positive ISIs (three distinct spikes) per train."
        )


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
            ``JitterNull(window=None)``, ``IntervalJitterNull(width=None)``,
            ``JointISINull(dither=None)``,
            ``OperationalDitherNull(dither=None)``,
            ``OperationalJointISINull(dither=None)`` and
            ``PatternJitterNull(width=None)``. Defaults to None.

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

    if isinstance(null, IntervalJitterNull):
        width = default_jitter_window if null.width is None else float(null.width)
        if width is None:
            raise ValueError(
                "IntervalJitterNull needs width; the caller supplied no "
                "default_jitter_window."
            )
        if not width > 0:
            raise ValueError("The interval-jitter width must be positive.")
        return NullPrep(
            "interval_jitter", t1, t2, scale, start, stop, span, was_int,
            (
                _interval_jitter_bounds(t1, start, stop, width),
                _interval_jitter_bounds(t2, start, stop, width),
            ),
        )

    if isinstance(null, AdaptiveDitherNull):
        return NullPrep(
            "adaptive_dither", t1, t2, scale, start, stop, span, was_int,
            (
                _adaptive_dither_bounds(t1, start, stop),
                _adaptive_dither_bounds(t2, start, stop),
            ),
        )

    if isinstance(null, JointISINull):
        dither = default_jitter_window if null.dither is None else float(null.dither)
        if dither is None:
            raise ValueError(
                "JointISINull needs dither; the caller supplied no "
                "default_jitter_window."
            )
        if not dither > 0:
            raise ValueError("The joint-ISI dither must be positive.")
        if not (np.isfinite(null.sigma) and null.sigma > 0):
            raise ValueError("The joint-ISI smoothing sigma must be positive.")
        preps = []
        for times in (t1, t2):
            _check_joint_isi_train(times)
            preps.append(
                joint_isi_prep(
                    times, dither, float(null.sigma), bool(null.use_sqrt),
                    bool(null.cutoff), bool(null.symmetric),
                )
            )
        return NullPrep(
            "joint_isi", t1, t2, scale, start, stop, span, was_int, tuple(preps)
        )

    if isinstance(null, OperationalDitherNull):
        dither = default_jitter_window if null.dither is None else float(null.dither)
        if dither is None:
            raise ValueError(
                "OperationalDitherNull needs dither; the caller supplied no "
                "default_jitter_window."
            )
        if not (np.isfinite(dither) and dither >= 0):
            raise ValueError("The operational dither must be finite and >= 0.")
        bandwidth = dither if null.bandwidth is None else float(null.bandwidth)
        needs_estimate = null.rate_1 is None or null.rate_2 is None
        if needs_estimate and not (np.isfinite(bandwidth) and bandwidth > 0):
            raise ValueError(
                "The rate-estimate bandwidth must be positive (pass "
                "bandwidth explicitly when dither is 0)."
            )
        preps = tuple(
            operational_prep(times, start, stop, dither, rate, bandwidth)
            for times, rate in ((t1, null.rate_1), (t2, null.rate_2))
        )
        return NullPrep(
            "operational_dither", t1, t2, scale, start, stop, span, was_int, preps
        )

    if isinstance(null, OperationalJointISINull):
        dither = default_jitter_window if null.dither is None else float(null.dither)
        if dither is None:
            raise ValueError(
                "OperationalJointISINull needs dither; the caller supplied no "
                "default_jitter_window."
            )
        if not dither > 0:
            raise ValueError("The joint-ISI dither must be positive.")
        if not (np.isfinite(null.sigma) and null.sigma > 0):
            raise ValueError("The joint-ISI smoothing sigma must be positive.")
        bandwidth = dither if null.bandwidth is None else float(null.bandwidth)
        needs_estimate = null.rate_1 is None or null.rate_2 is None
        if needs_estimate and not (np.isfinite(bandwidth) and bandwidth > 0):
            raise ValueError(
                "The rate-estimate bandwidth must be positive and finite "
                "(pass bandwidth explicitly when dither is infinite)."
            )
        for times in (t1, t2):
            _check_joint_isi_train(times)
        preps = tuple(
            operational_joint_isi_prep(
                times, start, stop, dither, rate, bandwidth, float(null.sigma),
                bool(null.use_sqrt), bool(null.cutoff), bool(null.symmetric),
            )
            for times, rate in ((t1, null.rate_1), (t2, null.rate_2))
        )
        return NullPrep(
            "operational_joint_isi", t1, t2, scale, start, stop, span, was_int,
            preps,
        )

    if isinstance(null, PatternJitterNull):
        if null.history is None:
            raise ValueError(
                "PatternJitterNull needs history, the longest ISI to keep "
                "exactly: pass PatternJitterNull(history=...) with a value "
                "between the within-burst and between-burst ISIs."
            )
        history = float(null.history)
        if not (np.isfinite(history) and history >= 0):
            raise ValueError("The pattern-jitter history must be finite and >= 0.")
        width = default_jitter_window if null.width is None else float(null.width)
        if width is None:
            raise ValueError(
                "PatternJitterNull needs width; the caller supplied no "
                "default_jitter_window."
            )
        if not (np.isfinite(width) and width > 0):
            raise ValueError("The pattern-jitter width must be positive and finite.")
        if null.anchor not in ("onset", "spike"):
            raise ValueError("The pattern-jitter anchor must be 'onset' or 'spike'.")
        preps = tuple(
            pattern_prep(times, start, stop, history, width, null.anchor)
            for times in (t1, t2)
        )
        return NullPrep(
            "pattern_jitter", t1, t2, scale, start, stop, span, was_int, preps
        )

    if isinstance(null, GLMNull):
        if null.history is None:
            raise ValueError(
                "GLMNull needs history, the time over which past spikes "
                "affect the intensity: pass GLMNull(history=...) with a "
                "value above the within-burst ISIs."
            )
        fits = tuple(
            fit_glm(
                times, start, stop, history=float(null.history),
                bin_size=null.bin_size, recent_spikes=null.recent_spikes,
                covariates=covariates, lag_dependent=bool(null.lag_dependent),
                n_basis=int(null.n_basis), ridge=float(null.ridge),
            )
            for times, covariates in (
                (t1, null.covariates_1), (t2, null.covariates_2)
            )
        )
        return NullPrep("glm", t1, t2, scale, start, stop, span, was_int, fits)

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


class SurrogateDraw(NamedTuple):
    """Surrogate spike trains for one chunk of draws.

    Which fields are populated depends on the null model: the renewal null
    (``poisson``) and the ``glm`` null return ragged rows as
    ``mat``/``counts`` pairs (only the first ``counts`` entries of a row
    are spikes inside the window);
    ``isi_shuffle`` and the jitter family return fixed-width matrices with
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
        if prep.method in ("interval_jitter", "adaptive_dither"):
            (lo1, hi1), (lo2, hi2) = prep.params
            mat1 = _bounded_chunk(rows, lo1, hi1, start, stop, rng)
            mat2 = _bounded_chunk(rows, lo2, hi2, start, stop, rng)
            return SurrogateDraw(mat1, None, mat2, None)
        if prep.method == "joint_isi":
            jp1, jp2 = prep.params
            mat1 = _joint_isi_chunk(rows, jp1, start, stop, rng)
            mat2 = _joint_isi_chunk(rows, jp2, start, stop, rng)
            return SurrogateDraw(mat1, None, mat2, None)
        if prep.method == "operational_dither":
            op1, op2 = prep.params
            mat1 = _operational_chunk(rows, op1, start, stop, rng)
            mat2 = _operational_chunk(rows, op2, start, stop, rng)
            return SurrogateDraw(mat1, None, mat2, None)
        if prep.method == "operational_joint_isi":
            oj1, oj2 = prep.params
            mat1 = _operational_joint_isi_chunk(rows, oj1, start, stop, rng)
            mat2 = _operational_joint_isi_chunk(rows, oj2, start, stop, rng)
            return SurrogateDraw(mat1, None, mat2, None)
        if prep.method == "pattern_jitter":
            pp1, pp2 = prep.params
            mat1 = _pattern_chunk(rows, pp1, start, stop, rng)
            mat2 = _pattern_chunk(rows, pp2, start, stop, rng)
            return SurrogateDraw(mat1, None, mat2, None)
        if prep.method == "glm":
            fit1, fit2 = prep.params
            mat1, counts1 = simulate_glm(fit1, rows, rng)
            mat2, counts2 = simulate_glm(fit2, rows, rng)
            return SurrogateDraw(mat1, counts1, mat2, counts2)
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
    if prep.method == "pattern_jitter":
        log_count = sum(p.log_count for p in prep.params)
        # beyond float precision the count is no longer exact, nor a limit
        return round(math.exp(log_count)) if log_count < 34 else np.inf
    # "poisson", "glm" and the jitter family have continuous degrees of freedom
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
