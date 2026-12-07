import math
import warnings
from typing import Literal, NamedTuple, Union

import numpy as np
from numba import njit, prange
from scipy import stats

from .synthetic_spike_train import _as_generator

__all__ = [
    "SttcSignificanceResult",
    "_gen_bootstrap_sttc",
    "_jitter_bootstrap_sttc",
    "_shift_bootstrap_sttc",
    "_shuffle_bootstrap_sttc",
    "_sttc_sig",
    "sttc_ele",
    "sttc_python",
    "sttc",
    "sttc_significance",
    "sttc_surrogate_dist",
    "surrogate_p_value",
    "surrogate_support",
]


def _sttc_sig(
    sttc_value: float,
    spk_times_1: np.ndarray,
    spk_times_2: np.ndarray,
    dt: float,
    start: float,
    end: float,
    reps: int = 1000,
    test_version: Literal["distribution", "shuffle", "shift", "jitter"] = "shuffle",
    rng: int | np.random.Generator | None = None,
    refractory_1: float | None = None,
    refractory_2: float | None = None,
    gen_type: Literal["poisson", "lognormal"] = "poisson",
    min_shift: float | None = None,
    jitter_window: float | None = None,
) -> tuple[float, np.ndarray]:
    """Significance of an STTC value against a surrogate null distribution.

    Args:
        sttc_value (float): Observed STTC value to test.
        spk_times_1 (np.ndarray): Spike times of train 1.
        spk_times_2 (np.ndarray): Spike times of train 2.
        dt (float): Coincidence window of the STTC, in the same unit as the
            spike times.
        start (float): Start of the analysis window.
        end (float): End of the analysis window.
        reps (int, optional): Number of surrogate pairs. Defaults to 1000.
        test_version (Literal["distribution", "shuffle", "shift", "jitter"], optional):
            Null model: fully regenerated poisson processes ("distribution"),
            IEI shuffling ("shuffle"), circular shifting ("shift") or spike
            jittering ("jitter"). Defaults to "shuffle".
        rng (int | np.random.Generator | None, optional): Seed or generator for
            the surrogates. Defaults to None.
        refractory_1 (float | None, optional): Refractory period of the
            "distribution" null for train 1. None auto-fits the minimum
            observed IEI. Defaults to None.
        refractory_2 (float | None, optional): Refractory period of the
            "distribution" null for train 2. None auto-fits the minimum
            observed IEI. Defaults to None.
        gen_type (Literal["poisson", "lognormal"], optional): IEI distribution
            of the "distribution" null. Defaults to "poisson".
        min_shift (float | None, optional): Smallest circular shift, defaults
            to dt. Defaults to None.
        jitter_window (float | None, optional): Width of the jitter window,
            defaults to 4 * dt. Defaults to None.

    Returns:
        tuple[float, np.ndarray]: Two-sided add-one corrected Monte-Carlo
        p-value and the surrogate STTC distribution.
    """
    method = {
        "distribution": "poisson",
        "shuffle": "isi_shuffle",
        "shift": "circular_shift",
        "jitter": "jitter",
    }[test_version]
    dist = sttc_surrogate_dist(
        spk_times_1,
        spk_times_2,
        dt=dt,
        start=start,
        stop=end,
        method=method,
        reps=reps,
        rng=rng,
        refractory_1=refractory_1,
        refractory_2=refractory_2,
        gen_type=gen_type,
        min_shift=min_shift,
        jitter_window=jitter_window,
    )
    return surrogate_p_value(sttc_value, dist), dist


def _iei_params_from_rate(
    rate: float,
    gen_type: Literal["poisson", "gamma", "inverse_gaussian", "lognormal"] = "poisson",
    shape: float | tuple[float, float] | None = None,
    refractory: float | None = None,
) -> tuple[str, float, float]:
    """IEI distribution parameters ``(kind, a, b)`` with a mean of ``1 / rate``.

    "shiftexp" draws ``a + Exp(b)`` intervals, "lognormal" draws
    ``LogNormal(a, b)`` intervals with ``a = -log(rate) - b**2 / 2``.

    Args:
        rate (float): Mean firing rate in spikes per time unit.
        gen_type (Literal["poisson", "gamma", "inverse_gaussian", "lognormal"], optional):
            IEI distribution; only "poisson" and "lognormal" are supported.
            Defaults to "poisson".
        shape (float | tuple[float, float] | None, optional): Refractory period
            / sigma (float) or direct ``(loc, scale)`` exponential parameters
            (tuple). Defaults to None.
        refractory (float | None, optional): Refractory period overriding a
            float ``shape``. Defaults to None.

    Returns:
        tuple[str, float, float]: ``(kind, a, b)`` distribution parameters.
    """
    if gen_type == "poisson":
        if refractory is not None and shape is not None:
            raise ValueError(
                "Provide only one of refractory or shape for gen_type='poisson'."
            )
        if isinstance(shape, tuple):
            if len(shape) != 2:
                raise ValueError(
                    "A shape tuple for gen_type='poisson' must be (loc, scale)."
                )
            loc, scale = float(shape[0]), float(shape[1])
            if loc < 0 or scale <= 0:
                raise ValueError("The IEI distribution needs loc >= 0 and scale > 0.")
            return "shiftexp", loc, scale
        if refractory is not None:
            loc = float(refractory)
        elif shape is not None:
            loc = float(shape)
        else:
            loc = 0.0
        if loc < 0:
            raise ValueError("The refractory period cannot be negative.")
        if loc >= 1.0 / rate:
            raise ValueError(
                f"The refractory period ({loc}) must be smaller than 1 / rate "
                f"({1.0 / rate}) to keep a positive exponential scale."
            )
        return "shiftexp", loc, 1.0 / rate - loc
    if gen_type == "lognormal":
        if refractory is not None:
            raise ValueError("Refractory is only supported for gen_type='poisson'.")
        if shape is None:
            raise ValueError("The lognormal distribution needs a sigma (shape).")
        sigma = float(shape[0]) if isinstance(shape, tuple) else float(shape)
        if sigma <= 0:
            raise ValueError("The lognormal sigma must be positive.")
        return "lognormal", -np.log(rate) - sigma**2 / 2, sigma
    raise ValueError("gen_type must be 'poisson' or 'lognormal'.")


def _gen_bootstrap_sttc(
    spk_rate_1: float,
    spk_rate_2: float,
    shape_1: float,
    shape_2: float,
    dt: float | int,
    start: float | int,
    end: float | int,
    gen_type: Literal["poisson", "gamma", "inverse_gaussian", "lognormal"] = "poisson",
    reps: int = 1000,
    sttc_version: Literal["ivs", "elephant", "python"] = "ivs",
    output_type: Literal["sec", "ms"] = "ms",
    refractory_1: float | None = None,
    refractory_2: float | None = None,
    rng: int | np.random.Generator | None = None,
) -> np.ndarray:
    """Backward-compatible fully regenerated poisson null for given rates.

    ``sttc_version`` and ``output_type`` are accepted for backward
    compatibility but ignored: the numba STTC is always used and the generated
    trains live in the unit of ``dt`` / ``start`` / ``end`` (the STTC is
    invariant to the common scale of all times).

    Args:
        spk_rate_1 (float): Spike rate of train 1, in spikes per time unit.
        spk_rate_2 (float): Spike rate of train 2, in spikes per time unit.
        shape_1 (float): Shape of the gen_type distribution for train 1. A
            float is the refractory period ("poisson") or sigma ("lognormal"),
            a ``(loc, scale)`` tuple is used as the exponential location and
            scale directly.
        shape_2 (float): Shape of the gen_type distribution for train 2.
        dt (float | int): Coincidence window of the STTC.
        start (float | int): Start of the analysis window.
        end (float | int): End of the analysis window.
        gen_type (Literal["poisson", "gamma", "inverse_gaussian", "lognormal"], optional):
            IEI distribution; only "poisson" and "lognormal" are supported.
            Defaults to "poisson".
        reps (int, optional): Number of surrogate pairs. Defaults to 1000.
        sttc_version (Literal["ivs", "elephant", "python"], optional): Ignored.
            Defaults to "ivs".
        output_type (Literal["sec", "ms"], optional): Ignored. Defaults to "ms".
        refractory_1 (float | None, optional): Refractory period overriding
            ``shape_1`` for train 1. Defaults to None.
        refractory_2 (float | None, optional): Refractory period overriding
            ``shape_2`` for train 2. Defaults to None.
        rng (int | np.random.Generator | None, optional): Seed or generator.
            Defaults to None.

    Returns:
        np.ndarray: Surrogate STTC values, one per rep.
    """
    params_1 = _iei_params_from_rate(spk_rate_1, gen_type, shape_1, refractory_1)
    params_2 = _iei_params_from_rate(spk_rate_2, gen_type, shape_2, refractory_2)
    return _renewal_surrogate_dist(
        spk_rate_1 * (end - start),
        spk_rate_2 * (end - start),
        params_1,
        params_2,
        dt,
        start,
        end,
        reps,
        rng,
    )


def _shuffle_bootstrap_sttc(
    iei_1: np.ndarray,
    iei_2: np.ndarray,
    dt: float,
    start: float,
    end: float,
    reps: int,
    sttc_version: Literal["ivs", "elephant", "python"] = "ivs",
    rng: int | np.random.Generator | None = None,
) -> np.ndarray:
    """Backward-compatible IEI-shuffling null from two IEI arrays.

    The IEIs are placed on the window as a train that starts exactly at
    ``start`` (i.e. ``[start, start + cumsum(iei)]``) and then shuffled with
    the shared ``sttc_surrogate_dist`` machinery. ``sttc_version`` is accepted
    for backward compatibility but ignored: the numba STTC is always used.
    Unlike earlier versions the shuffled train is anchored at the first spike
    instead of at time zero.

    Args:
        iei_1 (np.ndarray): Inter-event intervals of train 1.
        iei_2 (np.ndarray): Inter-event intervals of train 2.
        dt (float): Coincidence window of the STTC.
        start (float): Start of the analysis window.
        end (float): End of the analysis window.
        reps (int): Number of surrogate pairs.
        sttc_version (Literal["ivs", "elephant", "python"], optional): Ignored.
            Defaults to "ivs".
        rng (int | np.random.Generator | None, optional): Seed or generator.
            Defaults to None.

    Returns:
        np.ndarray: Surrogate STTC values, one per rep.
    """
    times_1 = start + np.concatenate(([0.0], np.cumsum(np.asarray(iei_1, np.float64))))
    times_2 = start + np.concatenate(([0.0], np.cumsum(np.asarray(iei_2, np.float64))))
    return sttc_surrogate_dist(
        times_1,
        times_2,
        dt=dt,
        start=start,
        stop=end,
        method="isi_shuffle",
        reps=reps,
        rng=rng,
    )


def _shift_bootstrap_sttc(
    spk_times_1: np.ndarray,
    spk_times_2: np.ndarray,
    dt: float,
    start: float,
    end: float,
    reps: int,
    min_shift: float | None = None,
    rng: int | np.random.Generator | None = None,
) -> np.ndarray:
    """Circular-shift null distribution of the STTC between two spike trains.

    Train 1 is kept fixed and train 2 is rotated by a random shift in
    ``[min_shift, (end - start) - min_shift]`` on the periodic window, which
    preserves both trains' spike counts and IEIs exactly. Defaults to
    ``min_shift=dt`` so that no surrogate pair is a near-copy of the observed
    pair. See ``sttc_surrogate_dist`` for details.

    Args:
        spk_times_1 (np.ndarray): Spike times of train 1 (kept fixed).
        spk_times_2 (np.ndarray): Spike times of train 2 (shifted).
        dt (float): Coincidence window of the STTC.
        start (float): Start of the analysis window.
        end (float): End of the analysis window.
        reps (int): Number of surrogate pairs.
        min_shift (float | None, optional): Smallest shift magnitude; None
            defaults to dt. Defaults to None.
        rng (int | np.random.Generator | None, optional): Seed or generator.
            Defaults to None.

    Returns:
        np.ndarray: Surrogate STTC values, one per rep.
    """
    return sttc_surrogate_dist(
        spk_times_1,
        spk_times_2,
        dt=dt,
        start=start,
        stop=end,
        method="circular_shift",
        reps=reps,
        rng=rng,
        min_shift=min_shift,
    )


def _jitter_bootstrap_sttc(
    spk_times_1: np.ndarray,
    spk_times_2: np.ndarray,
    dt: float,
    start: float,
    end: float,
    reps: int,
    jitter_window: float | None = None,
    rng: int | np.random.Generator | None = None,
) -> np.ndarray:
    """Jitter null distribution of the STTC between two spike trains.

    Both trains are jittered independently by a uniform displacement within
    ``jitter_window`` (default ``4 * dt``) with wrap-around on the window. See
    ``sttc_surrogate_dist`` for details.

    Args:
        spk_times_1 (np.ndarray): Spike times of train 1.
        spk_times_2 (np.ndarray): Spike times of train 2.
        dt (float): Coincidence window of the STTC.
        start (float): Start of the analysis window.
        end (float): End of the analysis window.
        reps (int): Number of surrogate pairs.
        jitter_window (float | None, optional): Width of the jitter window;
            None defaults to 4 * dt. Defaults to None.
        rng (int | np.random.Generator | None, optional): Seed or generator.
            Defaults to None.

    Returns:
        np.ndarray: Surrogate STTC values, one per rep.
    """
    return sttc_surrogate_dist(
        spk_times_1,
        spk_times_2,
        dt=dt,
        start=start,
        stop=end,
        method="jitter",
        reps=reps,
        rng=rng,
        jitter_window=jitter_window,
    )


@njit()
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


@njit()
def run_T(
    spk_train: np.ndarray,
    dt: Union[float, int],
    start: Union[float, int],
    stop: Union[float, int],
) -> float:
    i = 0
    time_A = 2 * spk_train.size * dt
    if spk_train.size == 1:
        if spk_train[0] - start < dt:
            time_A = time_A - start + spk_train[0] - dt
        elif (spk_train[0] + dt) > stop:
            time_A = time_A - spk_train[0] - dt + stop
    else:
        for i in range(0, spk_train.size - 1):
            diff = spk_train[i + 1] - spk_train[i]
            if diff < (2 * dt):
                time_A = time_A - 2 * dt + diff
        if (spk_train[0] - start) < dt:
            time_A = time_A - start + spk_train[0] - dt
        if (stop - spk_train[-1]) < dt:
            time_A = time_A - spk_train[-1] - dt + stop
    return time_A


@njit()
def sttc(
    spk_times_1: np.ndarray,
    spk_times_2: np.ndarray,
    dt: float | int,
    start: float | int,
    stop: float | int,
) -> tuple[float | int, int, int, int, int]:
    """This is a Numba accelerated version of spike timing tiling coefficient.
    It is faster than Elephants version by about 50 times. This adds up when
    there are 10000+ comparisons to make. This function can run using unsigned ints
    which is the most numerically precise.

    Args:
        spk_times_1 (np.ndarray): np.array of spike times
        spk_times_2 (np.ndarray): np.array of spike times
        dt (int, float): largest time difference at which two spikes can be considered
        to co-occur
        start (int, float): start of time to assess
        stop (int, float): stop of time to assess, usually the length of the recording

    Returns:
        float: spike time tiling coefficient
        int: number of spikes in spk_times_1 that occur within dt of spikes spk_times_2
        int: number of spikes in spk_times_1 that occur before spikes spk_times_2
        int: number of spikes in spk_times_2 that occur within dt of spikes spk_times_1
        int: number of spikes in spk_times_2 that occur before spikes spk_times_1
    """
    if spk_times_1.size == 0 or spk_times_2.size == 0:
        return 0.0, 0, 0, 0, 0
    else:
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
        if (pA * tB) == 1 and (pB * tA) == 1:
            index = 1.0
        elif (pA * tB) == 1:
            index = 0.5 + 0.5 * (pB - tA) / (1 - pB * tA)
        elif (pB * tA) == 1:
            index = 0.5 + 0.5 * (pA - tB) / (1 - pA * tB)
        else:
            index = 0.5 * (pA - tB) / (1 - tB * pA) + 0.5 * (pB - tA) / (1 - tA * pB)
        return index, pA_a, kA, pB_b, kB


def run_p(
    spiketrain_j: np.ndarray,
    spiketrain_i: np.ndarray,
    dt: Union[int, float],
) -> float:
    # Create a boolean array where each element represents whether a spike
    # in spiketrain_j lies within +- dt of any spike in spiketrain_i.
    tiled_spikes_j = np.isclose(
        spiketrain_j[:, np.newaxis],
        spiketrain_i,
        atol=dt,
        rtol=0,
    )
    # Determine which spikes in spiketrain_j satisfy the time window
    # condition.
    tiled_spike_indices = np.any(tiled_spikes_j, axis=1)
    # Extract the spike times in spiketrain_j that satisfy the condition.
    tiled_spikes_j = spiketrain_j[tiled_spike_indices]
    # Calculate the ratio of matching spikes in j to the total spikes in j.
    return len(tiled_spikes_j) / len(spiketrain_j)


def run_t(
    spiketrain: np.ndarray,
    dt: Union[int, float],
    t_start: Union[int, float],
    t_stop: Union[int, float],
) -> float:
    dt = dt
    sorted_spikes = spiketrain

    diff_spikes = np.diff(sorted_spikes)

    overlap_durations = diff_spikes[diff_spikes <= 2 * dt]
    covered_time_overlap = np.sum(overlap_durations)

    non_overlap_durations = diff_spikes[diff_spikes > 2 * dt]
    covered_time_non_overlap = len(non_overlap_durations) * 2 * dt

    if sorted_spikes[0] - t_start < dt:
        covered_time_overlap += sorted_spikes[0] - t_start
    else:
        covered_time_non_overlap += dt
    if t_stop - sorted_spikes[-1] < dt:
        covered_time_overlap += t_stop - sorted_spikes[-1]
    else:
        covered_time_non_overlap += dt

    total_time_covered = covered_time_overlap + covered_time_non_overlap
    total_time = t_stop - t_start

    return total_time_covered / total_time


def sttc_ele(spiketrain_i, spiketrain_j, dt, start, stop):
    if len(spiketrain_i) == 0 or len(spiketrain_j) == 0:
        index = np.nan
    else:
        if spiketrain_i.dtype != float:
            spiketrain_i = spiketrain_i.astype(float)
        if spiketrain_j.dtype != float:
            spiketrain_j = spiketrain_j.astype(float)
        TA = run_t(spiketrain_j, dt, start, stop)
        TB = run_t(spiketrain_i, dt, start, stop)
        PA = run_p(spiketrain_j, spiketrain_i, dt)
        PB = run_p(spiketrain_i, spiketrain_j, dt)

        # check if the P and T values are 1 to avoid division by zero
        # This only happens for TA = PB = 1 and/or TB = PA = 1,
        # which leads to 0/0 in the calculation of the index.
        # In those cases, every spike in the train with P = 1
        # is within dt of a spike in the other train,
        # so we set the respective (partial) index to 1.
        if PA * TB == 1 and PB * TA == 1:
            index = 1.0
        elif PA * TB == 1:
            index = 0.5 + 0.5 * (PB - TA) / (1 - PB * TA)
        elif PB * TA == 1:
            index = 0.5 + 0.5 * (PA - TB) / (1 - PA * TB)
        else:
            index = 0.5 * (PA - TB) / (1 - PA * TB) + 0.5 * (PB - TA) / (1 - PB * TA)
    return index


@njit()
def run_T_python(spiketrain, N, dt, start, stop):
    """
    Calculate the proportion of the total recording time 'tiled' by spikes.
    """
    time_A = 2 * N * dt  # maxium possible time

    if N == 1:  # for just one spike in train
        if spiketrain[0] - start < dt:
            time_A = time_A - dt + spiketrain[0] - start
        elif spiketrain[0] + dt > stop:
            time_A = time_A - dt - spiketrain[0] + stop

    else:  # if more than one spike in train
        """
        This part of code speeds up calculation with respect to the original version
        """
        diff = np.diff(spiketrain)
        idx = np.where(diff < (2 * dt))[0]
        Lidx = len(idx)
        time_A = time_A - 2 * Lidx * dt + diff[idx].sum()

        if (spiketrain[0] - start) < dt:
            time_A = time_A + spiketrain[0] - dt - start

        if (stop - spiketrain[N - 1]) < dt:
            time_A = time_A - spiketrain[-1] - dt + stop

    T = time_A / (stop - start)  # .item()
    return T


@njit()
def run_P_python(spiketrain_1, spiketrain_2, N1, N2, dt):
    """
    Check every spike in train 1 to see if there's a spike in train 2
    within dt
    """
    Nab = 0
    j = 0
    for i in range(N1):
        L = 0
        while j < N2:  # don't need to search all j each iteration
            if np.abs(spiketrain_1[i] - spiketrain_2[j]) <= dt:
                Nab = Nab + 1
                L += 1
                break
            elif spiketrain_2[j] > spiketrain_1[i]:
                break
            else:
                j = j + 1
    return Nab


def sttc_python(spiketrain_1, spiketrain_2, N1, N2, dt, start=0, stop=3e5):
    """ """
    TA = run_T_python(spiketrain_1, N1, dt, start=start, stop=stop)
    TB = run_T_python(spiketrain_2, N2, dt, start=start, stop=stop)
    PA = run_P_python(spiketrain_1, spiketrain_2, N1, N2, dt)
    PA = PA / float(N1)
    PB = run_P_python(spiketrain_2, spiketrain_1, N2, N1, dt)
    PB = PB / float(N2)
    index = 0.5 * (PA - TB) / (1 - PA * TB) + 0.5 * (PB - TA) / (1 - PB * TA)
    return index


# Maximum working-set size (bytes) of the temporary matrices built per chunk of
# surrogate STTC evaluations.
_TARGET_BYTES = 2**26


@njit(cache=True, parallel=True)
def _sttc_rows_kernel(mat1, mat2, dt, start, stop, out):
    """STTC for every row pair of two equally shaped (reps, n) matrices."""
    for r in prange(mat1.shape[0]):
        index, _, _, _, _ = sttc(mat1[r], mat2[r], dt, start, stop)
        out[r] = index


@njit(cache=True, parallel=True)
def _sttc_shift_kernel(spk_times_1, mat2, dt, start, stop, out):
    """STTC between a fixed 1d train and every row of a (reps, n) matrix."""
    for r in prange(mat2.shape[0]):
        index, _, _, _, _ = sttc(spk_times_1, mat2[r], dt, start, stop)
        out[r] = index


@njit(cache=True, parallel=True)
def _sttc_ragged_kernel(mat1, counts1, mat2, counts2, dt, start, stop, out):
    """STTC between the variable-length rows of two (reps, n) cumsum matrices."""
    for r in prange(mat1.shape[0]):
        index, _, _, _, _ = sttc(
            mat1[r, : counts1[r]], mat2[r, : counts2[r]], dt, start, stop
        )
        out[r] = index


def _renewal_chunk(rows, n_est, params, start, stop, rng):
    """Draw one chunk of renewal-process trains cumulatively summed from start.

    Args:
        rows (int): Number of surrogate trains to draw.
        n_est (int): Column budget of the draw matrix. Generously above the
            expected spike count; rows that never reach ``stop`` are redrawn
            with a larger budget.
        params (tuple[str, float, float]): ``(kind, a, b)`` IEI parameters from
            ``_iei_params_from_rate``. "shiftexp" draws ``a + Exp(b)``
            intervals, "lognormal" draws ``LogNormal(a, b)``.
        start (float): Start of the analysis window.
        stop (float): End of the analysis window.
        rng (np.random.Generator): Generator for the draws.

    Returns:
        tuple[np.ndarray, np.ndarray]: The ``(rows, n_est)`` matrix of cumsum
        spike times and the number of spikes inside ``[start, stop)`` per row.
    """
    kind, a, b = params
    for _ in range(60):
        if kind == "shiftexp":
            mat = np.cumsum(rng.exponential(b, (rows, n_est)), axis=1)
            if a > 0.0:
                mat += a * np.arange(1, n_est + 1)
        else:
            mat = np.cumsum(rng.lognormal(a, b, (rows, n_est)), axis=1)
        mat += start
        counts = (mat < stop).sum(axis=1)
        if counts.min() == 0:
            raise ValueError(
                "Some surrogate trains contain no spikes; the firing rate is "
                "too low for the analysis window."
            )
        if counts.max() < n_est:
            return mat, counts
        n_est = 2 * n_est + 10
    raise RuntimeError("Could not fit surrogate trains into the analysis window.")


def _renewal_surrogate_dist(
    n_1: float,
    n_2: float,
    params_1: tuple[str, float, float],
    params_2: tuple[str, float, float],
    dt: float,
    start: float,
    stop: float,
    reps: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Null STTC distribution of independent renewal processes.

    Generates ``reps`` independent pairs of renewal trains with expected spike
    counts ``n_1`` / ``n_2`` inside ``[start, stop)`` and evaluates the numba
    STTC on each pair, in parallel over reps.

    Args:
        n_1 (float): Expected spike count of train 1 in the window.
        n_2 (float): Expected spike count of train 2 in the window.
        params_1 (tuple[str, float, float]): IEI parameters of train 1.
        params_2 (tuple[str, float, float]): IEI parameters of train 2.
        dt (float): Coincidence window of the STTC.
        start (float): Start of the analysis window.
        stop (float): End of the analysis window.
        reps (int): Number of surrogate pairs.
        rng (np.random.Generator): Generator for the draws.

    Returns:
        np.ndarray: Surrogate STTC values, one per rep.
    """
    rng = _as_generator(rng)
    n_est_1 = int(np.ceil(n_1 + 4 * np.sqrt(max(n_1, 1.0))) + 10)
    n_est_2 = int(np.ceil(n_2 + 4 * np.sqrt(max(n_2, 1.0))) + 10)
    row_bytes = 24 * (n_est_1 + n_est_2) + 256
    chunk = int(min(reps, max(1, _TARGET_BYTES // row_bytes)))
    dist = np.empty(reps, dtype=np.float64)
    pos = 0
    while pos < reps:
        rows = min(chunk, reps - pos)
        mat1, counts1 = _renewal_chunk(rows, n_est_1, params_1, start, stop, rng)
        mat2, counts2 = _renewal_chunk(rows, n_est_2, params_2, start, stop, rng)
        _sttc_ragged_kernel(
            mat1, counts1, mat2, counts2, dt, start, stop, dist[pos : pos + rows]
        )
        pos += rows
    return dist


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


class _Prep(NamedTuple):
    """Validated inputs and per-method constants for surrogate generation."""

    method: str
    t1: np.ndarray
    t2: np.ndarray
    dt: float
    start: float
    stop: float
    span: float
    was_int_2: bool
    params: tuple


def _prepare_surrogates(
    spk_times_1: np.ndarray,
    spk_times_2: np.ndarray,
    dt: float | int,
    start: float | int,
    stop: float | int,
    method: str,
    refractory_1: float | None = None,
    refractory_2: float | None = None,
    gen_type: Literal["poisson", "lognormal"] = "poisson",
    min_shift: float | None = None,
    jitter_window: float | None = None,
) -> _Prep:
    """Validate surrogate arguments and precompute the per-method constants.

    Shared by ``sttc_surrogate_dist`` and ``sttc_significance`` so both entry
    points raise identical errors for invalid input.
    """
    if dt <= 0:
        raise ValueError("dt must be positive.")
    if stop <= start:
        raise ValueError("stop must be larger than start.")
    was_int_2 = np.asarray(spk_times_2).dtype.kind in "iu"
    t1 = np.sort(np.asarray(spk_times_1, dtype=np.float64).ravel())
    t2 = np.sort(np.asarray(spk_times_2, dtype=np.float64).ravel())
    if t1.size == 0 or t2.size == 0:
        raise ValueError("Both spike trains must contain at least one spike.")
    if t1[0] < start or t1[-1] > stop or t2[0] < start or t2[-1] > stop:
        raise ValueError("Spike times must lie within [start, stop].")
    dt = float(dt)
    start = float(start)
    stop = float(stop)
    span = stop - start

    if method == "poisson":
        params = []
        for times, refractory in ((t1, refractory_1), (t2, refractory_2)):
            rate = times.size / span
            if gen_type == "poisson":
                if refractory is None:
                    if times.size < 2:
                        raise ValueError(
                            "Auto-fitting the refractory period needs at least "
                            "two spikes per train; pass refractory explicitly."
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
                params.append(("shiftexp", loc, 1.0 / rate - loc))
            elif gen_type == "lognormal":
                if refractory is not None:
                    raise ValueError(
                        "Refractory is only supported for gen_type='poisson'."
                    )
                if times.size < 3:
                    raise ValueError(
                        "Lognormal rate matching needs at least three spikes "
                        "per train."
                    )
                sigma = float(np.std(np.log(np.diff(times))))
                params.append(("lognormal", -np.log(rate) - sigma**2 / 2, sigma))
            else:
                raise ValueError("gen_type must be 'poisson' or 'lognormal'.")
        n_est_1 = int(np.ceil(t1.size + 4 * np.sqrt(max(t1.size, 1.0))) + 10)
        n_est_2 = int(np.ceil(t2.size + 4 * np.sqrt(max(t2.size, 1.0))) + 10)
        return _Prep(
            method, t1, t2, dt, start, stop, span, was_int_2,
            (params[0], params[1], n_est_1, n_est_2),
        )

    if method == "isi_shuffle":
        if t1.size < 2 or t2.size < 2:
            raise ValueError("ISI shuffling needs at least two spikes per train.")
        return _Prep(
            method, t1, t2, dt, start, stop, span, was_int_2,
            (np.diff(t1), np.diff(t2)),
        )

    if method == "circular_shift":
        if min_shift is None:
            min_shift = dt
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
        if was_int_2 and lo_i > hi_i:
            raise ValueError(
                "The min_shift range contains no integer shift for "
                "integer spike times."
            )
        return _Prep(
            method, t1, t2, dt, start, stop, span, was_int_2,
            (lo, hi, lo_i, hi_i),
        )

    if method == "jitter":
        window = 4.0 * dt if jitter_window is None else float(jitter_window)
        if window < 0:
            raise ValueError("The jitter window cannot be negative.")
        return _Prep(method, t1, t2, dt, start, stop, span, was_int_2, (window,))

    raise ValueError(
        f"Unknown method '{method}'. Use 'poisson', 'isi_shuffle', "
        "'circular_shift' or 'jitter'."
    )


def _multiset_permutations(values: np.ndarray) -> int:
    """Number of distinct permutations of a sequence (multinomial count)."""
    _, counts = np.unique(values, return_counts=True)
    total = math.factorial(int(values.size))
    for count in counts:
        total //= math.factorial(int(count))
    return total


def _support_from_prep(prep: _Prep) -> int | float:
    """Distinct surrogate realizations available under the prepared null."""
    if prep.method == "circular_shift":
        if not prep.was_int_2:
            return np.inf
        _, _, lo_i, hi_i = prep.params
        return max(hi_i - lo_i + 1, 0)
    if prep.method == "isi_shuffle":
        return _multiset_permutations(np.diff(prep.t1)) * _multiset_permutations(
            np.diff(prep.t2)
        )
    # "poisson" and "jitter" have continuous degrees of freedom
    return np.inf


def surrogate_support(
    spk_times_1: np.ndarray,
    spk_times_2: np.ndarray,
    dt: float | int,
    start: float | int,
    stop: float | int,
    method: Literal["poisson", "isi_shuffle", "circular_shift", "jitter"] = "circular_shift",
    min_shift: float | None = None,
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
        method (Literal["poisson", "isi_shuffle", "circular_shift", "jitter"], optional):
            Null model. "poisson" and "jitter" draw continuous ensembles
            (unbounded support); "isi_shuffle" support is the product of the
            multiset permutation counts of both trains' IEIs; "circular_shift"
            support is the number of admissible integer shifts for integer
            spike times and unbounded for float spike times.
            Defaults to "circular_shift".
        min_shift (float | None, optional): Smallest circular shift; None
            defaults to dt. Defaults to None.

    Returns:
        int | float: Exact number of distinct surrogates (a Python int, which
        can be astronomically large for "isi_shuffle"), or ``np.inf`` when the
        null has continuous degrees of freedom.
    """
    prep = _prepare_surrogates(
        spk_times_1, spk_times_2, dt, start, stop, method, min_shift=min_shift
    )
    return _support_from_prep(prep)


def _warn_limited_support(
    support: int | float, method: str, label: str, value: int
) -> None:
    """Warn that the requested number of draws exceeds the null's support."""
    warnings.warn(
        f"The '{method}' null only supports {support} distinct surrogates for "
        f"these spike trains; {label}={value} exceeds it, so surrogates will "
        f"repeat realizations and exact p-values cannot go below "
        f"2 / ({support} + 1). Consider fewer draws, a different null, or "
        "exhaustive enumeration (see surrogate_support).",
        UserWarning,
        stacklevel=2,
    )


def _row_bytes(prep: _Prep) -> int:
    """Approximate working-set bytes per surrogate row (for chunk sizing)."""
    if prep.method == "poisson":
        _, _, n_est_1, n_est_2 = prep.params
        return 24 * (n_est_1 + n_est_2) + 256
    if prep.method == "circular_shift":
        return 24 * prep.t2.size + 256
    return 24 * (prep.t1.size + prep.t2.size) + 256


class _SurrogateStream:
    """Draw surrogate STTC values from a prepared null in adjustable chunks.

    The chunk sizes are chosen by the caller, so ``sttc_surrogate_dist``
    (fixed ``reps``) and ``sttc_significance`` (sequential, early-stopping)
    share the exact same per-method generation code and random consumption
    pattern.
    """

    def __init__(self, prep: _Prep, rng: np.random.Generator):
        self._prep = prep
        self._rng = rng

    def draw(self, rows: int) -> np.ndarray:
        """Evaluate the STTC of exactly ``rows`` newly drawn surrogate pairs."""
        rows = int(rows)
        if rows < 1:
            raise ValueError("rows must be at least 1.")
        prep = self._prep
        rng = self._rng
        dt, start, stop, span = prep.dt, prep.start, prep.stop, prep.span
        out = np.empty(rows, dtype=np.float64)
        if prep.method == "poisson":
            params_1, params_2, n_est_1, n_est_2 = prep.params
            mat1, counts1 = _renewal_chunk(rows, n_est_1, params_1, start, stop, rng)
            mat2, counts2 = _renewal_chunk(rows, n_est_2, params_2, start, stop, rng)
            _sttc_ragged_kernel(mat1, counts1, mat2, counts2, dt, start, stop, out)
        elif prep.method == "isi_shuffle":
            iei1, iei2 = prep.params
            mat1 = _shuffle_chunk(rows, iei1, prep.t1[0], rng)
            mat2 = _shuffle_chunk(rows, iei2, prep.t2[0], rng)
            _sttc_rows_kernel(mat1, mat2, dt, start, stop, out)
        elif prep.method == "circular_shift":
            lo, hi, lo_i, hi_i = prep.params
            if prep.was_int_2:
                shifts = rng.integers(lo_i, hi_i + 1, size=rows).astype(np.float64)
            else:
                shifts = rng.uniform(lo, hi, size=rows)
            mat2 = start + np.mod(prep.t2 - start + shifts[:, None], span)
            mat2.sort(axis=1)
            _sttc_shift_kernel(prep.t1, mat2, dt, start, stop, out)
        elif prep.method == "jitter":
            (window,) = prep.params
            mat1 = _jitter_chunk(rows, prep.t1, start, span, window, rng)
            mat2 = _jitter_chunk(rows, prep.t2, start, span, window, rng)
            _sttc_rows_kernel(mat1, mat2, dt, start, stop, out)
        else:  # pragma: no cover - _prepare_surrogates already rejects these
            raise ValueError(f"Unknown method '{prep.method}'.")
        return out


def sttc_surrogate_dist(
    spk_times_1: np.ndarray,
    spk_times_2: np.ndarray,
    dt: float | int,
    start: float | int,
    stop: float | int,
    method: Literal["poisson", "isi_shuffle", "circular_shift", "jitter"] = "poisson",
    reps: int = 1000,
    rng: int | np.random.Generator | None = None,
    refractory_1: float | None = None,
    refractory_2: float | None = None,
    gen_type: Literal["poisson", "lognormal"] = "poisson",
    min_shift: float | None = None,
    jitter_window: float | None = None,
) -> np.ndarray:
    """Null distribution of the STTC between two spike trains.

    All times (spike times, ``dt``, ``start``, ``stop`` and the optional
    windows) must be given in one consistent unit - samples, seconds or
    milliseconds, anything works as long as it is the same for every argument.
    Surrogates are generated in vectorized chunks and evaluated with the numba
    STTC in parallel over reps. Both trains must contain spikes, lie inside
    ``[start, stop]`` and have a rate high enough that surrogate trains are
    non-empty. The four null models are:

    - "poisson": both trains are regenerated as independent (optionally
      dead-time shifted) renewal processes with the observed rates. With
      ``gen_type="poisson"`` the IEIs are exponential with mean ``1 / rate``;
      a refractory of None auto-fits the dead time as the minimum observed IEI
      (the exact location MLE of the shifted exponential), an explicit value
      keeps the mean IEI at ``1 / rate``. With ``gen_type="lognormal"`` the
      IEIs are lognormal with the observed ``sigma = std(log(IEI))`` and mean
      ``1 / rate`` (no refractory).
    - "isi_shuffle": both trains keep their observed IEIs, permuted
      independently and anchored at the observed first spike. Destroys
      synchrony but not the IEI distribution; does not preserve rate
      co-modulation.
    - "circular_shift": train 1 is kept fixed, train 2 is rotated by a random
      shift in ``[min_shift, (stop - start) - min_shift]`` (``min_shift``
      defaults to dt). Preserves counts and IEIs exactly, the most conservative
      option. Integer spike times receive integer shifts, so about
      ``span - 2 * min_shift + 1`` distinct surrogates exist on the sample
      grid; float spike times admit a continuum of shifts. (Rotating the IEI
      sequence instead of the time axis would be capped at ``n`` distinct
      surrogates for a train with ``n`` spikes.) See ``surrogate_support``.
    - "jitter": both trains are displaced independently by uniform draws within
      ``jitter_window`` (default ``4 * dt``) with wrap-around on the window.
      Use a window of at least a few times ``dt``.

    Args:
        spk_times_1 (np.ndarray): Spike times of train 1 within ``[start, stop]``.
        spk_times_2 (np.ndarray): Spike times of train 2 within ``[start, stop]``.
        dt (float | int): Coincidence window of the STTC.
        start (float | int): Start of the analysis window.
        stop (float | int): End of the analysis window.
        method (Literal["poisson", "isi_shuffle", "circular_shift", "jitter"], optional):
            Null model used to build the surrogates. Defaults to "poisson".
        reps (int, optional): Number of surrogate pairs. Defaults to 1000.
        rng (int | np.random.Generator | None, optional): Seed or generator for
            the surrogates. Defaults to None.
        refractory_1 (float | None, optional): Refractory period of the
            "poisson" method for train 1; None auto-fits the minimum IEI.
            Defaults to None.
        refractory_2 (float | None, optional): Refractory period of the
            "poisson" method for train 2; None auto-fits the minimum IEI.
            Defaults to None.
        gen_type (Literal["poisson", "lognormal"], optional): IEI distribution
            of the "poisson" method. Defaults to "poisson".
        min_shift (float | None, optional): Smallest circular shift; None
            defaults to dt. Defaults to None.
        jitter_window (float | None, optional): Width of the jitter window;
            None defaults to 4 * dt. Defaults to None.

    Returns:
        np.ndarray: ``reps`` surrogate STTC values.
    """
    if reps < 1:
        raise ValueError("reps must be at least 1.")
    prep = _prepare_surrogates(
        spk_times_1,
        spk_times_2,
        dt,
        start,
        stop,
        method,
        refractory_1=refractory_1,
        refractory_2=refractory_2,
        gen_type=gen_type,
        min_shift=min_shift,
        jitter_window=jitter_window,
    )
    rng = _as_generator(rng)
    support = _support_from_prep(prep)
    if reps > support:
        _warn_limited_support(support, prep.method, "reps", reps)
    chunk = int(min(reps, max(1, _TARGET_BYTES // _row_bytes(prep))))
    stream = _SurrogateStream(prep, rng)
    dist = np.empty(reps, dtype=np.float64)
    pos = 0
    while pos < reps:
        rows = min(chunk, reps - pos)
        dist[pos : pos + rows] = stream.draw(rows)
        pos += rows
    return dist


class SttcSignificanceResult(NamedTuple):
    """Result of ``sttc_significance``.

    Attributes:
        p_value (float): Conventional two-sided add-one Monte-Carlo p-value
            (Phipson & Smyth 2010) computed from the drawn surrogates.
        ci_low (float): Lower end of the confidence interval for the
            exceedance probability of the smaller tail (the quantity the
            decision is based on).
        ci_high (float): Upper end of that interval.
        decision (Literal["reject", "fail_to_reject", "inconclusive"]):
            "reject" = significant at ``alpha``; "fail_to_reject" = both tails
            certified above ``alpha / 2``; "inconclusive" = truncated at
            ``max_reps`` without a certified decision.
        reps (int): Number of surrogate pairs that were drawn.
        tail (Literal["right", "left", "none"]): Which tail drove a "reject"
            decision ("right" = surrogates at least as large as the
            observation, "left" = at most as large; "none" otherwise).
        surrogates (np.ndarray): The drawn surrogate STTC values
            (length ``reps``).
    """

    p_value: float
    ci_low: float
    ci_high: float
    decision: Literal["reject", "fail_to_reject", "inconclusive"]
    reps: int
    tail: Literal["right", "left", "none"]
    surrogates: np.ndarray


class _CSMTail:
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


def _csm_interval(n: int, s: int, eps: float) -> tuple[float, float]:
    """Endpoints of the CSM confidence interval ``{p : (n + 1) b(n, p, s) > eps}``.

    Robbins' (1970) confidence sequence for the true exceedance probability
    ``p`` given ``s`` exceedances in ``n`` draws; each member ``I_n`` of the
    sequence covers ``p`` with probability at least ``1 - eps``.
    """
    n = int(n)
    s = int(s)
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


def sttc_significance(
    spk_times_1: np.ndarray,
    spk_times_2: np.ndarray,
    dt: float | int,
    start: float | int,
    stop: float | int,
    method: Literal["poisson", "isi_shuffle", "circular_shift", "jitter"] = "circular_shift",
    alpha: float = 0.05,
    risk_eps: float = 0.05,
    max_reps: int = 10_000,
    min_reps: int = 100,
    rng: int | np.random.Generator | None = None,
    refractory_1: float | None = None,
    refractory_2: float | None = None,
    gen_type: Literal["poisson", "lognormal"] = "poisson",
    min_shift: float | None = None,
    jitter_window: float | None = None,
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
        method (Literal["poisson", "isi_shuffle", "circular_shift", "jitter"], optional):
            Null model for the surrogates; see ``sttc_surrogate_dist``.
            "circular_shift" is the default because it preserves spike counts
            and rate co-modulation. Defaults to "circular_shift".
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
        refractory_1 (float | None, optional): Refractory period of the
            "poisson" null for train 1; None auto-fits the minimum IEI.
            Defaults to None.
        refractory_2 (float | None, optional): Refractory period of the
            "poisson" null for train 2; None auto-fits the minimum IEI.
            Defaults to None.
        gen_type (Literal["poisson", "lognormal"], optional): IEI distribution
            of the "poisson" null. Defaults to "poisson".
        min_shift (float | None, optional): Smallest circular shift; None
            defaults to dt. Defaults to None.
        jitter_window (float | None, optional): Width of the jitter window;
            None defaults to 4 * dt. Defaults to None.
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
    prep = _prepare_surrogates(
        spk_times_1,
        spk_times_2,
        dt,
        start,
        stop,
        method,
        refractory_1=refractory_1,
        refractory_2=refractory_2,
        gen_type=gen_type,
        min_shift=min_shift,
        jitter_window=jitter_window,
    )
    observed = float(sttc(prep.t1, prep.t2, prep.dt, prep.start, prep.stop)[0])
    support = _support_from_prep(prep)
    if max_reps > support:
        _warn_limited_support(support, method, "max_reps", max_reps)

    alpha_tail = alpha / 2.0
    eps_tail = risk_eps / 2.0
    rng = _as_generator(rng)
    stream = _SurrogateStream(prep, rng)
    tail_right = _CSMTail(alpha_tail, eps_tail, min_reps)
    tail_left = _CSMTail(alpha_tail, eps_tail, min_reps)
    chunks: list[np.ndarray] = []
    n_drawn = 0
    decision = "inconclusive"
    tail = "none"
    while n_drawn < max_reps:
        chunk = stream.draw(min(chunk_reps, max_reps - n_drawn))
        chunks.append(chunk)
        n_drawn += chunk.size
        d_right = tail_right.update(chunk >= observed)
        d_left = tail_left.update(chunk <= observed)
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
        if d_right == "not_reject" and d_left == "not_reject":
            decision = "fail_to_reject"
            break

    surrogates = (
        np.concatenate(chunks) if chunks else np.empty(0, dtype=np.float64)
    )
    p_value = surrogate_p_value(observed, surrogates)
    s_min = min(
        int((surrogates >= observed).sum()), int((surrogates <= observed).sum())
    )
    ci_low, ci_high = _csm_interval(n_drawn, s_min, eps_tail)
    return SttcSignificanceResult(
        float(p_value),
        float(ci_low),
        float(ci_high),
        decision,
        int(n_drawn),
        tail,
        surrogates,
    )


def surrogate_p_value(observed: float, dist: np.ndarray) -> float:
    """Two-sided Monte-Carlo p-value of ``observed`` against a null distribution.

    Uses the add-one correction (Phipson & Smyth 2010): each tail is estimated
    as ``(1 + count) / (reps + 1)``, so the p-value is never zero and the
    smallest attainable value is ``2 / (reps + 1)``.

    Args:
        observed (float): Observed statistic value.
        dist (np.ndarray): Null distribution of the statistic from surrogates.

    Returns:
        float: Two-sided p-value in ``(0, 1]``.
    """
    dist = np.asarray(dist, dtype=np.float64).ravel()
    if not np.isfinite(observed):
        raise ValueError("observed must be finite.")
    if dist.size == 0:
        raise ValueError("dist must contain at least one surrogate value.")
    right = (np.count_nonzero(dist >= observed) + 1) / (dist.size + 1)
    left = (np.count_nonzero(dist <= observed) + 1) / (dist.size + 1)
    return float(min(1.0, 2.0 * min(left, right)))
