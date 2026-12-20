"""Operational-time dithering (Louis, Gerstein, Grün & Diesmann 2010).

Operational time is the integrated firing rate ``u = Lambda(t)`` (Cox &
Isham 1980): the map under which an inhomogeneous train has unit rate.
Each spike is dithered uniformly in operational time and mapped back, so
in real time it moves with a density that follows the rate profile: far
where the rate is low, little where it is high. A uniform dither of a
unit-rate process keeps its rate, so the surrogates keep the rate profile
that defines the map, which uniform jitter smooths away (rate transients
shorter than the jitter window then look like synchrony between trains
that share them).

The paper estimates the rate from a PSTH over many trials, so one spike
barely shapes its own map. Here the caller supplies the rate profile per
train (``rate_1`` / ``rate_2``: a trial-averaged PSTH, a stimulus model, a
fitted intensity). Without one the rate is estimated from the train
itself with a Gaussian kernel, and then each spike's own kernel bump
dominates the rate around it: the spike can only move within a fraction
of its own bump, so the null is conservative (roughly a jitter of the
kernel scale) - see ``OperationalDitherNull`` and
``roadmap/structure-aware-surrogates.md`` (Phase 3) for the measurements,
including why a leave-one-out rate does not help.
"""

import math
from typing import NamedTuple

import numpy as np
from scipy.ndimage import gaussian_filter1d

__all__ = ["OperationalDitherNull"]

#: Upper bound on the grid points of a self-estimated operational-time map.
_MAX_GRID = 2**22
#: Fraction of the mean rate mixed into every rate profile, so that the
#: operational-time map is strictly increasing (invertible) where the rate
#: is zero.
_BASELINE = 1e-3


class OperationalDitherNull(NamedTuple):
    """Operational-time dither null (Louis, Gerstein, Grün & Diesmann 2010).

    Both trains are redrawn independently. Each train is mapped to
    operational time ``u = Lambda(t)`` (its integrated rate profile,
    scaled so that the window holds as many operational units as the
    train has spikes), every spike is displaced uniformly within
    ``+/- dither * n / (stop - start)`` operational units (reflected at
    the window edges) and mapped back. A homogeneous rate therefore gives
    uniform ``+/- dither`` jitter; elsewhere the real-time reach scales
    with ``mean rate / local rate``.

    Preserved: spike count exactly and the rate profile that defines the
    map, including transients shorter than ``dither`` that uniform jitter
    would smear. Destroyed: timing within the reach of the dither,
    including synchrony with other trains beyond what the shared rate
    profile explains. Spike order is not kept (surrogates are sorted).

    The rate profile should come from outside the spike being dithered
    (``rate_1`` / ``rate_2``; the paper uses a PSTH over trials). Without
    it the rate is estimated from the train itself (Gaussian kernel of SD
    ``bandwidth``), which conditions the null on the train's own fine
    structure: bursts are kept as they are, but every spike is pinned to
    its own kernel bump, so the displacements are much smaller than
    ``dither`` (on a 5 Hz Poisson train their SD is about ``0.12 *
    dither`` at the default bandwidth, uniform ``+/- dither`` jitter gives
    ``0.58 * dither``). The self-estimated null is conservative and only
    tests synchrony finer than about the bandwidth.

    Attributes:
        dither (float | None): Real-time dither reach at the train's mean
            rate; ``None`` falls back to the caller's jitter default (for
            the STTC ``4 * dt``). Defaults to None.
        rate_1, rate_2 (tuple[np.ndarray, np.ndarray] | None): Rate
            profile of train 1 / train 2 as ``(times, rates)``: strictly
            increasing sample times covering ``[start, stop]`` and
            non-negative rates, linearly interpolated. Only the shape
            matters (the profile is rescaled to the spike count), so any
            rate unit works. ``None`` estimates the rate from the train.
            Defaults to None.
        bandwidth (float | None): Kernel SD of the self-estimated rate,
            used only where the matching ``rate_*`` is ``None``; ``None``
            uses ``dither``. Wider kernels move spikes further but stop
            resolving bursts (at ``2.5 * dither`` the STTC burst flagship
            is already flagged). Defaults to None.
    """

    dither: float | None = None
    rate_1: tuple[np.ndarray, np.ndarray] | None = None
    rate_2: tuple[np.ndarray, np.ndarray] | None = None
    bandwidth: float | None = None


class OperationalPrep(NamedTuple):
    """Per-train constants of the operational-time dither.

    Attributes:
        times (np.ndarray): Sorted spike times of the observed train.
        t_grid, u_grid (np.ndarray): The operational-time map
            ``u_grid = Lambda(t_grid)``, both strictly increasing,
            from ``(start, 0)`` to ``(stop, n_spikes)``.
        u_obs (np.ndarray): Operational times of the observed spikes.
        width (float): Dither half-width in operational units.
    """

    times: np.ndarray
    t_grid: np.ndarray
    u_grid: np.ndarray
    u_obs: np.ndarray
    width: float


def _self_estimated_map(times, start, stop, bandwidth):
    """Grid and unnormalized cumulative rate of a Gaussian-kernel estimate.

    The kernel is reflected at the window edges, so no spike mass leaks
    out of the window.
    """
    span = stop - start
    n_bins = max(int(math.ceil(span / max(bandwidth / 4.0, span / _MAX_GRID))), 1)
    step = span / n_bins
    counts = np.histogram(times, bins=n_bins, range=(start, stop))[0]
    mass = gaussian_filter1d(
        counts.astype(np.float64), bandwidth / step, mode="reflect"
    )
    t_grid = start + step * np.arange(n_bins + 1)
    t_grid[-1] = stop
    return t_grid, np.concatenate([[0.0], np.cumsum(mass)])


def _external_map(rate, start, stop):
    """Grid and unnormalized cumulative rate of a caller-supplied profile."""
    try:
        r_t, r_v = (np.asarray(a, dtype=np.float64) for a in rate)
    except (TypeError, ValueError) as err:
        raise ValueError(
            "A rate profile must be a pair of arrays (times, rates)."
        ) from err
    if r_t.ndim != 1 or r_t.shape != r_v.shape or r_t.size < 2:
        raise ValueError(
            "A rate profile needs 1-D times and rates of equal length >= 2."
        )
    if not (np.all(np.isfinite(r_t)) and np.all(np.isfinite(r_v))):
        raise ValueError("A rate profile must be finite.")
    if np.any(np.diff(r_t) <= 0):
        raise ValueError("The rate-profile times must be strictly increasing.")
    if np.any(r_v < 0):
        raise ValueError("The rate profile cannot be negative.")
    if r_t[0] > start or r_t[-1] < stop:
        raise ValueError("The rate profile must cover [start, stop].")
    inner = r_t[(r_t > start) & (r_t < stop)]
    t_grid = np.concatenate([[start], inner, [stop]])
    lam = np.interp(t_grid, r_t, r_v)
    mass = 0.5 * (lam[1:] + lam[:-1]) * np.diff(t_grid)
    if not mass.sum() > 0:
        raise ValueError("The rate profile is zero over [start, stop].")
    return t_grid, np.concatenate([[0.0], np.cumsum(mass)])


def operational_prep(
    times: np.ndarray,
    start: float,
    stop: float,
    dither: float,
    rate: tuple[np.ndarray, np.ndarray] | None,
    bandwidth: float,
) -> OperationalPrep:
    """Build the operational-time map and constants of one train.

    Args:
        times (np.ndarray): Sorted spike times within ``[start, stop]``.
        start (float): Start of the analysis window.
        stop (float): End of the analysis window.
        dither (float): Real-time dither reach at the mean rate (>= 0).
        rate (tuple[np.ndarray, np.ndarray] | None): Caller-supplied rate
            profile ``(times, rates)``, or ``None`` to estimate it.
        bandwidth (float): Kernel SD of the self-estimated rate.

    Returns:
        OperationalPrep: Constants consumed by ``_operational_chunk``.
    """
    span = stop - start
    n = times.size
    if rate is None:
        t_grid, cum = _self_estimated_map(times, start, stop, bandwidth)
    else:
        t_grid, cum = _external_map(rate, start, stop)
    # rescale to n operational units and mix in the baseline so the map is
    # strictly increasing
    u_grid = n * (
        (1.0 - _BASELINE) * cum / cum[-1] + _BASELINE * (t_grid - start) / span
    )
    u_obs = np.interp(times, t_grid, u_grid)
    return OperationalPrep(times, t_grid, u_grid, u_obs, dither * n / span)


def _operational_chunk(rows, prep, start, stop, rng):
    """Build one chunk of operational-time dithered trains.

    Args:
        rows (int): Number of surrogate trains to build.
        prep (OperationalPrep): Constants of the train.
        start, stop (float): Analysis window.
        rng (np.random.Generator): Generator for the draws (one uniform
            per spike and row).

    Returns:
        np.ndarray: ``(rows, n_spikes)`` matrix of sorted surrogate trains.
    """
    u_max = prep.u_grid[-1]
    u = prep.u_obs + rng.uniform(-prep.width, prep.width, (rows, prep.times.size))
    # reflect at the window edges (a single reflection; the clip covers a
    # reach longer than the window)
    u = np.where(u < 0.0, -u, u)
    u = np.where(u > u_max, 2.0 * u_max - u, u)
    np.clip(u, 0.0, u_max, out=u)
    mat = np.interp(u, prep.u_grid, prep.t_grid)
    np.clip(mat, start, stop, out=mat)
    mat.sort(axis=1)
    return mat
