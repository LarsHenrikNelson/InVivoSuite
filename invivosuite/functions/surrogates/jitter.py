"""Jitter-family surrogate nulls: configs and train builders.

Jitter nulls keep each observed spike and displace it by a random amount,
so spike counts are preserved exactly and only the fine timing is
randomized. The family differs in where a spike may land; that choice
decides which structure of the observed train survives in the surrogates:

- ``JitterNull`` - a fixed window centered on each spike (wrap-around).
  Destroys structure below the window width, including the ISI structure
  of bursts.
- ``IntervalJitterNull`` - fixed bins tiling the analysis window; each
  spike is redrawn within its own bin, so per-bin counts are preserved
  exactly (Harrison-Geman interval jitter).
- ``AdaptiveDitherNull`` - each spike is redrawn within +/- half its smaller
  adjacent ISI, so the window adapts to the local ISI: spikes inside bursts
  (including the burst edges) barely move while isolated spikes move far.

The last two share one builder (``_bounded_chunk``): each spike is drawn
uniformly between precomputed per-spike bounds.
The dispatch (``null_prep`` / ``SurrogateStream`` / ``support_from_prep``)
lives in ``surrogates.core``; this module holds the configs and the
row-vectorized chunk builders it calls.
"""

from typing import NamedTuple

import numpy as np

__all__ = ["AdaptiveDitherNull", "IntervalJitterNull", "JitterNull"]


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


class IntervalJitterNull(NamedTuple):
    """Interval-jitter null (Harrison & Geman 2009; Amarasingham et al. 2012).

    The analysis window is tiled by bins of ``width`` anchored at ``start``
    (the last bin is truncated at ``stop``), and both trains are redrawn
    independently with each spike placed uniformly within its own bin.
    Spike counts per bin are preserved exactly, so rate structure slower
    than ``width`` (including rate co-modulation between the trains)
    survives, and timing finer than ``width`` is destroyed. For trains
    whose within-bin spike times are uniform (e.g. inhomogeneous Poisson
    with a rate that is roughly constant per bin) this is the exact
    conditional null. Structure inside a bin is not kept: a burst shorter
    than ``width`` is scattered over its bin.

    Attributes:
        width (float | None): Bin width; ``None`` falls back to the caller's
            jitter default (for the STTC ``4 * dt``). Use several times the
            dependence time scale. Defaults to None.
    """

    width: float | None = None


class AdaptiveDitherNull(NamedTuple):
    """ISI-adaptive, order-preserving dither.

    Both trains are redrawn independently with each spike displaced
    uniformly within ``+/- h``, where ``h`` is half the smaller of its two
    adjacent ISIs (the window edge stands in for the missing neighbor of the
    first and last spikes). The displacement scale follows the local ISI:
    spikes inside bursts barely move, which keeps burst structure, while
    synchrony below the local ISI scale is destroyed. This is the middle
    ground between ``JitterNull`` (which destroys local ISI structure) and
    ``ISIShuffleNull`` (which destroys order and rate co-modulation). The
    null has no parameters.

    Spikes inside bursts move by less than half the within-burst ISI, so
    when the coincidence window (for the STTC ``dt``) exceeds that ISI the
    null keeps the coincidences and cannot detect synchrony at that scale.

    Guarantees: the displacement ranges never overlap (neither crosses the
    midpoint to a neighbor), so spike count and order are preserved
    exactly; displacements are zero-mean; and every surrogate ISI lies in
    ``[0, 2 * ISI]`` of the observed ISI it replaces.

    Using the *smaller* adjacent ISI rather than the full span between the
    midpoints matters for bursts: a burst's first and last spikes have one
    long neighboring ISI, and midpoint bounds would let them drift by half
    the inter-burst gap (biased outward), eroding every burst from its
    edges - in simulations that destroyed more short-ISI structure than
    uniform jitter does.

    The name deliberately avoids "ISI dithering", which in the literature
    (Gerstein 2004; Louis et al. 2010; elephant's ``JointISI``) means
    drawing moves from a (joint) ISI distribution - a different null.
    """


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


def _interval_jitter_bounds(times, start, stop, width):
    """Per-spike ``(lo, hi)`` bounds of the interval-jitter bins.

    Bins ``[start + k * width, start + (k + 1) * width)`` tile the window;
    the last bin is truncated at ``stop`` and also takes a spike at exactly
    ``stop``.
    """
    n_bins = max(int(np.ceil((stop - start) / width)), 1)
    k = np.minimum(np.floor((times - start) / width), n_bins - 1)
    lo = start + k * width
    hi = np.minimum(lo + width, stop)
    return lo, hi


def _adaptive_dither_bounds(times, start, stop):
    """Per-spike ``(lo, hi)`` bounds: ``+/-`` half the smaller adjacent ISI.

    The window edges stand in for the missing neighbors of the first and
    last spikes.
    """
    gaps = np.diff(times)
    left = np.concatenate([[times[0] - start], gaps])
    right = np.concatenate([gaps, [stop - times[-1]]])
    half = 0.5 * np.minimum(left, right)
    return times - half, times + half


def _bounded_chunk(rows, lo, hi, start, stop, rng):
    """Build one chunk of trains with each spike uniform within its bounds.

    Args:
        rows (int): Number of surrogate trains to build.
        lo, hi (np.ndarray): Per-spike lower/upper bounds, one per observed
            spike, within ``[start, stop]``.
        start (float): Start of the analysis window.
        stop (float): End of the analysis window.
        rng (np.random.Generator): Generator for the draws.

    Returns:
        np.ndarray: ``(rows, lo.size)`` matrix of sorted surrogate trains.
    """
    mat = rng.uniform(lo, hi, (rows, lo.size))
    # floating-point rounding can put a draw an ulp past its upper bound
    np.clip(mat, start, stop, out=mat)
    mat.sort(axis=1)
    return mat
