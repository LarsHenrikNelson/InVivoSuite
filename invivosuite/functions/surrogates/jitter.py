"""Jitter-family surrogate nulls: configs and train builders.

Jitter nulls keep each observed spike and displace it by a random amount,
so spike counts are preserved exactly and only the fine timing is
randomized. The family differs in where a spike may land; that choice
decides which structure of the observed train survives in the surrogates.
The dispatch (``null_prep`` / ``SurrogateStream`` / ``support_from_prep``)
lives in ``surrogates.core``; this module holds the configs and the
row-vectorized chunk builders it calls.
"""

from typing import NamedTuple

import numpy as np

__all__ = ["JitterNull"]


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
