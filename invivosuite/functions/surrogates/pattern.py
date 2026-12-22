"""Pattern jitter (Harrison & Geman 2009).

Spikes separated by at most ``history`` form a *run* that moves as one rigid
unit; runs are placed uniformly at random subject to two constraints: each
run stays in its bin of ``width``, and the gap between successive runs stays
longer than ``history``. ISIs up to ``history`` are therefore kept exactly
and in order, no new ones appear, and no burst detector is needed. With
``history = 0`` every spike is its own run and the null is the interval
jitter (``IntervalJitterNull``) on a fine lattice.

Runs move in whole steps of ``width / 200`` from their observed position, so
both constraints are inequalities between integers. The observed train
is always one of the admissible configurations, and every admissible
configuration leads to the same set, which makes the Monte-Carlo test exact
given the runs and their bins. Configurations are drawn exactly uniformly by
dynamic programming, as in the paper: a backward pass counts the admissible
continuations of every run position, a forward pass samples run by run.

One departure from the paper is the default (``anchor="onset"``): only the
first spike of a run has to stay in its bin. The published constraint
(``anchor="spike"``) holds every spike in its own bin, which confines a burst
that is long relative to ``width``, or that straddles a bin edge, to a small
part of the bin and costs power at small widths (see
``roadmap/structure-aware-surrogates.md``, Phase 4).
"""

from typing import Literal, NamedTuple

import numpy as np
from numba import njit, prange

from .jitter import _interval_jitter_bounds

__all__ = ["PatternJitterNull"]

#: Lattice positions per bin of ``width``.
_STEPS = 200


class PatternJitterNull(NamedTuple):
    """Pattern-jitter null (Harrison & Geman 2009): moves bursts rigidly.

    Both trains are redrawn independently. Spikes separated by at most
    ``history`` keep their exact spacing and move together; the resulting
    runs (bursts and single spikes) are placed uniformly within bins of
    ``width``, never closer to each other than ``history``. This tests for
    synchrony of *burst placement* beyond rate co-modulation slower than
    ``width``: unlike ``AdaptiveDitherNull`` and ``JointISINull`` it is not
    blind when the coincidence window exceeds the within-burst ISI, unlike
    ``IntervalJitterNull`` it does not scatter bursts, and unlike
    ``CircularShiftNull`` it does not flag shared slow rate changes.

    Choosing ``history``: above the within-burst ISIs, and rather too long
    than too short. A value that cuts through bursts scatters their pieces
    and makes the null reject independent bursty pairs, as interval jitter
    does; values several times the within-burst ISI kept the level in
    simulations. The limit on the other side is the typical ISI: near it much
    of the train is chained into one run and little is left to randomize. A
    perfectly regular train is frozen, which ``surrogate_support`` shows.

    Rate modulation faster than ``width`` is not kept, so bursts driven by a
    shared fast rate are flagged, increasingly so at large widths.

    Attributes:
        history (float | None): Longest ISI that is kept exactly (the
            paper's R), in the unit of the spike times. Required: it
            describes the bursts of the unit and has no sensible default;
            ``None`` raises an error. ``0`` keeps no ISIs.
        width (float | None): Bin width (the paper's L); ``None`` falls back
            to the caller's jitter default (for the STTC ``4 * dt``).
            Defaults to None.
        anchor (str): ``"onset"`` keeps the first spike of each run in its
            bin, so the number of runs starting in each bin is exact;
            ``"spike"`` is the published constraint, which keeps every spike
            in its own bin, so spike counts per bin are exact. Defaults to
            "onset".
    """

    history: float | None = None
    width: float | None = None
    anchor: Literal["onset", "spike"] = "onset"


class PatternPrep(NamedTuple):
    """Per-train constants of the pattern jitter (built by ``pattern_prep``).

    Attributes:
        times (np.ndarray): Sorted observed spike times.
        run (np.ndarray): Run index of each spike.
        step (float): Lattice step of the displacements.
        lo (np.ndarray): Smallest displacement of each run, in steps.
        link (np.ndarray): Run ``k + 1`` must be displaced by at least the
            displacement of run ``k`` plus ``link[k]`` steps.
        tail (np.ndarray): ``tail[k, j]`` is proportional to the number of
            admissible configurations of runs ``k, k + 1, ...`` with run
            ``k`` displaced by at least ``lo[k] + j`` steps.
        log_count (float): Log of the number of admissible configurations.
    """

    times: np.ndarray
    run: np.ndarray
    step: float
    lo: np.ndarray
    link: np.ndarray
    tail: np.ndarray
    log_count: float


def pattern_prep(
    times: np.ndarray,
    start: float,
    stop: float,
    history: float,
    width: float,
    anchor: str,
    steps: int = _STEPS,
) -> PatternPrep:
    """Split one sorted train into runs and count its configurations."""
    gaps = np.diff(times)
    breaks = np.flatnonzero(gaps > history)
    first = np.concatenate([[0], breaks + 1])
    last = np.concatenate([breaks, [times.size - 1]])
    run = np.zeros(times.size, dtype=np.int64)
    run[first[1:]] = 1
    run = np.cumsum(run)

    step = width / steps
    left, _ = _interval_jitter_bounds(times, start, stop, width)
    lo = -np.clip(np.floor((times - left) / step), 0, steps - 1).astype(np.int64)
    hi = lo + steps - 1
    if anchor == "spike":
        lo = np.maximum.reduceat(lo, first)
        hi = np.minimum.reduceat(hi, first)
    else:
        lo, hi = lo[first], hi[first]
    # a run may not leave the window; its last spike is the binding one
    room = np.floor((stop - times[last]) / step)
    hi = np.minimum(hi, room).astype(np.int64)

    # strict gap > history; a displacement of zero is always admissible
    slack = (gaps[breaks] - history) / step
    link = np.minimum(np.floor(-slack) + 1, 0).astype(np.int64)
    tail = np.zeros((first.size, steps + 1))
    log_count = _count_configurations(lo, hi, link, tail)
    return PatternPrep(times, run, step, lo, link, tail, log_count)


def _pattern_chunk(rows, prep, start, stop, rng):
    """Build one chunk of pattern-jittered trains.

    One uniform per run and row is drawn, train by train.

    Returns:
        np.ndarray: ``(rows, n_spikes)`` matrix of sorted surrogate trains.
    """
    u = rng.random((rows, prep.lo.size))
    out = np.empty((rows, prep.times.size))
    _pattern_kernel(
        prep.times, prep.run, prep.step, prep.lo, prep.link, prep.tail, u,
        start, stop, out,
    )
    return out


@njit(cache=True)
def _count_configurations(lo, hi, link, tail):
    """Backward pass: fill ``tail`` (rows scaled to 1) and return log count."""
    n = lo.size
    steps = tail.shape[1] - 1
    log_count = 0.0
    for k in range(n - 1, -1, -1):
        for j in range(hi[k] - lo[k], -1, -1):
            weight = 1.0
            if k < n - 1:
                nxt = lo[k] + j + link[k] - lo[k + 1]
                weight = tail[k + 1, min(max(nxt, 0), steps)]
            tail[k, j] = tail[k, j + 1] + weight
        total = tail[k, 0]
        log_count += np.log(total)
        for j in range(steps + 1):
            tail[k, j] /= total
    return log_count


@njit(cache=True, parallel=True)
def _pattern_kernel(times, run, step, lo, link, tail, u, start, stop, out):
    """Forward pass: one exactly uniform configuration per row of ``out``."""
    rows, n_runs = u.shape
    steps = tail.shape[1] - 1
    for r in prange(rows):  # ty: ignore[not-iterable]
        shift = np.empty(n_runs)
        prev = 0
        for k in range(n_runs):
            a = 0
            if k > 0:
                a = max(prev + link[k - 1] - lo[k], 0)
            target = u[r, k] * tail[k, a]
            # largest j with tail[k, j] > target
            b = steps
            while b - a > 1:
                mid = (a + b) // 2
                if tail[k, mid] > target:
                    a = mid
                else:
                    b = mid
            prev = lo[k] + a
            shift[k] = prev * step
        before = start
        for i in range(times.size):
            # rounding can push a spike an ulp past its neighbor or the window
            before = min(max(times[i] + shift[run[i]], before), stop)
            out[r, i] = before
