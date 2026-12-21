"""Joint-ISI dithering (Gerstein 2004; Louis et al. 2010).

Each spike is moved along the line of constant ``ISI_left + ISI_right`` (its
two neighbors stay put), with the new position drawn from the smoothed joint
density of successive ISI pairs ``(ISI_i, ISI_i+1)`` restricted to that
line. Serial ISI correlations (burst shape, slow ISI drift) therefore
survive in the surrogates, unlike under ISI shuffling or uniform dithering,
while spike timing finer than the local ISI scale is randomized.

Recipe (following elephant's ``JointISI``, BSD-3, by the elephant authors):
histogram the ISI pairs, optionally take the square root of the counts
(Gerstein's variance-stabilizing transform), smooth with a 2D Gaussian,
then dither the even-indexed spikes (odd neighbors fixed) followed by the
odd-indexed spikes (dithered even neighbors fixed). The alternation keeps
the neighbors of every moving spike fixed, so all rows are independent and
the generation vectorizes across rows (a numba kernel, ``prange`` over
rows).

Three deliberate departures from elephant (the first two always apply,
the third is the ``symmetric`` default and can be switched off):

- The histogram lives on a *log-ISI* grid spanning the observed ISIs
  instead of a linear grid truncated at a fixed ISI (elephant: 100 ms, with
  uniform dithering beyond it). A burst's edge spike pairs a short
  within-burst ISI with a long inter-burst ISI; on a truncated linear grid
  it falls outside the histogram and is dithered uniformly, which erodes
  bursts from their edges (see ``roadmap/structure-aware-surrogates.md``).
  The log grid covers both scales with one resolution, makes the smoothing
  bandwidth relative (``sigma`` is in natural-log units) and makes the null
  unit-free.
- Positions along the constant-sum line ``a + b = s`` are parametrized by
  ``x = log(a / b)``. Since ``da / dx = a b / s``, the density of ``x`` is
  exactly proportional to the log-grid density ``q(log a, log b)``, so a
  uniform ``x`` grid with the histogram's bin width samples the line
  accurately near both ends (a spike close to either neighbor).
- Symmetrized displacements (``symmetric=True``): each spike's window is
  centered on it, ``+/- min(dither, (ISI_left - floor) / 2,
  (ISI_right - floor) / 2)`` with ``floor`` the dead time (the minimum
  observed ISI with ``cutoff``, else 0; the first and last spikes use the
  window edge for the missing ISI), the line density is sampled inside it
  and the draw is reflected about the spike with probability 1/2. The
  displacement is then exactly symmetric about zero, as in
  ``AdaptiveDitherNull``. The published draw (``symmetric=False``) moves
  every spike toward the modes of the smoothed density; summed over a
  train this drift is not zero (the train is not in equilibrium under its
  own smoothed density, and the dead-time clipping is one-sided for a
  burst's edge spikes), so it widens every burst by a fraction of a
  millisecond. On sparse bursty units the STTC null spread is almost only
  tile coverage, and that drift alone rejects independent pairs (22/40 vs
  0/40 symmetrized). The price is a looser joint-ISI fit (see
  ``roadmap/structure-aware-surrogates.md``, Phase 2b).
"""

import math
from typing import NamedTuple

import numpy as np
from numba import njit, prange
from scipy.ndimage import gaussian_filter

__all__ = ["JointISINull"]

#: Upper bound on the bins per axis of the log joint-ISI grid.
_MAX_GRID_BINS = 512
#: Upper bound on the sub-intervals a constant-sum line is sampled with.
_MAX_LINE_STEPS = 512


class JointISINull(NamedTuple):
    """Joint-ISI dither null (Gerstein 2004; Louis et al. 2010).

    Both trains are redrawn independently. Every spike is moved along the
    line that keeps the sum of its two adjacent ISIs constant, with the new
    position drawn from the smoothed joint histogram of successive ISI
    pairs ``(ISI_i, ISI_i+1)`` of its own train, restricted to a
    displacement of at most ``dither``. Even-indexed spikes are dithered
    first (odd neighbors fixed), then odd-indexed spikes (dithered even
    neighbors fixed). The first and last spikes have a single ISI and are
    dithered uniformly within ``dither``, the window and their neighbor.
    By default (``symmetric=True``) the displacement is symmetrized: the
    window is centered on the spike, ``+/- min(dither, (ISI_left -
    floor) / 2, (ISI_right - floor) / 2)`` (the window edge stands in for
    the missing ISI of the first/last spike, ``floor`` is the dead time
    with ``cutoff``, else 0), and the joint-ISI draw inside it is
    reflected about the spike with probability 1/2.

    Preserved: spike count and order exactly, the joint ISI distribution
    (and with it the ISI marginal, serial ISI correlations and burst shape)
    up to the smoothing, and rate structure slower than ``dither``.
    Destroyed: timing finer than the local ISI scale, including
    synchrony with other trains.
    Like any burst-preserving null it keeps coincidences inside bursts:
    when the coincidence window (for the STTC ``dt``) exceeds the
    within-burst ISI, synchrony at that scale cannot be detected.

    The symmetrization is an InVivoSuite departure from the published
    method (Gerstein 2004; Louis et al. 2010; elephant), which draws
    within ``+/- dither`` clipped at the dead time next to either neighbor
    (``symmetric=False``, kept to reproduce that method). The published
    draw pulls spikes toward the modes of the smoothed density with a net
    drift that widens every burst slightly; on sparse bursty trains (few
    chance coincidences) the STTC null spread is almost only tile coverage
    and that drift makes the null anti-conservative (22/40 independent
    pairs rejected vs 0/40 symmetrized). The cost is a looser joint-ISI
    fit: on a serially correlated train the joint-ISI total variation is
    about 0.10 instead of 0.03, and the lag-1 log-ISI correlation 0.79
    instead of 0.85 (observed 0.87; ``AdaptiveDitherNull`` 0.34 and 0.43;
    see ``roadmap/structure-aware-surrogates.md``, Phase 2b).

    The histogram is built on a log-ISI grid (see the module docstring for
    why this departs from elephant's linear, truncated grid), so ``sigma``
    is a relative bandwidth: ``0.15`` smooths ISIs by about 15 %.

    Attributes:
        dither (float | None): Maximum displacement of a spike; ``None``
            falls back to the caller's jitter default (for the STTC
            ``4 * dt``). With ``symmetric=False`` keep it below the gaps
            between bursts: ``np.inf`` lets each spike range over the
            whole interval between its neighbors, and a burst's edge spike
            then jumps to the matching ``(short, long)`` mode at the end of
            the *previous* burst, dissolving the bursts (the symmetrized
            window is bounded by the shorter ISI instead). Defaults to
            None.
        sigma (float): Gaussian smoothing bandwidth of the joint histogram
            in natural-log ISI units. Defaults to 0.15.
        use_sqrt (bool): Take the square root of the histogram counts
            before smoothing (Gerstein 2004), which flattens dominant ISI
            modes. Defaults to False.
        cutoff (bool): Keep every surrogate ISI at or above the minimum
            observed ISI of the train, so a dead time survives the
            smoothing (elephant's ``cutoff``). Defaults to True.
        symmetric (bool): Symmetrize each displacement: center the window
            on the spike (at most half the room to either neighbor, less
            the dead time, or to the window edge) and reflect the draw
            about the spike with probability 1/2, so displacements are
            exactly zero-mean. ``False`` reproduces the published method
            (bit-identical to the draws made before this option existed),
            which fits the joint-ISI histogram more closely but is
            anti-conservative on sparse bursty trains. Defaults to True.
    """

    dither: float | None = None
    sigma: float = 0.15
    use_sqrt: bool = False
    cutoff: bool = True
    symmetric: bool = True


class JointISIPrep(NamedTuple):
    """Per-train constants of the joint-ISI dither (built by ``joint_isi_prep``).

    Attributes:
        times (np.ndarray): Sorted observed spike times.
        grid (np.ndarray): ``(n, n)`` smoothed joint density on the log-ISI
            grid, ``grid[i, j]`` at ``(log ISI_left, log ISI_right)`` bin
            centers ``log_lo + (i + 0.5) * bin_width``.
        log_lo (float): Lower edge of the log-ISI grid.
        bin_width (float): Bin width of the log-ISI grid.
        back, ahead (np.ndarray): Maximum displacement of each spike to
            earlier / later times. Both are the scalar ``dither`` for
            ``JointISINull``; in operational time a fixed real-time reach
            differs per spike and direction (``OperationalJointISINull``).
        min_isi (float): Hard lower bound on every surrogate ISI.
        symmetric (bool): Symmetrize the displacements (see ``JointISINull``).
    """

    times: np.ndarray
    grid: np.ndarray
    log_lo: float
    bin_width: float
    back: np.ndarray
    ahead: np.ndarray
    min_isi: float
    symmetric: bool = True


def joint_isi_prep(
    times: np.ndarray,
    dither: float | tuple[np.ndarray, np.ndarray],
    sigma: float,
    use_sqrt: bool,
    cutoff: bool,
    symmetric: bool = True,
) -> JointISIPrep:
    """Build the smoothed log joint-ISI grid of one sorted train.

    ``dither`` is the maximum displacement of every spike, or a pair of
    per-spike arrays (toward earlier, toward later times).
    """
    back, ahead = dither if isinstance(dither, tuple) else (dither, dither)
    isi = np.diff(times)
    min_isi = float(isi.min()) if cutoff else 0.0
    left, right = isi[:-1], isi[1:]
    keep = (left > 0) & (right > 0)
    log_l, log_r = np.log(left[keep]), np.log(right[keep])
    pad = 4.0 * sigma
    log_lo = float(min(log_l.min(), log_r.min())) - pad
    log_hi = float(max(log_l.max(), log_r.max())) + pad
    n_bins = int(np.clip(np.ceil(2.0 * (log_hi - log_lo) / sigma), 8, _MAX_GRID_BINS))
    bin_width = (log_hi - log_lo) / n_bins
    edges = log_lo + bin_width * np.arange(n_bins + 1)
    hist = np.histogram2d(log_l, log_r, bins=(edges, edges))[0]
    if use_sqrt:
        hist = np.sqrt(hist)
    grid = gaussian_filter(hist, sigma / bin_width, mode="constant")
    return JointISIPrep(
        times, np.ascontiguousarray(grid), log_lo, bin_width,
        np.full(times.size, back, dtype=np.float64),
        np.full(times.size, ahead, dtype=np.float64),
        min_isi, bool(symmetric),
    )


def _joint_isi_chunk(rows, prep, start, stop, rng):
    """Build one chunk of joint-ISI-dithered trains.

    One uniform per spike and row is drawn up front (``rng.random``), so the
    random consumption is ``rows * n_spikes`` uniforms per train.

    Returns:
        np.ndarray: ``(rows, n_spikes)`` matrix of sorted surrogate trains.
    """
    u = rng.random((rows, prep.times.size))
    out = np.empty_like(u)
    _joint_isi_kernel(
        prep.times, u, prep.grid, prep.log_lo, prep.bin_width, prep.back,
        prep.ahead, prep.min_isi, prep.symmetric, start, stop, out,
    )
    return out


@njit(cache=True)
def _grid_value(grid, log_lo, inv_bin, la, lb):
    """Bilinear interpolation of the grid at ``(la, lb)``; zero outside."""
    n = grid.shape[0]
    fa = (la - log_lo) * inv_bin - 0.5
    fb = (lb - log_lo) * inv_bin - 0.5
    if fa < -0.5 or fb < -0.5 or fa > n - 0.5 or fb > n - 0.5:
        return 0.0
    ia = min(max(int(math.floor(fa)), 0), n - 2)
    ib = min(max(int(math.floor(fb)), 0), n - 2)
    wa = min(max(fa - ia, 0.0), 1.0)
    wb = min(max(fb - ib, 0.0), 1.0)
    return (
        (1.0 - wa) * ((1.0 - wb) * grid[ia, ib] + wb * grid[ia, ib + 1])
        + wa * ((1.0 - wb) * grid[ia + 1, ib] + wb * grid[ia + 1, ib + 1])
    )


@njit(cache=True)
def _line_draw(prev, a_lo, a_hi, s, u, grid, log_lo, bin_width, cum):
    """Draw the new left ISI on ``a + b = s`` within ``[a_lo, a_hi]``.

    Samples ``x = log(a / (s - a))`` piecewise-constantly with the grid's
    density, falling back to a uniform ``a`` where the grid is empty.
    Returns the new spike time ``prev + a``.
    """
    inv_bin = 1.0 / bin_width
    # the grid has no mass outside [a_min, a_max] on either axis
    n = grid.shape[0]
    a_min = math.exp(log_lo)
    a_max = math.exp(log_lo + n * bin_width)
    c_lo = max(a_lo, a_min, s - a_max)
    c_hi = min(a_hi, a_max, s - a_min)
    if c_hi > c_lo:
        x_lo = math.log(c_lo / (s - c_lo))
        x_hi = math.log(c_hi / (s - c_hi))
        steps = int(math.ceil((x_hi - x_lo) * inv_bin))
        steps = min(max(steps, 1), cum.size)
        hx = (x_hi - x_lo) / steps
        total = 0.0
        for k in range(steps):
            x = x_lo + (k + 0.5) * hx
            a = s / (1.0 + math.exp(-x))
            total += _grid_value(grid, log_lo, inv_bin, math.log(a), math.log(s - a))
            cum[k] = total
        if total > 0.0:
            target = u * total
            k = 0
            while k < steps - 1 and cum[k] <= target:
                k += 1
            below = cum[k - 1] if k > 0 else 0.0
            frac = (target - below) / (cum[k] - below)
            x = x_lo + (k + min(max(frac, 0.0), 1.0)) * hx
            a = s / (1.0 + math.exp(-x))
            return prev + min(max(a, a_lo), a_hi)
    return prev + a_lo + u * (a_hi - a_lo)


@njit(cache=True, parallel=True)
def _joint_isi_kernel(
    times, u, grid, log_lo, bin_width, back, ahead, min_isi, symmetric,
    start, stop, out,
):
    """Even/odd joint-ISI dither of ``times``, one row of ``out`` per draw.

    Spike ``i`` may move ``back[i]`` earlier and ``ahead[i]`` later.
    Published window (``symmetric=False``): that reach clipped at the
    bounds (window edge, neighbor plus dead time), draw from the line
    density. Symmetrized (``symmetric=True``): window ``+/- w`` with ``w``
    the smallest of both reaches and half the room to either bound; the line
    density is drawn inside it and reflected about the spike with
    probability 1/2 (the top bit of the spike's uniform decides, the
    remaining bits drive the draw), so the displacement is exactly
    symmetric about zero.
    """
    rows, n = u.shape
    for r in prange(rows):  # ty: ignore[not-iterable]
        cum = np.empty(_MAX_LINE_STEPS)
        row = out[r]
        for i in range(n):
            row[i] = times[i]
        for parity in range(2):
            for i in range(parity, n, 2):
                t = row[i]
                reach = min(back[i], ahead[i])
                if i == 0 or i == n - 1:
                    # a single ISI: uniform between the bounds
                    lo_bound = start if i == 0 else row[i - 1] + min_isi
                    hi_bound = stop if i == n - 1 else row[i + 1] - min_isi
                    if symmetric:
                        w = max(
                            min(reach, 0.5 * (t - lo_bound), 0.5 * (hi_bound - t)),
                            0.0,
                        )
                        lo = t - w
                        hi = t + w
                    else:
                        lo = max(t - back[i], lo_bound)
                        hi = min(t + ahead[i], hi_bound)
                    row[i] = lo + u[r, i] * max(hi - lo, 0.0)
                else:
                    prev = row[i - 1]
                    s = row[i + 1] - prev
                    a = t - prev
                    if symmetric:
                        w = min(reach, 0.5 * (a - min_isi), 0.5 * (s - a - min_isi))
                        if w > 0.0:
                            flip = u[r, i] >= 0.5
                            uu = 2.0 * u[r, i] - (1.0 if flip else 0.0)
                            new = _line_draw(
                                prev, a - w, a + w, s, uu, grid, log_lo,
                                bin_width, cum,
                            )
                            if flip:
                                new = 2.0 * t - new
                            row[i] = min(max(new, t - w), t + w)
                    else:
                        a_lo = max(a - back[i], min_isi)
                        a_hi = min(a + ahead[i], s - min_isi)
                        if a_hi > a_lo:
                            row[i] = _line_draw(
                                prev, a_lo, a_hi, s, u[r, i], grid, log_lo,
                                bin_width, cum,
                            )
        # rounding can push a draw an ulp outside its bounds
        for i in range(n):
            row[i] = min(max(row[i], start), stop)
        for i in range(1, n):
            if row[i] < row[i - 1]:
                row[i] = row[i - 1]
