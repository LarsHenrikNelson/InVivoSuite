# `invivosuite.functions.surrogates.joint_isi`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/surrogates/joint_isi.py)

Joint-ISI dithering (Gerstein 2004; Louis et al. 2010).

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

## Classes

### `JointISINull`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/surrogates/joint_isi.py#L69)

Joint-ISI dither null (Gerstein 2004; Louis et al. 2010).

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

**Attributes:**

- **dither** (`float | None`) — Maximum displacement of a spike; ``None`` falls back to the caller's jitter default (for the STTC ``4 * dt``). With ``symmetric=False`` keep it below the gaps between bursts: ``np.inf`` lets each spike range over the whole interval between its neighbors, and a burst's edge spike then jumps to the matching ``(short, long)`` mode at the end of the *previous* burst, dissolving the bursts (the symmetrized window is bounded by the shorter ISI instead). Defaults to None.
- **sigma** (`float`) — Gaussian smoothing bandwidth of the joint histogram in natural-log ISI units. Defaults to 0.15.
- **use_sqrt** (`bool`) — Take the square root of the histogram counts before smoothing (Gerstein 2004), which flattens dominant ISI modes. Defaults to False.
- **cutoff** (`bool`) — Keep every surrogate ISI at or above the minimum observed ISI of the train, so a dead time survives the smoothing (elephant's ``cutoff``). Defaults to True.
- **symmetric** (`bool`) — Symmetrize each displacement: center the window on the spike (at most half the room to either neighbor, less the dead time, or to the window edge) and reflect the draw about the spike with probability 1/2, so displacements are exactly zero-mean. ``False`` reproduces the published method (bit-identical to the draws made before this option existed), which fits the joint-ISI histogram more closely but is anti-conservative on sparse bursty trains. Defaults to True.

### `JointISIPrep`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/surrogates/joint_isi.py#L149)

Per-train constants of the joint-ISI dither (built by ``joint_isi_prep``).

**Attributes:**

- **times** (`np.ndarray`) — Sorted observed spike times.
- **grid** (`np.ndarray`) — ``(n, n)`` smoothed joint density on the log-ISI grid, ``grid[i, j]`` at ``(log ISI_left, log ISI_right)`` bin centers ``log_lo + (i + 0.5) * bin_width``.
- **log_lo** (`float`) — Lower edge of the log-ISI grid.
- **bin_width** (`float`) — Bin width of the log-ISI grid.
- **back,** (`ahead (np.ndarray`) — Maximum displacement of each spike to earlier / later times. Both are the scalar ``dither`` for ``JointISINull``; in operational time a fixed real-time reach differs per spike and direction (``OperationalJointISINull``).
- **min_isi** (`float`) — Hard lower bound on every surrogate ISI.
- **symmetric** (`bool`) — Symmetrize the displacements (see ``JointISINull``).

## Functions

### `joint_isi_prep`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/surrogates/joint_isi.py#L177)

```python
joint_isi_prep(times: np.ndarray, dither: float | tuple[np.ndarray, np.ndarray], sigma: float, use_sqrt: bool, cutoff: bool, symmetric: bool = True) -> JointISIPrep
```

Build the smoothed log joint-ISI grid of one sorted train.

``dither`` is the maximum displacement of every spike, or a pair of
per-spike arrays (toward earlier, toward later times).
