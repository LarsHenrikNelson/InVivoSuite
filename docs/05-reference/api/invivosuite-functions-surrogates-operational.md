# `invivosuite.functions.surrogates.operational`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/surrogates/operational.py)

Operational-time dithering (Louis, Gerstein, Grün & Diesmann 2010).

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
fitted intensity, or the other recorded units via
``surrogates.population.PopulationRate``). Without one the rate is
estimated from the train itself with a Gaussian kernel, and then each
spike's own kernel bump dominates the rate around it: the spike can only
move within a fraction of its own bump, so the null is conservative
(roughly a jitter of the kernel scale) - see ``OperationalDitherNull`` and
``roadmap/structure-aware-surrogates.md`` (Phase 3) for the measurements,
including why a leave-one-out rate does not help.

``OperationalJointISINull`` replaces the uniform draw by the joint-ISI
dither of ``surrogates.joint_isi``, applied to the operational-time train
within a window that is fixed in real time.

## Classes

### `OperationalDitherNull`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/surrogates/operational.py#L48)

Operational-time dither null (Louis, Gerstein, Grün & Diesmann 2010).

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

**Attributes:**

- **dither** (`float | None`) — Real-time dither reach at the train's mean rate; ``None`` falls back to the caller's jitter default (for the STTC ``4 * dt``). Defaults to None.
- **rate_1,** (`rate_2 (tuple[np.ndarray, np.ndarray] | None`) — Rate profile of train 1 / train 2 as ``(times, rates)``: strictly increasing sample times covering ``[start, stop]`` and non-negative rates, linearly interpolated. Only the shape matters (the profile is rescaled to the spike count), so any rate unit works. ``PopulationRate.pair`` builds both from the other recorded units. ``None`` estimates the rate from the train. Defaults to None.
- **bandwidth** (`float | None`) — Kernel SD of the self-estimated rate, used only where the matching ``rate_*`` is ``None``; ``None`` uses ``dither``. Wider kernels move spikes further but stop resolving bursts (at ``2.5 * dither`` the STTC burst flagship is already flagged). Defaults to None.

### `OperationalJointISINull`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/surrogates/operational.py#L102)

Joint-ISI dither in operational time (OJISID, Louis et al. 2010).

Both trains are redrawn independently. Each train is mapped to
operational time ``u = Lambda(t)`` exactly as in
``OperationalDitherNull``, its spikes are moved there with the
joint-ISI dither of ``JointISINull`` (joint histogram of the
*operational-time* ISIs) and mapped back. The window of each spike is
fixed in real time: no spike moves farther than ``dither``.

In real time a rate change alters the ISIs, so the joint-ISI histogram
of ``JointISINull`` mixes the rate profile with the spiking
regularity. In operational time the rate is constant and the histogram
describes the regularity alone.

Preserved: spike count and order exactly, the rate profile that
defines the map, and the joint distribution of successive
operational-time ISIs up to the smoothing. Destroyed: timing finer
than the local ISI scale, including synchrony with other trains beyond
what the shared rate profile explains. Like any burst-preserving null
it cannot detect synchrony at a coincidence window wider than the
within-burst ISI.

As in ``OperationalDitherNull`` the rate profile should come from
outside the spike being dithered (``rate_1`` / ``rate_2``; the paper
uses a PSTH over trials). Without it the rate is estimated from the
train itself, whose kernel bumps restrain the spikes (on a 5 Hz
Poisson train the displacement SD is about ``0.36 * dither`` at the
default bandwidth, ``JointISINull`` gives ``0.50 * dither``).

Departures from the paper: the log-ISI grid, the even/odd alternation
and the symmetrized draw of ``JointISINull``. ``symmetric=False``
restores the published window, which widens bursts and is
anti-conservative on sparse bursty trains here as well.

**Attributes:**

- **dither** (`float | None`) — Maximum real-time displacement of a spike; ``None`` falls back to the caller's jitter default (for the STTC ``4 * dt``). Defaults to None.
- **rate_1,** (`rate_2 (tuple[np.ndarray, np.ndarray] | None`) — Rate profile of train 1 / train 2 as ``(times, rates)``, see ``OperationalDitherNull``. ``None`` estimates the rate from the train. Defaults to None.
- **bandwidth** (`float | None`) — Kernel SD of the self-estimated rate; ``None`` uses ``dither``. A kernel much wider than the ISIs approaches ``JointISINull``. Defaults to None.
- **sigma** (`float`) — Smoothing bandwidth of the joint histogram in natural-log ISI units. Defaults to 0.15.
- **use_sqrt** (`bool`) — Take the square root of the histogram counts before smoothing, as the paper does. Defaults to False.
- **cutoff** (`bool`) — Keep every surrogate ISI at or above the minimum observed ISI, both in operational time. This is not a real-time dead time: where the supplied rate is high, a surrogate ISI can be shorter than any observed one (down to 0.44 times the minimum on trains with 15 ms rate bumps). Defaults to True.
- **symmetric** (`bool`) — Symmetrize each displacement in operational time (see ``JointISINull``); the window is then the smaller of the two one-sided reaches. Defaults to True.

### `OperationalPrep`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/surrogates/operational.py#L173)

Per-train constants of the operational-time dither.

**Attributes:**

- **times** (`np.ndarray`) — Sorted spike times of the observed train.
- **t_grid,** (`u_grid (np.ndarray`) — The operational-time map ``u_grid = Lambda(t_grid)``, both strictly increasing, from ``(start, 0)`` to ``(stop, n_spikes)``.
- **u_obs** (`np.ndarray`) — Operational times of the observed spikes.
- **width** (`float`) — Dither half-width in operational units.

### `OperationalJointISIPrep`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/surrogates/operational.py#L309)

Per-train constants of the operational-time joint-ISI dither.

**Attributes:**

- **joint** (`JointISIPrep`) — Joint-ISI constants of the operational-time train, with the per-spike reach of the real-time window.
- **t_grid,** (`u_grid (np.ndarray`) — The operational-time map (see ``OperationalPrep``).

## Functions

### `operational_prep`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/surrogates/operational.py#L255)

```python
operational_prep(times: np.ndarray, start: float, stop: float, dither: float, rate: tuple[np.ndarray, np.ndarray] | None, bandwidth: float) -> OperationalPrep
```

Build the operational-time map and constants of one train.

**Parameters:**

- **times** (`np.ndarray`) — Sorted spike times within ``[start, stop]``.
- **start** (`float`) — Start of the analysis window.
- **stop** (`float`) — End of the analysis window.
- **dither** (`float`) — Real-time dither reach at the mean rate (>= 0).
- **rate** (`tuple[np.ndarray, np.ndarray] | None`) — Caller-supplied rate profile ``(times, rates)``, or ``None`` to estimate it.
- **bandwidth** (`float`) — Kernel SD of the self-estimated rate.

**Returns:**

- **OperationalPrep** `OperationalPrep` — Constants consumed by ``_operational_chunk``.

### `operational_joint_isi_prep`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/surrogates/operational.py#L324)

```python
operational_joint_isi_prep(times: np.ndarray, start: float, stop: float, dither: float, rate: tuple[np.ndarray, np.ndarray] | None, bandwidth: float, sigma: float, use_sqrt: bool, cutoff: bool, symmetric: bool) -> OperationalJointISIPrep
```

Build the map and the operational-time joint-ISI grid of one train.

The window of every spike is fixed in real time (``+/- dither``), so
its operational-time reach is ``Lambda(t) - Lambda(t - dither)``
backward and ``Lambda(t + dither) - Lambda(t)`` forward.
