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
fitted intensity). Without one the rate is estimated from the train
itself with a Gaussian kernel, and then each spike's own kernel bump
dominates the rate around it: the spike can only move within a fraction
of its own bump, so the null is conservative (roughly a jitter of the
kernel scale) - see ``OperationalDitherNull`` and
``roadmap/structure-aware-surrogates.md`` (Phase 3) for the measurements,
including why a leave-one-out rate does not help.

## Classes

### `OperationalDitherNull`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/surrogates/operational.py#L41)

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
- **rate_1,** (`rate_2 (tuple[np.ndarray, np.ndarray] | None`) — Rate profile of train 1 / train 2 as ``(times, rates)``: strictly increasing sample times covering ``[start, stop]`` and non-negative rates, linearly interpolated. Only the shape matters (the profile is rescaled to the spike count), so any rate unit works. ``None`` estimates the rate from the train. Defaults to None.
- **bandwidth** (`float | None`) — Kernel SD of the self-estimated rate, used only where the matching ``rate_*`` is ``None``; ``None`` uses ``dither``. Wider kernels move spikes further but stop resolving bursts (at ``2.5 * dither`` the STTC burst flagship is already flagged). Defaults to None.

### `OperationalPrep`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/surrogates/operational.py#L94)

Per-train constants of the operational-time dither.

**Attributes:**

- **times** (`np.ndarray`) — Sorted spike times of the observed train.
- **t_grid,** (`u_grid (np.ndarray`) — The operational-time map ``u_grid = Lambda(t_grid)``, both strictly increasing, from ``(start, 0)`` to ``(stop, n_spikes)``.
- **u_obs** (`np.ndarray`) — Operational times of the observed spikes.
- **width** (`float`) — Dither half-width in operational units.

## Functions

### `operational_prep`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/surrogates/operational.py#L160)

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
