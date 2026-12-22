# `invivosuite.functions.surrogates.glm`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/surrogates/glm.py)

Point-process GLM: fit, goodness of fit and simulation of spike trains.

The conditional intensity of a unit is modeled on a fine time grid
(Truccolo et al. 2005; Pillow et al. 2008)::

    log(mu[t]) = baseline + history(t) + covariates(t)

where ``mu[t]`` is the expected number of spikes in bin ``t`` given the
past and a bin holds a spike with probability ``1 - exp(-mu[t])``. History
is a function of the time since past spikes, expanded in raised cosines on a
logarithmic lag axis. Trains simulated from the fit keep the unit's firing
pattern and its dependence on the covariates and nothing else.

Two departures from the published model are the defaults; both can be
switched off (measurements in ``roadmap/structure-aware-surrogates.md``,
Phase 5):

- *History of the most recent spikes only* (``recent_spikes=2``). The
  published model adds up the effect of every past spike. Fitted to bursty
  units that sum feeds on itself and simulations run away.
- *Lag-dependent covariate effects* (``lag_dependent=True``). In the
  published model a covariate scales firing within a burst as much as burst
  onsets. A drive that only triggers bursts is then underestimated, because
  most spikes lie within bursts.

The fit is penalized maximum likelihood by Fisher scoring. Each time bin
touches only a few coefficients, so the kernels accumulate the normal
equations directly instead of building a design matrix.

## Classes

### `GLMNull`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/surrogates/glm.py#L45)

Point-process GLM null: tests for synchrony beyond a fitted model.

A GLM is fitted to each train separately (see ``fit_glm``) and both
trains are simulated anew from their fits, independently of each other.
A rejection therefore means more synchrony than the firing patterns and
the supplied covariates explain. Spikes are not moved but redrawn, so
the null is not limited to synchrony finer than the ISIs, unlike
``AdaptiveDitherNull`` and ``JointISINull``.

Preserved, as far as the model describes them: mean rate, refractory
period, ISI distribution, bursts, and the dependence on the covariates.
Destroyed: everything else, including rate modulation that no covariate
describes. *Without covariates, shared slow drift is flagged as
synchrony*, as with ``CircularShiftNull``.

Covariates act on the log intensity and have to enter in the right
shape. For a rate profile pass its logarithm and the rate itself as two
covariates: the logarithm alone leaves shared drive unexplained if the
drive affects only part of a unit's spikes. The fit time grows steeply
with the number of covariates, so use a few, not a long spline basis.
Check ``fit_glm(...).ks_pvalue`` for each unit before trusting the null;
it judges the ISIs, not the covariates.

Example with the other recorded units as covariate::

    rates = PopulationRate(trains, start, stop).pair(3, 8)
    covariates = [
        (t, np.column_stack([np.log(r + 0.01 * r.mean()), r]))
        for t, r in (rates.rate_1, rates.rate_2)
    ]
    null = GLMNull(0.1, covariates_1=covariates[0], covariates_2=covariates[1])

Spike counts vary between surrogates. ``RuntimeError`` is raised if a
simulated train runs away.

**Attributes:**

- **history** (`float | None`) — How far back past spikes affect the intensity, in the unit of the spike times; should cover the ISIs within bursts (0.1 s suits most units). Required: ``None`` raises an error. ``0`` fits no history and needs ``bin_size``.
- **bin_size** (`float | None`) — Width of the time bins, shorter than the shortest ISI; ``None`` uses ``history / 100``. Defaults to None.
- **recent_spikes** (`int | None`) — Number of most recent spikes that affect the intensity; ``None`` is the published model, in which all spikes within ``history`` add up. That model runs away on many bursty units. Defaults to 2.
- **covariates_1,** (`covariates_2 (tuple[np.ndarray, np.ndarray] | None`) — Covariates of train 1 / train 2 as ``(times, values)``; see ``fit_glm``. Defaults to None.
- **lag_dependent** (`bool`) — Let the covariate effects vary with the time since the last spike. ``False`` is the published model, which underestimates a drive that triggers bursts and then flags it as synchrony. Defaults to True.
- **n_basis** (`int`) — Number of raised cosines per history filter. Defaults to 8.
- **ridge** (`float`) — Penalty on the squared coefficients. Defaults to 1.0.

### `GLMFit`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/surrogates/glm.py#L114)

Fitted point-process GLM of one spike train (see ``fit_glm``).

**Attributes:**

- **start** (`float`) — Start of the analysis window.
- **bin_size** (`float`) — Width of the time bins, adjusted so that they tile the window.
- **baseline** (`float`) — Log intensity per bin without history or covariates.
- **history** (`np.ndarray`) — ``(k, n_lags)`` log gain of the intensity at each lag (in bins, starting at 1) after the most recent spike (row 0), the one before it (row 1), and so on. A single row shared by all past spikes when ``recent_spikes`` is None.
- **recent_spikes** (`int | None`) — As passed to ``fit_glm``.
- **basis** (`np.ndarray`) — ``(n_lags, n_basis)`` raised cosines.
- **drive** (`np.ndarray`) — ``(n_bins, n_bands)`` contribution of the covariates to the log intensity. The last column applies when no spike occurred within the history; the others are weighted by ``basis`` at the lag of the last spike. One column when the covariate effect does not depend on the lag.
- **intensity** (`np.ndarray`) — Fitted expected count of every bin given the observed past.
- **rescaled** (`np.ndarray`) — Time-rescaled ISIs, uniform on [0, 1] if the model is right.
- **ks_statistic** (`float`) — Kolmogorov-Smirnov distance of ``rescaled`` from the uniform distribution (nan with fewer than two spikes).
- **ks_pvalue** (`float`) — Its p-value. It is too large rather than too small, because the model was fitted to the same spikes. A good value shows that the ISIs are described well, not that the covariates are complete or enter in the right shape.
- **n_spikes** (`int`) — Number of observed spikes.

## Functions

### `fit_glm`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/surrogates/glm.py#L204)

```python
fit_glm(spk_times: np.ndarray, start: float, stop: float, history: float, bin_size: float | None = None, recent_spikes: int | None = 2, covariates: tuple[np.ndarray, np.ndarray] | None = None, lag_dependent: bool = True, n_basis: int = 8, ridge: float = 1.0) -> GLMFit
```

Fit a point-process GLM to one spike train.

**Parameters:**

- **spk_times** (`np.ndarray`) — Spike times within ``[start, stop]``.
- **start** (`float`) — Start of the analysis window.
- **stop** (`float`) — End of the analysis window.
- **history** (`float`) — How far back past spikes affect the intensity, in the unit of the spike times. Should cover the refractory period and the ISIs within bursts. ``0`` fits no history.
- **bin_size** (`float | None`, default: `None`) — Width of the time bins; should be shorter than the shortest ISI, since a bin holds at most one spike. ``None`` uses ``history / 100``.
- **recent_spikes** (`int | None`, default: `2`) — Number of most recent spikes that affect the intensity, each with its own history filter. ``None`` is the published model, in which all spikes within ``history`` add up through one shared filter.
- **covariates** (`tuple[np.ndarray, np.ndarray] | None`, default: `None`) — ``(times, values)`` with strictly increasing times covering the window and values of shape ``(n_times,)`` or ``(n_times, n_covariates)``; interpolated linearly and standardized. They act on the *log* intensity, so pass the logarithm of a rate.
- **lag_dependent** (`bool`, default: `True`) — Let the covariate effects vary with the time since the last spike. ``False`` is the published model, in which they are the same at all times.
- **n_basis** (`int`, default: `8`) — Number of raised cosines per history filter.
- **ridge** (`float`, default: `1.0`) — Penalty on the squared coefficients (not on the baseline). Keeps filters finite at lags that never occur, such as the refractory period.

**Returns:**

- **GLMFit** `GLMFit` — The fitted model, including its goodness of fit.

### `simulate_glm`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/surrogates/glm.py#L363)

```python
simulate_glm(fit: GLMFit, rows: int, rng: int | np.random.Generator | None = None) -> tuple[np.ndarray, np.ndarray]
```

Simulate spike trains from a fitted GLM.

Every train starts without history. Trains without any spike are
redrawn, since statistics of an empty train are undefined.

**Parameters:**

- **fit** (`GLMFit`) — The fitted model.
- **rows** (`int`) — Number of trains.
- **rng** (`int | np.random.Generator | None`, default: `None`) — Seed or generator.

**Returns:**

- `np.ndarray` — tuple[np.ndarray, np.ndarray]: ``(rows, n)`` matrix of sorted spike
- `np.ndarray` — times and the number of valid entries per row; the rest is padding.

**Raises:**

- `RuntimeError` — If a train runs away (``fit.max_spikes`` reached).
