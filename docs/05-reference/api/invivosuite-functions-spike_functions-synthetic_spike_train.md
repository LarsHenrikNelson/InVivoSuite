# `invivosuite.functions.spike_functions.synthetic_spike_train`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/spike_functions/synthetic_spike_train.py)

## Functions

### `gen_spike_train`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/spike_functions/synthetic_spike_train.py#L36)

```python
gen_spike_train(length: float, rate: float, shape: float | tuple[float, float] | None = None, gen_type: Literal['poisson', 'gamma', 'inverse_gaussian', 'lognormal', 'uniform'] = 'poisson', output_type: Literal['sec', 'ms'] = 'sec', refractory: float | None = None, rng: int | np.random.Generator | None = None) -> np.ndarray
```

Generate a synthetic spike train from a renewal process.

Inter-event intervals (IEIs) are drawn i.i.d. from the chosen distribution
and cumulatively summed, so the firing rate is preserved on average. For
``gen_type="poisson"`` the IEI distribution is a (optionally dead-time
shifted) exponential: ``IEI ~ refractory + Exp(scale = 1 / rate -
refractory)``, whose mean is exactly ``1 / rate``.

**Parameters:**

- **length** (`float`) — Length of the spike train. Spikes are returned in ``[0, length)``.
- **rate** (`float`) — Mean firing rate in spikes per time unit.
- **shape** (`float | tuple[float, float] | None`, default: `None`) — Distribution shape. For "poisson" a float is interpreted as the refractory period and a ``(loc, scale)`` tuple is used directly as the exponential location and scale (e.g. the output of ``_fit_iei``). For "lognormal" it is the sigma of the log-normal IEI distribution. Defaults to None.
- **gen_type** (`Literal['poisson', 'gamma', 'inverse_gaussian', 'lognormal', 'uniform']`, default: `'poisson'`) — Distribution of the inter-event intervals. Only "poisson" and "lognormal" are implemented. Defaults to "poisson".
- **output_type** (`Literal['sec', 'ms']`, default: `'sec'`) — Time unit of the returned spike times. Defaults to "sec".
- **refractory** (`float | None`, default: `None`) — Dead time added to every IEI of the "poisson" process, keeping the mean IEI at ``1 / rate``. Must be smaller than ``1 / rate``. Takes precedence over a float ``shape``. Defaults to None.
- **rng** (`int | np.random.Generator | None`, default: `None`) — Seed or generator used for the draws. Defaults to None.

**Returns:**

- `np.ndarray` — np.ndarray: Spike times in ``[0, length)``, in the unit given by
- `np.ndarray` — ``output_type``. Can be empty when the first spike falls beyond
- `np.ndarray` — ``length``.

### `shuffle_ieis`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/spike_functions/synthetic_spike_train.py#L145)

```python
shuffle_ieis(spk_times: np.ndarray, rng: int | np.random.Generator | None = None) -> np.ndarray
```

Return a surrogate spike train with the same IEIs in a random order.

The train is anchored at the first spike of ``spk_times``, so the surrogate
spans exactly the same ``[first, last]`` interval and contains the same
number of spikes; only the order of the inter-event intervals changes. This
destroys fine temporal structure (e.g. synchrony) while preserving the
inter-event interval distribution exactly. Note that rate co-modulation
with other trains is not preserved, which makes this null anti-conservative
under slow rate drift.

**Parameters:**

- **spk_times** (`np.ndarray`) — Spike times of the train.
- **rng** (`int | np.random.Generator | None`, default: `None`) — Seed or generator used for the permutation. Defaults to None.

**Returns:**

- `np.ndarray` — np.ndarray: Surrogate spike train with the permuted IEIs. The dtype of
- `np.ndarray` — ``spk_times`` is preserved.

### `circular_shift_train`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/spike_functions/synthetic_spike_train.py#L179)

```python
circular_shift_train(spk_times: np.ndarray, start: float, stop: float, shift: float) -> np.ndarray
```

Return a circularly shifted (rotation) surrogate of a spike train.

Every spike is moved by ``shift`` on the periodic window ``[start, stop)``
(with wrap-around), which preserves the spike count and the exact sequence
of inter-event intervals (except at the wrap point). The train's own slow
temporal structure is preserved, but its alignment with other trains is
not, so shared rate modulation is not part of this null.
The number of distinct surrogates is limited by the shift grid: integer
spike times admit about ``stop - start`` distinct integer shifts (fewer
once the border shifts are excluded), while float spike times admit a
continuum of shifts. Note that rotating the inter-event-interval sequence
instead of the time axis would only admit ``n`` distinct surrogates for a
train with ``n`` spikes, capping the smallest attainable exact p-value at
``2 / (n + 1)``. See ``sttc_methods.surrogate_support``.

**Parameters:**

- **spk_times** (`np.ndarray`) — Spike times of the train within ``[start, stop]``.
- **start** (`float`) — Start of the analysis window.
- **stop** (`float`) — Stop of the analysis window.
- **shift** (`float`) — Shift amount applied on the periodic window. Shifts outside ``[0, stop - start)`` wrap around equivalently.

**Returns:**

- `np.ndarray` — np.ndarray: Sorted surrogate spike train on the same window. The dtype
- `np.ndarray` — is preserved for integer spike times and an integer ``shift``.

### `jitter_train`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/spike_functions/synthetic_spike_train.py#L221)

```python
jitter_train(spk_times: np.ndarray, window: float, start: float, stop: float, rng: int | np.random.Generator | None = None) -> np.ndarray
```

Return a jittered surrogate of a spike train.

Every spike is displaced independently by a uniform draw from
``[-window / 2, window / 2)`` and wrapped around the periodic window
``[start, stop)``. The spike count is preserved and the train stays within
the window. To decorrelate two trains at the STTC time scale, ``window``
should be at least a few times ``dt``; note that jittering both trains of a
pair with a window close to ``dt`` leaves residual synchrony.

**Parameters:**

- **spk_times** (`np.ndarray`) — Spike times of the train within ``[start, stop]``.
- **window** (`float`) — Width of the jitter window. ``window=0`` returns the (sorted) original train.
- **start** (`float`) — Start of the analysis window.
- **stop** (`float`) — Stop of the analysis window.
- **rng** (`int | np.random.Generator | None`, default: `None`) — Seed or generator used for the displacements. Defaults to None.

**Returns:**

- `np.ndarray` — np.ndarray: Sorted, float-dtype surrogate spike train on the window.
