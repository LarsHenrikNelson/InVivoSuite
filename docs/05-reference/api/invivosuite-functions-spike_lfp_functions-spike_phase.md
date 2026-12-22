# `invivosuite.functions.spike_lfp_functions.spike_phase`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/spike_lfp_functions/spike_phase.py)

## Classes

### `CircStats`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/spike_lfp_functions/spike_phase.py#L31)

## Functions

### `cwt_phase_best_frequency`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/spike_lfp_functions/spike_phase.py#L42)

```python
cwt_phase_best_frequency(f0, f1, frequencies, phases)
```

### `analyze_spike_phase`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/spike_lfp_functions/spike_phase.py#L53)

```python
analyze_spike_phase(phases: np.ndarray) -> CircStats
```

### `extract_spike_phase_data`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/spike_lfp_functions/spike_phase.py#L73)

```python
extract_spike_phase_data(phase_dict: dict[str, np.ndarray], spike_times: np.ndarray) -> tuple[dict[str, float], dict[str, np.ndarray]]
```

### `ppc_support`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/spike_lfp_functions/spike_phase.py#L233)

```python
ppc_support(phase_trace: np.ndarray, spike_bins: np.ndarray, null: NullModel = 'circular_shift') -> int | float
```

Number of distinct surrogate realizations the PPC null can produce.

On the bin grid the shifts are integers, so the support is exactly
``len(phase_trace) - 2 * min_shift + 1`` (always finite, unlike the
STTC's float-time case). Monte-Carlo p-values cannot resolve tails
finer than ``2 / (support + 1)`` no matter how many reps are drawn.

**Parameters:**

- **phase_trace** (`np.ndarray`) — Phase trace (radians) over the analysis window.
- **spike_bins** (`np.ndarray`) — Integer bin indices of the spikes into the trace (``spike_times // nperseg``).
- **null** (`NullModel`, default: `'circular_shift'`) — Only the circular-shift null is supported. Defaults to "circular_shift".

**Returns:**

- `int | float` — int | float: Number of distinct admissible shifts.

### `ppc_surrogate_dist`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/spike_lfp_functions/spike_phase.py#L260)

```python
ppc_surrogate_dist(phase_trace: np.ndarray, spike_bins: np.ndarray, null: NullModel = 'circular_shift', reps: int = 1000, rng: int | np.random.Generator | None = None) -> np.ndarray
```

Null distribution of the PPC of a spike train against a phase trace.

Every surrogate shifts the whole spike train rigidly by a random
(integer) number of bins on the periodic trace and re-samples the phases
at the shifted positions, so the spike train and the trace are preserved
exactly and only their relative alignment is randomized. This is the
shift-predictor null for spike-LFP phase coupling: it preserves the
cell's firing pattern (bursts, its own rate modulation) and the trace's
non-uniform phase marginal, so neither can inflate significance - the
failure mode of naive thresholds on the leptokurtotic PPC distribution.
Co-modulation of the firing rate with the LFP envelope is not
preserved, but the PPC reads only phases: in simulations such
co-modulation without phase coupling did not raise the rejection rate.

Two equivalences worth knowing: shifting the spikes by ``k * nperseg``
wideband samples is exactly this null with shift ``k`` bins (the
statistic only ever reads the trace at bin resolution), and shifting the
spikes by ``k`` bins equals rolling the trace by ``-k`` bins. Because
real traces are mixed-frequency signals, the auto ``min_shift`` is the
first lag at which the shifted-self coherence drops below 0.5 - the
distance at which the oscillation stops predicting its own phase. A
nearly periodic trace stays coherent with its own shifts for several
cycles and therefore needs a larger minimum shift, while for a pure
stationary tone no admissible data-driven minimum exists at all (every
shift re-aligns the trace with itself) and an error asks for an
explicit ``min_shift``.

**Parameters:**

- **phase_trace** (`np.ndarray`) — Phase trace (radians) over the analysis window, e.g. a per-band phase trace from ``get_sxx_freq_bands(..., output_type="phase")``.
- **spike_bins** (`np.ndarray`) — Integer bin indices of the spikes into the trace (``spike_times // nperseg``).
- **null** (`NullModel`, default: `'circular_shift'`) — Only ``CircularShiftNull`` / ``"circular_shift"`` is supported; a ``None`` ``min_shift`` auto-fits the distance at which the trace stops predicting its own phase (first lag with shifted-self coherence below 0.5). Defaults to "circular_shift".
- **reps** (`int`, default: `1000`) — Number of surrogate PPC values. Defaults to 1000.
- **rng** (`int | np.random.Generator | None`, default: `None`) — Seed or generator for the shifts. Defaults to None.

**Returns:**

- `np.ndarray` — np.ndarray: ``reps`` surrogate PPC values.

### `ppc_significance`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/spike_lfp_functions/spike_phase.py#L332)

```python
ppc_significance(phase_trace: np.ndarray, spike_bins: np.ndarray, null: NullModel = 'circular_shift', alpha: float = 0.05, risk_eps: float = 0.05, max_reps: int = 10000, min_reps: int = 100, rng: int | np.random.Generator | None = None, chunk_reps: int = 128) -> SignificanceResult
```

Sequential significance decision for spike-LFP phase coupling.

Same contract as ``sttc_significance`` (the guarantee is documented in
``surrogates.sequential_mc_test``): draws circular-shift surrogates of
the spike train against the fixed phase trace and stops as soon as the
confidence sequence method can certify the two-sided decision at
``alpha``. The observed PPC is ``ppc(phase_trace[spike_bins])``.

**Parameters:**

- **phase_trace** (`np.ndarray`) — Phase trace (radians) over the analysis window.
- **spike_bins** (`np.ndarray`) — Integer bin indices of the spikes into the trace (``spike_times // nperseg``).
- **null** (`NullModel`, default: `'circular_shift'`) — Only the circular-shift null is supported; a ``None`` ``min_shift`` auto-fits the distance at which the trace stops predicting its own phase (first lag with shifted-self coherence below 0.5). Defaults to "circular_shift".
- **alpha** (`float`, default: `0.05`) — Significance threshold of the two-sided test. Pre-registered: changing it requires re-running. Defaults to 0.05.
- **risk_eps** (`float`, default: `0.05`) — Uniform bound on the resampling risk. Defaults to 0.05.
- **max_reps** (`int`, default: `10000`) — Truncation point; "inconclusive" beyond it. Defaults to 10000.
- **min_reps** (`int`, default: `100`) — Draws accumulated before any decision is checked. Defaults to 100.
- **rng** (`int | np.random.Generator | None`, default: `None`) — Seed or generator for the shifts. Defaults to None.
- **chunk_reps** (`int`, default: `128`) — Surrogates drawn per vectorized chunk. Defaults to 128.

**Returns:**

- **SignificanceResult** `SignificanceResult` — Named tuple with the add-one p-value, the
- `SignificanceResult` — confidence interval for the smaller-tail exceedance probability,
- `SignificanceResult` — the certified decision, the number of draws, the tail that drove a
- `SignificanceResult` — "reject" decision and the surrogates themselves.

**Warns:**

- `UserWarning` — If ``max_reps`` exceeds the number of distinct shifts
