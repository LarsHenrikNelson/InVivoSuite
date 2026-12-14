# `invivosuite.functions.lfp_functions.bosc`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/lfp_functions/bosc.py)

## Classes

### `Ratio`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/lfp_functions/bosc.py#L7)

```python
Ratio(percentile: float | int = 95.0, correct_multiple_comparisons: bool = False) -> None
```

### `Threshold`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/lfp_functions/bosc.py#L13)

```python
Threshold(threshold: float | int = 2.0) -> None
```

## Functions

### `bosc_oscillations`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/lfp_functions/bosc.py#L18)

```python
bosc_oscillations(cwt_power: np.ndarray, aperiodic_power: np.ndarray | None = None, threshold_type: Ratio | Threshold | None = None) -> np.ndarray
```

_summary_

**Parameters:**

- **cwt_power** (`np.ndarray(n_freqs, n_times)`) — Power spectrum density from CWT (amplitude squared)
- **aperiodic_power** (`np.ndarray | None`, default: `None`) — Aperiodic power spectrum density. If None then aperiodic_power is the time average. of the cwt_power. Default is None.
- **threshold_type** (`Ratio | Threshold | None`, default: `None`) — Threshold type to use for finding oscillations. Accepts Ratio or Threshold. By default a Ratio instance will be created. Default is None.

**Returns:**

- `np.ndarray` — Binary array of the same shape as cwt_power where 1 is an oscillation.
