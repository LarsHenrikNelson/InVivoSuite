# `invivosuite.functions.spike_functions.sttc_lags`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/spike_functions/sttc_lags.py)

STTC as a function of the lag between two spike trains.

## Functions

### `sttc_crosscorr`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/spike_functions/sttc_lags.py#L49)

```python
sttc_crosscorr(timestamps1: np.ndarray, timestamps2: np.ndarray, dt: float, nlags: int, max_lag: float, start: float, stop: float) -> tuple[np.ndarray, np.ndarray]
```

Spike time tiling coefficient over a range of lags.

A peak at a positive lag means that train 2 fires after train 1, the
usual cross-correlogram convention with train 1 as the reference. A
peak at a negative lag means that train 2 fires first. Swapping the
trains mirrors the curve. The value at lag 0 is ``sttc``.

At each lag the trains are compared only where both were recorded, so
the window shrinks to ``stop - start - abs(lag)``. Nothing wraps
around.

``dt`` sets the resolution: peaks closer than about ``2 * dt`` merge,
and a lag step (``max_lag / (nlags - 1)``) above ``2 * dt`` leaves gaps
in which a delay can be missed.

The curve carries no significance. Choosing its largest value and
testing only that lag ignores the search and gives too many false
positives.

**Parameters:**

- **timestamps1** (`np.ndarray`) — Sorted spike times of train 1 (reference).
- **timestamps2** (`np.ndarray`) — Sorted spike times of train 2.
- **dt** (`float`) — Coincidence window of the STTC at every lag.
- **nlags** (`int`) — Number of lags from 0 to ``max_lag``, both included.
- **max_lag** (`float`) — Largest lag, in the unit of the spike times.
- **start** (`float`) — Start of the analysis window.
- **stop** (`float`) — End of the analysis window.

**Returns:**

- `np.ndarray` — tuple[np.ndarray, np.ndarray]: The ``2 * nlags - 1`` lags from
- `np.ndarray` — ``-max_lag`` to ``max_lag`` and the STTC at each. Lags where a train
- `tuple[np.ndarray, np.ndarray]` — has no spikes left or the coefficient is unmeasurable are ``nan``.
