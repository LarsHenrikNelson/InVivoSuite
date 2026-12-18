# `invivosuite.functions.spike_functions.intrinsic_timescale`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/spike_functions/intrinsic_timescale.py)

## Classes

### `ModelMetrics`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/spike_functions/intrinsic_timescale.py#L9)

### `SExpDecayFit`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/spike_functions/intrinsic_timescale.py#L16)

### `SExpDecay`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/spike_functions/intrinsic_timescale.py#L22)

```python
SExpDecay()
```

#### `SExpDecay.predict`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/spike_functions/intrinsic_timescale.py#L57)

```python
predict(x: np.ndarray) -> np.ndarray
```

#### `SExpDecay.fit`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/spike_functions/intrinsic_timescale.py#L85)

```python
fit(x: np.ndarray, y: np.ndarray, **kwargs)
```

## Functions

### `sttc_crosscorr`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/spike_functions/intrinsic_timescale.py#L144)

```python
sttc_crosscorr(timestamps1: np.ndarray, timestamps2: np.ndarray, dt: float, nlags: int, max_lag: float, start: float, stop: float) -> tuple[np.ndarray, np.ndarray]
```
