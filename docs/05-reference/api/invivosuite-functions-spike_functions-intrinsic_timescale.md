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

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/spike_functions/intrinsic_timescale.py#L66)

```python
predict(x: np.ndarray) -> np.ndarray
```

Evaluate the fitted decay; all-``nan`` without a successful fit.

#### `SExpDecay.fit`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/spike_functions/intrinsic_timescale.py#L105)

```python
fit(x: np.ndarray, y: np.ndarray, **kwargs)
```

Fit ``amplitude * exp(-x / tau) + offset``.

Non-finite points are dropped. Data that cannot describe a decay
(fewer points than parameters + 1, no positive lag, no positive
value) or an optimizer failure yield an all-``nan`` result with
``fit_success`` False instead of an exception.

## Functions

### `sttc_crosscorr`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/spike_functions/intrinsic_timescale.py#L179)

```python
sttc_crosscorr(timestamps1: np.ndarray, timestamps2: np.ndarray, dt: float, nlags: int, max_lag: float, start: float, stop: float) -> tuple[np.ndarray, np.ndarray]
```
