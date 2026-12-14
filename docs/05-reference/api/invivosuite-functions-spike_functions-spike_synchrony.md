# `invivosuite.functions.spike_functions.spike_synchrony`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/spike_functions/spike_synchrony.py)

## Classes

### `SyncData`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/spike_functions/spike_synchrony.py#L10)

## Functions

### `synchronous_periods`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/spike_functions/spike_synchrony.py#L38)

```python
synchronous_periods(raster_binary: np.ndarray, fs: float, cluster_ids: np.ndarray, threshold: float, threshold_type: Literal['relative', 'absolute'], min_length: float | int, channels: np.ndarray, window: Windows = 'gaussian', sigma: float | int = 200, method: Methods = 'convolve', celltypes: np.ndarray | None = None) -> SyncData
```
