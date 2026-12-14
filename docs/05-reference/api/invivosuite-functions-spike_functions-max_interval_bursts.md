# `invivosuite.functions.spike_functions.max_interval_bursts`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/spike_functions/max_interval_bursts.py)

## Functions

### `sfa_peak`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/spike_functions/max_interval_bursts.py#L78)

```python
sfa_peak(sfa_values)
```

### `inter_burst_iei`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/spike_functions/max_interval_bursts.py#L89)

```python
inter_burst_iei(bursts: list[np.ndarray])
```

### `spikes_per_burst`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/spike_functions/max_interval_bursts.py#L99)

```python
spikes_per_burst(bursts: list[np.ndarray]) -> np.ndarray[float]
```

### `intra_burst_iei`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/spike_functions/max_interval_bursts.py#L108)

```python
intra_burst_iei(bursts: list[np.ndarray]) -> np.ndarray[float]
```

Get the average iei from each burst. Does not correct for sampling rate.

**Parameters:**

- **bursts** (`list - like`) — A list of bursts

**Returns:**

- `float` — The average iei of all the bursts

### `bursts_len`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/spike_functions/max_interval_bursts.py#L129)

```python
bursts_len(bursts: list[np.ndarray]) -> np.ndarray[float]
```

### `get_burst_data`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/spike_functions/max_interval_bursts.py#L138)

```python
get_burst_data(bursts: list[np.ndarray], R: float = 0.005) -> tuple[dict, dict]
```

### `clean_max_int_bursts`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/spike_functions/max_interval_bursts.py#L160)

```python
clean_max_int_bursts(bursts: list[np.ndarray], max_int: float, min_dur: float, min_count: int)
```

### `max_int_bursts`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/spike_functions/max_interval_bursts.py#L183)

```python
max_int_bursts(spikes: np.ndarray, fs: Union[float, int], min_count=5, min_dur=0, max_start=None, max_end=None, max_int=None, output_type: Literal['sec', 'ms', 'sample'] = 'sec')
```

Max interval burst detection.

``spikes`` must always be in seconds and all thresholds (min_dur,
max_start, max_end, max_int) are in seconds. ``output_type`` only
controls the units of the returned bursts.
