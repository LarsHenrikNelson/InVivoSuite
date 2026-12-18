# `invivosuite.functions.spike_functions.continuous_fr`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/spike_functions/continuous_fr.py)

## Functions

### `create_continuous_spikes`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/spike_functions/continuous_fr.py#L51)

```python
create_continuous_spikes(spikes: np.ndarray, binary_size: int, nperseg: int = 1, fs: float = 40000.0, window: Windows = 'boxcar', sigma: float = 0.02, method: Methods = 'convolve') -> np.ndarray
```

Generates a continuous spike rate function. Data does not have to be binned.

**Parameters:**

- **spikes** (`np.ndarray`) — Array of spike times in samples
- **binary_size** (`int`) — length of the recording in samples
- **nperseg** (`int`, default: `1`) — Number of samples per bin. Use 0 for no binning
- **fs** (`float`, default: `40000.0`) — Sample rate. Defaults to 40000.0.
- **window** (`Literal[&quot;gaussian&quot;, &quot;exponential&quot;]`, default: `'boxcar'`) — Convolution filter. Defaults to "gaussian".
- **sigma** (`float`, default: `0.02`) — Sigma for the filter. Defaults to 0.02.

**Returns:**

- `np.ndarray` — np.ndarray: _description_
