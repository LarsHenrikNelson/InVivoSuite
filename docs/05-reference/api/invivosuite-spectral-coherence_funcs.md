# `invivosuite.spectral.coherence_funcs`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/spectral/coherence_funcs.py)

## Functions

### `coherence`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/spectral/coherence_funcs.py#L7)

```python
coherence(acq1: np.ndarray, acq2: np.ndarray, fs: Union[float, int] = 1000, noverlap: int = 1000, nperseg: int = 10000, nfft: Union[int, None] = None, window: Union[str, tuple] = 'hamming', ret_type: Literal['icohere', 'mscohere1', 'mscohere2', 'lcohere2019', 'icohere2019', 'cohy'] = 'icohere', scaling: Literal['density', 'spectrum'] = 'density')
```

### `phase_lag_value`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/spectral/coherence_funcs.py#L126)

```python
phase_lag_value(acqs, plv_type: Literal['plv, iplv, ciplv'] = 'ciplv')
```

### `phase_slope_index`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/spectral/coherence_funcs.py#L141)

```python
phase_slope_index(cohy: np.ndarray[np.dtype[np.complex128]], freqs: Union[np.ndarray[np.dtype[float], np.dtype[int]], list[Union[float, int]]], f_band: Union[tuple[float, float], tuple[int, int]]) -> float
```

Calculates the phase slope index
See: Nolte, G. et al. Robustly Estimating the Flow Direction of Information in Complex Physical Systems. Phys. Rev. Lett. 100, 234101 (2008).

**Parameters:**

- **cohy** (`np.ndarray of complex values`) — A 1D numpy array.
- **freqs** (`list or np.ndarray of floats or ints`) — A 1D list or numpy array of floats or ints.
- **f_band** (`tuple`) — A tuple containing the lower and upper frequency limit.

**Returns:**

- **float** `float` — Phase slope index
