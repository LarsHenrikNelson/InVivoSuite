# `invivosuite.functions.lfp_functions.burst_finding`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/lfp_functions/burst_finding.py)

## Functions

### `derivative_baseline`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/lfp_functions/burst_finding.py#L31)

```python
derivative_baseline(array: np.ndarray, window: str, wlen: float, fs: Union[float, int], threshold: float = 3.0)
```

### `kde_baseline`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/lfp_functions/burst_finding.py#L50)

```python
kde_baseline(ste: np.ndarray, tol: float = 0.001, method: Literal['spline', 'fixed', 'polynomial'] = 'spline', deg: int = 90, threshold: float = 3.0)
```

### `clean_bursts`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/lfp_functions/burst_finding.py#L92)

```python
clean_bursts(bursts_ind: np.ndarray, acq: np.ndarray, minimum_peaks: int = 5, fs: float = 1000.0)
```

### `find_bursts`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/lfp_functions/burst_finding.py#L173)

```python
find_bursts(acq, window: Windows = 'hamming', min_len: float = 0.2, max_len: float = 20.0, min_burst_int: float = 0.2, minimum_peaks: int = 5, wlen: float = 0.2, threshold: float = 10.0, fs=1000.0, pre: float = 3.0, post: float = 3.0, order: float = 0.1, method: Literal['spline', 'fixed', 'polynomial', 'derivative'] = 'spline', tol: float = 0.001, deg: int = 90)
```

### `burst_baseline_periods`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/lfp_functions/burst_finding.py#L217)

```python
burst_baseline_periods(bursts_ind, size)
```

### `burst_flatness`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/lfp_functions/burst_finding.py#L240)

```python
burst_flatness(bursts: np.ndarray, acq: np.ndarray, nperseg: int = 200, noverlap: int = 0) -> np.ndarray
```

### `burst_iei`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/lfp_functions/burst_finding.py#L264)

```python
burst_iei(bursts, acq, fs)
```

### `burst_power_bands`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/lfp_functions/burst_finding.py#L275)

```python
burst_power_bands(burst_pxxs, freqs, freq_dict)
```

### `bursts_rms`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/lfp_functions/burst_finding.py#L283)

```python
bursts_rms(bursts, acq)
```

### `get_max_from_burst`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/lfp_functions/burst_finding.py#L291)

```python
get_max_from_burst(array)
```

### `burst_stats`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/lfp_functions/burst_finding.py#L297)

```python
burst_stats(acq: np.ndarray, bursts: np.ndarray, baseline_seg: np.ndarray, band_dict: dict, fs: float)
```

### `seg_pxx`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/lfp_functions/burst_finding.py#L329)

```python
seg_pxx(acq: np.ndarray, segments: np.ndarray, fs: float = 1000.0, NW: Union[float, None] = 2.5, BW: Union[float, None] = None, adaptive=False, jackknife=False, low_bias=True, sides='default', NFFT=None)
```

### `get_burst_pxx`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/lfp_functions/burst_finding.py#L365)

```python
get_burst_pxx(bursts, baselines, acq, fs: float = 1000.0, NW: Union[float, None] = 2.5, BW: Union[float, None] = None, adaptive=False, jackknife=True, low_bias=True, sides='default')
```
