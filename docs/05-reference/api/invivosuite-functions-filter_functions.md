# `invivosuite.functions.filter_functions`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/filter_functions.py)

## Functions

### `downsample`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/filter_functions.py#L35)

```python
downsample(array, sample_rate, resample_freq, up_sample)
```

### `median_filter`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/filter_functions.py#L45)

```python
median_filter(array: Union[np.ndarray, list], order: int)
```

### `bessel`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/filter_functions.py#L52)

```python
bessel(array: Union[np.ndarray, list], order: int, sample_rate: int, highpass: Union[int, None] = None, lowpass: Union[int, None] = None)
```

### `bessel_zero`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/filter_functions.py#L86)

```python
bessel_zero(array: Union[np.ndarray, list], order: int, sample_rate: int, highpass: Union[int, None] = None, lowpass: Union[int, None] = None)
```

### `butterworth`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/filter_functions.py#L120)

```python
butterworth(array: Union[np.ndarray, list], order: int, sample_rate: int, highpass: Union[int, None] = None, lowpass: Union[int, None] = None)
```

### `butterworth_zero`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/filter_functions.py#L154)

```python
butterworth_zero(array: Union[np.ndarray, list], order: int, sample_rate: int, highpass: Union[int, None] = None, lowpass: Union[int, None] = None)
```

### `fir_zero_1`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/filter_functions.py#L188)

```python
fir_zero_1(array: Union[np.ndarray, list], order: int, sample_rate: int, highpass: Union[int, None] = None, high_width: Union[int, None] = None, lowpass: Union[int, None] = None, low_width: Union[int, None] = None, window: str = 'hann')
```

### `fir_zero_2`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/filter_functions.py#L239)

```python
fir_zero_2(array: Union[np.ndarray, list], order: int, sample_rate: int, highpass: Union[int, None] = None, high_width: Union[int, None] = None, lowpass: Union[int, None] = None, low_width: Union[int, None] = None, window: str = 'hann')
```

### `remez_1`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/filter_functions.py#L297)

```python
remez_1(array: Union[np.ndarray, list], order: int, sample_rate: int, highpass: Union[int, None] = None, high_width: Union[int, None] = None, lowpass: Union[int, None] = None, low_width: Union[int, None] = None)
```

### `remez_2`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/filter_functions.py#L344)

```python
remez_2(array: Union[np.ndarray, list], order: int, sample_rate: int, highpass: Union[int, None] = None, high_width: Union[int, None] = None, lowpass: Union[int, None] = None, low_width: Union[int, None] = None)
```

### `filter_array`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/filter_functions.py#L398)

```python
filter_array(array, sample_rate, filter_type: Filters = 'butterworth_zero', order: Union[None, int] = 4, highpass: Union[int, float, None] = None, high_width: Union[int, float, None] = None, lowpass: Union[int, float, None] = None, low_width: Union[int, float, None] = None, window: Windows = 'hann', **kwargs)
```

### `iirnotch_zero`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/filter_functions.py#L487)

```python
iirnotch_zero(array: np.ndarray, freq: float, q: float, fs: float)
```

### `iirnotch`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/filter_functions.py#L493)

```python
iirnotch(array: np.ndarray, freq: float, q: float, fs: float)
```

### `dwavelet_filter`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/filter_functions.py#L499)

```python
dwavelet_filter(data, order, filter_type, wavelet='db4')
```
