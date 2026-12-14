# `invivosuite.functions.signal_functions`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/signal_functions.py)

## Functions

### `instantaneous_frequency`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/signal_functions.py#L55)

```python
instantaneous_frequency(analytic_signal, fs)
```

### `short_time_energy`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/signal_functions.py#L61)

```python
short_time_energy(array, window: Windows = 'hamming', wlen: float = 0.2, fs: Union[float, int] = 1000.0)
```

### `sliding_func`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/signal_functions.py#L75)

```python
sliding_func(array: np.ndarray, window: int, closed: Literal['left', 'right', 'center'] = 'center', func: Callable = np.mean)
```

### `mad`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/signal_functions.py#L102)

```python
mad(array)
```

### `whitening_matrix`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/signal_functions.py#L107)

```python
whitening_matrix(acquisitions: np.ndarray) -> np.ndarray
```

ZCA whitening matrix. Assumes data is (nchans, nsamples).
Can be used for local whitening by passing a subset of
channels.

**Parameters:**

- **acquisitions** (`np.ndarray`) — _description_

**Returns:**

- `np.ndarray` — np.ndarray: _description_

### `whitening_matrix_local`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/signal_functions.py#L126)

```python
whitening_matrix_local(data: np.ndarray, W: np.ndarray, channel, neighbors)
```

### `corr_acq`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/signal_functions.py#L141)

```python
corr_acq(acqs)
```

### `where_count`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/signal_functions.py#L152)

```python
where_count(item, array)
```

### `xconv_fft`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/signal_functions.py#L161)

```python
xconv_fft(array_1: np.ndarray, array_2: np.ndarray, circular=False)
```

### `xcorr_fft`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/signal_functions.py#L176)

```python
xcorr_fft(array_1: np.ndarray, array_2: np.ndarray, circular=False)
```

### `xcorr_lag`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/signal_functions.py#L192)

```python
xcorr_lag(array_1: np.ndarray, array_2: np.ndarray, lag: int, norm: bool = True, mode: str = 'fft', remove_mean=False, circular=False)
```

### `ndconvolve`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/signal_functions.py#L226)

```python
ndconvolve(array_1: np.ndarray, array_2: np.ndarray, conv_type: Literal['oa', 'fft'] = 'oa', mode: Literal['same', 'full', 'valid', 'zero'] = 'zero', circular: bool = False)
```

### `convolve`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/signal_functions.py#L250)

```python
convolve(array_1: np.ndarray, array_2: np.ndarray, conv_type: Literal['oa', 'fft'] = 'oa', mode: Literal['same', 'full', 'valid', 'zero'] = 'zero', circular: bool = False)
```

### `cross_corr`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/signal_functions.py#L279)

```python
cross_corr(acq1: np.ndarray, acq2: np.ndarray, cutoff: int)
```

### `sliding_corr`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/signal_functions.py#L288)

```python
sliding_corr(x: np.ndarray, y: np.ndarray, window: int = 25)
```

### `corrcoef`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/signal_functions.py#L299)

```python
corrcoef(x: np.ndarray, y: np.ndarray)
```

### `envelopes_idx`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/signal_functions.py#L311)

```python
envelopes_idx(s: np.ndarray, dmin: int = 1, dmax: int = 1, split: bool = False, interp=True)
```

Input :
s: 1d-array, data signal from which to extract high and low envelopes
dmin, dmax: int, optional, size of chunks, use this if the size of the input signal is too big
split: bool, optional, if True, split the signal in half along its mean, might help to generate the envelope in some cases
Output :
lmin,lmax : high/low envelope idx of input signal s

### `sinefunc`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/signal_functions.py#L383)

```python
sinefunc(t, A, w, p, c)
```

### `fit_sine`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/signal_functions.py#L387)

```python
fit_sine(x, y)
```

### `bin_data_sorted`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/signal_functions.py#L394)

```python
bin_data_sorted(data: np.ndarray, bins: np.ndarray)
```

Similar to Numpy's digitize or search_all function
but reduces some of the steps and is more straight forward.
The function assumes that the bins and data are sorted in
the same manner (i.e. ascending or descending). Useful for
computing bin sizes for histograms or spike-phase plots.
The size of the binned data will 1 shorter than the number
of bins. Uses bins[i] <= value < bins[i+1].

**Parameters:**

- **data** (`np.ndarray`) — Numpy array of sorted values
- **bins** (`np.nadarray`) — Numpy array of sorted values

**Returns:**

- **_type_** — _description_

### `bin_data_unsorted`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/signal_functions.py#L425)

```python
bin_data_unsorted(data: np.ndarray, bins: np.ndarray, func: callable)
```

### `kde`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/signal_functions.py#L434)

```python
kde(array: np.ndarray, kernel: str = 'biweight', bw_method: Literal['ISJ', 'silverman', 'scott'] = 'ISJ', tol: float = 0.001)
```

### `aligned`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/signal_functions.py#L453)

```python
aligned(a, alignment=64)
```

### `center_spikes`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/signal_functions.py#L466)

```python
center_spikes(phy_model, acq_manager, probe='acc', ref_type='cmr', size=45)
```

### `gauss_kernel`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/signal_functions.py#L508)

```python
gauss_kernel(sigma, norm: Optional[Literal['standard']] = None)
```

Computes a 1-D Gaussian convolution kernel.

### `create_window`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/signal_functions.py#L521)

```python
create_window(window: Literal['exponential_abi', 'exponential', 'gaussian', 'boxcar'], sigma: float, fs: float | int)
```

### `mutual_info`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/signal_functions.py#L544)

```python
mutual_info(x, y, bins=20)
```

Using scipy's entropy function

### `bin_by`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/signal_functions.py#L567)

```python
bin_by(phi: np.ndarray, amp: np.ndarray, steps: int, min_value: float, max_value: float, func: Callable = np.mean)
```

See: https://mark-kramer.github.io/Case-Studies-Python/07.html
for a good explanation and implementation.

**Parameters:**

- **phi** (`np.ndarray`) — The computed angle of an analytic signal
- **amp** (`np.ndarray`) — The computed amplitude of an analytic signal
- **steps** (`int`) — number of bins for binning the data

**Returns:**

- **_type_** — _description_

### `bin_by_numba`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/signal_functions.py#L595)

```python
bin_by_numba(phi: np.ndarray, amp: np.ndarray, steps: int, min_value: float, max_value: float)
```

See: https://mark-kramer.github.io/Case-Studies-Python/07.html
for a good explanation and implementation.

**Parameters:**

- **phi** (`np.ndarray`) — The computed angle of an analytic signal
- **amp** (`np.ndarray`) — The computed amplitude of an analytic signal
- **steps** (`int`) — number of bins for binning the data

**Returns:**

- **_type_** — _description_
