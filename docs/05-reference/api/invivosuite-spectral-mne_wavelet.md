# `invivosuite.spectral.mne_wavelet`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/spectral/mne_wavelet.py)

## Classes

### `mneCWT`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/spectral/mne_wavelet.py#L192)

```python
mneCWT(input_size: int, f0: float, f1: float, fs: float, num: int, scaling: str = 'linear', n_cycles: int = 7, sigma: int = -1, zero_mean: bool = True, order: Literal[1, 2] = 1, threads: int = -1)
```

mneCWT class to reuse the output buffer and wavelets.

#### `mneCWT.cwt`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/spectral/mne_wavelet.py#L245)

```python
cwt(data)
```

## Functions

### `mne_wavelets`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/spectral/mne_wavelet.py#L23)

```python
mne_wavelets(freqs, fs, n_cycles, sigma=-1, zero_mean: bool = True, gauss_sd=5.0, order: Literal[1, 2] = 1)
```

Compute Morlet wavelets for the given frequency range.

**Parameters:**

- **sfreq** (`float`) — The sampling Frequency.
- **freqs** (`(float | array - like, shape(n_freqs))`) — Frequencies to compute Morlet wavelets for.
- **n_cycles** (`(float | array - like, shape(n_freqs))`) — Number of cycles. Can be a fixed number (float) or one per frequency (array-like).
- **sigma** (`float`, default: `None`) — It controls the width of the wavelet ie its temporal resolution. If sigma is None the temporal resolution is adapted with the frequency like for all wavelet transform. The higher the frequency the shorter is the wavelet. If sigma is fixed the temporal resolution is fixed like for the short time Fourier transform and the number of oscillations increases with the frequency.
- **zero_mean** (`bool`, default: `False`) — Make sure the wavelet has a mean of zero.

**Returns:**

- **Ws** `list of ndarray | ndarray` — The wavelets time series. If ``freqs`` was a float, a single ndarray is returned instead of a list of ndarray.

### `simple_cwt`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/spectral/mne_wavelet.py#L111)

```python
simple_cwt(wavelet: np.ndarray, array_fft: np.ndarray, array_size: int, nfft: int, threads: int = -1)
```

### `gen_cwt`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/spectral/mne_wavelet.py#L127)

```python
gen_cwt(array: np.ndarray, output: np.ndarray, wavelets: Union[list, np.ndarray], skip_fft: bool = False, threads=-1)
```

### `mne_cwt`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/spectral/mne_wavelet.py#L150)

```python
mne_cwt(array: np.ndarray, f0: float, f1: float, fs: float, num: int, scaling: Literal['linear', 'log'] = 'log', n_cycles: int = 7, sigma: int = -1, zero_mean: bool = True, order: Literal[1, 2] = 2, threads: int = -1)
```
