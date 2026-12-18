# `invivosuite.spectral.wavelet_utils`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/spectral/wavelet_utils.py)

## Functions

### `get_support`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/spectral/wavelet_utils.py#L6)

```python
get_support(fb, scale)
```

### `fwhm_sigma`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/spectral/wavelet_utils.py#L10)

```python
fwhm_sigma(sigma)
```

### `fwhm_freq`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/spectral/wavelet_utils.py#L14)

```python
fwhm_freq(freq, n_cycles=7.0)
```

### `fwhm_to_cycles`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/spectral/wavelet_utils.py#L19)

```python
fwhm_to_cycles(fwhm, freqs)
```

### `f_to_s`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/spectral/wavelet_utils.py#L23)

```python
f_to_s(fc: float | np.ndarray, fs: float | np.ndarray, n_cycles: float = 7.0)
```

### `s_to_f`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/spectral/wavelet_utils.py#L29)

```python
s_to_f(s: float | np.ndarray, fs: float | np.ndarray, n_cycles: float = 7.0)
```

### `gen_freqs`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/spectral/wavelet_utils.py#L35)

```python
gen_freqs(f0, f1, num_steps, scaling='log')
```

### `get_wavelet_length`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/spectral/wavelet_utils.py#L43)

```python
get_wavelet_length(fc: float, fs: float, n_cycles: float = 7.0, gauss_sd=5.0)
```

### `get_amp_scale`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/spectral/wavelet_utils.py#L53)

```python
get_amp_scale(f0: float, f1: float)
```

Returns the correct amplitude scaling given a frequency
f0 and a mother frequency f1. f0 < f1.

To calculate you have to run on the fft of the wavelets:
Run the regression on the log2 wavelet frequencies and the log2 normalized wavelet
amplitudes (np.max(np.abs(wavelet_fft))).
slope is the slope of stats.linregress(np.log(freqs), np.log(x3 / x3[-1]))

Then run a regression on the log2 wavelet frequencies and the intercepts
of the above equation with different mother wavelets.
intercept is the output of stats.linregress(np.log(freqs), intercepts).

Frequencies can log scale of linear scale.

**Parameters:**

- **f0** (`float`) — frequency of interest
- **f1** (`float`) — mother frequency

**Returns:**

- **float** — amplitude scaling factor
