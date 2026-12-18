# `invivosuite.spectral.wavelets`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/spectral/wavelets.py)

## Functions

### `morlet`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/spectral/wavelets.py#L8)

```python
morlet(w, mu)
```

### `fcwt_wavelet`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/spectral/wavelets.py#L16)

```python
fcwt_wavelet(mu, size, scale=2.0)
```

### `mne_wavelet`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/spectral/wavelets.py#L30)

```python
mne_wavelet(fc: float, fs: float, n_cycles: float = 7.0, gauss_sd: float = 5.0, sigma: int = -1, zero_mean: bool = True)
```

### `scipy_wavelet`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/spectral/wavelets.py#L59)

```python
scipy_wavelet(fc: float, fs: float, n_cycles: float = 7.0, gauss_sd=5.0)
```
