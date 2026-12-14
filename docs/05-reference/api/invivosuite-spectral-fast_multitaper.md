# `invivosuite.spectral.fast_multitaper`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/spectral/fast_multitaper.py)

## Functions

### `fast_multitaper`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/spectral/fast_multitaper.py#L9)

```python
fast_multitaper(acq: np.ndarray, k: int = 5, nw: int = 3, fs: float = 1.0, nperseg: int = 10000, noverlap: int = 5000, nfft: int = 10000, method: Literal['adapt', 'unity', 'eigen'] = 'adapt', ret_type: Literal['pxx', 'sxx'] = 'sxx')
```

DPSS multipaper FFT in Scipy style. Works the same as Scipy Welch except
that a multitaper window is used. The function is based off of the spectrum python
package except this is much faster.

**Parameters:**

- **acq** (`np.ndarray`) — np.array to create multitaper spectrum from
- **k** (`int`, default: `5`) — _description_. Defaults to 5.
- **nw** (`int`, default: `3`) — _description_. Defaults to 3.
- **fs** (`float`, default: `1.0`) — sample rate. Defaults to 1.0.
- **nperseg** (`int`, default: `10000`) — Length of segments. Defaults to 10000.
- **noverlap** (`int`, default: `5000`) — Overlap of segments. Defaults to 5000.
- **nfft** (`int`, default: `10000`) — Lenght of fft. Defaults to 10000.
- **method** (`(adapt, unity, eigen)`, default: `'adapt'`) — _description_. Defaults to "adapt".
- **ret_type** (`(pxx, sxx)`, default: `'sxx'`) — Spectral type to return stationary (pxx) or moving (sxx). Defaults to "sxx".

**Raises:**

- `ValueError` — Acq must a single row or column np.array.
- `ValueError` — noverlap must be less than nperseg.
- `ValueError` — nfft must be greater than or equal to nperseg.
- `ValueError` — ret_type must be: sxx or pxx.

**Returns:**

- **_type_** — _description_

### `create_mt_weights`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/spectral/fast_multitaper.py#L96)

```python
create_mt_weights(sk, temp, p, nfft, eigenvalues, method)
```
