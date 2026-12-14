# `invivosuite.spectral.fft`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/spectral/fft.py)

## Functions

### `next_power_two`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/spectral/fft.py#L18)

```python
next_power_two(data: Union[np.ndarray, float])
```

### `norm_fft`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/spectral/fft.py#L25)

```python
norm_fft(array: np.ndarray, norm: Literal['none', 'sqrt', 'n'] = 'none')
```

### `r2c_rfft`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/spectral/fft.py#L32)

```python
r2c_rfft(data: np.ndarray, nfft: int = -1, norm: Literal['none', 'sqrt', 'n'] = 'none', threads: int = -1)
```

### `r2c_fft`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/spectral/fft.py#L55)

```python
r2c_fft(data: np.ndarray, nfft: int = -1, norm: Literal['none', 'sqrt', 'n'] = 'none', threads: int = -1)
```

### `c2c_fft`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/spectral/fft.py#L83)

```python
c2c_fft(data: np.ndarray, nfft: int = -1, norm: Literal['none', 'sqrt', 'n'] = 'none', threads: int = -1)
```

### `c2c_ifft`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/spectral/fft.py#L104)

```python
c2c_ifft(data: np.ndarray, norm: Literal['none', 'sqrt', 'n'] = 'none', threads=-1)
```

### `c2r_ifft`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/spectral/fft.py#L116)

```python
c2r_ifft(data: np.ndarray, norm: Literal['none', 'sqrt', 'n'] = 'none', threads=-1)
```

### `c2r_rifft`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/spectral/fft.py#L129)

```python
c2r_rifft(data: np.ndarray, norm: Literal['none', 'sqrt', 'n'] = 'none', threads=-1)
```
