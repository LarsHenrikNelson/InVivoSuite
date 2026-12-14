# `invivosuite.spectral.fooof`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/spectral/fooof.py)

## Functions

### `find_logpx_baseline`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/spectral/fooof.py#L9)

```python
find_logpx_baseline(acq, fs=1000, freqs=(0, 100), nperseg=10000, noverlap=5000, nfft=10000, method: Literal['AndrewWave', 'TrimmedMean', 'RamsayE', 'HuberT', 'TukeyBiweight', 'Hampel', 'LeastSquares'] = 'AndrewWave', window: str = 'hann', NW: float = 2.5, BW: Union[float, None] = None, adaptive=False, jackknife=True, low_bias=True, sides='default', NFFT=None)
```
