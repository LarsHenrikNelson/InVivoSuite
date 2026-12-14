# `invivosuite.functions.lfp_functions.irasa`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/lfp_functions/irasa.py)

## Functions

### `irasa`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/lfp_functions/irasa.py#L27)

```python
irasa(data, fs, band=(1, 100), win_sec=4, overlap_frac=0.5, hset: int | Literal['fast', 'standard', 'conservative', 'robust'] = 'fast', detrend=True)
```

Irregular-Resampling Auto-Spectral Analysis (IRASA).

Separates the aperiodic (fractal / 1-over-f) and periodic (oscillatory)
components of a power spectrum without assuming a parametric form for
either component.

**Parameters:**

- **data** (`(array_like, 1 - D)`) — Raw time series (single channel).
- **fs** (`float`) — Sampling frequency in Hz.
- **band** (`tuple of (float, float)`, default: `(1, 100)`) — Frequency range of interest in Hz. The lower bound should be >= 1/win_sec and the upper bound should be well below fs/2.
- **win_sec** (`float`, default: `4`) — Window length in seconds for internal Welch PSD estimation. Controls frequency resolution (1 / win_sec Hz). Must be long enough to resolve the lowest frequency in `band`.
- **overlap_frac** (`float`, default: `0.5`) — Fractional overlap between Welch segments, 0-1. Default 0.5.
- **hset** (`array_like or None`, default: `'fast'`) — Set of resampling factors > 1. Each h produces an up-sampled (×h) and down-sampled (÷h) version of the signal. Default is np.arange(1.1, 1.95, 0.05), i.e. 17 factors.
- **detrend** (`bool`, default: `True`) — If True, linear-detrend the data before analysis.

**Returns:**

- **freqs** `1-D np.ndarray` — Frequency vector (within `band`).
- **psd_aperiodic** `1-D np.ndarray` — Aperiodic (fractal) power spectral density.
- **psd_periodic** `1-D np.ndarray` — Periodic (oscillatory) power spectral density (original − aperiodic). Can contain small negative values at frequencies with no oscillatory power; these are within estimation noise.

### `fit_aperiodic_params`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/lfp_functions/irasa.py#L160)

```python
fit_aperiodic_params(freqs, psd_aperiodic)
```

Fit a linear model in log-log space to the aperiodic PSD to extract
the offset and exponent: log10(P) = offset - exponent * log10(f).

**Parameters:**

- **freqs** (`1-D array`) — Frequency vector (output of `irasa`).
- **psd_aperiodic** (`1-D array`) — Aperiodic PSD (output of `irasa`).

**Returns:**

- **params** `dict` — 'offset' : float — intercept in log10 space (overall power level). 'exponent' : float — slope magnitude (positive; steeper = higher). 'r_squared' : float — goodness of fit. 'fit_line' : 1-D array — the fitted PSD (linear space), same length as `freqs`, for plotting.

### `irasa_band_power`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/lfp_functions/irasa.py#L206)

```python
irasa_band_power(freqs, psd, bands=None)
```

Integrate power within canonical frequency bands via trapezoidal rule.

**Parameters:**

- **freqs** (`1-D array`) — Frequency vector.
- **psd** (`1-D array`) — Power spectrum (aperiodic, periodic, or original).
- **bands** (`dict or None`, default: `None`) — {name: (low, high)} in Hz. Default: standard neuro bands.

**Returns:**

- **dict** `{band_name: power}` —
