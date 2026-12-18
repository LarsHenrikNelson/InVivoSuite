# `invivosuite.spectral.tapered_spectra`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/spectral/tapered_spectra.py)

## Functions

### `remove_bias`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/spectral/tapered_spectra.py#L17)

```python
remove_bias(x, axis)
```

Subtracts an estimate of the mean from signal x at axis

### `mtm_cross_spectrum`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/spectral/tapered_spectra.py#L25)

```python
mtm_cross_spectrum(tx, ty, weights, sides='twosided')
```

The cross-spectrum between two tapered time-series, derived from a
multi-taper spectral estimation.

**Parameters:**

- **tx** (`ndarray(K, ..., N)`) — The complex DFTs of the tapered sequence
- **ty** (`ndarray(K, ..., N)`) — The complex DFTs of the tapered sequence
- **weights** (`ndarray, or 2-tuple or list`) — Weights can be specified as a length-2 list of weights for spectra tx and ty respectively. Alternatively, if tx is ty and this function is computing the spectral density function of a single sequence, the weights can be given as an ndarray of weights for the spectrum. Weights may be * scalars, if the shape of the array is (K, ..., 1) * vectors, with the shape of the array being the same as tx or ty
- **sides** (`str in {onesided, twosided}`, default: `'twosided'`) — For the symmetric spectra of a real sequence, optionally combine half of the frequencies and scale the duplicate frequencies in the range (0, F_nyquist).

### `adaptive_weights`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/spectral/tapered_spectra.py#L110)

```python
adaptive_weights(yk, eigvals, sides='onesided', max_iter=150)
```

Perform an iterative procedure to find the optimal weights for K
direct spectral estimators of DPSS tapered signals.

**Parameters:**

- **yk** (`ndarray(K, N)`) — The K DFTs of the tapered sequences
- **eigvals** (`(ndarray, length - K)`) — The eigenvalues of the DPSS tapers
- **sides** (`str`, default: `'onesided'`) — Whether to compute weights on a one-sided or two-sided spectrum
- **max_iter** (`int`, default: `150`) — Maximum number of iterations for weight computation

**Returns:**

- `(weights, nu)` — The weights (array like sdfs), and the "equivalent degrees of freedom" (array length-L)

### `crosscov`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/spectral/tapered_spectra.py#L234)

```python
crosscov(x, y, axis=-1, all_lags=False, debias=True, normalize=True)
```

Returns the crosscovariance sequence between two ndarrays.
This is performed by calling fftconvolve on x, y[::-1]

**Parameters:**

- **x** (`ndarray`)
- **y** (`ndarray`)
- **axis** (`time axis`, default: `-1`)
- **all_lags** (`True / False`, default: `True/False`) — whether to return all nonzero lags, or to clip the length of s_xy to be the length of x and y. If False, then the zero lag covariance is at index 0. Otherwise, it is found at (len(x) + len(y) - 1)/2
- **debias** (`True / False`, default: `True/False`) — Always removes an estimate of the mean along the axis, unless told not to (eg X and Y are known zero-mean)

**Returns:**

- **cxy** `ndarray` — The crosscovariance function

### `autocov`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/spectral/tapered_spectra.py#L291)

```python
autocov(x, **kwargs)
```

Returns the autocovariance of signal s at all lags.

**Parameters:**

- **x** (`ndarray`)
- **axis** (`time axis`)
- **all_lags** (`True / False`, default: `True/False`) — whether to return all nonzero lags, or to clip the length of r_xy to be the length of x and y. If False, then the zero lag correlation is at index 0. Otherwise, it is found at (len(x) + len(y) - 1)/2

**Returns:**

- **cxx** `ndarray` — The autocovariance function

### `autocorr`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/spectral/tapered_spectra.py#L330)

```python
autocorr(x, **kwargs)
```

Returns the autocorrelation of signal s at all lags.

**Parameters:**

- **x** (`ndarray`)
- **axis** (`time axis`)
- **all_lags** (`True / False`, default: `True/False`) — whether to return all nonzero lags, or to clip the length of r_xy to be the length of x and y. If False, then the zero lag correlation is at index 0. Otherwise, it is found at (len(x) + len(y) - 1)/2

### `tridisolve`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/spectral/tapered_spectra.py#L361)

```python
tridisolve(d, e, b)
```

Symmetric tridiagonal system solver,
from Golub and Van Loan, Matrix Computations pg 157

**Parameters:**

- **d** (`ndarray`) — main diagonal stored in d[:]
- **e** (`ndarray`) — superdiagonal stored in e[:-1]
- **b** (`ndarray`) — RHS vector

**Returns:**

- **x** `ndarray` — Solution to Ax = b (if overwrite_b is False). Otherwise solution is stored in previous RHS vector b

### `tridi_inverse_iteration`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/spectral/tapered_spectra.py#L405)

```python
tridi_inverse_iteration(d, e, w, x0=None, rtol=1e-08)
```

Perform an inverse iteration to find the eigenvector corresponding
to the given eigenvalue in a symmetric tridiagonal system.

**Parameters:**

- **d** (`ndarray`) — main diagonal of the tridiagonal system
- **e** (`ndarray`) — offdiagonal stored in e[:-1]
- **w** (`float`) — eigenvalue of the eigenvector
- **x0** (`ndarray`, default: `None`) — initial point to start the iteration
- **rtol** (`float`, default: `1e-08`) — tolerance for the norm of the difference of iterates

**Returns:**

- **e** `ndarray` — The converged eigenvector

### `dpss_windows`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/spectral/tapered_spectra.py#L447)

```python
dpss_windows(N, NW, Kmax, interp_from=None, interp_kind='linear')
```

Returns the Discrete Prolate Spheroidal Sequences of orders [0,Kmax-1]
for a given frequency-spacing multiple NW and sequence length N.

**Parameters:**

- **N** (`int`) — sequence length
- **NW** (`(float, unitless)`) — standardized half bandwidth corresponding to 2NW = BW/f0 = BW*N*dt but with dt taken as 1
- **Kmax** (`int`) — number of DPSS windows to return is Kmax (orders 0 through Kmax-1)
- **interp_from** (`int(optional)`, default: `None`) — The dpss can be calculated using interpolation from a set of dpss with the same NW and Kmax, but shorter N. This is the length of this shorter set of dpss windows.
- **interp_kind** (`str(optional)`, default: `'linear'`) — This input variable is passed to scipy.interpolate.interp1d and specifies the kind of interpolation as a string ('linear', 'nearest', 'zero', 'slinear', 'quadratic, 'cubic') or as an integer specifying the order of the spline interpolator to use.

**Returns:**

- `v, e : tuple,` — v is an array of DPSS windows shaped (Kmax, N) e are the eigenvalues

### `tapered_spectra`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/spectral/tapered_spectra.py#L574)

```python
tapered_spectra(s, tapers, NFFT=None, low_bias=True)
```

Compute the tapered spectra of the rows of s.

**Parameters:**

- **s** (`(ndarray, (n_arr, n_pts))`) — An array whose rows are timeseries.
- **tapers** (`ndarray or container`) — Either the precomputed DPSS tapers, or the pair of parameters (NW, K) needed to compute K tapers of length n_pts.
- **NFFT** (`int`, default: `None`) — Number of FFT bins to compute
- **low_bias** (`Boolean`, default: `True`) — If compute DPSS, automatically select tapers corresponding to > 90% energy concentration.

**Returns:**

- **t_spectra** `(ndarray, shaped(n_arr, K, NFFT))` — The FFT of the tapered sequences in s. First dimension is squeezed out if n_arr is 1.
- **eigvals** `ndarray` — The eigenvalues are also returned if DPSS are calculated here.

### `jackknifed_sdf_variance`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/spectral/tapered_spectra.py#L644)

```python
jackknifed_sdf_variance(yk, eigvals, sides='onesided', adaptive=True)
```

Returns the variance of the log-sdf estimated through jack-knifing
a group of independent sdf estimates.

**Parameters:**

- **yk** (`ndarray(K, L)`) — The K DFTs of the tapered sequences
- **eigvals** (`ndarray(K)`) — The eigenvalues corresponding to the K DPSS tapers
- **sides** (`str`, default: `'onesided'`) — Compute the jackknife pseudovalues over as one-sided or two-sided spectra
- **adpative** (`bool`) — Compute the adaptive weighting for each jackknife pseudovalue

**Returns:**

- **var** `The estimate for log-sdf variance` — 

### `multitaper`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/spectral/tapered_spectra.py#L721)

```python
multitaper(s, fs=2 * np.pi, NW=None, BW=None, adaptive=False, jackknife=True, low_bias=True, sides='default', NFFT=None, out_type: Literal['density', 'spectrum'] = 'density')
```

Returns an estimate of the PSD function of s using the multitaper
method. If the NW product, or the BW and fs in Hz are not specified
by the user, a bandwidth of 4 times the fundamental frequency,
corresponding to NW = 4 will be used.

**Parameters:**

- **s** (`ndarray`) — An array of sampled random processes, where the time axis is assumed to be on the last axis
- **fs** (`float`, default: `2 * np.pi`) — Sampling rate of the signal
- **NW** (`float`, default: `None`) — The normalized half-bandwidth of the data tapers, indicating a multiple of the fundamental frequency of the DFT (fs/N). Common choices are n/2, for n >= 4. This parameter is unitless and more MATLAB compatible. As an alternative, set the BW parameter in Hz. See Notes on bandwidth.
- **BW** (`float`, default: `None`) — The sampling-relative bandwidth of the data tapers, in Hz.
- **adaptive** (`True / False`, default: `True/False`) — Use an adaptive weighting routine to combine the PSD estimates of different tapers.
- **jackknife** (`True / False`, default: `True/False`) — Use the jackknife method to make an estimate of the PSD variance at each point.
- **low_bias** (`True / False`, default: `True/False`) — Rather than use 2NW tapers, only use the tapers that have better than 90% spectral concentration within the bandwidth (still using a maximum of 2NW tapers)
- **sides** (`str(optional)[default | onesided | twosided]`, default: `'default'`) — This determines which sides of the spectrum to return. For complex-valued inputs, the default is two-sided, for real-valued inputs, default is one-sided Indicates whether to return a one-sided or two-sided

**Returns:**

- `(freqs, psd_est, var_or_nu) : ndarrays` — The first two arrays are the frequency points vector and the estimated PSD. The last returned array differs depending on whether the jackknife was used. It is either * The jackknife estimated variance of the log-psd, OR * The degrees of freedom in a chi2 model of how the estimated PSD is distributed about the true log-PSD (this is either 2*floor(2*NW), or calculated from adaptive weights)
