# `invivosuite.spectral.superlets`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/spectral/superlets.py)

## Classes

### `SuperletTransform`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/spectral/superlets.py#L82)

```python
SuperletTransform(inputSize, samplingRate, frequencyRange, frequencyBins, baseCycles, superletOrders, frequencies=None)
```

Class used to compute the Superlet Transform of input data.

Initialize the superlet transform.
Arguments:
    inputSize: size of the input in samples
    samplingRate: the sampling rate of the input signal in Hz
    frequencyRange: tuplet of ascending frequency points, in Hz
    frequencyBins: number of frequency bins to sample in the interval frequencyRange
    baseCycles: number of cycles of the smallest wavelet (c1 in the paper)
    superletOrders: a tuple containing the range of superlet orders, linearly distributed along frequencyRange
    frequencies: specific list of frequencies - can be provided in stead of frequencyRange (it is ignored in this case)

#### `SuperletTransform.clear`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/spectral/superlets.py#L146)

```python
clear()
```

Clear the transform.

#### `SuperletTransform.transform`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/spectral/superlets.py#L158)

```python
transform(inputData)
```

Apply the transform to a buffer or list of buffers.

#### `SuperletTransform.transformOne`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/spectral/superlets.py#L190)

```python
transformOne(inputData, accumulator)
```

mata

### `MorletSL`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/spectral/superlets.py#L461)

```python
MorletSL(c_i=3, k_sd=5)
```

The Morlet formulation according to
Moca et al. shifts the admissability criterion from
the central frequency to the number of cycles c_i
within the Gaussian envelope which has a constant
standard deviation of k_sd.

#### `MorletSL.time`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/spectral/superlets.py#L476)

```python
time(t, s=1.0)
```

Complext Morlet wavelet in the SL formulation.

**Parameters:**

- **t** (`float`) — Time. If s is not specified, this can be used as the non-dimensional time t/s.
- **s** (`float`, default: `1.0`) — Scaling factor. Default is 1.

**Returns:**

- **out** `complex` — Value of the Morlet wavelet at the given time

## Functions

### `morlet`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/spectral/superlets.py#L51)

```python
morlet(fc, nc, fs, sigma=2.5, gauss_sd=6.0)
```

Create an analytic Morlet wavelet.
Arguments:
    fc - center frequency in Hz
    nc - number of cycles
    fs - sampling rate in Hz

### `fractional`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/spectral/superlets.py#L75)

```python
fractional(x)
```

Get the fractional part of the scalar value x.

### `superlets`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/spectral/superlets.py#L237)

```python
superlets(data, fs, foi, c1, ord)
```

Perform fractional adaptive superlet transform (FASLT) on a list of trials.
Arguments:
    data: a numpy array of data. The rightmost dimension of the data is the trial size. The result will be the average over all the spectra.
    fs: the sampling rate in Hz
    foi: list of frequencies of interest
    c1: base number of cycles parameter
    ord: the order (for SLT) or order range (for FASLT), spanned across the frequencies of interest
Returns: a matrix containing the average superlet spectrum

### `superlet`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/spectral/superlets.py#L290)

```python
superlet(data_arr, samplerate, scales, order_max, order_min=1, c_1=3, adaptive=False)
```

Performs Superlet Transform (SLT) according to Moca et al. [1]_
Both multiplicative SLT and fractional adaptive SLT are available.
The former is recommended for a narrow frequency band of interest,
whereas the  is better suited for the analysis of a broad range
of frequencies.

A superlet (SL) is a set of Morlet wavelets with increasing number
of cycles within the Gaussian envelope. Hence the bandwith
is constrained more and more with more cycles yielding a sharper
frequency resolution. Complementary the low cycle numbers will give a
high time resolution. The SLT then is the geometric mean
of the set of individual wavelet transforms, combining both wide
and narrow-bandwidth wavelets into a super-resolution estimate.

**Parameters:**

- **data_arr** (`nD :class:`numpy.ndarray``) — Uniformly sampled time-series data The 1st dimension is interpreted as the time axis
- **samplerate** (`float`) — Samplerate of the time-series in Hz
- **scales** (`1D :class:`numpy.ndarray``) — Set of scales to use in wavelet transform. Note that for the SL Morlet the relationship between scale and frequency simply is s(f) = 1/(2*pi*f) Need to be ordered high to low for `adaptive=True`
- **order_max** (`int`) — Maximal order of the superlet set. Controls the maximum number of cycles within a SL together with the `c_1` parameter: c_max = c_1 * order_max
- **order_min** (`Minimal order of the superlet set. Controls`, default: `1`) — the minimal number of cycles within a SL together with the `c_1` parameter: c_min = c_1 * order_min Note that for admissability reasons c_min should be at least 3!
- **c_1** (`int`, default: `3`) — Number of cycles of the base Morlet wavelet. If set to lower than 3 increase `order_min` as to never have less than 3 cycles in a wavelet!
- **adaptive** (`bool`, default: `False`) — Wether to perform multiplicative SLT or fractional adaptive SLT. If set to True, the order of the wavelet set will increase linearly with the frequencies of interest from `order_min` to `order_max`. If set to False the same SL will be used for all frequencies.

**Returns:**

- **gmean_spec** `:class:`numpy.ndarray`` — Complex time-frequency representation of the input data. Shape is (len(scales), data_arr.shape[0], data_arr.shape[1]).

### `multiplicativeSLT`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/spectral/superlets.py#L372)

```python
multiplicativeSLT(data_arr, samplerate, scales, order_max, order_min=1, c_1=3)
```

### `FASLT`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/spectral/superlets.py#L391)

```python
FASLT(data_arr, samplerate, scales, order_max, order_min=1, c_1=3)
```

Fractional adaptive SL transform

For non-integer orders fractional SLTs are
calculated in the interval [order, order+1) via:

R(o_f) = R_1 * R_2 * ... * R_i * R_i+1 ** alpha
with o_f = o_i + alpha

### `fourier_period`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/spectral/superlets.py#L506)

```python
fourier_period(scale)
```

This is the approximate Morlet fourier period
as used in the source publication of Moca et al. 2021

Note that w0 (central frequency) is always 1 in this
Morlet formulation, hence the scales are not compatible
to the standard Wavelet definitions!

### `scale_from_period`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/spectral/superlets.py#L519)

```python
scale_from_period(period)
```

### `cwtSL`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/spectral/superlets.py#L523)

```python
cwtSL(data, wavelet, scales, dt)
```

The continuous Wavelet transform specifically
for Morlets with the Superlet formulation
of Moca et al. 2021.

- Morlet support gets adjusted by number of cycles
- normalisation is with 1/(scale * 4pi)
- this way the norm of the spectrum (modulus)
  at the corresponding harmonic frequency is the
  harmonic signal's amplitude

Notes
-----

The time axis is expected to be along the 1st dimension.

### `compute_adaptive_order`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/spectral/superlets.py#L577)

```python
compute_adaptive_order(freq, order_min, order_max)
```

Computes the superlet order for a given frequency of interest
for the fractional adaptive SLT (FASLT) according to
equation 7 of Moca et al. 2021.

This is a simple linear mapping between the minimal
and maximal order onto the respective minimal and maximal
frequencies.

Note that `freq` should be ordered low to high.
