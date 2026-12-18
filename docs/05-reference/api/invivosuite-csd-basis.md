# `invivosuite.csd.basis`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/csd/basis.py)

Basis source functions for the kCSD method (Jan et al. 2012).

Ported from Elephant's ``current_source_density_src/basis_functions.py``
(BSD-3-Clause), originally based on Grzegorz Parka's GSoC 2014 INFC/pykCSD,
by Michal Czerwinski and Chaitanya Chintaluri (Nencki Institute of
Experimental Biology, Warsaw).

Two source types are provided ('gauss' and 'step'); 'gauss_lim' is the
truncated gaussian. `basis_1D`/`basis_2D` map source-type names to functions.

## Functions

### `gauss`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/csd/basis.py#L27)

```python
gauss(d, stdev, dim)
```

Gaussian function normalized in `dim` dimensions.

**Parameters:**

- **d** (`float or np.ndarray`) — Distance (or array of distances) to the point of evaluation.
- **stdev** (`float`) — Standard deviation of the gaussian.
- **dim** (`int`) — Dimensionality of the normalization.

### `step_1D`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/csd/basis.py#L42)

```python
step_1D(d, R)
```

Normalized 1D step function: (d <= R) / R.

### `gauss_1D`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/csd/basis.py#L47)

```python
gauss_1D(d, three_stdev)
```

Normalized gaussian 1D scale function, parameterized by 3 * stdev.

### `gauss_lim_1D`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/csd/basis.py#L53)

```python
gauss_lim_1D(d, three_stdev)
```

Gaussian 1D function cut off after 3 standard deviations.

### `step_2D`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/csd/basis.py#L58)

```python
step_2D(d, R)
```

Normalized 2D step function: (d <= R) / (pi R^2).

### `gauss_2D`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/csd/basis.py#L63)

```python
gauss_2D(d, three_stdev)
```

Normalized gaussian 2D scale function, parameterized by 3 * stdev.

### `gauss_lim_2D`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/csd/basis.py#L69)

```python
gauss_lim_2D(d, three_stdev)
```

Gaussian 2D function cut off after 3 standard deviations.
