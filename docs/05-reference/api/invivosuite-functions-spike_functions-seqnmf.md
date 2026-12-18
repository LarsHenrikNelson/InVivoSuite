# `invivosuite.functions.spike_functions.seqnmf`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/spike_functions/seqnmf.py)

## Functions

### `get_shapes`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/spike_functions/seqnmf.py#L14)

```python
get_shapes(W, H, force_full=False)
```

### `trim_shapes`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/spike_functions/seqnmf.py#L40)

```python
trim_shapes(W, H, N, K, L, T)
```

### `reconstruct`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/spike_functions/seqnmf.py#L44)

```python
reconstruct(W, H)
```

### `shift_factors`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/spike_functions/seqnmf.py#L58)

```python
shift_factors(W, H)
```

### `compute_loadings_percent_power`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/spike_functions/seqnmf.py#L86)

```python
compute_loadings_percent_power(V, W, H)
```

### `seqNMF`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/spike_functions/seqnmf.py#L109)

```python
seqNMF(X, K=10, L=100, Lambda=0.001, W_init=None, H_init=None, max_iter=100, tol=-np.inf, shift=True, sort_factors=True, lambda_L1W=0, lambda_L1H=0, lambda_OrthH=0, lambda_OrthW=0, M=None, use_W_update=True, W_fixed=False)
```

:W: N (features) by K (factors) by L (per-factor timepoints) tensor of factors
:H: K (factors) by T (timepoints) matrix of factor loadings (i.e. factor timecourses)
:cost: a vector of length (number-of-iterations + 1) containing the initial cost and cost after each update (i.e. the reconstruction error)
:loadings: the per-factor loadings-- i.e. the explanatory power of each individual factor
:power: the total power (across all factors) explained by the full reconstruction

**Parameters:**

- **X** — an N (features) by T (timepoints) data matrix to be factorized using seqNMF
- **K** (, default: `10`) — the (maximum) number of factors to search for; any unused factors will be set to all zeros
- **L** (, default: `100`) — the (maximum) number of timepoints to consider in each factor; any unused timepoints will be set to zeros
- **Lambda** (, default: `0.001`) — regularization parameter (default: 0.001)
- **W_init** (, default: `None`) — initial factors (if unspecified, use random initialization)
- **H_init** (, default: `None`) — initial per-timepoint factor loadings (if unspecified, initialize randomly)
- **plot_it** — if True, display progress in each update using a plot (default: False)
- **max_iter** (, default: `100`) — maximum number of iterations/updates
- **tol** (, default: `-np.inf`) — if cost is within tol of the average of the previous 5 updates, the algorithm will terminate (default: tol = -inf)
- **shift** (, default: `True`) — allow timepoint shifts in H
- **sort_factors** (, default: `True`) — sort factors by time
- **lambda_L1W** (, default: `0`) — regularization parameter for W (default: 0)
- **lambda_L1H** (, default: `0`) — regularization parameter for H (default: 0)
- **lambda_OrthH** (, default: `0`) — regularization parameter for H (default: 0)
- **lambda_OrthW** (, default: `0`) — regularization parameter for W (default: 0)
- **M** (, default: `None`) — binary mask of the same size as X, used to ignore a subset of the data during training (default: use all data)
- **use_W_update** (, default: `True`) — set to True for more accurate results; set to False for faster results (default: True)
- **W_fixed** (, default: `False`) — if true, fix factors (W), e.g. for cross validation (default: False)

**Returns:**

-
