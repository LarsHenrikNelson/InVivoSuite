# `invivosuite.functions.lfp_functions.phase_discontinuity`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/lfp_functions/phase_discontinuity.py)

## Functions

### `stepped_cwt_cohy`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/lfp_functions/phase_discontinuity.py#L8)

```python
stepped_cwt_cohy(cwt: np.ndarray, size: int)
```

### `phase_discontinuity_index`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/lfp_functions/phase_discontinuity.py#L32)

```python
phase_discontinuity_index(cwt: np.ndarray, freqs: np.ndarray, freq_dict: dict[str, Union[tuple[int, int], tuple[float, float]]], size: int = 5000, tol: float = 0.01, bw_method: Literal['ISJ', 'silverman', 'scott'] = 'ISJ') -> dict[str, float]
```
