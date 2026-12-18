# `invivosuite.functions.lfp_functions.cross_frequency_coupling`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/lfp_functions/cross_frequency_coupling.py)

## Functions

### `rand_cfc`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/lfp_functions/cross_frequency_coupling.py#L11)

```python
rand_cfc(phi: np.ndarray, amp: np.ndarray, steps: int, seed: int = 42)
```

### `cfc_pvalue`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/lfp_functions/cross_frequency_coupling.py#L19)

```python
cfc_pvalue(phi: np.ndarray, amp: np.ndarray, steps: int, iterations: int = 1000, seed: int = 42, parallel: bool = False, threads: int = -1)
```

### `modulation_index`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/lfp_functions/cross_frequency_coupling.py#L52)

```python
modulation_index(phi: np.ndarray, amp: np.ndarray, steps: int)
```
