# `invivosuite.utils.utility_funcs`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/utils/utility_funcs.py)

## Functions

### `split_at_zeros`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/utils/utility_funcs.py#L20)

```python
split_at_zeros(array)
```

### `expand_data`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/utils/utility_funcs.py#L34)

```python
expand_data(data: np.ndarray, counts: np.ndarray) -> np.ndarray
```

### `concatenate_dicts`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/utils/utility_funcs.py#L46)

```python
concatenate_dicts(data_list: list[dict]) -> dict
```

### `round_sig`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/utils/utility_funcs.py#L65)

```python
round_sig(x: float, sig=4)
```

### `tsv_row`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/utils/utility_funcs.py#L78)

```python
tsv_row(data: list | tuple)
```

### `save_tsv`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/utils/utility_funcs.py#L89)

```python
save_tsv(name: str | Path, data: dict, mode: str = 'w', encoding: str = 'utf-8')
```
