# `invivosuite.functions.analysis.wavemap`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/analysis/wavemap.py)

## Functions

### `best_resolution_bootstrap`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/analysis/wavemap.py#L10)

```python
best_resolution_bootstrap(templates: np.ndarray, resolution_min: float = 0.3, resolution_max: float = 1.5, resolution_iterations: int = 20, n_neighbors: int = 20, min_dist: float = 0.0, subset: float = 0.15, subset_iterations: int = 10, n_jobs: int = 1) -> tuple[np.ndarray, dict, dict]
```

### `wavemap`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/analysis/wavemap.py#L52)

```python
wavemap(templates, n_neighbors=20, min_dist=0.0, n_components=2, random_state=0, n_jobs=1, resolution=1.1, rescale_templates=True, multiplier=1000000.0, center_templates=True)
```
