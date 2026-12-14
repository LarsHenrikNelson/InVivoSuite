# `invivosuite.utils.testing`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/utils/testing.py)

Synthetic recording builders shared by the test suite and the docs.

Everything here is plain NumPy plus the package's own HDF5 writer, so the
synthetic data used by the pytest fixtures (``tests/conftest.py`` wraps these
builders) and the documentation quickstarts comes from one single source of
truth: `invivosuite.functions.simulation.laminar_sim`.

No pytest import on purpose — these functions must work outside a test run.

## Functions

### `build_synthetic_dataset`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/utils/testing.py#L35)

```python
build_synthetic_dataset() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]
```

Contaminated wideband recording with injected spikes + bookkeeping.

**Returns:**

- `(acqs, spike_times, spike_clusters, amplitudes, templates) :` — ``acqs`` int16 (n_chans, n_samples); ``spike_times`` zero-based sample indices; ``templates`` (n_templates, 82, n_chans) — one template per cluster, matching ``spike_clusters``.

### `write_synthetic_files`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/utils/testing.py#L85)

```python
write_synthetic_files(hdf5_path: str | Path, ks_dir: str | Path, dataset: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]) -> tuple[Path, Path]
```

Create the synthetic HDF5 recording + fake Kilosort directory.

The HDF5 is written through ``AcqManager.create_hdf5_file`` (single-shot
path) with an identity channel map, matching the historical fixture.

### `write_synthetic_files_streaming`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/utils/testing.py#L115)

```python
write_synthetic_files_streaming(hdf5_path: str | Path, ks_dir: str | Path, dataset: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]) -> tuple[Path, Path, np.ndarray]
```

Create the synthetic recording through the streaming creation path,
with two analog-input (AI) channels — sine waves as recorded from
optogenetic stimulus drives — plus the fake Kilosort directory.

**Returns:**

- `(hdf5_path, ks_dir, ais) :` — ``ais`` is the int16 (n_ai, n_samples) AI matrix written to the file.
