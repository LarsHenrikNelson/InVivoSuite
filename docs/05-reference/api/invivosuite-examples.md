# `invivosuite.examples`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/examples.py)

Example datasets for the documentation and worked examples.

The example recording (homebrew HDF5) and its Kilosort output are attached
to a GitHub release of this repository and fetched on demand with `pooch`
(download once, verify, cache). `pooch` is imported lazily so the base
package install stays lean.

Updating the dataset: run `tools/trim_recording.py` on the source recording,
attach the outputs to a new GitHub release, then bump `RELEASE_TAG` and fill
in the sha256 entries below. Until a data release is published the fetch
functions fail with a clear download error (checksums are then skipped, as
pooch logs a warning).

## Functions

### `data_dir`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/examples.py#L46)

```python
data_dir() -> Path
```

Local cache directory for example data.

Honors the ``INVIVOSUITE_DATA_DIR`` environment variable; defaults to
the operating system's cache location (e.g. ``~/.cache/invivosuite``).

### `fetch_recording`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/examples.py#L59)

```python
fetch_recording() -> Path
```

Download the example recording (homebrew HDF5) into the cache.

**Returns:**

- `Path to the local HDF5 file, ready for ``AcqManager(path)``.` — 

### `fetch_kilosort`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/examples.py#L77)

```python
fetch_kilosort() -> Path
```

Download the example Kilosort output (zipped release asset).

**Returns:**

- `Path to the extracted directory (``spike_times.npy``, ...), ready for` — 
- ```SpkManager.load_kilosort(path)``.` —
