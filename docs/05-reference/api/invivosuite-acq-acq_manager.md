# `invivosuite.acq.acq_manager`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/acq_manager.py)

Session layer for InVivoSuite recordings.

`AcqManager` orchestrates data extraction on top of a pluggable storage
backend: analysis-window resolution, per-channel scaling/centering, common
referencing, filtering and downsampling. It contains no format-specific code
— all persistence goes through the `RecordingStore`/`AnalysisState` contracts
in `invivosuite.acq.store` (homebrew HDF5 today, NWB later), so the analysis
classes derived from it (`SpkManager`, `LFPManager`, `SpkLFPManager`) are
format-agnostic by construction.

Window convention: `start`/`end` method arguments are RELATIVE to the
analysis window stored with the recording (`self.start`/`self.end`);
`_resolve_window` is the single place that maps them to absolute sample
indices for the store. The store itself only ever sees absolute indices.

## Classes

### `AcqManager`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/acq_manager.py#L39)

```python
AcqManager(file_path: str | Path, state: AnalysisState | Literal['hdf5', 'yaml'] | None = None)
```

Base manager: extraction orchestration over a storage backend.

Bind the manager to a homebrew HDF5 recording.

**Parameters:**

- **file_path** (`str | Path`) — Path to the recording file.
- **state** (`AnalysisState | Literal['hdf5', 'yaml'] | None`, default: `None`) — Analysis-state backend. ``"hdf5"`` (default) keeps settings inside the recording file (historical behavior); ``"yaml"`` uses a human-readable sidecar ``<recording>.invivo.yaml``, adopting legacy in-file settings on first open; or pass any `AnalysisState` instance.

#### `AcqManager.from_store`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/acq_manager.py#L81)

```python
from_store(store: RecordingStore, state: AnalysisState | None = None) -> AcqManager
```

Build a manager on an existing store backend (no file binding).

**Parameters:**

- **store** (`RecordingStore`) — A `RecordingStore` implementation (e.g. `InMemoryStore`).
- **state** (`AnalysisState | None`, default: `None`) — Optional separate `AnalysisState`; defaults to ``store`` when it implements both contracts.

#### `AcqManager.index_to_time`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/acq_manager.py#L134)

```python
index_to_time(index, fs, output_type: Literal['sample', 'ms', 'sec'])
```

#### `AcqManager.probe_channels`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/acq_manager.py#L148)

```python
probe_channels(probe: str) -> np.ndarray
```

``[chan0, chan1)`` channel-index range of ``probe``.

#### `AcqManager.channel_map`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/acq_manager.py#L152)

```python
channel_map(probe: str) -> np.ndarray
```

Channel remap array of ``probe`` (analysis state).

#### `AcqManager.sample_rate`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/acq_manager.py#L156)

```python
sample_rate(channel: int = 0) -> float
```

Wideband sample rate (Hz) of ``channel``.

#### `AcqManager.virtual_ref`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/acq_manager.py#L160)

```python
virtual_ref(ref_type: RefType, probe: str) -> np.ndarray
```

Precomputed ``cmr``/``car`` reference trace of ``probe``.

#### `AcqManager.set_filter`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/acq_manager.py#L168)

```python
set_filter(acq_type: Literal['spike', 'lfp'], filter_type: Filters = 'butterworth_zero', order: int | None = None, highpass: float | None = None, high_width: float | None = None, lowpass: float | None = None, low_width: float | None = None, window: Windows = 'hann', polyorder: int | None = 0, sample_rate: float = 40000, up_sample=3, notch_filter: bool = False, notch_freq: float = 60.0, notch_q: float = 30.0)
```

#### `AcqManager.get_filter`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/acq_manager.py#L202)

```python
get_filter(acq_type: Literal['spike', 'lfp'])
```

#### `AcqManager.compute_means`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/acq_manager.py#L218)

```python
compute_means()
```

#### `AcqManager.compute_virtual_ref`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/acq_manager.py#L221)

```python
compute_virtual_ref(ref_type: Literal['cmr', 'car'] = 'cmr', probe: str = 'all', bin_size: int = 0)
```

#### `AcqManager.compute_whitening_matrix`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/acq_manager.py#L265)

```python
compute_whitening_matrix(neighbors: int, probe: str = 'all', acq_type: Literal['spike', 'lfp'] = 'spike', ref_type: Literal['none', 'cmr', 'car'] = 'cmr', ref_probe: str = 'all', map_channel: bool = True)
```

#### `AcqManager.acq`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/acq_manager.py#L317)

```python
acq(channel: int, acq_type: Literal['spike', 'lfp', 'wideband'], ref_type: Literal['none', 'cmr', 'car'] = 'cmr', ref_probe: str = 'all', map_channel: bool = False, probe: str = 'all', start: int = 0, end: int = 0)
```

#### `AcqManager.multichan_acq`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/acq_manager.py#L368)

```python
multichan_acq(acq_type: Literal['spike', 'lfp', 'wideband'], channels: ArrayLike | int | None = None, average: None | Callable = None, ref_type: RefType = 'cmr', ref_probe: str = 'all', map_channel: bool = False, probe: str = 'all', whiten: bool = False, start: int = 0, end: int = 0)
```

#### `AcqManager.avg_acq`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/acq_manager.py#L432)

```python
avg_acq(acq_type: Literal['spike', 'lfp', 'wideband'], channels: np.ndarray | list | None = None, average: Callable = np.mean, ref_type: RefType = 'cmr', ref_probe: str = 'all', map_channel: bool = False, probe: str = 'all', chunk_size=0, start: int = 0, end: int = 0)
```

#### `AcqManager.envelope`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/acq_manager.py#L498)

```python
envelope(acq: np.ndarray, interp: bool = True)
```

#### `AcqManager.set_channel_map_from_file`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/acq_manager.py#L506)

```python
set_channel_map_from_file(map_path: str | Path, probe: str = 'None')
```

Set the probe channel map from a .csv or .txt file. Excel files are not accepted. The channel map must be a single row or column of numbers.

**Parameters:**

- **map_path** (`str | Path`) — File name to read.
- **probe** (`str`, default: `'None'`) — Name of the probe. Defaults to "None".

**Raises:**

- `NotImplementedError` — .xlsx files are not supported.
- `NotImplementedError` — File type not recognized.
- `ValueError` — Channel contains more than one column or one row.

#### `AcqManager.set_channel_map_from_array`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/acq_manager.py#L535)

```python
set_channel_map_from_array(chan_map, probe: str = 'None')
```

#### `AcqManager.set_channel_map`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/acq_manager.py#L542)

```python
set_channel_map(chan_map: str | Path | np.ndarray, probe: str = 'None')
```

Set the probe channel map from a .csv or .txt file. Excel files are not accepted. The channel map must be a single row or column of numbers.

**Parameters:**

- **chan_map** (`str | Path | np.ndarray`) — Filename, Path or np.ndarray containing channel map.
- **probe** (`str`, default: `'None'`) — Name of the probe. Defaults to "None".

**Raises:**

- `ValueError` — _description_

#### `AcqManager.get_mapped_channel`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/acq_manager.py#L561)

```python
get_mapped_channel(channel: int, probe: str = 'none', map_channel: bool = False)
```

#### `AcqManager.save_kilosort_bin`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/acq_manager.py#L575)

```python
save_kilosort_bin(probe: str | None = None, chunk_size: int | None = None, save_path: str | Path = '')
```

#### `AcqManager.export_nwb`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/acq_manager.py#L615)

```python
export_nwb(nwb_path: str | Path | None = None, **kwargs) -> Path
```

Write this recording to an NWB file (see `export_nwb`).

Thin convenience wrapper: the wideband channels, probes and
analog-input (``ai``) channels of this recording are converted;
analysis settings are not included. Data is streamed block-by-block,
so peak memory is one block of samples. Keyword arguments (e.g.
``overwrite``, ``block_samples``, ``subject_id``) pass through to
the store-level implementation.

#### `AcqManager.set_start`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/acq_manager.py#L627)

```python
set_start(start: int = 0)
```

Set the start of the analysis window in samples.

**Parameters:**

- **start** (`int`, default: `0`) — Sample to start the analysis window. Defaults to 0.

#### `AcqManager.set_end`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/acq_manager.py#L637)

```python
set_end(end: int)
```

Set the end of the analysis window in samples.

**Parameters:**

- **end** (`int`) — Sample to end the analysis window.

**Raises:**

- `ValueError` — If ``end`` exceeds the recording length.

#### `AcqManager.set_probe`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/acq_manager.py#L654)

```python
set_probe(probe: str, array: np.ndarray | list)
```

#### `AcqManager.set_callback`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/acq_manager.py#L657)

```python
set_callback(callback: Callable)
```

#### `AcqManager.close`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/acq_manager.py#L660)

```python
close()
```

No-op retained for API compatibility.

All store access opens the file through context managers which flush
and close on exit, so there is nothing to release explicitly. Call
sites such as ``create_hdf5_file`` historically expected an explicit
close.

#### `AcqManager.create_hdf5_file`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/acq_manager.py#L674)

```python
create_hdf5_file(acqs, wb_channels, sample_rates, coeffs, timestamps, units, enabled, identifier='test', ai=None)
```

Deprecated thin wrapper over `HDF5Store.create` (kept for
existing scripts and fixtures).

#### `AcqManager.get_groups`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/acq_manager.py#L704)

```python
get_groups()
```

Deprecated: list root groups via the HDF5 backend.

#### `AcqManager.set_file_attr`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/acq_manager.py#L708)

```python
set_file_attr(attr, data)
```

Deprecated HDF5 escape hatch; use the store/state contracts.

#### `AcqManager.get_file_attr`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/acq_manager.py#L712)

```python
get_file_attr(attr: str)
```

Deprecated HDF5 escape hatch; use the store/state contracts.

#### `AcqManager.set_file_dataset`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/acq_manager.py#L716)

```python
set_file_dataset(name, data)
```

Deprecated HDF5 escape hatch; use the store/state contracts.

#### `AcqManager.get_file_dataset`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/acq_manager.py#L720)

```python
get_file_dataset(dataset: str, rows: int | tuple[int, int] | None = None, columns: int | tuple[int, int] | None = None)
```

Deprecated HDF5 escape hatch; prefer `sample_rate` and friends.

#### `AcqManager.set_grp_attr`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/acq_manager.py#L729)

```python
set_grp_attr(grp_name, attr, data)
```

Deprecated HDF5 escape hatch; use `AnalysisState.set_value`.

#### `AcqManager.get_grp_attr`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/acq_manager.py#L733)

```python
get_grp_attr(grp_name, name)
```

Deprecated HDF5 escape hatch; use `AnalysisState.get_value`.

#### `AcqManager.get_grp_attrs`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/acq_manager.py#L737)

```python
get_grp_attrs(grp_name: str)
```

Deprecated HDF5 escape hatch; use `AnalysisState.get_attrs`.

#### `AcqManager.set_grp_dataset`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/acq_manager.py#L741)

```python
set_grp_dataset(grp_name, name, data)
```

Deprecated HDF5 escape hatch; use `AnalysisState.set_data`.

#### `AcqManager.get_grp_dataset`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/acq_manager.py#L745)

```python
get_grp_dataset(grp, dataset, rows: int | tuple[int, int] | None = None, columns: int | tuple[int, int] | None = None)
```

Deprecated HDF5 escape hatch; use `AnalysisState.get_data`.
