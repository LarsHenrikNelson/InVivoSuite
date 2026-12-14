# `invivosuite.acq.store.hdf5_store`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/store/hdf5_store.py)

HDF5 backend for the homebrew InVivoSuite recording format.

This module (with the rest of ``invivosuite.acq.store``) is the only place in
the package that imports h5py or knows the on-disk schema. Schema of the
homebrew format:

- Root datasets: ``acqs`` (n_chans x n_samples int16), ``coeffs`` (per-channel
  scale), ``means`` (per-channel DC offset of ``acqs * coeffs``),
  ``sample_rate`` (per channel), ``timestamps`` (first-sample time per
  channel), ``units``, ``enabled``, ``wb_channels``.
- Root attrs: ``id``, ``start``/``end`` (the analysis window), plus arbitrary
  user metadata (``date``, ``sex``, ... written by setup scripts).
- Groups: ``probes/<name>`` = ``[chan0, chan1)`` ranges;
  ``channel_maps/<probe>``; ``cmr/<probe>`` and ``car/<probe>`` reference
  traces; ``spike``/``lfp`` filter settings as attrs; analysis groups
  (``lfp_bursts/<channel>``, ``freq_bands``, ``csd/<probe>``, spectral
  settings such as ``cwt``/``welch``, ``whitening_matrix/<probe>``, ``ai``).

Missing scalar settings are stored as the string sentinels ``"None"``
(legacy ``set_filter``) or ``"none"`` (legacy spectral settings); namespace
reads decode both back to ``None``.

Pure reads open the file in ``"r"`` mode so read-only recordings can be
analyzed; writes use ``"r+"``.

## Classes

### `HDF5Store`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/store/hdf5_store.py#L35)

```python
HDF5Store(file_path: str | Path)
```

``RecordingStore`` + ``AnalysisState`` for one homebrew HDF5 file.

The recording and the analysis state live in the same file (historical
behavior, preserved for existing recordings). Future backends may split
the two contracts (e.g. an NWB recording file plus a sidecar state file).

#### `HDF5Store.create`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/store/hdf5_store.py#L50)

```python
create(acqs, wb_channels, sample_rates=None, coeffs=None, timestamps=None, units=None, enabled=None, identifier='test', ai=None, n_samples: int | None = None)
```

Create the homebrew HDF5 recording on disk.

Two modes:

- Full-array (default): ``acqs`` is the complete
  ``(n_chans, n_samples)`` int16 matrix and every metadata dataset is
  written at once. ``ai`` optionally holds the analog-input channels
  as the legacy tuple ``(acq, fs, coeffs, units, timestamps)``.
- Streaming (``acqs=None``): only an empty ``(n_chans, n_samples)``
  ``acqs`` dataset (shaped from ``len(wb_channels)`` and
  ``n_samples``) is created, and channels are then filled one row at
  a time with `write_channel` / `write_ai_channel`, so peak memory is
  one channel instead of the whole recording. The per-channel
  metadata arrays are written afterwards via `set_recording_metadata`,
  and `compute_means` must be called once all rows are filled (it
  reads the finished data). ``ai`` must be ``None`` in this mode.

#### `HDF5Store.set_recording_metadata`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/store/hdf5_store.py#L116)

```python
set_recording_metadata(wb_channels, sample_rates, coeffs, timestamps, units, enabled) -> None
```

(Re)write the per-channel metadata root datasets.

Streaming creation fills the acquisition data before these arrays
are complete; this writes them once they are known (the homebrew
root datasets ``coeffs``, ``sample_rate``, ``timestamps``, ``units``,
``enabled`` and ``wb_channels``).

#### `HDF5Store.write_channel`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/store/hdf5_store.py#L145)

```python
write_channel(channel: int, data) -> None
```

Fill one wideband channel row of a streaming-created recording.

**Parameters:**

- **channel** (`int`) — Row index (below the preallocated channel count).
- **data** — 1-D array of exactly ``n_samples`` values (int16 counts).

#### `HDF5Store.write_ai_channel`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/store/hdf5_store.py#L162)

```python
write_ai_channel(ai_index: int, data, n_channels: int | None = None) -> None
```

Fill one analog-input channel row (streaming creation).

The ``ai/acq`` dataset is created by the first call, shaped
``(n_channels, len(data))`` — the first channel fixes the analog
sample count, which may differ from the wideband length. Later rows
must match that length; pad or truncate in the caller when a channel
differs.

#### `HDF5Store.set_ai_metadata`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/store/hdf5_store.py#L190)

```python
set_ai_metadata(fs, coeffs, units, timestamps, names=None) -> None
```

Write the analog-input (``ai``) metadata datasets.

Streaming creation writes the ``ai/acq`` rows via
`write_ai_channel`; this completes the group with the per-channel
sample rate, scaling, units, first-sample timestamps and source
channel names.

#### `HDF5Store.read_raw`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/store/hdf5_store.py#L219)

```python
read_raw(channels: int | np.ndarray | None, start: int = 0, stop: int | None = None) -> np.ndarray
```

#### `HDF5Store.conversion`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/store/hdf5_store.py#L235)

```python
conversion(channels)
```

#### `HDF5Store.offset`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/store/hdf5_store.py#L244)

```python
offset(channels)
```

#### `HDF5Store.compute_means`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/store/hdf5_store.py#L253)

```python
compute_means()
```

#### `HDF5Store.sample_rate`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/store/hdf5_store.py#L262)

```python
sample_rate(channel: int = 0)
```

#### `HDF5Store.starting_time`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/store/hdf5_store.py#L266)

```python
starting_time(channel: int = 0)
```

#### `HDF5Store.source_channel_ids`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/store/hdf5_store.py#L270)

```python
source_channel_ids() -> np.ndarray
```

#### `HDF5Store.channel_units`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/store/hdf5_store.py#L274)

```python
channel_units(channel: int | None = None)
```

Per-channel units (homebrew ``units`` dataset); backend extra.

#### `HDF5Store.list_probes`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/store/hdf5_store.py#L284)

```python
list_probes()
```

#### `HDF5Store.probe_channels`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/store/hdf5_store.py#L290)

```python
probe_channels(probe: str) -> np.ndarray
```

#### `HDF5Store.set_probe`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/store/hdf5_store.py#L298)

```python
set_probe(probe: str, channels) -> None
```

#### `HDF5Store.virtual_ref`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/store/hdf5_store.py#L301)

```python
virtual_ref(ref_type: str, probe: str) -> np.ndarray
```

#### `HDF5Store.set_virtual_ref`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/store/hdf5_store.py#L309)

```python
set_virtual_ref(ref_type: str, probe: str, trace) -> None
```

#### `HDF5Store.get_window`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/store/hdf5_store.py#L316)

```python
get_window() -> tuple
```

#### `HDF5Store.set_window`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/store/hdf5_store.py#L320)

```python
set_window(start, end) -> None
```

#### `HDF5Store.get_namespace`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/store/hdf5_store.py#L325)

```python
get_namespace(name: str) -> dict | None
```

#### `HDF5Store.set_namespace`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/store/hdf5_store.py#L335)

```python
set_namespace(name: str, mapping: dict) -> None
```

#### `HDF5Store.get_value`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/store/hdf5_store.py#L345)

```python
get_value(name: str, key: str)
```

#### `HDF5Store.set_value`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/store/hdf5_store.py#L353)

```python
set_value(name: str, key: str, value) -> None
```

#### `HDF5Store.get_attrs`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/store/hdf5_store.py#L358)

```python
get_attrs(name: str) -> dict
```

#### `HDF5Store.get_data`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/store/hdf5_store.py#L364)

```python
get_data(group: str, name: str) -> np.ndarray
```

#### `HDF5Store.set_data`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/store/hdf5_store.py#L372)

```python
set_data(group: str, name: str, data) -> None
```

#### `HDF5Store.group_names`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/store/hdf5_store.py#L384)

```python
group_names()
```

#### `HDF5Store.child_names`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/store/hdf5_store.py#L388)

```python
child_names(group: str)
```

Names of the datasets inside ``group`` ([] when absent).

#### `HDF5Store.set_file_attr`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/store/hdf5_store.py#L395)

```python
set_file_attr(attr, data)
```

#### `HDF5Store.get_file_attr`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/store/hdf5_store.py#L399)

```python
get_file_attr(attr: str)
```

#### `HDF5Store.set_file_dataset`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/store/hdf5_store.py#L405)

```python
set_file_dataset(name, data)
```

#### `HDF5Store.get_file_dataset`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/store/hdf5_store.py#L411)

```python
get_file_dataset(dataset: str, rows: int | tuple[int, int] | None = None, columns: int | tuple[int, int] | None = None)
```

#### `HDF5Store.set_grp_attr`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/store/hdf5_store.py#L422)

```python
set_grp_attr(grp_name, attr, data)
```

#### `HDF5Store.get_grp_attr`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/store/hdf5_store.py#L427)

```python
get_grp_attr(grp_name, name)
```

#### `HDF5Store.get_grp_attrs`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/store/hdf5_store.py#L435)

```python
get_grp_attrs(grp_name: str)
```

#### `HDF5Store.set_grp_dataset`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/store/hdf5_store.py#L443)

```python
set_grp_dataset(grp_name, name, data)
```

#### `HDF5Store.get_grp_dataset`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/store/hdf5_store.py#L446)

```python
get_grp_dataset(grp, dataset, rows: int | tuple[int, int] | None = None, columns: int | tuple[int, int] | None = None)
```
