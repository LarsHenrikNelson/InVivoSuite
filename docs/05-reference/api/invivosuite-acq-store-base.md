# `invivosuite.acq.store.base`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/store/base.py)

Storage-layer contracts for InVivoSuite recordings.

These abstract base classes are the seam between the analysis classes and the
file format. Everything above the store (windowing, scaling, referencing,
filtering, all analyses in the manager classes) must be expressible against
these two contracts alone; everything that talks to a concrete file format
lives in the implementations (`hdf5_store.py` today, `nwb_store.py` later).

Contract rules — these double as the implementation guide for new backends:

- Orientation: array reads return ``(n_channels, n_samples)`` (time on axis
  1) regardless of the on-disk layout. NWB ``ElectricalSeries`` is
  time-major; its backend must transpose on read.
- Raw reads are raw: `read_raw` returns uncalibrated counts as stored.
  Physical units are the caller's job:
  ``physical = raw * conversion(channels) + offset(channels)``. For the
  homebrew HDF5 format this is ``acqs * coeffs - means`` (so ``offset ==
  -means``); for NWB it is the series ``conversion`` / ``channel_conversion``
  / ``offset`` fields.
- Indices are absolute: `read_raw` indexes into the full recording. The
  analysis window (`start`/`end`) and its relative-index convention live in
  `AcqManager` (`_resolve_window`), never in a backend.
- `RecordingStore` is the recording itself plus its precomputed reference
  traces (``cmr``/``car``): recording-derived caches keyed by probe. Analysis
  settings and results (filters, spectral settings, bursts, CSD geometry, the
  analysis window, channel maps) go through `AnalysisState`, which a backend
  may persist in the recording file, in a sidecar file, or in NWB scratch
  space.
- Scalars written through `AnalysisState` round-trip as written. Callers
  currently encode missing values as the string sentinels ``"None"`` /
  ``"none"`` (a legacy HDF5-attribute limitation): the HDF5 backend encodes
  ``None`` on namespace writes and decodes both sentinels on namespace reads;
  the YAML backend stores ``None`` natively; other backends should do the
  same until the callers migrate.

## Classes

### `RecordingStore`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/store/base.py#L42)

Read/organization contract for a raw recording.

#### `RecordingStore.read_raw`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/store/base.py#L55)

```python
read_raw(channels: int | np.ndarray | None, start: int = 0, stop: int | None = None) -> np.ndarray
```

Raw, uncalibrated counts with shape ``(n_selected, stop - start)``.

**Parameters:**

- **channels** (`int | np.ndarray | None`) — Single channel index (returns one row), an array/tuple of channel indices (fancy-indexed in the given order), or None for all channels.
- **start** (`int`, default: `0`) — First sample (absolute, inclusive).
- **stop** (`int | None`, default: `None`) — Last sample (absolute, exclusive); None = end of recording.

#### `RecordingStore.conversion`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/store/base.py#L72)

```python
conversion(channels) -> np.ndarray
```

Multiplicative calibration per channel (homebrew: ``coeffs``).

A single integer channel returns a scalar; array/None selections
return arrays.

#### `RecordingStore.offset`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/store/base.py#L80)

```python
offset(channels) -> np.ndarray
```

Additive calibration per channel (homebrew: ``-means``).

#### `RecordingStore.compute_means`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/store/base.py#L84)

```python
compute_means() -> None
```

(Re)materialize the per-channel offset metadata.

Backends whose scaling is intrinsic to the file (e.g. NWB
conversion/offset fields) may implement this as a no-op.

#### `RecordingStore.sample_rate`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/store/base.py#L92)

```python
sample_rate(channel: int = 0) -> float
```

Wideband sample rate (Hz) of ``channel``.

#### `RecordingStore.starting_time`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/store/base.py#L96)

```python
starting_time(channel: int = 0) -> float
```

Time (seconds) of the first sample of ``channel``.

#### `RecordingStore.source_channel_ids`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/store/base.py#L100)

```python
source_channel_ids() -> np.ndarray
```

Acquisition-system channel ids behind each recording row.

Homebrew: the ``wb_channels`` dataset. NWB: electrode ids.

#### `RecordingStore.list_probes`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/store/base.py#L107)

```python
list_probes() -> list[str] | None
```

Probe names, or None when the recording defines none.

#### `RecordingStore.probe_channels`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/store/base.py#L111)

```python
probe_channels(probe: str) -> np.ndarray
```

``[chan0, chan1)`` channel-index range of ``probe``.

#### `RecordingStore.set_probe`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/store/base.py#L115)

```python
set_probe(probe: str, channels) -> None
```

Define/replace a probe's channel range.

#### `RecordingStore.virtual_ref`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/store/base.py#L119)

```python
virtual_ref(ref_type: str, probe: str) -> np.ndarray
```

Precomputed common reference trace (``cmr``/``car``) per probe.

#### `RecordingStore.set_virtual_ref`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/store/base.py#L123)

```python
set_virtual_ref(ref_type: str, probe: str, trace: np.ndarray) -> None
```

Store a computed reference trace.

### `AnalysisState`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/store/base.py#L128)

Persistence contract for analysis settings and results.

#### `AnalysisState.get_window`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/store/base.py#L131)

```python
get_window() -> tuple
```

Analysis window ``(start, end)`` in absolute samples.

#### `AnalysisState.set_window`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/store/base.py#L135)

```python
set_window(start: int, end: int) -> None
```

Set the analysis window in absolute samples.

#### `AnalysisState.get_namespace`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/store/base.py#L139)

```python
get_namespace(name: str) -> dict | None
```

All settings of a namespace (e.g. the ``"lfp"`` filter settings).

Returns None when the namespace does not exist. ``None`` values
round-trip (the HDF5 backend uses the ``"None"`` sentinel).

#### `AnalysisState.set_namespace`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/store/base.py#L147)

```python
set_namespace(name: str, mapping: dict) -> None
```

Write every key/value of ``mapping`` into the namespace.

#### `AnalysisState.get_value`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/store/base.py#L151)

```python
get_value(name: str, key: str)
```

Single setting value; KeyError when namespace or key is missing.

#### `AnalysisState.set_value`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/store/base.py#L155)

```python
set_value(name: str, key: str, value) -> None
```

Write a single setting value (stored exactly as given).

#### `AnalysisState.get_attrs`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/store/base.py#L159)

```python
get_attrs(name: str) -> dict
```

Raw namespace mapping, without sentinel decoding.

#### `AnalysisState.get_data`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/store/base.py#L163)

```python
get_data(group: str, name: str) -> np.ndarray
```

Dataset ``<group>/<name>`` (bursts, CSD geometry, freq bands...).

#### `AnalysisState.set_data`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/store/base.py#L167)

```python
set_data(group: str, name: str, data) -> None
```

Create/replace dataset ``<group>/<name>``.
