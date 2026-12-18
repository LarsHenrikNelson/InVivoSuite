# `invivosuite.acq.store.yaml_store`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/store/yaml_store.py)

YAML sidecar backend for `AnalysisState`.

Stores analysis settings and results in a human-readable, diffable YAML file
next to the recording (``<recording>.invivo.yaml`` by default). This keeps
the recording file pristine (important for read-only/shared NWB files) and
makes the "who ran which settings" provenance record version-controllable and
backend neutral: the same YAML works for homebrew HDF5 and NWB recordings
alike.

File layout::

    format: invivosuite-state
    version: 1
    window:
      start: 0
      end: 160000
    settings:
      lfp:
        filter_type: butterworth_zero
        order: 4
        highpass: 0.5
        high_width: null
    data:
      csd:
        all: [0.0, 50.0, 100.0]
      lfp_bursts:
        '4': [[...], [...]]

Design notes:

- Scalars round-trip natively (ints, floats, bools, strings, None) — no
  sentinel strings, unlike the HDF5 attribute backend.
- Arrays are stored inline as nested lists and read back with
  ``np.asarray`` (ints/floats normalize to int64/float64). This is
  appropriate for analysis state (bursts, geometry, maps, matrices);
  recording-sized arrays (raw traces, virtual references) belong to the
  `RecordingStore`, never here. A warning fires above ~500k elements.
- Every write is a load-modify-atomic-replace cycle, so concurrent managers
  on one file are last-write-wins (coarser than HDF5, but predictable).
- `adopt_from` seeds a fresh YAML from an existing backend (the in-file
  state groups of a legacy homebrew HDF5 recording) so switching to YAML
  never loses the settings record; the legacy copies stay in place.

## Classes

### `YamlState`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/store/yaml_store.py#L82)

```python
YamlState(path: str | Path)
```

`AnalysisState` persisted as one human-readable YAML file.

#### `YamlState.exists`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/store/yaml_store.py#L113)

```python
exists() -> bool
```

#### `YamlState.get_window`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/store/yaml_store.py#L135)

```python
get_window() -> tuple
```

#### `YamlState.set_window`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/store/yaml_store.py#L142)

```python
set_window(start, end) -> None
```

#### `YamlState.get_namespace`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/store/yaml_store.py#L154)

```python
get_namespace(name: str) -> dict | None
```

#### `YamlState.set_namespace`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/store/yaml_store.py#L161)

```python
set_namespace(name: str, mapping: dict) -> None
```

#### `YamlState.get_value`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/store/yaml_store.py#L169)

```python
get_value(name: str, key: str)
```

#### `YamlState.set_value`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/store/yaml_store.py#L178)

```python
set_value(name: str, key: str, value) -> None
```

#### `YamlState.get_attrs`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/store/yaml_store.py#L184)

```python
get_attrs(name: str) -> dict
```

#### `YamlState.get_data`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/store/yaml_store.py#L195)

```python
get_data(group: str, name: str) -> np.ndarray
```

#### `YamlState.set_data`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/store/yaml_store.py#L204)

```python
set_data(group: str, name: str, data) -> None
```

#### `YamlState.adopt_from`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/store/yaml_store.py#L214)

```python
adopt_from(store) -> None
```

Seed this (fresh) YAML from an existing backend.

Copies the analysis window, every known settings namespace and every
known data group (see the class constants). Missing entries are
skipped; recording-side groups (probes, ``cmr``/``car``, ``ai``)
stay in the recording backend on purpose. The legacy copies are left
untouched, so nothing is ever lost by adopting.
