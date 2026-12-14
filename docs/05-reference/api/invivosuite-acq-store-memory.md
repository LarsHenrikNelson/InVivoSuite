# `invivosuite.acq.store.memory`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/store/memory.py)

Pure-NumPy in-memory store implementing both backend contracts.

Used by `tests/test_store_contract.py` to prove the analysis layer is
format-agnostic: the same manager battery must produce identical results on
`InMemoryStore` and `HDF5Store`. Also handy as a fast, disk-free backend for
tests of new analyses.

## Classes

### `InMemoryStore`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/store/memory.py#L14)

```python
InMemoryStore(acqs, coeffs=None, means=None, sample_rate=40000.0, wb_channels=None, units=None, timestamps=None, identifier='memory')
```

Recording + analysis state held entirely in NumPy arrays and dicts.

#### `InMemoryStore.read_raw`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/store/memory.py#L75)

```python
read_raw(channels, start=0, stop=None) -> np.ndarray
```

#### `InMemoryStore.conversion`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/store/memory.py#L84)

```python
conversion(channels)
```

#### `InMemoryStore.offset`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/store/memory.py#L91)

```python
offset(channels)
```

#### `InMemoryStore.compute_means`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/store/memory.py#L98)

```python
compute_means() -> None
```

#### `InMemoryStore.sample_rate`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/store/memory.py#L103)

```python
sample_rate(channel: int = 0)
```

#### `InMemoryStore.starting_time`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/store/memory.py#L106)

```python
starting_time(channel: int = 0)
```

#### `InMemoryStore.source_channel_ids`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/store/memory.py#L109)

```python
source_channel_ids() -> np.ndarray
```

#### `InMemoryStore.channel_units`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/store/memory.py#L112)

```python
channel_units(channel: int | None = None)
```

#### `InMemoryStore.list_probes`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/store/memory.py#L115)

```python
list_probes()
```

#### `InMemoryStore.probe_channels`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/store/memory.py#L118)

```python
probe_channels(probe: str) -> np.ndarray
```

#### `InMemoryStore.set_probe`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/store/memory.py#L123)

```python
set_probe(probe: str, channels) -> None
```

#### `InMemoryStore.virtual_ref`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/store/memory.py#L126)

```python
virtual_ref(ref_type: str, probe: str) -> np.ndarray
```

#### `InMemoryStore.set_virtual_ref`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/store/memory.py#L131)

```python
set_virtual_ref(ref_type: str, probe: str, trace) -> None
```

#### `InMemoryStore.get_window`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/store/memory.py#L138)

```python
get_window() -> tuple
```

#### `InMemoryStore.set_window`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/store/memory.py#L141)

```python
set_window(start, end) -> None
```

#### `InMemoryStore.get_namespace`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/store/memory.py#L144)

```python
get_namespace(name: str) -> dict | None
```

#### `InMemoryStore.set_namespace`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/store/memory.py#L149)

```python
set_namespace(name: str, mapping: dict) -> None
```

#### `InMemoryStore.get_value`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/store/memory.py#L152)

```python
get_value(name: str, key: str)
```

#### `InMemoryStore.set_value`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/store/memory.py#L159)

```python
set_value(name: str, key: str, value) -> None
```

#### `InMemoryStore.get_attrs`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/store/memory.py#L162)

```python
get_attrs(name: str) -> dict
```

#### `InMemoryStore.get_data`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/store/memory.py#L167)

```python
get_data(group: str, name: str) -> np.ndarray
```

#### `InMemoryStore.set_data`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/store/memory.py#L174)

```python
set_data(group: str, name: str, data) -> None
```
