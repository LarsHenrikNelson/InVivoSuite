# `invivosuite.acq.sorting`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/sorting.py)

Format-neutral container and loaders for spike-sorted output.

`SpkData` is the contract between a spike sorter and the analysis classes:
`SpkManager` holds exactly these arrays as attributes. `KilosortLoader`
ingests a Kilosort output directory (preserving all historical side effects,
like auto-creating `accepted_units.npy`); an NWB `Units` loader will produce
the same container later (see `roadmap/nwb-support.md`).

Spike times are sample indices into the wideband recording (0-based).

## Classes

### `SpkData`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/sorting.py#L22)

```python
SpkData(spike_times: np.ndarray, spike_clusters: np.ndarray, spike_templates: np.ndarray, templates: np.ndarray, amplitudes: np.ndarray, waveforms: np.ndarray, accepted_units: np.ndarray, celltypes: list) -> None
```

Sorted-spike arrays, one value per loaded file.

### `KilosortLoader`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/sorting.py#L36)

```python
KilosortLoader(directory: str | Path, callback=print)
```

Loads Kilosort output files from a directory into `SpkData`.

#### `KilosortLoader.load`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/sorting.py#L43)

```python
load(load_type: LoadType = 'r+', matlab_indexing: bool = False) -> SpkData
```

Load every Kilosort file, creating missing bookkeeping files.

**Parameters:**

- **load_type** (`LoadType`, default: `'r+'`) — ``np.load`` mmap mode, or ``"memory"`` to copy.
- **matlab_indexing** (`bool`, default: `False`) — Subtract 1 from spike times (MATLAB Kilosort output is 1-based; Kilosort 4 is already 0-based).

#### `KilosortLoader.load_templates`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/sorting.py#L73)

```python
load_templates(load_type: LoadType = 'r+')
```

#### `KilosortLoader.load_spike_templates`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/sorting.py#L81)

```python
load_spike_templates(load_type: LoadType = 'r+')
```

#### `KilosortLoader.load_spike_clusters`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/sorting.py#L100)

```python
load_spike_clusters(load_type: LoadType = 'r+')
```

#### `KilosortLoader.load_spike_times`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/sorting.py#L107)

```python
load_spike_times(matlab_indexing: bool = False)
```

#### `KilosortLoader.load_amplitudes`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/sorting.py#L123)

```python
load_amplitudes(load_type: LoadType = 'r+')
```

#### `KilosortLoader.load_waveforms`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/sorting.py#L130)

```python
load_waveforms(load_type: LoadType = 'r+')
```

#### `KilosortLoader.load_accepted_units`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/sorting.py#L140)

```python
load_accepted_units(load_type: LoadType = 'r+', n_clusters: int = 0)
```

#### `KilosortLoader.load_celltypes`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/sorting.py#L160)

```python
load_celltypes(n_clusters: int = 0)
```

## Functions

### `remove_ks_file`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/sorting.py#L167)

```python
remove_ks_file(directory: str | Path, file_ending)
```

Send2Trash a Kilosort file so export methods can rewrite it.
