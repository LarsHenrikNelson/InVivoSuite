# `invivosuite.acq.lfp_manager`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/lfp_manager.py)

## Classes

### `LFPManager`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/lfp_manager.py#L16)

#### `LFPManager.set_cwt`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/lfp_manager.py#L17)

```python
set_cwt(f0: int = 1, f1: int = 110, fn: int = 200, scaling: Literal['log', 'linear'] = 'log', gauss_sd: float = 5.0, sigma: float = -1, n_cycles: float = 7.0, norm: bool = True, zero_mean: bool = True, imaginary: bool = False, dtype: Literal['complex64', 'complex128'] = 'complex64', nthreads: int = -1)
```

#### `LFPManager.set_spectrogram`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/lfp_manager.py#L48)

```python
set_spectrogram(nperseg: int = 2048, noverlap: int = 0, nfft: int = 2048, window=('tukey', 0.25), scaling: str = 'density')
```

#### `LFPManager.set_periodgram`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/lfp_manager.py#L65)

```python
set_periodgram(nfft: int = 2048, window=('tukey', 0.25), scaling: Literal['density', 'spectrum'] = 'density')
```

#### `LFPManager.set_multitaper`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/lfp_manager.py#L78)

```python
set_multitaper(NW: float = 2.5, BW: float | None = None, adaptive: bool = False, jackknife: bool = True, low_bias: bool = True, sides: str = 'default', NFFT: int | None = None)
```

#### `LFPManager.set_welch`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/lfp_manager.py#L99)

```python
set_welch(nperseg: int = 2048, noverlap: int = 0, nfft: int = 2048, window: str | tuple[str, float] = ('tukey', 0.25), scaling: str = 'density')
```

#### `LFPManager.set_spectral_settings`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/lfp_manager.py#L116)

```python
set_spectral_settings(pxx_type: Literal['cwt', 'periodogram', 'multitaper', 'welch', 'spectrogram'], **kwargs)
```

#### `LFPManager.get_spectral_settings`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/lfp_manager.py#L130)

```python
get_spectral_settings(pxx_type: str)
```

#### `LFPManager.pxx`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/lfp_manager.py#L146)

```python
pxx(channel: int, pxx_type: Literal['cwt', 'periodogram', 'multitaper', 'welch'], scaling: Literal['complex', 'amplitude', 'power', 'psd', 'asd'] = 'complex', ref_type: Literal['none', 'cmr', 'car'] = 'cmr', ref_probe: str = 'all', map_channel: bool = False, probe: str = 'all', start: int = 0, end: int = 0)
```

#### `LFPManager.sxx`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/lfp_manager.py#L218)

```python
sxx(channel: int, sxx_type: Literal['cwt', 'spectrogram'], scaling: Literal['complex', 'amplitude', 'power', 'psd', 'asd'] = 'complex', ref_type: Literal['none', 'cmr', 'car'] = 'cmr', ref_probe: str = 'all', map_channel: bool = False, probe: str = 'all', start: int = 0, end: int = 0)
```

#### `LFPManager.bosc_oscillation`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/lfp_manager.py#L281)

```python
bosc_oscillation(channel: int, freq_dict: dict[str, tuple[int, int] | tuple[float, float]], threshold_type: bosc.Ratio | bosc.Threshold | None = None, ref_type: Literal['none', 'cmr', 'car'] = 'cmr', ref_probe: str = 'all', map_channel: bool = False, probe: str = 'all', start: int = 0, end: int = 0)
```

#### `LFPManager.hilbert`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/lfp_manager.py#L302)

```python
hilbert(channel: int, ref_type: Literal['none', 'cmr', 'car'] = 'cmr', ref_probe: str = 'all', map_channel: bool = False, probe: str = 'all', filter_type: Filters = 'butterworth_zero', order: int | None = 4, highpass: float | None = None, high_width: float | None = None, lowpass: float | None = None, low_width: float | None = None, window: Windows = 'hann', polyorder: int | None = 0, resample_freq: float = 1000.0, up_sample=3, start: int = 0, end: int = 0)
```

#### `LFPManager.all_pxx`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/lfp_manager.py#L348)

```python
all_pxx(freq_dict: dict[str, tuple[int, int] | tuple[float, float]], pxx_type: Literal['cwt', 'periodogram', 'multitaper', 'welch'], ref_type: Literal['none', 'cmr', 'car'] = 'cmr', ref_probe: str = 'all', map_channel: bool = False, probe: str = 'all', start: int = 0, end: int = 0, log_transform=True, window_type: Literal['sum', 'mean'] = 'sum')
```

#### `LFPManager.calc_all_pdi`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/lfp_manager.py#L393)

```python
calc_all_pdi(freq_dict: dict[str, tuple[int, int] | tuple[float, float]], ref_type: Literal['none', 'cmr', 'car'] = 'cmr', ref_probe: str = 'all', map_channel: bool = False, size: int = 2000, probe: str = 'all', start: int = 0, end: int = 0)
```

#### `LFPManager.get_short_time_energy`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/lfp_manager.py#L434)

```python
get_short_time_energy(channel: int, ref_type: Literal['none', 'cmr', 'car'] = 'cmr', ref_probe: str = 'all', map_channel: bool = False, probe: str = 'all', window: signal_functions.Windows = 'hamming', wlen: float = 0.2, start: int = 0, end: int = 0)
```

This is a convience function to test out different short time energy settings
or get the short time energy of an specific acquisition.

**Parameters:**

- **acq** (`Union[None, np.ndarray]`) — Numpy array containing the acq.
- **channel** (`int | None`) — Acquistion number must be supplied as
- **window** (`str`, default: `'hamming'`) — _description_. Defaults to "hamming".
- **wlen** (`float`, default: `0.2`) — _description_. Defaults to 0.2.
- **fs** (`Union[float, int, None]`) — _description_. Defaults to None.
- **map_channel** (`bool`, default: `False`) — _description_. Defaults to None.

**Raises:**

- `AttributeError` — Raises error is acq or channel is not supplied.
- `AttributeError` — Raises error if fs is not supplied if an acq is supplied.

**Returns:**

- np.ndarray: The short time energy

#### `LFPManager.get_ste_baseline`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/lfp_manager.py#L482)

```python
get_ste_baseline(ste: np.ndarray, tol: float | None = None, method: Literal['spline', 'fixed', 'polynomial'] | None = None, deg: int | None = None, threshold: float | None = None)
```

#### `LFPManager.find_lfp_bursts`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/lfp_manager.py#L503)

```python
find_lfp_bursts(window: signal_functions.Windows = 'hamming', min_len: float = 0.2, max_len: float = 20.0, min_burst_int: float = 0.2, minimum_peaks: int = 5, wlen: float = 0.2, threshold: float = 10, pre: float = 3.0, post: float = 3.0, order: float = 0.1, method: Literal['spline', 'fixed', 'polynomial'] = 'spline', tol: float = 0.001, deg: int = 90, ref_type: Literal['cmr', 'car', 'none'] = 'cmr', start: int = 0, end: int = 0)
```

#### `LFPManager.get_lfp_burst_indexes`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/lfp_manager.py#L578)

```python
get_lfp_burst_indexes(channel: int, map_channel: bool = False, probe: str = 'none')
```

#### `LFPManager.get_burst_baseline`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/lfp_manager.py#L586)

```python
get_burst_baseline(channel: int, map_channel: bool = False, probe: str = 'none', start: int = 0, end: int = 0)
```

#### `LFPManager.lfp_burst_stats_channel`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/lfp_manager.py#L605)

```python
lfp_burst_stats_channel(channel: int, bands: dict[str, tuple[int, int] | tuple[float, float]], calc_average: bool = True, ref_type: Literal['none', 'cmr', 'car'] = 'cmr', ref_probe: str = 'all', map_channel=True, probe: str = 'all', start: int = 0, end: int = 0)
```

#### `LFPManager.lfp_burst_stats`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/lfp_manager.py#L654)

```python
lfp_burst_stats(bands: dict[str, tuple[int, int] | tuple[float, float]], calc_average: bool = True, map_channel: bool = False, probe: str = 'none')
```

#### `LFPManager.set_freq_bands`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/lfp_manager.py#L673)

```python
set_freq_bands(freq_dict)
```

#### `LFPManager.get_cwt_freq_bands`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/lfp_manager.py#L677)

```python
get_cwt_freq_bands(freq_bands: dict[str, list | np.ndarray | tuple], channel: int, ref_type: Literal['none', 'cmr', 'car'] = 'cmr', ref_probe: str = 'all', map_channel=True, probe: str = 'all', start: int = 0, end: int = 0) -> dict[str, np.ndarray]
```

#### `LFPManager.get_hilbert_freq_bands`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/lfp_manager.py#L706)

```python
get_hilbert_freq_bands(freq_bands: dict[str, list | np.ndarray | tuple], channel: int, ref_type: Literal['none', 'cmr', 'car'] = 'cmr', ref_probe: str = 'all', map_channel=True, probe: str = 'all', start: int = 0, end: int = 0) -> dict[str, np.ndarray]
```

#### `LFPManager.get_sxx_freq_bands`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/lfp_manager.py#L734)

```python
get_sxx_freq_bands(output_type: Literal['phase', 'power', 'frequency'], freq_bands: dict[str, list | np.ndarray | tuple], sxx_type: Literal['cwt', 'hilbert'], channel: int, ref_type: Literal['none', 'cmr', 'car'] = 'cmr', ref_probe: str = 'all', map_channel=True, probe: str = 'all', start: int = 0, end: int = 0) -> dict[str, np.ndarray]
```

#### `LFPManager.phase_changes`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/lfp_manager.py#L782)

```python
phase_changes(freq_bands: dict[str, list | np.ndarray | tuple], sxx_type: Literal['cwt', 'hilbert'], channel: int, ref_type: Literal['none', 'cmr', 'car'] = 'cmr', ref_probe: str = 'all', map_channel=True, probe: str = 'all', start: int = 0, end: int = 0)
```

#### `LFPManager.cross_freq_coupling`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/lfp_manager.py#L824)

```python
cross_freq_coupling(phase: tuple[int | float, int | float], power: tuple[int | float, int | float], steps: int = 50, ref_type: Literal['none', 'cmr', 'car'] = 'cmr', ref_probe: str = 'all', map_channel=True, probe: str = 'all', start: int = 0, end: int = 0)
```

#### `LFPManager.acq` *(inherited)*

```python
acq(channel: int, acq_type: Literal['spike', 'lfp', 'wideband'], ref_type: Literal['none', 'cmr', 'car'] = 'cmr', ref_probe: str = 'all', map_channel: bool = False, probe: str = 'all', start: int = 0, end: int = 0)
```

#### `LFPManager.avg_acq` *(inherited)*

```python
avg_acq(acq_type: Literal['spike', 'lfp', 'wideband'], channels: np.ndarray | list | None = None, average: Callable = np.mean, ref_type: RefType = 'cmr', ref_probe: str = 'all', map_channel: bool = False, probe: str = 'all', chunk_size=0, start: int = 0, end: int = 0)
```

#### `LFPManager.channel_map` *(inherited)*

```python
channel_map(probe: str)
```

Channel remap array of ``probe`` (analysis state).

#### `LFPManager.close` *(inherited)*

```python
close()
```

No-op retained for API compatibility.

All store access opens the file through context managers which flush
and close on exit, so there is nothing to release explicitly. Call
sites such as ``create_hdf5_file`` historically expected an explicit
close.

#### `LFPManager.compute_means` *(inherited)*

```python
compute_means()
```

#### `LFPManager.compute_virtual_ref` *(inherited)*

```python
compute_virtual_ref(ref_type: Literal['cmr', 'car'] = 'cmr', probe: str = 'all', bin_size: int = 0)
```

#### `LFPManager.compute_whitening_matrix` *(inherited)*

```python
compute_whitening_matrix(neighbors: int, probe: str = 'all', acq_type: Literal['spike', 'lfp'] = 'spike', ref_type: Literal['none', 'cmr', 'car'] = 'cmr', ref_probe: str = 'all', map_channel: bool = True)
```

#### `LFPManager.create_hdf5_file` *(inherited)*

```python
create_hdf5_file(acqs, wb_channels, sample_rates, coeffs, timestamps, units, enabled, identifier='test', ai=None)
```

Deprecated thin wrapper over `HDF5Store.create` (kept for
existing scripts and fixtures).

#### `LFPManager.envelope` *(inherited)*

```python
envelope(acq: np.ndarray, interp: bool = True)
```

#### `LFPManager.export_nwb` *(inherited)*

```python
export_nwb(nwb_path: str | Path | None = None, **kwargs)
```

Write this recording to an NWB file (see `export_nwb`).

Thin convenience wrapper: the wideband channels, probes and
analog-input (``ai``) channels of this recording are converted;
analysis settings are not included. Data is streamed block-by-block,
so peak memory is one block of samples. Keyword arguments (e.g.
``overwrite``, ``block_samples``, ``subject_id``) pass through to
the store-level implementation.

#### `LFPManager.from_store` *(inherited)*

```python
from_store(store: RecordingStore, state: AnalysisState | None = None)
```

Build a manager on an existing store backend (no file binding).

**Parameters:**

- **store** (`RecordingStore`) — A `RecordingStore` implementation (e.g. `InMemoryStore`).
- **state** (`AnalysisState | None`, default: `None`) — Optional separate `AnalysisState`; defaults to ``store`` when it implements both contracts.

#### `LFPManager.get_file_attr` *(inherited)*

```python
get_file_attr(attr: str)
```

Deprecated HDF5 escape hatch; use the store/state contracts.

#### `LFPManager.get_file_dataset` *(inherited)*

```python
get_file_dataset(dataset: str, rows: int | tuple[int, int] | None = None, columns: int | tuple[int, int] | None = None)
```

Deprecated HDF5 escape hatch; prefer `sample_rate` and friends.

#### `LFPManager.get_filter` *(inherited)*

```python
get_filter(acq_type: Literal['spike', 'lfp'])
```

#### `LFPManager.get_groups` *(inherited)*

```python
get_groups()
```

Deprecated: list root groups via the HDF5 backend.

#### `LFPManager.get_grp_attr` *(inherited)*

```python
get_grp_attr(grp_name, name)
```

Deprecated HDF5 escape hatch; use `AnalysisState.get_value`.

#### `LFPManager.get_grp_attrs` *(inherited)*

```python
get_grp_attrs(grp_name: str)
```

Deprecated HDF5 escape hatch; use `AnalysisState.get_attrs`.

#### `LFPManager.get_grp_dataset` *(inherited)*

```python
get_grp_dataset(grp, dataset, rows: int | tuple[int, int] | None = None, columns: int | tuple[int, int] | None = None)
```

Deprecated HDF5 escape hatch; use `AnalysisState.get_data`.

#### `LFPManager.get_mapped_channel` *(inherited)*

```python
get_mapped_channel(channel: int, probe: str = 'none', map_channel: bool = False)
```

#### `LFPManager.index_to_time` *(inherited)*

```python
index_to_time(index, fs, output_type: Literal['sample', 'ms', 'sec'])
```

#### `LFPManager.multichan_acq` *(inherited)*

```python
multichan_acq(acq_type: Literal['spike', 'lfp', 'wideband'], channels: ArrayLike | int | None = None, average: None | Callable = None, ref_type: RefType = 'cmr', ref_probe: str = 'all', map_channel: bool = False, probe: str = 'all', whiten: bool = False, start: int = 0, end: int = 0)
```

#### `LFPManager.probe_channels` *(inherited)*

```python
probe_channels(probe: str)
```

``[chan0, chan1)`` channel-index range of ``probe``.

#### `LFPManager.sample_rate` *(inherited)*

```python
sample_rate(channel: int = 0)
```

Wideband sample rate (Hz) of ``channel``.

#### `LFPManager.save_kilosort_bin` *(inherited)*

```python
save_kilosort_bin(probe: str | None = None, chunk_size: int | None = None, save_path: str | Path = '')
```

#### `LFPManager.set_callback` *(inherited)*

```python
set_callback(callback: Callable)
```

#### `LFPManager.set_channel_map` *(inherited)*

```python
set_channel_map(chan_map: str | Path | np.ndarray, probe: str = 'None')
```

Set the probe channel map from a .csv or .txt file. Excel files are not accepted. The channel map must be a single row or column of numbers.

**Parameters:**

- **chan_map** (`str | Path | np.ndarray`) — Filename, Path or np.ndarray containing channel map.
- **probe** (`str`, default: `'None'`) — Name of the probe. Defaults to "None".

**Raises:**

- `ValueError` — _description_

#### `LFPManager.set_channel_map_from_array` *(inherited)*

```python
set_channel_map_from_array(chan_map, probe: str = 'None')
```

#### `LFPManager.set_channel_map_from_file` *(inherited)*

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

#### `LFPManager.set_end` *(inherited)*

```python
set_end(end: int)
```

Set the end of the analysis window in samples.

**Parameters:**

- **end** (`int`) — Sample to end the analysis window.

**Raises:**

- `ValueError` — If ``end`` exceeds the recording length.

#### `LFPManager.set_file_attr` *(inherited)*

```python
set_file_attr(attr, data)
```

Deprecated HDF5 escape hatch; use the store/state contracts.

#### `LFPManager.set_file_dataset` *(inherited)*

```python
set_file_dataset(name, data)
```

Deprecated HDF5 escape hatch; use the store/state contracts.

#### `LFPManager.set_filter` *(inherited)*

```python
set_filter(acq_type: Literal['spike', 'lfp'], filter_type: Filters = 'butterworth_zero', order: int | None = None, highpass: float | None = None, high_width: float | None = None, lowpass: float | None = None, low_width: float | None = None, window: Windows = 'hann', polyorder: int | None = 0, sample_rate: float = 40000, up_sample=3, notch_filter: bool = False, notch_freq: float = 60.0, notch_q: float = 30.0)
```

#### `LFPManager.set_grp_attr` *(inherited)*

```python
set_grp_attr(grp_name, attr, data)
```

Deprecated HDF5 escape hatch; use `AnalysisState.set_value`.

#### `LFPManager.set_grp_dataset` *(inherited)*

```python
set_grp_dataset(grp_name, name, data)
```

Deprecated HDF5 escape hatch; use `AnalysisState.set_data`.

#### `LFPManager.set_probe` *(inherited)*

```python
set_probe(probe: str, array: np.ndarray | list)
```

#### `LFPManager.set_start` *(inherited)*

```python
set_start(start: int = 0)
```

Set the start of the analysis window in samples.

**Parameters:**

- **start** (`int`, default: `0`) — Sample to start the analysis window. Defaults to 0.

#### `LFPManager.virtual_ref` *(inherited)*

```python
virtual_ref(ref_type: RefType, probe: str)
```

Precomputed ``cmr``/``car`` reference trace of ``probe``.
