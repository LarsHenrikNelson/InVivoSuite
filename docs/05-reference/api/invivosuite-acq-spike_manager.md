# `invivosuite.acq.spike_manager`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/spike_manager.py)

## Classes

### `SpkManager`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/spike_manager.py#L24)

#### `SpkManager.load_ks_data`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/spike_manager.py#L25)

```python
load_ks_data(load_type: LoadType = 'r+', matlab_indexing: bool = False)
```

Load Kilosort output into the manager attributes via `KilosortLoader`.

#### `SpkManager.load_kilosort`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/spike_manager.py#L41)

```python
load_kilosort(file_directory, load_type: LoadType = 'r+', matlab_indexing: bool = False)
```

Load kilosort output. Set matlab_indexing=True only for output from
MATLAB versions of kilosort (1-based spike times). Kilosort 4 is 0-based.

#### `SpkManager.cluster_spike_ids`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/spike_manager.py#L69)

```python
cluster_spike_ids(cluster_id: int, start: int = 0, end: int = 0)
```

#### `SpkManager.get_cluster_templates`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/spike_manager.py#L82)

```python
get_cluster_templates(cluster_id: int) -> np.ndarray
```

#### `SpkManager.get_cluster_template_waveforms`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/spike_manager.py#L86)

```python
get_cluster_template_waveforms(cluster_id: int) -> np.ndarray
```

#### `SpkManager.get_cluster_best_template_waveform`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/spike_manager.py#L89)

```python
get_cluster_best_template_waveform(cluster_id: int, nchans: int = 4) -> np.ndarray
```

#### `SpkManager.get_cluster_spike_times`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/spike_manager.py#L103)

```python
get_cluster_spike_times(cluster_id: int, fs: float | None = None, output_type: OUTPUT_TYPE = 'sample', start: int = 0, end: int = 0) -> np.ndarray
```

Extracts the cluster spike times. This is a core function. Start and ends should be supplied to this
function unmodified.

**Parameters:**

- **cluster_id** (`int`) — _description_
- **fs** (`int | None`, default: `None`) — _description_. Defaults to None.
- **output_type** (`Literal[&quot;sec&quot;, &quot;ms&quot;, &quot;samples&quot;]`, default: `'sample'`) — _description_. Defaults to "samples".
- **start** (`int`, default: `0`) — _description_. Defaults to 0.
- **end** (`int`, default: `0`) — _description_. Defaults to 0.

**Returns:**

- `np.ndarray` — np.ndarray: _description_

#### `SpkManager.get_spike_times`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/spike_manager.py#L135)

```python
get_spike_times(fs: int | None = None, output_type: OUTPUT_TYPE = 'sample', accepted: bool = False, start: int = 0, end: int = 0)
```

#### `SpkManager.get_cluster_spike_amplitudes`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/spike_manager.py#L166)

```python
get_cluster_spike_amplitudes(cluster_id: int, start: int = 0, end: int = 0) -> np.ndarray
```

#### `SpkManager.set_accepted_units`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/spike_manager.py#L172)

```python
set_accepted_units(accepted_units: list[bool] | NDArray[np.bool])
```

#### `SpkManager.get_binary_spike_cluster`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/spike_manager.py#L177)

```python
get_binary_spike_cluster(cluster_id: int, start: int = 0, end: int = 0) -> np.ndarray
```

#### `SpkManager.get_continuous_spike_cluster`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/spike_manager.py#L187)

```python
get_continuous_spike_cluster(cluster_id: int, fs: float = 40000.0, nperseg: int = 1, window: spkf.Windows = 'boxcar', sigma: float = 200, method: spkf.Methods = 'convolve', start: int = 0, end: int = 0)
```

#### `SpkManager.get_reconstucted_cluster`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/spike_manager.py#L213)

```python
get_reconstucted_cluster(cluster_id: int, start: int = 0, end: int = 0) -> np.ndarray
```

#### `SpkManager.get_binned_spike_cluster`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/spike_manager.py#L230)

```python
get_binned_spike_cluster(cluster_id: int, nperseg: int, start: int = 0, end: int = 0) -> np.ndarray
```

#### `SpkManager.get_channel_clusters`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/spike_manager.py#L240)

```python
get_channel_clusters(center: int | None = None, accepted: bool = False) -> dict[int, list[int]]
```

#### `SpkManager.get_cluster_channels`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/spike_manager.py#L255)

```python
get_cluster_channels(center: int | None = None, accepted: bool = False) -> np.ndarray
```

#### `SpkManager.get_cluster_channel`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/spike_manager.py#L268)

```python
get_cluster_channel(cluster_id: int, center: int | None = None) -> int
```

#### `SpkManager.get_raster`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/spike_manager.py#L295)

```python
get_raster(bin_size=1, jitter=1, start: int = 0, end: int = 0, accepted: bool = False, dtype: Literal['int', 'bool'] = 'bool') -> tuple[np.ndarray, np.ndarray]
```

Generate a raster plot of spike times. The raster can be binned and have jitter added

**Parameters:**

- **bin_size** (`int`, default: `1`) — Binning size in samples, by default 1
- **jitter** (`int`, default: `1`) — Jitter size in samples and must be larger than bin_size, by default 1
- **start** (`int`, default: `0`) — Start index of spike times in samples to grab, by default 0
- **end** (`int`, default: `0`) — End index of spike times in samples to grab, by default 0
- **accepted** (`bool`, default: `False`) — Return only accepted units, by default False
- **dtype** (`Literal[&quot;int&quot;, &quot;bool&quot;]`, default: `'bool'`) — "bool" will return an array with ones or zeros while "int" can go above one (true spike count), by default "bool"

**Returns:**

- `np.ndarray` — _description_

#### `SpkManager.get_binned_spikes_channel`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/spike_manager.py#L366)

```python
get_binned_spikes_channel(nperseg: int = 1, channel: int | None = None, start: int = 0, end: int = 0, accepted: bool = False) -> tuple[np.ndarray, np.ndarray, np.ndarray]
```

#### `SpkManager.get_continuous_spikes_channel`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/spike_manager.py#L390)

```python
get_continuous_spikes_channel(channel: int | None = None, nperseg: int = 1, fs: float = 40000.0, window: spkf.Windows = 'boxcar', sigma: float = 200, method: spkf.Methods = 'convolve', start: int = 0, end: int = 0, accepted: bool = False, aggregrate: bool = False, dtype: Literal['f32', 'f64', 'f16'] = 'f32') -> tuple[np.ndarray, np.ndarray, np.ndarray]
```

#### `SpkManager.get_cluster_spike_properties`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/spike_manager.py#L445)

```python
get_cluster_spike_properties(cluster_id: int, fs: float = 40000, start: int = 0, end: int = 0, isi_threshold: float = 0.0015, R: float = 0.005, min_isi: float = 0.0, nperseg: int = 40, output_type: Literal['sec', 'ms'] = 'sec')
```

#### `SpkManager.get_spike_properties`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/spike_manager.py#L528)

```python
get_spike_properties(fs: float = 40000, start: int = 0, end: int = 0, isi_threshold: float = 0.0015, R: float = 0.005, min_isi: float = 0.0, nperseg: int = 40, output_type: Literal['sec', 'ms'] = 'sec')
```

#### `SpkManager.get_template_properties`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/spike_manager.py#L560)

```python
get_template_properties(templates: np.ndarray, waveforms: np.ndarray | None = None, center: int = 41, nchans: int = 4, total_chans: int = 64, upsample_factor: int = 2)
```

#### `SpkManager.get_burst_properties`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/spike_manager.py#L594)

```python
get_burst_properties(min_count: int = 5, min_dur: float = 0.01, max_start: float = 0.17, max_int: float = 0.3, max_end: float = 0.34, R: float = 0.005, output_type: Literal['sec', 'ms', 'sample'] = 'sec', fs: float = 40000, start: int = 0, end: int = 0)
```

#### `SpkManager.get_properties`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/spike_manager.py#L632)

```python
get_properties(templates: np.ndarray | None = None, fs: float = 40000, center=41, nchans: int = 4, total_chans: int = 64, upsample_factor: int = 2, isi_threshold: float = 0.0015, nperseg: int = 40, min_isi: float = 0.0, min_count: int = 5, min_dur: float = 0.01, max_start: float = 0.17, max_int: float = 0.3, max_end: float = 0.34, start: int = 0, end: int = 0, output_type: Literal['sec', 'ms', 'sample'] = 'sec') -> tuple[dict, dict]
```

#### `SpkManager.get_cluster_binary_burst`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/spike_manager.py#L686)

```python
get_cluster_binary_burst(cluster_id: int, fs: float, min_count: int = 3, min_dur: float = 0.01, max_start: float = 0.17, max_int: float = 0.3, max_end: float = 0.34, nperseg: int = 1, dt: int = 0, start: int = 0, end: int = 0)
```

#### `SpkManager.get_channel_binary_burst`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/spike_manager.py#L722)

```python
get_channel_binary_burst(channel: int | None = None, min_count: int = 3, min_dur: float = 0.01, max_start: float = 0.17, max_int: float = 0.3, max_end: float = 0.34, nperseg: int = 1, start: int = 0, end: int = 0)
```

#### `SpkManager.get_cluster_bursts`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/spike_manager.py#L768)

```python
get_cluster_bursts(cluster_id: int, min_count: int = 3, min_dur: float = 0.01, max_start: float = 0.17, max_int: float = 0.3, max_end: float = 0.34, output_type: OUTPUT_TYPE = 'sec', fs: float = 40000, start: int = 0, end: int = 0) -> list[np.ndarray]
```

#### `SpkManager.get_cluster_burst_properties`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/spike_manager.py#L798)

```python
get_cluster_burst_properties(cluster_id: int, min_count: int = 3, min_dur: float = 0.01, max_start: float = 0.17, max_int: float = 0.3, max_end: float = 0.34, output_type: Literal['sec', 'ms', 'sample'] = 'sec', fs: float = 40000, start: int = 0, end: int = 0) -> tuple[dict[str, float], dict[str, np.ndarray], list[np.ndarray]]
```

#### `SpkManager.save_properties_phy`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/spike_manager.py#L827)

```python
save_properties_phy(fs: int = 40000, center: int = 41, nchans: int = 4, total_chans: int = 64, start: int = 0, end: int = 0)
```

#### `SpkManager.extract_waveforms`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/spike_manager.py#L954)

```python
extract_waveforms(nchans: int = 4, waveform_length: int = 82, center: int = 41, ref_type: Literal['none', 'cmr', 'car'] = 'cmr', ref_probe: str = 'all', map_channel: bool = False, probe: str = 'all', start: int = 0, end: int = 0, chunk_size: int = 240000, acq_type: Literal['spike', 'lfp', 'wideband'] = 'spike', subtract: bool = False)
```

#### `SpkManager.export_phy_waveforms`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/spike_manager.py#L1068)

```python
export_phy_waveforms(nchans: int = 4, waveform_length: int = 82, center: int = 41, ref_type: Literal['none', 'cmr', 'car'] = 'cmr', ref_probe: str = 'all', map_channel: bool = False, probe: str = 'all', start: int = 0, end: int = 0, chunk_size: int = 240000, dtype: Literal['f64', 'f32', 'f16', 'i32', 'i16'] = 'f64', subtract: bool = False)
```

#### `SpkManager.extract_templates`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/spike_manager.py#L1152)

```python
extract_templates(spike_waveforms: np.ndarray, total_chans: int = 64, start: int = 0, end: int = 0)
```

#### `SpkManager.save_templates`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/spike_manager.py#L1205)

```python
save_templates(nchans: int = 4, waveform_length: int = 82, center: int = 41, ref_type: Literal['none', 'cmr', 'car'] = 'cmr', ref_probe: str = 'all', map_channel: bool = False, probe: str = 'all', start: int = 0, end: int = 0, chunk_size: int = 240000, dtype: Literal['f64', 'f32', 'f16', 'i32', 'i16'] = 'f32')
```

#### `SpkManager.export_to_phy`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/spike_manager.py#L1286)

```python
export_to_phy(nchans: int = 4, waveform_length: int = 82, center: int = 41, ref_type: Literal['none', 'cmr', 'car'] = 'cmr', ref_probe: str = 'all', map_channel: bool = False, probe: str = 'all', start: int = 0, end: int = 0, chunk_size: int = 480000, dtype: Literal['f64', 'f32', 'f16', 'i32', 'i16'] = 'f32', subtract: bool = False)
```

#### `SpkManager.compute_sttc`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/spike_manager.py#L1329)

```python
compute_sttc(dt: float = 25.0, start: int = 0, end: int = 0, output_type: OUTPUT_TYPE = 'ms', fs: float = 40000.0, accepted: bool = False)
```

Pairwise STTC between all clusters with the numba implementation.

The STTC is only interpretable while the tiles of both trains cover
a modest fraction of the analysis window; with a large ``dt`` (or
very dense units) the coverage saturates and the coefficient becomes
``nan`` (unmeasurable) instead of a spuriously perfect value. Pairs
involving a unit without spikes in the window are ``nan`` as well.

**Parameters:**

- **dt** (`float`, default: `25.0`) — Coincidence window in ``output_type`` units. Defaults to 25.0.
- **start** (`int`, default: `0`) — Start of the analysis window in samples. Defaults to 0.
- **end** (`int`, default: `0`) — End of the analysis window in samples; 0 uses the recording end. Defaults to 0.
- **output_type** (`OUTPUT_TYPE`, default: `'ms'`) — Time unit of the output values. Defaults to "ms".
- **fs** (`float`, default: `40000.0`) — Sample rate of the recording. Defaults to 40000.0.
- **accepted** (`bool`, default: `False`) — Restrict to accepted units. Defaults to False.

**Returns:**

- **dict** — ``sttc``, ``cluster1_id``, ``cluster2_id``,
- ``cluster1_size``, ``cluster2_size`` and the coincidence
- diagnostics ``1_dt_2``, ``2_dt_1``, ``1_before_2`` and
- ``2_before_1``.

#### `SpkManager.compute_correlation`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/spike_manager.py#L1435)

```python
compute_correlation(dt: float = 200.0, start: int = 0, end: int = 0, output_type: OUTPUT_TYPE = 'sample', fs: float = 40000.0)
```

#### `SpkManager.synchronous_periods`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/spike_manager.py#L1487)

```python
synchronous_periods(threshold: float = 3.0, threshold_type: Literal['relative', 'absolute'] = 'relative', min_length: float = 0, window: spkf.Windows = 'gaussian', sigma: float = 200, method: spkf.Methods = 'convolve', fs: float = 40000.0, nperseg: int = 1, start: int = 0, end: int = 0, accepted: bool = False)
```

#### `SpkManager.ei_balance`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/spike_manager.py#L1542)

```python
ei_balance(nperseg: int = 1, start: int = 0, end: int = 0, accepted: bool = False)
```

#### `SpkManager.isttc`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/spike_manager.py#L1581)

```python
isttc(dt: float = 25, start_lag: float | None = None, nlags: int = 50, max_lag: float = 1000.0, sttc_limit: float = 1.0, start: int = 0, end: int = 0, output_type: OUTPUT_TYPE = 'ms', fs: float = 40000.0, accepted: bool = False)
```

#### `SpkManager.lziv_complexity`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/spike_manager.py#L1635)

```python
lziv_complexity(bin_size=1, jitter=1, start: int = 0, end: int = 0, accepted: bool = False)
```

#### `SpkManager.stpr`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/spike_manager.py#L1666)

```python
stpr(sigma: float, bin_size: int = 1, stpr_width: int = 500, accepted: bool = False, fs: float = 40000, start: int = 0, end: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]
```

Spike triggered population rate. For each unit grab the population spike rate that is within +/-bin_size of each spike.
For each unit the summed binary data excluding the unit of interest is convolved with a gaussian of width sigma before
the stPR is extracted.

**Parameters:**

- **sigma** (`float`) — Sigma of the gaussian curve used for convolution. Sigma is in samples.
- **bin_size** (`int`, default: `1`) — Number of samples to bin, by default 1
- **accepted** (`bool`, default: `False`) — Whether to get accepted or all units, by default False
- **start** (`int`, default: `0`) — Start of spike timestamps in samples to use. If zero then uses HDF5 self.start, by default 0
- **end** (`int`, default: `0`) — End of spike timestamps in samples to use. If zero then uses HDF5 self.start, by default 0

**Returns:**

- `tuple[np.ndarray, np.ndarray, np.ndarray]` — stPRs, n_spikes per unit, Standard deviation of each stPR

#### `SpkManager.acq` *(inherited)*

```python
acq(channel: int, acq_type: Literal['spike', 'lfp', 'wideband'], ref_type: Literal['none', 'cmr', 'car'] = 'cmr', ref_probe: str = 'all', map_channel: bool = False, probe: str = 'all', start: int = 0, end: int = 0)
```

#### `SpkManager.avg_acq` *(inherited)*

```python
avg_acq(acq_type: Literal['spike', 'lfp', 'wideband'], channels: np.ndarray | list | None = None, average: Callable = np.mean, ref_type: RefType = 'cmr', ref_probe: str = 'all', map_channel: bool = False, probe: str = 'all', chunk_size=0, start: int = 0, end: int = 0)
```

#### `SpkManager.channel_map` *(inherited)*

```python
channel_map(probe: str)
```

Channel remap array of ``probe`` (analysis state).

#### `SpkManager.close` *(inherited)*

```python
close()
```

No-op retained for API compatibility.

All store access opens the file through context managers which flush
and close on exit, so there is nothing to release explicitly. Call
sites such as ``create_hdf5_file`` historically expected an explicit
close.

#### `SpkManager.compute_means` *(inherited)*

```python
compute_means()
```

#### `SpkManager.compute_virtual_ref` *(inherited)*

```python
compute_virtual_ref(ref_type: Literal['cmr', 'car'] = 'cmr', probe: str = 'all', bin_size: int = 0)
```

#### `SpkManager.compute_whitening_matrix` *(inherited)*

```python
compute_whitening_matrix(neighbors: int, probe: str = 'all', acq_type: Literal['spike', 'lfp'] = 'spike', ref_type: Literal['none', 'cmr', 'car'] = 'cmr', ref_probe: str = 'all', map_channel: bool = True)
```

#### `SpkManager.create_hdf5_file` *(inherited)*

```python
create_hdf5_file(acqs, wb_channels, sample_rates, coeffs, timestamps, units, enabled, identifier='test', ai=None)
```

Deprecated thin wrapper over `HDF5Store.create` (kept for
existing scripts and fixtures).

#### `SpkManager.envelope` *(inherited)*

```python
envelope(acq: np.ndarray, interp: bool = True)
```

#### `SpkManager.export_nwb` *(inherited)*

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

#### `SpkManager.from_store` *(inherited)*

```python
from_store(store: RecordingStore, state: AnalysisState | None = None)
```

Build a manager on an existing store backend (no file binding).

**Parameters:**

- **store** (`RecordingStore`) — A `RecordingStore` implementation (e.g. `InMemoryStore`).
- **state** (`AnalysisState | None`, default: `None`) — Optional separate `AnalysisState`; defaults to ``store`` when it implements both contracts.

#### `SpkManager.get_file_attr` *(inherited)*

```python
get_file_attr(attr: str)
```

Deprecated HDF5 escape hatch; use the store/state contracts.

#### `SpkManager.get_file_dataset` *(inherited)*

```python
get_file_dataset(dataset: str, rows: int | tuple[int, int] | None = None, columns: int | tuple[int, int] | None = None)
```

Deprecated HDF5 escape hatch; prefer `sample_rate` and friends.

#### `SpkManager.get_filter` *(inherited)*

```python
get_filter(acq_type: Literal['spike', 'lfp'])
```

#### `SpkManager.get_groups` *(inherited)*

```python
get_groups()
```

Deprecated: list root groups via the HDF5 backend.

#### `SpkManager.get_grp_attr` *(inherited)*

```python
get_grp_attr(grp_name, name)
```

Deprecated HDF5 escape hatch; use `AnalysisState.get_value`.

#### `SpkManager.get_grp_attrs` *(inherited)*

```python
get_grp_attrs(grp_name: str)
```

Deprecated HDF5 escape hatch; use `AnalysisState.get_attrs`.

#### `SpkManager.get_grp_dataset` *(inherited)*

```python
get_grp_dataset(grp, dataset, rows: int | tuple[int, int] | None = None, columns: int | tuple[int, int] | None = None)
```

Deprecated HDF5 escape hatch; use `AnalysisState.get_data`.

#### `SpkManager.get_mapped_channel` *(inherited)*

```python
get_mapped_channel(channel: int, probe: str = 'none', map_channel: bool = False)
```

#### `SpkManager.index_to_time` *(inherited)*

```python
index_to_time(index, fs, output_type: Literal['sample', 'ms', 'sec'])
```

#### `SpkManager.multichan_acq` *(inherited)*

```python
multichan_acq(acq_type: Literal['spike', 'lfp', 'wideband'], channels: ArrayLike | int | None = None, average: None | Callable = None, ref_type: RefType = 'cmr', ref_probe: str = 'all', map_channel: bool = False, probe: str = 'all', whiten: bool = False, start: int = 0, end: int = 0)
```

#### `SpkManager.probe_channels` *(inherited)*

```python
probe_channels(probe: str)
```

``[chan0, chan1)`` channel-index range of ``probe``.

#### `SpkManager.sample_rate` *(inherited)*

```python
sample_rate(channel: int = 0)
```

Wideband sample rate (Hz) of ``channel``.

#### `SpkManager.save_kilosort_bin` *(inherited)*

```python
save_kilosort_bin(probe: str | None = None, chunk_size: int | None = None, save_path: str | Path = '')
```

#### `SpkManager.set_callback` *(inherited)*

```python
set_callback(callback: Callable)
```

#### `SpkManager.set_channel_map` *(inherited)*

```python
set_channel_map(chan_map: str | Path | np.ndarray, probe: str = 'None')
```

Set the probe channel map from a .csv or .txt file. Excel files are not accepted. The channel map must be a single row or column of numbers.

**Parameters:**

- **chan_map** (`str | Path | np.ndarray`) — Filename, Path or np.ndarray containing channel map.
- **probe** (`str`, default: `'None'`) — Name of the probe. Defaults to "None".

**Raises:**

- `ValueError` — _description_

#### `SpkManager.set_channel_map_from_array` *(inherited)*

```python
set_channel_map_from_array(chan_map, probe: str = 'None')
```

#### `SpkManager.set_channel_map_from_file` *(inherited)*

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

#### `SpkManager.set_end` *(inherited)*

```python
set_end(end: int)
```

Set the end of the analysis window in samples.

**Parameters:**

- **end** (`int`) — Sample to end the analysis window.

**Raises:**

- `ValueError` — If ``end`` exceeds the recording length.

#### `SpkManager.set_file_attr` *(inherited)*

```python
set_file_attr(attr, data)
```

Deprecated HDF5 escape hatch; use the store/state contracts.

#### `SpkManager.set_file_dataset` *(inherited)*

```python
set_file_dataset(name, data)
```

Deprecated HDF5 escape hatch; use the store/state contracts.

#### `SpkManager.set_filter` *(inherited)*

```python
set_filter(acq_type: Literal['spike', 'lfp'], filter_type: Filters = 'butterworth_zero', order: int | None = None, highpass: float | None = None, high_width: float | None = None, lowpass: float | None = None, low_width: float | None = None, window: Windows = 'hann', polyorder: int | None = 0, sample_rate: float = 40000, up_sample=3, notch_filter: bool = False, notch_freq: float = 60.0, notch_q: float = 30.0)
```

#### `SpkManager.set_grp_attr` *(inherited)*

```python
set_grp_attr(grp_name, attr, data)
```

Deprecated HDF5 escape hatch; use `AnalysisState.set_value`.

#### `SpkManager.set_grp_dataset` *(inherited)*

```python
set_grp_dataset(grp_name, name, data)
```

Deprecated HDF5 escape hatch; use `AnalysisState.set_data`.

#### `SpkManager.set_probe` *(inherited)*

```python
set_probe(probe: str, array: np.ndarray | list)
```

#### `SpkManager.set_start` *(inherited)*

```python
set_start(start: int = 0)
```

Set the start of the analysis window in samples.

**Parameters:**

- **start** (`int`, default: `0`) — Sample to start the analysis window. Defaults to 0.

#### `SpkManager.virtual_ref` *(inherited)*

```python
virtual_ref(ref_type: RefType, probe: str)
```

Precomputed ``cmr``/``car`` reference trace of ``probe``.
