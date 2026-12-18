# `invivosuite.acq.spike_lfp_manager`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/spike_lfp_manager.py)

## Classes

### `SpkLFPManager`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/spike_lfp_manager.py#L23)

#### `SpkLFPManager.get_cluster_spike_phase`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/spike_lfp_manager.py#L24)

```python
get_cluster_spike_phase(cluster_id: int, freq_bands: dict[str, list | np.ndarray | tuple], sxx_type: Literal['cwt', 'hilbert'], ref_type: Literal['none', 'cmr', 'car'] = 'cmr', ref_probe: str = 'all', map_channel=True, probe: str = 'all', nperseg: int = 40, center: int | None = None, start: int = 0, end: int = 0) -> tuple[dict, dict]
```

#### `SpkLFPManager.spike_phase`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/spike_lfp_manager.py#L55)

```python
spike_phase(freq_bands: dict[str, list | np.ndarray | tuple], sxx_type: Literal['cwt', 'hilbert'], ref_type: Literal['none', 'cmr', 'car'] = 'cmr', ref_probe: str = 'all', map_channel=True, probe: str = 'all', nperseg: int = 40, start: int = 0, end: int = 0) -> tuple[dict[str, np.ndarray], dict]
```

#### `SpkLFPManager.cwt_spike_phase`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/spike_lfp_manager.py#L98)

```python
cwt_spike_phase(freq_bands: dict[str, list | np.ndarray | tuple], nperseg: int = 40, ref_type: Literal['none', 'cmr', 'car'] = 'cmr', ref_probe: str = 'all', map_channel: bool = False, probe: str = 'all', start: int = 0, end: int = 0) -> tuple[list, list]
```

#### `SpkLFPManager.extract_spike_power_data`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/spike_lfp_manager.py#L180)

```python
extract_spike_power_data(power_dict: dict[str, np.ndarray], cluster_id: int, nperseg: int, window: int) -> dict[str, np.ndarray]
```

#### `SpkLFPManager.spike_lfp`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/spike_lfp_manager.py#L198)

```python
spike_lfp(freq_bands: dict[str, list | np.ndarray | tuple], sxx_type: Literal['cwt', 'hilbert'] = 'cwt', output_type: Literal['power', 'frequency'] = 'frequency', ref_type: Literal['none', 'cmr', 'car'] = 'cmr', ref_probe: str = 'all', map_channel=True, probe: str = 'all', nperseg: int = 40, window: int = 100, start: int = 0, end: int = 0) -> tuple[dict[str, np.ndarray], dict]
```

#### `SpkLFPManager.lfp_mean_per_cluster`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/spike_lfp_manager.py#L241)

```python
lfp_mean_per_cluster(input, freq_bands) -> dict
```

#### `SpkLFPManager.remove_spikes_wideband`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/spike_lfp_manager.py#L302)

```python
remove_spikes_wideband(probe: str = 'all', start: int = 0, end: int = 0, ref_type: Literal['none', 'cmr', 'car'] = 'none', method: spike_removal.RemovalMethod = 'hybrid', interpolation_kind: spike_removal.InterpolationKind = 'spatial', spatial_scale: spike_removal.SpatialScale = 'per_channel', chunk_size: int = 240000, detection_threshold: float = 6.0) -> np.ndarray
```

Remove every detected spike (all Kilosort clusters) from the
probe's wideband.

The wideband is processed in chunks (each read padded by one template
window so spikes straddling chunk boundaries are fully removed);
subtraction uses all spikes on their template-covered channels
(per-spike LSQ scaling), and a hybrid residual pass repairs anything
left over. Use ``ref_type="none"`` (default): CMR/CAR traces contain
spike transients and would remix them into clean channels.

**Parameters:**

- **probe** (`data selection (relative indices, as in `acq`).`, default: `'all'`)
- **start** (`data selection (relative indices, as in `acq`).`, default: `'all'`)
- **end** (`data selection (relative indices, as in `acq`).`, default: `'all'`)
- **method** (`spike_removal.RemovalMethod`, default: `'hybrid'`) — See ``spike_lfp_functions.spike_removal.remove_spikes``.
- **interpolation_kind** (`spike_removal.RemovalMethod`, default: `'hybrid'`) — See ``spike_lfp_functions.spike_removal.remove_spikes``.
- **spatial_scale** (`spike_removal.RemovalMethod`, default: `'hybrid'`) — See ``spike_lfp_functions.spike_removal.remove_spikes``.
- **chunk_size** (`int`, default: `240000`) — Wideband samples per chunk (default 6 s at 40 kHz).

**Returns:**

- `np.ndarray, (n_chans, n_rel_samples) float32` — 

#### `SpkLFPManager.get_clean_lfp`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/spike_lfp_manager.py#L381)

```python
get_clean_lfp(probe: str = 'all', start: int = 0, end: int = 0, method: spike_removal.RemovalMethod = 'hybrid', interpolation_kind: spike_removal.InterpolationKind = 'spatial', spatial_scale: spike_removal.SpatialScale = 'per_channel', chunk_size: int = 2400000, filter_pad_s: float = 3.0) -> np.ndarray
```

Spike-free LFP at the stored 'lfp' filter settings, chunked for
long recordings.

Per chunk: read padded wideband -> remove spikes -> filter (the
padding absorbs filter edge transients, which are discarded) ->
downsample to the stored LFP rate. Peak memory stays proportional to
the *output* size, so 10-minute, 64-channel recordings are practical.

**Returns:**

- `np.ndarray, (n_chans, n_lfp_samples) float32` — 

#### `SpkLFPManager.set_csd_geometry`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/spike_lfp_manager.py#L465)

```python
set_csd_geometry(positions, probe: str = 'all')
```

Store the electrode geometry for CSD estimation.

**Parameters:**

- **positions** (`np.ndarray`) — (n_chans, 1)/(n_chans,) depths -> KCSD1D (single-shank laminar probes); (n_chans, 2) (x, y) coordinates -> KCSD2D. Any consistent length unit (e.g. um); depths must follow channel order.

#### `SpkLFPManager.get_csd_geometry`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/spike_lfp_manager.py#L478)

```python
get_csd_geometry(probe: str = 'all')
```

#### `SpkLFPManager.csd`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/spike_lfp_manager.py#L481)

```python
csd(probe: str = 'all', start: int = 0, end: int = 0, lfp: np.ndarray | None = None, geometry: np.ndarray | None = None, sigma: float = 1.0, R_init: float | None = None, gdx: float | None = None, ext: float | None = None, n_src_init: int | None = None, lambd: float = 1e-08, rows_at: Literal['electrodes', 'grid'] = 'electrodes', clean_kwargs: dict | None = None) -> tuple[np.ndarray, dict]
```

Current source density of the spike-free LFP via kCSD.

Uses the vectorized kCSD port (`invivosuite.csd`): KCSD1D for 1D
geometries (laminar probes), KCSD2D for planar (x, y) geometries. The
estimation operator is applied as a single matmul, so long recordings
cost one BLAS pass. By default the CSD is evaluated at the estimation
grid points nearest each electrode (one trace per channel; ideal for
spike-phase analysis); ``rows_at="grid"`` returns the full grid.

**Parameters:**

- **lfp** (`np.ndarray | None`, default: `None`) — Precomputed spike-free LFP (skips cleaning; e.g. reuse `get_clean_lfp` output across analyses). Defaults to calling `get_clean_lfp` with ``clean_kwargs``.
- **geometry** (`np.ndarray | None`, default: `None`) — Electrode geometry; defaults to `get_csd_geometry(probe)` (call `set_csd_geometry` first).
- **sigma** (`float`, default: `1.0`) — Conductivity (only scales the CSD magnitude).
- **R_init** (`floats / int`, default: `None`) — kCSD parameters; each defaults from the electrode spacing (R = 2*spacing, gdx = spacing/2, ext = 2*spacing, n_src_init = 300 for 1D / 1000 for 2D).
- **gdx** (`floats / int`, default: `None`) — kCSD parameters; each defaults from the electrode spacing (R = 2*spacing, gdx = spacing/2, ext = 2*spacing, n_src_init = 300 for 1D / 1000 for 2D).
- **ext** (`floats / int`, default: `None`) — kCSD parameters; each defaults from the electrode spacing (R = 2*spacing, gdx = spacing/2, ext = 2*spacing, n_src_init = 300 for 1D / 1000 for 2D).
- **n_src_init** (`floats / int`, default: `None`) — kCSD parameters; each defaults from the electrode spacing (R = 2*spacing, gdx = spacing/2, ext = 2*spacing, n_src_init = 300 for 1D / 1000 for 2D).
- **rows_at** (`(electrodes, grid)`, default: `'electrodes'`)

**Returns:**

- **csd** `np.ndarray` — (n_chans, n_time_lfp) at the nearest grid points for 'electrodes'; (n_estm, n_time_lfp) for 'grid'.
- **info** `dict` — {'row_indices', 'estm_points', 'geometry', 'kcsd'}.

#### `SpkLFPManager.csd_spike_phase`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/spike_lfp_manager.py#L592)

```python
csd_spike_phase(freq_bands: dict[str, Iterable], nperseg: int = 40, probe: str = 'all', start: int = 0, end: int = 0, csd_kwargs: dict | None = None, sxx_attrs: dict | None = None) -> tuple[list[dict], list[dict]]
```

Spike-triggered phase of the spike-free CSD (the decontaminated
companion of `cwt_spike_phase`).

Wideband fs / nperseg is the phase-analysis rate (same convention as
`cwt_spike_phase`: spike sample indices ``// nperseg`` index the
downsampled traces). The CWT is computed on the CSD trace at each
cluster's channel — gamma-band spike phase without spike bleed-
through (see the spike_removal module docstring for why removal
precedes CSD).

**Returns:**

- `(per_frequency_stats, band_stats) : lists of dicts, one entry per` — cluster x frequency / band, mirroring `cwt_spike_phase`.

#### `SpkLFPManager.acq` *(inherited)*

```python
acq(channel: int, acq_type: Literal['spike', 'lfp', 'wideband'], ref_type: Literal['none', 'cmr', 'car'] = 'cmr', ref_probe: str = 'all', map_channel: bool = False, probe: str = 'all', start: int = 0, end: int = 0)
```

#### `SpkLFPManager.all_pxx` *(inherited)*

```python
all_pxx(freq_dict: dict[str, tuple[int, int] | tuple[float, float]], pxx_type: Literal['cwt', 'periodogram', 'multitaper', 'welch'], ref_type: Literal['none', 'cmr', 'car'] = 'cmr', ref_probe: str = 'all', map_channel: bool = False, probe: str = 'all', start: int = 0, end: int = 0, log_transform=True, window_type: Literal['sum', 'mean'] = 'sum')
```

#### `SpkLFPManager.avg_acq` *(inherited)*

```python
avg_acq(acq_type: Literal['spike', 'lfp', 'wideband'], channels: np.ndarray | list | None = None, average: Callable = np.mean, ref_type: RefType = 'cmr', ref_probe: str = 'all', map_channel: bool = False, probe: str = 'all', chunk_size=0, start: int = 0, end: int = 0)
```

#### `SpkLFPManager.bosc_oscillation` *(inherited)*

```python
bosc_oscillation(channel: int, freq_dict: dict[str, tuple[int, int] | tuple[float, float]], threshold_type: bosc.Ratio | bosc.Threshold | None = None, ref_type: Literal['none', 'cmr', 'car'] = 'cmr', ref_probe: str = 'all', map_channel: bool = False, probe: str = 'all', start: int = 0, end: int = 0)
```

#### `SpkLFPManager.calc_all_pdi` *(inherited)*

```python
calc_all_pdi(freq_dict: dict[str, tuple[int, int] | tuple[float, float]], ref_type: Literal['none', 'cmr', 'car'] = 'cmr', ref_probe: str = 'all', map_channel: bool = False, size: int = 2000, probe: str = 'all', start: int = 0, end: int = 0)
```

#### `SpkLFPManager.channel_map` *(inherited)*

```python
channel_map(probe: str)
```

Channel remap array of ``probe`` (analysis state).

#### `SpkLFPManager.close` *(inherited)*

```python
close()
```

No-op retained for API compatibility.

All store access opens the file through context managers which flush
and close on exit, so there is nothing to release explicitly. Call
sites such as ``create_hdf5_file`` historically expected an explicit
close.

#### `SpkLFPManager.cluster_spike_ids` *(inherited)*

```python
cluster_spike_ids(cluster_id: int, start: int = 0, end: int = 0)
```

#### `SpkLFPManager.compute_correlation` *(inherited)*

```python
compute_correlation(dt: float = 200.0, start: int = 0, end: int = 0, output_type: OUTPUT_TYPE = 'sample', fs: float = 40000.0)
```

#### `SpkLFPManager.compute_means` *(inherited)*

```python
compute_means()
```

#### `SpkLFPManager.compute_sttc` *(inherited)*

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

#### `SpkLFPManager.compute_virtual_ref` *(inherited)*

```python
compute_virtual_ref(ref_type: Literal['cmr', 'car'] = 'cmr', probe: str = 'all', bin_size: int = 0)
```

#### `SpkLFPManager.compute_whitening_matrix` *(inherited)*

```python
compute_whitening_matrix(neighbors: int, probe: str = 'all', acq_type: Literal['spike', 'lfp'] = 'spike', ref_type: Literal['none', 'cmr', 'car'] = 'cmr', ref_probe: str = 'all', map_channel: bool = True)
```

#### `SpkLFPManager.create_hdf5_file` *(inherited)*

```python
create_hdf5_file(acqs, wb_channels, sample_rates, coeffs, timestamps, units, enabled, identifier='test', ai=None)
```

Deprecated thin wrapper over `HDF5Store.create` (kept for
existing scripts and fixtures).

#### `SpkLFPManager.cross_freq_coupling` *(inherited)*

```python
cross_freq_coupling(phase: tuple[int | float, int | float], power: tuple[int | float, int | float], steps: int = 50, ref_type: Literal['none', 'cmr', 'car'] = 'cmr', ref_probe: str = 'all', map_channel=True, probe: str = 'all', start: int = 0, end: int = 0)
```

#### `SpkLFPManager.ei_balance` *(inherited)*

```python
ei_balance(nperseg: int = 1, start: int = 0, end: int = 0, accepted: bool = False)
```

#### `SpkLFPManager.envelope` *(inherited)*

```python
envelope(acq: np.ndarray, interp: bool = True)
```

#### `SpkLFPManager.export_nwb` *(inherited)*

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

#### `SpkLFPManager.export_phy_waveforms` *(inherited)*

```python
export_phy_waveforms(nchans: int = 4, waveform_length: int = 82, center: int = 41, ref_type: Literal['none', 'cmr', 'car'] = 'cmr', ref_probe: str = 'all', map_channel: bool = False, probe: str = 'all', start: int = 0, end: int = 0, chunk_size: int = 240000, dtype: Literal['f64', 'f32', 'f16', 'i32', 'i16'] = 'f64', subtract: bool = False)
```

#### `SpkLFPManager.export_to_phy` *(inherited)*

```python
export_to_phy(nchans: int = 4, waveform_length: int = 82, center: int = 41, ref_type: Literal['none', 'cmr', 'car'] = 'cmr', ref_probe: str = 'all', map_channel: bool = False, probe: str = 'all', start: int = 0, end: int = 0, chunk_size: int = 480000, dtype: Literal['f64', 'f32', 'f16', 'i32', 'i16'] = 'f32', subtract: bool = False)
```

#### `SpkLFPManager.extract_templates` *(inherited)*

```python
extract_templates(spike_waveforms: np.ndarray, total_chans: int = 64, start: int = 0, end: int = 0)
```

#### `SpkLFPManager.extract_waveforms` *(inherited)*

```python
extract_waveforms(nchans: int = 4, waveform_length: int = 82, center: int = 41, ref_type: Literal['none', 'cmr', 'car'] = 'cmr', ref_probe: str = 'all', map_channel: bool = False, probe: str = 'all', start: int = 0, end: int = 0, chunk_size: int = 240000, acq_type: Literal['spike', 'lfp', 'wideband'] = 'spike', subtract: bool = False)
```

#### `SpkLFPManager.find_lfp_bursts` *(inherited)*

```python
find_lfp_bursts(window: signal_functions.Windows = 'hamming', min_len: float = 0.2, max_len: float = 20.0, min_burst_int: float = 0.2, minimum_peaks: int = 5, wlen: float = 0.2, threshold: float = 10, pre: float = 3.0, post: float = 3.0, order: float = 0.1, method: Literal['spline', 'fixed', 'polynomial'] = 'spline', tol: float = 0.001, deg: int = 90, ref_type: Literal['cmr', 'car', 'none'] = 'cmr', start: int = 0, end: int = 0)
```

#### `SpkLFPManager.from_store` *(inherited)*

```python
from_store(store: RecordingStore, state: AnalysisState | None = None)
```

Build a manager on an existing store backend (no file binding).

**Parameters:**

- **store** (`RecordingStore`) — A `RecordingStore` implementation (e.g. `InMemoryStore`).
- **state** (`AnalysisState | None`, default: `None`) — Optional separate `AnalysisState`; defaults to ``store`` when it implements both contracts.

#### `SpkLFPManager.get_binary_spike_cluster` *(inherited)*

```python
get_binary_spike_cluster(cluster_id: int, start: int = 0, end: int = 0)
```

#### `SpkLFPManager.get_binned_spike_cluster` *(inherited)*

```python
get_binned_spike_cluster(cluster_id: int, nperseg: int, start: int = 0, end: int = 0)
```

#### `SpkLFPManager.get_binned_spikes_channel` *(inherited)*

```python
get_binned_spikes_channel(nperseg: int = 1, channel: int | None = None, start: int = 0, end: int = 0, accepted: bool = False)
```

#### `SpkLFPManager.get_burst_baseline` *(inherited)*

```python
get_burst_baseline(channel: int, map_channel: bool = False, probe: str = 'none', start: int = 0, end: int = 0)
```

#### `SpkLFPManager.get_burst_properties` *(inherited)*

```python
get_burst_properties(min_count: int = 5, min_dur: float = 0.01, max_start: float = 0.17, max_int: float = 0.3, max_end: float = 0.34, R: float = 0.005, output_type: Literal['sec', 'ms', 'sample'] = 'sec', fs: float = 40000, start: int = 0, end: int = 0)
```

#### `SpkLFPManager.get_channel_binary_burst` *(inherited)*

```python
get_channel_binary_burst(channel: int | None = None, min_count: int = 3, min_dur: float = 0.01, max_start: float = 0.17, max_int: float = 0.3, max_end: float = 0.34, nperseg: int = 1, start: int = 0, end: int = 0)
```

#### `SpkLFPManager.get_channel_clusters` *(inherited)*

```python
get_channel_clusters(center: int | None = None, accepted: bool = False)
```

#### `SpkLFPManager.get_cluster_best_template_waveform` *(inherited)*

```python
get_cluster_best_template_waveform(cluster_id: int, nchans: int = 4)
```

#### `SpkLFPManager.get_cluster_binary_burst` *(inherited)*

```python
get_cluster_binary_burst(cluster_id: int, fs: float, min_count: int = 3, min_dur: float = 0.01, max_start: float = 0.17, max_int: float = 0.3, max_end: float = 0.34, nperseg: int = 1, dt: int = 0, start: int = 0, end: int = 0)
```

#### `SpkLFPManager.get_cluster_burst_properties` *(inherited)*

```python
get_cluster_burst_properties(cluster_id: int, min_count: int = 3, min_dur: float = 0.01, max_start: float = 0.17, max_int: float = 0.3, max_end: float = 0.34, output_type: Literal['sec', 'ms', 'sample'] = 'sec', fs: float = 40000, start: int = 0, end: int = 0)
```

#### `SpkLFPManager.get_cluster_bursts` *(inherited)*

```python
get_cluster_bursts(cluster_id: int, min_count: int = 3, min_dur: float = 0.01, max_start: float = 0.17, max_int: float = 0.3, max_end: float = 0.34, output_type: OUTPUT_TYPE = 'sec', fs: float = 40000, start: int = 0, end: int = 0)
```

#### `SpkLFPManager.get_cluster_channel` *(inherited)*

```python
get_cluster_channel(cluster_id: int, center: int | None = None)
```

#### `SpkLFPManager.get_cluster_channels` *(inherited)*

```python
get_cluster_channels(center: int | None = None, accepted: bool = False)
```

#### `SpkLFPManager.get_cluster_spike_amplitudes` *(inherited)*

```python
get_cluster_spike_amplitudes(cluster_id: int, start: int = 0, end: int = 0)
```

#### `SpkLFPManager.get_cluster_spike_properties` *(inherited)*

```python
get_cluster_spike_properties(cluster_id: int, fs: float = 40000, start: int = 0, end: int = 0, isi_threshold: float = 0.0015, R: float = 0.005, min_isi: float = 0.0, nperseg: int = 40, output_type: Literal['sec', 'ms'] = 'sec')
```

#### `SpkLFPManager.get_cluster_spike_times` *(inherited)*

```python
get_cluster_spike_times(cluster_id: int, fs: float | None = None, output_type: OUTPUT_TYPE = 'sample', start: int = 0, end: int = 0)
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

#### `SpkLFPManager.get_cluster_template_waveforms` *(inherited)*

```python
get_cluster_template_waveforms(cluster_id: int)
```

#### `SpkLFPManager.get_cluster_templates` *(inherited)*

```python
get_cluster_templates(cluster_id: int)
```

#### `SpkLFPManager.get_continuous_spike_cluster` *(inherited)*

```python
get_continuous_spike_cluster(cluster_id: int, fs: float = 40000.0, nperseg: int = 1, window: spkf.Windows = 'boxcar', sigma: float = 200, method: spkf.Methods = 'convolve', start: int = 0, end: int = 0)
```

#### `SpkLFPManager.get_continuous_spikes_channel` *(inherited)*

```python
get_continuous_spikes_channel(channel: int | None = None, nperseg: int = 1, fs: float = 40000.0, window: spkf.Windows = 'boxcar', sigma: float = 200, method: spkf.Methods = 'convolve', start: int = 0, end: int = 0, accepted: bool = False, aggregrate: bool = False, dtype: Literal['f32', 'f64', 'f16'] = 'f32')
```

#### `SpkLFPManager.get_cwt_freq_bands` *(inherited)*

```python
get_cwt_freq_bands(freq_bands: dict[str, list | np.ndarray | tuple], channel: int, ref_type: Literal['none', 'cmr', 'car'] = 'cmr', ref_probe: str = 'all', map_channel=True, probe: str = 'all', start: int = 0, end: int = 0)
```

#### `SpkLFPManager.get_file_attr` *(inherited)*

```python
get_file_attr(attr: str)
```

Deprecated HDF5 escape hatch; use the store/state contracts.

#### `SpkLFPManager.get_file_dataset` *(inherited)*

```python
get_file_dataset(dataset: str, rows: int | tuple[int, int] | None = None, columns: int | tuple[int, int] | None = None)
```

Deprecated HDF5 escape hatch; prefer `sample_rate` and friends.

#### `SpkLFPManager.get_filter` *(inherited)*

```python
get_filter(acq_type: Literal['spike', 'lfp'])
```

#### `SpkLFPManager.get_groups` *(inherited)*

```python
get_groups()
```

Deprecated: list root groups via the HDF5 backend.

#### `SpkLFPManager.get_grp_attr` *(inherited)*

```python
get_grp_attr(grp_name, name)
```

Deprecated HDF5 escape hatch; use `AnalysisState.get_value`.

#### `SpkLFPManager.get_grp_attrs` *(inherited)*

```python
get_grp_attrs(grp_name: str)
```

Deprecated HDF5 escape hatch; use `AnalysisState.get_attrs`.

#### `SpkLFPManager.get_grp_dataset` *(inherited)*

```python
get_grp_dataset(grp, dataset, rows: int | tuple[int, int] | None = None, columns: int | tuple[int, int] | None = None)
```

Deprecated HDF5 escape hatch; use `AnalysisState.get_data`.

#### `SpkLFPManager.get_hilbert_freq_bands` *(inherited)*

```python
get_hilbert_freq_bands(freq_bands: dict[str, list | np.ndarray | tuple], channel: int, ref_type: Literal['none', 'cmr', 'car'] = 'cmr', ref_probe: str = 'all', map_channel=True, probe: str = 'all', start: int = 0, end: int = 0)
```

#### `SpkLFPManager.get_lfp_burst_indexes` *(inherited)*

```python
get_lfp_burst_indexes(channel: int, map_channel: bool = False, probe: str = 'none')
```

#### `SpkLFPManager.get_mapped_channel` *(inherited)*

```python
get_mapped_channel(channel: int, probe: str = 'none', map_channel: bool = False)
```

#### `SpkLFPManager.get_properties` *(inherited)*

```python
get_properties(templates: np.ndarray | None = None, fs: float = 40000, center=41, nchans: int = 4, total_chans: int = 64, upsample_factor: int = 2, isi_threshold: float = 0.0015, nperseg: int = 40, min_isi: float = 0.0, min_count: int = 5, min_dur: float = 0.01, max_start: float = 0.17, max_int: float = 0.3, max_end: float = 0.34, start: int = 0, end: int = 0, output_type: Literal['sec', 'ms', 'sample'] = 'sec')
```

#### `SpkLFPManager.get_raster` *(inherited)*

```python
get_raster(bin_size=1, jitter=1, start: int = 0, end: int = 0, accepted: bool = False, dtype: Literal['int', 'bool'] = 'bool')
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

#### `SpkLFPManager.get_reconstucted_cluster` *(inherited)*

```python
get_reconstucted_cluster(cluster_id: int, start: int = 0, end: int = 0)
```

#### `SpkLFPManager.get_short_time_energy` *(inherited)*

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

#### `SpkLFPManager.get_spectral_settings` *(inherited)*

```python
get_spectral_settings(pxx_type: str)
```

#### `SpkLFPManager.get_spike_properties` *(inherited)*

```python
get_spike_properties(fs: float = 40000, start: int = 0, end: int = 0, isi_threshold: float = 0.0015, R: float = 0.005, min_isi: float = 0.0, nperseg: int = 40, output_type: Literal['sec', 'ms'] = 'sec')
```

#### `SpkLFPManager.get_spike_times` *(inherited)*

```python
get_spike_times(fs: int | None = None, output_type: OUTPUT_TYPE = 'sample', accepted: bool = False, start: int = 0, end: int = 0)
```

#### `SpkLFPManager.get_ste_baseline` *(inherited)*

```python
get_ste_baseline(ste: np.ndarray, tol: float | None = None, method: Literal['spline', 'fixed', 'polynomial'] | None = None, deg: int | None = None, threshold: float | None = None)
```

#### `SpkLFPManager.get_sxx_freq_bands` *(inherited)*

```python
get_sxx_freq_bands(output_type: Literal['phase', 'power', 'frequency'], freq_bands: dict[str, list | np.ndarray | tuple], sxx_type: Literal['cwt', 'hilbert'], channel: int, ref_type: Literal['none', 'cmr', 'car'] = 'cmr', ref_probe: str = 'all', map_channel=True, probe: str = 'all', start: int = 0, end: int = 0)
```

#### `SpkLFPManager.get_template_properties` *(inherited)*

```python
get_template_properties(templates: np.ndarray, waveforms: np.ndarray | None = None, center: int = 41, nchans: int = 4, total_chans: int = 64, upsample_factor: int = 2)
```

#### `SpkLFPManager.hilbert` *(inherited)*

```python
hilbert(channel: int, ref_type: Literal['none', 'cmr', 'car'] = 'cmr', ref_probe: str = 'all', map_channel: bool = False, probe: str = 'all', filter_type: Filters = 'butterworth_zero', order: int | None = 4, highpass: float | None = None, high_width: float | None = None, lowpass: float | None = None, low_width: float | None = None, window: Windows = 'hann', polyorder: int | None = 0, resample_freq: float = 1000.0, up_sample=3, start: int = 0, end: int = 0)
```

#### `SpkLFPManager.index_to_time` *(inherited)*

```python
index_to_time(index, fs, output_type: Literal['sample', 'ms', 'sec'])
```

#### `SpkLFPManager.isttc` *(inherited)*

```python
isttc(dt: float = 25, start_lag: float | None = None, nlags: int = 50, max_lag: float = 1000.0, sttc_limit: float = 1.0, start: int = 0, end: int = 0, output_type: OUTPUT_TYPE = 'ms', fs: float = 40000.0, accepted: bool = False)
```

#### `SpkLFPManager.lfp_burst_stats` *(inherited)*

```python
lfp_burst_stats(bands: dict[str, tuple[int, int] | tuple[float, float]], calc_average: bool = True, map_channel: bool = False, probe: str = 'none')
```

#### `SpkLFPManager.lfp_burst_stats_channel` *(inherited)*

```python
lfp_burst_stats_channel(channel: int, bands: dict[str, tuple[int, int] | tuple[float, float]], calc_average: bool = True, ref_type: Literal['none', 'cmr', 'car'] = 'cmr', ref_probe: str = 'all', map_channel=True, probe: str = 'all', start: int = 0, end: int = 0)
```

#### `SpkLFPManager.load_kilosort` *(inherited)*

```python
load_kilosort(file_directory, load_type: LoadType = 'r+', matlab_indexing: bool = False)
```

Load kilosort output. Set matlab_indexing=True only for output from
MATLAB versions of kilosort (1-based spike times). Kilosort 4 is 0-based.

#### `SpkLFPManager.load_ks_data` *(inherited)*

```python
load_ks_data(load_type: LoadType = 'r+', matlab_indexing: bool = False)
```

Load Kilosort output into the manager attributes via `KilosortLoader`.

#### `SpkLFPManager.lziv_complexity` *(inherited)*

```python
lziv_complexity(bin_size=1, jitter=1, start: int = 0, end: int = 0, accepted: bool = False)
```

#### `SpkLFPManager.multichan_acq` *(inherited)*

```python
multichan_acq(acq_type: Literal['spike', 'lfp', 'wideband'], channels: ArrayLike | int | None = None, average: None | Callable = None, ref_type: RefType = 'cmr', ref_probe: str = 'all', map_channel: bool = False, probe: str = 'all', whiten: bool = False, start: int = 0, end: int = 0)
```

#### `SpkLFPManager.phase_changes` *(inherited)*

```python
phase_changes(freq_bands: dict[str, list | np.ndarray | tuple], sxx_type: Literal['cwt', 'hilbert'], channel: int, ref_type: Literal['none', 'cmr', 'car'] = 'cmr', ref_probe: str = 'all', map_channel=True, probe: str = 'all', start: int = 0, end: int = 0)
```

#### `SpkLFPManager.probe_channels` *(inherited)*

```python
probe_channels(probe: str)
```

``[chan0, chan1)`` channel-index range of ``probe``.

#### `SpkLFPManager.pxx` *(inherited)*

```python
pxx(channel: int, pxx_type: Literal['cwt', 'periodogram', 'multitaper', 'welch'], scaling: Literal['complex', 'amplitude', 'power', 'psd', 'asd'] = 'complex', ref_type: Literal['none', 'cmr', 'car'] = 'cmr', ref_probe: str = 'all', map_channel: bool = False, probe: str = 'all', start: int = 0, end: int = 0)
```

#### `SpkLFPManager.sample_rate` *(inherited)*

```python
sample_rate(channel: int = 0)
```

Wideband sample rate (Hz) of ``channel``.

#### `SpkLFPManager.save_kilosort_bin` *(inherited)*

```python
save_kilosort_bin(probe: str | None = None, chunk_size: int | None = None, save_path: str | Path = '')
```

#### `SpkLFPManager.save_properties_phy` *(inherited)*

```python
save_properties_phy(fs: int = 40000, center: int = 41, nchans: int = 4, total_chans: int = 64, start: int = 0, end: int = 0)
```

#### `SpkLFPManager.save_templates` *(inherited)*

```python
save_templates(nchans: int = 4, waveform_length: int = 82, center: int = 41, ref_type: Literal['none', 'cmr', 'car'] = 'cmr', ref_probe: str = 'all', map_channel: bool = False, probe: str = 'all', start: int = 0, end: int = 0, chunk_size: int = 240000, dtype: Literal['f64', 'f32', 'f16', 'i32', 'i16'] = 'f32')
```

#### `SpkLFPManager.set_accepted_units` *(inherited)*

```python
set_accepted_units(accepted_units: list[bool] | NDArray[np.bool])
```

#### `SpkLFPManager.set_callback` *(inherited)*

```python
set_callback(callback: Callable)
```

#### `SpkLFPManager.set_channel_map` *(inherited)*

```python
set_channel_map(chan_map: str | Path | np.ndarray, probe: str = 'None')
```

Set the probe channel map from a .csv or .txt file. Excel files are not accepted. The channel map must be a single row or column of numbers.

**Parameters:**

- **chan_map** (`str | Path | np.ndarray`) — Filename, Path or np.ndarray containing channel map.
- **probe** (`str`, default: `'None'`) — Name of the probe. Defaults to "None".

**Raises:**

- `ValueError` — _description_

#### `SpkLFPManager.set_channel_map_from_array` *(inherited)*

```python
set_channel_map_from_array(chan_map, probe: str = 'None')
```

#### `SpkLFPManager.set_channel_map_from_file` *(inherited)*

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

#### `SpkLFPManager.set_cwt` *(inherited)*

```python
set_cwt(f0: int = 1, f1: int = 110, fn: int = 200, scaling: Literal['log', 'linear'] = 'log', gauss_sd: float = 5.0, sigma: float = -1, n_cycles: float = 7.0, norm: bool = True, zero_mean: bool = True, imaginary: bool = False, dtype: Literal['complex64', 'complex128'] = 'complex64', nthreads: int = -1)
```

#### `SpkLFPManager.set_end` *(inherited)*

```python
set_end(end: int)
```

Set the end of the analysis window in samples.

**Parameters:**

- **end** (`int`) — Sample to end the analysis window.

**Raises:**

- `ValueError` — If ``end`` exceeds the recording length.

#### `SpkLFPManager.set_file_attr` *(inherited)*

```python
set_file_attr(attr, data)
```

Deprecated HDF5 escape hatch; use the store/state contracts.

#### `SpkLFPManager.set_file_dataset` *(inherited)*

```python
set_file_dataset(name, data)
```

Deprecated HDF5 escape hatch; use the store/state contracts.

#### `SpkLFPManager.set_filter` *(inherited)*

```python
set_filter(acq_type: Literal['spike', 'lfp'], filter_type: Filters = 'butterworth_zero', order: int | None = None, highpass: float | None = None, high_width: float | None = None, lowpass: float | None = None, low_width: float | None = None, window: Windows = 'hann', polyorder: int | None = 0, sample_rate: float = 40000, up_sample=3, notch_filter: bool = False, notch_freq: float = 60.0, notch_q: float = 30.0)
```

#### `SpkLFPManager.set_freq_bands` *(inherited)*

```python
set_freq_bands(freq_dict)
```

#### `SpkLFPManager.set_grp_attr` *(inherited)*

```python
set_grp_attr(grp_name, attr, data)
```

Deprecated HDF5 escape hatch; use `AnalysisState.set_value`.

#### `SpkLFPManager.set_grp_dataset` *(inherited)*

```python
set_grp_dataset(grp_name, name, data)
```

Deprecated HDF5 escape hatch; use `AnalysisState.set_data`.

#### `SpkLFPManager.set_multitaper` *(inherited)*

```python
set_multitaper(NW: float = 2.5, BW: float | None = None, adaptive: bool = False, jackknife: bool = True, low_bias: bool = True, sides: str = 'default', NFFT: int | None = None)
```

#### `SpkLFPManager.set_periodgram` *(inherited)*

```python
set_periodgram(nfft: int = 2048, window=('tukey', 0.25), scaling: Literal['density', 'spectrum'] = 'density')
```

#### `SpkLFPManager.set_probe` *(inherited)*

```python
set_probe(probe: str, array: np.ndarray | list)
```

#### `SpkLFPManager.set_spectral_settings` *(inherited)*

```python
set_spectral_settings(pxx_type: Literal['cwt', 'periodogram', 'multitaper', 'welch', 'spectrogram'], **kwargs)
```

#### `SpkLFPManager.set_spectrogram` *(inherited)*

```python
set_spectrogram(nperseg: int = 2048, noverlap: int = 0, nfft: int = 2048, window=('tukey', 0.25), scaling: str = 'density')
```

#### `SpkLFPManager.set_start` *(inherited)*

```python
set_start(start: int = 0)
```

Set the start of the analysis window in samples.

**Parameters:**

- **start** (`int`, default: `0`) — Sample to start the analysis window. Defaults to 0.

#### `SpkLFPManager.set_welch` *(inherited)*

```python
set_welch(nperseg: int = 2048, noverlap: int = 0, nfft: int = 2048, window: str | tuple[str, float] = ('tukey', 0.25), scaling: str = 'density')
```

#### `SpkLFPManager.stpr` *(inherited)*

```python
stpr(sigma: float, bin_size: int = 1, stpr_width: int = 500, accepted: bool = False, fs: float = 40000, start: int = 0, end: int = 0)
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

#### `SpkLFPManager.sxx` *(inherited)*

```python
sxx(channel: int, sxx_type: Literal['cwt', 'spectrogram'], scaling: Literal['complex', 'amplitude', 'power', 'psd', 'asd'] = 'complex', ref_type: Literal['none', 'cmr', 'car'] = 'cmr', ref_probe: str = 'all', map_channel: bool = False, probe: str = 'all', start: int = 0, end: int = 0)
```

#### `SpkLFPManager.synchronous_periods` *(inherited)*

```python
synchronous_periods(threshold: float = 3.0, threshold_type: Literal['relative', 'absolute'] = 'relative', min_length: float = 0, window: spkf.Windows = 'gaussian', sigma: float = 200, method: spkf.Methods = 'convolve', fs: float = 40000.0, nperseg: int = 1, start: int = 0, end: int = 0, accepted: bool = False)
```

#### `SpkLFPManager.virtual_ref` *(inherited)*

```python
virtual_ref(ref_type: RefType, probe: str)
```

Precomputed ``cmr``/``car`` reference trace of ``probe``.
