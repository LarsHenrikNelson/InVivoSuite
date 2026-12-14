# `invivosuite.functions.spike_lfp_functions.spike_removal`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/spike_lfp_functions/spike_removal.py)

Multichannel spike removal from wideband / LFP-band data.

Methods for eliminating the broadband contamination spikes leave in the
LFP — mandatory before CSD (a spatial high-pass that *sharpens* single-
contact artifacts) and before any gamma-band (30-100 Hz) phase analysis
(spike power bleeds far below the spike band; see Scheffer-Teixeira et al.
2013, J. Neurosci. 33:1535; Zanos, Mineault & Pack 2011, J. Neurophysiol.
105:474; David, Malaval & Shamma 2010, Comput. Intell. Neurosci.
2010:393019; Banaie Boroujeni, Tiesinga & Womelsdorf 2019, J. Neurosci.
Methods 330:108485).

Two complementary mechanisms, combined by the "hybrid" default:
1. **Per-spike LSQ-scaled multichannel template subtraction** — preserves the
   underlying LFP inside spike windows. Scales are fit per event (and per
   channel with ``spatial_scale="per_channel"``), largest amplitude first, so
   overlapping spikes are handled in the canonical order.
2. **Windowed repair of residual transients**, using scipy interpolators or
   a cross-channel "spatial" fill that borrows the waveform (hence phase)
   from uncontaminated neighbor contacts.

Benchmark findings on the synthetic laminar ground truth
(``tests/test_spike_removal.py``; gamma 45-85 Hz local phase error, radians):
- medium-and-high-quality bands require subtraction: template/hybrid reduce
  the contaminated phase error ~10x, while interpolation-only barely improves
  it — the band-limited ringing of each spike extends past any reasonable
  gap window, so interpolation anchors near events are themselves
  contaminated (consistent with the literature consensus that cut-and-
  interpolate is only safe below ~25 Hz).
- interpolation's proper role is repairing *residual* transients after
  subtraction: with the cross-channel spatial fill ('hybrid' +
  ``interpolation_kind='spatial'``) performance matches pure subtraction,
  and it tolerates Kilosort misses.
- among pure temporal gap repairs, PCHIP is the robust modern default
  (shape-preserving, no overshoot); CubicSpline/Akima can ring badly on
  noisy oscillatory anchors during long-gap repair and should be used with
  care; plain linear is competitive only for short gaps on slow bands.

All functions take/return plain NumPy arrays shaped (n_chans, n_time) and
are manager-independent (testable without HDF5). Kilosort conventions
(82-sample templates, center 41) are the defaults but every parameter is
exposed.

## Functions

### `template_channel_masks`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/spike_lfp_functions/spike_removal.py#L66)

```python
template_channel_masks(templates, rel_tol=0.05)
```

Channels each template meaningfully covers.

A spike contaminates its channels *and* neighbors; subtraction should
only run where the template has real energy, otherwise LSQ fits noise on
far channels. Coverage = channel energy >= rel_tol * max channel energy.

**Parameters:**

- **templates** (`np.ndarray(n_templates, window, n_chans)`)
- **rel_tol** (`float`, default: `0.05`)

**Returns:**

- `np.ndarray (n_templates, n_chans), float64 of 0/1 (numba-friendly).` — 

### `subtract_templates`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/spike_lfp_functions/spike_removal.py#L158)

```python
subtract_templates(acq, spike_times, template_idx, templates, masks=None, center=TEMPLATE_CENTER, spatial_scale: SpatialScale = 'per_channel', amplitudes=None, copy=True)
```

Subtract per-spike LSQ-scaled multichannel templates from `acq`.

Scales are fit on the actual data (least squares over template-covered
channels), so template/data amplitude mismatches — e.g. from Kilosort
gain conventions, drift or amplitude jitter — are absorbed per event.
Spikes are subtracted largest-first so overlapping waveforms see
progressively cleaned data.

**Parameters:**

- **acq** (`np.ndarray(n_chans, n_time)`) — Data to clean (wideband or band-limited). Data and templates must be in the same band/scale; manager wiring band-passes both with the same settings before calling this.
- **spike_times** (`np.ndarray(n_spikes)`) — Zero-based sample indices; window = ``[spike_time - center, spike_time - center + window)``.
- **template_idx** (`np.ndarray(n_spikes)`)
- **templates** (`np.ndarray(n_templates, window, n_chans)`)
- **masks** (`np.ndarray | None`, default: `None`) — From `template_channel_masks`; computed when None.
- **spatial_scale** (`('global', per_channel)`, default: `'global'`) — 'global': one scale per spike fit jointly over covered channels (constrained, robust). 'per_channel': independent per-channel scales (tailored to drift changing the spatial profile).
- **amplitudes** (`np.ndarray | None`, default: `None`) — Optional per-spike amplitude hints, used only for ordering.
- **copy** (`bool`, default: `True`) — Operate on a copy (True) or in place (False).

**Returns:**

- **cleaned** `np.ndarray (n_chans, n_time) float64` — 
- **scales** `np.ndarray(n_spikes)` — Fitted scales in the *original* spike order (mean of per-channel scales for 'per_channel' mode).

### `spike_triggered_average`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/spike_lfp_functions/spike_removal.py#L235)

```python
spike_triggered_average(acq, spike_times, clusters=None, window=TEMPLATE_LEN, center=TEMPLATE_CENTER)
```

Mean waveform around spikes (per cluster, or the grand mean) in the
band of the supplied `acq` — the data-derived template estimate that
captures the spike's low-frequency 'foot' in the band of interest.

**Returns:**

- **templates** `np.ndarray(n_clusters or 1, window, n_chans)` — 
- **cluster_ids** `list[int] (-1 when clusters is None)` — 

### `detect_spike_windows`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/spike_lfp_functions/spike_removal.py#L280)

```python
detect_spike_windows(acq, threshold=6.0, guard=TEMPLATE_LEN)
```

Detect transient (spike-residual) intervals per channel.

A sample is flagged when ``|x - median| > threshold * MAD`` (per-channel
robust scale, 1.4826-normalized); flagged samples are dilated by `guard`
and merged into windows. Cheap and vectorized.

**Returns:**

- **windows** `list[np.ndarray], per channel (n_windows, 2) arrays of` — [start, stop) sample indices.

### `interpolate_windows`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/spike_lfp_functions/spike_removal.py#L326)

```python
interpolate_windows(acq, windows, kind='pchip')
```

Repair masked windows with modern scipy interpolators.

Unlike the linear interpolation used by older spike-removal methods,
PCHIP (shape-preserving) and Akima avoid spurious oscillations near the
sharp gap edges, and cubics give smooth transitions — measurably better
phase fidelity in the gamma band.

**Parameters:**

- **acq** (`np.ndarray(n_chans, n_time)`)
- **windows** (`per-channel (n, 2) [start, stop) windows, e.g. from`) — `detect_spike_windows` or explicit spike windows.
- **kind** (`(linear, cubic, pchip, akima)`, default: `'linear'`) — 'cubic' uses a not-a-knot CubicSpline over the clean samples; gaps at the recording edges hold the nearest clean value (no extrapolated wildness).

**Returns:**

- **cleaned** `np.ndarray (n_chans, n_time) float64 (copy; gaps repaired)` — 

### `merge_windows`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/spike_lfp_functions/spike_removal.py#L386)

```python
merge_windows(windows_a, windows_b, n_time)
```

Union of two per-channel window lists (both (n, 2) [start, stop)).

### `spike_windows`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/spike_lfp_functions/spike_removal.py#L409)

```python
spike_windows(spike_times, spike_template_idx, templates=None, center=TEMPLATE_CENTER, window=None, n_chans=None, guard=0)
```

Per-channel [start, stop) windows around spikes on their covered
channels (or every channel when templates is None), dilated by `guard`
samples so the band-limited ringing adjacent to each spike lands inside
the window too.

### `spatial_fill`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/spike_lfp_functions/spike_removal.py#L444)

```python
spatial_fill(acq, windows, flank=40, return_unrepaired=False)
```

Cross-channel reconstruction of masked samples.

The LFP is spatially smooth across 50-100 um contacts while spikes are
ultra-local, so the waveform (hence the *phase*) of a contaminated
segment can be borrowed from uncontaminated neighbors. For each channel's
masked segment, anchor channels are those with no overlapping window;
the segment is rebuilt by linear interpolation across depth between the
nearest clean anchors on either side (or copied from the single nearest
anchor), then gain-aligned to the channel using its clean flanks. This is
the window-localized cousin of Zanos-style neighbor substitution.

Segments with no usable anchors are left untouched and (with
``return_unrepaired=True``) reported back, so a temporal fallback can
repair only those.

### `remove_spikes`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/spike_lfp_functions/spike_removal.py#L517)

```python
remove_spikes(acq, spike_times=None, template_idx=None, templates=None, spike_channels=None, method: RemovalMethod = 'hybrid', spatial_scale: SpatialScale = 'per_channel', interpolation_kind: InterpolationKind = 'pchip', center=TEMPLATE_CENTER, window=TEMPLATE_LEN, window_guard=0, detection_threshold=6.0, detection_guard=None, detect_on=None, return_diagnostics=False)
```

Remove spikes from a multichannel recording chunk.

**Parameters:**

- **acq** (`np.ndarray(n_chans, n_time)`) — Wideband or band-limited data (same band/scale as `templates`).
- **spike_times** (, default: `None`) — Detected spikes (all clusters) and their multichannel templates; `template_idx` selects each spike's template (single template when None).
- **template_idx** (, default: `None`) — Detected spikes (all clusters) and their multichannel templates; `template_idx` selects each spike's template (single template when None).
- **templates** (, default: `None`) — Detected spikes (all clusters) and their multichannel templates; `template_idx` selects each spike's template (single template when None).
- **method** (`(template, interpolate, hybrid)`, default: `'template'`) — 'template': LSQ-scaled multichannel subtraction (preserves the LFP inside spike windows). 'interpolate': cut windows around each spike (dilated by `window_guard`) and repair them with the chosen interpolator; no templates needed. 'hybrid' (recommended): subtraction, then a robust MAD detector pass over the residual repairing ONLY leftover transients (undetected or mis-scaled spikes) — windows subtraction already cleaned are kept.
- **spatial_scale** (`('global', per_channel)`, default: `'global'`) — See `subtract_templates`.
- **interpolation_kind** (`(linear, cubic, pchip, akima, spatial)`, default: `'linear'`) — Temporal gap repair, or cross-channel reconstruction ('spatial', falling back to PCHIP where no clean neighbor exists).
- **window_guard** (`int`, default: `0`) — Dilation (samples) of the per-spike windows in 'interpolate' mode, so the post-bandpass ringing adjacent to spikes is repaired as well.
- **detect_on** (`np.ndarray | Callable | None`, default: `None`) — Residual detection must run on a spike-band view (spikes are hidden by the LFP in the wideband robust scale). Pass either a pre-filtered array to use for detection as-is, or a callable applied to the *cleaned* chunk (e.g. ``lambda x: butterworth_zero(x, 4, fs, highpass=300)``) so only leftover transients — not properly subtracted spikes — trigger the repair. Defaults to the cleaned chunk itself.

**Returns:**

- **cleaned** `np.ndarray (n_chans, n_time) float64` — 
- **diagnostics** `dict, with ``return_diagnostics=True`` (fitted-scale` — statistics and window counts per stage).
