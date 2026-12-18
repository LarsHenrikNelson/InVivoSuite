# `invivosuite.acq.store.nwb_store`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/store/nwb_store.py)

NWB write backend: create NWB files from InVivoSuite recordings.

This module (with the rest of ``invivosuite.acq.store``) is the only place in
the package that imports pynwb; the import is lazy and lives inside the
functions so the package works without the optional dependency (install with
``pip install invivosuite[nwb]``). Two entry points match the analysis
workflow:

- `export_nwb` creates an NWB file from a homebrew HDF5 recording (or any
  ``RecordingStore``/manager): the wideband channels become an
  `ElectricalSeries` in ``acquisition`` and every analog-input (``ai``)
  channel — e.g. the signals that drive lasers for optogenetic stimulation —
  becomes a `TimeSeries` in ``acquisition``. Analysis settings are NOT
  written into the file (they stay in the homebrew HDF5 / YAML sidecar), so
  exported files are publication-ready without a scratch-cleanup pass.
- `add_kilosort_units` appends Kilosort output to an existing NWB file as a
  ``Units`` table (pynwb's supported in-place addition: open in ``r+``,
  add containers, write back), e.g. after sorting the exported file with
  SpikeInterface.

Schema mapping (homebrew -> NWB):

- ``acqs`` (int16, chan-major) -> ``ElectricalSeries.data`` (time-major,
  transposed through a `DataChunkIterator`, so only one block of samples is
  ever in memory). int16 counts are kept: ``channel_conversion`` carries the
  per-channel scaling folded to volts (``coeffs`` times the recorded unit's
  factor, e.g. uV -> 1e-6) and ``conversion``/``offset`` are 1.0/0.0, so
  ``data * channel_conversion + offset`` is volts.
- ``means`` (per-channel DC) -> ``electrodes`` custom column
  ``invivo_mean_v``; NWB only has a scalar ``offset``, so the per-channel DC
  is preserved as metadata instead of being baked into the int16 data.
- ``sample_rate``/``timestamps`` -> ``starting_time`` + ``rate`` (all
  wideband channels must share one rate; asserted).
- ``wb_channels``/``enabled`` -> ``electrodes`` custom columns;
  ``probes/<name>`` -> one ``ElectrodeGroup`` per probe on a single
  ``Device``.
- ``ai/acq|fs|coeffs|units|timestamps|names`` -> one ``TimeSeries`` per
  analog-input channel in ``acquisition`` (per-channel rate and scaling;
  int16 counts with ``conversion`` = the recorded coefficient).
- root attrs ``id``/``sex``/``genotype`` -> ``Subject`` fields; ``date``
  (``YYYY_MM_DD``) -> ``session_start_time`` (file mtime as fallback).

## Functions

### `export_nwb`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/store/nwb_store.py#L241)

```python
export_nwb(recording, nwb_path: str | Path | None = None, *, overwrite: bool = False, session_description: str = 'InVivoSuite converted recording', identifier: str | None = None, subject_id: str | None = None, session_start_time=None, block_samples: int | None = None, compression: str | None = 'gzip', compression_opts: int | None = 4, callback=None) -> Path
```

Write a recording to an NWB file.

The wideband channels become an `ElectricalSeries` and every
analog-input channel (the homebrew ``ai`` group, e.g. optogenetic laser
drives) becomes a `TimeSeries`, both in the ``acquisition`` group.
Analysis settings are deliberately not written; they remain in the
homebrew HDF5/YAML sidecar. Data is streamed block-by-block, so peak
memory is one block of samples, not the recording.

**Parameters:**

- **recording** — Path to a homebrew HDF5 recording, an `AcqManager` (any subclass), or a ``RecordingStore`` (with optional ``AnalysisState``).
- **nwb_path** (`str | Path | None`, default: `None`) — Output ``.nwb`` path; defaults to next to the recording with an ``.nwb`` suffix.
- **overwrite** (`bool`, default: `False`) — Replace an existing output file (default: refuse).
- **session_description** (`str`, default: `'InVivoSuite converted recording'`) — NWB ``session_description``.
- **identifier** (`str | None`, default: `None`) — NWB ``identifier``; defaults to the ``id`` file attribute or the recording file stem.
- **subject_id** (`str | None`, default: `None`) — ``Subject.subject_id``; defaults to the ``id`` attribute.
- **session_start_time** (, default: `None`) — ``session_start_time``; defaults to the ``date`` attribute (``YYYY_MM_DD``), then the file mtime, then now (UTC).
- **block_samples** (`int | None`, default: `None`) — Wideband samples per streamed write block; defaults to roughly a 2 MB chunk for the channel count.
- **compression** (`str | None`, default: `'gzip'`) — HDF5 compression filter for the wideband dataset (``"gzip"`` default; None disables compression).
- **compression_opts** (`int | None`, default: `4`) — GZip compression level (1-9).
- **callback** (, default: `None`) — Progress callable receiving status strings.

**Returns:**

- `Path` — The output path.

**Raises:**

- `ImportError` — When pynwb is not installed (see the module docstring).
- `FileExistsError` — When ``nwb_path`` exists and ``overwrite`` is False.
- `ValueError` — When wideband channels do not share a single sample rate, or no output path can be derived.

### `add_kilosort_units`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/acq/store/nwb_store.py#L543)

```python
add_kilosort_units(nwb_path: str | Path, ks_dir: str | Path, *, matlab_indexing: bool = False, accepted_only: bool = False, add_templates: bool = True, add_amplitudes: bool = True, callback=print) -> None
```

Append Kilosort output to an existing NWB file as a ``Units`` table.

Spike times are converted from wideband sample indices to seconds using
the exported ElectricalSeries rate and starting time. Intended for the
sort-after-export workflow (e.g. sorting the NWB file with
SpikeInterface, or a ``save_kilosort_bin`` binary): create the NWB file
first, sort, then call this once.

**Parameters:**

- **nwb_path** (`str | Path`) — Path of the NWB file to update in place.
- **ks_dir** (`str | Path`) — Kilosort output directory.
- **matlab_indexing** (`bool`, default: `False`) — Subtract 1 from spike times (MATLAB Kilosort output is 1-based; Kilosort 4 is already 0-based).
- **accepted_only** (`bool`, default: `False`) — Add only units flagged in ``accepted_units.npy``.
- **add_templates** (`bool`, default: `True`) — Store each unit's dominant Kilosort template as the ``waveform_mean`` column.
- **add_amplitudes** (`bool`, default: `True`) — Store the per-unit mean Kilosort amplitude.
- **callback** (, default: `print`) — Progress callable (KilosortLoader warnings route here).

**Raises:**

- `ImportError` — When pynwb is not installed (see the module docstring).
- `ValueError` — When the file already contains a Units table or has no ElectricalSeries to take the sample rate from.
