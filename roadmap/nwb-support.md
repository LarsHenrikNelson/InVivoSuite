# NWB support (read path + state backends)

Status: in flight (Phase 5a/5b — export + Units append — implemented; Phase 4
read path unscheduled)
Depends on: acq-store-decoupling.md
Next: Phase 4 read path (unscheduled — start only when asked)

## Motivation

Read (and later write) NWB files through the same manager API as the homebrew
HDF5 format, now that the storage seam exists.

## Design

- `pynwb` is an **optional extra** (`pip install invivosuite[nwb]`), imported
  lazily inside `nwb_store.py` (same pattern as the PL2 DLL imports).
- `NwbStore(RecordingStore)`: wideband from `ElectricalSeries`
  (time-major → transposed on read; block reads + caching because per-channel
  random access is strided), scaling from `conversion`/`channel_conversion`/
  `offset`, probes from `ElectrodeGroup`/`electrodes`, rate from
  `starting_time`/`rate`. Per-series rate: assert uniform fs across used
  channels for v1.
- State backends behind the existing `AnalysisState` contract:
  - **YAML sidecar (recommended default)** — `<recording>.invivo.yaml` via
    `store/yaml_store.py` (already implemented for HDF5 recordings; the same
    file works unchanged for NWB ones). Human-readable, diffable, git-able
    provenance record; keeps the NWB file pristine, which sidesteps NWB's
    lack of per-analysis settings support entirely. A `state=` constructor
    flag picks the backend; legacy HDF5 recordings adopt on first open.
  - **scratch** (optional alternative for files we wrote): settings as
    scratch DynamicTables via in-place `r+` appends — the record travels
    inside the NWB file itself. NWB guidance: scratch is for non-shared,
    non-standardized state; strip it when exporting for publication. Prefer
    this only when a single self-contained file matters more than
    diffability.
  - **companion** (later, optional): `nwbfile.copy()` + external links for
    derived series (clean LFP, CSD) without duplicating the wideband.
- `open_recording(path)` factory sniffs homebrew vs NWB; `NwbUnitsLoader`
  fills the `SpkData` container from `Units` (spike times are **seconds** →
  `round((t - starting_time) * fs)` samples, clipped; matlab_indexing is
  irrelevant for NWB).

## Schema mapping (homebrew → NWB)

| Homebrew | NWB home | Caveat |
|---|---|---|
| `acqs` (int16, chan-major) | `ElectricalSeries.data` (time-major) | transpose in backend; cache block reads |
| `coeffs` | `ElectricalSeries.channel_conversion` | per-channel, fits exactly |
| `means` | `electrodes` custom column `invivo_mean_v` | per-channel DC not representable in NWB's scalar offset; kept as metadata, not baked into int16 data |
| `sample_rate` | `starting_time` + `rate` | per-series, assert uniform |
| `timestamps` | `starting_time`/`timestamps` | — |
| `wb_channels`/`units`/`enabled` | `electrodes` table (+ custom columns) | — |
| `ai/acq|fs|coeffs|units|timestamps|names` | one `TimeSeries` per analog-input channel in `acquisition` | laser-drive signals; per-channel conversion/rate/starting time |
| `probes/<name>` | `Device` + `ElectrodeGroup` | — |
| `channel_maps/<probe>` | electrode ordering / sidecar | analysis-state remap |
| `cmr`/`car` traces | `processing/ecephys` series (`filtering` text) | derived data |
| spike/lfp + spectral settings | scratch DynamicTables (lab-internal) | strip for publication; `ndx-` extension only if shared |
| analysis window `start`/`end` | `TimeIntervals` (intervals) or sidecar | not an NWB-file concept |
| `lfp_bursts/<channel>` | `TimeIntervals` + columns, or scratch | — |
| `csd/<probe>` geometry | `electrodes` rel_x/y or scratch | — |
| `date/sex/id/genotype` attrs | `NWBFile`/`Subject` standard fields | proper home, queryable |
| Kilosort `spike_times` (samples) | `Units.spike_times` (seconds) | round-trip via fs; templates/amplitudes usually absent from generic NWB → spike removal/CSD need rich Units columns or a companion KS dir |
| filter/spectral settings, bursts, window, CSD geometry | **YAML sidecar** (`<recording>.invivo.yaml`) | backend-neutral provenance record; scratch only as an opt-in alternative |

## Phases

- [ ] **Phase 4 — Read path.** `NwbStore` + sidecar/scratch `AnalysisState` +
      `open_recording` + `NwbUnitsLoader`. *Acceptance:* test builds a tiny
      synthetic NWB file (pynwb) and verifies `acq`, `multichan_acq`,
      `get_cluster_spike_times` against ground truth;
      `pytest.importorskip("pynwb")`.
- [x] **Phase 5a — Export (`export_nwb`, store/nwb_store.py).** Homebrew →
      NWB: wideband `ElectricalSeries` (int16, time-major, streamed
      block-by-block through an hdmf `GenericDataChunkIterator`, so peak
      memory is one block) with `channel_conversion` = coeffs folded to
      volts via the recorded unit (uV → 1e-6); the per-channel DC (`means`,
      not representable in NWB's scalar offset) is kept as an `electrodes`
      custom column `invivo_mean_v`; probes → `Device`/`ElectrodeGroup`;
      analog-input (``ai``) channels → one `TimeSeries` per channel in
      ``acquisition`` (per-channel conversion/rate/starting time; the
      optogenetic laser-drive signals); file attrs → `Subject` /
      `session_start_time`. Analysis state is deliberately NOT written into
      the file (stays in the HDF5/YAML sidecar), so exports are
      publication-ready. pynwb is the optional `nwb` extra, imported lazily
      inside `store/nwb_store.py` (isolation test stays green).
      *Acceptance:* `tests/test_nwb_export.py` (pynwb importorskip): exact
      wideband/AI round-trip, streaming block-size equivalence, metadata,
      InMemoryStore path, overwrite/rate guards.
- [x] **Phase 5b — Post-sorting Units append (`add_kilosort_units`).**
      Adds Kilosort output to an existing NWB file as a `Units` table
      (pynwb's supported r+ read-add-write pattern; additions only). Spike
      times convert to seconds via the exported series rate/starting time;
      columns: `template_id`, `amplitude`, `celltype`, `accepted`,
      `waveform_mean` (dominant template). Refuses a second append (the
      replace path would need `io.export`). Matches the sort-after-export
      workflow (SpikeInterface reads the exported file via
      `read_nwbfile`).
- [ ] **Phase 5c (later).** Optional typing of laser-drive AI channels as
      `OptogeneticSeries` (core pynwb `pynwb.ogen`) once formal opto
      metadata (device/site/excitation wavelength) is recorded per session.

## Notes

- Verified against pynwb 4.x docs: `ElectricalSeries` has
  `channel_conversion` (per-channel factors) and inherits scalar `conversion`
  / `offset`; scratch supports arrays-with-description, DataFrames/
  DynamicTables and containers, read back via `get_scratch`; `/analysis` is
  not implemented in NWB 2.x and must not be used.
- No ready-made ndx extension for ecephys filter settings exists in the
  community catalog; authoring one is deliberately deferred until a sharing
  use case demands it.
