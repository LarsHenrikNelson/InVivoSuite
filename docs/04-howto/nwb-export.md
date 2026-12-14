# NWB export

NWB support is an optional extra (`pip install invivosuite[nwb]`); pynwb is
imported lazily inside the functions, so the rest of the package never
needs it. All NWB code lives in `invivosuite.acq.store.nwb_store` — the
format-aware corner of the package.

## Export a recording

```python
from invivosuite.acq.store.nwb_store import export_nwb

out = export_nwb(
    "session.hdf5",     # a path, any AcqManager, or a RecordingStore
    session_description="baseline resting recording",
    overwrite=False,
)
```

What lands in the file:

- wideband channels → an `ElectricalSeries` in `acquisition`, streamed
  block-by-block (peak memory is one block, so recordings that barely fit
  in RAM export fine);
- every analog-input (`ai`) channel — e.g. the laser drives for
  optogenetic stimulation — → one `TimeSeries` in `acquisition`;
- per-channel scaling folded into `channel_conversion` (data resolves to
  volts); per-channel DC preserved as an `invivo_mean_v` electrodes column;
- probes → `ElectrodeGroup`s; `id`/`sex`/`genotype`/`date` → `Subject` /
  session metadata.

**Analysis settings are deliberately not written** — they stay in the
homebrew HDF5 / YAML sidecar, so exported files are publication-ready
without a scratch-cleanup pass.

## Append Kilosort units

The intended workflow is sort-after-export: export the NWB, sort it (e.g.
with SpikeInterface, which reads the file directly), then append once:

```python
from invivosuite.acq.store.nwb_store import add_kilosort_units

add_kilosort_units(
    "session.nwb",
    "kilosort_out/",
    matlab_indexing=False,  # True for Matlab-era (1-based) output
    accepted_only=True,     # only units flagged in accepted_units.npy
)
```

Spike times are converted from wideband sample indices to seconds using
the exported `ElectricalSeries` rate and starting time; each unit's
dominant template and mean amplitude can be stored as `Units` columns.

For the full schema mapping, see the
[`nwb_store` reference page](../05-reference/api/invivosuite-acq-store-nwb_store.md).
The NWB *read* path (opening NWB files as a `RecordingStore`) is on the
roadmap but not yet scheduled.
