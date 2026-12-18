# Acq store decoupling (format-agnostic backend seam)

Status: done
Depends on: none
Next: — (follow-on format work lives in `nwb-support.md`)

## Motivation

The homebrew HDF5 reader is fused into `AcqManager` and, through inherited
stringly-typed accessors, into every analysis class (`get_grp_dataset("probes",
...)`, `get_file_dataset("sample_rate", ...)` — ~20 call sites). Adding NWB
compatibility requires a storage seam: the analysis layer must be expressible
against a backend contract alone, so a new backend cannot require touching
analysis code (and vice versa). Enforced mechanically, not by convention.

## Design

Two contracts in `invivosuite/acq/store/base.py` (their docstrings are the
implementation guide for new backends):

- `RecordingStore` — the raw recording: raw unscaled reads (always
  `(n_channels, n_samples)`, absolute indices), scaling metadata
  (`conversion`/`offset`, i.e. `coeffs`/`-means`), sample rate/starting time,
  probe organization, and the precomputed `cmr`/`car` reference traces.
- `AnalysisState` — settings/results persistence: analysis window, settings
  namespaces (filters, spectral settings), named datasets (bursts, CSD
  geometry, channel maps). For HDF5 both contracts live in the recording file
  (historical behavior, unchanged); an NWB backend may split them
  (recording file + sidecar or scratch).

`AcqManager` stays the public facade (`SpkLFPManager(path)` unchanged): it
orchestrates window resolution → scaling → referencing → filtering on top of
`self.store`/`self.state`. `AcqManager.from_store(store)` is the backend-
injected entry point.

## Phases

- [x] **Phase 1 — Extract the HDF5 backend.** `store/hdf5_store.py` holds all
      h5py access and the schema; `AcqManager` keeps every public method as a
      delegating shim; zero behavior change. *Acceptance:* existing test suite
      green unmodified.
- [x] **Phase 2 — Semantic accessors + rewiring.** Analysis classes call
      `probe_channels`/`sample_rate`/`virtual_ref`/state methods instead of
      raw schema strings; window resolution consolidated into
      `_resolve_window`; chunked `avg_acq` reference-slice bug fixed (plus the
      same window-convention bug in `find_lfp_bursts`, `phase_changes`,
      `compute_whitening_matrix`); pure reads open files `"r"` (read-only
      recordings analyze); `tests/test_store_isolation.py` bans h5py and
      schema names outside `store/`. *Acceptance:* suite green incl. new
      regression tests.
- [x] **Phase 3 — Contract tests.** `store/memory.py` (pure-NumPy
      `InMemoryStore`) runs the same analysis battery as the HDF5 fixture and
      must match it bit-for-bit where numerics are identical. *Acceptance:*
      `tests/test_store_contract.py` proves the analysis layer is
      format-agnostic.
- [x] **Phase 4 — Spike-loading seam.** `sorting.py`: `SpkData` container +
      `KilosortLoader` (behavior preserved, incl. side effects that populate
      the KS directory). *Acceptance:* Kilosort-dependent tests green.
- [x] **Phase 5 — YAML state backend (opt-in).** `store/yaml_store.py`: a
      human-readable, diffable `<recording>.invivo.yaml` holding every
      analysis setting/result (analysis window, filter + spectral settings,
      burst params/results, CSD geometry, channel maps, metadata). Scalars
      round-trip natively (real `null`, no `"None"` sentinels); small arrays
      inline as nested lists; writes are load-modify-atomic-replace;
      `adopt_from` copies legacy in-file state on first open (legacy copies
      stay untouched). Opt in with `SpkLFPManager(path, state="yaml")` or by
      passing any `AnalysisState` instance; HDF5 recordings keep same-file
      state by default. `pyyaml` added as a dependency; packaging now uses
      explicit `[tool.setuptools.packages.find]` (the roadmap folder broke
      flat-layout auto-discovery). *Acceptance:* `tests/test_yaml_state.py`
      — round-trip fidelity, adoption, cross-instance persistence,
      fresh-recording flow.

## Notes

- Latent bugs fixed under "no behavior change for window-at-0 files":
  chunked `avg_acq` sliced the virtual reference with the full window
  (`start:end`) while reading per-chunk, ignored `self.start` for the raw
  read, and crashed with the default `chunk_size=0`; `save_kilosort_bin`
  used `shape[1]` (samples) as the row bound for `probe=None`.
- `read_raw(channels=None)` means all channels; channel selection is
  fancy-indexed in the given order (h5py constraint: increasing order for
  list selections, unchanged from the previous direct dataset indexing).
