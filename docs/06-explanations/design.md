(design-notes)=

# Design notes

Why the package is shaped the way it is. This page is the user-facing
version of `AGENTS.md` (the repository's engineering guide) — the parts
that explain behavior rather than process.

## Plain NumPy end to end

InVivoSuite intentionally avoids `neo` and `quantities`. Everything is
plain NumPy arrays: `(n_chans, n_samples)` with time along axis 1, spike
times as sample indices, frequencies in Hz, times in seconds. The benefit
is speed and composability — no unit-array bookkeeping in hot loops, and
every function composes with NumPy/SciPy directly. The cost is that
conventions must be explicit; they are collected in
[Conventions and gotchas](conventions.md).

## Two layers, one contract

```text
SpkLFPManager ─── the full stack (spike + LFP + spike–LFP)
 ├── LFPManager  ─── spectral settings + LFP analyses
 ├── SpkManager  ─── Kilosort loading + spike analyses
 └── AcqManager  ─── extraction orchestration (base)
        │
        └── store seam: RecordingStore + AnalysisState contracts
              ├── HDF5Store (homebrew format; recording + state in one file)
              ├── YamlState (human-readable settings sidecar)
              ├── InMemoryStore (testing)
              └── nwb_store (NWB write path; read path unscheduled)
```

The **manager layer** owns data access and orchestration: window
resolution, scaling, referencing, filtering, downsampling, chunking,
persistence. It contains no format code — all persistence goes through
`self.store` / `self.state`, so the analysis classes are format-agnostic
by construction. `tests/test_store_contract.py` runs the same analysis
battery on an in-memory store and the HDF5 fixture and requires identical
results.

The **function layer** (`invivosuite.functions.*`, `invivosuite.csd`,
`invivosuite.spectral`) holds the pure numeric kernels: arrays in, arrays
out, no HDF5, no managers. They are testable without any recording file
and usable entirely on their own.

## Why the synthetic fixtures matter

The test suite and the docs tutorials build recordings from
`invivosuite.functions.simulation.laminar_sim`: gamma with depth-varying
phase, common-mode theta, injected spike trains with known templates —
plus the *ground truth* (clean LFP, spike times, templates). This is what
lets the principles chapters show right-vs-wrong comparisons and lets CI
verify every documented example without a single real recording.

## Chunking and progress

Long recordings are processed in bounded-memory chunks (see
`extract_waveforms`, `get_clean_lfp`, `export_nwb`): each chunk is padded
by one template/filter window so events straddling boundaries are handled,
then trimmed. Managers report progress through `manager.set_callback(fn)`;
pass `lambda message: None` to silence.

## Where decisions are tracked

Work is tracked one project per file under `roadmap/` (indexed in
`ROADMAP.md`), with acceptance criteria per phase. The
[changelog](../07-changelog.md) distills the user-visible outcomes.
