# AGENTS.md — Guide for AI coding agents working in this repository

InVivoSuite is a Python package (GPLv3) for analyzing in-vivo electrophysiology:
spikes (Kilosort output) and LFPs from multisite silicon probes, stored as HDF5.
It intentionally avoids `neo`/`quantities` unit arrays — everything is plain NumPy.

## Workflow (read first)

- **Definition of done** for any code change — all three must be green
  (the whole set takes ~20 s; pytest dominates):
  `uv run pytest -q` · `uv run ruff check .` · `uv run ty check`.
  While iterating, run the relevant file first (`uv run pytest -q tests/test_x.py`).
- **Where work comes from:** `ROADMAP.md` (status table) → one file per
  project in `roadmap/`. Each file is self-contained: Motivation, phased
  checklist with *Acceptance* checks, Notes. Read only the file for the task.
- **When a phase lands:** tick its checkbox (one-paragraph summary of what
  changed + acceptance evidence), update the project's `Status:` line *and*
  its row in `ROADMAP.md`, and put non-obvious decisions in its Notes. Promote
  a finding into AGENTS.md only if it is a slow-changing invariant or a trap
  every future task could hit.
- **Commits:** Conventional Commits, scoped by area — `feat(ppc): ...`,
  `fix(docs): ...`, `refactor(surrogates): ...`, `test(acq): ...`,
  `docs(roadmap): ...`, `ci: ...`, `chore: ...`. One logical change per commit.
- **Shell (Windows):** PowerShell is primary; Git Bash is also available.
  Don't pipe a long native process through `Select-Object -First N` (it
  kills the process early) — use `-Last N` or `tail`.

## Environment & Commands

- Package manager: **uv**. Python >= 3.10 (repo pins 3.12 via `.python-version`).
- `uv sync` — install/sync the venv (creates `.venv`). Dev extras (pytest, ruff, ty) install automatically from the `dev` group.
- `uv run pytest` — run the test suite (also: `.venv\Scripts\python -m pytest`).
- `uv run ruff check .` — lint (config in `pyproject.toml`; F401/F403 ignored).
- `uv run ty check` — type checking (Astral, same ecosystem as ruff/uv; config in `pyproject.toml`). Pre-existing diagnostics are baselined in `ty-baseline.json`, so only new diagnostics fail.
- Windows is required only for PL2 → HDF5 conversion (Plexon DLL in `invivosuite/acq/bin`). All other functionality is platform independent.

## Repository map

- `invivosuite/acq/` — the manager/data-access layer, organized as an
  inheritance hierarchy (`AcqManager` → `SpkManager`/`LFPManager` →
  `SpkLFPManager`):
  - `acq_manager.py` — `AcqManager`, the **session/base class**: extraction
    orchestration over a pluggable store — `acq`/`multichan_acq`/`avg_acq`
    (window resolution → scaling → referencing → filter → downsample),
    `set_filter`, `compute_virtual_ref`, channel maps, probes, analysis
    window. Contains no format code; all persistence goes through
    `self.store`/`self.state` (`AcqManager.from_store` injects a backend).
  - `acq/store/` — the **only** format-aware code. `base.py` defines the
    `RecordingStore` (raw reads, scaling metadata, probes, reference traces)
    and `AnalysisState` (settings/results persistence) contracts — their
    docstrings are the implementation guide for new backends (NWB).
    `hdf5_store.py` implements both for the homebrew format (recording and
    state share one file, as historically); `memory.py` is a pure-NumPy store
    for the contract tests; `yaml_store.py` is a human-readable sidecar
    (`<recording>.invivo.yaml`) for all analysis settings — opt in with
    `state="yaml"`. The generic `get/set_file_*`/`get/set_grp_*` escape
    hatches live on `HDF5Store`, with deprecation shims on `AcqManager`.
    `nwb_store.py` is the NWB **write** path (`export_nwb` creates NWB files
    with the wideband `ElectricalSeries` + analog-input `TimeSeries`;
    `add_kilosort_units` appends Kilosort output as a `Units` table via
    pynwb's r+ pattern). pynwb is an optional extra imported lazily inside
    functions; see `roadmap/nwb-support.md` (the NWB read path is still
    unscheduled).
  - `sorting.py` — format-neutral `SpkData` container + `KilosortLoader`
    (NWB `Units` loader lands with NWB support, see `roadmap/nwb-support.md`).
  - `spike_manager.py` — `SpkManager(AcqManager)`: loads Kilosort outputs from a KS directory
    (`spike_times.npy`, `spike_clusters.npy`, `spike_templates.npy`, `templates.npy`,
    `amplitudes.npy`; `accepted_units.npy` and `celltype.csv` auto-created) via
    `sorting.KilosortLoader` into a `SpkData` container.
  - `lfp_manager.py` — `LFPManager(AcqManager)`: spectral settings (`set_cwt`,
    `set_welch`, ...) and LFP analyses. Settings are stored as HDF5 group attrs
    and read back with `get_spectral_settings`.
  - `spike_lfp_manager.py` — `SpkLFPManager(LFPManager, SpkManager)`: spike–LFP
    analyses (spike phase/power) and the spike-free CSD pipeline (spike removal,
    `csd`, `csd_spike_phase`). **This is the full-stack class: instantiate
    `SpkLFPManager` when you need everything** — the base `AcqManager` no longer
    exposes the analysis methods.
  - `load_ad.py` — PL2/HDF5 loaders. The `pypl2` DLL imports are lazy so the package
    imports on machines without the Plexon DLL.
- `invivosuite/functions/` — pure NumPy algorithm modules (usable without any manager):
  - `lfp_functions/`, `spike_functions/`, `spike_lfp_functions/` (incl. spike removal),
    `simulation/` (Izhikevich; synthetic laminar data), `filter_functions.py`,
    `signal_functions.py`, `circular_stats.py`. Subpackages re-export selected names
    in their `__init__.py`.
  - `surrogates/` — statistic-agnostic spike-train surrogate machinery (package;
    `__init__` re-exports every public name and documents the recipe for adding
    a null). `core.py`: null registry/dispatch (`null_prep`, batched generation
    via `SurrogateStream`, support counting) and the renewal/ISI-shuffle/
    circular-shift nulls; `jitter.py`: the jitter family (spike-preserving
    displacement nulls); `joint_isi.py`: the joint-ISI dither (log-ISI
    grid + numba even/odd kernel); `significance.py`: add-one MC p-values and the CSM
    sequential test (`sequential_mc_test`). Consumers plug in their own
    statistic: `spike_functions.sttc_methods` (STTC) and the PPC circular-shift
    null in `spike_lfp_functions.spike_phase`.
- `invivosuite/csd/` — kCSD current-source-density (ported from Elephant's
  `current_source_density_src`, BSD-3, by Chintaluri & Czerwinski; vectorized,
  plain NumPy, no `quantities`). `KCSD2D` is the primary entry point; `KCSD1D`
  is included for single-shank (laminar) probes.
- `invivosuite/spectral/` — FFT (pyFFTW), multitaper, CWT helpers (pyfcwt in managers).
- `invivosuite/asymp_pdc/` — asymptotic partial directed coherence.
- `invivosuite/utils/` — plotting, TSV helpers, dataset utilities.

## HDF5 file schema (created by `create_hdf5_file` / PL2 conversion)

- Datasets (root): `acqs` (n_chans × n_samples, int16), `coeffs`, `means`,
  `sample_rate`, `timestamps`, `units`, `enabled`, `wb_channels`, attrs `id/start/end`.
- The `start`/`end` file attributes define the analysis window. **All `start`/`end`
  arguments in manager methods are relative to this window** (`acq()` adds
  `self.start` internally). This has historically caused bugs (see git history)
  — keep the convention consistent when adding methods.
- Groups: `probes/<name>` — channel index ranges `[chan0, chan1)`;
  `channel_maps/<probe>` — channel remap; `<ref_type>/<probe>` (`cmr`/`car`) —
  reference traces over time; `spike`/`lfp` groups hold filter settings as attrs
  (missing values stored as string `"None"`, converted back by `get_filter`);
  `ai` — analog-input channels from the PL2 (`acq` rows, per-channel `fs`,
  `coeffs`, `units`, `timestamps`, and — for files converted after this
  addition — source `names`);
  analysis-specific groups (e.g. `lfp_bursts/<channel>`, `freq_bands`, `csd`).
- Creation can be streamed: `HDF5Store.create(acqs=None, n_samples=...)`
  preallocates `acqs` and rows are filled with `write_channel` /
  `write_ai_channel` (metadata via `set_recording_metadata` /
  `set_ai_metadata`, then `compute_means`) — peak memory is one channel,
  which `load_pl2_acqs` relies on. On-disk layout is unchanged.

## Conventions

- Array orientation: `(n_chans, n_samples)` everywhere; time along axis 1.
- Spike times are sample indices into `acqs` (sample-rate of the wideband data).
  Matlab Kilosort output is 1-based: `load_kilosort(..., matlab_indexing=True)`
  subtracts 1 at load. The default (`matlab_indexing=False`, no correction) is
  correct for Kilosort 4, whose spike times are already 0-based.
- Binned-time convention for spike-phase methods: `spike_times // nperseg` bins
  spikes into downsampled LFP time bins (wideband fs / nperseg = LFP fs).
- Referencing: `ref_type` in {"none", "cmr" (median), "car" (mean)}. CMR/CAR traces
  are precomputed per probe via `compute_virtual_ref`.
- Long-running loops: prefer chunking (see `extract_waveforms` for the pattern:
  chunk overlap >= template length) and `self.callback` for progress reporting.
- Numba: use `@njit(cache=True)` (and `prange` where safe) for hot numeric kernels
  that only use NumPy. **Never** `@njit` functions calling scipy (`integrate`, etc.).
- Typing: modern syntax (`int | None`), `Literal` for string options; NumPy-style docstrings.
- Pure-function kernels live in `invivosuite/functions/...`; managers only orchestrate
  (data access, chunking, persistence). Keep kernels manager- and platform-independent
  and test them without any HDF5 file (see `tests/`).

## Testing

- Type checking uses `ty` (same Astral ecosystem as ruff/uv). Pre-existing
  diagnostics are recorded in `ty-baseline.json`; `ty check` fails only on
  diagnostics not in the baseline, so new code must be type-clean while legacy
  noise stays recorded instead of silently suppressed. When a fix removes
  baselined diagnostics, refresh with `uv run ty check --update-baseline` and
  verify the diff shrank rather than grew. After upgrading `ty`, re-run
  `--update-baseline` (the baseline format is preview and may change between
  releases) and review the diff. Inline suppression uses `ty: ignore`
  comments. In CI the `ty check` step runs only on the Windows matrix leg:
  the baseline was generated on Windows and platform-dependent code paths
  (PL2/pypl2 loading, win32 branches) type differently on ubuntu. The two
  legacy modules with syntax errors are excluded from ty as well as ruff.
- `tests/conftest.py` builds a small synthetic HDF5 recording + fake Kilosort
  directory (fixtures `synthetic_manager` / `synthetic_path`), so the manager
  classes can be exercised without real data (`synthetic_manager` is a
  `SpkLFPManager` — the full stack; `synthetic_path` uses the base `AcqManager`
  to build files). The builders live in `invivosuite/utils/testing.py`
  (shared with the docs quickstarts); conftest only wraps them as fixtures.
  Reuse these fixtures rather than mocking HDF5.
- `tests/test_store_contract.py` runs the same analysis battery on an
  `InMemoryStore` (via `AcqManager.from_store`) and the HDF5 fixture and
  requires identical results — the proof that the analysis layer is
  format-agnostic. Extend it when adding manager features.
- `tests/test_store_isolation.py` bans `h5py`/`pynwb` imports and homebrew
  schema names outside `invivosuite/acq/store/` — keep it green.
- Add regression tests alongside bug fixes (e.g. `tests/test_filters.py` guards the
  IIR-notch coefficient order).

## Known gotchas (verify before assuming)

- `set_filter` stores `None` as the string `"None"` in HDF5 attrs (and spectral
  settings use `"none"`); the sentinel encode/decode now lives inside the HDF5
  backend's namespace accessors — round-trip only through `set_filter`/
  `get_filter` and `set/get_spectral_settings`. The YAML state backend
  (`state="yaml"`) stores `None` natively and needs no sentinels.
- Pure reads open files in `"r"` mode, so read-only recordings (backups,
  shared/DANDI NWB-style files) can be analyzed; writes still use `"r+"`.
- `iirnotch_zero` is zero-phase (`filtfilt`); `iirnotch` is one-pass; both expect
  `signal.iirnotch(freq, q, fs)` return order `(b, a)`.
- The old, partially-broken vendored CSD code was replaced by the vectorized port —
  if you find references to `container_classes` from before 2027, they are stale.
- `cwt_spike_phase` builds its `pyfcwt.Wavelet` with the *wideband* fs while
  analyzing the downsampled (wideband/nperseg) trace, so its returned
  frequency labels are off by nperseg. It is kept as-is for backwards
  compatibility; `csd_spike_phase` uses the correct analysis rate.
- `invivosuite/asymp_pdc/pdc.py` and `invivosuite/functions/curve_fit.py`
  contain pre-existing syntax errors (they do not import); they are excluded
  from `ruff check` (see `pyproject.toml`).
- Spike removal must run on the raw wideband with `ref_type="none"`
  *before* any CMR/CAR referencing: the virtual references contain spike
  transients and would remix them into clean channels (`csd`, `get_clean_lfp`
  and `remove_spikes_wideband` enforce this ordering).
- The phase convention of the synthetic laminar data: gamma is built as
  `A*sin(phase)`, so its analytic phase is `phase - pi/2` — align conventions
  when asserting phase recovery (see `tests/test_csd_wiring.py`).
- The STTC (`sttc` in `functions/spike_functions/sttc_methods.py`) is the
  single (numba) implementation: it raises `ValueError` for unsorted,
  non-finite or out-of-window trains (the parallel surrogate kernels call
  the unchecked `_sttc_core`), returns `nan` - meaning "unmeasurable" -
  for an empty train or when tile coverage saturates the window (T = 1
  makes the index 0/0), and its attainable minimum is `-(T_A + T_B) / 2`,
  never -1 (lineage and derivations: `roadmap/sttc-cleanup.md`).
  `create_sttc_graph` adds no edge for a `nan` pair.
- `sequential_mc_test` must judge "fail_to_reject" on the tails' persistent
  `state` (a `CSMTail` reports its decision only in the chunk where it
  fires), reports the deciding tail's interval at its stopping time, and
  excludes non-finite surrogates from the test (as does
  `surrogate_p_value`, with a warning).
- The surrogate-null machinery lives in `functions/surrogates/` and is
  statistic-agnostic; `sttc_methods` and the PPC null are thin consumers.
  Seeded surrogate draws are pinned bit-identical to the pre-extraction API
  by `tests/data/sttc_surrogate_baselines.npz` — do not reorder rng calls in
  the generation code, and do not unify it with the scalar generators in
  `synthetic_spike_train.py` (they consume the rng differently).
- The PPC surrogate null (`ppc_surrogate_dist`/`ppc_significance` in
  `spike_lfp_functions/spike_phase.py`) shifts spike bins on the phase-trace
  grid: shifting spikes by `k * nperseg` samples equals rolling the trace by
  `k` bins. Support is finite (`n_bins - 2 * min_shift + 1`).
  `min_shift=None` auto-fits the first lag where the trace's shifted-self
  phase coherence drops below 0.5; a pure tone or constant trace never
  decorrelates and is refused (pass an explicit `min_shift`), so test
  traces must be modulated. Only the circular shift is accepted for PPC
  (the other nulls confound coupling with firing pattern). Derivation:
  `roadmap/surrogate-module.md` (Phase 4).

## Documentation

- MyST (Jupyter Book 2) site in `docs/`: `uv sync --group docs`, then from
  `docs/` run `uv run myst start --execute` (live preview at
  http://localhost:3000). Deploys from `.github/workflows/docs.yml` (ubuntu)
  to https://larshenriknelson.github.io/InVivoSuite/. MyST needs
  **Node >= 22**: agent shells are headless and may lack it — prepend
  `$env:APPDATA\fnm\node-versions\v22.24.0\installation` to `$env:Path`.
  The full static export (`myst build --html`) is broken on this Windows
  machine by an upstream mystmd 1.15.0 bug; rely on CI for it. Deployment
  and routing history: `roadmap/docs-site.md` Notes.
- Chapters are executed MyST markdown (`.md` with `{code-cell}` blocks).
  Outputs are baked at build time, never committed; keep cells seeded,
  deterministic and fast (`plt.show()` at the end of figure cells — MyST
  suppresses bare matplotlib reprs). MyST `{ref}` targets cannot span a
  line break.
- `uv run python tools/gen_reference.py` regenerates `docs/05-reference/api/`
  from docstrings (griffe, static parse, `auto` docstring style — the repo
  mixes Google `Args:` and NumPy sections). Output is committed: **re-run it
  after any public API/docstring change**, or the docs CI `--check` fails. It excludes the two
  unparseable legacy modules and reports undocumented public objects
  (`--strict` turns the report into a failure once the backlog is cleared).
- Example data: `invivosuite/examples.py` fetches pinned GitHub release
  assets via pooch (lazy import; sha256 registry). `tools/trim_recording.py`
  produces the assets with full provenance. The two worked-example chapters
  stay `execute: skip: true` until the first data release is published
  (roadmap: `docs-site.md`, Phase 3).

## Roadmap

Work is tracked one project per file under `roadmap/` (index and status
table: `ROADMAP.md`; new projects copy `roadmap/_template.md`); AGENTS.md
itself only holds slow-changing invariants. See "Workflow" at the top for
how to update them when work lands.
