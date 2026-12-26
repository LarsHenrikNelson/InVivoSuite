# InVivoSuite Roadmap

One file per project under `roadmap/`; each file's `Next:` line names the
step to pick up. Keep the Status column in sync with the file's `Status:`
line. Task format and conventions: `roadmap/_template.md`; workflow: the
"Workflow" section of `AGENTS.md`. Unscheduled and user-run items are
started only when the maintainer asks.

| Project | Status | Depends on |
|---|---|---|
| [Spike-free CSD for spike–phase analysis](roadmap/spike-free-csd.md) | user-run (Phase 4) | — |
| [Public docs site (MyST book + API reference)](roadmap/docs-site.md) | in flight (scaffold + generator + 3 chapters done; example data pending) | — |
| [NWB support (read path + state backends)](roadmap/nwb-support.md) | in flight (5a/5b export + Units append done; read path unscheduled) | acq-store-decoupling |
| [Acq store decoupling (format-agnostic backend seam)](roadmap/acq-store-decoupling.md) | done | — |
| [STTC cleanup and correctness fixes](roadmap/sttc-cleanup.md) | done | — |
| [Surrogate-null API (per-null config objects, lognormal removal)](roadmap/sttc-null-config.md) | done | — |
| [Surrogate module split + PPC circular-shift null](roadmap/surrogate-module.md) | done | — |
| [Structure-aware surrogate nulls](roadmap/structure-aware-surrogates.md) | in flight (Phases 0-5 done: package split, interval_jitter + adaptive_dither, joint_isi + symmetrized default, operational_dither with caller-supplied rate, operational_joint_isi, population rate profiles, pattern_jitter, point-process GLM; next 5b: GLM null for the PPC) | surrogate-module |
| [Surrogate guide (choosing a null, `dt` and the STTC)](roadmap/surrogate-guide.md) | in flight (Phase 0 done: `null` required, docstrings corrected; next 1: first docs chapter) | structure-aware-surrogates (0-3b), docs-site |
| [Lagged synchrony (cross-correlation, changing lead/lag)](roadmap/lagged-synchrony.md) | in flight (Phase 0 done: lag sign flipped, `sttc_crosscorr` documented; next 1: raw cross-correlogram) | surrogate-module; trial-synchrony 0-1 for its Phase 3 |
| [Surprising STTC (distance-corrected outliers, hubness)](roadmap/surprising-sttc.md) | in flight (Phases 0-1 done: module, firing-rate simulation; next 2: check on recordings, waiting for the channel of each unit) | surrogate-guide 2 for its Phase 3 |
| [Trial- and epoch-based synchrony](roadmap/trial-synchrony.md) | unscheduled | structure-aware-surrogates (0-4) |

## Future / optional (not scheduled)

- Adaptive per-spike spectral spike removal (ASR, Banaie Boroujeni 2019) as an
  alternative `method=` backend.
- ICA-based multichannel spike-component rejection.
- Spike-train → LFP Wiener-filter decoupling (David 2010) as a `method=` backend.
- kCSD3D / MoIKCSD ports if new probe geometries arrive.
- `ndx-invivosuite-settings` extension if analysis settings must travel inside
  *published* NWB files (see `roadmap/nwb-support.md`).
- Period-comb exclusion for the PPC circular-shift null: exclude the
  neighborhoods of *all* dominant-period multiples from the admissible shift
  set (today only the lower bound is quarantined); touches the generic
  support/draw logic, so the STTC seeded streams must stay untouched (see
  `roadmap/surrogate-module.md`).
- Manager wiring for the PPC surrogate null: `spike_phase()` /
  `get_cluster_spike_phase()` / `csd_spike_phase()` gain an opt-in reps
  argument that appends the circular-shift null p-value (`ppc_p`, null mean /
  std) to the per-cluster stats dicts.
- Phase intrinsic timescale: fit `SExpDecay` to the initial decay of the
  shifted-self phase coherence `R(k)` to report a per-trace phase-memory
  timescale, comparable with the spike-train timescales from
  `intrinsic_timescale.py`.
