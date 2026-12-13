# InVivoSuite Roadmap

One file per project under `roadmap/`; this index only tracks what is active.
Task format and conventions: `roadmap/_template.md`.

| Project | Status | Depends on |
|---|---|---|
| [Spike-free CSD for spike–phase analysis](roadmap/spike-free-csd.md) | user-run (Phase 4) | — |
| [Acq store decoupling (format-agnostic backend seam)](roadmap/acq-store-decoupling.md) | in flight | — |
| [NWB support (read path + state backends)](roadmap/nwb-support.md) | in flight (5a/5b export + Units append done; read path unscheduled) | acq-store-decoupling |
| [STTC cleanup and correctness fixes](roadmap/sttc-cleanup.md) | done | — |
| [Surrogate-null API (per-null config objects, lognormal removal)](roadmap/sttc-null-config.md) | done | — |
| [Surrogate module split + PPC circular-shift null](roadmap/surrogate-module.md) | done | — |

## Future / optional (not scheduled)

- Adaptive per-spike spectral spike removal (ASR, Banaie Boroujeni 2019) as an
  alternative `method=` backend.
- ICA-based multichannel spike-component rejection.
- Spike-train → LFP Wiener-filter decoupling (David 2010) as a `method=` backend.
- kCSD3D / MoIKCSD ports if new probe geometries arrive.
- Public docs/tutorial notebooks beyond `README.md` and the root example scripts.
- `ndx-invivosuite-settings` extension if analysis settings must travel inside
  *published* NWB files (see `roadmap/nwb-support.md`).
