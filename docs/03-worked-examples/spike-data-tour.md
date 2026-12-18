---
execute:
  skip: true
---

# Worked example: the sorted spikes

```{note}
Executes automatically once the first example-data release is published
(see [the recording tour](recording-tour.md) for the fetch mechanics). The
spike-time indexing convention of the released Kilosort output is recorded
in its `provenance.json` — set `matlab_indexing` accordingly (1-indexed for
Matlab-era Kilosort ≤ 3, 0-indexed for Kilosort 4).
```

This chapter loads the example Kilosort output into the full
`SpkLFPManager` stack and runs the spike-free pipeline: spike removal,
clean LFP, CSD, and spike-phase coupling.

## Load the sorting

```{code-cell} python
from invivosuite.examples import fetch_kilosort, fetch_recording
from invivosuite import SpkLFPManager

manager = SpkLFPManager(fetch_recording())
manager.set_callback(lambda message: None)
manager.load_kilosort(fetch_kilosort(), matlab_indexing=True)
```

`load_kilosort` reads `spike_times.npy`, `spike_clusters.npy`,
`spike_templates.npy`, `templates.npy` and `amplitudes.npy`, and
auto-creates `accepted_units.npy` / `celltype.csv` when absent.

## The spike-free pipeline

```{code-cell} python
# 1. Remove every Kilosort-detected spike from the raw wideband.
#    ref_type="none" is mandatory: CMR/CAR traces contain spike transients
#    and would remix them into clean channels.
wideband_clean = manager.remove_spikes_wideband(probe="all")
print(wideband_clean.shape, wideband_clean.dtype)

# 2. Spike-free LFP at the stored 'lfp' filter settings (chunked).
clean_lfp = manager.get_clean_lfp(probe="all")
print(clean_lfp.shape)

# 3. CSD of the clean LFP via kCSD (needs set_csd_geometry — a laminar
#    probe with 50 um contacts here).
manager.set_csd_geometry(np.arange(manager.n_chans) * 50.0, probe="all")
csd, info = manager.csd(probe="all", rows_at="grid")
print(csd.shape, sorted(info))
```

`get_clean_lfp` processes the wideband in chunks — read padded → remove
spikes → filter → downsample — so peak memory stays proportional to the
*output* size; 10-minute 64-channel recordings convert fine.

## Spike-phase coupling from clean data

```{code-cell} python
manager.set_cwt(f0=4, f1=120, fn=60, scaling="log")  # for sxx_type="cwt"
stats, phases = manager.spike_phase(
    freq_bands={"gamma": (45, 85), "theta": (4, 12)},
    sxx_type="hilbert",
)
print(sorted(stats))
```

`spike_phase` bins spikes into downsampled-LFP time bins
(`spike_times // nperseg`) and returns per-cluster phase statistics plus
the spike phases themselves. The spike-free variant — phases computed on
the CSD of the *clean* LFP — is `csd_spike_phase(freq_bands, ...)`, the
pipeline this package's roadmap calls the spike-free CSD pipeline.
