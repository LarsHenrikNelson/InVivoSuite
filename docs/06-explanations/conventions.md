# Conventions and gotchas

These are the conventions that, if ignored, quietly produce wrong numbers.
Each one exists because it bit someone.

## Analysis-window arithmetic

All `start`/`end` arguments in manager methods are **relative to the
analysis window** stored with the recording (the file's `start`/`end`
attributes), not absolute sample indices. `acq(..., start=0, end=0)`
returns the *whole analysis window*; `start=40_000` means "one second
into the window" at a 40 kHz recording. The store only ever sees absolute
indices — `_resolve_window` is the single mapping point.

## Spike times are wideband sample indices

Spike times index into the wideband acquisition at its sample rate. Matlab
Kilosort output is **1-based**: load with
`load_kilosort(..., matlab_indexing=True)` to subtract 1 at load. The
default (`False`) is correct for Kilosort 4, whose spike times are already
0-based. When in doubt, `max(spike_times) < n_samples` is the smell test.

## Binned time for spike-phase methods

`spike_times // nperseg` bins spikes into downsampled-LFP time bins
(wideband fs / `nperseg` = LFP fs). Spike-phase statistics and the PPC
surrogate machinery are defined on this grid.

## Remove spikes *before* referencing

The virtual references (CMR/CAR) are precomputed traces over time and
**contain spike transients**; subtracting them remixes spikes into clean
channels. Spike removal must run on the raw wideband with
`ref_type="none"` *before* any referencing — `csd()`, `get_clean_lfp()`
and `remove_spikes_wideband()` enforce this ordering.

## The CWT frequency-label caveat

`cwt_spike_phase` builds its wavelet with the *wideband* sample rate while
analyzing the downsampled (wideband/`nperseg`) trace, so its returned
frequency labels are off by `nperseg`. It is kept as-is for backwards
compatibility; `csd_spike_phase` uses the correct analysis rate.

## STTC bounds

The STTC (`invivosuite.functions.spike_functions.sttc_methods`) assumes
sorted spike trains, returns `nan` when tile coverage saturates the window
(`T = 1` makes the index 0/0), and its attainable minimum is
`-(T_A + T_B) / 2` — never −1.

## The PPC circular-shift null

The PPC surrogate null (`ppc_surrogate_dist` / `ppc_significance` in
`spike_lfp_functions.spike_phase`) shifts spike bins on the phase-trace
grid: shifting spikes by `k * nperseg` samples equals rolling the trace by
`k` bins. Support is finite (`n_bins - 2 * min_shift + 1`);
`min_shift=None` auto-fits the first lag where the shifted-self coherence
drops below 0.5. A pure stationary tone (or a constant trace) never
decorrelates, so the degenerate null is refused and an explicit
`min_shift` is required. Only the circular shift is accepted for PPC —
the renewal/ISI/jitter nulls regenerate the train and confound coupling
with firing pattern.

## Filter settings round-trip only through the manager

`set_filter` stores `None` as the string `"None"` in HDF5 attrs; the
sentinel encode/decode lives inside the store. Read settings back with
`get_filter`, never by touching the raw HDF5 attributes. The YAML state
backend stores `None` natively.
