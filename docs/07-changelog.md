# Changelog

User-visible highlights per release. Task-level history and acceptance
criteria live in `ROADMAP.md` and `roadmap/`.

## Unreleased (main)

- **Documentation site** (this book): MyST/Jupyter Book 2 with executed
  principles chapters, worked examples, and an API reference generated
  from docstrings by `tools/gen_reference.py` (committed output; PR diffs
  show API-doc changes).
- **Example-data pipeline**: `invivosuite.examples` (pooch-based fetch of
  the pinned release assets), `tools/trim_recording.py` for reproducible
  window trims with provenance.
- **Distance-corrected STTC outliers** (`spike_functions.surprising_sttc`):
  finds the partners of a unit whose STTC lies outside the band predicted by
  distance, and builds a directed hubness graph from all units
  (`create_surprise_graph`) with network, node and edge metrics. A
  descriptive effect size, not a significance test.
- **Structure-aware jitter nulls** (`functions.surrogates`, now a package
  with `core` / `jitter` / `significance` submodules; imports unchanged):
  `IntervalJitterNull` (`"interval_jitter"`, per-bin
  jitter) and `AdaptiveDitherNull` (`"adaptive_dither"`, ISI-adaptive dither that
  keeps bursts), available to the STTC via `null=`.
- **Joint-ISI dither null** (`JointISINull`, `"joint_isi"`): spikes move
  along constant-sum ISI lines weighted by the smoothed joint ISI density
  (log-ISI grid), preserving serial ISI correlations and bursts. The
  default draw is symmetrized (`symmetric=True`: half-room window and a
  random reflection, so displacements are exactly zero-mean), which keeps
  the null calibrated on sparse bursty units; `symmetric=False` is the
  published method (Gerstein 2004; Louis et al. 2010), which fits the
  joint ISI histogram more closely but is anti-conservative there.
- **Operational-time dither null** (`OperationalDitherNull`,
  `"operational_dither"`; Louis, Gerstein, Grün & Diesmann 2010): spikes
  are dithered uniformly in integrated-rate time, which keeps the rate
  profile, including transients shorter than the dither that uniform
  jitter smears into apparent synchrony. Pass each train's rate profile
  (`rate_1` / `rate_2`, e.g. a trial-averaged PSTH) for the published
  method; without it the rate is estimated from the train itself, which
  keeps bursts but makes the null conservative.
- **Operational-time joint-ISI dither null** (`OperationalJointISINull`,
  `"operational_joint_isi"`; the OJISID of Louis et al. 2010): the
  joint-ISI dither applied to the operational-time train, within a window
  fixed in real time, so the joint ISI histogram is not mixed with the
  rate profile. Takes the same rate profiles as `"operational_dither"`
  and the same `symmetric` option as `"joint_isi"`.
- **Pattern-jitter null** (`PatternJitterNull`, `"pattern_jitter"`;
  Harrison & Geman 2009): ISIs up to `history` are kept exactly, so bursts
  move as rigid units within bins of `width`. Tests whether bursts co-occur
  beyond a shared slow rate, without a burst detector. `history` must be
  given. By default only the burst onset has to stay in its bin;
  `anchor="spike"` is the published constraint.
- **Point-process GLM null** (`GLMNull`, `"glm"`; after Truccolo et al.
  2005 and Pillow et al. 2008): both trains are simulated from models fitted
  to their own recent spikes and optional covariates, so a rejection means
  synchrony beyond firing pattern and covariates. `history` must be given.
  `fit_glm` and `simulate_glm` are available on their own; the fit reports a
  time-rescaling goodness of fit. By default only the last two spikes affect
  the intensity and covariate effects depend on the time since the last
  spike; `recent_spikes=None` and `lag_dependent=False` restore the
  published model, whose simulations run away on many bursty units.
- **Population rate profiles** (`functions.surrogates.PopulationRate`):
  builds `rate_1` / `rate_2` for the operational-time nulls from the other
  recorded units, for recordings without trials. Leaves out both tested
  trains, fits each unit's coupling to the population, and supports unit
  groups, a minimum rate and equal unit weighting.
- **The STTC null is now a required argument**: `sttc_surrogate_dist`,
  `sttc_significance` and `surrogate_support` no longer default to a null
  (previously `"poisson"`, `"circular_shift"` and `"circular_shift"`),
  because the null defines the hypothesis being tested. Pass the old name
  to reproduce earlier results. The docstrings now say that the circular
  shift does *not* preserve rate modulation shared by the trains.
- **`sttc_crosscorr` lag sign reversed**: a peak at a positive lag now
  means that train 2 fires after train 1, the usual cross-correlogram
  convention. It was the opposite before, so negate the lags to reproduce
  earlier results. The function moved to `spike_functions.sttc_lags`; the
  old import path still works. `isttc` is unchanged.

## 2026.05.05

- **NWB export** (`export_nwb`, optional `invivosuite[nwb]`): wideband →
  `ElectricalSeries`, every analog-input channel → `TimeSeries`, streamed
  block-by-block; `add_kilosort_units` appends Kilosort output as a
  `Units` table for the sort-after-export workflow.
- **Spike-free CSD pipeline** on `SpkLFPManager`: `remove_spikes_wideband()`
  → `get_clean_lfp()` → `csd()` → `csd_spike_phase()`.
- **Vectorized kCSD port** (`invivosuite.csd`, from Elephant):
  `KCSD1D`/`KCSD2D`, precomputed estimation operator (single matmul),
  optional segment-based cross-validation.
- **Multichannel spike removal** (`spike_lfp_functions.spike_removal`):
  per-spike LSQ-scaled template subtraction + scipy/PCHIP/spatial gap
  repair.
- **Surrogate-null machinery** (`functions.surrogates`): statistic-agnostic
  nulls (Poisson / ISI-shuffle / circular-shift / jitter), batched
  generation, add-one Monte-Carlo p-values, CSM sequential test; consumed
  by STTC and the PPC circular-shift null.
