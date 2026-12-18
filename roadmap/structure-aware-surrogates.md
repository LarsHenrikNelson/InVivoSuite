# Structure-aware surrogate nulls (interval jitter, joint-ISI dither, operational-time dither, pattern jitter, point-process GLM)

Status: unscheduled
Depends on: surrogate-module
Next: Phase 0 (unscheduled — start only when asked)

## Motivation

The four shipped nulls (`PoissonNull`, `ISIShuffleNull`, `CircularShiftNull`,
`JitterNull`) bookend the structure-destruction spectrum: poisson keeps only
the rate, ISI shuffling keeps the IEI marginal, uniform jitter displaces each
spike independently within a window, and the circular shift keeps everything
rigid. There is no middle ground: no null preserves local ISI structure,
history or burst patterns while randomizing fine timing. Two concrete symptoms:

1. On bursty trains the poisson and uniform-jitter nulls destroy the bursts
   the data actually contain, so burst-driven synchrony elevations (STTC, PPC)
   get absorbed into the null, or the only safe alternative — the circular
   shift — is used everywhere despite its limited integer support and its
   inability to decouple anything at all.
2. The PPC null accepts only the circular shift because every
   train-regenerating null confounds coupling with firing pattern (documented
   in `spike_lfp_functions/spike_phase.py`). A null conditioned on the firing
   pattern (history, rate covariates) would randomize only the fine-scale
   coupling and give a principled, less conservative alternative.

Five methods to add, in increasing modeling depth: interval-based jittering,
joint-ISI dithering, time-rescaled (operational-time) dithering, pattern
jitter and point-process GLM surrogates. All plug into the existing
statistic-agnostic dispatch (null configs → `null_prep` → `SurrogateStream`),
so the STTC and any future consumer get them through the `null=` argument
without new statistics code.

## Phases

- [ ] **Phase 0 — extension conventions.** Write the recipe for adding a null
      into the `functions/surrogates.py` docstrings: config NamedTuple with
      `None`-fallback attributes → `_NULL_MODELS` entry (name string + class)
      → `null_prep` branch returning per-null `params` → chunk builder
      vectorized across rows → `support_from_prep` rule (all five new nulls
      have continuous support, so inf). Existing branches' random consumption
      must not change: `tests/data/sttc_surrogate_baselines.npz` stays
      bit-identical and the scalar generators in `synthetic_spike_train.py`
      remain deliberately un-unified.
      *Acceptance:* dispatch tests for the new names (accepted strings,
      rejected unknowns, config pass-through); full suite + ruff green with
      the baseline fixture untouched.
- [ ] **Phase 1 — interval-based jittering (`IntervalJitterNull`, name
      `isi_dither`).** Each spike is displaced by a uniform draw within the
      free interval bounded by the midpoints to its neighboring spikes (first
      and last spikes use the window edge), so trains stay sorted by
      construction. Spike count and order are exactly preserved and the ISI
      histogram is preserved to within half a neighboring ISI, while
      coincidences below the local ISI scale are destroyed — the middle
      ground between `JitterNull` (destroys local ISI structure) and
      `ISIShuffleNull` (destroys order and rate co-modulation). Vectorizes
      like `_jitter_chunk` with per-spike bounds. Interpretation to confirm
      at scheduling (see Notes).
      *Acceptance:* count/order/within-window invariants; ISI-histogram
      distance vs uniform jitter at matched windows on bursty synthetic
      trains; STTC level sims under independence (<= 8 rejects in 60 sims at
      alpha = 0.05) and power against planted synchrony; burst flagship:
      trains whose STTC elevation is burst-driven are not flagged (unlike
      the poisson/uniform-jitter nulls).
- [ ] **Phase 2 — joint-ISI dithering (`JointISINull`, name `joint_isi`).**
      Build the joint histogram of successive ISI pairs `(ISI_i, ISI_i+1)`
      (truncated, optionally sqrt-transformed per Gerstein 2004, smoothed
      with a 2D Gaussian; elephant's `JointISI` is the implementation
      reference for the recipe). A spike moved by delta keeps
      `ISI_left + ISI_right` constant, so valid moves sample along the
      constant-sum line weighted by the smoothed joint density. Serial ISI
      correlations survive (unlike isi_shuffle and uniform dither).
      Generation is sequential across spikes but vectorizes across rows
      (even/odd alternation as in the reference implementation); a numba
      kernel is fine (pure NumPy inside).
      *Acceptance:* surrogate joint-ISI histograms match the observed
      smoothed one; ISI serial autocorrelation preserved; fine-scale
      synchrony destroyed; level/power sims as Phase 1.
- [ ] **Phase 3 — time-rescaled (operational-time) dithering
      (`OperationalDitherNull`, name `operational_dither`).** Estimate the
      ISI density (KDEpy is already a dependency; the `_fit_iei` parametric
      fits are the alternative), build the CDF, map the train to operational
      time `u = F(t)`, dither uniformly there, and invert by interpolation.
      Dithering in operational time adapts the jitter width to the local ISI
      structure — wide where ISIs are long, narrow inside bursts —
      approximating interval jitter without per-spike bookkeeping. The
      transform runs once per train at prep time; the chunk builder stays
      row-vectorized.
      *Acceptance:* round-trip identity with zero dither; ISI-structure
      preservation benchmarks vs uniform jitter; invariants and level/power
      sims as Phase 1.
- [ ] **Phase 4 — pattern jitter (`PatternJitterNull`, name
      `pattern_jitter`).** Detect multi-spike patterns (bursts first, via
      `max_interval_bursts`; repeated motifs are an explicit non-goal for
      now), then displace each pattern rigidly with one shared draw,
      optionally followed by a small within-pattern jitter. Within-pattern
      timing is preserved exactly, pattern count/size is preserved, and only
      pattern placement is randomized — the spike-train-side analogue of the
      PPC circular shift for burst structure. Canonical citation to pin at
      scheduling (see Notes).
      *Acceptance:* within-burst timing exactly preserved (or within the
      optional jitter bound); burst count/size preserved; level/power sims
      including the Phase 1 burst flagship.
- [ ] **Phase 5 — point-process GLM surrogates (`GLMNull`, name `glm`).** Fit
      a discrete-time conditional-intensity GLM (Poisson log-likelihood, log
      link; history via a basis expansion of past spike counts — raised
      cosines as the default candidate — plus optional covariates:
      analog-input channels, LFP band power/phase) and generate surrogates by
      simulating from the fit (thinning or rescaled-time inverse sampling).
      `statsmodels` is already a core dependency; decide at scheduling
      between `statsmodels.api.GLM` and a hand-rolled IRLS/L-BFGS in
      NumPy/SciPy. The time-rescaling KS goodness-of-fit test (Brown et al.
      2002) is surfaced as a fit diagnostic. Manager wiring is out of scope;
      the consumer-facing surface stays the null-config dispatch.
      *Acceptance:* recovers a known rate on inhomogeneous synthetic data;
      homogeneous-Poisson trains give calibrated level sims (the no-history,
      no-covariate limit); planted refractory/burst structure is recovered by
      the history terms; as a PPC alternative null, the burst flagship
      (within-burst phase similarity) is reproduced by the null and not
      flagged while genuine phase locking is detected — with the PPC default
      staying circular shift until these sims pass.

## Notes

- Citations: Louis, Borg-Graham & Gerstner (2010), "Surrogate spike train
  generation through dithering in operational time", Front Comput Neurosci
  4:127 (operational-time dithering; its uniform/ISI/joint-ISI dither
  comparison is the backbone of Phases 1-3); Gerstein (2004), "Searching for
  significance in spike trains", ch. 7 of *23 Problems in Systems
  Neuroscience* (joint-ISI dither, sqrt transform); elephant's `JointISI`
  (BSD-3) as the implementation reference for truncation/smoothing/
  alternation; Brown, Barbieri, Ventura, Kass & Frank (2002), Neural Comput
  14:325-346 (time-rescaling theorem + KS GoF); Truccolo, Eden, Fellows,
  Donoghue & Kass (2005), J Neurophysiol 93:1074-1089 and Pillow et al.
  (2008), Nature 454:995-999 (point-process GLM fitting and simulation).
- Open questions to settle at scheduling: (a) `isi_dither` vs
  `interval_jitter` as the Phase 1 name (the Louis et al. term is "ISI
  dither"; the jitter-method literature says "interval jitter"; `isi_shuffle`
  is already taken); (b) a canonical citation and precise definition for
  pattern jitter — the spike-centered-jitter critique literature and the
  NEUROSTR robustness methods are the closest references so far; (c) GLM bin
  size, penalty, history basis and covariate set.
- The five methods are independent phases; each lands standalone with the
  suite green. Phases 1-3 share the ISI-machinery theme and are cheapest to
  schedule together.
- All new nulls have continuous support, so `warn_limited_support` never
  fires for them; `sttc_methods.surrogate_support` just reports inf.
- Only the GLM phase can pull in new fitting code paths (`statsmodels` is
  already core); everything else stays pure NumPy/SciPy + numba per the
  AGENTS rules (no scipy inside `@njit`).
- The PPC circular-shift-only acceptance stays until Phase 5 passes its
  evaluation; the STTC gets every new null automatically through the
  existing dispatch.

