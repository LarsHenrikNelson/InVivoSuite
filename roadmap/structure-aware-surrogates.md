# Structure-aware surrogate nulls (interval jitter, adaptive dither, joint-ISI dither, operational-time dither, pattern jitter, point-process GLM)

Status: in flight (Phases 0-1 done)
Depends on: surrogate-module
Next: Phase 2 (joint-ISI dithering)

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

- [x] **Phase 0 — extension conventions.** `functions/surrogates.py` was
      first split into a package (`core.py`: registry, `null_prep`,
      `SurrogateStream`, support, plus the renewal/ISI-shuffle/
      circular-shift nulls; `jitter.py`: the jitter family;
      `significance.py`: p-value + CSM test), with every public name
      re-exported from `surrogates/__init__.py` so imports are unchanged.
      The recipe for adding a null (config -> `_NULL_MODELS`/`NullName`/
      `NullConfig` -> `null_prep` branch -> row-vectorized chunk builder ->
      `support_from_prep` rule -> consumer kernel tag) is the package
      docstring. The STTC consumer selects its kernel by matrix layout
      (`_FIXED_WIDTH_NULLS`), so a fixed-width null is one set entry.
      *Acceptance:* `tests/test_jitter_nulls.py` dispatch tests (names ==
      configs bit-identical, config pass-through, foreign kwargs and invalid
      widths rejected; unknown names covered by the existing tests); full
      suite, ruff and ty green with `sttc_surrogate_baselines.npz` untouched
      (`test_seeded_outputs_bit_identical_to_pre_refactor_api` passes).
- [x] **Phase 1 — interval-based jittering.** Shipped as two nulls in
      `surrogates/jitter.py`, sharing one builder (`_bounded_chunk`: each
      spike uniform between precomputed per-spike bounds, clipped, sorted):
      (a) `IntervalJitterNull` (`interval_jitter`, Harrison & Geman 2009 /
      Amarasingham et al. 2012): bins of `width` anchored at `start` (last
      bin truncated at `stop`), each spike redrawn within its bin; per-bin
      counts exact; `width=None` falls back to `default_jitter_window` (STTC
      `4 * dt`). (b) `AdaptiveDitherNull` (`adaptive_dither`): each spike redrawn
      within +/- half its *smaller* adjacent ISI (window edge for the
      first/last spike) — order and count exact, zero-mean displacement,
      surrogate ISI in `[0, 2 * ISI]`. The STTC gets both via `null=`; both
      report infinite support. The PPC still accepts only circular shift.
      *Acceptance* (`tests/test_jitter_nulls.py`, 15 tests, ~12 s):
      per-bin counts preserved for every row incl. a spike at exactly
      `stop` and a truncated last bin; adaptive-dither bounds/order/ISI-range/
      zero-mean invariants; on bursty trains (observed short-ISI fraction
      0.82) the adaptive dither keeps it within 0.02 while uniform and interval
      jitter at 50 ms lose > 0.2; level on 60 independent bursty pairs
      <= 8 rejects for both; power 8/8 on planted +/- 1 ms synchrony and
      p = 2/201 on identical trains; burst flagship (co-timed bursts,
      independent fine timing, 60 pairs): the adaptive dither rejects at the
      nominal level (4/60 in the tuning run, test bound <= 8) while Poisson
      and uniform jitter reject >= 11/12. Both nulls also joined the shared
      parametrized STTC checks (centered null, synchrony, unit invariance,
      seeded reproducibility) in `tests/test_sttc_surrogates.py`.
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
- Phase 1 naming/definition (settled 2026-12-18): the draft definition
  (uniform between the *midpoints* to the neighbors) was neither published
  interval jitter nor the Louis et al. ISI dither, so both readings ship:
  `interval_jitter` is the published Harrison-Geman method, `adaptive_dither`
  the ISI-adaptive one. The midpoint bounds were replaced by symmetric
  +/- half-the-smaller-ISI bounds after prototyping: a burst's edge spikes
  have one long neighbor ISI, so midpoint bounds let them drift by half the
  inter-burst gap (biased outward) — the short-ISI fraction fell from 0.82
  to 0.48, *worse* than uniform 50 ms jitter (0.55), and the burst
  flagship was flagged 20/20. The symmetric bounds keep 0.815 and flag it
  0/20. Named `adaptive_dither` / `AdaptiveDitherNull` (first shipped as
  `isi_dither`, renamed the same day) to avoid confusion with "ISI
  dithering", which in Gerstein / Louis et al. / elephant draws moves from
  a (joint) ISI distribution — the Phase 2/3 family, not this null.
- Open questions to settle at scheduling: (b) a canonical citation and precise definition for
  pattern jitter — the spike-centered-jitter critique literature and the
  NEUROSTR robustness methods are the closest references so far; (c) GLM bin
  size, penalty, history basis and covariate set.
- The five methods are independent phases; each lands standalone with the
  suite green. Phases 1-3 share the ISI-machinery theme and are cheapest to
  schedule together.
- `interval_jitter` with a width above the burst duration scatters bursts
  over their bin (at the STTC default width 4 * dt = 20 ms it flags the burst flagship 60/60): it
  conditions on binned rate, not on ISI structure. Use `adaptive_dither` (or
  the later Phase 2-4 nulls) when bursts must survive.
- All new nulls have continuous support, so `warn_limited_support` never
  fires for them; `sttc_methods.surrogate_support` just reports inf.
- Only the GLM phase can pull in new fitting code paths (`statsmodels` is
  already core); everything else stays pure NumPy/SciPy + numba per the
  AGENTS rules (no scipy inside `@njit`).
- The PPC circular-shift-only acceptance stays until Phase 5 passes its
  evaluation; the STTC gets every new null automatically through the
  existing dispatch.

