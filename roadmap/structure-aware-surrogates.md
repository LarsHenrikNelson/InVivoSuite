# Structure-aware surrogate nulls (interval jitter, adaptive dither, joint-ISI dither, operational-time dither, pattern jitter, point-process GLM)

Status: in flight (Phases 0-5 done)
Depends on: surrogate-module
Next: Phase 5b (GLM null for the PPC)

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
- [x] **Phase 2 — joint-ISI dithering (`JointISINull`, name `joint_isi`).**
      Shipped in `surrogates/joint_isi.py`. Prep builds, per train, the
      histogram of successive ISI pairs on a *log-ISI* grid spanning the
      observed ISIs (optional sqrt of counts per Gerstein 2004), smoothed
      with a 2D Gaussian (`sigma=0.15` natural-log units, bin = sigma / 2).
      A numba kernel (`prange` over rows, one pre-drawn uniform per spike
      and row) dithers even spikes then odd spikes (elephant's alternation):
      each interior spike moves on its constant-sum line within
      `+/- dither` (default `4 * dt` via `default_jitter_window`), sampled
      in `x = log(a / b)` where the line density is exactly the grid
      density; `cutoff=True` keeps every ISI >= the observed minimum; the
      first/last spikes are dithered uniformly. Count and order exact,
      infinite support; the STTC gets it via `null=` (one
      `_FIXED_WIDTH_NULLS` entry). PPC still circular-shift only.
      *Acceptance* (`tests/test_joint_isi_null.py`, 12 tests, ~12 s; plus
      the shared parametrized checks in `tests/test_sttc_surrogates.py`):
      on an AR(1) log-ISI train the smoothed surrogate joint-ISI histogram
      is within TV 0.04 of the observed one (adaptive dither 0.35, ISI
      shuffle 0.42); lag-1 log-ISI autocorrelation 0.84 vs observed 0.87
      (adaptive dither 0.40, shuffle 0.00); bursty short-ISI fraction kept
      within 0.02 (0.816 vs 0.817); invariants (order, window, `|disp| <=
      dither`, dead time); level 0/60 on the Phase 1 bursty pair set (test:
      30 pairs, <= 5); power 8/8 on planted +/- 1 ms synchrony and
      p = 2/201 on identical trains; burst flagship 13-14/60 flagged with
      CSM (seeds 4/7/8) vs adaptive dither 4/60 — see Notes; the test
      asserts the cheaper mean-z form (< 2.5; `dither=inf` > 5).
- [x] **Phase 2b — symmetrized joint-ISI dither (follow-up to Phase 2).**
      `JointISINull` gained `symmetric: bool = True`. Symmetrized draw:
      each spike's window is centered on it, `+/- min(dither, (ISI_left -
      floor) / 2, (ISI_right - floor) / 2)` (`floor` = dead time with
      `cutoff`, else 0; the window edge stands in for the first/last
      spike's missing ISI); the line density is sampled inside it and the
      draw is reflected about the spike with probability 1/2 (top bit of
      the spike's uniform, so rng consumption is unchanged), making every
      displacement exactly zero-mean. `symmetric=False` is the published
      method, kept bit-identical to Phase 2 for reproducibility (user
      decision: departures from the literature ship behind a flag; the
      calibrated form is the default). Root cause and rejected designs in
      Notes ("Phase 2b design").
      *Acceptance* (`tests/test_joint_isi_null.py`, 20 tests, ~4 s warm):
      `test_joint_isi_level_on_sparse_bursty_trains` passes, strict
      `xfail` removed (0/20; 0/40 on three further sparse sets, also at
      `sigma=0.3`, `use_sqrt`, `cutoff=False`; published 12/20 and
      15-25/40); coverage drift gone (z of observed vs null coverage
      -0.01 vs -1.85 published; mean edge-spike displacement 0.001 ms vs
      -0.18/+0.14 ms, pinned by `test_symmetrized_displacements_are_zero_mean`);
      `symmetric=False` pinned bit-identical by a fingerprint test; the
      Phase 2 thresholds still hold for `symmetric=False` (TV 0.033,
      lag-1 0.849). The symmetrized default cannot meet them — it trades
      joint-ISI fidelity for calibration — and has its own thresholds:
      TV 0.10 (< 0.14, < adaptive / 2.5), lag-1 0.79 vs observed 0.87
      (within 0.12; adaptive 0.43), bursty short-ISI fraction within
      0.002, dense level 0/30, power 8/8, identical trains p = 2/201,
      flagship mean z 1.23 (< 2.0; published 1.78) also at `dither=inf`
      (published 7.64).
- [x] **Phase 3 — time-rescaled (operational-time) dithering
      (`OperationalDitherNull`, name `operational_dither`).** Shipped in
      `surrogates/operational.py` (plain NumPy). Operational time is the
      integrated rate `u = Lambda(t)` (Louis et al. 2010, after Cox &
      Isham 1980), scaled to the spike count and mixed with a 1e-3
      baseline so it is invertible; each spike moves uniformly within
      `+/- dither * mean rate` operational units (reflected at the window
      edges) and is mapped back by `np.interp`, then sorted. The map is
      built once per train at prep time. The rate profile is
      caller-supplied per train (`rate_1` / `rate_2` = `(times, rates)`,
      only its shape matters) - the paper's construction, where the rate
      comes from a multi-trial PSTH; without one it is self-estimated with
      a reflected Gaussian kernel (`bandwidth`, default `dither`), which
      keeps bursts but is conservative. No `symmetric` option: the drift
      it was meant to fix does not occur (Notes). `dither=None` ->
      `default_jitter_window` (STTC `4 * dt`), `dither=0` allowed (round
      trip). Continuous support; STTC via `null=` (one
      `_FIXED_WIDTH_NULLS` entry). PPC still circular-shift only.
      *Acceptance* (`tests/test_operational_dither.py`, 14 tests, ~4 s;
      plus the shared parametrized checks in `tests/test_sttc_surrogates.py`):
      zero dither is the identity (atol 1e-9, supplied and self-estimated);
      invariants (count, window incl. spikes on both edges, sorted); a
      constant supplied rate gives uniform `+/- dither` jitter (KS);
      a supplied 15 ms-bump profile keeps the in-bump spike fraction
      (0.446 vs observed 0.459) where uniform jitter of the same reach
      drops it to 0.309; shared fast rate modulation (independent pairs
      with common 15 ms bumps): 0/20 rejected with the supplied rate, 0/20
      self-estimated, uniform +/- 20 ms jitter 8/20; self-estimated: bursty
      short-ISI fraction 0.8166 vs 0.8167, Poisson displacement SD 0.12 *
      dither (pinned, test < 0.2), dense bursty level 0/30, sparse bursty
      0/20, power 8/8 on planted +/- 1 ms synchrony (bursty) and 8/8 with
      the supplied rate (bump trains), identical trains p = 2/201, burst
      flagship mean z ~1.3 (< 2.0; `bandwidth=10 * dt` > 2.5).
- [x] **Phase 3b — joint-ISI dither in operational time
      (`OperationalJointISINull`, name `operational_joint_isi`).** The
      paper's OJISID, shipped in `surrogates/operational.py`: the train is
      mapped with the Phase 3 map (`_operational_map`, same `rate_1` /
      `rate_2` / `bandwidth`), dithered there by the Phase 2 kernel on the
      joint histogram of the operational-time ISIs, and mapped back. The
      window is fixed in real time (`+/- dither`), so the kernel now takes
      a per-spike reach (`back` / `ahead`) instead of one scalar; existing
      `joint_isi` and `operational_dither` draws are bit-identical (hash
      over 26 configs before/after). `symmetric=True` is the default as in
      Phase 2b. Continuous support; STTC via `null=`. PPC still
      circular-shift only.
      *Acceptance* (`tests/test_operational_joint_isi.py`, 14 tests, ~8 s;
      plus the shared parametrized checks in `tests/test_sttc_surrogates.py`):
      invariants (count, order, window, `|disp| <= dither` in real time);
      a constant supplied rate reproduces `joint_isi` draw for draw; a
      supplied 15 ms-bump profile keeps the in-bump spike fraction at 50 ms
      reach (0.447, published draw 0.445, observed 0.459; real-time
      published `joint_isi` 0.370); self-estimated: TV 0.027, lag-1 0.855
      vs 0.871, bursty short-ISI fraction 0.815 vs 0.817; level on dense
      bursty 0/30, sparse bursty 0/20 (0/60 on three further sets), shared
      15 ms bumps 1/20 supplied and 0/20 self-estimated; power 8/8 on
      planted +/- 1 ms synchrony (both rate modes); burst flagship mean
      z 1.24 (< 2.0).
- [x] **Phase 3c — population rate profiles for single-trial recordings.**
      `PopulationRate` in `surrogates/population.py` (NumPy/SciPy, no
      manager). `pop.pair(i, j, exclude=())` returns `rate_1` / `rate_2`
      and the couplings. Each unit's profile is `1 + c * (pop / mean(pop)
      - 1)`, where `pop` is the smoothed summed activity without either
      tested train (total minus the left-out units) and `c` is the Poisson
      maximum-likelihood coupling. `c` may be negative; only the rate is
      kept non-negative (user decision). Options: `smoothing` (fixed 50 ms
      default, user decision, see Notes), `min_rate` (0.1 Hz),
      `weighting` ("spikes" / "equal"), `groups`, and `fs` for spike times
      not in seconds.
      *Acceptance* (`tests/test_population_rate.py`, 11 tests, ~3 s, and
      the simulations in Notes "Phase 3c results"): level near alpha for
      both operational nulls (1-8 %) except `operational_dither` with 60
      units, 50 ms drive and `dt` >= 75 ms (13-21 %; `jitter` 32-45 %,
      circular shift 59-62 %); power at `dt` <= 25 ms 94-100 %; leaving the
      pair in costs power with 60 units, so the exclusion stays; couplings
      of -0.5, 0, 0.4 and 0.8 recovered within 0.15; the null recommended
      per `dt` is in the `PopulationRate` docstring.
- [x] **Phase 4 — pattern jitter (`PatternJitterNull`, name
      `pattern_jitter`).** Shipped in `surrogates/pattern.py` as the method
      of Harrison & Geman (2009) instead of the drafted burst-detector
      version (Notes). ISIs up to `history` are kept exactly, so spikes
      linked by them form runs that move rigidly; runs are placed uniformly
      in bins of `width` (`None` -> `default_jitter_window`, STTC `4 * dt`)
      and stay more than `history` apart. Exact uniform sampling by dynamic
      programming (numba) on a lattice of `width / 200` steps from each
      run's observed position. `history` is required. `anchor="onset"`
      (default) holds only a run's first spike in its bin;
      `anchor="spike"` is the published constraint. `support_from_prep`
      counts the configurations, so a frozen (regular) train triggers the
      limited-support warning. PPC still circular-shift only.
      *Acceptance* (`tests/test_pattern_jitter.py`, 15 tests, ~12 s; plus
      two shared parametrized checks in `tests/test_sttc_surrogates.py`):
      draws are uniform over the brute-force enumeration of all admissible
      configurations and the count matches, both anchors; short ISIs exact
      and in order, no new ISI <= `history`, bins and window respected
      (shifted window and sample units included); `history=0` matches
      `interval_jitter`; bursts with a shared slow rate <= 7/40 rejected
      where `interval_jitter` rejects >= 14/20; co-timed bursts detected
      >= 11/12 at `dt` = 25 and 75 ms where `adaptive_dither` finds <= 2/12.
- [x] **Phase 5 — point-process GLM (`GLMNull`, name `glm`).** Shipped in
      `surrogates/glm.py` (NumPy + numba, no `statsmodels`). `fit_glm` fits
      one train on bins of `history / 100` by default: baseline, raised
      cosines on log lag, optional covariates `(times, values)`, ridge
      penalty, Fisher scoring. A bin holds a spike with probability
      `1 - exp(-mu)`, which is also what `simulate_glm` draws. `GLMFit`
      carries the time-rescaled ISIs and their KS test. `GLMNull` fits both
      trains and simulates both; `history` is required. Two defaults depart
      from the published model, each switchable (maintainer decision
      2026-12-22, Notes): `recent_spikes=2` (`None` = published sum over all
      spikes) and `lag_dependent=True` (`False` = published additive
      covariates). Runaway simulations raise. STTC via `null=` (ragged
      kernel, as `poisson`). PPC still circular-shift only.
      *Acceptance* (`tests/test_glm.py`, 16 tests, `tests/test_glm_null.py`,
      8 tests, ~26 s; plus two shared parametrized checks in
      `tests/test_sttc_surrogates.py`): likelihood, gradient and information
      equal a dense reference; a known 5 s sinusoidal rate recovered within
      10 % everywhere and a 4 ms dead time by the history; count within 8 %
      and short-ISI fraction within 0.04 for regular and irregular bursts;
      the KS test rejects a fit without history; the published history runs
      away on irregular bursts and says so; level <= 6/40 on Poisson trains
      with and without history, <= 5/30 on bursty trains with >= 28/30 power
      at `dt` = 5 and 50 ms; a shared 100 ms drive is flagged >= 17/20
      without covariate, >= 14/20 additive, <= 4/20 lag-dependent.
- [ ] **Phase 5b — GLM null for the PPC.** Evaluate `GLMNull` as an
      alternative to the circular shift in `spike_lfp_functions/spike_phase.py`
      and accept it there only if the simulations pass. Split from Phase 5
      (maintainer decision 2026-12-22). To settle: simulated trains differ in
      spike count, and rhythmic units need a `history` that spans the rhythm.
      *Acceptance:* the within-burst phase-similarity flagship is reproduced
      by the null and not flagged, including for rhythmic units that are not
      locked to the LFP; genuine phase locking is detected; the PPC default
      stays circular shift.

## Notes

- Citations: Louis, Gerstein, Grün & Diesmann (2010), "Surrogate spike train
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
- Phase 2 design (settled 2026-12-18, after prototyping): elephant's
  linear grid truncated at 100 ms dithers any spike whose ISI pair leaves
  the grid uniformly — exactly a burst's edge spikes (one ~4 ms, one
  ~500 ms ISI). Emulating that (grid zeroed beyond 100 ms) dropped the
  bursty short-ISI fraction from 0.82 to 0.65, worse than uniform 20 ms
  jitter (0.72): the Phase 1 edge-erosion failure again. The log-ISI grid
  covers both scales with one resolution (0.816), makes `sigma` a
  relative bandwidth and the null unit-free; the `x = log(a / b)`
  parametrization makes the line density Jacobian-free and fine near both
  neighbors. Burst flagship: both bounded dithers carry a similar residual
  positive bias (fixed-reps mean z +1.6 adaptive, +1.8 joint-ISI, +1.4 at
  `dither=0.01`) — with z this close to the two-sided ~2 threshold the
  CSM counts (4 vs 13/60) amplify a small difference; it is a property of
  one-sweep dithering on this flagship, not of the joint density.
  `dither=inf` (elephant's "fast" mode) is unsafe on bursty trains (mean
  z +7.9): an edge spike jumps to the `(short, long)` mode at the end of
  the previous burst; documented on `JointISINull.dither`.
- Sparse units (found 2026-12-18, after Phase 2 landed). Sparse
  Poisson-like units (0.2-0.5 Hz) are fine: ISIs >> dither, so the
  constant-sum line spans a sliver of the log grid, the density is flat
  across it and `joint_isi` reduces to uniform +/- dither (displacement SD
  0.56-0.57 of dither vs 0.577 uniform; identical trains p = 0.01).
  Sparse *bursty* units (~0.2 bursts/s, ~120 spikes / 100 s) break the
  level: 22/40 independent pairs rejected vs 0/40 for `adaptive_dither`.
  The grid is not empty (0/93 lines hit the uniform fallback). Mechanism:
  without chance coincidences the STTC sits on its floor
  `-(T_A + T_B) / 2`, the null SD collapses to ~1e-4 (coverage only), and
  the population-density draws bias the burst span, hence T, by 1-2 null
  SDs (observed -0.0046 vs null mean -0.0047) — a meaningless 2e-4 STTC
  difference flagged as significant. The bias scales with smoothing
  (`sigma` 0.05 / 0.15 / 0.3: 14 / 22 / 34 of 40; `use_sqrt` 22/40);
  `dither=0.005` gives 0/40 at a power cost. `adaptive_dither` survives
  because its displacements are exactly zero-mean per spike. Fixed in
  Phase 2b (symmetrized default); the mechanism turned out to be broader
  than the population-density draw (next note).
- Phase 2b design (settled 2026-12-20, after prototyping). Mechanism: the
  published draw moves a burst's first spike earlier (-0.18 ms) and last
  spike later (+0.14 ms) on average; the null coverage sits 1.9 null SDs
  above the observed. Candidates, all on the same sparse sets:
  (1) re-centering the draw on its conditional mean (9/20) and
  (2) reflecting it with the published, clipped window (17/20) fail: the
  correction is itself clipped at the dead time next to the short ISI;
  (3) `cutoff=False` alone: 0/40 on one seed, 5-7/40 on another;
  (4) a symmetric window without reflection *reverses* the drift (bursts
  contract: +0.24 / -0.26 ms, 21-23/40): the density gradient inside the
  window still pulls spikes toward the mode. Its first prototype showed
  0/40 only because the train's first/last spikes were still dithered
  uniformly over +/- 20 ms, whose coverage variance inflated the tiny
  sparse-train null spread and masked the bias - check such end effects
  before trusting a calibration result on sparse trains;
  (5) Metropolis-Hastings with the smoothed density as exact stationary
  target: one step moves only 8 % of spikes (0/40 for that reason),
  10 steps drift *more* (33/40). The general point: the observed train is
  not in equilibrium under its own smoothed density, so any null whose
  draws follow that density drifts, and on sparse trains, where the STTC
  null spread is only coverage, any drift is rejected. Only exactly
  zero-mean displacements are calibrated there. (6) Symmetric window +
  reflection: 0/40 everywhere, coverage z -0.01. Half the room (like
  `adaptive_dither`) was preferred over the full room: TV 0.10 vs 0.11,
  lag-1 0.79 vs 0.77, flagship z 1.23 vs 2.23; both 0/40. Edge spikes of
  the train use the same symmetric rule for consistency. Shipped as the
  default with `symmetric=False` for the published method (user decision:
  a departure from the literature stays switchable so the published
  effect is reproducible and the difference can be studied).
- Burst-preserving dithers lose power when `dt` exceeds the within-burst
  ISI (inherent, not a bug): a null that keeps bursts keeps their
  coincidences. On identical sparse bursty trains (`dt` = 5 ms, burst
  ISIs ~4 ms) `adaptive_dither` and the symmetrized `joint_isi` give
  p = 1.0 (5 seeds; the published `symmetric=False` 0.12-0.26), while
  uniform jitter detects them (p = 0.01). Such nulls only test synchrony
  finer than the burst ISI; documented on both config docstrings.
- Phase 3 scheduling (settled 2026-12-20). The original draft mapped
  spike times through the ISI-distribution CDF; that transforms
  intervals, not times, and is not the paper's construction (which also
  had its authors miscited as Louis, Borg-Graham & Gerstner). Decisions:
  rate-based `Lambda(t)`; `dither` is a real-time width at the mean rate;
  uniform dither only (OJISID deferred to Phase 3b); symmetrize as in
  Phase 2b if the drift shows up, published draw behind
  `symmetric=False`.
- Phase 3 design (settled 2026-12-20, after prototyping; drivers were
  scratch scripts, numbers on the Phase 1/2b pair sets, `dither` 20 ms).
  (1) No drift: burst spans change by <= 0.01 ms under the published
  uniform-in-`u` draw (the self-estimated rate is centered on each
  spike, so the local map is near-symmetric), sparse bursty level 0/20 for
  both the published and a reflected draw - `symmetric` was dropped as
  agreed. (2) With a self-estimated rate the bandwidth decides
  everything, because each spike's own kernel bump dominates the local
  rate and pins it: bw = dither keeps bursts exactly (0.817), flagship z
  1.3, shared 15 ms bumps 0/30, but Poisson displacement SD only 0.12 *
  dither; bw 2.5 * dither: 0.80, z 3.1; KDEpy ISJ (~75 ms on bursty, 2.7 s
  on Poisson trains): 0.775, z 4.6, bumps 7/30; Silverman (~8 s) equals
  uniform jitter (z 13.6, sparse level 15/20). (3) A leave-one-out rate
  (each spike's map without its own bump; per-spike local tables, cap on
  the real-time reach) unpins the spikes (Poisson SD 1.5-7 * dither) but
  loses the rate calibration (shared bumps 4-10/30, no better than
  `adaptive_dither` 6/30), clumps mildly (ISIs < 5 ms 0.027-0.031 vs
  0.021) and runs ~10x slower: a 15 ms bump holds ~2 spikes of one
  train, so no single-train estimate sees that rate. Rejected. (4) The
  true rate supplied: shared bumps 0/30 (15 and 50 ms), power 8/8,
  displacement SD 0.72-0.92 * dither - the method as published. Hence
  caller-supplied rates with the self-estimated fallback (user decision).
  Phase 5 GLM intensities are a natural `rate_*` source.
- Phase 3b design (settled 2026-12-21; `dither` 20 ms). (1) The published
  window still drifts in operational time: bursts widen by 0.32 ms and
  independent sparse bursty pairs are rejected 6/20 and 27/60, vs 0/20 and
  0/60 symmetrized (window = the smaller one-sided reach, reflection in
  operational time; burst-span change 0.01 ms). (2) Shared 15 ms bumps, 60
  independent pairs: supplied rate 5/60 symmetrized, 1/60 published;
  self-estimated 2/60 symmetrized, 13/60 published; `joint_isi` 2/60
  symmetrized, 7/60 published; uniform +/- 20 ms jitter 18/60. So the
  supplied rate repairs the *published* draw, but the symmetrized
  `joint_isi` already holds its level here: these sims show no level
  advantage of `operational_joint_isi` over it. (3) The self-estimated
  rate restrains the spikes less than in Phase 3 (Poisson displacement SD
  0.36 * dither vs 0.12), because the window is fixed in real time; with
  `bandwidth` far above the ISIs the null approaches `joint_isi`. (4)
  `cutoff` acts on operational-time ISIs, so real ISIs can undercut the
  observed minimum where the supplied rate varies (worst of 4 bump trains
  0.44x symmetrized, 0.19x published). Accepted and documented: the paper
  does not model refractoriness either.
- Phase 3c constraints (2026-12-21). `dt` spans 5-125 ms, so one null does
  not serve all windows. Power on Poisson trains (600 s, constant supplied
  rate, 10 % of spikes shared within +/- `dt`, `dither` = 4 * `dt`, 20
  pairs): at 1 Hz every null detects >= 19/20 at every `dt`; at 5 Hz the
  symmetrized `operational_joint_isi` falls to 13/20 at 75 ms and 6/20 at
  125 ms (`joint_isi` is identical at constant rate), since its window is
  capped at half the shorter ISI. Published draw and `operational_dither`
  20/20 and 17/20, circular shift 20/20 and 20/20. Level 0-2/20
  throughout. Not measured: 15 Hz above `dt` = 5 ms, and bursty trains. So
  the ISI-bounded nulls suit `dt` = 5-25 ms, and wide windows need
  `operational_dither` with a supplied rate or an operational-time shift.
  The assumption recorded here that the smoothing must be clearly wider
  than `dt` was wrong for a leave-pair-out rate (next note).
- Phase 3c results (2026-12-22; scratch drivers; 600 s, log-normal unit
  rates with median 4 Hz, coupling uniform in 0-1 to a shared log-normal
  drive of timescale tau; planted = 10 % of spikes shared within
  +/- `dt`; alpha = 0.05; `dither` = 4 * `dt`).
  (1) Smoothing: % rejected for independent / planted pairs,
  `operational_dither`, 128-169 pairs per cell. "true" is the simulated
  rate.

  | units, tau, `dt` (ms) | true | SD 25 ms | 50 ms | 100 ms | 250 ms | 1 s |
  |---|---|---|---|---|---|---|
  | 60, 50, 25 | 2/99 | 5/99 | 8/99 | 14/99 | 27/99 | 29/100 |
  | 60, 50, 125 | 5/56 | 17/74 | 13/69 | 13/74 | 31/83 | 44/86 |
  | 60, 200, 25 | 1/99 | 2/99 | 2/99 | 4/99 | 2/99 | 3/100 |
  | 60, 200, 125 | 6/57 | 9/59 | 7/56 | 5/58 | 11/70 | 32/79 |
  | 300, 50, 25 | 2/99 | 8/99 | 4/99 | 16/99 | 21/100 | 28/100 |
  | 300, 50, 125 | 5/58 | 5/55 | 6/54 | 10/64 | 37/79 | 49/84 |
  | 300, 200, 25 | 3/99 | 4/99 | 5/99 | 4/99 | 5/99 | 5/99 |
  | 300, 200, 125 | 1/61 | 3/61 | 3/56 | 5/57 | 6/71 | 31/79 |

  The kernel has to resolve the shared drive, and a narrow one does not
  absorb synchrony of the pair, which is absent from the other units. In a
  small check (4-17 pairs per cell) sharing the planted spikes with 10 % of
  the units changed little. Hence a fixed 50 ms rather than a multiple of
  `dt`. (2) Leaving the pair in, at 25 ms and `dt` = 125 ms: power with 60
  units falls from 74 to 50 % (tau 50 ms) and from 59 to 46 % (200 ms);
  with 300 units by 3-5 points. (3) Shipped defaults, 96-179 pairs per
  cell, independent / planted:

  | units, tau, `dt` (ms) | `jitter` | `circular_shift` | `operational_dither` | `operational_joint_isi` |
  |---|---|---|---|---|
  | 60, 50, 5 | 2/100 | 41/100 | 3/100 | 2/100 |
  | 60, 50, 25 | 7/98 | 61/100 | 6/99 | 8/98 |
  | 60, 50, 75 | 45/91 | 62/98 | 21/91 | 5/64 |
  | 60, 50, 125 | 32/76 | 59/91 | 13/61 | 3/28 |
  | 60, 200, 5 | 1/100 | 45/100 | 4/100 | 5/100 |
  | 60, 200, 25 | 1/95 | 64/99 | 3/96 | 1/95 |
  | 60, 200, 75 | 5/85 | 72/100 | 2/83 | 2/61 |
  | 60, 200, 125 | 16/64 | 66/91 | 8/65 | 4/27 |
  | 300, 50, 5 | 1/100 | 49/100 | 2/100 | 2/100 |
  | 300, 50, 25 | 9/97 | 56/100 | 8/100 | 8/94 |
  | 300, 50, 75 | 41/83 | 64/93 | 6/77 | 7/53 |
  | 300, 50, 125 | 43/74 | 62/91 | 5/54 | 3/28 |
  | 300, 200, 5 | 2/100 | 41/100 | 4/100 | 3/100 |
  | 300, 200, 25 | 3/96 | 60/100 | 4/99 | 5/99 |
  | 300, 200, 75 | 3/77 | 68/93 | 4/78 | 3/54 |
  | 300, 200, 125 | 16/60 | 62/94 | 8/60 | 5/26 |

  With 60 units a rate that resolves 50 ms is noisy, so part of a fast
  drive stays unexplained. Pairs were redrawn from the same population five
  at a time, so the binomial error is a lower bound. Not simulated: bursty
  units, several independent drives, negative couplings in the STTC sims.
- Not scheduled: Louis et al. recommend shifting the whole train in
  operational time (their OSHIFT) as the method of choice; no phase covers
  it. It needs an externally supplied rate and would reuse
  `_operational_map`. Phase 3c supplies such a rate, and the shift is the
  natural candidate for `dt` >= 75 ms, where `operational_joint_isi` loses
  power; still to be decided.
- Phase 4 design (settled 2026-12-22, maintainer decision after a scratch
  prototype). (1) Citation: Harrison & Geman (2009), "A rate and
  history-preserving resampling algorithm for neural spike trains", Neural
  Comput 21:1244-1258, defines pattern jitter (parameters L and R, dynamic
  programming). Phase 1 had cited it for interval jitter, which is its
  R = 0 case; that docstring now cites Amarasingham et al. (2012). (2) No
  `max_int_bursts`: with matched 20 ms thresholds it performed like
  `history` = 20 ms, but it adds thresholds and a minimum count, and moved
  bursts can merge, so surrogates no longer have the same bursts as the
  data and the conditional test is not exact. (3) Why add it: % rejected at
  `dt` = 5 / 25 / 75 / 125 ms (100 pairs, 200 surrogates, 300 s, bursts of 5
  spikes 4 ms apart at 1/s, `width` = 4 * `dt`; operational rate
  self-estimated; prototype sampler for the pattern row):

  | Null | independent | shared slow rate | 25 % co-timed |
  |---|---|---|---|
  | `circular_shift` | 7 / 6 / 3 / 3 | 43 / 75 / 91 / 95 | 100 / 100 / 100 / 100 |
  | `interval_jitter` | 6 / 39 / 48 / 55 | 19 / 95 / 100 / 100 | 10 / 100 / 96 / 87 |
  | `operational_dither` | 0 / 15 / 16 / 15 | 0 / 41 / 86 / 95 | 0 / 80 / 99 / 100 |
  | `adaptive_dither` | 0 / 0 / 0 / 2 | 0 / 0 / 0 / 0 | 0 / 0 / 0 / 0 |
  | `joint_isi` | 0 / 0 / 0 / 0 | 1 / 0 / 0 / 0 | 0 / 0 / 0 / 0 |
  | `pattern_jitter`, `history` 20 ms | 7 / 6 / 3 / 4 | 2 / 6 / 8 / 2 | 93 / 100 / 100 / 100 |

- Phase 4 results, shipped code (2026-12-22; same setup, `dt` = 5 / 25 /
  125 ms). Messy bursts: 2-8 spikes, log-normal ISIs (median 8 ms, log SD
  0.6), plus 2 Hz single spikes. Shared fast: 50 ms SD onset-rate bumps, 1/s.

  | Bursts, `history` (ms), anchor | independent | shared slow | shared fast | 25 % co-timed |
  |---|---|---|---|---|
  | clean, 8, onset | 3 / 7 / 3 | 2 / 6 / 3 | 2 / 37 / 100 | 92 / 100 / 100 |
  | clean, 20, onset | 5 / 7 / 1 | 2 / 5 / 4 | 3 / 43 / 100 | 91 / 100 / 100 |
  | clean, 100, onset | 5 / 7 / 1 | 4 / 5 / 5 | 2 / 42 / 100 | 91 / 100 / 100 |
  | clean, 20, spike | 3 / 8 / 2 | 1 / 7 / 3 | 3 / 15 / 100 | 11 / 100 / 100 |
  | messy, 8, onset | 4 / 11 / 19 | 6 / 41 / 58 | 4 / 23 / 67 | 45 / 98 / 62 |
  | messy, 20, onset | 6 / 2 / 5 | 5 / 2 / 8 | 8 / 19 / 94 | 38 / 100 / 80 |
  | messy, 50, onset | 6 / 2 / 2 | 5 / 0 / 5 | 9 / 31 / 96 | 22 / 100 / 82 |
  | messy, 100, onset | 5 / 4 / 1 | 5 / 2 / 4 | 9 / 27 / 98 | 21 / 100 / 86 |
  | messy, 20, spike | 4 / 5 / 6 | 5 / 5 / 11 | 4 / 7 / 90 | 3 / 95 / 78 |

  A `history` that cuts through bursts loses the level; a long one costs
  power only at 5 ms. Shared rate faster than `width` is flagged, by
  design: combining rigid runs with a supplied rate profile is not covered.
  The onset anchor pays off at small `dt`, where a burst fills most of a
  bin. Not simulated: high-rate units, whose typical ISI approaches
  `history`.
- Phase 5 design (settled 2026-12-22, maintainer decisions after a scratch
  prototype; 300 s trains, `history` 100 ms, 1 ms bins). (1) Published
  history: on irregular bursts all 200 simulated trains reached the spike
  limit; on regular bursts 55 of 200. With only the last 1 or 2 spikes
  none did. Level, power and fit were alike for 1, 2 and 3; 2 was chosen. (2) The Poisson
  likelihood does not match a simulator with at most one spike per bin:
  counts fell short by about 20 % on bursts. Hence `1 - exp(-mu)`. (3) An
  additive covariate scales within-burst firing and burst onsets alike.
  Most spikes lie within bursts, so the fitted effect is too small. Letting
  it vary with the lag of the last spike (the history basis plus one
  coefficient for no recent spike) repairs this. (4) `GLMNull` differs from
  the dithers in that spike counts vary and nothing is anchored to the
  observed spikes, so it is not blind above the within-burst ISI.
- Phase 5 results, shipped code (2026-12-22; 300 s, 200 surrogates,
  % rejected at `dt` = 5 / 25 / 125 ms). Bursts at 1/s as in Phase 4:
  regular (5 spikes, 4 ms apart) and irregular (2-8 spikes, log-normal ISIs,
  plus 2 Hz single spikes that ignore the drive). `p` is the true drive,
  log-normal with SD 5 s (slow) or 100 ms (fast). 45-46 pairs per cell, so
  +/- 6 points at the nominal level.

  | Bursts, covariates | independent | shared slow | shared fast | 25 % co-timed |
  |---|---|---|---|---|
  | regular, none | 7 / 4 / 0 | 70 / 91 / 100 | 93 / 100 / 100 | 100 / 100 / 100 |
  | regular, log p, additive | | 41 / 83 / 100 | 85 / 96 / 100 | |
  | regular, log p | 4 / 4 / 2 | 0 / 2 / 2 | 2 / 0 / 0 | |
  | regular, log p and p | | 4 / 0 / 0 | 0 / 0 / 0 | |
  | irregular, none | 9 / 11 / 4 | 89 / 93 / 98 | 96 / 100 / 98 | 100 / 100 / 98 |
  | irregular, log p, additive | | 22 / 31 / 20 | 29 / 27 / 13 | |
  | irregular, log p | 9 / 11 / 4 | 16 / 20 / 7 | 20 / 31 / 20 | |
  | irregular, log p and p | | 2 / 4 / 4 | 2 / 9 / 7 | |

  `log p` alone fails on the irregular units because the single spikes
  ignore the drive, so the log rate is not linear in `log p`; adding `p`
  repairs it without knowing the mixture. The KS test does not notice (0 %
  of these fits rejected): it judges the ISIs, not the covariates.

  Rates from `PopulationRate` (60 units, couplings uniform in 0-1, planted =
  10 % of spikes shared within +/- 2.5 ms, 72 pairs in 24 populations; log
  rate as only covariate):

  | Units, tau (ms) | independent, no covariate | independent | planted |
  |---|---|---|---|
  | Poisson, 50 | 44 / 60 / 58 | 8 / 18 / 3 | 100 / 100 / 67 |
  | Poisson, 200 | 49 / 64 / 68 | 4 / 6 / 14 | 100 / 100 / 81 |
  | irregular, 50 | 28 / 33 / 19 | 12 / 14 / 7 | 100 / 100 / 65 |
  | irregular, 200 | 39 / 46 / 36 | 8 / 14 / 8 | 100 / 96 / 64 |

  Several cells lie above 5 %: a noisy rate estimate does not explain all of
  the drive. Adding the rate itself made no measurable difference here
  (25-26 pairs per cell). Not simulated: high-rate units, recordings longer
  than 300 s, several drives. A 61-column spline for unsupervised slow drift
  has ~570 coefficients and is too slow to be useful (only 2 pairs per cell
  finished); a cheaper drift term is not scheduled.
- The five methods are independent phases; each lands standalone with the
  suite green. Phases 1-3 share the ISI-machinery theme and are cheapest to
  schedule together.
- `interval_jitter` with a width above the burst duration scatters bursts
  over their bin (at the STTC default width 4 * dt = 20 ms it flags the burst flagship 60/60): it
  conditions on binned rate, not on ISI structure. Use `adaptive_dither` (or
  the later Phase 2-4 nulls) when bursts must survive.
- All new nulls have continuous support, so `warn_limited_support` never
  fires for them; `sttc_methods.surrogate_support` just reports inf.
- All nulls, the GLM included, stay pure NumPy/SciPy + numba per the
  AGENTS rules (no scipy inside `@njit`).
- The PPC circular-shift-only acceptance stays until Phase 5b passes its
  evaluation; the STTC gets every new null automatically through the
  existing dispatch.

