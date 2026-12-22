# Statistic-agnostic surrogate module + PPC circular-shift null

Status: done
Depends on: none
Next: — (follow-ups listed under Future in `ROADMAP.md`)

## Motivation

The surrogate machinery added for the STTC (null configs, batched train
generation, support counting, add-one p-values, the CSM sequential test)
lived inside `sttc_methods.py` although only the evaluation kernels are
STTC-specific. PPC has the same problem as the STTC: the population
distribution of the statistic is highly leptokurtotic, so population-level
parametric thresholds fail and a per-pair surrogate null is needed — but for
spike-LFP phase coupling the only sound null is the circular shift, which
keeps the spike train (ISIs, bursts, its own rate modulation) and the phase trace
rigid and randomizes only their relative alignment. Extracting the machinery
makes the PPC null a thin consumer instead of a second copy.

## Phases

- [x] **Phase 1 — extraction.** The null configs, `_as_generator`, the chunk
      builders, support counting, `surrogate_p_value`, `CSMTail`,
      `csm_interval` and a generic `sequential_mc_test` moved verbatim into
      `functions/surrogates.py`; `prepare_trains`/`null_prep` split the old
      `_prepare_surrogates` so each statistic injects its own validation
      (the STTC keeps the `dt > 0` check and the tile-saturation guard,
      which must run before the null dispatch — a saturated pair has no
      meaningful null under any model). `sttc_methods` keeps the numba
      kernels and thin wrappers and re-exports the configs, so every
      pre-existing import path survives; `synthetic_spike_train` re-imports
      `_as_generator`.
      *Acceptance:* full suite + ruff, with seeded draws bit-identical to
      the pre-refactor API — fixture `tests/data/sttc_surrogate_baselines.npz`
      captured before the move; all four nulls, both significance runs,
      supports, the CSM interval and a p-value compare OK.
- [x] **Phase 2 — closed-form PPC.** The pairwise dot-product mean is a
      U-statistic with the exact identity
      `(C² + S² − n) / (n(n−1))` (`C`/`S` = cosine/sine sums), so `ppc`
      computes it in O(n) time and memory — ~9000x faster than the O(n²)
      matrix/`triu_indices` passes at n = 10k spikes, with no GB-scale
      temporaries (measured on the dev machine). `ppc_dot_product`
      delegates (values agree to summation order, ~1e-16 relative — the
      magnitude the STTC cleanup accepted); `ppc_numba` stays, demoted to
      the slow pairwise oracle that pins the closed form in tests, the same
      kernel-vs-oracle pattern as the STTC.
      *Acceptance:* `tests/test_circular_stats.py` — oracle equivalence
      across sizes, analytic cases, exact delegation, unbiasedness under
      uniformity (E[PPC] = 0 vs the +1/n bias of R²), nan below two phases.
- [x] **Phase 3 — PPC null.** `ppc_surrogate_dist`/`ppc_significance`/
      `ppc_support` in `spike_lfp_functions/spike_phase.py`: shifting spikes
      by `k * nperseg` samples is exactly reading the trace rolled by `k`
      bins, so the null runs on the bin grid through the generic
      `SurrogateStream` with the closed form vectorized over rep chunks
      (no numba kernel needed). Only the circular shift is accepted;
      `min_shift=None` auto-fits one dominant cycle (median unwrapped
      slope); support is finite on the bin grid and warns when `reps`
      exceed it. Manager wiring (surrogate p-values inside the
      `spike_phase`/`csd_spike_phase` output dicts) is deliberately not
      scheduled yet.
      *Acceptance:* `tests/test_ppc_surrogates.py` — shift==roll
      equivalence, support math and limited-support warning, power against
      phase locking, empirical level under independence (60 sims, ≤ 8
      rejects at alpha = 0.05), and the flagship burst case: within-burst
      phase similarity that inflates PPC ~8 sigma above iid-phase
      thresholds is reproduced by the rigid-shift null and not flagged.
- [x] **Phase 4 — oscillation-aware auto minimum shift (follow-up request).**
      The Phase 3 auto rule (one dominant cycle from the median unwrapped
      slope) is wrong for mixed-frequency traces: a near-periodic trace
      stays coherent with its own shifts for several cycles, so shifts of
      one cycle fill the null with near-identical surrogates. The auto
      `min_shift` is now the first lag at which the shifted-self coherence
      `R[k] = |mean(exp(i*(phase[(t+k) % n] - phase[t])))|` (one FFT,
      `_shifted_self_coherence`) drops below 0.5 — the distance at which
      the oscillation stops predicting its own phase. Measured on a 50-cycle
      trace (mean cycle 40 bins): modulation 0.4 → 24 bins, modulation 0.1
      → 99 bins; a pure stationary tone (or constant trace) never
      decorrelates, so the degenerate null is refused with an error asking
      for an explicit `min_shift`. Public signatures unchanged; the STTC
      machinery untouched (bit-identity fixture unaffected).
      *Acceptance:* `tests/test_ppc_surrogates.py` — the auto bound is the
      exact first coherence crossing, near-periodic traces demand a larger
      minimum shift than richly modulated ones, pure-tone/constant traces
      are refused (explicit `min_shift` still allowed as an informed
      choice), and the full suite stays green.

## Notes

- Verbatim move, not unification: the scalar generators in
  `synthetic_spike_train.py` and the batched chunk builders consume the rng
  differently, so merging them would silently change every seeded null.
  The duplication is deliberate and documented in the module docstring.
- Test traces must be modulated: for a pure stationary tone every circular
  shift is an exact re-alignment (pairwise phase differences are
  shift-invariant) and the null degenerates to a point mass at the
  observation. Real LFP phase traces get their null spread from frequency
  drift and amplitude modulation.
- Shifts at integer multiples of the dominant period are weakly
  randomizing for quasi-periodic traces; the Phase 4 coherence rule scales
  the auto minimum shift with exactly that near-periodicity (weakly
  modulated traces demand several cycles), and a pure stationary tone is
  refused outright instead of silently building a degenerate null.
  Follow-up refinements under consideration (tracked in `ROADMAP.md`):
  exclude the neighborhoods of all period multiples from the admissible
  shift set (not just the lower bound); wire surrogate p-values into the
  `spike_phase()`/`csd_spike_phase()` manager outputs; and report a
  per-trace phase intrinsic timescale from the initial decay of `R(k)`.
- `ppc` returning `nan` below two phases replaces the old
  RuntimeWarning-plus-nan of the empty-triu mean in `ppc_dot_product`.
