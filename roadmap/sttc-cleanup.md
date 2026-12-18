# STTC cleanup and correctness fixes

Status: done
Depends on: none
Next: —

## Motivation

`sttc_methods.py` carried three parallel STTC implementations — the numba
kernel used in production plus slow Python ports of the Elephant and
Nieus/Cutts code that existed only for cross-checking — and the vendored C
originals they were ported from. The ports were dead weight (reachable only
through a hidden `compute_sttc` branch), and auditing them surfaced two real
defects in the surviving implementation that had been inherited from the
original C code, plus one live defect in upstream Elephant itself.

## Phases

- [x] **Phase 1 — single implementation.** Removed `sttc_ele`/`run_p`/`run_t`,
      `sttc_python`/`run_T_python`/`run_P_python`, the legacy surrogate shims
      (`_sttc_sig`, `_gen_bootstrap_sttc`, `_shuffle/shift/jitter_bootstrap_sttc`
      and the orphaned `_iei_params_from_rate`/`_renewal_surrogate_dist`) and
      the vestigial ignored `sttc_version`/`output_type` parameters.
      `SpkManager.compute_sttc` lost its `sttc_version` argument and always
      uses the numba kernel (its four coincidence-diagnostic columns are now
      unconditional). Deleted the dead `acq/spk_parallel_proc.py` (broken
      `from . import spike` import since the acq refactor), the experimental
      `spike_functions/spike.py` (drops the `scikit-learn` dependency),
      the unreferenced `spike_ccg.py`/`gte.py`, and the vendored
      `spike_time_tiling_coefficient.c`/`correlation_index.c` (provenance in
      the notes). The tests now check the numba kernel against a slow oracle
      that encodes the published definition directly (brute-force "any"
      matching for P, interval sweep for the tile-union T) instead of against
      a second port.
      *Acceptance:* `uv run pytest tests/test_sttc_surrogates.py
      tests/test_compute_sttc.py`, `uv run ruff check .`, plus a randomized
      before/after snapshot: all non-degenerate pairs identical up to float
      rounding (worst observed difference 2.7e-15, from summation order).
- [x] **Phase 2 — correctness fixes in the surviving kernel.** `run_T` now
      computes the exact union of the ±dt tiles (interval sweep over the
      sorted train), fixing single-spike trains whose tile overhangs both
      window edges: the old Cutts `if/elif` clamps applied only one edge
      correction and could return T > 1 (e.g. T = 1.1 for one spike at the
      middle of a window with dt > window/2; for N >= 2 the old code was
      already exact). The 0/0 saturation guard no longer reports perfect
      synchrony for trains that merely tile the whole window: one saturated
      half is dropped and the informative half returned alone; two saturated
      halves return `nan` unless the trains are identical (limiting value 1);
      `sttc_surrogate_dist`/`sttc_significance`/`surrogate_support` raise on
      saturated coverage instead of building a degenerate null.
      *Acceptance:* same test run; the independent-trains snapshot case that
      previously returned exactly +1.0 at large dt now returns `nan`.
- [x] **Phase 3 — robustness and edge cases (follow-up audit).**
      `sequential_mc_test` now judges "fail_to_reject" on the tails'
      persistent `CSMTail` state (tails certifying in different chunks used
      to run to `max_reps` and come back "inconclusive") and reports the
      deciding tail's interval at its stopping time. `sttc` validates its
      inputs (sorted, finite, inside `[start, stop]`, `dt`) and raises
      `ValueError`; the surrogate kernels call the unchecked `_sttc_core`.
      `run_T` ignores tiles outside the window; empty trains return `nan`
      (unmeasurable) instead of 0. Non-finite surrogates are excluded, with a
      warning, from `surrogate_p_value` and the sequential test. The
      circular-shift null no longer duplicates the identity shift at
      `min_shift=0`; empty renewal surrogates are redrawn.
      `cluster_spike_ids` uses the half-open window `[start, end)`;
      `SExpDecay.fit` returns a `nan` fit on degenerate data;
      `create_sttc_graph` keeps isolated nodes and skips `nan` weights;
      iSTTC lag windows are clipped against edge rounding.
      *Acceptance:* `uv run pytest -q tests/test_sttc_robustness.py
      tests/test_sttc_surrogates.py tests/test_surrogates.py` (103 passed);
      seeded surrogate baselines unchanged.

## Notes

- Definition (Cutts & Eglen 2014, J. Neurosci. 34(43)): P_A = fraction of
  A's spikes within dt of ANY B spike — never pair-counted; verified against
  every historical Elephant implementation (PR #136 break-loop port, the
  `searchsorted` era, and current master's `np.isclose` + `np.any`), all of
  which count each spike at most once, as does this package's `run_P`.
  T_A = fraction of the record covered by the UNION of A's ±dt tiles. The
  overlap handling is a feature, not a bug: d/dT [(P − T)/(1 − P·T)] =
  (P² − 1)/(1 − P·T)² ≤ 0, so the union correction can only raise the index,
  and it is what keeps STTC ≈ unbiased (chance P_A ≈ T_B) for bursty/high-rate
  trains; summing overlapping tiles instead would bias it downward.
- Live upstream Elephant defect (as of master): `run_p` calls
  `np.isclose(..., atol=dt)` without `rtol=0`, so the effective coincidence
  window widens as `dt + 1e-5·|t|` (≈ +30 ms at t = 3000 s with dt = 5 ms).
  The local port had already fixed this with `rtol=0` before being removed.
  Worth filing upstream.
- Range: for any pair, STTC ≥ −(T_A + T_B)/2, attained exactly when
  P_A = P_B = 0; −1 is unreachable (T_B = 1 forces P_A = 1), but the infimum
  approaches −1 via dense interleaving with cross-spike distances just over
  dt (tiles nearly coincide). For sparse pairs the negative side is heavily
  compressed — a perfectly dyssynchronous 5 Hz pair at dt = 25 ms scores
  about −0.25 — so report coverage alongside, or use the surrogate nulls
  (`sttc_significance`), rather than comparing raw magnitudes across rates.
  Rule of thumb: keep dt small enough that both trains tile well under half
  of the window; near saturation the index amplifies sampling noise.
- Provenance of deleted artifacts (all recoverable from git history):
  `spike_time_tiling_coefficient.c` is Cutts' original
  (github.com/CCutts/Detecting_pairwise_correlations_in_spike_trains);
  `correlation_index.c` is the C original of `spike_correlation_index.py`;
  the removed Python port descended verbatim from Thierry Nieus'
  `sttc_new_v2.py` (github.com/thierrynieus/Spike-Time-Tiling-Coefficient-),
  which also inspired Elephant PR #438.
- `sttc` checks that trains are sorted (and finite, inside the window)
  rather than sorting them itself; the surrogate machinery sorts explicitly
  and Kilosort-derived cluster times are sorted by construction, so the
  hot paths call the unchecked `_sttc_core`.
