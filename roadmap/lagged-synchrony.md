# Lagged synchrony: cross-correlation between spike trains

Status: unscheduled
Depends on: surrogate-module (done); Phase 3 also on trial-synchrony Phases 0-1 (`Epochs`, epoch-wise STTC)
Next: Phase 0 (settle the lag sign, document and test `sttc_crosscorr`)

## Motivation

The STTC and its significance test only look at zero lag. Two neurons can be
coupled with a delay (for example 21 ms) and look unrelated at a narrow `dt`,
or look synchronous at a wide `dt` without showing that there is a delay.

What exists: `sttc_crosscorr` in `spike_functions/intrinsic_timescale.py`
computes the STTC over lags for two trains, but has no docstring, no manager
method and no significance test. `isttc` uses the same kernel on one train
against itself (an autocorrelation) to fit a timescale.

A second gap is the assumption of one fixed relation per session. Over a long
recording, neuron 1 may lead for a while and neuron 2 later. The session-wide
curve then shows a peak on both sides, like a rhythm or a random order per
event would (Notes).

End state: for a pair, report at which lag the trains are coupled, how
precisely, whether that survives a test over all scanned lags, and whether
the leader changes during the session.

## Design

- **Lag and window are separate settings.** The lag is where to look; `dt` is
  the resolution. Peaks closer than about `2 * dt` merge, and a lag step above
  `2 * dt` leaves gaps.
- **One test per pair, not one per lag.** The statistic is the largest
  standardized deviation over all lags. Each surrogate gets the same maximum,
  which corrects for having searched.
- **Reuse the null machinery.** `SurrogateStream` draws trains and the lag
  scan is one more consumer. No new null is needed.
- **Direction is a separate question from coupling.** First test whether there
  is a peak, then whether it is one-sided, then whether the side changes.

## Phases

- [ ] **Phase 0 — `sttc_crosscorr` as a documented function.** Settle the lag
      sign (Open decisions). Write the docstring, including that the analysis
      window shrinks with the lag. Move it out of `intrinsic_timescale.py`,
      keeping the import path; `isttc` stays numerically identical.
      *Acceptance:* tests plant a delay in each direction and find the peak at
      the documented sign; swapping the trains mirrors the curve; lag 0 equals
      `sttc`; `gen_reference.py --check` passes.
- [ ] **Phase 1 — raw cross-correlogram.** A numba kernel for spike-time
      differences within `+/- max_lag`, as counts and as rate of train 2
      around spikes of train 1. It shows the shape the STTC curve smooths.
      *Acceptance:* equals a brute-force pairwise histogram; a train against
      itself equals `autocorrelogram` apart from documented differences.
- [ ] **Phase 2 — significance over a lag range.** A function returning the
      curve, a simultaneous null band, the best lag and one p-value per pair.
      Per-lag null mean and SD come from a separate first set of surrogates,
      so the maximum is a fixed scalar statistic and `sequential_mc_test` can
      be reused (upper tail only; it is two-sided today).
      *Acceptance:* at most 5 % false positives, within binomial error, over
      the whole scan on independent Poisson, bursty and slowly co-modulated
      pairs (each with a suitable null); an uncorrected per-lag test is shown
      to exceed it; planted delays of 0, 5 and 21 ms are recovered within `dt`.
- [ ] **Phase 3 — does the leader change?** The lag curve per block of the
      session, giving a lag x time map. Per block, a signed asymmetry: coupling
      at positive minus negative lags. Test whether it varies more across
      blocks than one constant relation would produce.
      *Acceptance:* separates the three cases in Notes (fixed leader, leader
      that switches, random order per event) and a rhythmic pair; level holds
      for bursty trains; the minimum usable number of coincidences per block
      is measured and enforced (`nan` below it).
- [ ] **Phase 4 — manager method.** `SpkManager` gains a lagged counterpart of
      `compute_sttc` over all pairs, returning best lag, height, p-value and
      asymmetry; false-discovery control across pairs is documented.
      *Acceptance:* smoke test on `synthetic_manager` and an entry in
      `test_store_contract.py`.
- [ ] **Phase 5 — Gaussian window (optional).** A smooth weight on the
      distance to the nearest spike, replacing the square tile in both P and T.
      Its case is stronger here than at zero lag: a square window turns a sharp
      peak into a plateau `2 * dt` wide and can flip the sign of a rhythm.
      *Acceptance:* a square weight reproduces `sttc`; best-lag error is
      smaller than for the area-matched square window, or the phase is dropped.

## Open decisions (maintainer)

- **Lag sign.** Today a peak at a *negative* lag means train 1 fires first.
  The usual cross-correlogram convention is the opposite: positive means
  train 2 follows train 1. Only the re-export uses the function in this
  package, so flipping it is cheap now, but it breaks outside callers
  silently. Recommendation: flip, with a changelog entry.
- **Block length in Phase 3.** Fixed duration is easy to read; a fixed number
  of spikes keeps the noise comparable. Recommendation: fixed duration, with
  the minimum-coincidence rule.

## Notes

- Alternating leadership (2026-12-24, scratch script; 40 pairs, 600 s, 5 Hz
  background per train plus 0.8 Hz shared events at a 21 ms delay, 2 ms jitter,
  `dt` = 5 ms; lags in today's sign; last column: SD over 60 s blocks of the
  STTC at +21 ms minus the STTC at -21 ms).

  | Pair | STTC at -21 ms | at 0 | at +21 ms | SD over blocks |
  |---|---|---|---|---|
  | train 1 always leads | 0.130 | 0.000 | 0.000 | 0.022 |
  | leader switches every 60 s | 0.066 | 0.000 | 0.064 | 0.132 |
  | random order per event | 0.064 | 0.000 | 0.067 | 0.022 |

  The last two are indistinguishable over the session and separate by blocks.
  This only works if the blocks are shorter than the time between switches.
- Two-sided peaks also arise from a shared rhythm. Within a block a rhythm
  keeps both peaks; a changing leader shows one. Rhythm and bursting within a
  train also leak into the cross-correlogram, so report the autocorrelograms.
- Low rates limit Phase 3. At 1 Hz per train with 10 % shared spikes, a 60 s
  block holds about 6 shared events.
- Null constraints: `CircularShiftNull(min_shift=None)` falls back to `dt`,
  which is too small here. It must exceed `max_lag + dt`, or a shifted
  surrogate can contain the real peak. For the jitter family the width has to
  exceed the width of the peak, not its lag.
