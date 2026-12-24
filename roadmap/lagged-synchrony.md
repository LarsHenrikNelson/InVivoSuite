# Lagged synchrony: cross-correlation between spike trains

Status: in flight (Phase 0 done)
Depends on: surrogate-module (done); Phase 3 also on trial-synchrony Phases 0-1 (`Epochs`, epoch-wise STTC)
Next: Phase 1 (raw cross-correlogram)

## Motivation

The STTC and its significance test only look at zero lag. Two neurons can be
coupled with a delay (for example 21 ms) and look unrelated at a narrow `dt`,
or look synchronous at a wide `dt` without showing that there is a delay.

What exists: `sttc_crosscorr` in `spike_functions/sttc_lags.py`
computes the STTC over lags for two trains, but has no manager method and no
significance test. `isttc` uses the same kernel on one train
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
- **Reuse the null machinery for coupling.** `SurrogateStream` draws trains
  and the lag scan is one more consumer, so Phase 2 needs no new null.
- **A changing leader needs a different null.** Every existing null removes the
  coupling. Phase 3 asks whether a coupling that is present stays the same, so
  its null must keep the coupling and scramble only when each lead occurs.
- **Direction is a separate question from coupling.** First test whether there
  is a peak, then whether it is one-sided, then whether the side changes.

## Phases

- [x] **Phase 0 — `sttc_crosscorr` as a documented function.** The lag sign
      is flipped (maintainer decision 2026-12-24): a positive lag means train 2
      follows train 1. Docstring written, function moved to
      `spike_functions/sttc_lags.py` with the old import path kept, changelog
      entry added. The kernel behind `isttc` is unchanged.
      *Acceptance* (`tests/test_sttc_crosscorr.py`, 6 tests): delays of -21, 0
      and 21 ms peak at that lag; swapping the trains mirrors the curve; lag 0
      equals `sttc`; `gen_reference.py --check` passes.
- [ ] **Phase 1 — raw cross-correlogram.** A numba kernel for spike-time
      differences within `+/- max_lag`, as counts and as rate of train 2
      around spikes of train 1. It shows the shape the STTC curve smooths.
      *Acceptance:* equals a brute-force pairwise histogram; a train against
      itself equals `autocorrelogram` apart from documented differences.
- [ ] **Phase 2 — significance over a lag range.** A function returning the
      curve, a simultaneous null band, the best lag and one p-value per pair.
      Per-lag null mean and SD come from a separate first set of surrogates,
      so the maximum is a fixed scalar statistic and `sequential_mc_test` can
      be reused (upper tail only; it is two-sided today). `null` is required,
      as in `sttc_significance`; see "Which null for a lag scan" in Notes. The
      circular shift defaults to a `min_shift` above `max_lag + dt` and raises
      below it.
      *Acceptance:* at most 5 % false positives, within binomial error, over
      the whole scan on independent Poisson, bursty and slowly co-modulated
      pairs (each with a suitable null); an uncorrected per-lag test is shown
      to exceed it; the null x scenario table in Notes is repeated with at
      least 200 pairs per cell and every null outside its level is documented
      in the docstring; planted delays of 0, 5 and 21 ms are recovered within `dt`.
- [ ] **Phase 3 — does the leader change?** The lag curve per block of the
      session, giving a lag x time map. Per block, a signed asymmetry: coupling
      at positive minus negative lags. Test whether it varies more across
      blocks than one constant relation would produce. Candidate null: keep
      the coincidences and permute their leads and lags over the session,
      moving coincidences from one burst together.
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

- **Default lag range and step for Phase 2.** Every extra lag costs power, so
  the range is part of the hypothesis. Recommendation: `max_lag` required, step
  equal to `dt`.
- **Block length in Phase 3.** Fixed duration is easy to read; a fixed number
  of spikes keeps the noise comparable. Recommendation: fixed duration, with
  the minimum-coincidence rule.

## Notes

- Alternating leadership (2026-12-24, scratch script; 40 pairs, 600 s, 5 Hz
  background per train plus 0.8 Hz shared events at a 21 ms delay, 2 ms jitter,
  `dt` = 5 ms; positive lag = train 2 follows; last column: SD over 60 s blocks of the
  difference between the two sides).

  | Pair | STTC at +21 ms | at 0 | at -21 ms | SD over blocks |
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
- Which null for a lag scan (2026-12-24, scratch script; 60 pairs per cell,
  150 s, mean rates about 5-10 Hz, `dt` = 5 ms, 21 lags from -100 to 100 ms,
  default widths, no supplied rates; 100 surrogates to standardize and 199 to
  test). Pairs rejected out of 60 by the maximum over lags; 3 expected without
  coupling, 0-7 compatible with 5 %. In brackets: rejections if any single lag
  counts, without correction.

  | Null | Poisson | shared slow rate | independent bursts | independent rhythms | 21 ms delay |
  |---|---|---|---|---|---|
  | `circular_shift` | 4 (42) | 60 (60) | 2 (21) | 4 (36) | 60 |
  | `jitter` | 0 (28) | 0 (20) | 2 (22) | 0 (30) | 60 |
  | `interval_jitter` | 6 (41) | 1 (40) | **12** (49) | 6 (52) | 60 |
  | `joint_isi` | 0 (37) | 4 (34) | 0 (4) | 1 (36) | 60 |
  | `operational_dither` | 0 (11) | 0 (11) | 0 (7) | 0 (27) | 49 |
  | `pattern_jitter` | 5 (38) | 3 (37) | 3 (32) | 7 (49) | 60 |

  Bursts: 5 spikes 4 ms apart, 1/s. Rhythms: 42 ms period with 4 ms jitter per
  cycle and 40 % of cycles used. `pattern_jitter` with `history` = 8 ms.
  With 60 pairs only large effects count: (1) the uncorrected scan is
  unusable; (2) `circular_shift` flags every pair with a shared slow rate, at
  arbitrary lags; (3) `interval_jitter` is too liberal for bursty pairs, as it
  already was at lag 0 (`surrogate-guide.md` pilot). Starting choice: `jitter`,
  `joint_isi` or `pattern_jitter`; the 21 ms delay here is an easy case and
  says little about their relative power.
- A single lag chosen in advance needs no scan: shift one train by that lag,
  trim both to the shared window and use `sttc_significance`. A lag chosen from
  the same data does not qualify.
- `CircularShiftNull(min_shift=None)` falls back to `dt`, which is too small
  here: a surrogate shifted by less than `max_lag + dt` can contain the real
  peak. For the jitter family the width has to exceed the width of the peak,
  not its lag. The dithers without a supplied rate keep part of the observed
  timing and are conservative (`operational_dither` above).
