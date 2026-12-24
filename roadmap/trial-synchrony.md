# Trial- and epoch-based synchrony

Status: unscheduled
Depends on: structure-aware-surrogates (Phases 0-4, done)
Next: Phase 0 (`Epochs` container), after the open decisions are settled

## Motivation

Every synchrony function takes one continuous `[start, stop]`. Trial data are
many short windows with a common alignment, possibly several conditions, and
gaps that should not count. Baseline recordings have the same need: active and
quiet periods, or blocks of a long session.

`OperationalDitherNull` covers one part. With a PSTH as `rate_1` / `rate_2` it
tests for synchrony beyond the average stimulus response. It does not cover:

| Gap | Consequence |
|---|---|
| The STTC has no notion of trials | gaps count as recording time; joining trials end to end pairs spikes across the seam |
| One PSTH for all trials | a response that is stronger or earlier on some trials, in both neurons, still looks like synchrony |
| The PSTH contains the tested trial | with few trials the spikes shape their own expected rate |
| Dither acts on the whole window | spikes can move across trial edges |
| No trial shuffle | the classic trial-based control is missing |
| No time axis within the trial, no conditions | cannot ask when synchrony occurs or whether it differs between conditions |

End state: one epoch abstraction shared by trials, behavioral states and
session blocks, with synchrony statistics and nulls that respect it.

## Architecture

Four layers, each usable without the one above. The first three are pure
functions without a manager.

1. **`Epochs`: which time counts.** Sorted, non-overlapping `(start, stop)`
   windows plus optional alignment times (stimulus onset) and condition
   labels. It cuts trains into epochs. A continuous recording is one epoch.
2. **Statistic: per-epoch parts, combined at the end.** Each epoch yields
   spike counts, coincidence counts and tile coverage. The STTC is computed
   once from the combined parts, not averaged over trials: a trial with few
   spikes gives a noisy or undefined STTC.
3. **Null: what is moved, and within which limits.** Two families:
   - *Across epochs:* pair train 1 of trial i with train 2 of trial j. Keeps
     everything within a trial and breaks the pairing.
   - *Within epochs:* the existing dithers, confined to the epoch. Keeps the
     trial's own rate and breaks fine timing.
4. **Comparison:** synchrony by time in the trial and by condition.

`Epochs` belongs in its own module, not in `surrogates/` or the STTC module,
because lagged synchrony (session blocks) and PPC can use it too.

### What each trial null tests

| Null | Keeps | A rejection means |
|---|---|---|
| trial shuffle | each neuron's average response and within-trial structure | related on the same trial, including shared gain or latency changes |
| `operational_dither` with a PSTH | average response | the same, at the dither timescale |
| `operational_dither` with a per-trial rate | response of that trial | fine timing beyond the shared response |
| within-epoch interval jitter | spike count per bin and trial | timing finer than the bin |

Rejected by the trial shuffle but not by within-epoch jitter points to shared
trial-to-trial variability. Rejected by both points to fine timing.

## Phases

- [ ] **Phase 0 — `Epochs`.** Container, validation, and constructors from
      event times with a window before and after, from fixed-length blocks,
      and from a boolean state trace. Half-open windows, so a spike on a
      shared edge counts once.
      *Acceptance:* every spike in at most one epoch; overlapping windows
      raise; integer sample times stay exact; one epoch over the whole
      recording returns the train unchanged (including a spike at `stop`).
- [ ] **Phase 1 — epoch-wise STTC.** `sttc_epochs` with the parts per epoch
      and the combined value. Two ways to compute the expected overlap T:
      `pooled` (total covered time over total time) and `matched` (coverage
      per epoch, weighted by the partner's spikes there). `matched` removes
      shared rate changes between epochs (Notes).
      *Acceptance:* one epoch equals `sttc`; no coincidences across edges;
      `matched` averages 0 for independent pairs with shared gain, where
      `pooled` does not; planted synchrony stays detectable; empty epochs are
      handled and counted.
- [ ] **Phase 2 — trial shuffle and PSTH rates.** The shuffle as a new null,
      within condition, for equally long aligned epochs. A leave-one-trial-out
      PSTH helper that produces the rate profiles, plus a per-trial version
      scaled by a trial gain.
      *Acceptance:* false positives at the nominal level for independent
      pairs with a shared PSTH; shared trial gain is rejected by the shuffle
      and not by the per-trial rate; leaving the trial out is compared with
      keeping it at 10, 30 and 100 trials; few trials trigger the
      limited-support warning.
- [ ] **Phase 3 — existing nulls within epochs.** Confine moves to the epoch.
      Start with `interval_jitter`, `adaptive_dither` (both already draw
      between per-spike bounds) and `operational_dither`. Nulls without an
      epoch version raise.
      *Acceptance:* no surrogate spike leaves its epoch; counts per epoch
      kept; one epoch reproduces the current seeded draws exactly
      (`sttc_surrogate_baselines.npz` untouched).
- [ ] **Phase 4 — synchrony over the course of a trial.** The Phase 1 parts
      in a sliding window relative to onset, combined over trials, with a
      correction over time points.
      *Acceptance:* a planted 100 ms period of synchrony is located; a shared
      rate transient without added synchrony is not flagged.
- [ ] **Phase 5 — comparing conditions.** Difference in synchrony between
      conditions, tested by permuting labels across trials, with the
      firing-rate difference reported next to it.
      *Acceptance:* level holds with unequal trial numbers; the effect of a
      pure rate difference is measured and documented.
- [ ] **Phase 6 — manager and storage.** Events from `ai` channels by
      threshold crossing, and PL2 event channels at conversion (`pl2_events`
      exists in `acq/pypl2` but is not used). Epochs persisted through the
      store contract; format code stays in `acq/store/`.
      *Acceptance:* round trip on every state backend; contract test extended;
      epoch times follow the convention of being relative to the analysis
      window.

## Open decisions (maintainer)

- **Default T in Phase 1.** `matched` answers "synchrony given the epoch's
  activity", `pooled` matches the current STTC. Recommendation: make it a
  required argument, as was done for `null`.
- **First use case.** Trials need Phases 0-2 first. Baseline states and
  session blocks need only 0, 1 and 3. Recommendation: build 0 and 1, then
  choose.
- **Variable-length trials.** The trial shuffle needs equal lengths.
  Recommendation: raise at first and let the user cut to a common window.

## Notes

- Pooled against matched T (2026-12-24, scratch script; mean STTC of 100
  pairs, 600 s, 5 s epochs). "On/off": both neurons active in a random 20 %
  of epochs. "Gain": shared log-normal rate per epoch. Planted: extra spikes
  shared within +/- 4 ms at 10 % of the base rate. "Shifted": epoch edges
  moved by half an epoch, so they miss the true changes.

  | Pair | `dt` (ms) | pooled | matched | matched, shifted |
  |---|---|---|---|---|
  | on/off, independent | 5 | 0.113 | 0.001 | 0.059 |
  | on/off, independent | 50 | 0.702 | 0.001 | 0.484 |
  | gain, independent | 5 | 0.032 | 0.000 | 0.016 |
  | gain, independent | 50 | 0.194 | 0.001 | 0.102 |
  | on/off, planted | 5 | 0.200 | 0.080 | 0.141 |
  | gain, planted | 5 | 0.119 | 0.084 | 0.102 |

  `matched` removes shared rate changes *between* epochs only. Epochs that
  miss the true state edges leave about half the bias or more, so arbitrary
  blocks do not replace known states or a within-epoch null.
- For baseline recordings without an arousal measure, states can come from the
  population rate or the LFP. A state defined with the tested units is
  circular; leave the pair out, as `PopulationRate` does. Conditioning on
  population activity also removes synchrony shared by the whole population,
  which in young animals may be the effect of interest: report both values.
