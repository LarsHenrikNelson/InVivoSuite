# Surprising STTC: partners that stand out for their distance

Status: in flight (Phases 0-1 done)
Depends on: surrogate-guide Phase 2 (null choice), only for Phase 3
Next: Phase 2 (check on recordings; needs the maintainer's data)

## Motivation

The surrogates ask whether a pair is more synchronous than chance. This
analysis asks whether a partner is unusual among all partners of one unit,
given its distance. Typical data show a tight band that changes non-linearly
with distance and a cloud of points above it. The cloud is of interest.

Comparing a unit only with its own partners removes that unit's overall level
of synchrony. Repeating it for every unit gives a directed graph in which the
direction means hubness (for whom does a unit stand out), not lead or lag.

## Phases

- [x] **Phase 0 - module.** `spike_functions/surprising_sttc.py`, ported from
      a notebook without pandas: `surprising_sttc` (one unit), `score_pairs`,
      `create_surprise_graph`, and network, node, edge and community metrics.
      *Acceptance:* `tests/test_surprising_sttc.py`.
- [x] **Phase 1 - firing rates, simulated.** Are pairs with larger, smaller or
      similar rates more often surprising? Yes: see Notes.
      *Acceptance:* table in Notes.
- [ ] **Phase 2 - recordings.** Repeat the Phase 1 table on real units, check
      the band and cloud by eye, and compare with the notebook results.
      *Acceptance:* flagged fraction by rate ratio and by slower rate for at
      least one recording, recorded in Notes; `mad_threshold` confirmed.
- [ ] **Phase 3 - normalized values.** Run the same analysis on STTC
      standardized by a surrogate null and compare with the raw values. It is
      open whether this adds anything, since the comparison within a unit
      already normalizes for that unit. It does not normalize for the rates
      of the partners, which is what the comparison should focus on. Starts
      after surrogate-guide Phase 2 has settled the null.
      *Acceptance:* the Phase 1 table for raw and normalized values.

## Notes

- Estimator (simulated band with SD 0.006 and a cloud at least 0.03 above it,
  100 partners, 120-150 runs). False flags in the band / cloud found:

  | Cloud | notebook | overall-median MAD | with refits (used) |
  |---|---|---|---|
  | none | 2.9 % / - | 0.2 % / - | 0.3 % / - |
  | 10 % | 2.0 % / 100 % | 0.1 % / 98 % | 0.3 % / 99 % |
  | 30 % | 0.2 % / 95 % | 0 % / 77 % | 0.5 % / 98 % |
  | 50 % | 0 % / 53 % | 0 % / 17 % | 0.3 % / 51 % |

  The notebook took the MAD of the lower half around its own median, which is
  0.59 SD, so its threshold of 3.5 was about 2.1 SD.
- Starting the refits with a stricter threshold finds more at a 50 % cloud
  (83-97 %) but raises false flags without a cloud, up to 3 % at 50 partners.
- Firing rates (10 populations of 80 units, 600 s, Poisson, lognormal rates
  around 3 Hz, `dt` = 5 ms, no distance dependence). Coupled pairs share 5 %
  of the slower unit's spikes. The ratio is partner rate / own rate.

  | Pairs | uncoupled, flagged above | flagged below | coupled, found | mean STTC, coupled |
  |---|---|---|---|---|
  | partner > 4x slower | 2.4 % | 1.4 % | 94 % | 0.026 |
  | 2-4x slower | 0.6 % | 0.1 % | 98 % | 0.032 |
  | within 2x | 0.3 % | 0.1 % | 100 % | 0.041 |
  | 2-4x faster | 0.6 % | 0.2 % | 99 % | 0.032 |
  | > 4x faster | 2.0 % | 1.0 % | 87 % | 0.026 |
  | slower unit < 0.5 Hz | 4.0 % | 1.9 % | 78 % | 0.028 |
  | slower unit >= 4 Hz | 0.3 % | 0.1 % | 99 % | 0.038 |

  Most of this is spike count: with the slower unit at 2 Hz or more, a ratio
  beyond 4x is flagged 0.5-1.0 % of the time. The STTC of a coupled pair is
  lower at unequal rates because the shared spikes are a smaller fraction of
  the faster train.
