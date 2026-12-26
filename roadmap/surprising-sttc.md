# Surprising STTC: partners that stand out for their distance

Status: in flight (Phases 0-1 done)
Depends on: surrogate-guide Phase 2 (null choice), only for Phase 3
Next: Phase 2 (blocked: the best channel of each unit is missing, see its checklist)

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
      Two recordings (A and B, see Notes) were loaded; a first pass without
      distance is in Notes. Still needed:
  - [ ] Best channel of every unit, for both recordings. A few kB are enough:
        `np.save("cluster_channels.npy", manager.get_cluster_channels())`.
        The templates are not needed then, nor is the raw recording.
  - [ ] Confirm that B used the same probe as A; only A has positions.
  - [ ] Curated units for B: its `accepted_units.npy` is all `False`.
  - [ ] Confirm `dt` = 25 ms (taken from the notebook's column name).
  - [ ] Optional: the notebook's surprising pairs for one recording.
  - [ ] Pair distances from `channel_positions.npy`, then the full analysis.
  - [ ] Check the units that stand out for very many others: hub, high rate or
        poor isolation?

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
- Recordings, first pass without distance (2026-12-26, scratch script): flat
  band instead of the LOWESS curve, `dt` = 25 ms, 10 min at 40 kHz.
  Provisional, since distance is ignored and the truly coupled pairs are
  unknown. A: 354 accepted units, median 0.87 Hz. B: all 220 units, uncurated,
  median 1.92 Hz. Pairs flagged above the band, mean of both viewpoints:

  | Rate ratio within the pair | A | B |
  |---|---|---|
  | within 2x | 1.6 % | 1.3 % |
  | 2-4x | 2.2 % | 1.3 % |
  | 4-8x | 3.7 % | 2.9 % |
  | > 8x | 9.6 % | 9.5 % |
  | > 4x, both units >= 1 Hz | 8.4 % | 7.2 % |

  Unlike in the simulation, low spike counts do not explain the effect of
  unequal rates: it remains when both units fire at 1 Hz or more.
  Single units stand out for up to 51 % (A) and 72 % (B) of the others. B has
  pairs with an STTC up to 0.96, which suggests split units or spikes detected
  twice.
