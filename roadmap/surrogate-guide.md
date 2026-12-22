# Surrogate guide: choosing a null, and how nulls interact with the STTC

Status: in flight (Phase 0 done)
Depends on: structure-aware-surrogates (Phases 0-3b, done), docs-site
Next: Phase 1 (chapter "What does a surrogate keep?")

## Motivation

Eleven nulls ship behind one `null=` argument. Each class docstring describes
its own null, but nothing compares them, says which scientific question each
one answers, or explains what happens when the STTC's `dt` changes. This is
easy to get wrong without noticing: `null="jitter"` and
`null="circular_shift"` test different hypotheses, and some nulls cannot
detect anything at a large `dt`.

End state: two executed docs chapters under `docs/02-principles/`.

1. `04-surrogates.md`, *What does a surrogate keep?* Independent of any
   statistic: what each method models, preserves and destroys.
2. `05-surrogates-sttc.md`, *Surrogates and the STTC.* How `dt`, dither
   width and burst ISI interact, and which null answers which question.

They replace the "Surrogates/STTC" item of `docs-site.md` Phase 4.

## Content to cover

### What each null models

A rejection means "more synchrony than the preserved structure explains",
so the "keeps" column is the hypothesis being tested.

| Null | Level modeled | Keeps | Destroys |
|---|---|---|---|
| `poisson` | mean rate | expected count, minimum ISI | ISI shape, bursts, all rate modulation |
| `isi_shuffle` | ISI distribution | count, ISI marginal | ISI order, burst grouping, rate modulation |
| `circular_shift` | each train as a whole | all structure within each train (except at the wrap point) | all alignment between trains, including shared rate modulation |
| `jitter` | slow rate | count, rate slower than `window` | ISIs, bursts and rate faster than `window` |
| `interval_jitter` | binned rate | exact count per bin of `width` | everything within a bin |
| `adaptive_dither` | local ISI scale | count, order, bursts, local rate | timing finer than half the shorter adjacent ISI |
| `joint_isi` | serial ISI structure | as above, plus the joint ISI density (approximately) | timing finer than the local ISI, within `dither` |
| `operational_dither` | supplied rate profile, fast or slow | count, rate profile | timing beyond that profile, within `dither` |
| `operational_joint_isi` | supplied rate profile and ISI regularity | count, order, rate profile, operational-time ISI structure | timing finer than the local ISI, within `dither` |
| `glm` | fitted intensity: recent spikes and covariates | mean rate, refractoriness, ISIs and bursts (as fitted), covariate dependence | everything the model does not describe, including shared drift without a covariate; spike count varies |
| `pattern_jitter` | bursts as units, on a binned rate | ISIs up to `history` exactly, bursts, run onsets per bin of `width` | placement of bursts and single spikes within a bin, longer ISIs |

Without `rate_1` / `rate_2` the two operational nulls estimate the rate from
the tested train and answer a narrower question; the chapter must keep the
two modes apart.

### Which question needs which null

| Question | Null | Caveat |
|---|---|---|
| Are the trains related at all, for any reason? | `circular_shift` | shared slow drift or state changes also reject |
| Is there synchrony beyond the mean rates? | `poisson` | baseline only; bursts and drift also reject |
| Is there synchrony beyond slow rate co-modulation? | `interval_jitter`, `jitter` | the width sets what counts as "slow"; bursts are scattered |
| Is there synchrony beyond co-occurring bursts? | `adaptive_dither`, `joint_isi` | needs `dt` below the within-burst ISI |
| Is there synchrony beyond a known shared drive (stimulus, population)? | `operational_dither` with a supplied rate | the rate must come from outside the tested pair (`PopulationRate`) |
| The same, also keeping ISI structure? | `operational_joint_isi` with a supplied rate | loses power at large `dt` |
| Do bursts co-occur, whatever their internal timing? | `pattern_jitter` | needs `history` above the within-burst ISI; shared rate faster than `width` also rejects |
| Is there synchrony beyond history and covariates? | `glm` with covariates | check the fit; covariates must enter in the right shape; without covariates shared drift also rejects |

Comparing nulls helps locate an effect: rejected by `circular_shift` but not
by `interval_jitter` points to co-modulation slower than `width`. The nulls
are not strictly nested, so this is evidence, not a formal decomposition.

### How `dt` interacts with the nulls

- **`dt` sets two things at once.** It is the coincidence window, and through
  the `4 * dt` default also the dither scale. Changing `dt` alone therefore
  changes the hypothesis: what the null treats as "slow" moves with it. A
  sweep over `dt` should state whether the width was fixed or scaled.
- **The same `4 * dt` is not the same reach.** It is a full width for
  `jitter` (+/- `2 * dt`) and `interval_jitter` (bin width), but a half-width
  for `joint_isi` and the operational nulls (up to +/- `4 * dt`).
- **Surrogates keep some of the synchrony.** With both trains moved uniformly
  within +/- `h`, an exact coincidence stays within `dt` with probability
  `1 - (1 - dt / (2h))^2` for `dt < 2h`: 44 % at the `jitter` and
  `interval_jitter` defaults, 23 % at `h = 4 * dt`, and about 10 % at
  `h = 10 * dt`. Wider windows gain power but absorb less rate modulation.
- **ISI-bounded nulls stop working when `dt` exceeds the local ISI.** Moves
  are capped at half the shorter adjacent ISI, so two matching spikes
  separate by about that ISI at most. Beyond it coincidences are kept: the null
  is blind, and a non-significant result says nothing about synchrony.
- **Tile coverage grows with `dt` and rate.** The STTC becomes noisy near
  saturation. On sparse trains the null spread is almost only coverage, so
  tiny systematic changes in burst width are flagged (structure-aware
  Phase 2b).
- **A supplied population rate must resolve the shared drive.** With both
  tested trains left out, its smoothing need not exceed `dt`; too wide a
  kernel makes the null flag the drive (structure-aware Phase 3c).

## Phases

- [x] **Phase 0 — docstring corrections and required null.** `null` is now a
      required argument of `sttc_surrogate_dist`, `sttc_significance` and
      `surrogate_support` (maintainer decision 2026-12-22; the defaults had
      been `poisson`, `circular_shift` and `circular_shift`). The docstrings
      no longer claim that the circular shift preserves rate co-modulation or
      is the most conservative null, and state the full-width / half-width
      difference behind the `4 * dt` default. The PPC functions keep their
      `circular_shift` default, the only null they accept; their docstrings no
      longer claim to preserve co-modulation with the LFP envelope (Notes).
      *Acceptance* (`tests/test_sttc_surrogates.py`): `test_null_is_required`;
      `test_shared_slow_rate_flagged_by_shift_not_by_interval_jitter` pins
      >= 16/20 rejections for `circular_shift` and <= 4/20 for
      `interval_jitter`; `gen_reference.py --check` passes.
- [ ] **Phase 1 — chapter "What does a surrogate keep?".** The table of
      levels, plus one example train (slow drift, bursts, isolated spikes)
      drawn under every null: raster, ISI histogram, lag-1 ISI correlation,
      smoothed rate and displacement distribution. Covers supplied versus
      self-estimated rates.
      *Acceptance:* the page executes green in under 60 s and is in
      `myst.yml`; every "keeps" entry is backed by a figure, a printed number
      or a named test.
- [ ] **Phase 2 — `dt` sweep.** A seeded script, `tools/surrogate_dt_sweep.py`,
      crosses all nulls with `dt` = 5, 25, 75 and 125 ms, fixed and scaled
      widths, rates of 1, 5 and 15 Hz, and these scenarios: homogeneous,
      separate slow modulation, shared slow modulation, shared fast
      modulation, independent bursts, co-timed bursts, planted synchrony.
      Reports rejection rate with a binomial interval, mean z, and the
      fraction of planted coincidences the surrogates keep. The small summary
      table is committed so the docs build does not rerun the sweep.
      *Acceptance:* at least 200 pairs per cell for level; reproducible from
      its seed; the operational nulls run in both rate modes.
- [ ] **Phase 3 — chapter "Surrogates and the STTC".** The question table, the
      `dt` rules above with the Phase 2 results as a null x scenario heatmap
      per `dt`, one worked pair whose conclusion changes with the null, how to
      recognize a blind null, and a reporting checklist (null, `dt`, width,
      rate source, `reps`).
      *Acceptance:* executes green in under 60 s; every recommendation cites
      a sweep cell; the class docstrings and `sttc_significance` link to it.

## Notes

- Pilot (2026-12-22, scratch scripts; 20 pairs x 200 surrogates, 300 s,
  default widths, no supplied rates). Rejections out of 20 at `dt` = 5 / 25 /
  125 ms. With 20 pairs these show large effects only; Phase 2 replaces them.
  Only the planted column contains synchrony added spike by spike.

  | Null | shared slow | shared fast | independent bursts | co-timed bursts | planted |
  |---|---|---|---|---|---|
  | `poisson` | 20 / 20 / 20 | 20 / 20 / 20 | 6 / 3 / 2 | 20 / 20 / 20 | 20 / 20 / 17 |
  | `isi_shuffle` | 20 / 20 / 20 | 20 / 20 / 20 | 0 / 0 / 0 | 20 / 20 / 20 | 20 / 20 / 16 |
  | `circular_shift` | 14 / 20 / 20 | 20 / 20 / 20 | 1 / 0 / 1 | 20 / 20 / 20 | 20 / 20 / 17 |
  | `jitter` | 0 / 0 / 0 | 0 / 15 / 20 | 0 / 5 / 6 | 0 / 20 / 20 | 20 / 20 / 12 |
  | `interval_jitter` | 2 / 1 / 1 | 1 / 20 / 20 | 2 / 10 / 12 | 1 / 20 / 20 | 20 / 20 / 14 |
  | `adaptive_dither` | 0 / 0 / 0 | 1 / 6 / 1 | 0 / 0 / 0 | 0 / 0 / 0 | 20 / 20 / 1 |
  | `joint_isi` | 0 / 0 / 1 | 1 / 3 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 20 / 20 / 0 |
  | `operational_dither` | 0 / 1 / 1 | 0 / 10 / 20 | 0 / 1 / 7 | 0 / 16 / 20 | 20 / 20 / 14 |
  | `operational_joint_isi` | 0 / 0 / 1 | 1 / 5 / 0 | 0 / 0 / 0 | 0 / 1 / 0 | 20 / 20 / 0 |

  Scenarios: slow = shared log-normal rate, 2 s smoothing, about 5 Hz; fast =
  shared 50 ms SD rate bumps, 1/s; bursts = 5 spikes 4 ms apart, 1/s, co-timed
  within +/- 20 ms; planted = 5 Hz Poisson with 10 % of spikes shared within
  +/- 1 ms.
- Most important pilot results: (1) `circular_shift` flags shared slow
  modulation; it was the `sttc_significance` default until Phase 0. (2) The zeros
  of the ISI-bounded nulls at large `dt` are blindness, not calibration: they
  also miss planted synchrony at 125 ms, and for some co-timed burst pairs
  their null had no spread at all. (3) `interval_jitter` and `jitter` reject
  *independent* bursty pairs at `dt` = 25 and 125 ms, because scattering
  bursts changes the null spread; the reason needs confirming in Phase 2.
- Test-data traps: a sinusoidal shared rate is periodic, so circular shifts
  partly re-align it (3 / 4 / 5 rejections instead of 14 / 20 / 20); use
  aperiodic modulation. A perfectly regular train freezes the joint-ISI nulls.
- PPC and envelope co-modulation (2026-12-22, scratch script; 200 sims per
  cell, 200 s, 5 Hz, 300 surrogates, rate proportional to envelope^k,
  independent of phase). Rejections at alpha = 0.05 for k = 0 / 2 / 6:
  4-8 Hz 15 / 7 / 4, 30-50 Hz 15 / 11 / 15 (expected 10). The shift breaks
  the co-modulation, but this does not add false positives; in the slow
  band the test becomes conservative.
- PPC accepts only the circular shift and is out of scope here; the first
  chapter should say so and link to the planned PPC chapter.
- `pattern_jitter` landed after the pilot (structure-aware Phase 4) and is not
  in the pilot table; its simulations are in that phase's Notes. The Phase 2
  sweep should include it.
- Population-rate recommendations: structure-aware Phase 3c has landed
  (`PopulationRate`); its docstring and Notes hold the null per `dt` and
  the simulations the second chapter should cite.
