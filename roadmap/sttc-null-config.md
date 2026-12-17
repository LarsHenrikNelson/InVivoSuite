# Surrogate-null API: per-null config objects, lognormal removal

Status: done
Depends on: none
Next: —

## Motivation

`sttc_surrogate_dist`/`sttc_significance`/`surrogate_support` carried the
parameters of every null model in one flat signature (`refractory_1/2`,
`gen_type`, `min_shift`, `jitter_window`), so values irrelevant to the chosen
null were silently ignored (`min_shift` under `method="jitter"`, typos
included) and every docstring had to tag which method each keyword serves.
The lognormal renewal null (a `gen_type` modifier of "poisson") had no
precedent as an STTC surrogate in the literature (the standard toolbox is
rate/refractory-matched Poisson, ISI shuffle, jitter and circular shift), no
users in the package and no roadmap rationale.

## Phases

- [x] **Phase 1 — drop the lognormal null and `gen_type`.** The poisson
      branch keeps only the refractory logic; `_renewal_chunk` degenerates to
      shifted-exponential draws with plain `(loc, scale)` parameters. The
      removed branch is recoverable from git history (shaped in 6944a8d).
      *Acceptance:* `uv run pytest tests/test_sttc_surrogates.py
      tests/test_compute_sttc.py`, `uv run ruff check .`, plus a seeded
      baseline of every surviving null bit-identical to the pre-change API.
- [x] **Phase 2 — per-null config objects.** `method=` and the flat kwargs
      are replaced by `null=` accepting a name string or one of
      `PoissonNull`, `ISIShuffleNull`, `CircularShiftNull`, `JitterNull`
      (NamedTuples whose fields are exactly that null's parameters;
      irrelevant parameters now raise TypeError at construction instead of
      being silently ignored, and unknown name strings raise ValueError).
      Signatures shrink from 17/14/7 to 11/8/6 parameters; the defaults are
      unchanged ("poisson" for the dist, "circular_shift" for the test and
      the support). Seeded surrogate draws are bit-identical to the
      pre-refactor API.
      *Acceptance:* same test run plus the seeded before/after baseline
      (old-style vs new-style calls, same seeds, byte-identical output).

## Notes

- The config classes live in `sttc_methods.py` next to the machinery and are
  re-exported through `spike_functions/__init__.py` (`import *`).
- The internal `_Prep.method` string tags and the `_SurrogateStream`/
  `_row_bytes`/`_support_from_prep` dispatch are unchanged; only
  `_prepare_surrogates` changed shape, which is why the seeded RNG
  consumption pattern (and therefore every seeded null) is untouched.
- Future null models now touch only `NullName`, the `_NULL_MODELS` registry,
  one config class and one `_prepare_surrogates` branch — no shared
  signature grows with them.
- `gen_spike_train` keeps its `gen_type="lognormal"` option; that is
  simulation functionality, unrelated to the surrogate nulls.
