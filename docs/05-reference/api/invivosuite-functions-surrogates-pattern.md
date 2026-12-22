# `invivosuite.functions.surrogates.pattern`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/surrogates/pattern.py)

Pattern jitter (Harrison & Geman 2009).

Spikes separated by at most ``history`` form a *run* that moves as one rigid
unit; runs are placed uniformly at random subject to two constraints: each
run stays in its bin of ``width``, and the gap between successive runs stays
longer than ``history``. ISIs up to ``history`` are therefore kept exactly
and in order, no new ones appear, and no burst detector is needed. With
``history = 0`` every spike is its own run and the null is the interval
jitter (``IntervalJitterNull``) on a fine lattice.

Runs move in whole steps of ``width / 200`` from their observed position, so
both constraints are inequalities between integers. The observed train
is always one of the admissible configurations, and every admissible
configuration leads to the same set, which makes the Monte-Carlo test exact
given the runs and their bins. Configurations are drawn exactly uniformly by
dynamic programming, as in the paper: a backward pass counts the admissible
continuations of every run position, a forward pass samples run by run.

One departure from the paper is the default (``anchor="onset"``): only the
first spike of a run has to stay in its bin. The published constraint
(``anchor="spike"``) holds every spike in its own bin, which confines a burst
that is long relative to ``width``, or that straddles a bin edge, to a small
part of the bin and costs power at small widths (see
``roadmap/structure-aware-surrogates.md``, Phase 4).

## Classes

### `PatternJitterNull`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/surrogates/pattern.py#L40)

Pattern-jitter null (Harrison & Geman 2009): moves bursts rigidly.

Both trains are redrawn independently. Spikes separated by at most
``history`` keep their exact spacing and move together; the resulting
runs (bursts and single spikes) are placed uniformly within bins of
``width``, never closer to each other than ``history``. This tests for
synchrony of *burst placement* beyond rate co-modulation slower than
``width``: unlike ``AdaptiveDitherNull`` and ``JointISINull`` it is not
blind when the coincidence window exceeds the within-burst ISI, unlike
``IntervalJitterNull`` it does not scatter bursts, and unlike
``CircularShiftNull`` it does not flag shared slow rate changes.

Choosing ``history``: above the within-burst ISIs, and rather too long
than too short. A value that cuts through bursts scatters their pieces
and makes the null reject independent bursty pairs, as interval jitter
does; values several times the within-burst ISI kept the level in
simulations. The limit on the other side is the typical ISI: near it much
of the train is chained into one run and little is left to randomize. A
perfectly regular train is frozen, which ``surrogate_support`` shows.

Rate modulation faster than ``width`` is not kept, so bursts driven by a
shared fast rate are flagged, increasingly so at large widths.

**Attributes:**

- **history** (`float | None`) — Longest ISI that is kept exactly (the paper's R), in the unit of the spike times. Required: it describes the bursts of the unit and has no sensible default; ``None`` raises an error. ``0`` keeps no ISIs.
- **width** (`float | None`) — Bin width (the paper's L); ``None`` falls back to the caller's jitter default (for the STTC ``4 * dt``). Defaults to None.
- **anchor** (`str`) — ``"onset"`` keeps the first spike of each run in its bin, so the number of runs starting in each bin is exact; ``"spike"`` is the published constraint, which keeps every spike in its own bin, so spike counts per bin are exact. Defaults to "onset".

### `PatternPrep`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/surrogates/pattern.py#L84)

Per-train constants of the pattern jitter (built by ``pattern_prep``).

**Attributes:**

- **times** (`np.ndarray`) — Sorted observed spike times.
- **run** (`np.ndarray`) — Run index of each spike.
- **step** (`float`) — Lattice step of the displacements.
- **lo** (`np.ndarray`) — Smallest displacement of each run, in steps.
- **link** (`np.ndarray`) — Run ``k + 1`` must be displaced by at least the displacement of run ``k`` plus ``link[k]`` steps.
- **tail** (`np.ndarray`) — ``tail[k, j]`` is proportional to the number of admissible configurations of runs ``k, k + 1, ...`` with run ``k`` displaced by at least ``lo[k] + j`` steps.
- **log_count** (`float`) — Log of the number of admissible configurations.

## Functions

### `pattern_prep`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/surrogates/pattern.py#L109)

```python
pattern_prep(times: np.ndarray, start: float, stop: float, history: float, width: float, anchor: str, steps: int = _STEPS) -> PatternPrep
```

Split one sorted train into runs and count its configurations.
