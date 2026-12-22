# `invivosuite.functions.spike_functions.sttc_methods`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/spike_functions/sttc_methods.py)

## Functions

### `run_P`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/spike_functions/sttc_methods.py#L58)

```python
run_P(spk_times_1: np.ndarray, spk_times_2: np.ndarray, dt: Union[int, float]) -> tuple[int, int]
```

### `run_T`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/spike_functions/sttc_methods.py#L86)

```python
run_T(spk_train: np.ndarray, dt: Union[float, int], start: Union[float, int], stop: Union[float, int]) -> float
```

Total time inside ``[start, stop]`` covered by the spikes' tiles.

Each spike tiles ``[t - dt, t + dt]``; the return value is the exact
measure of the union of all tiles clipped to the analysis window, i.e.
the numerator of the T statistic of Cutts & Eglen (2014). Overlapping
tiles are counted once and tiles hanging past the window edges are
clipped, so the result never exceeds ``stop - start`` (the original C
port applied only one edge clamp for single-spike trains and could
return more than the window length). Tiles lying entirely outside the
window contribute nothing, so the result is never negative.
``spk_train`` must be sorted ascending, as every caller in this package
guarantees.

### `sttc`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/spike_functions/sttc_methods.py#L198)

```python
sttc(spk_times_1: np.ndarray, spk_times_2: np.ndarray, dt: float | int, start: float | int, stop: float | int) -> tuple[float, int, int, int, int]
```

Numba-accelerated spike time tiling coefficient (Cutts & Eglen 2014).

About 50x faster than the Elephant implementation, which matters when
thousands of unit pairs are compared. Both spike trains must be sorted
ascending and lie inside ``[start, stop]``; this is checked (O(n)) and a
``ValueError`` is raised otherwise, because either violation silently
corrupts the tile coverage and the coincidence counts.

The index is
``0.5 * (PA - TB) / (1 - PA * TB) + 0.5 * (PB - TA) / (1 - PB * TA)``
where PA is the proportion of spikes in train 1 within ``dt`` of ANY
spike in train 2 (each spike counted at most once, as in the original C
code) and TA the proportion of the window covered by train 1's ``dt``
tiles (exact union, see ``run_T``).

Saturation policy: when a train's tiles cover the whole window (T = 1),
the partner's P is forced to 1 and the affected half of the index is
0/0; that half is dropped and the informative half returned alone. When
both halves saturate, the coefficient is unmeasurable and ``nan`` is
returned - except for identical trains, which return the limiting value
1. Keep ``dt`` small enough that both trains tile well under half of
the window; near saturation the index amplifies sampling noise.

Empty trains: the coefficient is undefined (P has no spikes to average
over), so ``nan`` is returned with zero coincidence counts. ``nan``
therefore always means "unmeasurable", never "uncorrelated".

**Parameters:**

- **spk_times_1** (`np.ndarray`) — Sorted spike times of train 1.
- **spk_times_2** (`np.ndarray`) — Sorted spike times of train 2.
- **dt** (`(int, float)`) — Largest time difference at which two spikes can be considered to co-occur.
- **start** (`(int, float)`) — Start of the time span to assess.
- **stop** (`(int, float)`) — End of the time span to assess, usually the length of the recording.

**Returns:**

- **float** `float` — Spike time tiling coefficient (``nan`` if unmeasurable).
- **int** `int` — Number of spikes in spk_times_1 within dt of spikes in spk_times_2.
- **int** `int` — Number of spikes in spk_times_1 that occur before their matched spike in spk_times_2.
- **int** `int` — Number of spikes in spk_times_2 within dt of spikes in spk_times_1.
- **int** `int` — Number of spikes in spk_times_2 that occur before their matched spike in spk_times_1.

**Raises:**

- `ValueError` — If ``dt`` is not positive, ``stop <= start``, or a train is unsorted, non-finite or outside ``[start, stop]``.

### `surrogate_support`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/spike_functions/sttc_methods.py#L341)

```python
surrogate_support(spk_times_1: np.ndarray, spk_times_2: np.ndarray, dt: float | int, start: float | int, stop: float | int, null: NullModel) -> int | float
```

Number of distinct surrogate realizations the null model can produce.

Monte-Carlo p-values cannot resolve tails finer than the support of the
null: with only ``m`` distinct surrogates, the smallest attainable exact
two-sided p-value is ``2 / (m + 1)`` no matter how many reps are drawn, and
additional draws merely repeat realizations.

The count is of distinct *realizations* (surrogate spike trains); for very
short trains the number of distinct STTC values can be smaller, since
different surrogates can yield the same coefficient.

**Parameters:**

- **spk_times_1** (`np.ndarray`) — Spike times of train 1 within ``[start, stop]``.
- **spk_times_2** (`np.ndarray`) — Spike times of train 2 within ``[start, stop]``.
- **dt** (`float | int`) — Coincidence window of the STTC.
- **start** (`float | int`) — Start of the analysis window.
- **stop** (`float | int`) — End of the analysis window.
- **null** (`NullModel`) — Null model; see ``sttc_surrogate_dist`` and the null config classes. "poisson", "glm" and the jitter family ("jitter", "interval_jitter", "adaptive_dither", "joint_isi", "operational_dither", "operational_joint_isi") draw continuous ensembles (unbounded support); "isi_shuffle" support is the product of the multiset permutation counts of both trains' IEIs; "pattern_jitter" support is the number of admissible run placements (``inf`` once it is too large to matter); "circular_shift" support is the number of admissible integer shifts for integer spike times and unbounded for float spike times.

**Returns:**

- `int | float` — int | float: Exact number of distinct surrogates (a Python int, which
- `int | float` — can be astronomically large for "isi_shuffle"), or ``np.inf`` when the
- `int | float` — null has continuous degrees of freedom.

### `sttc_surrogate_dist`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/spike_functions/sttc_methods.py#L447)

```python
sttc_surrogate_dist(spk_times_1: np.ndarray, spk_times_2: np.ndarray, dt: float | int, start: float | int, stop: float | int, null: NullModel, reps: int = 1000, rng: int | np.random.Generator | None = None) -> np.ndarray
```

Null distribution of the STTC between two spike trains.

All times (spike times, ``dt``, ``start``, ``stop`` and the optional
windows) must be given in one consistent unit - samples, seconds or
milliseconds, anything works as long as it is the same for every argument.
Surrogates are generated in vectorized chunks and evaluated with the numba
STTC in parallel over reps. Both trains must contain spikes and lie
inside ``[start, stop]``. Simulated ("poisson" and "glm") surrogate trains that
come out empty are redrawn (the null is conditioned on at least one spike,
since the STTC of an empty train is undefined). A surrogate pair whose
STTC is unmeasurable (``nan``, both halves saturated) is kept in the
returned array; ``surrogate_p_value`` excludes such values with a
warning.

**Parameters:**

- **spk_times_1** (`np.ndarray`) — Spike times of train 1 within ``[start, stop]``.
- **spk_times_2** (`np.ndarray`) — Spike times of train 2 within ``[start, stop]``.
- **dt** (`float | int`) — Coincidence window of the STTC.
- **start** (`float | int`) — Start of the analysis window.
- **stop** (`float | int`) — End of the analysis window.
- **null** (`NullModel`) — Null model for the surrogates: one of the config classes ``PoissonNull`` (rate-matched renewal), ``ISIShuffleNull``, ``CircularShiftNull``, ``JitterNull``, ``IntervalJitterNull``, ``AdaptiveDitherNull``, ``JointISINull``, ``OperationalDitherNull``, ``OperationalJointISINull``, ``PatternJitterNull`` or ``GLMNull``, or the name string of one of them. The class docstrings describe the models and their parameters; ``JitterNull.window``, ``IntervalJitterNull.width``, ``JointISINull.dither``, ``OperationalDitherNull.dither``, ``OperationalJointISINull.dither`` and ``PatternJitterNull.width`` default to ``4 * dt``. That is a full width for the jitters (``+/- 2 * dt`` for ``JitterNull``, the bin width for ``IntervalJitterNull`` and ``PatternJitterNull``) but a half-width for the dithers (up to ``+/- 4 * dt``). Required: the null is the hypothesis being tested. ``PatternJitterNull`` and ``GLMNull`` need an explicit ``history``, so their name strings alone are rejected.
- **reps** (`int`, default: `1000`) — Number of surrogate pairs. Defaults to 1000.
- **rng** (`int | np.random.Generator | None`, default: `None`) — Seed or generator for the surrogates. Defaults to None.

**Returns:**

- `np.ndarray` — np.ndarray: ``reps`` surrogate STTC values.

### `sttc_significance`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/spike_functions/sttc_methods.py#L526)

```python
sttc_significance(spk_times_1: np.ndarray, spk_times_2: np.ndarray, dt: float | int, start: float | int, stop: float | int, null: NullModel, alpha: float = 0.05, risk_eps: float = 0.05, max_reps: int = 10000, min_reps: int = 100, rng: int | np.random.Generator | None = None, chunk_reps: int = 128) -> SttcSignificanceResult
```

Sequential significance decision for an STTC pair with early stopping.

Draws surrogates one chunk at a time and stops as soon as the confidence
sequence method (CSM; Ding, Gandy & Hahn 2020, in the sequential
Monte-Carlo testing lineage of Besag & Clifford 1991) can certify the
two-sided decision at ``alpha``: "reject" once the exceedance probability
of the more extreme tail is certified below ``alpha / 2``, "fail_to_reject"
once both tails are certified above ``alpha / 2``, and "inconclusive" if
neither happens within ``max_reps`` draws (borderline pairs can run to the
cap; the expected stopping time diverges as the true p-value approaches
``alpha``, which is why a cap is mandatory). Clear pairs typically need
tens to a few hundred draws instead of thousands.

This is a *decision* function: ``alpha`` is part of the contract and the
error guarantee applies to the returned ``decision`` only. When a reusable
null distribution is needed (post-hoc thresholds, z-scores, FDR over a
pair matrix), use ``sttc_surrogate_dist`` + ``surrogate_p_value`` instead.

Guarantee: the probability that ``decision`` differs from the decision
based on the true (exhaustive) p-value is uniformly below ``risk_eps``
(resampling risk; Theorem 1 of Ding, Gandy & Hahn 2020, split evenly
between the two tails and the two decision directions via the union
bound). Under a true null the unconditional false-"reject" rate is
approximately ``alpha``.

**Parameters:**

- **spk_times_1** (`np.ndarray`) — Spike times of train 1 within ``[start, stop]``.
- **spk_times_2** (`np.ndarray`) — Spike times of train 2 within ``[start, stop]``.
- **dt** (`float | int`) — Coincidence window of the STTC, in the same unit as the spike times.
- **start** (`float | int`) — Start of the analysis window.
- **stop** (`float | int`) — End of the analysis window.
- **null** (`NullModel`) — Null model for the surrogates; see ``sttc_surrogate_dist`` and the null config classes. Required, because it defines what a "reject" means: "circular_shift" tests for any relation between the trains, including shared slow rate modulation, while "interval_jitter" tests for synchrony beyond rate changes slower than its width.
- **alpha** (`float`, default: `0.05`) — Significance threshold of the two-sided test. Pre-registered: changing it requires re-running. Defaults to 0.05.
- **risk_eps** (`float`, default: `0.05`) — Uniform bound on the resampling risk (probability of a decision differing from the exhaustive one). Defaults to 0.05.
- **max_reps** (`int`, default: `10000`) — Truncation point; "inconclusive" beyond it. Defaults to 10000.
- **min_reps** (`int`, default: `100`) — Draws accumulated before any decision is checked (purely practical; the guarantee holds for any value). Defaults to 100.
- **rng** (`int | np.random.Generator | None`, default: `None`) — Seed or generator for the surrogates. Defaults to None.
- **chunk_reps** (`int`, default: `128`) — Surrogates drawn per vectorized chunk; larger values amortize overhead but delay stopping. Defaults to 128.

**Returns:**

- **SttcSignificanceResult** `SttcSignificanceResult` — Named tuple with the add-one p-value of the
- `SttcSignificanceResult` — drawn surrogates, a confidence interval for the smaller-tail
- `SttcSignificanceResult` — exceedance probability, the certified decision, the number of draws,
- `SttcSignificanceResult` — the tail that drove a "reject" decision and the surrogates themselves.

**Warns:**

- `UserWarning` — If ``max_reps`` exceeds the number of distinct
