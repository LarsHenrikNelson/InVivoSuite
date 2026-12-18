# `invivosuite.functions.surrogates`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/surrogates.py)

Statistic-agnostic surrogate machinery for spike-train null models.

Null-model configuration objects (``PoissonNull``, ``ISIShuffleNull``,
``CircularShiftNull``, ``JitterNull``), batched surrogate-train generation,
support counting, add-one Monte-Carlo p-values and the sequential
confidence-sequence (CSM) significance machinery live here, independent of
any statistic. Consumers generate surrogate trains with ``SurrogateStream``
and evaluate their own statistic on the drawn rows: the STTC wraps this in
``spike_functions.sttc_methods``, the PPC circular-shift null in
``spike_lfp_functions.spike_phase``.

The generation code was moved verbatim from ``sttc_methods.py``, so the
random consumption pattern (and therefore every seeded null distribution)
is unchanged; ``tests/test_surrogates.py`` pins this against a fixture
generated with the pre-refactor API.

## Classes

### `PoissonNull`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/surrogates.py#L86)

Rate-matched renewal null with shifted-exponential inter-event intervals.

Both trains are regenerated as independent renewal processes with the
observed rates: inter-event intervals are ``refractory + Exp(scale)``
with ``scale = 1 / rate - refractory``, so the mean IEI is exactly
``1 / rate``. A ``None`` refractory auto-fits the dead time as the
minimum observed IEI of that train (the exact location MLE of the
shifted exponential); an explicit value keeps the mean IEI at
``1 / rate``. Surrogate trains with no spike inside the window are
redrawn, i.e. the null is conditioned on at least one spike.

**Attributes:**

- **refractory_1** (`float | None`) — Dead time of train 1; ``None`` auto-fits the minimum IEI. Must be smaller than ``1 / rate``. Defaults to None.
- **refractory_2** (`float | None`) — Dead time of train 2; ``None`` auto-fits the minimum IEI. Defaults to None.

### `ISIShuffleNull`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/surrogates.py#L110)

IEI-permutation null.

Both trains keep their observed inter-event intervals, permuted
independently and anchored at the observed first spike. Destroys
synchrony but not the IEI distribution; does not preserve rate
co-modulation, which makes this null anti-conservative under slow rate
drift.

### `CircularShiftNull`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/surrogates.py#L121)

Circular time-shift null, the most conservative option.

Train 1 is kept fixed and train 2 is rotated by a random shift in
``[min_shift, (stop - start) - min_shift]``, which preserves spike counts
and inter-event intervals exactly, including rate co-modulation. Integer
spike times receive integer shifts, so about
``span - 2 * min_shift + 1`` distinct surrogates exist on the sample
grid (see ``surrogate_support``); float spike times admit a continuum.

**Attributes:**

- **min_shift** (`float | None`) — Smallest circular shift; ``None`` falls back to the caller's dependence time scale (for the STTC ``dt``). Defaults to None.

### `JitterNull`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/surrogates.py#L140)

Uniform-jitter null.

Both trains are displaced independently by uniform draws within
``window`` with wrap-around on the analysis window. Use a window of at
least a few times the dependence time scale (for the STTC ``dt``).

**Attributes:**

- **window** (`float | None`) — Width of the jitter window; ``None`` falls back to the caller's default (for the STTC ``4 * dt``). Defaults to None.

### `Trains`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/surrogates.py#L190)

Two sorted spike trains on a shared, validated analysis window.

**Attributes:**

- **t1,** (`t2 (np.ndarray`) — Sorted float64 spike times.
- **start,** (`stop (float`) — Analysis window bounds; ``span = stop - start``.
- **was_int** (`bool`) — Whether train 2 arrived with an integer dtype. The circular-shift null then draws integer shifts on the sample grid (see ``support_from_prep``).

### `NullPrep`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/surrogates.py#L240)

Validated inputs and per-null constants for surrogate generation.

**Attributes:**

- **method** (`str`) — Null-model tag (``poisson``, ``isi_shuffle``, ``circular_shift`` or ``jitter``).
- **t1,** (`t2 (np.ndarray`) — Sorted float64 spike times.
- **scale** (`float | None`) — The caller's dependence time scale (for the STTC the coincidence window ``dt``); consumers without one pass ``None``. The generation code does not use it.
- **start,** (`stop, span (float`) — Analysis window and its width.
- **was_int** (`bool`) — Whether train 2 arrived with an integer dtype.
- **params** (`tuple`) — Per-null constants consumed by ``SurrogateStream``.

### `SurrogateDraw`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/surrogates.py#L489)

Surrogate spike trains for one chunk of draws.

Which fields are populated depends on the null model: the renewal null
(``poisson``) returns ragged rows as ``mat``/``counts`` pairs (``mat``
holds the full cumsum draw, ``counts`` the spikes inside the window);
``isi_shuffle`` and ``jitter`` return fixed-width matrices with
``counts = None``; the circular-shift null shifts only train 2 and
leaves ``mat1 = None`` (train 1 is kept fixed by definition).

### `SurrogateStream`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/surrogates.py#L506)

```python
SurrogateStream(prep: NullPrep, rng: int | np.random.Generator | None)
```

Draw surrogate spike trains from a prepared null model in chunks.

Generation only: ``draw`` returns train matrices (see ``SurrogateDraw``)
and the caller evaluates its own statistic on them, so the same
generation code serves any statistic. The chunk sizes are chosen by the
caller, so fixed-``reps`` consumers and sequential (early-stopping)
consumers share the exact same per-method generation code and random
consumption pattern.

**Attributes:**

- **prep** (`NullPrep`) — The prepared null the stream draws from.

#### `SurrogateStream.draw`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/surrogates.py#L524)

```python
draw(rows: int) -> SurrogateDraw
```

Draw exactly ``rows`` new surrogate trains.

### `CSMTail`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/surrogates.py#L632)

```python
CSMTail(alpha: float, eps: float, min_reps: int = 1)
```

One tail of a CSM sequential Monte-Carlo test.

Implements the confidence sequence method of Ding, Gandy & Hahn (2020)
for a stream of exceedance indicators ``X_i = 1{surrogate_i is at least
as extreme as the observation}``, which are iid Bernoulli(p) with ``p``
the true tail probability. The stream is consumed until
``tau = inf{n : (n + 1) b(n, alpha, S_n) <= eps}`` with
``b(n, alpha, k) = C(n, k) alpha**k (1 - alpha)**(n - k)`` (Robbins 1970),
after which the tail is decided: "reject" if ``S_tau / tau < alpha`` (the
confidence sequence lies below ``alpha``, so ``p <= alpha``) and
"not_reject" otherwise. By Theorem 1 of Ding, Gandy & Hahn (2020) the
probability that this decision differs from the decision based on the
true tail probability is uniformly below ``eps``.

**Attributes:**

- **state** (`str`) — "running", "reject" or "not_reject".
- **tau_n,** (`tau_s (int`) — Sample count and exceedance count at stopping.

#### `CSMTail.update`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/surrogates.py#L662)

```python
update(indicators: np.ndarray) -> str | None
```

Feed exceedance indicators; return the tail decision or None.

The decision is taken at the first sample where the CSM stopping rule
fires; later samples of the same chunk do not change it.

### `SignificanceResult`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/surrogates.py#L735)

Result of a sequential surrogate significance test.

**Attributes:**

- **p_value** (`float`) — Conventional two-sided add-one Monte-Carlo p-value (Phipson & Smyth 2010) computed from the drawn surrogates.
- **ci_low** (`float`) — Lower end of the confidence interval for the exceedance probability of the smaller tail (the quantity the decision is based on). For a certified decision it is the deciding tail's interval at its stopping time, so it lies entirely below ("reject") or above ("fail_to_reject") ``alpha / 2``; for "inconclusive" it uses all drawn surrogates.
- **ci_high** (`float`) — Upper end of that interval.
- **decision** (`Literal['reject', 'fail_to_reject', 'inconclusive']`) — "reject" = significant at ``alpha``; "fail_to_reject" = both tails certified above ``alpha / 2``; "inconclusive" = truncated at ``max_reps`` without a certified decision.
- **reps** (`int`) — Number of surrogates that were drawn.
- **tail** (`Literal['right', 'left', 'none']`) — Which tail drove a "reject" decision ("right" = surrogates at least as large as the observation, "left" = at most as large; "none" otherwise).
- **surrogates** (`np.ndarray`) — The drawn surrogate statistic values (length ``reps``).

## Functions

### `as_generator`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/surrogates.py#L61)

```python
as_generator(rng: int | np.random.Generator | None) -> np.random.Generator
```

Normalize an ``rng`` argument to a ``numpy.random.Generator``.

**Parameters:**

- **rng** (`int | np.random.Generator | None`) — Seed for a fresh generator, an existing generator (passed through unchanged) or None for an unseeded generator.

**Returns:**

- `np.random.Generator` — np.random.Generator: Generator to draw random values from.

### `multiset_permutations`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/surrogates.py#L77)

```python
multiset_permutations(values: np.ndarray) -> int
```

Number of distinct permutations of a sequence (multinomial count).

### `as_null_model`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/surrogates.py#L171)

```python
as_null_model(null: NullModel) -> PoissonNull | ISIShuffleNull | CircularShiftNull | JitterNull
```

Normalize a ``null`` argument to a null-model config instance.

### `prepare_trains`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/surrogates.py#L209)

```python
prepare_trains(spk_times_1: np.ndarray, spk_times_2: np.ndarray, start: float | int, stop: float | int) -> Trains
```

Sort, convert and validate two spike trains on a common window.

**Parameters:**

- **spk_times_1** (`np.ndarray`) — Spike times of train 1 within ``[start, stop]``.
- **spk_times_2** (`np.ndarray`) — Spike times of train 2 within ``[start, stop]``.
- **start** (`float | int`) — Start of the analysis window.
- **stop** (`float | int`) — End of the analysis window.

**Returns:**

- **Trains** `Trains` — Normalized trains and window constants.

### `null_prep`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/surrogates.py#L266)

```python
null_prep(trains: Trains, null: NullModel, scale: float | None = None, default_min_shift: float | None = None, default_jitter_window: float | None = None) -> NullPrep
```

Resolve a null model on prepared trains into generation constants.

``None`` parameters of the config classes fall back to the
caller-supplied defaults (``default_min_shift`` /
``default_jitter_window``); a consumer whose statistic has no natural
default must pass the values explicitly.

**Parameters:**

- **trains** (`Trains`) — Output of ``prepare_trains``.
- **null** (`NullModel`) — Null-model config or name string.
- **scale** (`float | None`, default: `None`) — Dependence time scale stored on the prep. Defaults to None.
- **default_min_shift** (`float | None`, default: `None`) — Fallback for ``CircularShiftNull(min_shift=None)``. Defaults to None.
- **default_jitter_window** (`float | None`, default: `None`) — Fallback for ``JitterNull(window=None)``. Defaults to None.

**Returns:**

- **NullPrep** `NullPrep` — Constants consumed by ``SurrogateStream``.

### `prepare_null`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/surrogates.py#L382)

```python
prepare_null(spk_times_1: np.ndarray, spk_times_2: np.ndarray, start: float | int, stop: float | int, null: NullModel, **kwargs) -> NullPrep
```

One-shot ``prepare_trains`` + ``null_prep`` (see ``null_prep``).

### `support_from_prep`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/surrogates.py#L560)

```python
support_from_prep(prep: NullPrep) -> int | float
```

Distinct surrogate realizations available under the prepared null.

### `warn_limited_support`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/surrogates.py#L575)

```python
warn_limited_support(support: int | float, method: str, label: str, value: int) -> None
```

Warn that the requested number of draws exceeds the null's support.

### `surrogate_p_value`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/surrogates.py#L590)

```python
surrogate_p_value(observed: float, dist: np.ndarray) -> float
```

Two-sided Monte-Carlo p-value of ``observed`` against a null distribution.

Uses the add-one correction (Phipson & Smyth 2010): each tail is estimated
as ``(1 + count) / (reps + 1)``, so the p-value is never zero and the
smallest attainable value is ``2 / (reps + 1)``.

Non-finite surrogates (an unmeasurable statistic, e.g. a saturated STTC)
belong to neither tail; counting them in ``reps`` would shrink both
tails and make the test anti-conservative. They are dropped with a
warning, so the null is conditioned on the statistic being defined.

**Parameters:**

- **observed** (`float`) — Observed statistic value.
- **dist** (`np.ndarray`) — Null distribution of the statistic from surrogates.

**Returns:**

- **float** `float` — Two-sided p-value in ``(0, 1]``.

**Warns:**

- `UserWarning` — If ``dist`` contains non-finite values.

### `csm_interval`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/surrogates.py#L691)

```python
csm_interval(n: int, s: int, eps: float) -> tuple[float, float]
```

Endpoints of the CSM confidence interval ``{p : (n + 1) b(n, p, s) > eps}``.

Robbins' (1970) confidence sequence for the true exceedance probability
``p`` given ``s`` exceedances in ``n`` draws; each member ``I_n`` of the
sequence covers ``p`` with probability at least ``1 - eps``.

### `sequential_mc_test`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/surrogates.py#L769)

```python
sequential_mc_test(observed: float, draw, alpha: float = 0.05, risk_eps: float = 0.05, max_reps: int = 10000, min_reps: int = 100, chunk_reps: int = 128) -> SignificanceResult
```

Sequential two-sided significance decision for a surrogate test.

Draws surrogate statistic values in chunks via ``draw(rows) -> ndarray``
and stops as soon as the confidence sequence method (CSM; Ding, Gandy &
Hahn 2020, in the sequential Monte-Carlo testing lineage of Besag &
Clifford 1991) can certify the two-sided decision at ``alpha``: "reject"
once the exceedance probability of the more extreme tail is certified
below ``alpha / 2``, "fail_to_reject" once both tails are certified above
``alpha / 2``, and "inconclusive" if neither happens within ``max_reps``
draws (borderline observations can run to the cap; the expected stopping
time diverges as the true p-value approaches ``alpha``, which is why a
cap is mandatory).

This is a *decision* function: ``alpha`` is part of the contract and the
error guarantee applies to the returned ``decision`` only. When a reusable
null distribution is needed (post-hoc thresholds, z-scores, FDR over a
matrix of statistics), draw the null with the consumer's
``*_surrogate_dist`` function and use ``surrogate_p_value`` instead.

Guarantee: the probability that ``decision`` differs from the decision
based on the true (exhaustive) p-value is uniformly below ``risk_eps``
(resampling risk; Theorem 1 of Ding, Gandy & Hahn 2020, split evenly
between the two tails and the two decision directions via the union
bound). Under a true null the unconditional false-"reject" rate is
approximately ``alpha``.

Non-finite surrogate values (an unmeasurable statistic) are kept in
``surrogates`` and counted in ``reps`` but excluded from the exceedance
streams, the p-value and the interval, i.e. the test is conditional on
the statistic being defined.

**Parameters:**

- **observed** (`float`) — Observed statistic value (must be finite).
- **draw** (`callable`) — ``draw(rows) -> np.ndarray`` returning ``rows`` new surrogate statistic values; it must consume its random source in a reproducible order for seeded reproducibility.
- **alpha** (`float`, default: `0.05`) — Significance threshold of the two-sided test. Pre-registered: changing it requires re-running. Defaults to 0.05.
- **risk_eps** (`float`, default: `0.05`) — Uniform bound on the resampling risk (probability of a decision differing from the exhaustive one). Defaults to 0.05.
- **max_reps** (`int`, default: `10000`) — Truncation point; "inconclusive" beyond it. Defaults to 10000.
- **min_reps** (`int`, default: `100`) — Draws accumulated before any decision is checked (purely practical; the guarantee holds for any value). Defaults to 100.
- **chunk_reps** (`int`, default: `128`) — Surrogates drawn per vectorized chunk; larger values amortize overhead but delay stopping. Defaults to 128.

**Returns:**

- **SignificanceResult** `SignificanceResult` — Named tuple with the add-one p-value of the
- `SignificanceResult` — drawn surrogates, a confidence interval for the smaller-tail
- `SignificanceResult` — exceedance probability, the certified decision, the number of draws,
- `SignificanceResult` — the tail that drove a "reject" decision and the surrogates themselves.
