# `invivosuite.functions.surrogates.core`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/surrogates/core.py)

Null-model dispatch and batched surrogate-train generation.

Holds the null-model registry (name strings -> config classes), train
preparation (``prepare_trains``), the per-null constant resolution
(``null_prep``), the chunked generator (``SurrogateStream``) and support
counting. The renewal (``PoissonNull``), IEI-permutation
(``ISIShuffleNull``) and circular-shift (``CircularShiftNull``) nulls are
defined here; the jitter family (``JitterNull``, ``IntervalJitterNull``,
``AdaptiveDitherNull``) lives in ``surrogates.jitter``, the joint-ISI
dither (``JointISINull``) in ``surrogates.joint_isi`` and the
operational-time dithers (``OperationalDitherNull``,
``OperationalJointISINull``) in ``surrogates.operational``, the pattern
jitter (``PatternJitterNull``) in ``surrogates.pattern`` and the
point-process GLM (``GLMNull``) in ``surrogates.glm``.

The generation code was moved verbatim from ``sttc_methods.py``, so the
random consumption pattern (and therefore every seeded null distribution)
is unchanged; ``tests/test_surrogates.py`` pins this against a fixture
generated with the pre-refactor API.

## Classes

### `PoissonNull`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/surrogates/core.py#L105)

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

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/surrogates/core.py#L129)

IEI-permutation null.

Both trains keep their observed inter-event intervals, permuted
independently and anchored at the observed first spike. Destroys
synchrony but not the IEI distribution. Rate modulation is not preserved
either, neither each train's own nor what the trains share, so shared
slow drift is flagged as synchrony.

### `CircularShiftNull`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/surrogates/core.py#L140)

Circular time-shift null: tests for any relation between the trains.

Train 1 is kept fixed and train 2 is rotated by a random shift in
``[min_shift, (stop - start) - min_shift]``, which preserves spike counts
and, except at the wrap point, inter-event intervals, bursts and each
train's own rate modulation. The alignment between the trains is
destroyed at every time scale, so rate modulation *shared* by the
trains (slow drift, state changes) is not preserved and is flagged like
fine synchrony; use ``IntervalJitterNull`` to test for synchrony beyond
slow co-modulation. Integer
spike times receive integer shifts, so about
``span - 2 * min_shift + 1`` distinct surrogates exist on the sample
grid (see ``surrogate_support``); float spike times admit a continuum.

**Attributes:**

- **min_shift** (`float | None`) — Smallest circular shift; ``None`` falls back to the caller's dependence time scale (for the STTC ``dt``). Defaults to None.

### `Trains`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/surrogates/core.py#L221)

Two sorted spike trains on a shared, validated analysis window.

**Attributes:**

- **t1,** (`t2 (np.ndarray`) — Sorted float64 spike times.
- **start,** (`stop (float`) — Analysis window bounds; ``span = stop - start``.
- **was_int** (`bool`) — Whether train 2 arrived with an integer dtype. The circular-shift null then draws integer shifts on the sample grid (see ``support_from_prep``).

### `NullPrep`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/surrogates/core.py#L271)

Validated inputs and per-null constants for surrogate generation.

**Attributes:**

- **method** (`str`) — Null-model tag: the name string of the null (see ``NullName``).
- **t1,** (`t2 (np.ndarray`) — Sorted float64 spike times.
- **scale** (`float | None`) — The caller's dependence time scale (for the STTC the coincidence window ``dt``); consumers without one pass ``None``. The generation code does not use it.
- **start,** (`stop, span (float`) — Analysis window and its width.
- **was_int** (`bool`) — Whether train 2 arrived with an integer dtype.
- **params** (`tuple`) — Per-null constants consumed by ``SurrogateStream``.

### `SurrogateDraw`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/surrogates/core.py#L668)

Surrogate spike trains for one chunk of draws.

Which fields are populated depends on the null model: the renewal null
(``poisson``) and the ``glm`` null return ragged rows as
``mat``/``counts`` pairs (only the first ``counts`` entries of a row
are spikes inside the window);
``isi_shuffle`` and the jitter family return fixed-width matrices with
``counts = None``; the circular-shift null shifts only train 2 and
leaves ``mat1 = None`` (train 1 is kept fixed by definition).

### `SurrogateStream`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/surrogates/core.py#L686)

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

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/surrogates/core.py#L704)

```python
draw(rows: int) -> SurrogateDraw
```

Draw exactly ``rows`` new surrogate trains.

## Functions

### `as_generator`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/surrogates/core.py#L80)

```python
as_generator(rng: int | np.random.Generator | None) -> np.random.Generator
```

Normalize an ``rng`` argument to a ``numpy.random.Generator``.

**Parameters:**

- **rng** (`int | np.random.Generator | None`) — Seed for a fresh generator, an existing generator (passed through unchanged) or None for an unseeded generator.

**Returns:**

- `np.random.Generator` — np.random.Generator: Generator to draw random values from.

### `multiset_permutations`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/surrogates/core.py#L96)

```python
multiset_permutations(values: np.ndarray) -> int
```

Number of distinct permutations of a sequence (multinomial count).

### `as_null_model`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/surrogates/core.py#L204)

```python
as_null_model(null: NullModel) -> NullConfig
```

Normalize a ``null`` argument to a null-model config instance.

### `prepare_trains`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/surrogates/core.py#L240)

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

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/surrogates/core.py#L307)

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
- **default_jitter_window** (`float | None`, default: `None`) — Fallback for ``JitterNull(window=None)``, ``IntervalJitterNull(width=None)``, ``JointISINull(dither=None)``, ``OperationalDitherNull(dither=None)``, ``OperationalJointISINull(dither=None)`` and ``PatternJitterNull(width=None)``. Defaults to None.

**Returns:**

- **NullPrep** `NullPrep` — Constants consumed by ``SurrogateStream``.

### `prepare_null`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/surrogates/core.py#L581)

```python
prepare_null(spk_times_1: np.ndarray, spk_times_2: np.ndarray, start: float | int, stop: float | int, null: NullModel, **kwargs) -> NullPrep
```

One-shot ``prepare_trains`` + ``null_prep`` (see ``null_prep``).

### `support_from_prep`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/surrogates/core.py#L770)

```python
support_from_prep(prep: NullPrep) -> int | float
```

Distinct surrogate realizations available under the prepared null.

### `warn_limited_support`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/surrogates/core.py#L789)

```python
warn_limited_support(support: int | float, method: str, label: str, value: int) -> None
```

Warn that the requested number of draws exceeds the null's support.
