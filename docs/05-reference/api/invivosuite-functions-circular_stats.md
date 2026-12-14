# `invivosuite.functions.circular_stats`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/circular_stats.py)

## Functions

### `mean_vector_length`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/circular_stats.py#L23)

```python
mean_vector_length(spike_phases)
```

### `ppc`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/circular_stats.py#L33)

```python
ppc(spike_phases: np.ndarray) -> float
```

Pairwise phase consistency of spike phases (exact closed form).

The PPC (Vinck et al. 2010/2012) is the mean pairwise dot product of the
unit vectors ``(cos(phase), sin(phase))`` over all spike pairs,

``PPC = mean_{i<j} [cos(phase_i) cos(phase_j) + sin(phase_i) sin(phase_j)]``,

which collapses to the O(n) identity
``(C**2 + S**2 - n) / (n * (n - 1))`` with ``C = sum(cos(phase))`` and
``S = sum(sin(phase))``, because
``|sum(exp(1j * phase))**2 = n + 2 * sum_{i<j} cos(phase_i - phase_j)``.
The closed form is exact, not an approximation; the only numerical
caveat is the mild cancellation in the numerator (both terms are ~n
under the null), which stays orders of magnitude below any
decision-relevant difference for realistic spike counts. Unlike the
squared mean resultant length, the expectation under uniform phases is
exactly 0 for ``n >= 2`` (``E[C**2 + S**2] = n``), which is what makes
the PPC usable where the population distribution of phase statistics is
heavy-tailed.

**Parameters:**

- **spike_phases** (`np.ndarray`) — Spike phases in radians.

**Returns:**

- **float** `float` — PPC within ``[-1, 1]``; ``nan`` when fewer than two phases
- `float` — are given (no pairs exist).

### `ppc_numba`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/circular_stats.py#L70)

```python
ppc_numba(spike_phases: np.ndarray)
```

Pairwise-definition PPC; the slow, transparent oracle for ``ppc``.

Enumerates every pair explicitly, so it encodes the published definition
directly and pins the closed form in ``ppc`` in the tests (the same
pattern as the STTC kernel and its oracle). It is O(n**2) in time and
memory (the ``dp_sum`` array), so use ``ppc`` in production code.

### `ppc_dot_product`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/circular_stats.py#L92)

```python
ppc_dot_product(spike_phases: np.ndarray) -> float
```

Pairwise phase consistency; kept as an alias of ``ppc``.

Historically this materialized the full ``(n, n)`` dot-product matrix and
gathered its upper triangle (O(n**2) time and memory); it now delegates
to the exact O(n) closed form in ``ppc``. Values agree with the old
implementation up to floating-point summation order (~1e-16 relative).

### `ppc_sampled`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/circular_stats.py#L103)

```python
ppc_sampled(spike_phases, size, iterations, seed=42)
```

### `periodic_mean`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/circular_stats.py#L113)

```python
periodic_mean(angles: np.ndarray) -> float
```

### `periodic_std`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/circular_stats.py#L118)

```python
periodic_std(angles: np.ndarray) -> float
```

### `periodic_mean_std`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/circular_stats.py#L124)

```python
periodic_mean_std(angles: np.ndarray) -> tuple[float, float]
```

### `rayleightest`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/circular_stats.py#L133)

```python
rayleightest(data: np.ndarray) -> float
```

### `h_fpp`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/circular_stats.py#L154)

```python
h_fpp(H: Union[float, int]) -> float
```

### `h_test`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/circular_stats.py#L174)

```python
h_test(events: np.ndarray) -> tuple[float, float, float]
```

Apply the H test for uniformity on [0,1).

The H test is an extension of the Z_m^2 or Rayleigh tests for
uniformity on the circle. These tests estimate the Fourier coefficients
of the distribution and compare them with the values predicted for
a uniform distribution, but they require the user to specify the number
of harmonics to use. The H test automatically selects the number of
harmonics to use based on the data. The returned statistic, H, has mean
and standard deviation approximately 2.51, but its significance should
be evaluated with the routine h_fpp. This is done automatically in this
routine.

**Returns:**

- **H** `float` — The raw score. Larger numbers indicate more non-uniformity.
- **M** `int` — The number of harmonics that give the most significant deviation from uniformity.
- **fpp** `float` — The probability of an H score this large arising from sampling a uniform distribution.
