# `invivosuite.functions.surrogates.significance`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/surrogates/significance.py)

Monte-Carlo significance for surrogate null distributions.

Statistic- and null-agnostic: the add-one Monte-Carlo p-value
(``surrogate_p_value``) for a fixed-size null distribution, and the
sequential confidence-sequence (CSM) test (``sequential_mc_test``) that
draws surrogate statistic values chunk by chunk until the two-sided
decision is certified. Both only see statistic values, never spike trains.

## Classes

### `CSMTail`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/surrogates/significance.py#L68)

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

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/surrogates/significance.py#L98)

```python
update(indicators: np.ndarray) -> str | None
```

Feed exceedance indicators; return the tail decision or None.

The decision is taken at the first sample where the CSM stopping rule
fires; later samples of the same chunk do not change it.

### `SignificanceResult`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/surrogates/significance.py#L171)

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

### `surrogate_p_value`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/surrogates/significance.py#L26)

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

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/surrogates/significance.py#L127)

```python
csm_interval(n: int, s: int, eps: float) -> tuple[float, float]
```

Endpoints of the CSM confidence interval ``{p : (n + 1) b(n, p, s) > eps}``.

Robbins' (1970) confidence sequence for the true exceedance probability
``p`` given ``s`` exceedances in ``n`` draws; each member ``I_n`` of the
sequence covers ``p`` with probability at least ``1 - eps``.

### `sequential_mc_test`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/surrogates/significance.py#L205)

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
