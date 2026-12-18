# `invivosuite.functions.surrogates.jitter`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/surrogates/jitter.py)

Jitter-family surrogate nulls: configs and train builders.

Jitter nulls keep each observed spike and displace it by a random amount,
so spike counts are preserved exactly and only the fine timing is
randomized. The family differs in where a spike may land; that choice
decides which structure of the observed train survives in the surrogates.
The dispatch (``null_prep`` / ``SurrogateStream`` / ``support_from_prep``)
lives in ``surrogates.core``; this module holds the configs and the
row-vectorized chunk builders it calls.

## Classes

### `JitterNull`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/surrogates/jitter.py#L19)

Uniform-jitter null.

Both trains are displaced independently by uniform draws within
``window`` with wrap-around on the analysis window. Use a window of at
least a few times the dependence time scale (for the STTC ``dt``).

**Attributes:**

- **window** (`float | None`) — Width of the jitter window; ``None`` falls back to the caller's default (for the STTC ``4 * dt``). Defaults to None.
