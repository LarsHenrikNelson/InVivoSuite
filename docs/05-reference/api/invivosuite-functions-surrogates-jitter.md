# `invivosuite.functions.surrogates.jitter`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/surrogates/jitter.py)

Jitter-family surrogate nulls: configs and train builders.

Jitter nulls keep each observed spike and displace it by a random amount,
so spike counts are preserved exactly and only the fine timing is
randomized. The family differs in where a spike may land; that choice
decides which structure of the observed train survives in the surrogates:

- ``JitterNull`` - a fixed window centered on each spike (wrap-around).
  Destroys structure below the window width, including the ISI structure
  of bursts.
- ``IntervalJitterNull`` - fixed bins tiling the analysis window; each
  spike is redrawn within its own bin, so per-bin counts are preserved
  exactly (Harrison-Geman interval jitter).
- ``AdaptiveDitherNull`` - each spike is redrawn within +/- half its smaller
  adjacent ISI, so the window adapts to the local ISI: spikes inside bursts
  (including the burst edges) barely move while isolated spikes move far.

The last two share one builder (``_bounded_chunk``): each spike is drawn
uniformly between precomputed per-spike bounds.
The dispatch (``null_prep`` / ``SurrogateStream`` / ``support_from_prep``)
lives in ``surrogates.core``; this module holds the configs and the
row-vectorized chunk builders it calls.

## Classes

### `JitterNull`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/surrogates/jitter.py#L32)

Uniform-jitter null.

Both trains are displaced independently by uniform draws within
``window`` with wrap-around on the analysis window. Use a window of at
least a few times the dependence time scale (for the STTC ``dt``).

**Attributes:**

- **window** (`float | None`) — Width of the jitter window; ``None`` falls back to the caller's default (for the STTC ``4 * dt``). Defaults to None.

### `IntervalJitterNull`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/surrogates/jitter.py#L48)

Interval-jitter null (Harrison & Geman 2009; Amarasingham et al. 2012).

The analysis window is tiled by bins of ``width`` anchored at ``start``
(the last bin is truncated at ``stop``), and both trains are redrawn
independently with each spike placed uniformly within its own bin.
Spike counts per bin are preserved exactly, so rate structure slower
than ``width`` (including rate co-modulation between the trains)
survives, and timing finer than ``width`` is destroyed. For trains
whose within-bin spike times are uniform (e.g. inhomogeneous Poisson
with a rate that is roughly constant per bin) this is the exact
conditional null. Structure inside a bin is not kept: a burst shorter
than ``width`` is scattered over its bin.

**Attributes:**

- **width** (`float | None`) — Bin width; ``None`` falls back to the caller's jitter default (for the STTC ``4 * dt``). Use several times the dependence time scale. Defaults to None.

### `AdaptiveDitherNull`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/surrogates/jitter.py#L71)

ISI-adaptive, order-preserving dither.

Both trains are redrawn independently with each spike displaced
uniformly within ``+/- h``, where ``h`` is half the smaller of its two
adjacent ISIs (the window edge stands in for the missing neighbor of the
first and last spikes). The displacement scale follows the local ISI:
spikes inside bursts barely move, which keeps burst structure, while
synchrony below the local ISI scale is destroyed. This is the middle
ground between ``JitterNull`` (which destroys local ISI structure) and
``ISIShuffleNull`` (which destroys order and rate co-modulation). The
null has no parameters.

Spikes inside bursts move by less than half the within-burst ISI, so
when the coincidence window (for the STTC ``dt``) exceeds that ISI the
null keeps the coincidences and cannot detect synchrony at that scale.

Guarantees: the displacement ranges never overlap (neither crosses the
midpoint to a neighbor), so spike count and order are preserved
exactly; displacements are zero-mean; and every surrogate ISI lies in
``[0, 2 * ISI]`` of the observed ISI it replaces.

Using the *smaller* adjacent ISI rather than the full span between the
midpoints matters for bursts: a burst's first and last spikes have one
long neighboring ISI, and midpoint bounds would let them drift by half
the inter-burst gap (biased outward), eroding every burst from its
edges - in simulations that destroyed more short-ISI structure than
uniform jitter does.

The name deliberately avoids "ISI dithering", which in the literature
(Gerstein 2004; Louis et al. 2010; elephant's ``JointISI``) means
drawing moves from a (joint) ISI distribution - a different null.
