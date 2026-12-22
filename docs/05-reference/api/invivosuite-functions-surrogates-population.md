# `invivosuite.functions.surrogates.population`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/surrogates/population.py)

Population rate profiles for the operational-time nulls.

The operational-time nulls (``surrogates.operational``) want each train's
rate from outside that train. Trial-based data have a PSTH; a long
single-trial recording does not, but it has the other simultaneously
recorded units. ``PopulationRate`` turns them into the ``rate_1`` /
``rate_2`` profiles of a pair, so that the null reads "no synchrony beyond
shared participation in population activity".

Both trains of the tested pair are left out of the population rate.
Otherwise each spike partly shapes its own map, and synchrony of the pair
is partly absorbed by the null, which costs power in small populations.

Measurements behind the defaults: ``roadmap/structure-aware-surrogates.md``
(Phase 3c).

## Classes

### `PairRates`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/surrogates/population.py#L34)

Rate profiles of one pair of units.

**Attributes:**

- **rate_1,** (`rate_2 (tuple[np.ndarray, np.ndarray]`) — Profile of each unit as ``(times, rates)``, relative to its mean rate, as taken by ``OperationalDitherNull`` and ``OperationalJointISINull``.
- **coupling_1,** (`coupling_2 (float`) — Fitted population coupling of each unit (see ``PopulationRate``).

### `PopulationRate`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/surrogates/population.py#L51)

```python
PopulationRate(trains: Sequence[np.ndarray], start: float | int, stop: float | int, fs: float = 1.0, smoothing: float = 0.05, min_rate: float = 0.1, weighting: Literal['spikes', 'equal'] = 'spikes', groups: Sequence[Hashable] | None = None)
```

Leave-pair-out population rate of simultaneously recorded units.

The profile of a unit is ``1 + c * (pop / mean(pop) - 1)``, where
``pop`` is the smoothed summed activity of the other units and the
coupling ``c`` is fitted to the unit's spikes by maximum likelihood
(inhomogeneous Poisson). ``c = 0`` is a unit that ignores the
population, ``c = 1`` one that follows it proportionally, and a
negative ``c`` one that fires less when the population fires more. The
fit is bounded so that the profile never becomes negative. ``c`` is
relative to the average modulation of the contributing units: a unit
modulated twice as deeply as they are has ``c = 2``.

The null then attributes to shared drive whatever the population rate
resolves. Modulation faster than ``smoothing`` is not resolved and
counts as synchrony; synchrony shared by a large part of the
population is part of the population rate and does not.

Which null to use with these profiles depends on the coincidence
window ``dt`` of the STTC (simulated populations of 60 and 300 units,
at the default dither of ``4 * dt``):

- ``dt`` up to about 25 ms: ``OperationalDitherNull`` or
  ``OperationalJointISINull``; both hold their level and have power.
- ``dt`` of 75 ms and more: ``OperationalDitherNull``. The joint-ISI
  null loses much of its power there (26-64 % detected against
  54-91 %). With about 60 units and a shared drive as fast as 50 ms
  the population rate is too noisy to explain all of it, and
  ``OperationalDitherNull`` rejects 13-21 % of independent pairs at a
  nominal 5 %. Confirm such pairs with ``OperationalJointISINull``
  (3-5 %).

Example::

    pop = PopulationRate(trains, start, stop)
    rates = pop.pair(3, 8)
    null = OperationalDitherNull(rate_1=rates.rate_1, rate_2=rates.rate_2)
    sttc_significance(trains[3], trains[8], dt, start, stop, null)

**Parameters:**

- **trains** (`Sequence[np.ndarray]`) — Spike times of every unit within ``[start, stop]``, in any one time unit.
- **start** (`float | int`) — Start of the analysis window.
- **stop** (`float | int`) — End of the analysis window.
- **fs** (`float`, default: `1.0`) — Time units per second: 1 for spike times in seconds, 1000 for milliseconds, the sample rate for sample indices. Defaults to 1.0.
- **smoothing** (`float`, default: `0.05`) — SD of the Gaussian smoothing in seconds. It does not need to follow the coincidence window: with both tested trains left out, a narrow kernel does not absorb their synchrony, while one wider than the shared modulation makes the null flag that modulation. Widen it for populations with few spikes per kernel. Defaults to 0.05.
- **min_rate** (`float`, default: `0.1`) — Units firing below this rate (Hz) do not contribute to the population rate. They can still be tested. Defaults to 0.1.
- **weighting** (`Literal['spikes', 'equal']`, default: `'spikes'`) — "spikes" sums the spikes of all units, so fast units dominate; "equal" divides each unit by its mean rate first, so all units count the same but slow units add more noise. Defaults to "spikes".
- **groups** (`Sequence[Hashable] | None`, default: `None`) — Group label (region, layer) of each unit. The population of a unit is then its own group, so the units of a pair can have different populations. Defaults to None (one population).

#### `PopulationRate.pair`

[source ↗](https://github.com/LarsHenrikNelson/InVivoSuite/blob/main/invivosuite/functions/surrogates/population.py#L199)

```python
pair(unit_1: int, unit_2: int, exclude: Iterable[int] = ()) -> PairRates
```

Rate profiles of two units from the activity of the others.

**Parameters:**

- **unit_1, unit_2** (`int`) — Indices into ``trains``.
- **exclude** (`Iterable[int]`, default: `()`) — Further units to leave out, such as units that may share spikes with the pair through sorting errors. Defaults to none.

**Returns:**

- **PairRates** `PairRates` — The two profiles and the fitted couplings.
