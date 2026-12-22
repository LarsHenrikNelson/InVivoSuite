"""Population rate profiles for the operational-time nulls.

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
"""

import math
from collections.abc import Hashable, Iterable, Sequence
from typing import Literal, NamedTuple

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import brentq

__all__ = ["PairRates", "PopulationRate"]

#: Upper bound on the bins of the population rate.
_MAX_BINS = 2**24
#: Bins per smoothing SD.
_BINS_PER_SD = 4


class PairRates(NamedTuple):
    """Rate profiles of one pair of units.

    Attributes:
        rate_1, rate_2 (tuple[np.ndarray, np.ndarray]): Profile of each unit
            as ``(times, rates)``, relative to its mean rate, as taken by
            ``OperationalDitherNull`` and ``OperationalJointISINull``.
        coupling_1, coupling_2 (float): Fitted population coupling of each
            unit (see ``PopulationRate``).
    """

    rate_1: tuple[np.ndarray, np.ndarray]
    rate_2: tuple[np.ndarray, np.ndarray]
    coupling_1: float
    coupling_2: float


class PopulationRate:
    """Leave-pair-out population rate of simultaneously recorded units.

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

    Args:
        trains (Sequence[np.ndarray]): Spike times of every unit within
            ``[start, stop]``, in any one time unit.
        start (float | int): Start of the analysis window.
        stop (float | int): End of the analysis window.
        fs (float): Time units per second: 1 for spike times in seconds,
            1000 for milliseconds, the sample rate for sample indices.
            Defaults to 1.0.
        smoothing (float): SD of the Gaussian smoothing in seconds. It does
            not need to follow the coincidence window: with both tested
            trains left out, a narrow kernel does not absorb their
            synchrony, while one wider than the shared modulation makes the
            null flag that modulation. Widen it for populations with few
            spikes per kernel. Defaults to 0.05.
        min_rate (float): Units firing below this rate (Hz) do not
            contribute to the population rate. They can still be tested.
            Defaults to 0.1.
        weighting (Literal["spikes", "equal"]): "spikes" sums the spikes of
            all units, so fast units dominate; "equal" divides each unit by
            its mean rate first, so all units count the same but slow units
            add more noise. Defaults to "spikes".
        groups (Sequence[Hashable] | None): Group label (region, layer) of
            each unit. The population of a unit is then its own group, so
            the units of a pair can have different populations. Defaults to
            None (one population).
    """

    def __init__(
        self,
        trains: Sequence[np.ndarray],
        start: float | int,
        stop: float | int,
        fs: float = 1.0,
        smoothing: float = 0.05,
        min_rate: float = 0.1,
        weighting: Literal["spikes", "equal"] = "spikes",
        groups: Sequence[Hashable] | None = None,
    ):
        if not (math.isfinite(start) and math.isfinite(stop) and stop > start):
            raise ValueError("stop must be greater than start, both finite.")
        if not (math.isfinite(fs) and fs > 0):
            raise ValueError("fs must be finite and > 0.")
        if not (math.isfinite(smoothing) and smoothing > 0):
            raise ValueError("smoothing must be finite and > 0.")
        if not (math.isfinite(min_rate) and min_rate >= 0):
            raise ValueError("min_rate must be finite and >= 0.")
        if weighting not in ("spikes", "equal"):
            raise ValueError("weighting must be 'spikes' or 'equal'.")
        self.start, self.stop = float(start), float(stop)
        self.trains = [np.asarray(t, dtype=np.float64) for t in trains]
        for t in self.trains:
            # written so that nan fails the check as well
            if t.ndim != 1 or not np.all((t >= self.start) & (t <= self.stop)):
                raise ValueError("Every train must be 1-D and lie in [start, stop].")
        labels = [None] * len(self.trains) if groups is None else list(groups)
        if len(labels) != len(self.trains):
            raise ValueError("groups needs one label per train.")

        span = self.stop - self.start
        n_bins = max(math.ceil(span / (smoothing * fs) * _BINS_PER_SD), 1)
        if n_bins > _MAX_BINS:
            raise ValueError(
                f"The population rate would need {n_bins} bins. Set fs to the "
                "sample rate if the spike times are sample indices."
            )
        self._n_bins = n_bins
        self._step = span / n_bins
        self._sd_bins = smoothing * fs / self._step
        centers = self.start + self._step * (np.arange(n_bins) + 0.5)
        self._times = np.concatenate([[self.start], centers, [self.stop]])

        self._labels = labels
        self._weights = np.zeros(len(self.trains))
        self._totals: dict[Hashable, np.ndarray] = {}
        for i, (t, label) in enumerate(zip(self.trains, labels)):
            total = self._totals.setdefault(label, np.zeros(n_bins))
            if t.size and t.size / span * fs >= min_rate:
                self._weights[i] = 1.0 if weighting == "spikes" else 1.0 / t.size
                total += self._weights[i] * self._counts(i)

    def _counts(self, unit: int) -> np.ndarray:
        bins = ((self.trains[unit] - self.start) / self._step).astype(np.int64)
        return np.bincount(np.minimum(bins, self._n_bins - 1), minlength=self._n_bins)

    def _deviation(self, label: Hashable, left_out: set[int]) -> np.ndarray:
        """``pop / mean(pop) - 1`` of one group, sampled at ``self._times``."""
        members = [i for i, w in enumerate(self._weights) if w and self._labels[i] == label]
        if left_out.issuperset(members):
            raise ValueError(
                "No unit is left to estimate the population rate (after "
                "min_rate, groups and the left-out units)."
            )
        pop = self._totals[label].copy()
        for i in left_out.intersection(members):
            pop -= self._weights[i] * self._counts(i)
        # rounding residue of the subtraction ("equal" weights)
        pop = gaussian_filter1d(np.maximum(pop, 0.0), self._sd_bins, mode="reflect")
        pop = pop / pop.mean() - 1.0
        return np.concatenate([pop[:1], pop, pop[-1:]])

    def _profile(self, unit, deviation):
        coupling = _fit_coupling(
            np.interp(self.trains[unit], self._times, deviation),
            deviation.min(),
            deviation.max(),
        )
        rate = np.maximum(1.0 + coupling * deviation, 0.0)
        return (self._times, rate), coupling

    def pair(self, unit_1: int, unit_2: int, exclude: Iterable[int] = ()) -> PairRates:
        """Rate profiles of two units from the activity of the others.

        Args:
            unit_1, unit_2 (int): Indices into ``trains``.
            exclude (Iterable[int]): Further units to leave out, such as
                units that may share spikes with the pair through sorting
                errors. Defaults to none.

        Returns:
            PairRates: The two profiles and the fitted couplings.
        """
        left_out = {int(i) for i in (unit_1, unit_2, *exclude)}
        if not all(0 <= i < len(self.trains) for i in left_out):
            raise IndexError("Unit index out of range.")
        label_1, label_2 = self._labels[unit_1], self._labels[unit_2]
        dev_1 = self._deviation(label_1, left_out)
        dev_2 = dev_1 if label_1 == label_2 else self._deviation(label_2, left_out)
        rate_1, coupling_1 = self._profile(unit_1, dev_1)
        rate_2, coupling_2 = self._profile(unit_2, dev_2)
        return PairRates(rate_1, rate_2, coupling_1, coupling_2)


def _fit_coupling(at_spikes, lowest, highest):
    """Maximum-likelihood ``c`` of the rate ``1 + c * z`` with ``mean(z) = 0``.

    The expected count does not depend on ``c``, so the log likelihood is
    ``sum(log(1 + c * z(t_i)))``: concave, with a decreasing score.
    ``lowest`` and ``highest`` are the extremes of ``z`` and bound ``c``.
    """
    if at_spikes.size == 0 or not lowest < 0.0 < highest:
        return 0.0

    def score(c):
        return float(np.sum(at_spikes / (1.0 + c * at_spikes)))

    # just inside the bounds, where the rate stays positive at every spike
    c_min, c_max = -(1.0 - 1e-6) / highest, -(1.0 - 1e-6) / lowest
    if score(c_min) <= 0.0:
        return c_min
    if score(c_max) >= 0.0:
        return c_max
    return float(brentq(score, c_min, c_max, xtol=1e-6))
