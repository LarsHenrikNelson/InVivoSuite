from typing import Literal

import numpy as np
from scipy import stats

__all__ = [
    "_as_generator",
    "_fit_iei",
    "circular_shift_train",
    "gen_spike_train",
    "jitter_train",
    "shuffle_ieis",
]


def _as_generator(rng: int | np.random.Generator | None) -> np.random.Generator:
    """Normalize an ``rng`` argument to a ``numpy.random.Generator``.

    Args:
        rng (int | np.random.Generator | None): Seed for a fresh generator, an
            existing generator (passed through unchanged) or None for an
            unseeded generator.

    Returns:
        np.random.Generator: Generator to draw random values from.
    """
    if isinstance(rng, np.random.Generator):
        return rng
    return np.random.default_rng(rng)

def _fit_iei(
    iei: np.ndarray,
    gen_type: Literal[
        "poisson", "gamma", "inverse_gaussian", "lognormal",
    ] = "poisson",
):
    # iei = np.diff(spk_train)
    if gen_type == "poisson":
        output = stats.expon.fit(iei)
    elif gen_type == "gamma":
        output = stats.gamma.fit(iei)
    elif gen_type == "inverse_gaussian":
        output = stats.invgauss.fit(iei)
    elif gen_type == "lognormal":
        output = stats.lognorm.fit(iei)
    return output


def gen_spike_train(
    length: float,
    rate: float,
    shape: float | tuple[float, float] | None = None,
    gen_type: Literal[
        "poisson", "gamma", "inverse_gaussian", "lognormal", "uniform"
    ] = "poisson",
    output_type: Literal["sec", "ms"] = "sec",
    refractory: float | None = None,
    rng: int | np.random.Generator | None = None,
) -> np.ndarray:
    """Generate a synthetic spike train from a renewal process.

    Inter-event intervals (IEIs) are drawn i.i.d. from the chosen distribution
    and cumulatively summed, so the firing rate is preserved on average. For
    ``gen_type="poisson"`` the IEI distribution is a (optionally dead-time
    shifted) exponential: ``IEI ~ refractory + Exp(scale = 1 / rate -
    refractory)``, whose mean is exactly ``1 / rate``.

    Args:
        length (float): Length of the spike train. Spikes are returned in
            ``[0, length)``.
        rate (float): Mean firing rate in spikes per time unit.
        shape (float | tuple[float, float] | None): Distribution shape. For
            "poisson" a float is interpreted as the refractory period and a
            ``(loc, scale)`` tuple is used directly as the exponential location
            and scale (e.g. the output of ``_fit_iei``). For "lognormal" it is
            the sigma of the log-normal IEI distribution. Defaults to None.
        gen_type (Literal["poisson", "gamma", "inverse_gaussian", "lognormal", "uniform"], optional):
            Distribution of the inter-event intervals. Only "poisson" and
            "lognormal" are implemented. Defaults to "poisson".
        output_type (Literal["sec", "ms"], optional): Time unit of the returned
            spike times. Defaults to "sec".
        refractory (float | None, optional): Dead time added to every IEI of
            the "poisson" process, keeping the mean IEI at ``1 / rate``. Must be
            smaller than ``1 / rate``. Takes precedence over a float ``shape``.
            Defaults to None.
        rng (int | np.random.Generator | None, optional): Seed or generator
            used for the draws. Defaults to None.

    Returns:
        np.ndarray: Spike times in ``[0, length)``, in the unit given by
        ``output_type``. Can be empty when the first spike falls beyond
        ``length``.
    """
    rng = _as_generator(rng)
    num_spks = int(np.ceil(length) * rate)
    if num_spks <= 0:
        raise ValueError("Spike rate is low for the total time.")

    if gen_type == "poisson":
        if refractory is not None and shape is not None:
            raise ValueError(
                "Provide only one of refractory or shape for gen_type='poisson'."
            )
        if isinstance(shape, tuple):
            if len(shape) != 2:
                raise ValueError(
                    "A shape tuple for gen_type='poisson' must be (loc, scale)."
                )
            loc, scale = float(shape[0]), float(shape[1])
            if loc < 0 or scale <= 0:
                raise ValueError("The IEI distribution needs loc >= 0 and scale > 0.")
        else:
            if refractory is not None:
                loc = float(refractory)
            elif shape is not None:
                loc = float(shape)
            else:
                loc = 0.0
            if loc < 0:
                raise ValueError("The refractory period cannot be negative.")
            if loc >= 1.0 / rate:
                raise ValueError(
                    f"The refractory period ({loc}) must be smaller than 1 / rate "
                    f"({1.0 / rate}) to keep a positive exponential scale."
                )
            scale = 1.0 / rate - loc

        def draw_ieis(size: int) -> np.ndarray:
            return rng.exponential(scale, size) + loc

    elif gen_type == "lognormal":
        if refractory is not None:
            raise ValueError("Refractory is only supported for gen_type='poisson'.")
        if not isinstance(shape, float):
            raise ValueError("Shape must be a float if gen_type is lognormal.")
        sigma = shape
        mu = -np.log(rate) - sigma**2 / 2

        def draw_ieis(size: int) -> np.ndarray:
            return rng.lognormal(mu, sigma, size)

    else:
        raise AttributeError("gen_type is not recognized.")

    # One-shot draw with a margin over the expected spike count, topped up in
    # the rare event that the last drawn spike still falls short of length.
    n_draw = int(num_spks + 3 * np.sqrt(num_spks)) + 10
    times = np.cumsum(draw_ieis(n_draw))
    while times[-1] < length:
        times = np.concatenate([times, times[-1] + np.cumsum(draw_ieis(n_draw))])

    spikes = times[: times.searchsorted(length)]
    if output_type == "ms":
        spikes = spikes * 1000.0
    return spikes


def shuffle_ieis(
    spk_times: np.ndarray,
    rng: int | np.random.Generator | None = None,
) -> np.ndarray:
    """Return a surrogate spike train with the same IEIs in a random order.

    The train is anchored at the first spike of ``spk_times``, so the surrogate
    spans exactly the same ``[first, last]`` interval and contains the same
    number of spikes; only the order of the inter-event intervals changes. This
    destroys fine temporal structure (e.g. synchrony) while preserving the
    inter-event interval distribution exactly. Note that rate co-modulation
    with other trains is not preserved, which makes this null anti-conservative
    under slow rate drift.

    Args:
        spk_times (np.ndarray): Spike times of the train.
        rng (int | np.random.Generator | None, optional): Seed or generator
            used for the permutation. Defaults to None.

    Returns:
        np.ndarray: Surrogate spike train with the permuted IEIs. The dtype of
        ``spk_times`` is preserved.
    """
    times = np.sort(np.asarray(spk_times))
    if times.size < 2:
        raise ValueError("IEI shuffling needs at least two spike times.")
    rng = _as_generator(rng)
    iei = np.diff(times)
    shuffled = np.empty_like(times)
    shuffled[0] = times[0]
    shuffled[1:] = times[0] + np.cumsum(rng.permutation(iei))
    return shuffled


def circular_shift_train(
    spk_times: np.ndarray,
    start: float,
    stop: float,
    shift: float,
) -> np.ndarray:
    """Return a circularly shifted (rotation) surrogate of a spike train.

    Every spike is moved by ``shift`` on the periodic window ``[start, stop)``
    (with wrap-around), which preserves the spike count and the exact sequence
    of inter-event intervals. Slow temporal structure and rate co-modulation
    are preserved, making this the most conservative of the surrogate methods.
    The number of distinct surrogates is limited by the shift grid: integer
    spike times admit about ``stop - start`` distinct integer shifts (fewer
    once the border shifts are excluded), while float spike times admit a
    continuum of shifts. Note that rotating the inter-event-interval sequence
    instead of the time axis would only admit ``n`` distinct surrogates for a
    train with ``n`` spikes, capping the smallest attainable exact p-value at
    ``2 / (n + 1)``. See ``sttc_methods.surrogate_support``.

    Args:
        spk_times (np.ndarray): Spike times of the train within ``[start, stop]``.
        start (float): Start of the analysis window.
        stop (float): Stop of the analysis window.
        shift (float): Shift amount applied on the periodic window. Shifts
            outside ``[0, stop - start)`` wrap around equivalently.

    Returns:
        np.ndarray: Sorted surrogate spike train on the same window. The dtype
        is preserved for integer spike times and an integer ``shift``.
    """
    times = np.sort(np.asarray(spk_times))
    span = stop - start
    if span <= 0:
        raise ValueError("stop must be larger than start.")
    shifted = start + np.mod(times - start + shift, span)
    shifted.sort()
    return shifted



def jitter_train(
    spk_times: np.ndarray,
    window: float,
    start: float,
    stop: float,
    rng: int | np.random.Generator | None = None,
) -> np.ndarray:
    """Return a jittered surrogate of a spike train.

    Every spike is displaced independently by a uniform draw from
    ``[-window / 2, window / 2)`` and wrapped around the periodic window
    ``[start, stop)``. The spike count is preserved and the train stays within
    the window. To decorrelate two trains at the STTC time scale, ``window``
    should be at least a few times ``dt``; note that jittering both trains of a
    pair with a window close to ``dt`` leaves residual synchrony.

    Args:
        spk_times (np.ndarray): Spike times of the train within ``[start, stop]``.
        window (float): Width of the jitter window. ``window=0`` returns the
            (sorted) original train.
        start (float): Start of the analysis window.
        stop (float): Stop of the analysis window.
        rng (int | np.random.Generator | None, optional): Seed or generator
            used for the displacements. Defaults to None.

    Returns:
        np.ndarray: Sorted, float-dtype surrogate spike train on the window.
    """
    if window < 0:
        raise ValueError("The jitter window cannot be negative.")
    span = stop - start
    if span <= 0:
        raise ValueError("stop must be larger than start.")
    rng = _as_generator(rng)
    times = np.sort(np.asarray(spk_times, dtype=np.float64))
    offsets = rng.uniform(-window / 2, window / 2, times.size)
    jittered = start + np.mod(times - start + offsets, span)
    jittered.sort()
    return jittered