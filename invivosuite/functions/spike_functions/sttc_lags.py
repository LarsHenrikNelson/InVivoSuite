"""STTC as a function of the lag between two spike trains."""

import numpy as np

from .sttc_methods import sttc


def _sttc_positive_lags(
    timestamps1: np.ndarray,
    timestamps2: np.ndarray,
    dt: float,
    nlags: int,
    max_lag: float,
    start: float,
    stop: float,
) -> tuple[np.ndarray, np.ndarray]:
    """STTC with train 1 moved back by each lag in ``[0, max_lag]``.

    A peak therefore means that train 1 *follows* train 2 by that lag.
    """
    rec_len = stop - start
    lags = np.linspace(0, max_lag, endpoint=True, num=nlags)
    output = np.zeros(nlags)
    for index, lag in enumerate(lags):
        win_len = rec_len - lag
        if win_len <= 0:
            output[index] = np.nan
            continue

        # timestamps1 shifted by +lag: filter to [start+lag, stop]
        idx1_lo = np.searchsorted(timestamps1, start + lag, side="left")
        idx1_hi = np.searchsorted(timestamps1, stop, side="right")
        a = timestamps1[idx1_lo:idx1_hi].astype(np.float64) - lag - start

        # timestamps2: filter to [start, stop - lag]
        idx2_lo = np.searchsorted(timestamps2, start, side="left")
        idx2_hi = np.searchsorted(timestamps2, stop - lag, side="right")
        b = timestamps2[idx2_lo:idx2_hi].astype(np.float64) - start

        # The subtractions can land an ulp outside [0, win_len]; clip so the
        # validating sttc does not reject spikes that are inside by
        # construction (clipping preserves the sort order).
        np.clip(a, 0.0, win_len, out=a)
        np.clip(b, 0.0, win_len, out=b)
        output[index] = sttc(a, b, dt=dt, start=0.0, stop=win_len)[0]
    return lags, output


def sttc_crosscorr(
    timestamps1: np.ndarray,
    timestamps2: np.ndarray,
    dt: float,
    nlags: int,
    max_lag: float,
    start: float,
    stop: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Spike time tiling coefficient over a range of lags.

    A peak at a positive lag means that train 2 fires after train 1, the
    usual cross-correlogram convention with train 1 as the reference. A
    peak at a negative lag means that train 2 fires first. Swapping the
    trains mirrors the curve. The value at lag 0 is ``sttc``.

    At each lag the trains are compared only where both were recorded, so
    the window shrinks to ``stop - start - abs(lag)``. Nothing wraps
    around.

    ``dt`` sets the resolution: peaks closer than about ``2 * dt`` merge,
    and a lag step (``max_lag / (nlags - 1)``) above ``2 * dt`` leaves gaps
    in which a delay can be missed.

    The curve carries no significance. Choosing its largest value and
    testing only that lag ignores the search and gives too many false
    positives.

    Args:
        timestamps1 (np.ndarray): Sorted spike times of train 1 (reference).
        timestamps2 (np.ndarray): Sorted spike times of train 2.
        dt (float): Coincidence window of the STTC at every lag.
        nlags (int): Number of lags from 0 to ``max_lag``, both included.
        max_lag (float): Largest lag, in the unit of the spike times.
        start (float): Start of the analysis window.
        stop (float): End of the analysis window.

    Returns:
        tuple[np.ndarray, np.ndarray]: The ``2 * nlags - 1`` lags from
        ``-max_lag`` to ``max_lag`` and the STTC at each. Lags where a train
        has no spikes left or the coefficient is unmeasurable are ``nan``.
    """
    # the helper's lag is how far its first train follows its second
    pos_lags, pos_vals = _sttc_positive_lags(
        timestamps2, timestamps1, dt, nlags, max_lag, start, stop
    )
    neg_lags, neg_vals = _sttc_positive_lags(
        timestamps1, timestamps2, dt, nlags, max_lag, start, stop
    )
    # Combine: negative (reversed, excluding 0) + positive
    lags = np.concatenate((-neg_lags[::-1][:-1], pos_lags))  # drop duplicate 0
    values = np.concatenate((neg_vals[::-1][:-1], pos_vals))
    return lags, values
