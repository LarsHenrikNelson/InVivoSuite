"""Lag convention and window handling of ``sttc_crosscorr``.

Phase 0 of roadmap/lagged-synchrony.md.
"""

import numpy as np
import pytest

from invivosuite.functions.spike_functions import sttc, sttc_crosscorr

START, STOP = 10.0, 210.0
DT = 0.002
NLAGS = 21


def _curve(first, second):
    return sttc_crosscorr(first, second, DT, NLAGS, 0.06, START, STOP)


def _delayed_pair(delay, seed=0):
    """Train 2 repeats train 1 after ``delay`` on top of its own spikes."""
    rng = np.random.default_rng(seed)
    first = np.sort(rng.uniform(START + 0.1, STOP - 0.1, 600))
    own = rng.uniform(START, STOP, 400)
    return first, np.sort(np.concatenate([first + delay, own]))


@pytest.mark.parametrize("delay", [0.021, -0.021, 0.0])
def test_peak_is_at_the_delay_of_train_2(delay):
    first, second = _delayed_pair(delay)
    lags, vals = _curve(first, second)
    peak = np.argmax(vals)
    assert lags[peak] == pytest.approx(delay, abs=1e-9)
    assert vals[peak] > 0.5
    away = np.abs(lags - delay) > 2 * DT
    assert np.abs(vals[away]).max() < 0.1


def test_swapping_the_trains_mirrors_the_curve():
    first, second = _delayed_pair(0.021)
    lags, vals = _curve(first, second)
    swapped_lags, swapped = _curve(second, first)
    np.testing.assert_array_equal(lags, -lags[::-1])
    np.testing.assert_array_equal(swapped_lags, lags)
    np.testing.assert_allclose(swapped, vals[::-1], rtol=0, atol=1e-12)


def test_lag_zero_equals_sttc():
    first, second = _delayed_pair(0.001)
    lags, vals = _curve(first, second)
    assert lags.size == 2 * NLAGS - 1
    middle = lags.size // 2
    assert lags[middle] == 0.0
    expected = sttc(first, second, DT, START, STOP)[0]
    assert vals[middle] == pytest.approx(expected, abs=1e-9)


def test_old_import_path_still_works():
    from invivosuite.functions.spike_functions import intrinsic_timescale

    assert intrinsic_timescale.sttc_crosscorr is sttc_crosscorr
