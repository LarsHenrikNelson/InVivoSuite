from typing import NamedTuple, TypeVar

import numpy as np
from scipy import optimize

from .sttc_methods import sttc


class ModelMetrics(NamedTuple):
    reduced_chisq: float = np.nan
    r2: float = np.nan
    residuals: np.ndarray = np.array([])
    parameter_uncertainties: np.ndarray = np.array([])


class SExpDecayFit(NamedTuple):
    amplitude: float = np.nan
    tau: float = np.nan
    offset: float = np.nan


class SExpDecay:
    _params: SExpDecayFit
    _model_metrics: ModelMetrics
    _fit_success: bool

    def __init__(self):
        self._params = self._create_nan_result()
        self._model_metrics = ModelMetrics()
        self._fit_success = False

    @property
    def params(self) -> SExpDecayFit:
        return self._params

    @staticmethod
    def _fit_function(
        x: np.ndarray, amplitude: float, tau: float, offset: float = 0.0
    ) -> np.ndarray:
        y = amplitude * np.exp(-x / tau) + offset
        return y

    def _get_bounds(self, x: np.ndarray, y: np.ndarray) -> tuple:
        # tau is bounded away from 0 so exp(-x / tau) never divides by zero
        upper_bounds = [y.max() * 2, x.max() * 5, np.inf]
        lower_bounds = [0.0, x.max() * 1e-9, -np.inf]
        return lower_bounds, upper_bounds

    def _get_initial_params(self, x: np.ndarray, y: np.ndarray) -> list:
        return [y.max(), x.max() / 5, 0.0]

    def _create_nan_result(self):
        return SExpDecayFit()

    def _create_result(self, popt: tuple):
        return SExpDecayFit(*popt)

    @property
    def fit_success(self) -> bool:
        return self._fit_success

    @property
    def model_metrics(self) -> ModelMetrics:
        return self._model_metrics

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Evaluate the fitted decay; all-``nan`` without a successful fit."""
        if not self._fit_success:
            return np.full(np.shape(x), np.nan)
        return self._fit_function(x, *self._params)

    def _reduced_chisq(self, popt: tuple, x: np.ndarray, y: np.ndarray) -> float:
        y_fit = self.predict(x)
        resid = y - y_fit
        chi_sq = np.sum(resid**2)
        dof = len(y) - len(popt)
        return chi_sq / dof

    def _parameter_uncertainties(self, popt, pcov) -> np.ndarray:
        param_errors = np.sqrt(np.diag(pcov))
        # a parameter fitted to exactly 0 has an undefined relative error
        with np.errstate(divide="ignore", invalid="ignore"):
            relative_errors = param_errors / np.abs(popt) * 100
        return relative_errors

    def _r_squared(self, popt: tuple, x: np.ndarray, y: np.ndarray) -> float:
        y_fit = self.predict(x)
        ss_res = np.sum((y - y_fit) ** 2)
        ss_tot = np.sum((y - np.mean(y)) ** 2)
        if ss_tot == 0:
            return np.nan
        r_squared = 1 - (ss_res / ss_tot)
        return r_squared

    def _residuals(self, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        y_fit = self.predict(x)
        return y - y_fit

    def _fail(self) -> SExpDecayFit:
        self._params = self._create_nan_result()
        self._model_metrics = ModelMetrics()
        self._fit_success = False
        return self._params

    def fit(self, x: np.ndarray, y: np.ndarray, **kwargs):
        """Fit ``amplitude * exp(-x / tau) + offset``.

        Non-finite points are dropped. Data that cannot describe a decay
        (fewer points than parameters + 1, no positive lag, no positive
        value) or an optimizer failure yield an all-``nan`` result with
        ``fit_success`` False instead of an exception.
        """
        x = np.asarray(x, dtype=np.float64).ravel()
        y = np.asarray(y, dtype=np.float64).ravel()
        if x.shape != y.shape:
            raise ValueError("x and y must have the same number of points.")
        keep = np.isfinite(x) & np.isfinite(y)
        x = x[keep]
        y = y[keep]
        if x.size < 4 or x.max() <= 0 or y.max() <= 0:
            return self._fail()
        try:
            p0 = self._get_initial_params(x, y)
            bounds = self._get_bounds(x, y)

            popt, pcov = optimize.curve_fit(
                self._fit_function, x, y, p0=p0, bounds=bounds, **kwargs
            )
        except (RuntimeError, ValueError):
            return self._fail()

        self._params = self._create_result(popt)
        self._fit_success = True
        chisq = self._reduced_chisq(popt, x, y)
        uncertain = self._parameter_uncertainties(popt, pcov)
        residuals = self._residuals(x, y)
        r2: int | float = self._r_squared(popt, x, y)
        self._model_metrics = ModelMetrics(chisq, r2, residuals, uncertain)
        return self._params


def _sttc_positive_lags(
    timestamps1: np.ndarray,
    timestamps2: np.ndarray,
    dt: float,
    nlags: int,
    max_lag: float,
    start: float,
    stop: float,
) -> tuple[np.ndarray, np.ndarray]:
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
    pos_lags, pos_vals = _sttc_positive_lags(
        timestamps1, timestamps2, dt, nlags, max_lag, start, stop
    )
    neg_lags, neg_vals = _sttc_positive_lags(
        timestamps2, timestamps1, dt, nlags, max_lag, start, stop
    )
    # Combine: negative (reversed, excluding 0) + positive
    lags = np.concatenate((-neg_lags[::-1][:-1], pos_lags))  # drop duplicate 0
    values = np.concatenate((neg_vals[::-1][:-1], pos_vals))
    return lags, values
