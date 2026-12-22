"""Point-process GLM: fit, goodness of fit and simulation of spike trains.

The conditional intensity of a unit is modeled on a fine time grid
(Truccolo et al. 2005; Pillow et al. 2008)::

    log(mu[t]) = baseline + history(t) + covariates(t)

where ``mu[t]`` is the expected number of spikes in bin ``t`` given the
past and a bin holds a spike with probability ``1 - exp(-mu[t])``. History
is a function of the time since past spikes, expanded in raised cosines on a
logarithmic lag axis. Trains simulated from the fit keep the unit's firing
pattern and its dependence on the covariates and nothing else.

Two departures from the published model are the defaults; both can be
switched off (measurements in ``roadmap/structure-aware-surrogates.md``,
Phase 5):

- *History of the most recent spikes only* (``recent_spikes=2``). The
  published model adds up the effect of every past spike. Fitted to bursty
  units that sum feeds on itself and simulations run away.
- *Lag-dependent covariate effects* (``lag_dependent=True``). In the
  published model a covariate scales firing within a burst as much as burst
  onsets. A drive that only triggers bursts is then underestimated, because
  most spikes lie within bursts.

The fit is penalized maximum likelihood by Fisher scoring. Each time bin
touches only a few coefficients, so the kernels accumulate the normal
equations directly instead of building a design matrix.
"""

from typing import NamedTuple

import numpy as np
from numba import njit, prange
from scipy import stats

__all__ = ["GLMFit", "GLMNull", "fit_glm", "simulate_glm"]

#: Bounds on the log intensity per bin, against overflow while fitting.
_MIN_ETA, _MAX_ETA = -30.0, 20.0
_MAX_ITER = 100
_MAX_EMPTY_REDRAWS = 1000


class GLMNull(NamedTuple):
    """Point-process GLM null: tests for synchrony beyond a fitted model.

    A GLM is fitted to each train separately (see ``fit_glm``) and both
    trains are simulated anew from their fits, independently of each other.
    A rejection therefore means more synchrony than the firing patterns and
    the supplied covariates explain. Spikes are not moved but redrawn, so
    the null is not limited to synchrony finer than the ISIs, unlike
    ``AdaptiveDitherNull`` and ``JointISINull``.

    Preserved, as far as the model describes them: mean rate, refractory
    period, ISI distribution, bursts, and the dependence on the covariates.
    Destroyed: everything else, including rate modulation that no covariate
    describes. *Without covariates, shared slow drift is flagged as
    synchrony*, as with ``CircularShiftNull``.

    Covariates act on the log intensity and have to enter in the right
    shape. For a rate profile pass its logarithm and the rate itself as two
    covariates: the logarithm alone leaves shared drive unexplained if the
    drive affects only part of a unit's spikes. The fit time grows steeply
    with the number of covariates, so use a few, not a long spline basis.
    Check ``fit_glm(...).ks_pvalue`` for each unit before trusting the null;
    it judges the ISIs, not the covariates.

    Example with the other recorded units as covariate::

        rates = PopulationRate(trains, start, stop).pair(3, 8)
        covariates = [
            (t, np.column_stack([np.log(r + 0.01 * r.mean()), r]))
            for t, r in (rates.rate_1, rates.rate_2)
        ]
        null = GLMNull(0.1, covariates_1=covariates[0], covariates_2=covariates[1])

    Spike counts vary between surrogates. ``RuntimeError`` is raised if a
    simulated train runs away.

    Attributes:
        history (float | None): How far back past spikes affect the
            intensity, in the unit of the spike times; should cover the ISIs
            within bursts (0.1 s suits most units). Required: ``None``
            raises an error. ``0`` fits no history and needs ``bin_size``.
        bin_size (float | None): Width of the time bins, shorter than the
            shortest ISI; ``None`` uses ``history / 100``. Defaults to None.
        recent_spikes (int | None): Number of most recent spikes that affect
            the intensity; ``None`` is the published model, in which all
            spikes within ``history`` add up. That model runs away on many
            bursty units. Defaults to 2.
        covariates_1, covariates_2 (tuple[np.ndarray, np.ndarray] | None):
            Covariates of train 1 / train 2 as ``(times, values)``; see
            ``fit_glm``. Defaults to None.
        lag_dependent (bool): Let the covariate effects vary with the time
            since the last spike. ``False`` is the published model, which
            underestimates a drive that triggers bursts and then flags it as
            synchrony. Defaults to True.
        n_basis (int): Number of raised cosines per history filter.
            Defaults to 8.
        ridge (float): Penalty on the squared coefficients. Defaults to 1.0.
    """

    history: float | None = None
    bin_size: float | None = None
    recent_spikes: int | None = 2
    covariates_1: tuple[np.ndarray, np.ndarray] | None = None
    covariates_2: tuple[np.ndarray, np.ndarray] | None = None
    lag_dependent: bool = True
    n_basis: int = 8
    ridge: float = 1.0


class GLMFit(NamedTuple):
    """Fitted point-process GLM of one spike train (see ``fit_glm``).

    Attributes:
        start (float): Start of the analysis window.
        bin_size (float): Width of the time bins, adjusted so that they tile
            the window.
        baseline (float): Log intensity per bin without history or
            covariates.
        history (np.ndarray): ``(k, n_lags)`` log gain of the intensity at
            each lag (in bins, starting at 1) after the most recent spike
            (row 0), the one before it (row 1), and so on. A single row
            shared by all past spikes when ``recent_spikes`` is None.
        recent_spikes (int | None): As passed to ``fit_glm``.
        basis (np.ndarray): ``(n_lags, n_basis)`` raised cosines.
        drive (np.ndarray): ``(n_bins, n_bands)`` contribution of the
            covariates to the log intensity. The last column applies when no
            spike occurred within the history; the others are weighted by
            ``basis`` at the lag of the last spike. One column when the
            covariate effect does not depend on the lag.
        intensity (np.ndarray): Fitted expected count of every bin given the
            observed past.
        rescaled (np.ndarray): Time-rescaled ISIs, uniform on [0, 1] if the
            model is right.
        ks_statistic (float): Kolmogorov-Smirnov distance of ``rescaled``
            from the uniform distribution (nan with fewer than two spikes).
        ks_pvalue (float): Its p-value. It is too large rather than too
            small, because the model was fitted to the same spikes. A good
            value shows that the ISIs are described well, not that the
            covariates are complete or enter in the right shape.
        n_spikes (int): Number of observed spikes.
    """

    start: float
    bin_size: float
    baseline: float
    history: np.ndarray
    recent_spikes: int | None
    basis: np.ndarray
    drive: np.ndarray
    intensity: np.ndarray
    rescaled: np.ndarray
    ks_statistic: float
    ks_pvalue: float
    n_spikes: int

    @property
    def max_spikes(self) -> int:
        """Spike count at which a simulated train counts as run away."""
        return 3 * self.n_spikes + 200


def _raised_cosines(n_lags: int, n_basis: int) -> np.ndarray:
    """Raised cosines on log lag that sum to 1 at every lag ``1..n_lags``."""
    x = np.log(np.arange(1, n_lags + 1) + 1.0)
    centers = np.linspace(x[0], x[-1], n_basis)
    phase = (x[:, None] - centers) / (centers[1] - centers[0])
    basis = 0.5 * (1.0 + np.cos(np.pi * np.clip(phase, -1.0, 1.0)))
    basis[basis < 1e-12] = 0.0
    return basis


def _covariate_matrix(covariates, start, stop, mids):
    """Interpolate ``(times, values)`` to the bins and standardize."""
    if covariates is None:
        return np.zeros((mids.size, 0))
    times = np.asarray(covariates[0], dtype=np.float64).ravel()
    values = np.asarray(covariates[1], dtype=np.float64)
    if values.ndim == 1:
        values = values[:, None]
    if values.ndim != 2 or values.shape[0] != times.size or times.size < 2:
        raise ValueError(
            "Covariates must be (times, values) with at least two sample "
            "times and values of shape (n_times,) or (n_times, n_covariates)."
        )
    if not (np.isfinite(times).all() and np.isfinite(values).all()):
        raise ValueError(
            "Covariate times and values must be finite. For a rate passed as "
            "its logarithm, add a small constant first."
        )
    if not (np.diff(times) > 0).all():
        raise ValueError("Covariate times must be strictly increasing.")
    if times[0] > start or times[-1] < stop:
        raise ValueError("Covariate times must cover [start, stop].")
    out = np.column_stack([np.interp(mids, times, col) for col in values.T])
    out -= out.mean(axis=0)
    scale = out.std(axis=0)
    return out / np.where(scale > 0, scale, 1.0)


def fit_glm(
    spk_times: np.ndarray,
    start: float,
    stop: float,
    history: float,
    bin_size: float | None = None,
    recent_spikes: int | None = 2,
    covariates: tuple[np.ndarray, np.ndarray] | None = None,
    lag_dependent: bool = True,
    n_basis: int = 8,
    ridge: float = 1.0,
) -> GLMFit:
    """Fit a point-process GLM to one spike train.

    Args:
        spk_times (np.ndarray): Spike times within ``[start, stop]``.
        start (float): Start of the analysis window.
        stop (float): End of the analysis window.
        history (float): How far back past spikes affect the intensity, in
            the unit of the spike times. Should cover the refractory period
            and the ISIs within bursts. ``0`` fits no history.
        bin_size (float | None): Width of the time bins; should be shorter
            than the shortest ISI, since a bin holds at most one spike.
            ``None`` uses ``history / 100``.
        recent_spikes (int | None): Number of most recent spikes that affect
            the intensity, each with its own history filter. ``None`` is the
            published model, in which all spikes within ``history`` add up
            through one shared filter.
        covariates (tuple[np.ndarray, np.ndarray] | None): ``(times,
            values)`` with strictly increasing times covering the window and
            values of shape ``(n_times,)`` or ``(n_times, n_covariates)``;
            interpolated linearly and standardized. They act on the *log*
            intensity, so pass the logarithm of a rate.
        lag_dependent (bool): Let the covariate effects vary with the time
            since the last spike. ``False`` is the published model, in which
            they are the same at all times.
        n_basis (int): Number of raised cosines per history filter.
        ridge (float): Penalty on the squared coefficients (not on the
            baseline). Keeps filters finite at lags that never occur, such
            as the refractory period.

    Returns:
        GLMFit: The fitted model, including its goodness of fit.
    """
    times = np.sort(np.asarray(spk_times, dtype=np.float64).ravel())
    start, stop = float(start), float(stop)
    if not (np.isfinite(start) and np.isfinite(stop) and stop > start):
        raise ValueError("stop must be greater than start, and both finite.")
    if times.size == 0:
        raise ValueError("The GLM needs at least one spike.")
    if not (times[0] >= start and times[-1] <= stop):
        raise ValueError("Spike times must be finite and lie within [start, stop].")
    if not (np.isfinite(history) and history >= 0):
        raise ValueError("The GLM history must be finite and >= 0.")
    if bin_size is None:
        if history == 0:
            raise ValueError("The GLM needs bin_size when history is 0.")
        bin_size = history / 100
    if not (np.isfinite(bin_size) and 0 < bin_size <= stop - start):
        raise ValueError(
            "The GLM bin_size must be positive and no longer than the window."
        )
    if recent_spikes is not None and recent_spikes < 1:
        raise ValueError("recent_spikes must be at least 1, or None for all.")
    if n_basis < 2:
        raise ValueError("The GLM needs n_basis >= 2.")
    if not (np.isfinite(ridge) and ridge > 0):
        raise ValueError("The GLM ridge must be positive and finite.")

    n_bins = max(int(round((stop - start) / bin_size)), 1)
    bin_size = (stop - start) / n_bins
    n_lags = int(round(history / bin_size))
    if history > 0 and n_lags < n_basis:
        raise ValueError(
            "The GLM history must span at least n_basis bins; use a smaller "
            "bin_size or n_basis."
        )
    basis = (
        _raised_cosines(n_lags, n_basis) if n_lags else np.zeros((0, n_basis))
    )
    bins = np.minimum((times - start) / bin_size, n_bins - 1).astype(np.int64)
    bins = np.unique(bins)
    mids = start + (np.arange(n_bins) + 0.5) * bin_size
    cov = _covariate_matrix(covariates, start, stop, mids)

    n_filters = 1 if recent_spikes is None else int(recent_spikes)
    n_bands = n_basis + 1 if lag_dependent and n_lags else 1
    n_hist = n_filters * n_basis
    n_coef = 1 + n_hist + n_bands * cov.shape[1]
    penalty = np.full(n_coef, float(ridge))
    penalty[0] = 0.0
    coef = np.zeros(n_coef)
    # one spike in every bin has no finite baseline
    coef[0] = np.log(-np.log1p(-min(bins.size / n_bins, 1 - 0.5 / n_bins)))

    intensity = np.empty(n_bins)
    args = (bins, basis, n_filters, recent_spikes is None, cov, n_bands, intensity)

    def evaluate(b):
        ll, grad, info = _glm_pass(b, *args)
        return (
            ll - 0.5 * np.sum(penalty * b * b),
            grad - penalty * b,
            info + np.diag(penalty),
        )

    value, grad, info = evaluate(coef)
    for _ in range(_MAX_ITER):
        step = np.linalg.solve(info, grad)
        if grad @ step < 1e-6:  # twice the expected gain in log likelihood
            break
        scale = 1.0
        while True:
            trial = coef + scale * step
            new = evaluate(trial)
            if new[0] >= value or scale < 1e-8:
                break
            scale *= 0.5
        if new[0] < value:
            evaluate(coef)  # restore the intensity of the accepted fit
            break
        coef, (value, grad, info) = trial, new
    else:
        raise RuntimeError("The GLM fit did not converge; try a larger ridge.")

    filters = coef[1 : 1 + n_hist].reshape(n_filters, n_basis) @ basis.T
    weights = coef[1 + n_hist :].reshape(n_bands, cov.shape[1])
    rescaled = _rescaled_isis(intensity, bins)
    ks = stats.kstest(rescaled, "uniform") if rescaled.size else None
    return GLMFit(
        start=start,
        bin_size=bin_size,
        baseline=float(coef[0]),
        history=np.ascontiguousarray(filters),
        recent_spikes=recent_spikes,
        basis=basis,
        drive=np.ascontiguousarray(cov @ weights.T),
        intensity=intensity,
        rescaled=rescaled,
        ks_statistic=float(ks.statistic) if ks else np.nan,
        ks_pvalue=float(ks.pvalue) if ks else np.nan,
        n_spikes=times.size,
    )


def _rescaled_isis(intensity: np.ndarray, bins: np.ndarray) -> np.ndarray:
    """Time-rescaled ISIs mapped to [0, 1] (Brown et al. 2002).

    Within the bin of a spike, its position is drawn from the model
    (Haslinger, Pipa & Brown 2010); without that the test rejects correct
    models whose intensity per bin is not small. The draw uses a fixed seed.
    """
    total = np.concatenate([[0.0], np.cumsum(intensity)])
    before = total[bins[1:]] - total[bins[:-1] + 1]
    u = np.random.default_rng(0).random(bins.size - 1)
    within = -np.log1p(u * np.expm1(-intensity[bins[1:]]))
    return -np.expm1(-(before + within))


def simulate_glm(
    fit: GLMFit, rows: int, rng: int | np.random.Generator | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Simulate spike trains from a fitted GLM.

    Every train starts without history. Trains without any spike are
    redrawn, since statistics of an empty train are undefined.

    Args:
        fit (GLMFit): The fitted model.
        rows (int): Number of trains.
        rng (int | np.random.Generator | None): Seed or generator.

    Returns:
        tuple[np.ndarray, np.ndarray]: ``(rows, n)`` matrix of sorted spike
        times and the number of valid entries per row; the rest is padding.

    Raises:
        RuntimeError: If a train runs away (``fit.max_spikes`` reached).
    """
    rng = np.random.default_rng(rng)
    quiet = np.exp(np.minimum(fit.baseline + fit.drive[:, -1], _MAX_ETA))
    quiet = np.concatenate([[0.0], np.cumsum(quiet)])

    def draw(n_rows):
        # one seed per row keeps the result independent of the thread count
        seeds = rng.integers(0, 2**32, size=n_rows)
        mat, counts = _simulate_kernel(
            seeds, fit.baseline, fit.history, fit.recent_spikes is None,
            fit.basis, fit.drive, quiet, fit.max_spikes,
        )
        if counts.max() >= fit.max_spikes:
            advice = (
                "use recent_spikes=2, which bounds the self-excitation"
                if fit.recent_spikes is None
                else "check the covariates for extreme values or increase ridge"
            )
            raise RuntimeError(
                "The GLM simulation ran away: a surrogate reached "
                f"{fit.max_spikes} spikes where {fit.n_spikes} were observed. "
                f"The fitted model is unstable; {advice}."
            )
        return mat, counts

    mat, counts = draw(int(rows))
    for _ in range(_MAX_EMPTY_REDRAWS):
        empty = np.flatnonzero(counts == 0)
        if not empty.size:
            break
        mat[empty], counts[empty] = draw(empty.size)
    else:
        raise RuntimeError(
            "Could not draw non-empty surrogate trains; the firing rate is "
            "too low for the analysis window."
        )
    mat = mat[:, : counts.max()] * fit.bin_size + fit.start
    return mat, counts


@njit(cache=True)
def _glm_pass(coef, bins, basis, n_filters, shared, cov, n_bands, intensity):
    """Log likelihood, gradient and expected information; fills ``intensity``.

    Coefficients: baseline, ``n_filters`` blocks of history weights, then
    ``n_bands`` blocks of covariate weights (the last one for no recent
    spike).
    """
    n_lags, n_basis = basis.shape
    n_cov = cov.shape[1]
    n_hist = n_filters * n_basis
    n_coef = coef.size
    grad = np.zeros(n_coef)
    info = np.zeros((n_coef, n_coef))
    hist = np.zeros(n_hist)
    idx = np.zeros(n_coef, dtype=np.int64)
    val = np.ones(n_coef)
    loglik = 0.0
    past = 0  # number of spikes before bin t
    skip_to = 0
    for t in range(intensity.size):
        if t < skip_to:
            continue
        # nonzero regressors of this bin, in ascending coefficient order
        n = 1
        lag = t - bins[past - 1] - 1 if past > 0 else n_lags
        if lag >= n_lags and n_cov == 0:
            # only the baseline is active until the next spike
            skip_to = bins[past] if past < bins.size else intensity.size
            same = skip_to - t
            if same > 0:
                mu = np.exp(min(max(coef[0], _MIN_ETA), _MAX_ETA))
                intensity[t:skip_to] = mu
                loglik -= same * mu
                grad[0] -= same * mu
                info[0, 0] += same * mu * mu / np.expm1(mu)
                continue
        if lag < n_lags:
            hist[:] = 0.0
            for r in range(past):
                back = t - bins[past - 1 - r] - 1
                if back >= n_lags or (not shared and r >= n_filters):
                    break
                offset = 0 if shared else r * n_basis
                for k in range(n_basis):
                    hist[offset + k] += basis[back, k]
            for k in range(n_hist):
                if hist[k] != 0.0:
                    idx[n], val[n] = 1 + k, hist[k]
                    n += 1
        recent = lag < n_lags and n_bands > 1
        for band in range(n_bands - 1 if recent else 1):
            weight = basis[lag, band] if recent else 1.0
            if weight == 0.0:
                continue
            offset = 1 + n_hist + (band if recent else n_bands - 1) * n_cov
            for c in range(n_cov):
                if cov[t, c] != 0.0:
                    idx[n], val[n] = offset + c, weight * cov[t, c]
                    n += 1

        eta = 0.0
        for i in range(n):
            eta += coef[idx[i]] * val[i]
        mu = np.exp(min(max(eta, _MIN_ETA), _MAX_ETA))
        intensity[t] = mu
        ratio = mu / np.expm1(mu)  # mu * exp(-mu) / P(spike)
        if past < bins.size and bins[past] == t:
            loglik += np.log(-np.expm1(-mu))
            slope = ratio
            past += 1
        else:
            loglik -= mu
            slope = -mu
        for i in range(n):
            grad[idx[i]] += slope * val[i]
            scaled = mu * ratio * val[i]
            for j in range(i + 1):
                info[idx[i], idx[j]] += scaled * val[j]
    for i in range(n_coef):
        for j in range(i):
            info[j, i] = info[i, j]
    return loglik, grad, info


@njit(cache=True, parallel=True)
def _simulate_kernel(
    seeds, baseline, history, shared, basis, drive, quiet, max_spikes
):
    """Simulate one train per seed, in units of bins.

    A spike occurs when the summed intensity since the last one exceeds a
    unit exponential, at the matching position within the bin. ``quiet`` is
    the summed intensity without recent spikes, which allows a direct jump to
    the next spike once the history has passed.
    """
    rows = seeds.size
    n_bins = drive.shape[0]
    n_filters, n_lags = history.shape
    n_bands = drive.shape[1]
    out = np.zeros((rows, max_spikes))
    counts = np.zeros(rows, dtype=np.int64)
    for row in prange(rows):  # ty: ignore[not-iterable]
        np.random.seed(seeds[row])
        n = 0
        t = 0
        left = np.random.exponential()
        while t < n_bins and n < max_spikes:
            lag = t - int(out[row, n - 1]) - 1 if n > 0 else n_lags
            if lag >= n_lags:
                hit = np.searchsorted(quiet, quiet[t] + left) - 1
                if hit >= n_bins:
                    break
                hit = max(hit, t)
                mu = quiet[hit + 1] - quiet[hit]
                left -= quiet[hit] - quiet[t]
                t = hit
            else:
                eta = baseline
                for r in range(n):
                    back = t - int(out[row, n - 1 - r]) - 1
                    if back >= n_lags or (not shared and r >= n_filters):
                        break
                    eta += history[0 if shared else r, back]
                if n_bands > 1:
                    for band in range(n_bands - 1):
                        eta += basis[lag, band] * drive[t, band]
                else:
                    eta += drive[t, 0]
                mu = np.exp(min(eta, _MAX_ETA))
                if left > mu:
                    left -= mu
                    t += 1
                    continue
            # keep the spike inside its bin whatever the rounding
            out[row, n] = t + min(max(left / mu, 0.0), 1.0 - 1e-6)
            n += 1
            left = np.random.exponential()
            t += 1
        counts[row] = n
    return out, counts
