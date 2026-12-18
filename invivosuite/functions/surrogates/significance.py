"""Monte-Carlo significance for surrogate null distributions.

Statistic- and null-agnostic: the add-one Monte-Carlo p-value
(``surrogate_p_value``) for a fixed-size null distribution, and the
sequential confidence-sequence (CSM) test (``sequential_mc_test``) that
draws surrogate statistic values chunk by chunk until the two-sided
decision is certified. Both only see statistic values, never spike trains.
"""

import math
import warnings
from typing import Literal, NamedTuple

import numpy as np
from scipy import stats

__all__ = [
    "CSMTail",
    "SignificanceResult",
    "csm_interval",
    "sequential_mc_test",
    "surrogate_p_value",
]


def surrogate_p_value(observed: float, dist: np.ndarray) -> float:
    """Two-sided Monte-Carlo p-value of ``observed`` against a null distribution.

    Uses the add-one correction (Phipson & Smyth 2010): each tail is estimated
    as ``(1 + count) / (reps + 1)``, so the p-value is never zero and the
    smallest attainable value is ``2 / (reps + 1)``.

    Non-finite surrogates (an unmeasurable statistic, e.g. a saturated STTC)
    belong to neither tail; counting them in ``reps`` would shrink both
    tails and make the test anti-conservative. They are dropped with a
    warning, so the null is conditioned on the statistic being defined.

    Args:
        observed (float): Observed statistic value.
        dist (np.ndarray): Null distribution of the statistic from surrogates.

    Returns:
        float: Two-sided p-value in ``(0, 1]``.

    Warns:
        UserWarning: If ``dist`` contains non-finite values.
    """
    dist = np.asarray(dist, dtype=np.float64).ravel()
    if not np.isfinite(observed):
        raise ValueError("observed must be finite.")
    finite = np.isfinite(dist)
    if not finite.all():
        n_bad = int(dist.size - np.count_nonzero(finite))
        warnings.warn(
            f"{n_bad} of {dist.size} surrogate values are non-finite "
            "(unmeasurable) and were excluded from the p-value.",
            UserWarning,
            stacklevel=2,
        )
        dist = dist[finite]
    if dist.size == 0:
        raise ValueError("dist must contain at least one finite surrogate value.")
    right = (np.count_nonzero(dist >= observed) + 1) / (dist.size + 1)
    left = (np.count_nonzero(dist <= observed) + 1) / (dist.size + 1)
    return float(min(1.0, 2.0 * min(left, right)))


class CSMTail:
    """One tail of a CSM sequential Monte-Carlo test.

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

    Attributes:
        state (str): "running", "reject" or "not_reject".
        tau_n, tau_s (int): Sample count and exceedance count at stopping.
    """

    def __init__(self, alpha: float, eps: float, min_reps: int = 1):
        self.alpha = float(alpha)
        self.log_eps = math.log(eps)
        self.min_reps = int(min_reps)
        self.n = 0
        self.s = 0
        self.state = "running"
        self.tau_n = 0
        self.tau_s = 0

    def update(self, indicators: np.ndarray) -> str | None:
        """Feed exceedance indicators; return the tail decision or None.

        The decision is taken at the first sample where the CSM stopping rule
        fires; later samples of the same chunk do not change it.
        """
        if self.state != "running" or indicators.size == 0:
            return None
        s = self.s + np.cumsum(np.asarray(indicators, dtype=np.int64))
        n = self.n + np.arange(1, indicators.size + 1, dtype=np.int64)
        with np.errstate(invalid="ignore", divide="ignore"):
            log_pmf = stats.binom.logpmf(s, n, self.alpha)
            fires = (n >= self.min_reps) & (
                np.log(n + 1.0) + log_pmf <= self.log_eps
            )
        if not fires.any():
            self.n = int(n[-1])
            self.s = int(s[-1])
            return None
        idx = int(np.argmax(fires))
        self.tau_n = int(n[idx])
        self.tau_s = int(s[idx])
        if self.tau_s < self.alpha * self.tau_n:
            self.state = "reject"
        else:
            self.state = "not_reject"
        return self.state


def csm_interval(n: int, s: int, eps: float) -> tuple[float, float]:
    """Endpoints of the CSM confidence interval ``{p : (n + 1) b(n, p, s) > eps}``.

    Robbins' (1970) confidence sequence for the true exceedance probability
    ``p`` given ``s`` exceedances in ``n`` draws; each member ``I_n`` of the
    sequence covers ``p`` with probability at least ``1 - eps``.
    """
    n = int(n)
    s = int(s)
    if n <= 0:  # no information: the interval is the whole unit interval
        return 0.0, 1.0
    log_target = math.log(eps) - math.log(n + 1.0)

    if s == 0:
        return 0.0, 1.0 - math.exp(log_target / n)
    if s == n:
        return math.exp(log_target / n), 1.0

    def log_b(p: float) -> float:
        with np.errstate(all="ignore"):
            value = float(stats.binom.logpmf(s, n, p))
        return value if np.isfinite(value) else -np.inf

    p0 = s / n
    if log_b(p0) <= log_target:  # defensive; unreachable for 0 < s < n < inf
        return 0.0, 1.0
    lower, upper = 0.0, p0
    for _ in range(100):  # lower root: log_b increases on (0, p0)
        mid = 0.5 * (lower + upper)
        if log_b(mid) < log_target:
            lower = mid
        else:
            upper = mid
    low = upper
    lower, upper = p0, 1.0
    for _ in range(100):  # upper root: log_b decreases on (p0, 1)
        mid = 0.5 * (lower + upper)
        if log_b(mid) > log_target:
            lower = mid
        else:
            upper = mid
    return low, lower


class SignificanceResult(NamedTuple):
    """Result of a sequential surrogate significance test.

    Attributes:
        p_value (float): Conventional two-sided add-one Monte-Carlo p-value
            (Phipson & Smyth 2010) computed from the drawn surrogates.
        ci_low (float): Lower end of the confidence interval for the
            exceedance probability of the smaller tail (the quantity the
            decision is based on). For a certified decision it is the
            deciding tail's interval at its stopping time, so it lies
            entirely below ("reject") or above ("fail_to_reject")
            ``alpha / 2``; for "inconclusive" it uses all drawn surrogates.
        ci_high (float): Upper end of that interval.
        decision (Literal["reject", "fail_to_reject", "inconclusive"]):
            "reject" = significant at ``alpha``; "fail_to_reject" = both tails
            certified above ``alpha / 2``; "inconclusive" = truncated at
            ``max_reps`` without a certified decision.
        reps (int): Number of surrogates that were drawn.
        tail (Literal["right", "left", "none"]): Which tail drove a "reject"
            decision ("right" = surrogates at least as large as the
            observation, "left" = at most as large; "none" otherwise).
        surrogates (np.ndarray): The drawn surrogate statistic values
            (length ``reps``).
    """

    p_value: float
    ci_low: float
    ci_high: float
    decision: Literal["reject", "fail_to_reject", "inconclusive"]
    reps: int
    tail: Literal["right", "left", "none"]
    surrogates: np.ndarray


def sequential_mc_test(
    observed: float,
    draw,
    alpha: float = 0.05,
    risk_eps: float = 0.05,
    max_reps: int = 10_000,
    min_reps: int = 100,
    chunk_reps: int = 128,
) -> SignificanceResult:
    """Sequential two-sided significance decision for a surrogate test.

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

    Args:
        observed (float): Observed statistic value (must be finite).
        draw (callable): ``draw(rows) -> np.ndarray`` returning ``rows`` new
            surrogate statistic values; it must consume its random source in a
            reproducible order for seeded reproducibility.
        alpha (float, optional): Significance threshold of the two-sided test.
            Pre-registered: changing it requires re-running. Defaults to 0.05.
        risk_eps (float, optional): Uniform bound on the resampling risk
            (probability of a decision differing from the exhaustive one).
            Defaults to 0.05.
        max_reps (int, optional): Truncation point; "inconclusive" beyond it.
            Defaults to 10000.
        min_reps (int, optional): Draws accumulated before any decision is
            checked (purely practical; the guarantee holds for any value).
            Defaults to 100.
        chunk_reps (int, optional): Surrogates drawn per vectorized chunk;
            larger values amortize overhead but delay stopping. Defaults to
            128.

    Returns:
        SignificanceResult: Named tuple with the add-one p-value of the
        drawn surrogates, a confidence interval for the smaller-tail
        exceedance probability, the certified decision, the number of draws,
        the tail that drove a "reject" decision and the surrogates themselves.
    """
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must lie in (0, 1).")
    if not 0.0 < risk_eps < 1.0:
        raise ValueError("risk_eps must lie in (0, 1).")
    if max_reps < 1:
        raise ValueError("max_reps must be at least 1.")
    if not 1 <= min_reps <= max_reps:
        raise ValueError("min_reps must satisfy 1 <= min_reps <= max_reps.")
    if chunk_reps < 1:
        raise ValueError("chunk_reps must be at least 1.")
    if not np.isfinite(observed):
        raise ValueError(
            "observed must be finite; the statistic is unmeasurable for this "
            "input, so no significance decision exists."
        )
    alpha_tail = alpha / 2.0
    eps_tail = risk_eps / 2.0
    tail_right = CSMTail(alpha_tail, eps_tail, min_reps)
    tail_left = CSMTail(alpha_tail, eps_tail, min_reps)
    chunks: list[np.ndarray] = []
    n_drawn = 0
    decision = "inconclusive"
    tail = "none"
    while n_drawn < max_reps:
        chunk = np.asarray(
            draw(min(chunk_reps, max_reps - n_drawn)), dtype=np.float64
        ).ravel()
        chunks.append(chunk)
        n_drawn += chunk.size
        # Unmeasurable (nan) surrogates are excluded from the exceedance
        # stream: the null is conditioned on the statistic being defined.
        valid = chunk[np.isfinite(chunk)]
        d_right = tail_right.update(valid >= observed)
        d_left = tail_left.update(valid <= observed)
        if d_right == "reject" or d_left == "reject":
            decision = "reject"
            if d_right == "reject" and (
                d_left != "reject"
                or tail_right.tau_s / tail_right.tau_n
                <= tail_left.tau_s / tail_left.tau_n
            ):
                tail = "right"
            else:
                tail = "left"
            break
        # Each tail reports its decision only in the chunk where it fires,
        # so "fail_to_reject" must be judged on the persistent states: the
        # two tails routinely certify in different chunks.
        if tail_right.state == "not_reject" and tail_left.state == "not_reject":
            decision = "fail_to_reject"
            break
    surrogates = (
        np.concatenate(chunks) if chunks else np.empty(0, dtype=np.float64)
    )
    finite = surrogates[np.isfinite(surrogates)]
    if finite.size == 0:
        raise ValueError(
            "Every surrogate was unmeasurable (non-finite); the null "
            "distribution is empty."
        )
    if finite.size < surrogates.size:
        warnings.warn(
            f"{surrogates.size - finite.size} of {surrogates.size} surrogate "
            "values are non-finite (unmeasurable) and were excluded from the "
            "test.",
            UserWarning,
            stacklevel=2,
        )
    p_value = surrogate_p_value(observed, finite)
    # Report the interval that certified the decision: the deciding tail's
    # confidence-sequence member at its stopping time, which excludes
    # alpha / 2 by construction. Recomputing it over all draws (including
    # those after the stop within the last chunk, or from a tail that
    # stopped earlier) can contradict the certified decision.
    if decision == "reject":
        decider = tail_right if tail == "right" else tail_left
        ci_low, ci_high = csm_interval(decider.tau_n, decider.tau_s, eps_tail)
    elif decision == "fail_to_reject":
        decider = min(
            (tail_right, tail_left), key=lambda t: t.tau_s / t.tau_n
        )
        ci_low, ci_high = csm_interval(decider.tau_n, decider.tau_s, eps_tail)
    else:
        s_min = min(
            int((finite >= observed).sum()), int((finite <= observed).sum())
        )
        ci_low, ci_high = csm_interval(finite.size, s_min, eps_tail)
    return SignificanceResult(
        float(p_value),
        float(ci_low),
        float(ci_high),
        decision,
        int(n_drawn),
        tail,
        surrogates,
    )