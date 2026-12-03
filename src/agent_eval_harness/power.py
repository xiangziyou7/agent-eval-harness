"""Normal-approximation power for independent arms and matched evaluation prompts."""

from collections.abc import Sequence
from math import ceil, erf, erfc, exp, expm1, hypot, isclose, isfinite, log1p, sqrt
from statistics import NormalDist, fmean, variance
from typing import Self

from pydantic import Field, model_validator

from ._core import Model


class PowerPlanRequest(Model):
    baseline_rate: float
    min_detectable_effect: float = Field(gt=0)
    alpha: float = Field(default=0.05, gt=0, lt=1)
    target_power: float = Field(default=0.80, gt=0, lt=1)
    two_sided: bool = True
    paired_correlation: float = Field(default=0.0, ge=-1, le=1)
    pass_k: int = Field(default=1, ge=1)
    baseline_sd: float | None = Field(default=None, gt=0)
    candidate_sd: float | None = Field(default=None, gt=0)

    @model_validator(mode="after")
    def validate_design(self) -> Self:
        if self.target_power <= self.alpha:
            raise ValueError("target_power must exceed alpha")
        if (self.baseline_sd is None) != (self.candidate_sd is None):
            raise ValueError("supply both arm standard deviations for a mean comparison")
        if self.baseline_sd is None:
            if not self.min_detectable_effect <= self.baseline_rate <= 1:
                raise ValueError("baseline and regressed single-trial rates must lie in [0, 1]")
        elif self.pass_k != 1:
            raise ValueError("pass_k applies only to proportions")
        return self


class PowerPlanReport(Model):
    request: PowerPlanRequest
    required_samples_per_arm: int = Field(ge=1)
    achieved_power: float = Field(ge=0, le=1)
    min_detectable_effect_at_n: float = Field(ge=0)
    z_alpha: float
    z_beta: float
    warning_flags: tuple[str, ...]
    recommendation: str


class GatePowerReport(Model):
    baseline_samples: int
    candidate_samples: int
    paired: bool
    alpha: float
    observed_difference: float
    effect_evaluated: float
    standard_error: float
    achieved_power: float | None = Field(ge=0, le=1)
    target_power: float
    min_detectable_effect_at_n: float | None
    underpowered: bool
    warning_flags: tuple[str, ...]


def _cdf(z: float) -> float:
    if z < -1:
        return erfc(-z / sqrt(2)) / 2
    return (1 + erf(z / sqrt(2))) / 2


def _power(shift: float, critical: float, two_sided: bool) -> float:
    return min(1.0, _cdf(shift - critical) + (_cdf(-shift - critical) if two_sided else 0.0))


def _critical_values(alpha: float, target: float, two_sided: bool) -> tuple[float, float, float]:
    # NormalDist uses Wichura's AS 241. Invert the lower alpha tail directly.
    critical = -NormalDist().inv_cdf(alpha / (2 if two_sided else 1))
    beta = NormalDist().inv_cdf(target)
    upper = critical + beta
    if two_sided:
        lower = 0.0
        for _ in range(60):
            mid = (lower + upper) / 2
            if _power(mid, critical, True) >= target:
                upper = mid
            else:
                lower = mid
    return critical, beta, upper


def _pass_tails(rate: float, k: int) -> tuple[float, float]:
    # Compute both tails to retain precision near pass@k saturation.
    if rate == 1:
        return 1.0, 0.0
    log_miss = k * log1p(-rate)
    return -expm1(log_miss), exp(log_miss)


def _design(request: PowerPlanRequest, drop: float) -> tuple[float, float]:
    """Return endpoint difference and SD of a difference for one observation per arm."""
    if request.baseline_sd is not None and request.candidate_sd is not None:
        a, b = request.baseline_sd, request.candidate_sd
        delta = drop
    else:
        base = request.baseline_rate
        other = base - drop
        k = request.pass_k
        if k == 1:
            a, b = sqrt(base * (1 - base)), sqrt(other * (1 - other))
            delta = drop
        else:
            p0, q0 = _pass_tails(base, k)
            p1, q1 = _pass_tails(other, k)
            a, b = sqrt(p0 * q0), sqrt(p1 * q1)
            delta = q1 if base == 1 else -q1 * expm1(-k * log1p(drop / (1 - base)))
    sd = hypot(a - b, sqrt(2 * (1 - request.paired_correlation)) * sqrt(a) * sqrt(b))
    return delta, sd


def plan_eval_sample_size(request: PowerPlanRequest) -> PowerPlanReport:
    """Find the first integer n meeting target power for the specified downward shift."""
    critical, beta, shift = _critical_values(request.alpha, request.target_power, request.two_sided)
    effect = request.min_detectable_effect
    delta, sd = _design(request, effect)
    if delta == 0:
        raise ValueError("pass_k saturates the endpoint at floating-point precision")
    ratio = (sd / delta) * shift
    if not isfinite(ratio) or ratio >= sqrt(2**53):
        raise ValueError("required sample count exceeds exact floating-point integer precision")
    n = max(1, ceil(ratio * ratio))

    def at(count: int, difference: float, dispersion: float) -> float:
        if dispersion == 0:
            return 1.0 if difference > 0 else request.alpha
        return _power(difference / dispersion * sqrt(count), critical, request.two_sided)

    while at(n, delta, sd) < request.target_power:
        n *= 2
    lower_n = 0
    while n - lower_n > 1:
        middle_n = (lower_n + n) // 2
        if at(middle_n, delta, sd) >= request.target_power:
            n = middle_n
        else:
            lower_n = middle_n
    flags = []
    if request.baseline_sd is None:
        # The correlation of two Bernoulli outcomes is constrained by their margins.
        p, q = request.baseline_rate, request.baseline_rate - effect
        pass_p, miss_p = _pass_tails(p, request.pass_k)
        pass_q, miss_q = _pass_tails(q, request.pass_k)
        scale = sqrt(miss_p * pass_p) * sqrt(miss_q * pass_q)
        cov = request.paired_correlation * scale
        bound = (
            min(pass_p * miss_q, pass_q * miss_p)
            if cov >= 0
            else min(pass_p * pass_q, miss_p * miss_q)
        )
        if abs(cov) > bound and not isclose(abs(cov), bound, rel_tol=1e-14):
            raise ValueError("paired_correlation is infeasible for the planned endpoint rates")
        if n * min(pass_p, pass_q, miss_p, miss_q) < 5:
            flags.append("sparse_expected_counts")
        lo, detectable = 0.0, effect
        for _ in range(60):
            mid = lo + (detectable - lo) / 2
            if at(n, *_design(request, mid)) >= request.target_power:
                detectable = mid
            else:
                lo = mid
    else:
        detectable = (sd / sqrt(n)) * shift
    if sd == 0:
        flags.append("degenerate_design_variance")
    unit = "matched prompt pairs" if request.paired_correlation else "observations per arm"
    return PowerPlanReport(
        request=request,
        required_samples_per_arm=n,
        achieved_power=at(n, delta, sd),
        min_detectable_effect_at_n=detectable,
        z_alpha=critical,
        z_beta=beta,
        warning_flags=tuple(flags),
        recommendation=f"Collect {n} {unit} for the specified effect.",
    )


def evaluate_gate_power(
    baseline_scores: Sequence[float],
    candidate_scores: Sequence[float],
    alpha: float = 0.05,
    *,
    paired: bool = False,
    min_detectable_effect: float | None = None,
    target_power: float = 0.8,
) -> GatePowerReport:
    """Estimate two-sided power using pilot variances and an optional prespecified effect."""
    if not 0 < alpha < target_power < 1:
        raise ValueError("require 0 < alpha < target_power < 1")
    if min_detectable_effect is not None and (
        not isfinite(min_detectable_effect) or min_detectable_effect <= 0
    ):
        raise ValueError("min_detectable_effect must be finite and positive")
    n, m = len(baseline_scores), len(candidate_scores)
    if min(n, m) < 2 or (paired and n != m):
        raise ValueError("need at least two scores per arm and equal sizes for aligned pairs")
    if not all(isfinite(x) for arm in (baseline_scores, candidate_scores) for x in arm):
        raise ValueError("scores must be finite")
    if paired:
        differences = [y - x for x, y in zip(baseline_scores, candidate_scores, strict=True)]
        diff = fmean(differences)
        se = sqrt(variance(differences) / n)
    else:
        diff = fmean(candidate_scores) - fmean(baseline_scores)
        se = hypot(sqrt(variance(baseline_scores) / n), sqrt(variance(candidate_scores) / m))
    effect = abs(diff) if min_detectable_effect is None else min_detectable_effect
    flags = ["observed_effect"] if min_detectable_effect is None else []
    critical, _, shift = _critical_values(alpha, target_power, True)
    if se == 0:
        flags.append("zero_pilot_variance")
        power = None
    else:
        power = _power(effect / se, critical, True)
    return GatePowerReport(
        baseline_samples=n,
        candidate_samples=m,
        paired=paired,
        alpha=alpha,
        observed_difference=diff,
        effect_evaluated=effect,
        standard_error=se,
        achieved_power=power,
        target_power=target_power,
        min_detectable_effect_at_n=shift * se if se else None,
        underpowered=power is None or power < target_power,
        warning_flags=tuple(flags),
    )
