"""Group leakage detection and manifest-bound, paired slice evaluation."""

import math
import random
from collections import defaultdict
from collections.abc import Mapping, Sequence
from statistics import fmean, stdev
from typing import Literal

from pydantic import Field

from ._core import Model, canonical, sha256


class EvalRecord(Model):
    sample_id: str = Field(min_length=1)
    group_id: str = Field(min_length=1)
    slice_name: str = Field(min_length=1)
    score: float
    passed: bool
    latency_ms: float = Field(default=0.0, ge=0)
    tokens: int = Field(default=0, ge=0)
    cost_usd: float | None = Field(default=None, ge=0)


class SplitLeakageReport(Model):
    passed: bool
    overlapping_groups: tuple[str, ...]
    details: dict[str, list[str]]


class BootstrapCI(Model):
    mean: float
    lower: float
    upper: float
    seed: int
    resamples: int
    confidence: float


class SliceResult(Model):
    slice_name: str
    count: int
    baseline_mean: float | None
    candidate_mean: float
    delta: float | None
    ci: BootstrapCI
    passed: bool
    failure_reasons: tuple[str, ...]


class OODGateConfig(Model):
    min_global_score: float = 0.90
    min_slice_score: float = 0.85
    max_slice_regression: float = Field(default=0.01, ge=0)
    max_latency_ratio: float | None = Field(default=None, gt=0)
    max_p95_latency_ratio: float | None = Field(default=None, gt=0)
    max_mean_token_ratio: float | None = Field(default=None, gt=0)
    max_mean_cost_ratio: float | None = Field(default=None, gt=0)
    max_p_value: float | None = Field(default=None, ge=0, le=1)
    bootstrap_resamples: int = Field(default=1000, ge=1)
    seed: int = 20261203
    confidence: float = Field(default=0.95, gt=0, lt=1)


class ParetoMetrics(Model):
    p50_latency_ms: float | None
    p95_latency_ms: float | None
    mean_tokens: float | None
    mean_cost_usd: float | None


class ParetoSummary(Model):
    candidate: ParetoMetrics
    baseline: ParetoMetrics | None
    p50_latency_ratio: float | None
    p95_latency_ratio: float | None
    mean_token_ratio: float | None
    mean_cost_ratio: float | None
    latency_delta_ci: BootstrapCI | None
    token_delta_ci: BootstrapCI | None
    classification: Literal[
        "strict_win", "quality_up_cost_up", "efficiency_win", "neutral", "regression"
    ]


class PairedSignificanceReport(Model):
    n_pairs: int
    observed_mean_delta: float
    exact_or_mc: Literal["exact", "monte_carlo"]
    n_permutations: int
    two_sided_p_value: float
    one_sided_improvement_p_value: float
    cohens_d: float
    std_delta: float
    mde_80_power: float | None
    statistically_significant: bool


def compute_paired_significance(
    baseline_scores: Sequence[float],
    candidate_scores: Sequence[float],
    *,
    alpha: float = 0.05,
    max_exact_n: int = 12,
    n_permutations: int = 5000,
    seed: int = 0,
) -> PairedSignificanceReport:
    """Test paired candidate-minus-baseline differences under independent sign flips."""
    n = len(baseline_scores)
    if not n or n != len(candidate_scores):
        raise ValueError("expected equally sized, nonempty paired samples")
    if not 0 < alpha < 1 or max_exact_n < 0 or n_permutations < 1:
        raise ValueError("invalid permutation parameters")
    deltas = [float(c - b) for b, c in zip(baseline_scores, candidate_scores, strict=True)]
    if not all(map(math.isfinite, deltas)):
        raise ValueError("expected finite paired differences")
    mean = fmean(deltas)
    sd = stdev(deltas) if n >= 2 else 0.0
    exact = n <= max_exact_n
    count = (1 << n) if exact else n_permutations
    two = improvement = 1.0
    if sd:
        # Use a common power-of-two denominator so summation order cannot break ties.
        ratios = [d.as_integer_ratio() for d in deltas]
        denom = max(q for _, q in ratios)
        units = [p * (denom // q) for p, q in ratios]
        observed = sum(units)
        rng = random.Random(seed)
        masks = range(count) if exact else (rng.getrandbits(n) for _ in range(count))
        extreme = improving = 0
        for mask in masks:
            flipped = observed - 2 * sum(v for i, v in enumerate(units) if mask & (1 << i))
            extreme += abs(flipped) >= abs(observed)
            improving += flipped >= observed
        correction = int(not exact)
        two = (extreme + correction) / (count + correction)
        improvement = (improving + correction) / (count + correction)
    return PairedSignificanceReport(
        n_pairs=n,
        observed_mean_delta=mean,
        exact_or_mc="exact" if exact else "monte_carlo",
        n_permutations=count,
        two_sided_p_value=two,
        one_sided_improvement_p_value=improvement,
        cohens_d=mean / sd if sd else 0.0,
        std_delta=sd,
        mde_80_power=2.8016 * sd / math.sqrt(n) if n >= 2 else None,
        statistically_significant=two <= alpha,
    )


class OODGateReport(Model):
    passed: bool
    global_baseline: float | None
    global_candidate: float
    global_delta: float | None
    global_delta_ci: BootstrapCI | None
    slice_results: tuple[SliceResult, ...]
    leakage: SplitLeakageReport | None
    manifest_sha256: str
    failure_reasons: tuple[str, ...]
    pareto: ParetoSummary | None = None
    significance: PairedSignificanceReport | None = None


OODGateResult = OODGateReport


def check_group_leakage(splits: Mapping[str, Sequence[EvalRecord]]) -> SplitLeakageReport:
    membership: dict[str, set[str]] = defaultdict(set)
    for name, rows in splits.items():
        for row in rows:
            membership[row.group_id].add(name)
    details = {g: sorted(names) for g, names in sorted(membership.items()) if len(names) > 1}
    return SplitLeakageReport(
        passed=not details, overlapping_groups=tuple(details), details=details
    )


def deterministic_bootstrap_ci(
    values: Sequence[float], *, seed: int, resamples: int = 1000, confidence: float = 0.95
) -> BootstrapCI:
    if not values or not all(map(math.isfinite, values)):
        raise ValueError("bootstrap requires finite observations")
    if resamples < 1 or not 0 < confidence < 1:
        raise ValueError("invalid bootstrap parameters")
    rng = random.Random(seed)
    draws = sorted(fmean(rng.choices(values, k=len(values))) for _ in range(resamples))

    def percentile(p: float) -> float:
        pos = (len(draws) - 1) * p
        lo, hi = math.floor(pos), math.ceil(pos)
        return draws[lo] + (draws[hi] - draws[lo]) * (pos - lo)

    tail = (1 - confidence) / 2
    return BootstrapCI(
        mean=fmean(values),
        lower=percentile(tail),
        upper=percentile(1 - tail),
        seed=seed,
        resamples=resamples,
        confidence=confidence,
    )


def _key(row: EvalRecord) -> tuple[str, str]:
    return row.sample_id, row.slice_name


def _ordered(rows: Sequence[EvalRecord]) -> list[EvalRecord]:
    if len({_key(r) for r in rows}) != len(rows):
        raise ValueError("duplicate (sample_id, slice_name)")
    return sorted(rows, key=_key)


def _metrics(rows: Sequence[EvalRecord]) -> ParetoMetrics:
    latency = sorted(r.latency_ms for r in rows if "latency_ms" in r.model_fields_set)
    complete = len(latency) == len(rows)
    costs = [r.cost_usd for r in rows if r.cost_usd is not None]
    return ParetoMetrics(
        p50_latency_ms=latency[(len(rows) - 1) // 2] if complete else None,
        p95_latency_ms=latency[(95 * len(rows) - 1) // 100] if complete else None,
        mean_tokens=fmean(r.tokens for r in rows)
        if all("tokens" in r.model_fields_set for r in rows)
        else None,
        mean_cost_usd=fmean(costs) if len(costs) == len(rows) else None,
    )


def _pareto(
    rows: Sequence[EvalRecord],
    base: Sequence[EvalRecord] | None,
    config: OODGateConfig,
    failures: list[str],
    quality_delta: float | None,
) -> ParetoSummary | None:
    candidate = _metrics(rows)
    baseline = None if base is None else _metrics(base)
    increased = decreased = comparable = False

    def compare(
        metric: str, value: float | None, reference: float | None, limit: float | None
    ) -> float | None:
        nonlocal increased, decreased, comparable
        if value is None or reference is None:
            if limit is not None:
                raise ValueError(f"{metric} requires complete baseline and candidate measurements")
            return None
        comparable = True
        increased |= value > reference
        decreased |= value < reference
        ratio = value / reference if reference else (1.0 if value == 0 else None)
        if ratio is not None and not math.isfinite(ratio):
            ratio = None
        if limit is not None and (ratio is None or ratio > limit):
            failures.append(metric)
        return ratio

    median_latency = compare(
        "p50_latency_ratio",
        candidate.p50_latency_ms,
        baseline.p50_latency_ms if baseline else None,
        None,
    )
    latency = compare(
        "max_p95_latency_ratio",
        candidate.p95_latency_ms,
        baseline.p95_latency_ms if baseline else None,
        config.max_p95_latency_ratio,
    )
    tokens = compare(
        "max_mean_token_ratio",
        candidate.mean_tokens,
        baseline.mean_tokens if baseline else None,
        config.max_mean_token_ratio,
    )
    cost = compare(
        "max_mean_cost_ratio",
        candidate.mean_cost_usd,
        baseline.mean_cost_usd if baseline else None,
        config.max_mean_cost_ratio,
    )
    if not any(
        r.cost_usd is not None or r.model_fields_set.intersection({"latency_ms", "tokens"})
        for group in (rows, base or ())
        for r in group
    ):
        return None

    def interval(values: list[float]) -> BootstrapCI:
        return deterministic_bootstrap_ci(
            values, seed=config.seed, resamples=config.bootstrap_resamples
        )

    category: Literal["strict_win", "quality_up_cost_up", "efficiency_win", "neutral", "regression"]
    if quality_delta is None or not comparable:
        category = "neutral"
    elif quality_delta > 0:
        category = "quality_up_cost_up" if increased else "strict_win"
    elif quality_delta < 0 or increased:
        category = "regression"
    else:
        category = "efficiency_win" if decreased else "neutral"
    return ParetoSummary(
        candidate=candidate,
        baseline=baseline,
        p50_latency_ratio=median_latency,
        p95_latency_ratio=latency,
        mean_token_ratio=tokens,
        mean_cost_ratio=cost,
        classification=category,
        latency_delta_ci=interval([r.latency_ms - b.latency_ms for r, b in zip(rows, base)])
        if base
        and baseline
        and baseline.p95_latency_ms is not None
        and candidate.p95_latency_ms is not None
        else None,
        token_delta_ci=interval([r.tokens - b.tokens for r, b in zip(rows, base)])
        if base
        and baseline
        and baseline.mean_tokens is not None
        and candidate.mean_tokens is not None
        else None,
    )


_DEFAULT_CONFIG = OODGateConfig()


def evaluate_ood_gate(
    candidate: Sequence[EvalRecord],
    *,
    baseline: Sequence[EvalRecord] | None = None,
    splits_for_leakage_check: Mapping[str, Sequence[EvalRecord]] | None = None,
    config: OODGateConfig = _DEFAULT_CONFIG,
) -> OODGateReport:
    rows = _ordered(candidate)
    if not rows:
        raise ValueError("candidate dataset is empty")
    base = _ordered(baseline) if baseline is not None else None
    if base is not None and [(_key(r), r.group_id) for r in base] != [
        (_key(r), r.group_id) for r in rows
    ]:
        raise ValueError(
            "baseline and candidate must have identical sample, slice and group identities"
        )
    if config.max_latency_ratio is not None and base is None:
        raise ValueError("latency ratio requires a baseline")

    def interval(values: list[float]) -> BootstrapCI:
        return deterministic_bootstrap_ci(
            values,
            seed=config.seed,
            confidence=config.confidence,
            resamples=config.bootstrap_resamples,
        )

    splits = splits_for_leakage_check
    leakage = check_group_leakage(splits) if splits is not None else None
    manifest = {
        "candidate": [r.model_dump(exclude_none=True) for r in rows],
        "config": config.model_dump(
            exclude={
                field
                for field in (
                    "max_p95_latency_ratio",
                    "max_mean_token_ratio",
                    "max_mean_cost_ratio",
                    "max_p_value",
                )
                if getattr(config, field) is None
            }
        ),
        "baseline": None if base is None else [r.model_dump(exclude_none=True) for r in base],
        "splits": None
        if splits is None
        else {
            k: sorted((r.model_dump(exclude_none=True) for r in v), key=canonical)
            for k, v in splits.items()
        },
    }
    failures = []
    significance = None
    if base is not None:
        significance = compute_paired_significance(
            [r.score for r in base], [r.score for r in rows], seed=config.seed
        )
    if config.max_p_value is not None:
        if significance is None:
            raise ValueError("max_p_value requires a paired baseline")
        if significance.one_sided_improvement_p_value > config.max_p_value:
            failures.append("max_p_value")
    mean = fmean(r.score for r in rows)
    if mean < config.min_global_score:
        failures.append("global_score")
    if leakage is not None and not leakage.passed:
        failures.append("group_leakage")
    groups: dict[str, list[int]] = defaultdict(list)
    for i, row in enumerate(rows):
        groups[row.slice_name].append(i)
    results = []
    deltas = [r.score - b.score for r, b in zip(rows, base)] if base is not None else []
    for name, indices in sorted(groups.items()):
        scores = [rows[i].score for i in indices]
        ci = interval([deltas[i] for i in indices] if base is not None else scores)
        reasons = []
        if fmean(scores) < config.min_slice_score:
            reasons.append("slice_score")
        if base is not None:
            if ci.mean < -config.max_slice_regression and not math.isclose(
                ci.mean, -config.max_slice_regression, abs_tol=1e-15
            ):
                reasons.append("slice_regression")
            if config.max_latency_ratio is not None and (
                fmean(rows[i].latency_ms for i in indices)
                > config.max_latency_ratio * fmean(base[i].latency_ms for i in indices)
            ):
                reasons.append("latency_ratio")
        results.append(
            SliceResult(
                slice_name=name,
                count=len(scores),
                candidate_mean=fmean(scores),
                baseline_mean=None if base is None else fmean(base[i].score for i in indices),
                delta=None if base is None else ci.mean,
                ci=ci,
                passed=not reasons,
                failure_reasons=tuple(reasons),
            )
        )
        failures.extend(f"{name}/{reason}" for reason in reasons)
    global_ci = interval(deltas) if base is not None else None
    pareto = _pareto(rows, base, config, failures, None if global_ci is None else global_ci.mean)
    return OODGateReport(
        significance=significance,
        pareto=pareto,
        passed=not failures,
        global_candidate=mean,
        global_baseline=None if base is None else fmean(b.score for b in base),
        global_delta=None if global_ci is None else global_ci.mean,
        global_delta_ci=global_ci,
        slice_results=tuple(results),
        leakage=leakage,
        manifest_sha256=sha256(canonical(manifest)),
        failure_reasons=tuple(failures),
    )


class OODGate:
    """Reuse a gate configuration across paired evaluations."""

    def __init__(self, config: OODGateConfig = _DEFAULT_CONFIG) -> None:
        self.config = config

    def evaluate(
        self,
        candidate: Sequence[EvalRecord],
        *,
        baseline: Sequence[EvalRecord] | None = None,
        splits_for_leakage_check: Mapping[str, Sequence[EvalRecord]] | None = None,
    ) -> OODGateResult:
        return evaluate_ood_gate(
            candidate,
            baseline=baseline,
            splits_for_leakage_check=splits_for_leakage_check,
            config=self.config,
        )


def render_markdown_report(report: OODGateReport) -> str:
    status = "PASS" if report.passed else "FAIL"
    lines = [
        f"# OOD gate ({status})",
        "",
        f"Manifest SHA-256 `{report.manifest_sha256}`",
        "",
        f"Global candidate mean {report.global_candidate:.6f}",
    ]
    if report.global_delta_ci:
        ci = report.global_delta_ci
        lines += [
            f"Paired global delta {ci.mean:+.6f} ({ci.confidence:.1%} CI {ci.lower:+.6f} to {ci.upper:+.6f})"
        ]
    label = "Paired delta CI" if report.global_delta_ci else "Candidate CI"
    if report.significance:
        sig = report.significance
        mde = "unavailable" if sig.mde_80_power is None else f"{sig.mde_80_power:.6g}"
        lines.append(
            f"Permutation ({sig.exact_or_mc}, n={sig.n_pairs}): two-sided p "
            f"{sig.two_sided_p_value:.6g}, improvement p {sig.one_sided_improvement_p_value:.6g}, "
            f"80% power MDE {mde}"
        )
    lines += ["", f"| Slice | Samples | Candidate | {label} | Result |", "|---|---:|---:|---|---|"]
    for s in report.slice_results:
        name = s.slice_name.replace("|", "\\|").replace("\n", " ")
        lines.append(
            f"| {name} | {s.count} | {s.candidate_mean:.6f} | "
            f"{s.ci.lower:.6f} to {s.ci.upper:.6f} | {'PASS' if s.passed else 'FAIL'} |"
        )
    if report.failure_reasons:
        lines += ["", "Failure reasons", "", *("- " + r for r in report.failure_reasons)]
    return "\n".join(lines) + "\n"
