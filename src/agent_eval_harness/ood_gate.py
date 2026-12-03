"""Group leakage detection and manifest-bound, paired slice evaluation."""

import math
import random
from collections import defaultdict
from collections.abc import Mapping, Sequence
from statistics import fmean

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
    bootstrap_resamples: int = Field(default=1000, ge=1)
    seed: int = 20261203
    confidence: float = Field(default=0.95, gt=0, lt=1)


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
        "candidate": [r.model_dump() for r in rows],
        "config": config.model_dump(),
        "baseline": None if base is None else [r.model_dump() for r in base],
        "splits": None
        if splits is None
        else {k: sorted((r.model_dump() for r in v), key=canonical) for k, v in splits.items()},
    }
    failures = []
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
    return OODGateReport(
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
