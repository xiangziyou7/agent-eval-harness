"""Exact reliability estimates for repeated trials, macro-averaged over tasks."""

from collections import defaultdict
from collections.abc import Iterable, Sequence
from math import comb, sqrt
from pathlib import Path
from statistics import fmean
from typing import Annotated, Self

from pydantic import Field, model_validator

from ._core import Model, jsonl

_Probability = Annotated[float, Field(ge=0, le=1)]


class TrialRecord(Model):
    task_id: str = Field(min_length=1)
    trial_index: int = Field(ge=0)
    slice_name: str = Field(min_length=1)
    passed: bool
    score: float | None = None
    latency_ms: float | None = Field(default=None, ge=0)
    tokens: int | None = Field(default=None, ge=0)
    cost_usd: float | None = Field(default=None, ge=0)
    error_kind: str | None = None


class TaskReliability(Model):
    task_id: str
    slice_name: str
    num_trials: int
    num_passed: int
    pass_rate: float
    flaky: bool
    pass_at_k: dict[int, float]
    pass_hat_k: dict[int, float]
    wilson_low: float
    wilson_high: float


class SliceReliability(Model):
    slice_name: str
    task_count: int
    total_trials: int
    flaky_tasks: int
    mean_pass_rate: float
    pass_at_k: dict[int, float]
    pass_hat_k: dict[int, float]


class ReliabilityGateConfig(Model):
    ks: tuple[int, ...] = (1, 3, 5)
    min_pass_hat_k: dict[int, _Probability] = Field(default_factory=dict)
    max_flaky_rate: _Probability | None = None
    max_pass_hat_drop: _Probability | None = None

    @model_validator(mode="after")
    def check_ks(self) -> Self:
        if not self.ks or min(self.ks) < 1 or len(set(self.ks)) != len(self.ks):
            raise ValueError("ks must contain distinct positive integers")
        if self.min_pass_hat_k.keys() - set(self.ks):
            raise ValueError("each threshold requires a matching k")
        return self


class ReliabilityReport(Model):
    passed: bool
    ks: tuple[int, ...]
    task_count: int
    total_trials: int
    flaky_task_count: int
    flaky_rate: float
    overall_pass_at_k: dict[int, float]
    overall_pass_hat_k: dict[int, float]
    slices: tuple[SliceReliability, ...]
    tasks: tuple[TaskReliability, ...]
    baseline_overall_pass_hat_k: dict[int, float] | None = None
    failure_reasons: tuple[str, ...] = ()


def _sample_count(n: int, c: int, k: int) -> int:
    if any(type(v) is not int for v in (n, c, k)) or not (0 <= c <= n and 1 <= k <= n):
        raise ValueError("require integers with 0 <= c <= n and 1 <= k <= n")
    return comb(n, k)


def unbiased_pass_at_k(n: int, c: int, k: int) -> float:
    """Probability that at least one of k draws without replacement passes."""
    total = _sample_count(n, c, k)
    return (total - comb(n - c, k)) / total


def unbiased_pass_hat_k(n: int, c: int, k: int) -> float:
    """Probability that all k draws without replacement pass."""
    total = _sample_count(n, c, k)
    return comb(c, k) / total


def _tasks(records: Iterable[TrialRecord], ks: tuple[int, ...]) -> tuple[TaskReliability, ...]:
    groups: dict[str, list[TrialRecord]] = defaultdict(list)
    for row in records:
        groups[row.task_id].append(row)
    if not groups:
        raise ValueError("empty trial dataset")
    result = []
    z = 1.959963984540054
    for task, trials in sorted(groups.items()):
        n = len(trials)
        if len({r.trial_index for r in trials}) != n:
            raise ValueError(f"duplicate trial index for {task}")
        if any(r.slice_name != trials[0].slice_name for r in trials):
            raise ValueError(f"inconsistent slice for {task}")
        if n < max(ks):
            raise ValueError(f"{task} has {n} trials, requires at least {max(ks)}")
        c = sum(r.passed for r in trials)
        rate = c / n
        center = c + z * z / 2
        radius = z * sqrt(c * (1 - rate) + z * z / 4)
        result.append(
            TaskReliability(
                task_id=task,
                slice_name=trials[0].slice_name,
                num_trials=n,
                num_passed=c,
                pass_rate=rate,
                flaky=0 < c < n,
                pass_at_k={k: unbiased_pass_at_k(n, c, k) for k in ks},
                pass_hat_k={k: unbiased_pass_hat_k(n, c, k) for k in ks},
                wilson_low=0.0 if c == 0 else (center - radius) / (n + z * z),
                wilson_high=1.0 if c == n else (center + radius) / (n + z * z),
            )
        )
    return tuple(result)


def _aggregate(
    name: str, tasks: Sequence[TaskReliability], ks: tuple[int, ...]
) -> SliceReliability:
    return SliceReliability(
        slice_name=name,
        task_count=len(tasks),
        total_trials=sum(t.num_trials for t in tasks),
        flaky_tasks=sum(t.flaky for t in tasks),
        mean_pass_rate=fmean(t.pass_rate for t in tasks),
        pass_at_k={k: fmean(t.pass_at_k[k] for t in tasks) for k in ks},
        pass_hat_k={k: fmean(t.pass_hat_k[k] for t in tasks) for k in ks},
    )


def evaluate_reliability(
    records: Iterable[TrialRecord],
    *,
    baseline: Iterable[TrialRecord] | None = None,
    config: ReliabilityGateConfig | None = None,
) -> ReliabilityReport:
    cfg = config or ReliabilityGateConfig()
    tasks = _tasks(records, cfg.ks)
    overall = _aggregate("", tasks, cfg.ks)
    flaky_rate = overall.flaky_tasks / len(tasks)
    reasons = [
        f"min_pass_hat_k[{k}]"
        for k, floor in sorted(cfg.min_pass_hat_k.items())
        if overall.pass_hat_k[k] < floor
    ]
    if cfg.max_flaky_rate is not None and flaky_rate > cfg.max_flaky_rate:
        reasons.append("max_flaky_rate")
    base_hat = None
    if baseline is not None:
        base = _tasks(baseline, cfg.ks)
        if [(t.task_id, t.slice_name) for t in base] != [(t.task_id, t.slice_name) for t in tasks]:
            raise ValueError("baseline and candidate must have identical tasks and slices")
        base_hat = _aggregate("", base, cfg.ks).pass_hat_k
        if cfg.max_pass_hat_drop is not None:
            reasons.extend(
                f"max_pass_hat_drop[{k}]"
                for k in cfg.ks
                if overall.pass_hat_k[k] + cfg.max_pass_hat_drop < base_hat[k]
            )
    elif cfg.max_pass_hat_drop is not None:
        raise ValueError("max_pass_hat_drop requires a baseline")
    groups: dict[str, list[TaskReliability]] = defaultdict(list)
    for task in tasks:
        groups[task.slice_name].append(task)
    return ReliabilityReport(
        passed=not reasons,
        ks=cfg.ks,
        task_count=len(tasks),
        total_trials=overall.total_trials,
        flaky_task_count=overall.flaky_tasks,
        flaky_rate=flaky_rate,
        overall_pass_at_k=overall.pass_at_k,
        overall_pass_hat_k=overall.pass_hat_k,
        slices=tuple(_aggregate(name, group, cfg.ks) for name, group in sorted(groups.items())),
        tasks=tasks,
        baseline_overall_pass_hat_k=base_hat,
        failure_reasons=tuple(reasons),
    )


def load_trial_records_jsonl(path: str | Path) -> tuple[TrialRecord, ...]:
    return tuple(TrialRecord.model_validate(row) for _, row in jsonl(Path(path)))
