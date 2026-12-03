"""Single-pass JSONL auditing and deterministic, ordered extension rules."""

from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import nullcontext
from pathlib import Path

from ._core import Model, jsonl_rows
from .mcp_verifier import ContractViolation, MCPInvocation, MCPToolSpec
from .trajectory import (
    _FORMATS,
    IntegrityViolation,
    Trajectory,
    _trajectory_from_row,
    verify_trajectory_integrity,
)

TrajectoryRule = Callable[[Trajectory], Sequence[IntegrityViolation]]
MCPInvocationRule = Callable[[MCPToolSpec, MCPInvocation], Sequence[ContractViolation]]


class RuleRegistry:
    def __init__(self) -> None:
        self.trajectory_rules: list[TrajectoryRule] = []
        self.invocation_rules: list[MCPInvocationRule] = []

    def register_trajectory_rule(self, rule: TrajectoryRule) -> None:
        self.trajectory_rules.append(rule)

    def register_invocation_rule(self, rule: MCPInvocationRule) -> None:
        self.invocation_rules.append(rule)


class StreamAuditSummary(Model):
    passed: bool
    total_trajectories: int
    failed_trajectories: int
    total_violations: int
    violation_histogram: dict[str, int]
    sample_violations: tuple[IntegrityViolation, ...]


def iter_trajectory_jsonl(
    path_or_stream: str | Path | Iterable[str],
    *,
    format: str = "auto",
) -> Iterator[Trajectory]:
    if format != "auto" and format not in _FORMATS:
        raise ValueError(f"unknown trajectory format {format!r}")
    name = Path(path_or_stream).name if isinstance(path_or_stream, (str, Path)) else "stream"
    with (
        Path(path_or_stream).open(encoding="utf-8-sig")
        if isinstance(path_or_stream, (str, Path))
        else nullcontext(path_or_stream)
    ) as lines:
        for number, row in jsonl_rows(lines, name):
            try:
                yield _trajectory_from_row(row, number, None if format == "auto" else format)
            except (ValueError, TypeError, KeyError, AttributeError) as exc:
                raise ValueError(f"{name} line {number}: invalid trajectory ({exc})") from exc


def stream_audit_jsonl(
    path_or_stream: str | Path | Iterable[str],
    *,
    format: str = "auto",
    max_tool_output_chars: int = 65536,
    registry: RuleRegistry | None = None,
    max_sample_violations: int = 10,
) -> StreamAuditSummary:
    """Count every finding. After 256 distinct codes, pool new codes under __other__."""
    if max_sample_violations < 0 or max_tool_output_chars < 0:
        raise ValueError("audit limits must be nonnegative")
    counts: Counter[str] = Counter()
    samples: list[IntegrityViolation] = []
    total = failed = violations = 0
    for trajectory in iter_trajectory_jsonl(path_or_stream, format=format):
        report = verify_trajectory_integrity(
            trajectory, max_tool_output_chars=max_tool_output_chars, registry=registry
        )
        total += 1
        failed += not report.passed
        violations += len(report.violations)
        for issue in report.violations:
            key = issue.code if issue.code in counts or len(counts) < 256 else "__other__"
            counts[key] += 1
            if len(samples) < max_sample_violations:
                samples.append(issue)
    return StreamAuditSummary(
        passed=failed == 0,
        total_trajectories=total,
        failed_trajectories=failed,
        total_violations=violations,
        violation_histogram=dict(counts),
        sample_violations=tuple(samples),
    )
