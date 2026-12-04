"""Attribute failures to unresolved dependencies in an offline trajectory."""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict, deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from itertools import groupby, pairwise
from math import fsum
from typing import Literal

from pydantic import Field

from ._core import Model, canonical, sha256
from .trajectory import ToolCall, ToolResult, Trajectory, Turn

AttributionCategory = Literal[
    "malformed_tool_args",
    "tool_execution_error",
    "unpaired_tool_call",
    "repeated_error_loop",
    "retry_exhaustion",
    "policy_or_guard_block",
    "downstream_cascade",
    "unknown",
]
CausalRelation = Literal[
    "call_to_result", "error_to_retry", "error_to_cascade", "arg_or_artifact_flow"
]


class CausalEdge(Model):
    source_turn: int = Field(ge=0)
    target_turn: int = Field(ge=0)
    call_id: str | None = None
    relation: CausalRelation


class TurnBlame(Model):
    turn_index: int = Field(ge=0)
    role: str
    blame_score: float = Field(ge=0.0, le=1.0)
    category: AttributionCategory
    is_root_cause: bool = False
    evidence: tuple[str, ...] = ()


class CounterfactualPrefix(Model):
    repair_turn_index: int | None = None
    preserved_prefix_turns: int = Field(ge=0)
    wasted_turns_after_root: int = Field(ge=0)
    wasted_tokens_after_root: int = Field(ge=0)
    search_probes: int = Field(default=0, ge=0)
    monotonic_verified: bool = True


class AttributionReport(Model):
    schema_version: str = "1.3.0"
    trajectory_id: str
    failed: bool
    root_cause_turn: int | None = None
    root_cause_category: AttributionCategory | None = None
    blames: tuple[TurnBlame, ...] = ()
    causal_edges: tuple[CausalEdge, ...] = ()
    counterfactual: CounterfactualPrefix
    report_sha256: str


class CorpusAttributionSummary(Model):
    schema_version: str = "1.3.0"
    total_trajectories: int = Field(ge=0)
    failed_trajectories: int = Field(ge=0)
    category_counts: dict[str, int] = Field(default_factory=dict)
    mean_wasted_turns: float = Field(ge=0.0)
    mean_wasted_tokens: float = Field(ge=0.0)
    mean_preserved_prefix_ratio: float = Field(ge=0.0, le=1.0)
    summary_sha256: str


def sha256_canonical(value: object) -> str:
    return sha256(canonical(value))


_DENIALS = (
    "policy denied",
    "blocked by guard",
    "permission denied",
    "sandbox denied",
    "budget exceeded",
    "budget blocked",
    "circuit breaker open",
    "guardrail block",
    "guardrail denied",
    "guardrail triggered",
    "policy block",
    "guard block",
    "blocked by policy",
    "sandbox block",
    "policy violation",
)


def _words(text: str) -> str:
    return text.casefold().replace("_", " ").replace("-", " ")


def _denied(text: str) -> bool:
    words = _words(text)
    return any(marker in words for marker in (*_DENIALS, "guardrail", "circuit breaker"))


def _metadata_block(value: object) -> bool:
    if isinstance(value, dict):
        for key, item in value.items():
            name = _words(str(key))
            state = _words(item) if isinstance(item, str) else item
            if any(marker in name for marker in _DENIALS) and (
                state is True or state in ("true", "denied", "blocked")
            ):
                return True
            if name in (
                "policy",
                "guard",
                "guardrail",
                "sandbox",
                "status",
                "outcome",
            ) and state in ("denied", "blocked"):
                return True
            if _metadata_block(item):
                return True
    if isinstance(value, (list, tuple)):
        return any(_metadata_block(item) for item in value)
    if isinstance(value, str):
        words = _words(value)
        return words in ("guardrail", "circuit breaker") or any(m in words for m in _DENIALS)
    return False


@dataclass
class _Attempt:
    start: int
    call: ToolCall
    epoch: int  # Number of successes observed for this tool at invocation.
    response: tuple[int, ToolResult] | None = None

    def succeeded(self) -> bool:
        return (
            self.response is not None
            and not self.response[1].is_error
            and not self.call.malformed_arguments
        )


@dataclass
class _TurnNode:
    turn: Turn
    attempts: list[_Attempt] = field(default_factory=list)
    parents: set[int] = field(default_factory=set)
    findings: dict[AttributionCategory, list[str]] = field(default_factory=dict)

    def note(self, category: AttributionCategory, evidence: str) -> None:
        self.findings.setdefault(category, []).append(evidence)


_PRIORITY: tuple[AttributionCategory, ...] = (
    "malformed_tool_args",
    "policy_or_guard_block",
    "repeated_error_loop",
    "retry_exhaustion",
    "unpaired_tool_call",
    "tool_execution_error",
    "downstream_cascade",
    "unknown",
)


class CausalGraph:
    """Forward-only turn graph. Each result consumes one prior call occurrence."""

    def __init__(self, turns: tuple[Turn, ...]) -> None:
        self.nodes = [_TurnNode(turn) for turn in turns]
        self.edges: set[CausalEdge] = set()
        self._tracked_edges: list[tuple[CausalEdge, tuple[int, ...]]] = []
        self.by_tool: dict[str, list[_Attempt]] = defaultdict(list)
        self._active_by_turn: dict[int, list[_Attempt]] = defaultdict(list)
        pending: dict[str, deque[_Attempt]] = defaultdict(deque)
        last_error: dict[str, tuple[int, _Attempt]] = {}
        successes: Counter[str] = Counter()
        for i, node in enumerate(self.nodes):
            for result in node.turn.tool_results:
                if not pending[result.call_id]:
                    node.note("unpaired_tool_call", f"No pending call for result {result.call_id}")
                    continue
                attempt = pending[result.call_id].popleft()
                attempt.response = (i, result)
                name = attempt.call.name
                self._record_edge(
                    attempt.start, i, "call_to_result", result.call_id, owners=(id(attempt),)
                )
                if attempt.succeeded():
                    successes[name] += 1
                    last_error.pop(name, None)
                else:
                    last_error[name] = (i, attempt)
            for call in node.turn.tool_calls:
                attempt = _Attempt(i, call, successes[call.name])
                node.attempts.append(attempt)
                self.by_tool[call.name].append(attempt)
                pending[call.call_id].append(attempt)
                if call.name in last_error:
                    err_turn, err_attempt = last_error[call.name]
                    self._record_edge(
                        err_turn,
                        i,
                        "error_to_retry",
                        call.call_id,
                        owners=(id(err_attempt), id(attempt)),
                    )

    def _record_edge(
        self,
        source: int,
        target: int,
        relation: CausalRelation,
        call_id: str | None = None,
        *,
        owners: tuple[int, ...] = (),
    ) -> None:
        if source < target:
            edge = CausalEdge(
                source_turn=source, target_turn=target, relation=relation, call_id=call_id
            )
            self._tracked_edges.append((edge, owners))

    def _rebuild_edges(self, pruned_ids: set[int]) -> None:
        self.edges.clear()
        for node in self.nodes:
            node.parents.clear()
        for edge, owners in self._tracked_edges:
            if any(owner in pruned_ids for owner in owners):
                continue
            self.edges.add(edge)
            self.nodes[edge.target_turn].parents.add(edge.source_turn)

    def link(
        self, source: int, target: int, relation: CausalRelation, call_id: str | None = None
    ) -> None:
        if source < target:
            self.nodes[target].parents.add(source)
            self.edges.add(
                CausalEdge(
                    source_turn=source, target_turn=target, relation=relation, call_id=call_id
                )
            )

    def _artifact_edges(self, pruned_ids: set[int]) -> None:
        # Index unresolved error tokens once; only a later failing invocation can consume one.
        producers: dict[str, set[int]] = defaultdict(set)
        active_error_results: dict[int, list[ToolResult]] = defaultdict(list)
        for attempts in self.by_tool.values():
            for attempt in attempts:
                if id(attempt) in pruned_ids or attempt.response is None:
                    continue
                end, result = attempt.response
                if result.is_error:
                    active_error_results[end].append(result)
        for i, node in enumerate(self.nodes):
            for attempt in node.attempts:
                if id(attempt) in pruned_ids or attempt.succeeded() or not producers:
                    continue
                text = json.dumps(attempt.call.arguments, ensure_ascii=False)
                tokens = re.findall(r"\w+", text.casefold())
                sources = {s for token in tokens for s in producers.get(token, ())}
                for source in sources:
                    self.link(source, i, "arg_or_artifact_flow", attempt.call.call_id)
            for result in active_error_results.get(i, ()):
                for token in re.findall(r"\w+", result.content.casefold()):
                    producers[token].add(i)

    def diagnose(self, threshold: int, keep_history: bool) -> set[int]:
        """Select unresolved occurrences before projecting their evidence onto turns."""
        active: list[_Attempt] = []
        historical: list[_Attempt] = []
        repaired_malformed: set[int] = set()
        repaired_tools_min_start: dict[str, int] = {}
        for name, attempts in self.by_tool.items():
            latest_success = -1
            has_later_success = False
            # Parallel calls on the same turn cannot be retries of each other.
            for _, batch in groupby(reversed(attempts), key=lambda a: a.start):
                next_success = latest_success
                next_has_success = has_later_success
                for a in batch:
                    if a.response is None:
                        if a.call.malformed_arguments and has_later_success:
                            repaired_malformed.add(id(a))
                        active.append(a)
                    elif a.succeeded():
                        next_success = max(next_success, a.response[0])
                        next_has_success = True
                    elif not a.response[1].is_error and a.call.malformed_arguments:
                        # Malformed-only fault occurs at invocation; any later same-tool success repairs it.
                        if has_later_success:
                            historical.append(a)
                            repaired_tools_min_start[name] = min(
                                repaired_tools_min_start.get(name, a.start), a.start
                            )
                        else:
                            active.append(a)
                    elif a.response[0] < latest_success:
                        historical.append(a)
                        repaired_tools_min_start[name] = min(
                            repaired_tools_min_start.get(name, a.start), a.start
                        )
                    else:
                        active.append(a)
                latest_success = next_success
                has_later_success = next_has_success

        reinstated = False
        if keep_history and not active and not any(n.findings for n in self.nodes):
            active = historical
            reinstated = True

        pruned_ids: set[int] = set()
        if not reinstated and historical:
            pruned_ids.update(id(a) for a in historical)
            for name, min_start in repaired_tools_min_start.items():
                for a in self.by_tool[name]:
                    if a.succeeded() and a.start > min_start:
                        pruned_ids.add(id(a))

        self._rebuild_edges(pruned_ids)
        self._artifact_edges(pruned_ids)

        involved: set[int] = set()
        failures: dict[tuple[str, int], list[_Attempt]] = defaultdict(list)
        self._active_by_turn.clear()
        for a in sorted(active, key=lambda a: a.start):
            involved.add(a.start)
            self._active_by_turn[a.start].append(a)
            if a.call.malformed_arguments and id(a) not in repaired_malformed:
                self.nodes[a.start].note(
                    "malformed_tool_args", f"Malformed arguments: {a.call.call_id}"
                )
            if a.response is None:
                self.nodes[a.start].note("unpaired_tool_call", f"Missing result: {a.call.call_id}")
                continue
            end, result = a.response
            self._active_by_turn[end].append(a)
            if result.is_error:
                involved.add(end)
                category: AttributionCategory = (
                    "policy_or_guard_block" if _denied(result.content) else "tool_execution_error"
                )
                self.nodes[end].note(category, f"{result.call_id}: {result.content}")
            if result.is_error or (a.call.malformed_arguments and id(a) not in repaired_malformed):
                failures[a.call.name, a.epoch].append(a)

        for (name, _), group in failures.items():
            if len(group) < threshold:
                continue
            signatures: dict[str, list[_Attempt]] = defaultdict(list)
            for a in group:
                signatures[canonical(a.call.arguments)].append(a)
            loops = [same for same in signatures.values() if len(same) >= threshold]
            if loops:
                for same in loops:
                    self.nodes[same[0].start].note(
                        "repeated_error_loop", f"{len(same)} identical failing calls to {name}"
                    )
            else:
                self.nodes[group[0].start].note(
                    "retry_exhaustion", f"{len(group)} failing attempts on {name}"
                )
        return involved

    def blame(self, involved: set[int]) -> tuple[TurnBlame, ...]:
        diagnosed = {i for i, node in enumerate(self.nodes) if node.findings}
        if not diagnosed:
            return ()
        # Project paths through neutral invocations onto the diagnosed turns.
        # Keep every incoming branch when two failed operations feed a third.
        frontier: dict[int, set[int]] = {}
        causes: dict[int, set[int]] = {}
        for i in sorted(involved | diagnosed):
            upstream = {a for p in self.nodes[i].parents for a in frontier.get(p, ())}
            if i in diagnosed:
                causes[i] = upstream
                for source in upstream:
                    self.link(source, i, "error_to_cascade")
                frontier[i] = {i}
            else:
                frontier[i] = upstream

        sinks = diagnosed.difference(p for sources in causes.values() for p in sources)
        origins: set[int] = set()
        visited: set[int] = set()
        pending = list(sinks)
        while pending:
            i = pending.pop()
            if i in visited:
                continue
            visited.add(i)
            if causes[i]:
                pending.extend(causes[i])
            else:
                origins.add(i)
        root = min(origins)
        # Distinguish in-flight parallel siblings (invoked at or before root) from
        # sequential later failures invoked strictly after the root failure occurred.
        sequential_cascades: set[int] = set()
        for j in sorted(origins - {root}):
            attempts = self._active_by_turn.get(j, ())
            is_concurrent_sibling = any(a.start <= root for a in attempts)
            if not is_concurrent_sibling:
                self.link(root, j, "error_to_cascade")
                causes[j].add(root)
                sequential_cascades.add(j)
        origins -= sequential_cascades

        distances = {i: int(i != root) for i in origins}
        for i in sorted(diagnosed - origins):
            distances[i] = 1 + min(distances[p] for p in causes[i])
        weights = {i: 0.5**d for i, d in distances.items()}
        total = fsum(weights.values())
        blames = []
        for i, weight in weights.items():
            node = self.nodes[i]
            reason = next(c for c in _PRIORITY if c in node.findings)
            blames.append(
                TurnBlame(
                    turn_index=i,
                    role=node.turn.role,
                    blame_score=weight / total,
                    category=reason if i in origins else "downstream_cascade",
                    is_root_cause=i == root,
                    evidence=tuple(msg for messages in node.findings.values() for msg in messages),
                )
            )
        return tuple(sorted(blames, key=lambda b: (-b.blame_score, b.turn_index)))


def _prefix(
    turns: tuple[Turn, ...], root: int | None, probes: int = 0, verified: bool = True
) -> CounterfactualPrefix:
    after = () if root is None else turns[root + 1 :]
    return CounterfactualPrefix(
        repair_turn_index=root,
        preserved_prefix_turns=len(turns) if root is None else root,
        wasted_turns_after_root=len(after),
        wasted_tokens_after_root=sum(t.input_tokens + t.output_tokens for t in after),
        search_probes=probes,
        monotonic_verified=verified,
    )


def attribute_trajectory_failure(
    trajectory: Trajectory, *, failure_turn: int | None = None, loop_threshold: int = 3
) -> AttributionReport:
    if loop_threshold < 2:
        raise ValueError("loop_threshold must be at least 2")
    turns = trajectory.turns
    if failure_turn is not None:
        if not 0 <= failure_turn < len(turns):
            raise ValueError("failure_turn outside trajectory")
        turns = turns[: failure_turn + 1]

    graph = CausalGraph(turns)
    declared = any(trajectory.metadata.get(key) == "failed" for key in ("status", "outcome"))
    blocked = _metadata_block(trajectory.metadata)
    if blocked and turns:
        graph.nodes[-1].note("policy_or_guard_block", "Trajectory metadata records a denial")
    involved = graph.diagnose(loop_threshold, keep_history=declared or failure_turn is not None)
    if declared and turns and not any(node.findings for node in graph.nodes):
        graph.nodes[-1].note("unknown", "Trajectory metadata records failure")
    blames = graph.blame(involved)
    root = blames[0].turn_index if blames else None
    reason: AttributionCategory | None = None
    if blames:
        reason = blames[0].category
    elif blocked:
        reason = "policy_or_guard_block"
    elif declared:
        reason = "unknown"
    report = AttributionReport(
        trajectory_id=trajectory.trajectory_id,
        failed=reason is not None,
        root_cause_turn=root,
        root_cause_category=reason,
        blames=blames,
        causal_edges=tuple(
            sorted(
                graph.edges,
                key=lambda e: (e.source_turn, e.target_turn, e.relation, e.call_id or ""),
            )
        ),
        counterfactual=_prefix(turns, root),
        report_sha256="",
    )
    digest = sha256_canonical(report.model_dump(mode="json", exclude={"report_sha256"}))
    return report.model_copy(update={"report_sha256": digest})


def locate_minimal_counterfactual_prefix(
    trajectory: Trajectory, *, predicate: Callable[[Trajectory], bool] | None = None
) -> CounterfactualPrefix:
    """Bisect prefix lengths and audit the monotonicity of the observed samples."""
    if predicate is None:
        return attribute_trajectory_failure(trajectory).counterfactual
    turns = trajectory.turns
    size = len(turns)
    if not size:
        return _prefix(turns, None)
    observed = {size: predicate(trajectory)}
    if observed[size]:
        return _prefix(turns, None, 1)

    def healthy(length: int) -> bool:
        if length not in observed:
            observed[length] = predicate(trajectory.model_copy(update={"turns": turns[:length]}))
        return observed[length]

    lo, hi = 0, size
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if healthy(mid):
            lo = mid
        else:
            hi = mid

    # Bisection alone always produces ordered samples, even across a recovery.
    # In a large window check its beginning and bisect the largest unsampled gaps.
    audit: Sequence[int]
    if size <= 16:
        audit = range(1, size)
    else:
        gaps = sorted(pairwise(sorted({0, *observed})), key=lambda g: g[1] - g[0], reverse=True)
        candidates = [1]
        candidates.extend((left + right) // 2 for left, right in gaps if right - left > 1)
        audit = list(dict.fromkeys(i for i in candidates if i not in observed))[:2]
    for length in audit:
        if healthy(length) != (length < hi):
            earliest = next(k for k in range(1, size + 1) if not healthy(k))
            return _prefix(turns, earliest - 1, len(observed), False)
    return _prefix(turns, hi - 1, len(observed))


def summarize_failure_attributions(
    reports: Sequence[AttributionReport],
) -> CorpusAttributionSummary:
    failed = [r for r in reports if r.failed]
    counts = Counter(r.root_cause_category for r in failed if r.root_cause_category is not None)
    prefixes = [r.counterfactual for r in failed]
    ratios = []
    for p in prefixes:
        size = (
            p.preserved_prefix_turns
            + int(p.repair_turn_index is not None)
            + p.wasted_turns_after_root
        )
        ratios.append(p.preserved_prefix_turns / size if size else 1.0)
    number = len(failed)
    summary = CorpusAttributionSummary(
        total_trajectories=len(reports),
        failed_trajectories=number,
        category_counts=dict(sorted(counts.items())),
        mean_wasted_turns=round(sum(p.wasted_turns_after_root for p in prefixes) / number, 6)
        if number
        else 0.0,
        mean_wasted_tokens=round(sum(p.wasted_tokens_after_root for p in prefixes) / number, 6)
        if number
        else 0.0,
        mean_preserved_prefix_ratio=round(fsum(ratios) / number, 6) if number else 1.0,
        summary_sha256="",
    )
    digest = sha256_canonical(summary.model_dump(mode="json", exclude={"summary_sha256"}))
    return summary.model_copy(update={"summary_sha256": digest})
