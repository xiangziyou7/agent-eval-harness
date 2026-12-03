"""Deterministic structural and resource checks for delegation forests."""

from collections import Counter, defaultdict
from collections.abc import Collection, Mapping, Sequence
from heapq import heapify, heappop, heappush
from math import fsum
from typing import Any, Literal

from pydantic import Field

from ._core import Model


class AgentSpan(Model):
    span_id: str = Field(min_length=1)
    agent_id: str = Field(min_length=1)
    parent_span_id: str | None = None
    delegated_from: str | None = None
    status: Literal["completed", "failed", "running", "cancelled"]
    tokens_used: int = Field(default=0, ge=0)
    cost_usd: float = Field(default=0.0, ge=0)
    tool_calls: int = Field(default=0, ge=0)
    latency_ms: float = Field(default=0.0, ge=0)
    allowed_delegatees: tuple[str, ...] | None = None
    handoff_returned: bool = True
    metadata: dict[str, Any] = Field(default_factory=dict)


class HandoffTreeBudget(Model):
    max_depth: int = Field(ge=0)
    max_total_tokens: int = Field(ge=0)
    max_total_cost_usd: float = Field(ge=0)
    max_total_tool_calls: int = Field(ge=0)
    max_fanout_per_span: int | None = Field(default=None, ge=0)


class HandoffDefect(Model):
    code: str
    severity: Literal["error", "warning"] = "error"
    span_id: str | None = None
    message: str
    details: dict[str, Any] = Field(default_factory=dict)


class HandoffAuditReport(Model):
    passed: bool
    root_span_ids: tuple[str, ...]
    max_observed_depth: int
    total_spans: int
    total_tokens: int
    total_cost_usd: float
    total_tool_calls: int
    topological_order: tuple[str, ...]
    defects: tuple[HandoffDefect, ...]
    per_agent_totals: dict[str, dict[str, int | float]]


class HandoffVerifier:
    def __init__(
        self,
        budget: HandoffTreeBudget | None = None,
        allowed_edges: Mapping[str, Collection[str]] | None = None,
    ) -> None:
        self.budget = budget
        self.allowed_edges = (
            None if allowed_edges is None else {k: frozenset(v) for k, v in allowed_edges.items()}
        )

    def verify(self, spans: Sequence[AgentSpan]) -> HandoffAuditReport:
        defects: list[HandoffDefect] = []

        def flag(code: str, sid: str | None, message: str, **details: Any) -> None:
            defects.append(HandoffDefect(code=code, span_id=sid, message=message, details=details))

        counts = Counter(s.span_id for s in spans)
        nodes = {s.span_id: s for s in spans if counts[s.span_id] == 1}
        for sid, count in sorted(counts.items()):
            if count > 1:
                flag("duplicate_span_id", sid, "Span ID is ambiguous", count=count)
        roots = sorted({s.span_id for s in spans if s.parent_span_id is None})
        if not roots:
            flag("missing_root_span", None, "No span declares itself a root")

        children: dict[str, list[str]] = defaultdict(list)
        for sid, span in sorted(nodes.items()):
            pid = span.parent_span_id
            if pid is None:
                continue
            if pid not in counts:
                flag("orphaned_child_span", sid, "Unknown parent span", parent=pid)
            parent = nodes.get(pid)
            if parent is None:
                continue
            children[pid].append(sid)
            if (
                self.allowed_edges is not None
                and span.agent_id not in self.allowed_edges.get(parent.agent_id, frozenset())
            ) or (
                parent.allowed_delegatees is not None
                and span.agent_id not in parent.allowed_delegatees
            ):
                flag("unauthorized_delegation", sid, "Delegation violates allowlist", parent=pid)
            if (span.status in ("completed", "failed") and not span.handoff_returned) or (
                span.status == "running" and parent.status == "completed"
            ):
                flag("unreturned_handoff", sid, "Child has not returned control", parent=pid)

        # Each node has at most one parent. Walking parent links identifies actual
        # cycle members, including cycles disconnected from every root.
        seen: set[str] = set()
        for sid in sorted(nodes):
            path: dict[str, int] = {}
            current: str | None = sid
            while current in nodes and current not in seen and current not in path:
                assert current is not None
                path[current] = len(path)
                current = nodes[current].parent_span_id
            if current is not None and current in path:
                cycle = sorted(list(path)[path[current] :])
                flag("delegation_cycle", cycle[0], "Parent links form a cycle", members=cycle)
            seen.update(path)

        ready = [sid for sid in roots if sid in nodes]
        heapify(ready)
        depth = dict.fromkeys(ready, 0)
        order = []
        budget = self.budget
        while ready:
            sid = heappop(ready)
            order.append(sid)
            for child in children.get(sid, []):
                depth[child] = depth[sid] + 1
                heappush(ready, child)
        if budget:
            for sid, level in depth.items():
                if level > budget.max_depth:
                    flag("max_depth_exceeded", sid, "Depth exceeds budget", depth=level)
            for sid, kids in children.items():
                if (
                    budget.max_fanout_per_span is not None
                    and len(kids) > budget.max_fanout_per_span
                ):
                    flag("max_fanout_exceeded", sid, "Fanout exceeds budget", fanout=len(kids))

        by_agent: dict[str, list[AgentSpan]] = defaultdict(list)
        for span in spans:
            by_agent[span.agent_id].append(span)
        totals = {
            agent: {
                "span_count": len(rows),
                "tokens_used": sum(s.tokens_used for s in rows),
                "tool_calls": sum(s.tool_calls for s in rows),
                "cost_usd": fsum(s.cost_usd for s in rows),
            }
            for agent, rows in sorted(by_agent.items())
        }
        tokens = sum(s.tokens_used for s in spans)
        cost = fsum(s.cost_usd for s in spans)
        calls = sum(s.tool_calls for s in spans)
        if budget:
            for code, observed, limit in (
                ("tree_token_budget_exceeded", tokens, budget.max_total_tokens),
                ("tree_cost_budget_exceeded", cost, budget.max_total_cost_usd),
                ("tree_tool_budget_exceeded", calls, budget.max_total_tool_calls),
            ):
                if observed > limit:
                    flag(code, None, "Tree total exceeds budget", observed=observed, limit=limit)
        return HandoffAuditReport(
            passed=not defects,
            root_span_ids=tuple(roots),
            max_observed_depth=max(depth.values(), default=0),
            total_spans=len(spans),
            total_tokens=tokens,
            total_cost_usd=cost,
            total_tool_calls=calls,
            topological_order=tuple(order),
            per_agent_totals=totals,
            defects=tuple(sorted(defects, key=lambda d: (d.code, d.span_id or ""))),
        )
