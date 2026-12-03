from itertools import permutations, product

import pytest
from pydantic import ValidationError

from agent_eval_harness import AgentSpan, HandoffTreeBudget, HandoffVerifier


def span(sid, parent=None, **fields):
    return AgentSpan(
        **(
            {"span_id": sid, "parent_span_id": parent, "agent_id": sid, "status": "completed"}
            | fields
        )
    )


@pytest.mark.parametrize("parents", list(product((None, "a", "b", "c", "unknown"), repeat=3)))
def test_all_three_span_forests_and_broken_components(parents):
    # Independent oracle: enumerate all legal linear extensions of the rooted subset.
    links = dict(zip("abc", parents, strict=True))
    roots = tuple(k for k, v in links.items() if v is None)
    cycles = set()
    depths = {}
    for sid in links:
        ancestor = sid
        path = []
        while ancestor in links and ancestor not in path:
            path.append(ancestor)
            ancestor = links[ancestor]
        if ancestor is None:
            depths[sid] = len(path) - 1
        elif ancestor in path:
            cycles.add(tuple(sorted(path[path.index(ancestor) :])))
    orders = [
        order
        for order in permutations(depths)
        if all(links[k] is None or order.index(links[k]) < order.index(k) for k in order)
    ]
    spans = [span(k, p) for k, p in links.items()]
    report = HandoffVerifier().verify(spans)
    assert report == HandoffVerifier().verify(spans[::-1])
    assert report.root_span_ids == roots
    assert report.topological_order == min(orders)
    assert report.max_observed_depth == max(depths.values(), default=0)
    assert {
        tuple(d.details["members"]) for d in report.defects if d.code == "delegation_cycle"
    } == cycles
    orphans = {k for k, p in links.items() if p == "unknown"}
    assert {d.span_id for d in report.defects if d.code == "orphaned_child_span"} == orphans
    assert any(d.code == "missing_root_span" for d in report.defects) == (not roots)
    assert report.passed == (bool(roots) and not orphans and not cycles)


@pytest.mark.parametrize("parent_status", ["completed", "failed", "running", "cancelled"])
@pytest.mark.parametrize("child_status", ["completed", "failed", "running", "cancelled"])
@pytest.mark.parametrize("returned", [False, True])
def test_return_state_matrix(parent_status, child_status, returned):
    report = HandoffVerifier().verify(
        [
            span("p", status=parent_status),
            span("c", "p", status=child_status, handoff_returned=returned),
        ]
    )
    expected = (not returned and child_status in {"failed", "completed"}) or (
        child_status == "running" and parent_status == "completed"
    )
    assert [d.code for d in report.defects] == (["unreturned_handoff"] if expected else [])


@pytest.mark.parametrize("edges", [None, {}, {"p": ()}, {"p": ["c"]}])
@pytest.mark.parametrize("local", [None, (), ("c",), ("other",)])
def test_both_parent_policies_must_allow_child(edges, local):
    result = HandoffVerifier(allowed_edges=edges).verify(
        [span("p", allowed_delegatees=local), span("c", "p", delegated_from="other")]
    )
    allowed = (edges is None or "c" in edges.get("p", ())) and (local is None or "c" in local)
    assert result.passed == allowed
    assert [d.code for d in result.defects] == ([] if allowed else ["unauthorized_delegation"])


def test_budget_thresholds_are_inclusive_and_resource_totals_cover_all_agents():
    spans = [
        span("a", tokens_used=1),
        span("b", "a", agent_id="w", tokens_used=2, cost_usd=0.25),
        span("c", "a", agent_id="w", tokens_used=3, cost_usd=0.5, tool_calls=4),
    ]
    budget = HandoffTreeBudget(
        max_depth=1,
        max_total_tokens=6,
        max_total_cost_usd=0.75,
        max_total_tool_calls=4,
        max_fanout_per_span=2,
    )
    report = HandoffVerifier(budget).verify(spans)
    assert report.passed and report.total_spans == 3
    assert report.per_agent_totals["w"] == {
        "tokens_used": 5,
        "cost_usd": 0.75,
        "tool_calls": 4,
        "span_count": 2,
    }
    for field, code in (
        ("max_depth", "max_depth_exceeded"),
        ("max_fanout_per_span", "max_fanout_exceeded"),
        ("max_total_tokens", "tree_token_budget_exceeded"),
        ("max_total_cost_usd", "tree_cost_budget_exceeded"),
        ("max_total_tool_calls", "tree_tool_budget_exceeded"),
    ):
        tightened = budget.model_copy(update={field: 0})
        assert {d.code for d in HandoffVerifier(tightened).verify(spans).defects} == {code}


def test_duplicates_account_for_every_record_without_selecting_an_arbitrary_parent():
    spans = [span("a", tokens_used=3), span("a", agent_id="other", tokens_used=7), span("c", "a")]
    report = HandoffVerifier().verify(spans)
    assert report == HandoffVerifier().verify(spans[::-1])
    assert report.total_tokens == 10 and report.total_spans == 3
    assert [d.code for d in report.defects] == ["duplicate_span_id"]
    assert not report.topological_order


def test_empty_and_deep_graph():
    assert HandoffVerifier().verify([]).defects[0].code == "missing_root_span"
    result = HandoffVerifier().verify(
        [span(str(i), str(i - 1) if i else None) for i in range(1500)]
    )
    assert result.passed and result.max_observed_depth == 1499


@pytest.mark.parametrize("field", ["tokens_used", "cost_usd", "tool_calls", "latency_ms"])
def test_resource_fields_reject_negative_usage(field):
    with pytest.raises(ValidationError):
        span("a", **{field: -1})
