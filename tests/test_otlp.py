import json

import pytest

from agent_eval_harness import HandoffVerifier, from_otlp_json, verify_trajectory_integrity


def batch(*rows):
    return {"resourceSpans": [{"scopeSpans": [{"spans": list(rows)}]}]}


def span(attrs=None, **fields):
    return {
        "name": "read",
        "spanId": "s",
        "attributes": [{"key": key, "value": value} for key, value in (attrs or {}).items()],
        **fields,
    }


VALUES = [
    ({"stringValue": ""}, ""),
    ({"stringValue": "résumé"}, "résumé"),
    ({"intValue": "-9223372036854775808"}, -(2**63)),
    ({"intValue": 2**63 - 1}, 2**63 - 1),
    ({"doubleValue": -2.75}, -2.75),
    ({"boolValue": False}, False),
    ({"boolValue": True}, True),
    ({"arrayValue": {}}, []),
    ({"kvlistValue": {}}, {}),
    ({"arrayValue": {"values": [{"boolValue": True}, {"intValue": "0"}]}}, [True, 0]),
    ({"kvlistValue": {"values": [{"key": "k", "value": {"stringValue": "v"}}]}}, {"k": "v"}),
    ({"bytesValue": "YQ=="}, "YQ=="),
    ({}, None),
]


@pytest.mark.parametrize("wire,expected", VALUES)
@pytest.mark.parametrize("container", ["attribute", "array", "kvlist"])
@pytest.mark.parametrize("as_text", [False, True])
def test_recursive_anyvalue_preserves_type_and_value(wire, expected, container, as_text):
    if container == "array":
        wire, expected = {"arrayValue": {"values": [wire]}}, [expected]
    if container == "kvlist":
        wire, expected = {"kvlistValue": {"values": [{"key": "x", "value": wire}]}}, {"x": expected}
    payload = batch(span({"test.attr": wire}))
    (record,), turns = from_otlp_json(json.dumps(payload) if as_text else payload)
    value = record.metadata["attributes"]["test.attr"]
    assert type(value) is type(expected) and value == expected and turns == []


@pytest.mark.parametrize("code", [0, 1, 2])
@pytest.mark.parametrize("agent_key", ["agent.id", "gen_ai.agent.name"])
@pytest.mark.parametrize(
    "arguments",
    [
        {"stringValue": '{"n":2}'},
        {"kvlistValue": {"values": [{"key": "n", "value": {"intValue": "2"}}]}},
    ],
)
@pytest.mark.parametrize("reverse", [False, True])
def test_nested_exchange(code, agent_key, arguments, reverse):
    root = span(
        {"gen_ai.prompt": {"stringValue": "find"}, "gen_ai.completion": {"stringValue": "done"}},
        name="planner",
        spanId="p",
        startTimeUnixNano="1000000000000000000",
        endTimeUnixNano="1000000000010000000",
    )
    child = span(
        {
            agent_key: {"stringValue": "worker"},
            "gen_ai.tool.name": {"stringValue": "lookup"},
            "gen_ai.tool.arguments": arguments,
            "gen_ai.tool.call.id": {"stringValue": "call"},
            "gen_ai.tool.output": {"arrayValue": {"values": [{"intValue": 42}]}},
            "gen_ai.usage.input_tokens": {"intValue": "5"},
            "gen_ai.usage.output_tokens": {"intValue": 7},
            "gen_ai.usage.cost_usd": {"doubleValue": 0.05},
            "aeh.handoff_returned": {"boolValue": True},
        },
        parentSpanId="p",
        status={"code": code},
        startTimeUnixNano="1000000000000000001",
        endTimeUnixNano="1000000000000000002",
    )
    spans, turns = from_otlp_json(batch(*([child, root] if reverse else [root, child])))
    worker = next(s for s in spans if s.parent_span_id)
    assert worker.status == ("failed" if code == 2 else "completed")
    assert worker.agent_id == "worker" and worker.latency_ms == 0.000001
    report = HandoffVerifier(allowed_edges={"planner": ["worker"]}).verify(spans)
    assert report.passed and report.total_tokens == 12 and report.total_cost_usd == 0.05
    assert [t.role for t in turns] == ["user", "assistant", "tool", "assistant"]
    call, result = turns[1].tool_calls[0], turns[2].tool_results[0]
    assert call.arguments == {"n": 2} and result.content == "[42]"
    assert call.call_id == result.call_id == "call" and result.is_error == (code == 2)
    assert verify_trajectory_integrity(turns).passed


@pytest.mark.parametrize(
    "wire",
    [
        {"boolValue": 1},
        {"intValue": True},
        {"intValue": 3.5},
        {"intValue": "1.0"},
        {"intValue": 2**63},
        {"intValue": -(2**63) - 1},
        {"intValue": "0x10"},
        {"doubleValue": "1.0"},
        {"doubleValue": True},
        {"doubleValue": float("nan")},
        {"bytesValue": "?"},
        {"arrayValue": []},
        {"arrayValue": {"values": {}}},
        {"kvlistValue": None},
        {"kvlistValue": {"values": [{"key": "", "value": {}}]}},
        {"kvlistValue": {"values": [{"key": "x"}]}},
        {"unknown": "x"},
        {"stringValue": 5},
        {"stringValue": "1", "intValue": 1},
        None,
        [],
    ],
)
def test_invalid_anyvalues_raise_valueerror(wire):
    with pytest.raises(ValueError, match=r"resourceSpans\[0\]"):
        from_otlp_json(batch(span({"custom": wire})))


@pytest.mark.parametrize(
    "payload",
    [
        "{",
        "null",
        "[]",
        3,
        [],
        {},
        {"resourceSpans": {}},
        {"resourceSpans": [None]},
        {"resourceSpans": [{}]},
        {"resourceSpans": [{"scopeSpans": [{}]}]},
        {"resourceSpans": [{"scopeSpans": [None]}]},
        batch(None),
        batch({}),
        batch(span(spanId="")),
        batch(span(name=None)),
        batch(span(attributes={})),
        batch(span(parentSpanId=3)),
        batch(span(status=None)),
        batch(span(status={"code": 3})),
        batch(span(status={"code": True})),
        batch(span(startTimeUnixNano=True, endTimeUnixNano=1)),
        batch(span(startTimeUnixNano="1")),
        batch(span(startTimeUnixNano="3", endTimeUnixNano="2")),
        batch(span(startTimeUnixNano="1", endTimeUnixNano=2**64)),
        batch(span({"gen_ai.usage.input_tokens": {"intValue": -1}})),
        batch(span({"gen_ai.usage.output_tokens": {"boolValue": True}})),
        batch(span({"gen_ai.usage.cost_usd": {"doubleValue": -1}})),
        batch(span({"aeh.handoff_returned": {"stringValue": "false"}})),
    ],
)
def test_malformed_payload(payload):
    with pytest.raises(ValueError, match="OTLP|resourceSpans"):
        from_otlp_json(payload)


def test_import_retains_auditable_defects():
    root = span(spanId="p")
    child = span(
        {
            "gen_ai.tool.name": {"stringValue": "read"},
            "gen_ai.tool.arguments": {"stringValue": "bad"},
            "aeh.handoff_returned": {"boolValue": False},
        },
        parentSpanId="p",
    )
    spans, turns = from_otlp_json(batch(root, child))
    assert {d.code for d in HandoffVerifier().verify(spans).defects} == {"unreturned_handoff"}
    assert {v.code for v in verify_trajectory_integrity(turns).violations} == {
        "MALFORMED_TOOL_ARGUMENTS",
        "ORPHAN_TOOL_CALL",
    }


def test_multiple_resources_and_scopes():
    group = batch(span())["resourceSpans"][0]
    group["resource"] = {
        "attributes": [{"key": "agent.id", "value": {"stringValue": "resource-agent"}}]
    }
    group["scopeSpans"].append(
        {"spans": [span({"agent.id": {"stringValue": "override"}}, spanId="t")]}
    )
    spans, _ = from_otlp_json(
        {"resourceSpans": [group, batch(span(spanId="u"))["resourceSpans"][0]]}
    )
    assert [s.agent_id for s in spans] == ["resource-agent", "override", "read"]


def test_trace_local_ids_cannot_cross_link_conversations():
    tool = {
        "gen_ai.tool.name": {"stringValue": "read"},
        "gen_ai.tool.output": {"stringValue": "ok"},
    }
    first = span(tool, traceId="aa", spanId="worker", parentSpanId="root")
    second = span(tool, traceId="bb", spanId="worker")
    spans, turns = from_otlp_json(batch(second, first, span(traceId="bb", spanId="root")))
    report = HandoffVerifier().verify(spans)
    assert [d.code for d in report.defects] == ["orphaned_child_span"]
    assert [t.tool_calls[0].call_id for t in turns if t.tool_calls] == ["aa/worker", "bb/worker"]
    assert verify_trajectory_integrity(turns).passed
