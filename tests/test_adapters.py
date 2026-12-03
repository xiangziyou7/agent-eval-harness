import json

import pytest

from agent_eval_harness import (
    compact_trajectory,
    from_inspect_ai_sample,
    from_langgraph_state,
    from_mcp_jsonrpc_log,
    from_openai_responses,
    load_trajectory_jsonl,
    verify_trajectory_integrity,
)


def request(key):
    return {
        "id": key,
        "jsonrpc": "2.0",
        "method": "tools/call",
        "params": {"name": "read", "arguments": {"key": key}},
    }


def response(key):
    return {"id": key, "jsonrpc": "2.0", "result": {"content": [{"type": "text", "text": "ok"}]}}


ITEMS = [
    {"type": "message", "role": "developer", "content": "rules"},
    {"role": "user", "content": [{"type": "input_text", "text": "query"}]},
    {"type": "reasoning", "id": "r", "summary": [{"type": "summary_text", "text": "lookup"}]},
    {
        "type": "function_call",
        "id": "item",
        "call_id": "q",
        "name": "read",
        "arguments": '{"key":1}',
    },
    {
        "type": "function_call_output",
        "call_id": "q",
        "output": [{"type": "output_text", "text": "ok"}],
    },
    {
        "type": "message",
        "role": "assistant",
        "content": [{"type": "output_text", "text": "answer"}],
    },
]
SAMPLE = {
    "id": 7,
    "scores": {"accuracy": {"value": 1}},
    "metadata": {"dataset": "local"},
    "messages": [
        {
            "role": "assistant",
            "content": [{"type": "text", "text": "checking"}],
            "tool_calls": [{"id": "q", "function": "read", "arguments": {"key": 1}}],
        },
        {"role": "tool", "tool_call_id": "q", "content": "", "error": {"message": "busy"}},
    ],
}
STATE = {
    "channel_values": {
        "messages": [
            {"type": "human", "data": {"content": "query"}},
            {
                "type": "ai",
                "data": {"tool_calls": [{"id": "q", "name": "read", "args": {"key": 1}}]},
            },
            {
                "type": "tool",
                "data": {
                    "tool_call_id": "q",
                    "content": "busy",
                    "artifact": {"tries": 2},
                    "status": "error",
                },
            },
        ]
    }
}
FRAMES = [request("q"), response("q")]


def test_responses_text_roles_calls_and_reasoning():
    t = from_openai_responses("t", ITEMS)
    assert [turn.role for turn in t.turns] == ["system", "user", "assistant", "tool", "assistant"]
    assert [turn.content for turn in t.turns] == ["rules", "query", "", "", "answer"]
    call = t.turns[2].tool_calls[0]
    assert (call.call_id, call.name, call.arguments) == ("q", "read", {"key": 1})
    assert t.turns[3].tool_results[0].content == "ok"
    assert t.metadata["reasoning"] == [{"id": "r", "summary": ITEMS[2]["summary"]}]


def test_parallel_responses_grouped_across_reasoning():
    q, reply = ITEMS[3:5]
    t = from_openai_responses(
        "t", [q, ITEMS[2], q | {"call_id": "b"}, reply | {"call_id": "b"}, reply]
    )
    assert len(t.turns[0].tool_calls) == 2
    assert verify_trajectory_integrity(t).passed


def test_inspect_score_metadata_and_error():
    t = from_inspect_ai_sample(SAMPLE)
    assert t.trajectory_id == "7"
    assert t.metadata == {"scores": SAMPLE["scores"], "dataset": "local"}
    assert t.turns[0].content == "checking"
    assert t.turns[1].tool_results[0].is_error
    assert "busy" in t.turns[1].tool_results[0].content
    assert from_inspect_ai_sample(SAMPLE, trajectory_id="override").trajectory_id == "override"


def test_langgraph_envelope_status_and_artifact():
    t = from_langgraph_state("lg", STATE)
    assert [turn.role for turn in t.turns] == ["user", "assistant", "tool"]
    assert t.turns[1].tool_calls[0].arguments == {"key": 1}
    assert t.metadata["artifacts"]["2"] == {"tries": 2}
    assert t.turns[2].tool_results[0].is_error


def test_inspect_reserved_metadata_survives():
    t = from_inspect_ai_sample(SAMPLE | {"metadata": {"scores": "source score label"}})
    assert t.metadata == {"scores": SAMPLE["scores"], "metadata": {"scores": "source score label"}}


def test_responses_string_input(tmp_path):
    path = tmp_path / "trace.jsonl"
    path.write_text(json.dumps({"input": "query", "output": [ITEMS[-1]]}))
    (t,) = load_trajectory_jsonl(path)
    assert [(turn.role, turn.content) for turn in t.turns] == [
        ("user", "query"),
        ("assistant", "answer"),
    ]


def test_legacy_chat_with_extra_sample_fields(tmp_path):
    path = tmp_path / "trace.jsonl"
    path.write_text(
        json.dumps(
            {
                "id": "opaque",
                "metadata": {},
                "messages": [
                    {
                        "role": "assistant",
                        "tool_calls": [
                            {"id": "q", "function": {"name": "read", "arguments": "{}"}}
                        ],
                    },
                    {"role": "tool", "tool_call_id": "q", "content": "ok"},
                ],
            }
        )
    )
    (t,) = load_trajectory_jsonl(path)
    assert t.trajectory_id == "line-1" and verify_trajectory_integrity(t).passed


def test_mcp_concurrent_calls_types_and_unrelated_methods():
    prefix = [
        {"jsonrpc": "2.0", "id": 0, "method": "initialize"},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
    ]
    t = from_mcp_jsonrpc_log(
        "rpc", [*prefix, request(2), request("2"), response("2"), response(0), response(2)]
    )
    assert len(t.turns) == 4 and verify_trajectory_integrity(t).passed
    for pair in (0, 2):
        call, result = t.turns[pair].tool_calls[0], t.turns[pair + 1].tool_results[0]
        assert call.call_id == result.call_id and call.name == result.name == "read"
    assert t.turns[0].tool_calls[0].call_id != t.turns[2].tool_calls[0].call_id


@pytest.mark.parametrize(
    ("frames", "expected"),
    [
        ([request(1)], "ORPHAN_TOOL_CALL"),
        ([response(1)], "ORPHAN_TOOL_RESULT"),
        ([response(1), request(1)], "ORPHAN_TOOL_RESULT"),
        ([request(1), response(1), response(1)], "DUPLICATE_TOOL_RESULT"),
        ([request(1), request(1), response(1)], "DUPLICATE_TOOL_CALL_ID"),
    ],
)
def test_mcp_keeps_protocol_defects(frames, expected):
    report = verify_trajectory_integrity(from_mcp_jsonrpc_log("rpc", frames))
    assert not report.passed and expected in {v.code for v in report.violations}


@pytest.mark.parametrize("field", [{"error": {"code": -32603}}, {"result": {"isError": True}}])
def test_mcp_error_channels(field):
    t = from_mcp_jsonrpc_log("t", [request(1), {"id": 1, "jsonrpc": "2.0"} | field])
    assert t.turns[-1].tool_results[0].is_error
    assert json.loads(t.turns[-1].tool_results[0].content) == next(iter(field.values()))


@pytest.mark.parametrize(
    ("fmt", "row", "expect"),
    [
        ("openai_responses", {"items": ITEMS}, from_openai_responses("line-1", ITEMS)),
        (
            "openai_responses",
            {"input": ITEMS[:2], "output": ITEMS[2:]},
            from_openai_responses("line-1", ITEMS),
        ),
        ("inspect_ai", SAMPLE, from_inspect_ai_sample(SAMPLE)),
        ("inspect_ai", {"sample": SAMPLE}, from_inspect_ai_sample(SAMPLE)),
        ("langgraph", STATE, from_langgraph_state("line-1", STATE)),
        ("langgraph", {"state": STATE}, from_langgraph_state("line-1", STATE)),
        ("langgraph", STATE["channel_values"], from_langgraph_state("line-1", STATE)),
        ("mcp_jsonrpc", {"frames": FRAMES}, from_mcp_jsonrpc_log("line-1", FRAMES)),
    ],
)
@pytest.mark.parametrize("selection", ["auto", "per_row", "argument"])
def test_jsonl_formats_and_compaction(tmp_path, fmt, row, expect, selection):
    path = tmp_path / "trace.jsonl"
    path.write_text(json.dumps(row | ({"format": fmt} if selection == "per_row" else {})))
    (t,) = load_trajectory_jsonl(path, format=fmt if selection == "argument" else None)
    assert t == expect
    assert verify_trajectory_integrity(t).passed
    compact = compact_trajectory(t, max_turns=3, max_chars=80)
    assert verify_trajectory_integrity(compact).passed
    assert compact.metadata == t.metadata


@pytest.mark.parametrize(
    "row",
    [
        {"items": ["bad"]},
        {"items": [{"type": "unknown"}]},
        {"items": [ITEMS[3] | {"call_id": ""}]},
        {"items": [{"role": "user", "content": [{"type": "input_text"}]}]},
        {"sample": {"messages": "bad"}},
        {"sample": {"messages": [{"role": "tool"}]}},
        {"state": {"channel_values": {}}},
        {"state": {"messages": [{"type": "unknown"}]}},
        {"frames": [{"method": "tools/call"}]},
        {"frames": [request(True)]},
        {"frames": [response(0) | {"error": {}}]},
        {"frames": [{"id": 0, "jsonrpc": "2.0"}]},
        {"messages": [], "format": "unknown"},
    ],
)
def test_bad_jsonl_locates_record(tmp_path, row):
    path = tmp_path / "trace.jsonl"
    path.write_text("\n" + json.dumps(row))
    with pytest.raises(ValueError, match="trace.jsonl line 2"):
        load_trajectory_jsonl(path)


@pytest.mark.parametrize("raw", ["{", None, "[]"])
def test_malformed_response_arguments_reach_auditor(raw):
    t = from_openai_responses("t", [ITEMS[3] | {"arguments": raw}, ITEMS[4]])
    assert [v.code for v in verify_trajectory_integrity(t).violations] == [
        "MALFORMED_TOOL_ARGUMENTS"
    ]
