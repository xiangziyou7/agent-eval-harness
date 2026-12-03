import json

import pytest
from pydantic import ValidationError

from agent_eval_harness import (
    ToolCall,
    ToolResult,
    Trajectory,
    Turn,
    compact_trajectory,
    from_anthropic_messages,
    from_openai_messages,
    load_trajectory_jsonl,
    verify_trajectory_integrity,
)


def calls(*keys):
    return Turn(
        role="assistant",
        tool_calls=tuple(ToolCall(call_id=k, name="find", arguments={}) for k in keys),
    )


def results(*keys):
    return Turn(
        role="tool",
        tool_results=tuple(
            ToolResult(call_id=k, name="find", is_error=True, content="x" * 200) for k in keys
        ),
    )


def traj(*turns):
    return Trajectory(trajectory_id="t", turns=turns)


@pytest.mark.parametrize(
    ("turns", "expected"),
    [
        ((calls("a"),), "ORPHAN_TOOL_CALL"),
        ((calls("a", "a"), results("a")), "DUPLICATE_TOOL_CALL_ID"),
        ((results("a"),), "ORPHAN_TOOL_RESULT"),
        ((calls("a"), results("a"), results("a")), "DUPLICATE_TOOL_RESULT"),
        (
            (calls("a", "b"), results("b"), Turn(role="user"), results("a")),
            "MISORDERED_TOOL_RESULT",
        ),
        ((calls("a"), Turn(role="assistant"), results("a")), "MISORDERED_TOOL_RESULT"),
        ((results("a"), calls("a"), Turn(role="user")), "ORPHAN_TOOL_CALL"),
    ],
)
def test_protocol_defects(turns, expected):
    report = verify_trajectory_integrity(traj(*turns))
    assert not report.passed
    assert expected in {v.code for v in report.violations}


def test_oversized_warning_and_accounting():
    report = verify_trajectory_integrity(
        traj(calls("a", "b"), results("b", "a")), max_tool_output_chars=100
    )
    assert report.passed and report.total_tool_calls == 2 and report.total_chars == 404
    assert [(v.code, v.severity) for v in report.violations] == [
        ("OVERSIZED_TOOL_OUTPUT", "warning")
    ] * 2


@pytest.mark.parametrize("args", ["{", "[]", None, 3])
def test_malformed_arguments_survive_round_trip(args):
    t = from_openai_messages(
        "chat",
        [
            {
                "role": "assistant",
                "tool_calls": [{"id": "a", "function": {"name": "find", "arguments": args}}],
            },
            {"role": "tool", "tool_call_id": "a", "content": "ok"},
        ],
    )
    report = verify_trajectory_integrity(Trajectory.model_validate_json(t.model_dump_json()))
    assert [v.code for v in report.violations] == ["MALFORMED_TOOL_ARGUMENTS"]


def test_load_mixed_formats(tmp_path):
    native = traj(Turn(role="user", content="question"))
    oai = {
        "messages": [
            {
                "role": "assistant",
                "tool_calls": [{"id": "a", "function": {"name": "find", "arguments": '{"v":9}'}}],
            },
            {"role": "tool", "tool_call_id": "a", "content": "ok"},
        ]
    }
    anthropic = {
        "messages": [
            {
                "role": "assistant",
                "content": [
                    {"type": "text", "text": "reading"},
                    {"type": "tool_use", "name": "find", "id": "b", "input": {}},
                ],
            },
            {
                "role": "user",
                "content": [
                    {"type": "tool_result", "tool_use_id": "b", "content": "ok"},
                    {"type": "text", "text": "continue"},
                ],
            },
        ]
    }
    path = tmp_path / "chat.jsonl"
    path.write_text("\n".join([native.model_dump_json(), json.dumps(oai), json.dumps(anthropic)]))
    a, b, c = load_trajectory_jsonl(path)
    assert a == native and b.turns[0].tool_calls[0].arguments == {"v": 9}
    assert c.turns[-1].content == "continue" and c.turns[0].content == "reading"
    assert all(verify_trajectory_integrity(t).passed for t in (a, b, c))


def test_text_before_anthropic_result_interrupts_exchange():
    t = from_anthropic_messages(
        "t",
        [
            {
                "role": "assistant",
                "content": [{"type": "tool_use", "id": "c", "name": "read", "input": {}}],
            },
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "interruption"},
                    {"type": "tool_result", "tool_use_id": "c", "content": "done"},
                ],
            },
        ],
    )
    assert "MISORDERED_TOOL_RESULT" in {v.code for v in verify_trajectory_integrity(t).violations}


@pytest.mark.parametrize(("turn_limit", "char_limit"), [(0, 0), (3, 40), (4, 10000), (100, 10000)])
def test_compaction_retains_system_and_atomic_latest(turn_limit, char_limit):
    t = traj(
        Turn(role="system", content="s" * 300),
        Turn(role="system"),
        calls("old"),
        results("old"),
        Turn(role="user"),
        calls("a", "b"),
        results("b"),
        results("a"),
    )
    out = compact_trajectory(
        t, max_turns=turn_limit, max_chars=char_limit, max_tool_result_chars=40
    )
    assert out.turns[:2] == t.turns[:2]
    assert out.turns[-3] == calls("a", "b") and verify_trajectory_integrity(out).passed
    result = out.turns[-1].tool_results[0]
    assert result.call_id == "a" and result.name == "find" and result.is_error
    prefix, marker = result.content.split("...[truncated ")
    assert int(marker.split()[0]) == 200 - len(prefix) and len(result.content) <= 40
    assert t.turns[-1].tool_results[0].content == "x" * 200


def test_system_only_input_and_empty_input():
    for t in (traj(Turn(role="system")), traj()):
        assert compact_trajectory(t, max_turns=0, max_chars=0) == t


def test_thinking_block_keeps_intervening_assistant_turn():
    t = from_anthropic_messages(
        "t",
        [
            {
                "role": "assistant",
                "content": [{"type": "tool_use", "id": "a", "name": "q", "input": {}}],
            },
            {"role": "assistant", "content": [{"type": "thinking", "thinking": "waiting"}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "a"}]},
        ],
    )
    assert "MISORDERED_TOOL_RESULT" in {v.code for v in verify_trajectory_integrity(t).violations}


def test_frozen_strict_turn():
    t = Turn(role="user")
    with pytest.raises(ValidationError):
        t.role = "system"
    with pytest.raises(ValidationError):
        Turn(role="user", input_tokens=True)
