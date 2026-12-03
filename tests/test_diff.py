import hashlib
import json

import pytest

from agent_eval_harness import (
    ToolCall,
    ToolResult,
    Trajectory,
    Turn,
    diff_trajectories,
    diff_trajectory_pairs,
    verify_trajectory_integrity,
)
from agent_eval_harness.cli import main


def trace(*, key="a", name="read", args=None, error=False, text="done", identifier="t"):
    return Trajectory(
        trajectory_id=identifier,
        turns=(
            Turn(
                role="assistant",
                tool_calls=(
                    ToolCall(
                        call_id=key, name=name, arguments=args if args is not None else {"page": 1}
                    ),
                ),
            ),
            Turn(
                role="tool", tool_results=(ToolResult(call_id=key, is_error=error, content="ok"),)
            ),
            Turn(role="assistant", content=text),
        ),
    )


@pytest.mark.parametrize(
    ("kwargs", "kind", "index"),
    [
        ({"name": "find"}, "tool_choice_drift", 0),
        ({"args": {"page": 2}}, "argument_drift", 0),
        ({"error": True}, "tool_error_divergence", 1),
        ({"text": "different"}, "output_drift", 2),
    ],
)
def test_independent_root_causes(kwargs, kind, index):
    base, other = trace(), trace(**kwargs)
    d = diff_trajectories(base, other)
    assert not d.identical and d.divergences == (d.first_divergence,)
    assert (d.first_divergence.kind, d.first_divergence.turn_index) == (kind, index)
    assert d.baseline_chars == verify_trajectory_integrity(base).total_chars
    assert d.candidate_chars == verify_trajectory_integrity(other).total_chars
    assert d.char_delta == d.candidate_chars - d.baseline_chars
    assert d.baseline_tool_calls == d.candidate_tool_calls == 1


def test_earliest_divergence_wins_over_later_symptoms():
    d = diff_trajectories(trace(), trace(name="find", args={}, error=True, text="busy"))
    assert [c.kind for c in d.divergences] == [
        "tool_choice_drift",
        "argument_drift",
        "tool_error_divergence",
        "output_drift",
    ]
    first = d.first_divergence
    assert (first.tool_name_baseline, first.tool_name_candidate) == ("read", "find")


def test_argument_digest_and_changed_top_level_keys():
    args = {"gone": None, "nested": {"a": False}, "same": [1], "typed": 1}
    new = {"added": None, "nested": {"a": 0}, "same": [1], "typed": True}
    step = diff_trajectories(trace(args=args), trace(args=new)).first_divergence
    assert step.changed_keys == ("added", "gone", "nested", "typed")
    for digest, value in [(step.baseline_digest, args), (step.candidate_digest, new)]:
        wire = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
        assert digest == hashlib.sha256(wire).hexdigest()


def test_nested_key_order_and_provider_ids():
    a = trace(args={"v": {"a": 1, "b": 2}, "k": 0})
    b = trace(args={"k": 0, "v": {"b": 2, "a": 1}}, key="provider-b", identifier="b")
    d = diff_trajectories(a, b)
    assert d.identical and not d.divergences and d.first_divergence is None
    assert d.char_delta == 0 and d.candidate_id == "b"


def test_align_concurrent_result_flags_by_call_id():
    calls = tuple(ToolCall(call_id=k, name="read", arguments={"id": k}) for k in ("a", "b"))
    results = tuple(ToolResult(call_id=k, content=k, is_error=k == "a") for k in ("a", "b"))

    def make(rs):
        return Trajectory(
            trajectory_id="t",
            turns=(Turn(role="assistant", tool_calls=calls), Turn(role="tool", tool_results=rs)),
        )

    assert diff_trajectories(make(results), make(results[::-1])).identical
    flip = results[0].model_copy(update={"is_error": False})
    assert (
        diff_trajectories(make(results), make((results[1], flip))).first_divergence.kind
        == "tool_error_divergence"
    )


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("position", [0, 1, 2])
def test_insert_delete_same_tool_in_parallel_batch(reverse, position):
    calls = [ToolCall(call_id=str(i), name="read", arguments={"key": i}) for i in range(3)]

    def make(seq):
        return Trajectory(trajectory_id="t", turns=(Turn(role="assistant", tool_calls=tuple(seq)),))

    shorter = make(calls[:position] + calls[position + 1 :])
    both = (shorter, make(calls))
    d = diff_trajectories(*(both[::-1] if reverse else both))
    assert [x.kind for x in d.divergences] == [
        "missing_tool_call" if reverse else "extra_tool_call"
    ]


def test_inserted_turn_count_and_alignment():
    a = trace()
    b = a.model_copy(update={"turns": (Turn(role="user", content="start"), *a.turns)})
    (step,) = diff_trajectories(a, b).divergences
    assert step.kind == "turn_count_mismatch" and step.turn_index == 0


def test_pairs_sort_by_id():
    a, b = trace(identifier="a"), trace(identifier="b")
    reports = diff_trajectory_pairs([b, a], [a, b])
    assert [(r.baseline_id, r.candidate_id) for r in reports] == [("a", "a"), ("b", "b")]


@pytest.mark.parametrize(
    ("baselines", "candidates"),
    [
        (["a", "a"], ["a", "b"]),
        (["a", "b"], ["b", "b"]),
        (["a"], ["b"]),
        ([], ["b"]),
    ],
)
def test_pairs_reject_inconsistent_identities(baselines, candidates):
    with pytest.raises(ValueError):
        diff_trajectory_pairs(
            [trace(identifier=k) for k in baselines], [trace(identifier=k) for k in candidates]
        )


@pytest.mark.parametrize(
    ("changed", "fail", "code"),
    [(False, False, 0), (False, True, 0), (True, False, 0), (True, True, 1)],
)
def test_cli_diff_policy(tmp_path, capsys, changed, fail, code):
    left, right = tmp_path / "base", tmp_path / "candidate"
    left.write_text(trace().model_dump_json())
    right.write_text(trace(error=changed).model_dump_json())
    args = ["diff", str(left), str(right), *(["--fail-on-drift"] if fail else [])]
    assert main(args + ["--json"]) == code
    assert json.loads(capsys.readouterr().out)[0]["identical"] == (not changed)
    assert main(args) == code
    assert ("tool_error_divergence@1" if changed else "identical") in capsys.readouterr().out


@pytest.mark.parametrize("value", [None, "{", "", trace(identifier="unknown").model_dump_json()])
def test_diff_input_errors(tmp_path, capsys, value):
    left, right = tmp_path / "base", tmp_path / "candidate"
    left.write_text(trace().model_dump_json())
    if value is not None:
        right.write_text(value)
    assert main(["diff", str(left), str(right), "--fail-on-drift"]) == 2
    assert capsys.readouterr().err
