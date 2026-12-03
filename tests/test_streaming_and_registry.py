import json
from io import StringIO

import pytest

from agent_eval_harness import (
    ContractViolation,
    IntegrityViolation,
    MCPInvocation,
    MCPToolSpec,
    RuleRegistry,
    iter_trajectory_jsonl,
    load_trajectory_jsonl,
    stream_audit_jsonl,
    verify_invocation,
    verify_trajectory_integrity,
)


def lines(n):
    for i in range(n):
        yield (
            json.dumps({"trajectory_id": str(i), "messages": [{"role": "user", "content": "read"}]})
            + "\n"
        )


def test_generator_requests_only_one_record_and_borrows_stream():
    def later_error():
        yield from lines(1)
        raise AssertionError("unexpected read ahead")

    traces = iter_trajectory_jsonl(later_error())
    assert next(traces).trajectory_id == "0"
    traces.close()
    source = StringIO("".join(lines(2)))
    gen = iter_trajectory_jsonl(source)
    assert next(gen).trajectory_id == "0"
    gen.close()
    assert not source.closed and json.loads(source.readline())["trajectory_id"] == "1"


def test_path_stream_and_legacy_loader_agree(tmp_path):
    path = tmp_path / "traces.jsonl"
    path.write_text("\n" + "".join(lines(4)), encoding="utf-8-sig")
    assert list(iter_trajectory_jsonl(str(path))) == load_trajectory_jsonl(path)
    assert stream_audit_jsonl(path, format="openai").total_trajectories == 4
    with pytest.raises(ValueError, match="unknown trajectory format"):
        list(iter_trajectory_jsonl([], format="invalid"))


@pytest.mark.parametrize("invalid", ["{", "[]", '{"turns":{}}', '{"format":"other"}'])
def test_reports_physical_line_on_consumption(invalid):
    stream = iter_trajectory_jsonl([*lines(1), "\n", invalid])
    assert next(stream).trajectory_id == "0"
    with pytest.raises(ValueError, match="stream line 3"):
        next(stream)


def warning(trace):
    return [
        IntegrityViolation(
            code="SAMPLE", severity="warning", turn_index=0, message=trace.trajectory_id
        )
    ]


@pytest.mark.parametrize("max_samples", [0, 1, 7])
def test_thousand_trace_plugin_histogram_and_samples(max_samples):
    registry = RuleRegistry()
    registry.register_trajectory_rule(warning)
    summary = stream_audit_jsonl(lines(1000), registry=registry, max_sample_violations=max_samples)
    assert (
        summary.passed and summary.total_trajectories == 1000 and summary.failed_trajectories == 0
    )
    assert summary.total_violations == 1000 and summary.violation_histogram == {"SAMPLE": 1000}
    assert [v.message for v in summary.sample_violations] == list(map(str, range(max_samples)))


def test_unbounded_plugin_codes_are_pooled():
    registry = RuleRegistry()
    registry.register_trajectory_rule(
        lambda t: [warning(t)[0].model_copy(update={"code": t.trajectory_id})]
    )
    summary = stream_audit_jsonl(lines(1000), registry=registry)
    assert len(summary.violation_histogram) == 257
    assert summary.violation_histogram["__other__"] == 744
    assert sum(summary.violation_histogram.values()) == summary.total_violations == 1000


def test_rules_append_to_builtins_in_registration_order():
    registry = RuleRegistry()
    registry.register_trajectory_rule(warning)
    registry.register_trajectory_rule(
        lambda t: [warning(t)[0].model_copy(update={"code": "BLOCK", "severity": "error"})]
    )
    raw = '{"messages":[{"role":"tool","tool_call_id":"missing"}]}'
    t = next(iter_trajectory_jsonl([raw]))
    report = verify_trajectory_integrity(t, registry=registry)
    assert not report.passed
    assert [v.code for v in report.violations] == ["ORPHAN_TOOL_RESULT", "SAMPLE", "BLOCK"]
    assert not verify_trajectory_integrity(
        next(iter_trajectory_jsonl(lines(1))), registry=registry
    ).passed
    assert stream_audit_jsonl([raw], registry=registry).failed_trajectories == 1


def test_mcp_rule_runs_with_builtin_checks():
    registry = RuleRegistry()
    spec = MCPToolSpec(name="read", input_schema={"properties": {"x": {"type": "integer"}}})
    invocation = MCPInvocation(tool_name="read", arguments={"x": "bad"})

    def rule(s, i):
        assert s is spec and i is invocation
        return [
            ContractViolation(
                tool_name=s.name,
                code="CUSTOM",
                field_path="$.x",
                message="Local policy",
                severity="warning",
            )
        ]

    registry.register_invocation_rule(rule)
    assert [v.code for v in verify_invocation(spec, invocation, registry=registry)] == [
        "ARG_TYPE_MISMATCH",
        "CUSTOM",
    ]
    assert [v.code for v in verify_invocation(spec, invocation)] == ["ARG_TYPE_MISMATCH"]


@pytest.mark.parametrize("limits", [{"max_tool_output_chars": -1}, {"max_sample_violations": -1}])
def test_stream_limits_fail_even_for_empty_input(limits):
    with pytest.raises(ValueError):
        stream_audit_jsonl([], **limits)


def test_stream_audit_finishes_each_record_before_reading_next():
    audited = []

    def check(trace):
        audited.append(trace.trajectory_id)
        return ()

    def source():
        for index, line in enumerate(lines(4)):
            assert len(audited) == index
            yield line

    registry = RuleRegistry()
    registry.register_trajectory_rule(check)
    assert stream_audit_jsonl(source(), registry=registry).total_trajectories == len(audited) == 4
