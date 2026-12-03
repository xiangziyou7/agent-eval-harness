import asyncio
import hashlib
import json

import pytest

from agent_eval_harness import (
    ExecutionBudget,
    FaultRule,
    HalfOpenCircuitBreaker,
    InjectedFault,
    RecordedToolError,
    RecordingToolProxy,
    ReplayDriver,
    ReplayError,
    ReplayTape,
    ReplayToolProxy,
)


@pytest.fixture
def tape():
    p = RecordingToolProxy("t", {"query": lambda **kwargs: json.dumps(sorted(kwargs))})
    p.call("query", {"b": 2, "a": 1})
    return p.tape


def test_canonical_digest_and_roundtrip(tape):
    step = tape.steps[0]
    assert step.args_canonical_json == '{"a":1,"b":2}'
    assert step.args_sha256 == hashlib.sha256(step.args_canonical_json.encode()).hexdigest()
    restored = ReplayTape.from_jsonl(tape.to_jsonl())
    assert restored.digest() == tape.digest() and restored == tape
    assert ReplayDriver.replay(restored, lambda p: p.call("query", {"a": 1, "b": 2})).passed


def test_tampered_step_digest(tape):
    with pytest.raises(ValueError, match="digest"):
        ReplayTape.from_jsonl(tape.to_jsonl().replace(tape.steps[0].args_sha256, "bad"))


@pytest.mark.parametrize("wire", ["", "[]", '{"tape_id":true}', '{"wrong":0}'])
def test_invalid_header(wire):
    with pytest.raises(ValueError):
        ReplayTape.from_jsonl(wire)


def test_partial_and_exhausted_tapes(tape):
    assert not ReplayDriver.replay(tape, lambda _: "done").passed
    p = ReplayToolProxy(tape)
    p.call("query", {"a": 1, "b": 2})
    with pytest.raises(ReplayError, match="exhausted"):
        p.call("query", {})
    assert not p.report().passed and p.report().events[-1].status == "tape_mismatch"


def test_mismatch_is_sticky(tape):
    p = ReplayToolProxy(tape)
    with pytest.raises(ReplayError):
        p.call("query", {})
    p.call("query", {"a": 1, "b": 2})
    assert not p.report().passed and p.report().matched_steps == 1


@pytest.mark.parametrize(
    ("kind", "error"),
    [("http_5xx", InjectedFault), ("timeout", TimeoutError), ("disconnect", ConnectionError)],
)
def test_retry_same_step(tape, kind, error):
    p = ReplayToolProxy(tape, faults=[FaultRule(tool_name="query", fault_type=kind)])
    args = {"a": 1, "b": 2}
    with pytest.raises(error):
        p.call("query", args)
    assert not p.report().passed and p.report().recovered_faults == 0
    assert p.call("query", args) == tape.steps[0].output
    assert p.report().passed and p.report().recovered_faults == 1
    assert [e.step_index for e in p.report().events] == [0, 0]


@pytest.mark.parametrize(("kind", "expected"), [("truncate", '["'), ("malformed_json", "{")])
def test_corrupt_data_faults_require_validation_and_retry(tape, kind, expected):
    p = ReplayToolProxy(
        tape, faults=[FaultRule(tool_name="query", fault_type=kind, truncate_chars=2)]
    )
    args = {"a": 1, "b": 2}
    assert p.call("query", args) == expected and not p.report().passed
    p.call("query", args)
    assert p.report().recovered_faults == 1


def test_replay_budget_and_circuit_events(tape):
    run = lambda p: p.call("query", {"a": 1, "b": 2})
    report = ReplayDriver.replay(tape, run, budget=ExecutionBudget(max_steps=0))
    assert not report.passed and report.events[-1].status == "budget_blocked"
    b = HalfOpenCircuitBreaker(1, clock=lambda: 0)
    b.record_failure(b.acquire())
    report = ReplayDriver.replay(tape, run, breaker=b)
    assert not report.passed and report.events[-1].status == "circuit_open"


def test_recorded_error_is_replayed_offline():
    def fail():
        raise ValueError("missing record")

    p = RecordingToolProxy("errors", {"bad": fail})
    with pytest.raises(ValueError):
        p.call("bad", {})
    offline = ReplayToolProxy(p.tape)
    with pytest.raises(RecordedToolError, match="missing record"):
        offline.call("bad", {})
    assert offline.report().events[0].status == "recorded_error"


def test_async_record_and_replay():
    async def read(value):
        return value.upper()

    async def workflow(p):
        return await p.acall("read", {"value": "hello"})

    async def run():
        tape = await ReplayDriver.arecord("a", {"read": read}, workflow)
        report = await ReplayDriver.areplay(tape, workflow)
        assert report.passed and report.final_output == "HELLO"

    asyncio.run(run())


def test_non_json_args_are_rejected_before_execution():
    recorder = RecordingToolProxy("t", {"q": lambda **kw: pytest.fail()})
    with pytest.raises(ValueError):
        recorder.call("q", {"v": float("nan")})
    assert not recorder.tape.steps
