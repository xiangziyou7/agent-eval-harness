import asyncio

import pytest

from agent_eval_harness import (
    BudgetExceededError,
    BudgetTracker,
    CircuitOpenError,
    CircuitState,
    ExecutionBudget,
    HalfOpenCircuitBreaker,
    LoopOscillationError,
    MonotonicRepairGate,
    RepairTool,
    VerifierScore,
)


@pytest.mark.parametrize(
    ("cap", "args"),
    [
        ("max_steps", {}),
        ("max_tool_calls", {}),
        ("max_cost_usd", {"cost_usd": 1}),
        ("max_input_tokens", {"input_tokens": 1}),
        ("max_output_tokens", {"output_tokens": 1}),
    ],
)
def test_cap_admission_is_atomic(cap, args):
    tracker = BudgetTracker(ExecutionBudget(**{cap: 1}), clock=lambda: 0)
    snapshot = tracker.record_tool_call("read", {}, **args)
    with pytest.raises(BudgetExceededError) as exc:
        tracker.record_tool_call("read", {}, **args)
    assert exc.value.reason == cap and tracker.snapshot() == snapshot
    assert exc.value.snapshot.steps == 2


def test_wall_clock_boundary():
    now = [10.0]
    tracker = BudgetTracker(ExecutionBudget(max_wall_seconds=1), clock=lambda: now[0])
    now[0] += 1
    assert tracker.record_step().wall_seconds == 1
    now[0] += 0.1
    with pytest.raises(BudgetExceededError, match="max_wall_seconds"):
        tracker.record_step()


def test_negative_usage_cannot_restore_budget():
    tracker = BudgetTracker(ExecutionBudget())
    with pytest.raises(ValueError):
        tracker.record_step(input_tokens=-100)
    with pytest.raises(ValueError):
        tracker.record_step(cost_usd=float("nan"))
    assert tracker.snapshot().steps == 0


def test_repeated_call_counts_ignore_key_order():
    tracker = BudgetTracker(ExecutionBudget(max_consecutive_identical_calls=2))
    tracker.record_tool_call("x", {"a": 1, "b": 2})
    tracker.record_tool_call("x", {"b": 2, "a": 1})
    with pytest.raises(LoopOscillationError, match="identical_calls"):
        tracker.record_tool_call("x", {"a": 1, "b": 2})
    assert tracker.record_tool_call("x", {"a": 2}).tool_calls == 3


def test_oscillation_depends_on_arguments():
    tracker = BudgetTracker(ExecutionBudget(max_oscillation_cycles=3))
    for x in [0, 1, 0, 1, 0]:
        tracker.record_tool_call("next", {"page": x})
    with pytest.raises(LoopOscillationError, match="alternating_calls"):
        tracker.record_tool_call("next", {"page": 1})
    assert tracker.record_tool_call("next", {"page": 2}).steps == 6


def test_transient_error_remains_closed_and_success_resets_count():
    b = HalfOpenCircuitBreaker(failure_threshold=2)
    b.record_failure(b.acquire())
    assert b.state == CircuitState.CLOSED
    with b.probe():
        pass
    b.record_failure(b.acquire())
    assert b.state == CircuitState.CLOSED


@pytest.mark.parametrize("outcome", ["failure", "cancellation"])
def test_half_open_refresh_and_late_reports(outcome):
    now = [0.0]
    b = HalfOpenCircuitBreaker(1, 5, clock=lambda: now[0])
    stale = b.acquire()
    b.record_failure(b.acquire())
    now[0] = 5.0
    probe = b.acquire()
    assert b.state == CircuitState.HALF_OPEN
    with pytest.raises(CircuitOpenError):
        b.acquire()
    now[0] += 2
    getattr(b, "record_" + outcome)(probe)
    b.record_success(stale)
    assert b.state == CircuitState.OPEN and b.open_until == 12
    now[0] = 11.9
    with pytest.raises(CircuitOpenError):
        b.acquire()
    now[0] = 12.0
    b.record_success(b.acquire())
    assert b.state == CircuitState.CLOSED


def test_context_manager_cancellation_reopens_probe():
    b = HalfOpenCircuitBreaker(1, 0, clock=lambda: 3.0)
    b.record_failure(b.acquire())
    with pytest.raises(asyncio.CancelledError), b.probe():
        raise asyncio.CancelledError
    assert b.state == CircuitState.OPEN and b.open_until == 3


def test_multiple_probes_wait_for_all_outcomes():
    b = HalfOpenCircuitBreaker(1, 0, 2)
    b.record_failure(b.acquire())
    a, c = b.acquire(), b.acquire()
    b.record_success(a)
    assert b.state == CircuitState.HALF_OPEN
    b.record_cancellation(c)
    assert b.state == CircuitState.OPEN


def score(items):
    errors = sum(v < 0 for v in items)
    return VerifierScore(passed=not errors, fatal_errors=0, errors=errors, item_count=len(items))


def test_already_clean_calls_no_tool():
    report = MonotonicRepairGate.run(
        [1], [RepairTool("unexpected", lambda _: pytest.fail())], score
    )
    assert report.trace == () and report.final_state == [1]


def test_in_place_mutation_must_roll_back_before_next_tool():
    def drop(items):
        del items[1:]
        return items

    original = [1, 2, 3, -4, -5]
    report = MonotonicRepairGate.run(
        original,
        [RepairTool("discard", drop), RepairTool("fix", lambda xs: list(map(abs, xs)))],
        score,
    )
    assert original == [1, 2, 3, -4, -5]
    assert [d.reason for d in report.trace] == ["retention_floor", "improved"]
    assert report.final_state == [1, 2, 3, 4, 5]


@pytest.mark.parametrize(("target", "commits"), [([], 0), ([1], 1)])
def test_explicit_pruning_still_requires_nonempty(target, commits):
    tool = RepairTool("prune", lambda _: list(target), allow_pruning=True)
    report = MonotonicRepairGate.run([-1] * 5, [tool], score)
    assert report.committed_steps == commits


def test_repair_logs_tool_exception_and_equal_rank():
    def broken(items):
        items.clear()
        raise ValueError("bad tool")

    report = MonotonicRepairGate.run(
        [-1], [RepairTool("bad", broken), RepairTool("noop", list)], score
    )
    assert report.final_state == [-1] and report.rolled_back_steps == 2
    assert [d.reason for d in report.trace] == ["exception:ValueError", "no_improvement"]
