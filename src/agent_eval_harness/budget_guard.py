"""Cooperative execution limits, circuit admission, and verified repair decisions."""

import math
import time
from collections import deque
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy
from dataclasses import dataclass
from enum import StrEnum
from threading import RLock
from typing import Any, Generic, TypeVar

from pydantic import Field

from ._core import Model, canonical, sha256


class ExecutionBudget(Model):
    max_steps: int | None = Field(default=None, ge=0)
    max_tool_calls: int | None = Field(default=None, ge=0)
    max_input_tokens: int | None = Field(default=None, ge=0)
    max_output_tokens: int | None = Field(default=None, ge=0)
    max_cost_usd: float | None = Field(default=None, ge=0)
    max_wall_seconds: float | None = Field(default=None, ge=0)
    max_consecutive_identical_calls: int = Field(default=3, ge=1)
    max_oscillation_cycles: int = Field(default=2, ge=2)


class BudgetSnapshot(Model):
    steps: int = 0
    tool_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    wall_seconds: float = 0.0


class BudgetExceededError(RuntimeError):
    def __init__(self, reason: str, snapshot: BudgetSnapshot) -> None:
        super().__init__(reason)
        self.reason = reason
        self.snapshot = snapshot


class LoopOscillationError(BudgetExceededError):
    def __init__(self, pattern: str, snapshot: BudgetSnapshot) -> None:
        super().__init__(pattern, snapshot)
        self.pattern = pattern


class BudgetTracker:
    def __init__(
        self, budget: ExecutionBudget, *, clock: Callable[[], float] = time.monotonic
    ) -> None:
        self.budget = budget
        self._clock = clock
        self._start = clock()
        self._usage = BudgetSnapshot()
        self._history: deque[str] = deque(
            maxlen=max(
                budget.max_consecutive_identical_calls + 1, budget.max_oscillation_cycles * 2
            )
        )
        self._lock = RLock()

    def snapshot(self) -> BudgetSnapshot:
        with self._lock:
            return self._usage.model_copy(update={"wall_seconds": self._clock() - self._start})

    def _charge(self, key: str | None, inputs: int, outputs: int, cost: float) -> BudgetSnapshot:
        if any(type(n) is not int or n < 0 for n in (inputs, outputs)):
            raise ValueError("token counts must be non-negative integers")
        if type(cost) not in (int, float) or not math.isfinite(cost) or cost < 0:
            raise ValueError("cost must be finite and non-negative")
        with self._lock:
            prev = self.snapshot()
            usage = BudgetSnapshot(
                steps=prev.steps + 1,
                tool_calls=prev.tool_calls + int(key is not None),
                input_tokens=prev.input_tokens + inputs,
                output_tokens=prev.output_tokens + outputs,
                cost_usd=prev.cost_usd + cost,
                wall_seconds=prev.wall_seconds,
            )
            for field, amount in usage:
                limit = getattr(self.budget, "max_" + field)
                if limit is not None and amount > limit:
                    raise BudgetExceededError("max_" + field, usage)
            if key is not None:
                history = [*self._history, key]
                n = self.budget.max_consecutive_identical_calls + 1
                if len(history) >= n and len(set(history[-n:])) == 1:
                    raise LoopOscillationError("identical_calls", usage)
                n = self.budget.max_oscillation_cycles
                if (
                    len(history) >= 2 * n
                    and history[-1] != history[-2]
                    and history[-2 * n :] == history[-2:] * n
                ):
                    raise LoopOscillationError("alternating_calls", usage)
                self._history.append(key)
            self._usage = usage
            return usage

    def record_step(
        self, *, input_tokens: int = 0, output_tokens: int = 0, cost_usd: float = 0.0
    ) -> BudgetSnapshot:
        return self._charge(None, input_tokens, output_tokens, cost_usd)

    def record_tool_call(
        self,
        tool_name: str,
        arguments: Mapping[str, Any],
        *,
        input_tokens: int = 0,
        output_tokens: int = 0,
        cost_usd: float = 0.0,
    ) -> BudgetSnapshot:
        key = sha256(canonical([tool_name, dict(arguments)]))
        return self._charge(key, input_tokens, output_tokens, cost_usd)


class CircuitState(StrEnum):
    CLOSED = "CLOSED"
    OPEN = "OPEN"
    HALF_OPEN = "HALF_OPEN"


class CircuitOpenError(RuntimeError):
    pass


class HalfOpenCircuitBreaker:
    def __init__(
        self,
        failure_threshold: int = 3,
        cooldown_seconds: float = 30.0,
        half_open_max_probes: int = 1,
        *,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if (
            type(failure_threshold) is not int
            or failure_threshold < 1
            or type(half_open_max_probes) is not int
            or half_open_max_probes < 1
            or not math.isfinite(cooldown_seconds)
            or cooldown_seconds < 0
        ):
            raise ValueError("invalid circuit limits")
        self.failure_threshold = failure_threshold
        self.cooldown_seconds = cooldown_seconds
        self.half_open_max_probes = half_open_max_probes
        self._clock = clock
        self._lock = RLock()
        self.state = CircuitState.CLOSED
        self.open_until = 0.0
        self._failures = 0
        self._serial = 0
        self._active: set[int] = set()
        self._current: ContextVar[int | None] = ContextVar("circuit_ticket", default=None)

    def acquire(self) -> int:
        with self._lock:
            if self.state == CircuitState.OPEN:
                if self._clock() < self.open_until:
                    raise CircuitOpenError("cooldown in progress")
                self.state = CircuitState.HALF_OPEN
            if (
                self.state == CircuitState.HALF_OPEN
                and len(self._active) >= self.half_open_max_probes
            ):
                raise CircuitOpenError("probe limit reached")
            self._serial += 1
            self._active.add(self._serial)
            self._current.set(self._serial)
            return self._serial

    def _finish(self, ticket: int | None, outcome: str) -> None:
        with self._lock:
            ticket = self._current.get() if ticket is None else ticket
            if ticket is None or ticket not in self._active:
                return
            self._active.remove(ticket)
            if outcome == "success":
                self._failures = 0
                if not self._active:
                    self.state = CircuitState.CLOSED
                return
            if outcome == "failure":
                self._failures += 1
            if self.state == CircuitState.HALF_OPEN or self._failures >= self.failure_threshold:
                self.state = CircuitState.OPEN
                self.open_until = self._clock() + self.cooldown_seconds
                self._active.clear()

    def record_success(self, ticket: int | None = None) -> None:
        self._finish(ticket, "success")

    def record_failure(self, ticket: int | None = None) -> None:
        self._finish(ticket, "failure")

    def record_cancellation(self, ticket: int | None = None) -> None:
        self._finish(ticket, "cancelled")

    @contextmanager
    def probe(self) -> Iterator[None]:
        ticket = self.acquire()
        try:
            yield
        except Exception:
            self.record_failure(ticket)
            raise
        except BaseException:
            self.record_cancellation(ticket)
            raise
        else:
            self.record_success(ticket)


class VerifierScore(Model):
    passed: bool
    fatal_errors: int = Field(ge=0)
    errors: int = Field(ge=0)
    item_count: int = Field(ge=0)
    quality_score: float = 0.0

    def rank(self) -> tuple[bool, int, int, float]:
        return (self.passed, -self.fatal_errors, -self.errors, self.quality_score)

    def clean(self) -> bool:
        return self.passed and self.errors == self.fatal_errors == 0


S = TypeVar("S")


@dataclass(frozen=True)
class RepairTool(Generic[S]):
    name: str
    apply: Callable[[S], S]
    allow_pruning: bool = False


class RepairDecision(Model):
    round: int
    tool_name: str
    committed: bool
    reason: str
    candidate_score: VerifierScore | None


@dataclass(frozen=True)
class RepairGateReport(Generic[S]):
    final_state: S
    committed_steps: int
    rolled_back_steps: int
    initial_score: VerifierScore
    final_score: VerifierScore
    trace: tuple[RepairDecision, ...]


class MonotonicRepairGate:
    @staticmethod
    def run(
        initial_state: S,
        tools: Sequence[RepairTool[S]],
        verifier: Callable[[S], VerifierScore],
        *,
        max_rounds: int = 5,
        min_retention_ratio: float = 0.70,
    ) -> RepairGateReport[S]:
        if max_rounds < 0 or not 0 <= min_retention_ratio <= 1:
            raise ValueError("invalid repair limits")
        state = initial_state
        score = initial = verifier(state)
        floor = max(1, int(initial.item_count * min_retention_ratio))
        trace: list[RepairDecision] = []
        for round_index in range(1, max_rounds + 1):
            if score.clean():
                break
            improved = False
            for tool in tools:
                accepted = False
                candidate_score = None
                try:
                    candidate = tool.apply(deepcopy(state))
                    candidate_score = verifier(candidate)
                    if candidate_score.item_count < (1 if tool.allow_pruning else floor):
                        reason = "retention_floor"
                    elif candidate_score.rank() <= score.rank():
                        reason = "no_improvement"
                    else:
                        reason = "improved"
                        accepted = improved = True
                        score, state = candidate_score, candidate
                except Exception as exc:  # noqa: BLE001 - isolate user-supplied repair callbacks
                    reason = f"exception:{type(exc).__name__}"
                trace.append(
                    RepairDecision(
                        round=round_index,
                        tool_name=tool.name,
                        committed=accepted,
                        reason=reason,
                        candidate_score=candidate_score,
                    )
                )
                if score.clean():
                    break
            if not improved:
                break
        count = sum(d.committed for d in trace)
        return RepairGateReport(state, count, len(trace) - count, initial, score, tuple(trace))
