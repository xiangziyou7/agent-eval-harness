"""Record sequential tool interactions and replay them without executing a tool."""

import inspect
import json
from collections import Counter
from collections.abc import Awaitable, Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from threading import Lock
from typing import Any, Literal, Self, TypeAlias

from pydantic import Field, model_validator

from ._core import Model, canonical, sha256
from .budget_guard import (
    BudgetExceededError,
    BudgetTracker,
    CircuitOpenError,
    ExecutionBudget,
    HalfOpenCircuitBreaker,
)

Tool: TypeAlias = Callable[..., str | Awaitable[str]]
Status = Literal[
    "ok", "fault_injected", "recorded_error", "budget_blocked", "circuit_open", "tape_mismatch"
]


def _arguments(arguments: dict[str, Any]) -> str:
    text = canonical(arguments)
    if json.loads(text) != arguments:
        raise ValueError("arguments must round-trip as a JSON object")
    return text


class RecordedStep(Model):
    tool_name: str
    args_canonical_json: str
    args_sha256: str
    output: str
    is_error: bool = False
    latency_ms: float = Field(default=0.0, ge=0)

    @model_validator(mode="after")
    def validate_arguments(self) -> Self:
        raw = json.loads(self.args_canonical_json)
        if (
            not isinstance(raw, dict)
            or canonical(raw) != self.args_canonical_json
            or sha256(self.args_canonical_json) != self.args_sha256
        ):
            raise ValueError("recorded arguments or digest inconsistent")
        return self


class ReplayTape(Model):
    tape_id: str
    steps: tuple[RecordedStep, ...]

    def digest(self) -> str:
        return sha256(self.to_jsonl())

    def to_jsonl(self) -> str:
        header = canonical({"tape_id": self.tape_id})
        return "\n".join([header, *(canonical(s.model_dump()) for s in self.steps)]) + "\n"

    @classmethod
    def from_jsonl(cls, data: str) -> Self:
        rows = [line for line in data.splitlines() if line.strip()]
        if not rows:
            raise ValueError("empty replay tape")
        header = json.loads(rows[0])
        if not isinstance(header, dict) or set(header) != {"tape_id"}:
            raise ValueError("invalid tape header")
        return cls(
            tape_id=header["tape_id"],
            steps=tuple(RecordedStep.model_validate_json(row) for row in rows[1:]),
        )


class FaultRule(Model):
    tool_name: str
    fault_type: Literal["timeout", "http_5xx", "malformed_json", "disconnect", "truncate"]
    trigger_on_calls: tuple[int, ...] = (1,)
    truncate_chars: int = Field(default=32, ge=0)
    message: str = ""

    @model_validator(mode="after")
    def positive_ordinals(self) -> Self:
        if any(i < 1 for i in self.trigger_on_calls):
            raise ValueError("call ordinals start at one")
        return self


class ReplayEvent(Model):
    step_index: int
    tool_name: str
    args_sha256: str
    status: Status
    detail: str = ""


class ReplayReport(Model):
    tape_id: str
    tape_digest: str
    passed: bool
    matched_steps: int
    faults_injected: int
    recovered_faults: int
    events: tuple[ReplayEvent, ...]
    final_output: str | None = None
    error: str | None = None


class ReplayError(RuntimeError):
    pass


class RecordedToolError(ReplayError):
    pass


class InjectedFault(ReplayError):
    pass


class RecordingToolProxy:
    def __init__(self, tape_id: str, tools: Mapping[str, Tool]) -> None:
        self.tape_id = tape_id
        self._tools = dict(tools)
        self._steps: list[RecordedStep] = []
        self._lock = Lock()

    @property
    def tape(self) -> ReplayTape:
        return ReplayTape(tape_id=self.tape_id, steps=tuple(self._steps))

    @contextmanager
    def _record(self, name: str, args: dict[str, Any]) -> Iterator[Callable[[str], None]]:
        tool_args = _arguments(args)
        if not self._lock.acquire(blocking=False):
            raise ReplayError("tapes require sequential tool calls")

        def append(output: str, is_error: bool = False) -> None:
            self._steps.append(
                RecordedStep(
                    tool_name=name,
                    args_canonical_json=tool_args,
                    args_sha256=sha256(tool_args),
                    output=output,
                    is_error=is_error,
                )
            )

        try:
            yield append
        except Exception as exc:
            append(str(exc), True)
            raise
        finally:
            self._lock.release()

    def call(self, tool_name: str, arguments: dict[str, Any]) -> str:
        with self._record(tool_name, arguments) as save:
            value = self._tools[tool_name](**arguments)
            if not isinstance(value, str):
                if inspect.iscoroutine(value):
                    value.close()
                raise TypeError("call requires a synchronous text tool")
            save(value)
            return value

    async def acall(self, tool_name: str, arguments: dict[str, Any]) -> str:
        with self._record(tool_name, arguments) as save:
            value = self._tools[tool_name](**arguments)
            output = value if isinstance(value, str) else await value
            save(output)
            return output


class ReplayToolProxy:
    def __init__(
        self,
        tape: ReplayTape,
        *,
        faults: Sequence[FaultRule] = (),
        budget: ExecutionBudget | BudgetTracker | None = None,
        breaker: HalfOpenCircuitBreaker | None = None,
    ) -> None:
        self.tape = tape
        self._rules = tuple(faults)
        self._budget = BudgetTracker(budget) if isinstance(budget, ExecutionBudget) else budget
        self._breaker = breaker
        self._cursor = 0
        self._attempts: Counter[str] = Counter()
        self._pending_faults = 0
        self._recovered = 0
        self._events: list[ReplayEvent] = []
        self._lock = Lock()

    def call(self, tool_name: str, arguments: dict[str, Any]) -> str:
        with self._lock:
            return self._call(tool_name, arguments)

    def _call(self, name: str, args: dict[str, Any]) -> str:
        digest = sha256(_arguments(args))
        index = self._cursor

        def event(status: Status, detail: str = "") -> None:
            self._events.append(
                ReplayEvent(
                    step_index=index,
                    tool_name=name,
                    args_sha256=digest,
                    status=status,
                    detail=detail,
                )
            )

        if index >= len(self.tape.steps):
            event("tape_mismatch", "tape exhausted")
            raise ReplayError("tape exhausted")
        step = self.tape.steps[index]
        if step.tool_name != name or step.args_sha256 != digest:
            event("tape_mismatch", "tool or arguments differ")
            raise ReplayError("tool or arguments differ")
        if self._budget:
            try:
                self._budget.record_tool_call(name, args)
            except BudgetExceededError as exc:
                event("budget_blocked", exc.reason)
                raise
        breaker = self._breaker
        try:
            ticket = breaker.acquire() if breaker else None
        except CircuitOpenError:
            event("circuit_open")
            raise
        self._attempts[name] += 1
        rule = next(
            (
                r
                for r in self._rules
                if r.tool_name == name and self._attempts[name] in r.trigger_on_calls
            ),
            None,
        )
        if rule is not None:
            self._pending_faults += 1
            event("fault_injected", rule.fault_type)
            if breaker:
                breaker.record_failure(ticket)
            if rule.fault_type == "truncate":
                return step.output[: rule.truncate_chars]
            if rule.fault_type == "malformed_json":
                return "{"
            if rule.fault_type == "timeout":
                raise TimeoutError(rule.message or "injected timeout")
            if rule.fault_type == "disconnect":
                raise ConnectionError(rule.message or "injected disconnect")
            raise InjectedFault(rule.message or "HTTP 503")
        self._cursor += 1
        self._recovered += self._pending_faults
        self._pending_faults = 0
        if step.is_error:
            event("recorded_error")
            if breaker:
                breaker.record_failure(ticket)
            raise RecordedToolError(step.output)
        event("ok")
        if breaker:
            breaker.record_success(ticket)
        return step.output

    async def acall(self, tool_name: str, arguments: dict[str, Any]) -> str:
        return self.call(tool_name, arguments)

    def report(self, final_output: str | None = None, error: str | None = None) -> ReplayReport:
        if error is None and self._cursor != len(self.tape.steps):
            error = "unconsumed tape steps"
        blocked = any(e.status in {"tape_mismatch", "budget_blocked"} for e in self._events)
        return ReplayReport(
            tape_id=self.tape.tape_id,
            tape_digest=self.tape.digest(),
            passed=error is None and not blocked,
            matched_steps=self._cursor,
            faults_injected=sum(e.status == "fault_injected" for e in self._events),
            recovered_faults=self._recovered,
            events=tuple(self._events),
            final_output=final_output,
            error=error,
        )


class ReplayDriver:
    @staticmethod
    def record(
        tape_id: str, tools: Mapping[str, Tool], workflow: Callable[[RecordingToolProxy], str]
    ) -> ReplayTape:
        proxy = RecordingToolProxy(tape_id, tools)
        workflow(proxy)
        return proxy.tape

    @staticmethod
    async def arecord(
        tape_id: str,
        tools: Mapping[str, Tool],
        workflow: Callable[[RecordingToolProxy], Awaitable[str]],
    ) -> ReplayTape:
        proxy = RecordingToolProxy(tape_id, tools)
        await workflow(proxy)
        return proxy.tape

    @staticmethod
    def replay(
        tape: ReplayTape,
        workflow: Callable[[ReplayToolProxy], str],
        *,
        faults: Sequence[FaultRule] = (),
        budget: ExecutionBudget | BudgetTracker | None = None,
        breaker: HalfOpenCircuitBreaker | None = None,
    ) -> ReplayReport:
        proxy = ReplayToolProxy(tape, faults=faults, budget=budget, breaker=breaker)
        try:
            return proxy.report(final_output=workflow(proxy))
        except Exception as exc:  # noqa: BLE001 - failed workflows produce replay evidence
            return proxy.report(error=f"{type(exc).__name__}: {exc}")

    @staticmethod
    async def areplay(
        tape: ReplayTape,
        workflow: Callable[[ReplayToolProxy], Awaitable[str]],
        *,
        faults: Sequence[FaultRule] = (),
        budget: ExecutionBudget | BudgetTracker | None = None,
        breaker: HalfOpenCircuitBreaker | None = None,
    ) -> ReplayReport:
        proxy = ReplayToolProxy(tape, faults=faults, budget=budget, breaker=breaker)
        try:
            return proxy.report(final_output=await workflow(proxy))
        except Exception as exc:  # noqa: BLE001 - preserve cancellation, report workflow errors
            return proxy.report(error=f"{type(exc).__name__}: {exc}")
