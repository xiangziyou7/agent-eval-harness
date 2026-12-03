"""Normalize provider transcripts, audit call lifetimes and compact whole exchanges."""

import json
import re
from collections import defaultdict, deque
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

from pydantic import Field

from ._core import Model, canonical, jsonl


class ToolCall(Model):
    call_id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    arguments: dict[str, Any]
    malformed_arguments: bool = False


class ToolResult(Model):
    call_id: str = Field(min_length=1)
    name: str | None = None
    content: str
    is_error: bool = False


class Turn(Model):
    role: Literal["system", "user", "assistant", "tool"]
    content: str = ""
    tool_calls: tuple[ToolCall, ...] = ()
    tool_results: tuple[ToolResult, ...] = ()
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)


class Trajectory(Model):
    trajectory_id: str
    turns: tuple[Turn, ...]
    metadata: dict[str, Any] = Field(default_factory=dict)


class IntegrityViolation(Model):
    code: str
    severity: Literal["error", "warning"]
    turn_index: int
    message: str


class TrajectoryAuditReport(Model):
    trajectory_id: str
    passed: bool
    violations: tuple[IntegrityViolation, ...]
    total_turns: int
    total_tool_calls: int
    total_chars: int


def _call(identifier: str, name: str, raw: Any) -> ToolCall:
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except ValueError:
            raw = None
    valid = isinstance(raw, dict)
    return ToolCall(
        call_id=identifier, name=name, arguments=raw if valid else {}, malformed_arguments=not valid
    )


def _content(value: Any) -> str:
    if value is None:
        return ""
    return value if isinstance(value, str) else canonical(value)


def from_openai_messages(trajectory_id: str, messages: Sequence[Mapping[str, Any]]) -> Trajectory:
    turns = []
    for msg in messages:
        content = _content(msg.get("content"))
        if msg["role"] == "tool":
            result = ToolResult(call_id=msg["tool_call_id"], name=msg.get("name"), content=content)
            turns.append(Turn(role="tool", tool_results=(result,)))
        else:
            calls = tuple(
                _call(c["id"], c["function"]["name"], c["function"].get("arguments"))
                for c in msg.get("tool_calls", ())
            )
            turns.append(Turn(role=msg["role"], content=content, tool_calls=calls))
    return Trajectory(trajectory_id=trajectory_id, turns=tuple(turns))


def from_anthropic_messages(
    trajectory_id: str, messages: Sequence[Mapping[str, Any]]
) -> Trajectory:
    turns = []
    for msg in messages:
        blocks = msg.get("content", "")
        role = msg["role"]
        if not isinstance(blocks, list):
            turns.append(Turn(role=role, content=_content(blocks)))
            continue
        texts: list[str] = []
        calls: list[ToolCall] = []
        for block in blocks:
            kind = block["type"]
            if kind == "tool_result":
                if texts or calls:
                    turns.append(Turn(role=role, content="".join(texts), tool_calls=tuple(calls)))
                    texts, calls = [], []
                result = ToolResult(
                    call_id=block["tool_use_id"],
                    content=_content(block.get("content")),
                    is_error=block.get("is_error", False),
                )
                turns.append(Turn(role="tool" if role == "user" else role, tool_results=(result,)))
            elif kind == "text":
                texts.append(block["text"])
            elif kind == "tool_use":
                calls.append(_call(block["id"], block["name"], block.get("input")))
            else:
                texts.append(canonical(block))
        if texts or calls or not blocks:
            turns.append(Turn(role=role, content="".join(texts), tool_calls=tuple(calls)))
    return Trajectory(trajectory_id=trajectory_id, turns=tuple(turns))


def _detect_format(row: dict[str, Any]) -> str:
    for key, fmt in (
        ("turns", "native"),
        ("items", "openai_responses"),
        ("output", "openai_responses"),
        ("input", "openai_responses"),
        ("frames", "mcp_jsonrpc"),
        ("sample", "inspect_ai"),
        ("state", "langgraph"),
        ("channel_values", "langgraph"),
    ):
        if key in row and (key not in {"input", "output"} or "messages" not in row):
            return fmt
    messages = row["messages"]
    if not isinstance(messages, list) or any(not isinstance(m, dict) for m in messages):
        raise ValueError("messages must be a list of objects")
    if any(
        m.get("type") in {"human", "ai", "tool", "system"}
        or m.get("role") in {"human", "ai"}
        or (m.get("role") == "tool" and ("artifact" in m or "status" in m))
        for m in messages
    ):
        return "langgraph"
    if any(
        m.get("type") in {"message", "reasoning", "function_call", "function_call_output"}
        or (
            isinstance(m.get("content"), list)
            and any(
                isinstance(b, dict) and b.get("type") in {"input_text", "output_text"}
                for b in m["content"]
            )
        )
        for m in messages
    ):
        return "openai_responses"
    calls = [c for m in messages for c in (m.get("tool_calls") or ()) if isinstance(c, dict)]
    if any("args" in c and "name" in c for c in calls):
        return "langgraph"
    if any(isinstance(c.get("function"), str) for c in calls) or (
        not any(isinstance(c.get("function"), dict) for c in calls)
        and (
            "scores" in row
            or ("epoch" in row and "id" in row)
            or any(m.get("role") == "tool" and "error" in m for m in messages)
        )
    ):
        return "inspect_ai"
    kinds = {"tool_use", "tool_result", "thinking", "redacted_thinking", "text"}
    anthropic = any(
        isinstance(m.get("content"), list)
        and any(isinstance(b, dict) and b.get("type") in kinds for b in m["content"])
        for m in messages
    )
    openai = any("tool_calls" in m or m["role"] == "tool" for m in messages)
    return "anthropic" if anthropic and not openai else "openai"


def load_trajectory_jsonl(path: Path, *, format: str | None = None) -> list[Trajectory]:
    from .adapters import (
        from_inspect_ai_sample,
        from_langgraph_state,
        from_mcp_jsonrpc_log,
        from_openai_responses,
    )

    formats = {
        "native",
        "openai",
        "anthropic",
        "openai_responses",
        "inspect_ai",
        "langgraph",
        "mcp_jsonrpc",
    }
    if format is not None and format not in formats:
        raise ValueError(f"unknown trajectory format {format!r}")
    out = []
    for number, row in jsonl(path):
        try:
            declared = row.pop("format", None)
            fmt = format or declared or _detect_format(row)
            identifier = row.get("trajectory_id", f"line-{number}")
            if fmt == "native":
                out.append(Trajectory.model_validate_json(canonical(row)))
                continue
            if fmt == "openai_responses":
                if "input" in row or "output" in row:
                    inputs = row.get("input", [])
                    if isinstance(inputs, str):
                        inputs = [{"role": "user", "content": inputs}]
                    outputs = row.get("output", [])
                    if not isinstance(inputs, list) or not isinstance(outputs, list):
                        raise ValueError("expected Responses input and output arrays")
                    items = [*inputs, *outputs]
                else:
                    items = row["items"] if "items" in row else row["messages"]
                out.append(from_openai_responses(identifier, items))
                continue
            if fmt == "inspect_ai":
                sample = row.get("sample", row)
                out.append(
                    from_inspect_ai_sample(
                        sample,
                        trajectory_id=row.get("trajectory_id") if "id" in sample else identifier,
                    )
                )
                continue
            if fmt == "langgraph":
                out.append(from_langgraph_state(identifier, row.get("state", row)))
                continue
            if fmt == "mcp_jsonrpc":
                out.append(from_mcp_jsonrpc_log(identifier, row["frames"]))
                continue
            messages = row["messages"]
            if not isinstance(messages, list) or any(not isinstance(m, dict) for m in messages):
                raise ValueError("messages must be a list of objects")
            loaders = {"openai": from_openai_messages, "anthropic": from_anthropic_messages}
            loader = loaders[fmt]
            out.append(loader(identifier, messages))
        except (ValueError, TypeError, KeyError, AttributeError) as exc:
            raise ValueError(f"{path.name} line {number}: invalid trajectory ({exc})") from exc
    return out


def _chars(turn: Turn) -> int:
    return (
        len(turn.content)
        + sum(len(canonical(c.arguments)) for c in turn.tool_calls)
        + sum(len(r.content) for r in turn.tool_results)
    )


def verify_trajectory_integrity(
    trajectory: Trajectory, *, max_tool_output_chars: int = 65536
) -> TrajectoryAuditReport:
    if max_tool_output_chars < 0:
        raise ValueError("negative tool output limit")
    issues: list[IntegrityViolation] = []
    declared: set[str] = set()
    unanswered: dict[str, deque[int]] = defaultdict(deque)
    answered: set[str] = set()
    pending: set[str] = set()

    def issue(code: str, index: int, message: str, warning: bool = False) -> None:
        issues.append(
            IntegrityViolation(
                code=code,
                severity="warning" if warning else "error",
                turn_index=index,
                message=message,
            )
        )

    for i, turn in enumerate(trajectory.turns):
        result_turn = turn.role in {"tool", "user"} and bool(turn.tool_results)
        if not result_turn and pending:
            for identifier in sorted(pending):
                issue("MISORDERED_TOOL_RESULT", i, f"Expected immediate result for {identifier}")
            pending.clear()
        if turn.tool_results and not result_turn:
            issue("INVALID_TOOL_ROLE", i, "Results require a tool or user turn")
        if turn.tool_calls and turn.role != "assistant":
            issue("INVALID_TOOL_ROLE", i, "Calls require an assistant turn")
        for result in turn.tool_results:
            key = result.call_id
            if key not in declared:
                issue("ORPHAN_TOOL_RESULT", i, key)
            elif unanswered[key]:
                unanswered[key].popleft()
            if key in answered:
                issue("DUPLICATE_TOOL_RESULT", i, key)
            answered.add(key)
            pending.discard(key)
            if len(result.content) > max_tool_output_chars:
                issue("OVERSIZED_TOOL_OUTPUT", i, key, warning=True)
        for call in turn.tool_calls:
            if call.call_id in declared:
                issue("DUPLICATE_TOOL_CALL_ID", i, call.call_id)
            declared.add(call.call_id)
            unanswered[call.call_id].append(i)
            pending.add(call.call_id)
            if call.malformed_arguments:
                issue("MALFORMED_TOOL_ARGUMENTS", i, "Expected a JSON object")
    for key, indices in unanswered.items():
        for index in indices:
            issue("ORPHAN_TOOL_CALL", index, key)
    return TrajectoryAuditReport(
        trajectory_id=trajectory.trajectory_id,
        passed=all(v.severity != "error" for v in issues),
        violations=tuple(issues),
        total_turns=len(trajectory.turns),
        total_tool_calls=sum(len(t.tool_calls) for t in trajectory.turns),
        total_chars=sum(map(_chars, trajectory.turns)),
    )


def _truncate(result: ToolResult, limit: int) -> ToolResult:
    size = len(result.content)
    if size <= limit or re.fullmatch(r"\.\.\.\[truncated [0-9]+ chars\]", result.content):
        return result
    keep = limit
    while True:
        marker = f"...[truncated {size - keep} chars]"
        available = max(0, limit - len(marker))
        if keep <= available:
            break
        keep = available
    return result.model_copy(update={"content": result.content[:keep] + marker})


def compact_trajectory(
    trajectory: Trajectory, *, max_turns: int, max_chars: int, max_tool_result_chars: int = 2000
) -> Trajectory:
    if min(max_turns, max_chars, max_tool_result_chars) < 0:
        raise ValueError("compaction limits must be non-negative")
    leading: list[Turn] = []
    spans: list[list[Turn]] = []
    for turn in trajectory.turns:
        if turn.tool_results:
            turn = turn.model_copy(
                update={
                    "tool_results": tuple(
                        _truncate(r, max_tool_result_chars) for r in turn.tool_results
                    )
                }
            )
        if not spans and turn.role == "system":
            leading.append(turn)
        elif spans and spans[-1][0].tool_calls and turn.tool_results:
            spans[-1].append(turn)
        else:
            spans.append([turn])
    count, chars = len(leading), sum(map(_chars, leading))
    start = len(spans)
    for i in reversed(range(len(spans))):
        count += len(spans[i])
        chars += sum(map(_chars, spans[i]))
        if i < len(spans) - 1 and (count > max_turns or chars > max_chars):
            break
        start = i
    turns = leading + [turn for span in spans[start:] for turn in span]
    return trajectory.model_copy(update={"turns": tuple(turns)})
