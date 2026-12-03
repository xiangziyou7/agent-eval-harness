"""Convert serialized provider records without importing provider SDKs."""

from collections import defaultdict, deque
from collections.abc import Mapping, Sequence
from typing import Any

from .trajectory import ToolCall, ToolResult, Trajectory, Turn, _call, _content


def _objects(value: Any, label: str) -> Sequence[Mapping[str, Any]]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise TypeError(f"{label} must be a sequence of objects")
    if any(not isinstance(item, Mapping) for item in value):
        raise ValueError(f"{label} must contain objects")
    return value


def _text(content: Any) -> str:
    if not isinstance(content, list):
        return _content(content)
    parts = []
    for block in content:
        if isinstance(block, Mapping) and block.get("type") in {
            "text",
            "input_text",
            "output_text",
        }:
            value = block.get("text")
            if not isinstance(value, str):
                raise ValueError("text block requires string text")
            parts.append(value)
        else:
            parts.append(_content(block))
    return "".join(parts)


def from_openai_responses(trajectory_id: str, items: Sequence[Mapping[str, Any]]) -> Trajectory:
    turns: list[Turn] = []
    pending: list[ToolCall] = []
    summaries = []
    for item in _objects(items, "items"):
        kind = item.get("type", "message")
        if kind == "reasoning":
            summaries.append({k: item[k] for k in ("id", "summary") if k in item})
            continue
        if kind == "function_call":
            pending.append(_call(item["call_id"], item["name"], item.get("arguments")))
            continue
        if pending:
            turns.append(Turn(role="assistant", tool_calls=tuple(pending)))
            pending.clear()
        if kind == "message":
            role = item["role"]
            turns.append(
                Turn(role="system" if role == "developer" else role, content=_text(item["content"]))
            )
        elif kind == "function_call_output":
            result = ToolResult(call_id=item["call_id"], content=_text(item["output"]))
            turns.append(Turn(role="tool", tool_results=(result,)))
        else:
            raise ValueError(f"unsupported Responses item type {kind!r}")
    if pending:
        turns.append(Turn(role="assistant", tool_calls=tuple(pending)))
    return Trajectory(
        trajectory_id=trajectory_id,
        turns=tuple(turns),
        metadata={"reasoning": summaries} if summaries else {},
    )


def from_inspect_ai_sample(
    sample: Mapping[str, Any], *, trajectory_id: str | None = None
) -> Trajectory:
    original = sample.get("metadata")
    if original is not None and not isinstance(original, Mapping):
        raise TypeError("sample metadata must be an object")
    metadata = dict(original or {})
    if any(k in metadata and k in sample for k in ("scores", "error")):
        metadata = {"metadata": metadata}
    if "scores" in sample:
        metadata["scores"] = sample["scores"]
    if "error" in sample:
        metadata["error"] = sample["error"]
    turns: list[Turn] = []
    for msg in _objects(sample["messages"], "messages"):
        role = msg["role"]
        content = _text(msg.get("content"))
        if role == "tool":
            error = msg.get("error")
            result = ToolResult(
                call_id=msg["tool_call_id"],
                name=msg.get("function"),
                content=content or _content(error),
                is_error=error is not None,
            )
            turns.append(Turn(role="tool", tool_results=(result,)))
        else:
            calls = tuple(
                _call(c["id"], c["function"], c.get("arguments"))
                for c in _objects(msg.get("tool_calls") or (), "tool_calls")
            )
            turns.append(Turn(role=role, content=content, tool_calls=calls))
    if trajectory_id is None:
        identifier = sample["id"]
        if type(identifier) not in (int, str):
            raise ValueError("sample id must be an integer or string")
        trajectory_id = str(identifier)
    return Trajectory(trajectory_id=trajectory_id, turns=tuple(turns), metadata=metadata)


def from_langgraph_state(trajectory_id: str, state: Mapping[str, Any]) -> Trajectory:
    values = state.get("channel_values", state)
    turns: list[Turn] = []
    artifacts = {}
    for record in _objects(values["messages"], "messages"):
        msg = record.get("data", record)
        kind = record.get("type") or msg["role"]
        role = {"human": "user", "ai": "assistant"}.get(kind, kind)
        content = _text(msg.get("content"))
        if role == "tool":
            identifier = msg["tool_call_id"]
            result = ToolResult(
                call_id=identifier,
                name=msg.get("name"),
                content=content,
                is_error=msg.get("status") == "error",
            )
            if "artifact" in msg:
                artifacts[str(len(turns))] = msg["artifact"]
            turns.append(Turn(role="tool", tool_results=(result,)))
        else:
            calls = tuple(
                _call(c["id"], c["name"], c.get("args"))
                for c in _objects(msg.get("tool_calls", ()), "tool_calls")
            )
            turns.append(Turn(role=role, content=content, tool_calls=calls))
    return Trajectory(
        trajectory_id=trajectory_id,
        turns=tuple(turns),
        metadata={"artifacts": artifacts} if artifacts else {},
    )


def _rpc_id(value: Any) -> str:
    if type(value) is int:
        return str(value)
    if isinstance(value, str):
        # Keep integer IDs distinct from numeric strings, including escaped prefixes.
        return "str:" + value if value.lstrip("-").isdigit() or value.startswith("str:") else value
    raise ValueError("JSON-RPC id must be an integer or string")


def from_mcp_jsonrpc_log(trajectory_id: str, frames: Sequence[Mapping[str, Any]]) -> Trajectory:
    """Place each response beside its request in admission order, including concurrent calls."""
    exchanges: list[list[Turn]] = []
    waiting: dict[str, deque[int | None]] = defaultdict(deque)
    for frame in _objects(frames, "frames"):
        if frame.get("jsonrpc") != "2.0":
            raise ValueError("expected JSON-RPC 2.0 frame")
        if "method" in frame and frame["method"] != "tools/call":
            if "id" in frame:
                waiting[_rpc_id(frame["id"])].append(None)
            continue
        key = _rpc_id(frame["id"])
        if "method" in frame:
            params = frame["params"]
            call = _call(key, params["name"], params.get("arguments", {}))
            waiting[key].append(len(exchanges))
            exchanges.append([Turn(role="assistant", tool_calls=(call,))])
        else:
            if ("error" in frame) == ("result" in frame):
                raise ValueError("response requires exactly one of result and error")
            if waiting[key]:
                index = waiting[key].popleft()
                if index is None:
                    continue
                exchange = exchanges[index]
                name = exchange[0].tool_calls[0].name
            else:
                exchange = []
                exchanges.append(exchange)
                name = None
            failed = "error" in frame
            payload = frame["error" if failed else "result"]
            result = ToolResult(
                call_id=key,
                name=name,
                content=_content(payload),
                is_error=failed or (isinstance(payload, dict) and payload.get("isError", False)),
            )
            exchange.append(Turn(role="tool", tool_results=(result,)))
    return Trajectory(
        trajectory_id=trajectory_id, turns=tuple(t for group in exchanges for t in group)
    )
