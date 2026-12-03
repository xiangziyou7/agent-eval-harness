"""Decode OTLP/JSON trace exports into native handoff and trajectory evidence."""

import base64
import json
import math
import re
from collections.abc import Mapping
from typing import Any

from .handoff import AgentSpan
from .trajectory import ToolResult, TrajectoryTurn, _call, _content


def _object(value: Any, path: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{path}: expected an object")
    return value


def _array(value: Any, path: str) -> list[Any]:
    if not isinstance(value, list):
        raise TypeError(f"{path}: expected an array")
    return value


def _string(value: Any, path: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{path}: expected a nonempty string")
    return value


def _integer(value: Any, path: str, *, signed: bool) -> int:
    if isinstance(value, str) and re.fullmatch(r"-?[0-9]{1,20}", value):
        value = int(value)
    low, high = (-(2**63), 2**63) if signed else (0, 2**64)
    if type(value) is not int or not low <= value < high:
        raise ValueError(f"{path}: expected a 64-bit integer in range")
    return value


def _attributes(raw: Any, path: str) -> dict[str, Any]:
    attrs = {}
    for i, entry in enumerate(_array(raw, path)):
        item = _object(entry, f"{path}[{i}]")
        key = _string(item.get("key"), f"{path}[{i}].key")
        if key in attrs:
            raise ValueError(f"{path}: duplicate attribute {key}")
        attrs[key] = _any_value(item.get("value"), f"{path}.{key}")
    return attrs


def _any_value(raw: Any, path: str) -> Any:
    obj = _object(raw, path)
    if not obj:
        return None
    if len(obj) != 1:
        raise ValueError(f"{path}: expected one AnyValue field")
    kind, value = next(iter(obj.items()))
    if kind == "stringValue" and isinstance(value, str):
        return value
    if kind == "intValue":
        return _integer(value, path, signed=True)
    if kind == "boolValue" and isinstance(value, bool):
        return value
    if kind == "doubleValue" and type(value) in (int, float) and math.isfinite(value):
        return float(value)
    if kind == "bytesValue" and isinstance(value, str):
        base64.b64decode(value, validate=True)
        return value
    if kind in ("arrayValue", "kvlistValue"):
        entries = _object(value, path).get("values", [])
        if kind == "kvlistValue":
            return _attributes(entries, path)
        return [_any_value(v, f"{path}[{i}]") for i, v in enumerate(_array(entries, path))]
    raise ValueError(f"{path}: invalid AnyValue field {kind}")


def _decode_span(
    raw: Mapping[str, Any], resource: Mapping[str, Any], path: str, prefix: str
) -> tuple[AgentSpan, list[tuple[int, TrajectoryTurn]]]:
    sid = _string(raw.get("spanId"), "spanId")
    name = _string(raw.get("name"), "name")
    parent = raw.get("parentSpanId", "")
    parent_id = None if parent in ("", "0000000000000000") else _string(parent, "parentSpanId")
    attrs = _attributes(raw.get("attributes", []), path + ".attributes")
    agent = next(
        (
            source[key]
            for source in (attrs, resource)
            for key in ("gen_ai.agent.name", "gen_ai.agent.id", "agent.id")
            if key in source
        ),
        name,
    )
    code = _object(raw.get("status", {}), "status").get("code", 0)
    if type(code) is not int or code not in (0, 1, 2):
        raise ValueError("status.code: expected 0, 1 or 2")
    if ("startTimeUnixNano" in raw) != ("endTimeUnixNano" in raw):
        raise ValueError("startTimeUnixNano and endTimeUnixNano must occur together")
    start, end = (
        _integer(raw.get(k, 0), k, signed=False) for k in ("startTimeUnixNano", "endTimeUnixNano")
    )
    usage = []
    for key in ("gen_ai.usage.input_tokens", "gen_ai.usage.output_tokens"):
        value = attrs.get(key, 0)
        if type(value) is not int or value < 0:
            raise ValueError(f"{key}: expected a nonnegative integer")
        usage.append(value)
    tool = attrs.get("gen_ai.tool.name")
    events = []
    if "gen_ai.prompt" in attrs:
        events.append(
            (start, TrajectoryTurn(role="user", content=_content(attrs["gen_ai.prompt"])))
        )
    if attrs.keys() & {
        "gen_ai.tool.name",
        "gen_ai.tool.call.id",
        "gen_ai.tool.arguments",
        "gen_ai.tool.output",
    }:
        tool = _string(tool, "gen_ai.tool.name")
        call_id = prefix + _string(attrs.get("gen_ai.tool.call.id", sid), "gen_ai.tool.call.id")
        call = _call(call_id, tool, attrs.get("gen_ai.tool.arguments", {}))
        events.append((start, TrajectoryTurn(role="assistant", tool_calls=(call,))))
        if "gen_ai.tool.output" in attrs:
            result = ToolResult(
                call_id=call_id,
                name=tool,
                content=_content(attrs["gen_ai.tool.output"]),
                is_error=code == 2,
            )
            # A tool exchange is one transcript unit, including when spans overlap.
            events.append((start, TrajectoryTurn(role="tool", tool_results=(result,))))
    if "gen_ai.completion" in attrs:
        events.append(
            (
                end,
                TrajectoryTurn(
                    role="assistant",
                    content=_content(attrs["gen_ai.completion"]),
                    input_tokens=usage[0],
                    output_tokens=usage[1],
                ),
            )
        )
    metadata = {
        k: raw[k]
        for k in (
            "traceId",
            "spanId",
            "parentSpanId",
            "name",
            "startTimeUnixNano",
            "endTimeUnixNano",
        )
        if k in raw
    }
    return AgentSpan(
        span_id=prefix + sid,
        parent_span_id=prefix + parent_id if parent_id is not None else None,
        agent_id=_string(agent, "agent"),
        status="failed" if code == 2 else "completed",
        tokens_used=sum(usage),
        cost_usd=attrs.get("gen_ai.usage.cost_usd", 0.0),
        handoff_returned=attrs.get("aeh.handoff_returned", True),
        tool_calls=int(tool is not None),
        latency_ms=(end - start) / 1_000_000,
        metadata=metadata | {"attributes": attrs},
    ), events


def from_otlp_json(
    payload: Mapping[str, Any] | str,
) -> tuple[list[AgentSpan], list[TrajectoryTurn]]:
    """Read resource/scope batches, preserving call IDs and missing-result evidence."""
    spans = []
    turns: list[TrajectoryTurn] = []
    traces: dict[str, list[tuple[Mapping[str, Any], Mapping[str, Any], str]]] = {}
    path = "OTLP"
    try:
        root = _object(json.loads(payload) if isinstance(payload, str) else payload, path)
        for i, batch in enumerate(_array(root.get("resourceSpans"), "resourceSpans")):
            path = f"resourceSpans[{i}]"
            group = _object(batch, path)
            resource = _object(group.get("resource", {}), path + ".resource")
            attrs = _attributes(resource.get("attributes", []), path + ".resource.attributes")
            for j, scope in enumerate(_array(group.get("scopeSpans"), path + ".scopeSpans")):
                scope_path = f"resourceSpans[{i}].scopeSpans[{j}]"
                records = _object(scope, scope_path).get("spans")
                for k, row in enumerate(_array(records, scope_path + ".spans")):
                    path = f"{scope_path}.spans[{k}]"
                    record = _object(row, path)
                    trace = _string(record["traceId"], "traceId") if "traceId" in record else ""
                    traces.setdefault(trace, []).append((record, attrs, path))
        for trace, records_in_trace in sorted(traces.items()):
            prefix = trace + "/" if len(traces) > 1 else ""
            events: list[tuple[int, str, int, TrajectoryTurn]] = []
            for record, resource, path in records_in_trace:
                span, exchange = _decode_span(record, resource, path, prefix)
                spans.append(span)
                events.extend((t, span.span_id, n, turn) for n, (t, turn) in enumerate(exchange))
            events.sort(key=lambda event: event[:3])
            turns.extend(turn for _, _, _, turn in events)
    except (TypeError, ValueError, OverflowError, RecursionError) as exc:
        raise ValueError(f"{path}: {exc}") from exc
    return spans, turns
