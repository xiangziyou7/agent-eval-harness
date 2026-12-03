"""Seeded, offline MCP schema probes with independent JSON Schema expectations."""

import math
import random
from collections.abc import Callable, Iterator
from copy import deepcopy
from itertools import islice
from typing import Any

from pydantic import ValidationError, field_serializer

from ._core import Model
from .mcp_verifier import (
    MCPContractVerifier,
    MCPToolSchema,
    _format_ok,
    _pattern,
    _resolve,
    _unique_key,
    verify_tool_specs,
)


class FuzzCase(Model):
    case_id: str
    tool_name: str
    mutation_kind: str
    arguments: dict[str, Any]
    expect_valid: bool
    target_field: str | None = None

    @field_serializer("arguments", when_used="json")
    def _wire_arguments(self, value: dict[str, Any]) -> dict[str, Any]:
        # NaN cannot appear in JSON. The mutation kind identifies this wire marker.
        def wire(v: Any) -> Any:
            if isinstance(v, float) and math.isnan(v):
                return "NaN"
            if isinstance(v, dict):
                return {k: wire(x) for k, x in v.items()}
            if isinstance(v, list):
                return [wire(x) for x in v]
            return v

        return {k: wire(v) for k, v in value.items()}


class FuzzSuiteResult(Model):
    tool_name: str
    seed: int
    total_cases: int
    valid_cases_generated: int
    invalid_cases_generated: int
    contract_mismatches: int
    handler_crashes: int
    passed: bool
    cases: list[FuzzCase]
    failures: list[dict[str, Any]]


_FORMATS = {
    "uuid": "00000000-0000-4000-8000-000000000001",
    "uri": "urn:example:item",
    "email": "a@example.invalid",
    "date-time": "2000-01-01T00:00:00Z",
}


def _accepts(node: Any, value: Any) -> bool:
    """Independent predicate over the preflighted, inlined MCP schema subset."""
    if isinstance(node, bool):
        return node
    if "type" in node:
        types = node["type"] if isinstance(node["type"], list) else [node["type"]]
        kind = {
            str: "string",
            bool: "boolean",
            int: "integer",
            float: "number",
            list: "array",
            dict: "object",
            type(None): "null",
        }[type(value)]
        if kind not in types and not (kind == "integer" and "number" in types):
            return False
    if "const" in node and _unique_key(node["const"]) != _unique_key(value):
        return False
    if "enum" in node and all(_unique_key(x) != _unique_key(value) for x in node["enum"]):
        return False
    if not all(_accepts(s, value) for s in node.get("allOf", [])):
        return False
    if "anyOf" in node and not any(_accepts(s, value) for s in node["anyOf"]):
        return False
    if "oneOf" in node and sum(_accepts(s, value) for s in node["oneOf"]) != 1:
        return False
    if isinstance(value, dict):
        props = node.get("properties", {})
        extra = node.get("additionalProperties", True)
        return value.keys() >= set(node.get("required", [])) and all(
            _accepts(props.get(k, extra), v) for k, v in value.items()
        )
    if isinstance(value, list):
        return (
            node.get("minItems", 0) <= len(value) <= node.get("maxItems", len(value))
            and (not node.get("uniqueItems") or len(set(map(_unique_key, value))) == len(value))
            and all(_accepts(node.get("items", True), x) for x in value)
        )
    if isinstance(value, str):
        if "pattern" in node:
            try:
                _pattern(node["pattern"]).validate_python(value)
            except ValidationError:
                return False
        return node.get("minLength", 0) <= len(value) <= node.get(
            "maxLength", len(value)
        ) and _format_ok(node.get("format", ""), value)
    if type(value) in (int, float):
        return bool(
            node.get("minimum", value) <= value <= node.get("maximum", value)
            and node.get("exclusiveMinimum", -math.inf)
            < value
            < node.get("exclusiveMaximum", math.inf)
        )
    return True


def _inline(node: Any, root: dict[str, Any]) -> Any:
    """Resolve only local pointers, following the verifier's root and nullable conventions."""
    while (
        isinstance(node, dict)
        and "$ref" in node
        and not node.keys()
        - {"$ref", "$defs", "definitions", "$schema", "$id", "description", "title"}
    ):
        node = _resolve(root, node["$ref"])
    if isinstance(node, bool):
        return node
    result = {
        k: v
        for k, v in node.items()
        if k not in ("$ref", "$defs", "definitions", "$schema", "$id", "nullable")
    }
    if node.get("nullable") and "type" in node:
        types = node["type"]
        result["type"] = [*(types if isinstance(types, list) else [types]), "null"]
    for key in ("anyOf", "oneOf", "allOf"):
        if key in node:
            result[key] = [_inline(child, root) for child in node[key]]
    if "$ref" in node:
        result.setdefault("allOf", []).append(_inline(_resolve(root, node["$ref"]), root))
    if "properties" in node:
        result["properties"] = {k: _inline(v, root) for k, v in node["properties"].items()}
    for key in ("items", "additionalProperties"):
        if key in node:
            result[key] = _inline(node[key], root)
    return result


def _variants(node: Any) -> Iterator[list[dict[str, Any]]]:
    """Yield conjunctions of local constraints, one choice per alternative."""
    if isinstance(node, bool):
        if node:
            yield []
        return
    groups = [[part] for part in node.get("allOf", [])]
    groups += [node[k] for k in ("anyOf", "oneOf") if k in node]

    def extend(i: int, parts: list[dict[str, Any]]) -> Iterator[list[dict[str, Any]]]:
        if i == len(groups):
            yield parts
        else:
            for branch in groups[i]:
                for variant in _variants(branch):
                    yield from extend(i + 1, parts + variant)

    yield from extend(0, [node])


def _properties(parts: list[dict[str, Any]]) -> dict[str, Any]:
    names = sorted({name for p in parts for name in p.get("properties", {})})
    return {
        k: {
            "allOf": [
                p.get("properties", {}).get(k, p.get("additionalProperties", True)) for p in parts
            ]
        }
        for k in names
    }


def _bounded_length(n: int) -> int:
    if n > 65536:
        raise ValueError("fixture length exceeds the 65536 element generation limit")
    return n


def _values(
    node: Any, full: bool, *, object_only: bool = False, variety: int = 64
) -> Iterator[Any]:
    for parts in _variants(node):
        for value in _candidates(parts, full, object_only, variety):
            if (not object_only or isinstance(value, dict)) and _accepts(node, value):
                yield value


def _objects(parts: list[dict[str, Any]], full: bool, variety: int) -> Iterator[dict[str, Any]]:
    props = _properties(parts)
    required = {k for p in parts for k in p.get("required", [])}
    all_keys = set(props) | required
    choices = [all_keys, required] if full else [required, all_keys]
    for keys in choices[:1] if all_keys == required else choices:
        obj = {}
        alternatives = {}
        for k in sorted(keys):
            values = _values(props.get(k, {}), full, variety=variety)
            try:
                obj[k] = next(values)
            except StopIteration:
                if k in required:
                    break
            else:
                alternatives[k] = values
        else:
            yield obj
            # Overlapping oneOf branches may share the first property witness.
            for k, values in alternatives.items():
                for alternative in values:
                    yield obj | {k: alternative}


def _strings(parts: list[dict[str, Any]], variety: int) -> Iterator[str]:
    length = _bounded_length(max((p.get("minLength", 0) for p in parts), default=0))
    for p in parts:
        kind = p.get("format")
        if kind not in _FORMATS:
            continue
        yield _FORMATS[kind]
        for i in range(variety):
            if kind == "uuid":
                yield f"00000000-0000-4000-8000-{i:012x}"
            elif kind == "email":
                yield format(i, "x").rjust(max(1, length - 2), "a") + "@b"
            elif kind == "uri":
                yield "x:" + format(i, "x").rjust(max(0, length - 2), "a")
            else:
                yield "2000-01-01T00:00:00." + str(i).rjust(max(1, length - 21), "0") + "Z"
    yield "a" * length
    for i in range(variety):
        yield format(i, "x").rjust(length, "a")


def _candidates(
    parts: list[dict[str, Any]], full: bool, object_only: bool, variety: int
) -> Iterator[Any]:
    kinds = (
        {"object"}
        if object_only
        else {"object", "array", "integer", "number", "string", "boolean", "null"}
    )
    for p in parts:
        if "type" in p:
            types = p["type"] if isinstance(p["type"], list) else [p["type"]]
            kinds &= set(types) | ({"integer"} if "number" in types else set())
        if "const" in p:
            yield p["const"]
            return
        if "enum" in p:
            yield from p["enum"]
            return
    if "object" in kinds:
        yield from _objects(parts, full, variety)
    if "string" in kinds:
        yield from _strings(parts, variety)
    if "integer" in kinds or "number" in kinds:
        bounds = [
            p[k]
            for p in parts
            for k in ("minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum")
            if k in p
        ]
        if bounds:
            lo, hi = min(bounds), max(bounds)
            yield (lo + hi) / 2
        for boundary in [*bounds, 0]:
            start = math.floor(boundary)
            yield boundary
            for offset in range(1, variety + 1):
                yield start + offset
                yield start - offset
            yield math.nextafter(boundary, math.inf)
            yield math.nextafter(boundary, -math.inf)
        yield 0.5
    if "boolean" in kinds:
        yield False
        yield True
    if "null" in kinds:
        yield None
    if "array" in kinds:
        size = _bounded_length(max((p.get("minItems", 0) for p in parts), default=0))
        items = {"allOf": [p["items"] for p in parts if "items" in p]}
        if not size:
            yield []
        elif any(p.get("uniqueItems") for p in parts):
            entries = {}
            for item in _values(items, full, variety=max(variety, size)):
                entries[_unique_key(item)] = item
                if len(entries) == size:
                    yield list(entries.values())
                    break
        else:
            for item in islice(_values(items, full), 1):
                yield [item] * size


def _probes(node: Any, value: Any) -> Iterator[tuple[str, Any]]:
    # Prefer a boolean probe on numeric fields to exercise Python's int subclass.
    wrong_types: tuple[Any, ...] = (True, None, 0, "", [], {})
    for other in wrong_types:
        if type(other) is not type(value):
            yield "wrong_type", other
    if type(value) in (int, float):
        yield "non_finite", math.nan
    if isinstance(value, str):
        yield "control_character", "\x00"
        yield "control_character", "\x1f"
    for parts in _variants(node):
        for p in parts:
            for key, offset in (
                ("minimum", -1),
                ("maximum", 1),
                ("exclusiveMinimum", 0),
                ("exclusiveMaximum", 0),
            ):
                if key in p:
                    yield key, p[key] + offset
            for key, offset in (("minLength", -1), ("maxLength", 1)):
                if key in p and p[key] + offset >= 0:
                    yield key, "a" * _bounded_length(p[key] + offset)
            if "format" in p:
                yield "invalid_format", "invalid format"
            for key in ("enum", "const"):
                if key in p:
                    forbidden = p["enum"] if key == "enum" else [p["const"]]
                    excluded = {_unique_key(v) for v in forbidden}
                    # Keep the declared type and bounds when the remaining domain
                    # contains another value. This isolates enum/const enforcement.
                    constraints = [
                        {
                            k: v
                            for k, v in part.items()
                            if k not in ("enum", "const", "allOf", "anyOf", "oneOf")
                        }
                        for part in parts
                    ]
                    other = next(
                        (
                            v
                            for v in _values(
                                {"allOf": constraints}, False, variety=max(64, len(forbidden) + 1)
                            )
                            if type(v) is type(value) and _unique_key(v) not in excluded
                        ),
                        "outside",
                    )
                    while isinstance(other, str) and other in forbidden:
                        other += "_"
                    yield "invalid_" + key, other
            if isinstance(value, list):
                item = value[0] if value else next(_values(p.get("items", True), False), None)
                if p.get("uniqueItems"):
                    yield (
                        "duplicate_items",
                        [*value[:-1], item] if len(value) >= 2 else [item, item],
                    )
                if p.get("minItems", 0):
                    yield "minItems", value[: p["minItems"] - 1]
                if "maxItems" in p:
                    yield "maxItems", [item] * _bounded_length(p["maxItems"] + 1)


def _mutations(
    node: Any, obj: dict[str, Any], rng: random.Random, prefix: str = ""
) -> Iterator[tuple[str, str, dict[str, Any]]]:
    for parts in _variants(node):
        required = sorted({key for p in parts for key in p.get("required", [])})
        for key in required:
            if key in obj:
                yield "missing_required", prefix + key, {k: v for k, v in obj.items() if k != key}
        if any(p.get("additionalProperties") is False for p in parts):
            key = "undeclared"
            while key in _properties(parts) or key in obj:
                key += "_"
            yield "additional_property", prefix + key, obj | {key: 0}
        fields = list(_properties(parts).items())
        rng.shuffle(fields)
        for key, prop in fields:
            if key not in obj:
                continue
            val = obj[key]
            for kind, other in _probes(prop, val):
                yield kind, prefix + key, obj | {key: other}
            if isinstance(val, dict):
                for kind, field, nested in _mutations(prop, val, rng, prefix + key + "."):
                    yield kind, field, obj | {key: nested}


class MCPContractFuzzer:
    def __init__(self, seed: int = 0) -> None:
        self.seed = seed

    def generate_cases(self, schema: MCPToolSchema, *, max_cases: int = 64) -> list[FuzzCase]:
        if max_cases < 1:
            raise ValueError("max_cases must be positive")
        report = verify_tool_specs([schema])
        if not report.passed:
            raise ValueError(f"invalid tool schema: {report.violations[0].code}")
        node = _inline(schema.input_schema, schema.input_schema)
        cases: list[FuzzCase] = []

        def add(kind: str, args: dict[str, Any], valid: bool, field: str | None = None) -> None:
            cases.append(
                FuzzCase(
                    case_id=f"{schema.name}-{len(cases):03}",
                    tool_name=schema.name,
                    mutation_kind=kind,
                    arguments=deepcopy(args),
                    expect_valid=valid,
                    target_field=field,
                )
            )

        for full in (False, True):
            payload = next(_values(node, full, object_only=True), None)
            if payload is None:
                raise ValueError("cannot synthesize a valid object for this schema")
            add("full_valid" if full else "minimal_valid", payload, True)
            if len(cases) == max_cases:
                return cases
        seen = set()
        for kind, field, args in _mutations(node, cases[-1].arguments, random.Random(self.seed)):
            valid = kind != "non_finite" and _accepts(node, args)
            if valid and kind != "control_character":
                continue
            # A single wrong type suffices for each field. Other probes may exercise
            # distinct boundaries on the same property in different schema branches.
            key = (field, kind, "" if kind == "wrong_type" else repr(args))
            if key not in seen:
                add(kind, args, valid, field)
                seen.add(key)
                if len(cases) == max_cases:
                    break
        return cases

    def fuzz_tool(
        self,
        schema: MCPToolSchema,
        handler: Callable[[dict[str, Any]], Any] | None = None,
        *,
        max_cases: int = 64,
    ) -> FuzzSuiteResult:
        cases = self.generate_cases(schema, max_cases=max_cases)
        failures: list[dict[str, Any]] = []
        crashes = mismatches = 0
        verifier = MCPContractVerifier()
        for case in cases:
            issues = verifier.verify_arguments(schema, case.arguments)
            if (not issues) != case.expect_valid:
                mismatches += 1
                failures.append(
                    {
                        "case_id": case.case_id,
                        "kind": "input_contract",
                        "codes": [v.code for v in issues],
                    }
                )
            elif handler is not None and case.expect_valid:
                try:
                    result = handler(deepcopy(case.arguments))
                except Exception as exc:  # noqa: BLE001 - arbitrary handler failures are test results.
                    crashes += 1
                    failures.append(
                        {
                            "case_id": case.case_id,
                            "kind": "handler_crash",
                            "exception": type(exc).__name__,
                        }
                    )
                    continue
                errors = verifier.verify_output(schema, result)
                if errors:
                    mismatches += 1
                    failures.append(
                        {
                            "case_id": case.case_id,
                            "kind": "output_contract",
                            "codes": [v.code for v in errors],
                        }
                    )
        valid = sum(case.expect_valid for case in cases)
        return FuzzSuiteResult(
            tool_name=schema.name,
            seed=self.seed,
            total_cases=len(cases),
            valid_cases_generated=valid,
            invalid_cases_generated=len(cases) - valid,
            contract_mismatches=mismatches,
            handler_crashes=crashes,
            passed=not failures,
            cases=cases,
            failures=failures,
        )
