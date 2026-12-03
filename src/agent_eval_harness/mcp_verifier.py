"""Verify the object, array and scalar contracts used in MCP tool payloads."""

import re
from collections import Counter
from collections.abc import Iterator, Sequence
from typing import Any, Literal

from ._core import Model, canonical


class MCPToolSpec(Model):
    name: str
    description: str = ""
    input_schema: dict[str, Any]
    read_only: bool = False


class MCPInvocation(Model):
    tool_name: str
    arguments: dict[str, Any]
    response_text: str | None = None


class ContractViolation(Model):
    code: str
    severity: Literal["error", "warning"]
    tool_name: str
    field_path: str
    message: str


class ContractReport(Model):
    passed: bool
    violations: tuple[ContractViolation, ...]
    tools_checked: int
    invocations_checked: int


_TYPES = {"null", "string", "integer", "number", "boolean", "array", "object"}
_UNSUPPORTED = {
    "$ref",
    "$dynamicRef",
    "$recursiveRef",
    "allOf",
    "anyOf",
    "oneOf",
    "not",
    "const",
    "if",
    "then",
    "else",
    "pattern",
    "minLength",
    "maxLength",
    "multipleOf",
    "exclusiveMinimum",
    "exclusiveMaximum",
    "minItems",
    "maxItems",
    "uniqueItems",
    "contains",
    "prefixItems",
    "patternProperties",
    "propertyNames",
    "minProperties",
    "maxProperties",
    "dependencies",
    "dependentRequired",
    "dependentSchemas",
    "unevaluatedProperties",
    "unevaluatedItems",
    "additionalItems",
}


def _types(schema: dict[str, Any]) -> list[Any]:
    t = schema.get("type", sorted(_TYPES))
    return t if isinstance(t, list) else [t]


def _matches(value: Any, types: list[Any]) -> bool:
    if type(value) is int and "number" in types:
        return True
    names = {
        str: "string",
        int: "integer",
        float: "number",
        bool: "boolean",
        list: "array",
        dict: "object",
        type(None): "null",
    }
    return names.get(type(value)) in types


def _violation(
    name: str, path: str, code: str, message: str, warning: bool = False
) -> ContractViolation:
    return ContractViolation(
        tool_name=name,
        field_path=path,
        code=code,
        message=message,
        severity="warning" if warning else "error",
    )


def _schema_issues(
    name: str, schema: Any, path: str, allow_null: bool, optional: bool = False
) -> Iterator[ContractViolation]:
    if not isinstance(schema, dict):
        yield _violation(name, path, "INVALID_SCHEMA_TYPE", "Expected a schema object")
        return
    for key in sorted(_UNSUPPORTED.intersection(schema)):
        yield _violation(name, path, "UNSUPPORTED_SCHEMA_KEYWORD", f"Unsupported constraint {key}")
    types = _types(schema)
    if not types or any(not isinstance(t, str) or t not in _TYPES for t in types):
        yield _violation(name, path, "INVALID_SCHEMA_TYPE", "Unknown JSON Schema type")
    nullable_default = schema.get("default") is None and (
        schema.get("nullable") is True or (allow_null and optional)
    )
    if "default" in schema and not nullable_default and not _matches(schema["default"], types):
        yield _violation(name, path, "INVALID_DEFAULT_TYPE", "Default has incompatible type")
    if "enum" in schema:
        enum = schema["enum"]
        if not isinstance(enum, list) or not enum or any(not _matches(v, types) for v in enum):
            yield _violation(name, path, "INVALID_ENUM_VALUE", "Expected typed enum values")
    if "type" in schema and "array" in types and "items" not in schema:
        yield _violation(name, path, "ARRAY_MISSING_ITEMS", "Array item schema omitted", True)
    props, required = schema.get("properties", {}), schema.get("required", [])
    if (
        not isinstance(props, dict)
        or not isinstance(required, list)
        or not all(isinstance(k, str) for k in required)
    ):
        yield _violation(name, path, "INVALID_SCHEMA_TYPE", "Malformed properties or required")
        return
    for key in required:
        if key not in props:
            yield _violation(
                name,
                f"{path}.{key}",
                "MISSING_REQUIRED_PROPERTY",
                "Required property has no definition",
            )
    for key, child in props.items():
        yield from _schema_issues(name, child, f"{path}.{key}", allow_null, key not in required)
    if "items" in schema:
        yield from _schema_issues(name, schema["items"], path + "[]", allow_null)
    if isinstance(schema.get("additionalProperties"), dict):
        yield from _schema_issues(name, schema["additionalProperties"], path + ".*", allow_null)
    elif "additionalProperties" in schema and not isinstance(schema["additionalProperties"], bool):
        yield _violation(
            name, path, "INVALID_SCHEMA_TYPE", "Expected boolean or schema for additionalProperties"
        )
    for key in ("minimum", "maximum"):
        if key in schema and type(schema[key]) not in (int, float):
            yield _violation(name, path, "INVALID_SCHEMA_TYPE", f"{key} requires a number")


def verify_tool_specs(
    specs: Sequence[MCPToolSpec], *, allow_null_optional_default: bool = False
) -> ContractReport:
    issues = []
    counts = Counter(s.name for s in specs)
    for name, count in counts.items():
        if count > 1:
            issues.append(_violation(name, "$", "DUPLICATE_TOOL_NAME", "Tool name is ambiguous"))
    for spec in specs:
        issues.extend(
            _schema_issues(spec.name, spec.input_schema, "$", allow_null_optional_default)
        )
    return ContractReport(
        passed=all(v.severity != "error" for v in issues),
        tools_checked=len(specs),
        invocations_checked=0,
        violations=tuple(issues),
    )


# Check individual strings and credential fields so punctuation survives JSON decoding.
_SECRET = re.compile(
    r"(?:\b(?:sk-[a-z0-9_-]{12,}|AIza[\w-]{30,}|AKIA[A-Z0-9]{16}|gh[pousr]_[\w]{16,})"
    r"|\bBearer\s+(?P<bearer>[a-z0-9._~+/\-=]{6,})|-----BEGIN (?:[A-Z0-9 ]+ )?PRIVATE KEY-----"
    r"|\b[a-z][a-z0-9+.-]*://[^/\s:@]+:[^/\s@]+@"
    r"""|(?:["']?\b(?:api[_ -]?key|access[_ -]?token|secret|password|passwd|token)["']?\s*[:=]\s*)"""
    r"""(?P<assigned>["'][^"'\r\n]+["']|[^\s,;}"']+))""",
    re.IGNORECASE,
)
_FIELD = re.compile(
    r"(?:api[_ -]?key|access[_ -]?token|secret|password|passwd|token)", re.IGNORECASE
)


def _masked(value: str) -> bool:
    return value.strip().strip("\"'").casefold() in {
        "",
        "redacted",
        "[redacted]",
        "<redacted>",
    } or (set(value.strip("\"'")) == {"*"})


def _secret(value: Any) -> bool:
    if isinstance(value, dict):
        return any(
            _secret(k)
            or _secret(v)
            or (_FIELD.fullmatch(k) is not None and isinstance(v, str) and not _masked(v))
            for k, v in value.items()
        )
    if isinstance(value, list):
        return any(map(_secret, value))
    if not isinstance(value, str):
        return False
    for match in _SECRET.finditer(value):
        payload = match.group("assigned") or match.group("bearer")
        if payload is None or not _masked(payload):
            return True
    return False


def _enum_equal(left: Any, right: Any) -> bool:
    if type(left) in (int, float) and type(right) in (int, float):
        return bool(left == right)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(_enum_equal(a, b) for a, b in zip(left, right))
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(
            _enum_equal(v, right[k]) for k, v in left.items()
        )
    return canonical(left) == canonical(right)


def _validate(
    name: str, schema: dict[str, Any], value: Any, path: str
) -> Iterator[ContractViolation]:
    if not _matches(value, _types(schema)) and not (
        value is None and schema.get("nullable") is True
    ):
        yield _violation(name, path, "ARG_TYPE_MISMATCH", "Argument has incompatible type")
        return
    if "enum" in schema and not any(_enum_equal(value, e) for e in schema["enum"]):
        yield _violation(name, path, "ARG_ENUM_MISMATCH", "Value outside declared enum")
    if (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and (value < schema.get("minimum", value) or value > schema.get("maximum", value))
    ):
        yield _violation(name, path, "ARG_OUT_OF_RANGE", "Value outside bounds")
    if isinstance(value, list) and "items" in schema:
        for i, entry in enumerate(value):
            yield from _validate(name, schema["items"], entry, f"{path}[{i}]")
    if isinstance(value, dict):
        props = schema.get("properties", {})
        extra = schema.get("additionalProperties", True)
        for key in schema.get("required", []):
            if key not in value:
                yield _violation(name, f"{path}.{key}", "MISSING_REQUIRED_ARG", "Property missing")
        for key, entry in value.items():
            field = f"{path}.{key}" if not _secret(key) else path + ".[redacted]"
            child = props.get(key, extra)
            if child is False:
                yield _violation(name, field, "UNEXPECTED_ARG", "Undeclared property")
            elif isinstance(child, dict):
                yield from _validate(name, child, entry, field)


def verify_invocation(
    spec: MCPToolSpec, invocation: MCPInvocation, *, check_secrets: bool = True
) -> list[ContractViolation]:
    issues = []
    if spec.name != invocation.tool_name:
        issues.append(_violation(invocation.tool_name, "$", "UNKNOWN_TOOL", "Tool name mismatch"))
    invalid = [
        v
        for v in _schema_issues(spec.name, spec.input_schema, "$", False)
        if v.code in {"INVALID_SCHEMA_TYPE", "INVALID_ENUM_VALUE", "UNSUPPORTED_SCHEMA_KEYWORD"}
    ]
    issues.extend(invalid or _validate(spec.name, spec.input_schema, invocation.arguments, "$"))
    if check_secrets:
        for path, value in (
            ("arguments", invocation.arguments),
            ("response_text", invocation.response_text),
        ):
            if _secret(value):
                issues.append(
                    _violation(spec.name, path, "UNREDACTED_SECRET", "Credential pattern detected")
                )
    return issues
