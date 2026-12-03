"""Verify the object, array and scalar contracts used in MCP tool payloads."""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Iterator, Sequence
from datetime import datetime
from functools import lru_cache
from typing import TYPE_CHECKING, Annotated, Any, Literal
from urllib.parse import unquote, urlsplit
from uuid import UUID

from pydantic import Field, TypeAdapter, ValidationError

from ._core import Model, canonical

if TYPE_CHECKING:
    from .streaming import RuleRegistry


class MCPToolSpec(Model):
    name: str
    description: str = ""
    input_schema: dict[str, Any]
    read_only: bool = False
    output_schema: dict[str, Any] | None = None


MCPToolSchema = MCPToolSpec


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


MCPAuditReport = ContractReport

_TYPES = {"null", "string", "integer", "number", "boolean", "array", "object"}
_UNSUPPORTED = {
    "$dynamicRef",
    "$recursiveRef",
    "not",
    "if",
    "then",
    "else",
    "multipleOf",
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


def _local_issues(
    name: str, schema: Any, path: str, allow_null: bool, optional: bool, composed: bool
) -> Iterator[ContractViolation]:
    if isinstance(schema, bool):
        return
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
        if key not in props and not composed:
            yield _violation(
                name,
                f"{path}.{key}",
                "MISSING_REQUIRED_PROPERTY",
                "Required property has no definition",
            )
    if "additionalProperties" in schema and not isinstance(
        schema["additionalProperties"], (dict, bool)
    ):
        yield _violation(
            name, path, "INVALID_SCHEMA_TYPE", "Expected boolean or schema for additionalProperties"
        )
    for key in ("minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum"):
        if key in schema and (
            type(schema[key]) not in (int, float)
            or isinstance(schema[key], float)
            and not math.isfinite(schema[key])
        ):
            yield _violation(name, path, "INVALID_SCHEMA_TYPE", f"{key} requires a number")

    for key in ("minLength", "maxLength", "minItems", "maxItems"):
        if key in schema and (type(schema[key]) is not int or schema[key] < 0):
            yield _violation(
                name, path, "INVALID_SCHEMA_TYPE", f"{key} requires a nonnegative integer"
            )
    for key, kind in (("uniqueItems", bool), ("format", str)):
        if key in schema and not isinstance(schema[key], kind):
            yield _violation(name, path, "INVALID_SCHEMA_TYPE", f"Invalid {key}")
    if "pattern" in schema:
        try:
            pattern = schema["pattern"]
            if not isinstance(pattern, str) or len(pattern) > 1024:
                raise ValueError
            _pattern(pattern)
        except ValueError:
            yield _violation(name, path, "INVALID_SCHEMA_TYPE", "Invalid or unsupported pattern")


@lru_cache(maxsize=128)
def _pattern(pattern: str) -> TypeAdapter[str]:
    # Pydantic's Rust regex engine guarantees linear search time for a fixed pattern.
    try:
        return TypeAdapter(Annotated[str, Field(pattern=pattern)])
    except Exception as exc:
        raise ValueError("unsupported regular expression") from exc


def _resolve(root: dict[str, Any], ref: Any) -> dict[str, Any] | bool | None:
    if not isinstance(ref, str) or not ref.startswith("#"):
        return None
    pointer = unquote(ref[1:])
    if not pointer:
        return root
    if not pointer.startswith("/"):
        return None
    node: Any = root
    for part in pointer[1:].split("/"):
        if re.search(r"~(?![01])", part):
            return None
        key = part.replace("~1", "/").replace("~0", "~")
        if isinstance(node, dict):
            node = node.get(key)
        elif (
            isinstance(node, list)
            and re.fullmatch(r"0|[1-9][0-9]*", key)
            and len(key) <= len(str(len(node)))
        ):
            index = int(key)
            node = node[index] if index < len(node) else None
        else:
            return None
    return node if isinstance(node, (dict, bool)) else None


def _schema_issues(
    name: str, root: dict[str, Any], path: str, allow_null: bool
) -> Iterator[ContractViolation]:
    # Definitions are independent entry points. Only applicators and references
    # participate in the active chain; shared definitions in sibling branches are valid.
    pending: list[tuple[Any, str, bool, bool]] = [(root, path, False, False)]
    seen: set[tuple[int, bool, bool]] = set()
    active: set[int] = set()
    while pending:
        node, location, optional, composed = pending.pop()
        stack = [(node, location, optional, composed, False)]
        while stack:
            node, location, optional, composed, leaving = stack.pop()
            identity = id(node)
            if leaving:
                active.remove(identity)
                seen.add((identity, optional, composed))
                continue
            if identity in active:
                yield _violation(name, location, "schema_ref_cycle", "Circular schema reference")
                continue
            if (identity, optional, composed) in seen:
                continue
            shared_properties = composed or (
                isinstance(node, dict)
                and any(key in node for key in ("$ref", "anyOf", "allOf", "oneOf"))
            )
            yield from _local_issues(name, node, location, allow_null, optional, shared_properties)
            if not isinstance(node, dict):
                continue
            active.add(identity)
            stack.append((node, location, optional, composed, True))
            children: list[tuple[Any, str, bool, bool]] = []
            if "$ref" in node:
                target = _resolve(root, node["$ref"])
                if target is None:
                    yield _violation(
                        name, location, "schema_ref_unresolved", "Unresolved internal reference"
                    )
                    # Older consumers recognize this diagnostic for unusable references.
                    yield _violation(
                        name, location, "UNSUPPORTED_SCHEMA_KEYWORD", "Unusable reference"
                    )
                else:
                    children.append((target, location, optional, True))
            for key in ("$defs", "definitions"):
                defs = node.get(key, {})
                if isinstance(defs, dict):
                    pending.extend(
                        (v, f"{location}.{key}.{k}", False, True) for k, v in defs.items()
                    )
                else:
                    yield _violation(
                        name, location, "INVALID_SCHEMA_TYPE", f"{key} requires an object"
                    )
            for key in ("allOf", "anyOf", "oneOf"):
                if key in node:
                    branches = node[key]
                    if not isinstance(branches, list) or not branches:
                        yield _violation(
                            name,
                            location,
                            "INVALID_SCHEMA_TYPE",
                            f"{key} requires a nonempty array",
                        )
                    else:
                        children.extend(
                            (v, f"{location}.{key}[{i}]", optional, True)
                            for i, v in enumerate(branches)
                        )
            props, required = node.get("properties"), node.get("required", [])
            if isinstance(props, dict) and isinstance(required, list):
                children.extend(
                    (v, f"{location}.{k}", k not in required, False) for k, v in props.items()
                )
            if "items" in node:
                children.append((node["items"], location + "[]", False, False))
            if isinstance(node.get("additionalProperties"), dict):
                children.append((node["additionalProperties"], location + ".*", False, False))
            stack.extend((*child, False) for child in reversed(children))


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
        if spec.output_schema is not None:
            issues.extend(
                _schema_issues(
                    spec.name, spec.output_schema, "$output", allow_null_optional_default
                )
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


def _unique_key(value: Any) -> str:
    # JSON numbers compare by value, including numbers nested inside objects or arrays.
    def normalize(v: Any) -> Any:
        if isinstance(v, float) and v.is_integer():
            return int(v)
        if isinstance(v, list):
            return [normalize(item) for item in v]
        if isinstance(v, dict):
            return {k: normalize(item) for k, item in v.items()}
        return v

    return canonical(normalize(value))


def _format_ok(kind: str, value: str) -> bool:
    try:
        if kind == "uuid":
            return str(UUID(value)) == value.lower()
        if kind == "date-time":
            if not re.fullmatch(
                r"\d{4}-\d\d-\d\d[Tt]\d\d:\d\d:\d\d(?:\.\d+)?(?:[Zz]|[+-](?:[01]\d|2[0-3]):[0-5]\d)",
                value,
            ):
                return False
            return datetime.fromisoformat(value.upper()).tzinfo is not None
        if kind == "email":
            local, sep, domain = value.rpartition("@")
            return bool(
                sep
                and re.fullmatch(r"[\w!#$%&'*+/=?^{}|~-]+(?:\.[\w!#$%&'*+/=?^{}|~-]+)*", local)
                and all(
                    re.fullmatch(r"[a-zA-Z0-9](?:[a-zA-Z0-9-]{0,61}[a-zA-Z0-9])?", label)
                    for label in domain.split(".")
                )
            )
        if kind == "uri":
            parsed = urlsplit(value)
            return bool(
                parsed.scheme
                and not re.search(r"[\s<>\x00-\x1f]|%(?![a-fA-F0-9]{2})", value)
                and (parsed.hostname or parsed.scheme not in {"http", "https", "ftp"})
            )
    except ValueError:
        return False
    return True


class _InvocationValidator:
    def __init__(self, name: str, root: dict[str, Any]) -> None:
        self.name = name
        self.root = root
        self.branch_matches: dict[tuple[int, int], bool] = {}

    def matches(self, schema: dict[str, Any] | bool, value: Any) -> bool:
        # A shared definition and value have the same verdict at every path.
        key = id(schema), id(value)
        if key not in self.branch_matches:
            self.branch_matches[key] = next(self.validate(schema, value, "$"), None) is None
        return self.branch_matches[key]

    def validate(
        self, schema: dict[str, Any] | bool, value: Any, path: str
    ) -> Iterator[ContractViolation]:
        while isinstance(schema, dict):
            yield from self.node_issues(schema, value, path)
            if "$ref" not in schema:
                return
            target = _resolve(self.root, schema["$ref"])
            assert target is not None  # Preflight checked every pointer and cycle.
            schema = target
        if not schema:
            yield _violation(self.name, path, "ARG_FALSE_SCHEMA", "Value forbidden by schema")

    def node_issues(
        self, schema: dict[str, Any], value: Any, path: str
    ) -> Iterator[ContractViolation]:
        name = self.name
        for keyword in ("anyOf", "oneOf", "allOf"):
            if keyword not in schema:
                continue
            matches = (self.matches(child, value) for child in schema[keyword])
            if keyword == "anyOf":
                valid = any(matches)
            elif keyword == "allOf":
                valid = all(matches)
            else:
                valid = any(matches) and not any(matches)
            if not valid:
                yield _violation(
                    name, path, "ARG_COMPOSITION_MISMATCH", f"Value does not satisfy {keyword}"
                )
        if not _matches(value, _types(schema)) and not (
            value is None and schema.get("nullable") is True
        ):
            yield _violation(name, path, "ARG_TYPE_MISMATCH", "Argument has incompatible type")
            return
        if "const" in schema and not _enum_equal(value, schema["const"]):
            yield _violation(
                name, path, "ARG_CONST_MISMATCH", "Value differs from declared constant"
            )
        if "enum" in schema and not any(_enum_equal(value, e) for e in schema["enum"]):
            yield _violation(name, path, "ARG_ENUM_MISMATCH", "Value outside declared enum")
        if (
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and (
                value < schema.get("minimum", value)
                or value > schema.get("maximum", value)
                or ("exclusiveMinimum" in schema and value <= schema["exclusiveMinimum"])
                or ("exclusiveMaximum" in schema and value >= schema["exclusiveMaximum"])
            )
        ):
            yield _violation(name, path, "ARG_OUT_OF_RANGE", "Value outside bounds")
        if isinstance(value, str):
            if not schema.get("minLength", 0) <= len(value) <= schema.get("maxLength", len(value)):
                yield _violation(name, path, "ARG_LENGTH", "String length outside bounds")
            if "pattern" in schema:
                try:
                    _pattern(schema["pattern"]).validate_python(value)
                except ValidationError:
                    yield _violation(name, path, "ARG_PATTERN", "String does not match pattern")
            if "format" in schema and not _format_ok(schema["format"], value):
                yield _violation(name, path, "ARG_FORMAT", "String does not match format")
        if isinstance(value, list):
            if not schema.get("minItems", 0) <= len(value) <= schema.get("maxItems", len(value)):
                yield _violation(name, path, "ARG_ITEM_COUNT", "Array size outside bounds")
            if schema.get("uniqueItems") and len({_unique_key(v) for v in value}) != len(value):
                yield _violation(name, path, "ARG_DUPLICATE_ITEM", "Expected unique items")
        if isinstance(value, list) and "items" in schema:
            for i, entry in enumerate(value):
                yield from self.validate(schema["items"], entry, f"{path}[{i}]")
        if isinstance(value, dict):
            props = schema.get("properties", {})
            extra = schema.get("additionalProperties", True)
            for key in schema.get("required", []):
                if key not in value:
                    yield _violation(
                        name, f"{path}.{key}", "MISSING_REQUIRED_ARG", "Property missing"
                    )
            for key, entry in value.items():
                field = f"{path}.{key}" if not _secret(key) else path + ".[redacted]"
                child = props.get(key, extra)
                if child is False:
                    yield _violation(name, field, "UNEXPECTED_ARG", "Undeclared property")
                elif isinstance(child, dict):
                    yield from self.validate(child, entry, field)


def _nonfinite(value: Any) -> bool:
    if isinstance(value, float):
        return not math.isfinite(value)
    if isinstance(value, list):
        return any(map(_nonfinite, value))
    if isinstance(value, dict):
        return any(map(_nonfinite, value.values()))
    return False


def verify_invocation(
    spec: MCPToolSpec,
    invocation: MCPInvocation,
    *,
    check_secrets: bool = True,
    registry: RuleRegistry | None = None,
) -> list[ContractViolation]:
    issues = []
    if spec.name != invocation.tool_name:
        issues.append(_violation(invocation.tool_name, "$", "UNKNOWN_TOOL", "Tool name mismatch"))
    invalid = [
        v
        for v in _schema_issues(spec.name, spec.input_schema, "$", False)
        if v.code
        in {
            "schema_ref_cycle",
            "schema_ref_unresolved",
            "INVALID_SCHEMA_TYPE",
            "INVALID_ENUM_VALUE",
            "UNSUPPORTED_SCHEMA_KEYWORD",
        }
    ]
    if _nonfinite(invocation.arguments):
        invalid.append(_violation(spec.name, "$", "ARG_NONFINITE", "Expected finite JSON numbers"))
    issues.extend(
        invalid
        or _InvocationValidator(spec.name, spec.input_schema).validate(
            spec.input_schema, invocation.arguments, "$"
        )
    )
    if check_secrets:
        for path, value in (
            ("arguments", invocation.arguments),
            ("response_text", invocation.response_text),
        ):
            if _secret(value):
                issues.append(
                    _violation(spec.name, path, "UNREDACTED_SECRET", "Credential pattern detected")
                )
    if registry is not None:
        for rule in registry.invocation_rules:
            issues.extend(rule(spec, invocation))
    return issues


class MCPContractVerifier:
    """Validate input and structured output using the same schema dialect."""

    @staticmethod
    def verify_arguments(
        schema: MCPToolSchema, arguments: dict[str, Any]
    ) -> list[ContractViolation]:
        return verify_invocation(
            schema, MCPInvocation(tool_name=schema.name, arguments=arguments), check_secrets=False
        )

    @staticmethod
    def verify_output(schema: MCPToolSchema, value: Any) -> list[ContractViolation]:
        root = schema.output_schema
        if root is None:
            return []
        errors = [
            v for v in _schema_issues(schema.name, root, "$output", False) if v.severity == "error"
        ]
        if errors:
            return errors
        try:
            canonical(value)
        except (TypeError, ValueError):
            return [_violation(schema.name, "$output", "INVALID_OUTPUT", "Expected JSON output")]
        return list(_InvocationValidator(schema.name, root).validate(root, value, "$output"))
