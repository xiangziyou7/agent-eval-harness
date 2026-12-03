import pytest

from agent_eval_harness import MCPInvocation, MCPToolSpec, verify_invocation, verify_tool_specs


def tool(**schema):
    return MCPToolSpec(name="search", input_schema=schema)


def codes(spec, args, **kwargs):
    invocation = MCPInvocation(tool_name=spec.name, arguments=args)
    return {v.code for v in verify_invocation(spec, invocation, **kwargs)}


@pytest.mark.parametrize(
    ("kind", "value"),
    [
        ("integer", ""),
        ("integer", True),
        ("number", False),
        ("number", ""),
        ("boolean", ""),
        ("array", ""),
        ("object", ""),
        ("string", None),
    ],
)
def test_invalid_default_types(kind, value):
    spec = tool(properties={"nested": {"type": "array", "items": {"type": kind, "default": value}}})
    report = verify_tool_specs([spec])
    assert not report.passed
    assert ("INVALID_DEFAULT_TYPE", "$.nested[]") in {
        (v.code, v.field_path) for v in report.violations
    }


def test_optional_null_policy():
    spec = tool(properties={"v": {"type": "integer", "default": None}})
    assert not verify_tool_specs([spec]).passed
    assert verify_tool_specs([spec], allow_null_optional_default=True).passed
    required = tool(**spec.input_schema, required=["v"])
    assert not verify_tool_specs([required], allow_null_optional_default=True).passed
    assert verify_tool_specs(
        [tool(properties={"v": {"type": ["integer", "null"], "default": None}})]
    ).passed


def test_duplicate_declaration_and_missing_required():
    spec = tool(required=["v"])
    assert {v.code for v in verify_tool_specs([spec, spec]).violations} == {
        "DUPLICATE_TOOL_NAME",
        "MISSING_REQUIRED_PROPERTY",
    }


def test_array_without_items_is_warning():
    report = verify_tool_specs([tool(type="array")])
    assert report.passed and report.violations[0].code == "ARRAY_MISSING_ITEMS"


@pytest.mark.parametrize(
    "schema",
    [
        {"type": "date"},
        {"type": []},
        {"type": [None]},
        {"properties": []},
        {"required": [True]},
        {"minimum": "5"},
    ],
)
def test_malformed_schemas_fail_cleanly(schema):
    report = verify_tool_specs([tool(**schema)])
    assert not report.passed and report.violations[0].code == "INVALID_SCHEMA_TYPE"


def test_boolean_in_numeric_enum():
    assert (
        verify_tool_specs([tool(type="number", enum=[True])]).violations[0].code
        == "INVALID_ENUM_VALUE"
    )


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ({"v": [True]}, "ARG_TYPE_MISMATCH"),
        ({"v": ""}, "ARG_TYPE_MISMATCH"),
        ({"v": [4]}, "ARG_OUT_OF_RANGE"),
        ({"v": [-1]}, "ARG_OUT_OF_RANGE"),
        ({"noise": ""}, "UNEXPECTED_ARG"),
        ({}, "MISSING_REQUIRED_ARG"),
    ],
)
def test_nested_runtime_constraints(value, expected):
    spec = tool(
        properties={
            "v": {"type": "array", "items": {"type": "integer", "minimum": 0, "maximum": 3}}
        },
        required=["v"],
        additionalProperties=False,
    )
    assert expected in codes(spec, value)
    assert not codes(spec, {"v": [0, 3]})


def test_enum_membership_preserves_bool_numeric_boundary():
    spec = tool(properties={"v": {"enum": [[1]]}})
    assert codes(spec, {"v": [True]}) == {"ARG_ENUM_MISMATCH"}
    assert not codes(spec, {"v": [1.0]})


@pytest.mark.parametrize(
    "token",
    [
        "sk-" + "x" * 20,
        "Bearer " + "f" * 18,
        "-----BEGIN " + "PRIVATE KEY-----",
        "https://" + "user:" + "fixture@example.invalid",
        '"api_key" = ' + '"a b,c"',
        "password: " + "'a; b'",
    ],
)
def test_secrets_in_response_values_and_keys(token):
    spec = tool()
    for args, response in [({"nested": [{token: 1}]}, None), ({"msg": [token]}, None), ({}, token)]:
        inv = MCPInvocation(tool_name="search", arguments=args, response_text=response)
        issues = verify_invocation(spec, inv)
        assert [v.code for v in issues] == ["UNREDACTED_SECRET"]
        assert token not in issues[0].model_dump_json()
        assert not verify_invocation(spec, inv, check_secrets=False)


def test_structured_credentials_and_optional_string():
    assert codes(tool(), {"password": "fixture value"}) == {"UNREDACTED_SECRET"}
    assert not codes(tool(properties={"text": {"type": "string"}}), {"text": ""})


def test_masked_values_and_unsupported_constraints():
    assert not codes(tool(), {"password": "[REDACTED]", "msg": 'api_key="***"'})
    spec = tool(properties={"nested": {"$ref": "#/$defs/q"}})
    assert not verify_tool_specs([spec]).passed
    assert "UNSUPPORTED_SCHEMA_KEYWORD" in codes(spec, {"nested": "x"})
