import json
import math

import pytest

from agent_eval_harness import MCPContractFuzzer, MCPContractVerifier, MCPToolSchema


def tool(prop, required=True, **kwargs):
    return MCPToolSchema(
        name="read",
        input_schema={
            "properties": {"field": prop},
            "required": ["field"] if required else [],
            "additionalProperties": False,
        },
        **kwargs,
    )


def indexed(result):
    return {c.mutation_kind: c for c in result.cases}


@pytest.mark.parametrize("lower,upper", [(-8, -1), (-1, 0), (0, 0), (1, 12)])
@pytest.mark.parametrize("required", [False, True])
def test_number_boundaries_are_real_invalid_cases(lower, upper, required):
    f = MCPContractFuzzer(34)
    s = tool({"type": "integer", "minimum": lower, "maximum": upper}, required)
    result = f.fuzz_tool(s)
    assert result.passed and result == f.fuzz_tool(s)
    cases = indexed(result)
    assert cases["wrong_type"].arguments["field"] is True
    assert cases["minimum"].arguments["field"] == lower - 1
    assert cases["maximum"].arguments["field"] == upper + 1
    assert math.isnan(cases["non_finite"].arguments["field"])
    assert json.loads(cases["non_finite"].model_dump_json())["arguments"]["field"] == "NaN"
    assert ("missing_required" in cases) == required
    assert not cases["additional_property"].expect_valid
    assert ("field" in cases["minimal_valid"].arguments) == required
    assert lower <= cases["full_valid"].arguments["field"] <= upper
    assert all(not c.expect_valid for c in result.cases[2:])


@pytest.mark.parametrize("kind", ["integer", "number"])
@pytest.mark.parametrize("bounds", [(-1, 1), (0, 4), (-4, 0)])
def test_exclusive_numeric_endpoints(kind, bounds):
    lo, hi = bounds
    result = MCPContractFuzzer().fuzz_tool(
        tool({"type": kind, "exclusiveMinimum": lo, "exclusiveMaximum": hi})
    )
    cases = indexed(result)
    assert result.passed
    assert lo < cases["full_valid"].arguments["field"] < hi
    assert cases["exclusiveMinimum"].arguments["field"] == lo
    assert cases["exclusiveMaximum"].arguments["field"] == hi


@pytest.mark.parametrize("fmt", ["date-time", "uuid", "email", "uri"])
def test_formats_and_control_probes(fmt):
    result = MCPContractFuzzer().fuzz_tool(tool({"type": "string", "format": fmt}))
    assert result.passed and not indexed(result)["invalid_format"].expect_valid
    assert not indexed(result)["control_character"].expect_valid


def test_unrestricted_control_characters_and_length_boundaries_follow_schema():
    for lo, hi in [(0, 0), (0, 3), (3, 3)]:
        result = MCPContractFuzzer().fuzz_tool(
            tool({"type": "string", "minLength": lo, "maxLength": hi})
        )
        cases = indexed(result)
        assert result.passed and cases["maxLength"].arguments["field"] == "a" * (hi + 1)
        assert cases["control_character"].expect_valid == (lo <= 1 <= hi)
        if lo:
            assert len(cases["minLength"].arguments["field"]) == lo - 1


@pytest.mark.parametrize("defs", ["definitions", "$defs"])
@pytest.mark.parametrize("keyword", ["anyOf", "oneOf", "allOf"])
def test_composed_and_referenced_fields(defs, keyword):
    prop = {"$ref": f"#/{defs}/a~0~1", "maximum": 4}
    branch = {"minimum": 3} if keyword == "allOf" else {"type": "boolean"}
    base = tool(prop).input_schema
    spec = MCPToolSchema(
        name="s",
        input_schema=base
        | {
            defs: {"a~/": {keyword: [{"type": "integer", "minimum": 3}, branch]}},
        },
    )
    result = MCPContractFuzzer().fuzz_tool(spec)
    assert result.passed and result.contract_mismatches == 0
    assert 3 <= result.cases[1].arguments["field"] <= 4
    wrong = indexed(result)["wrong_type"]
    assert wrong.arguments["field"] is (True if keyword == "allOf" else None)


@pytest.mark.parametrize(
    "node,expected",
    [
        ({"oneOf": [{"enum": [1, 2]}, {"enum": [1, 3]}]}, 2),
        ({"allOf": [{"type": "string"}, {"enum": ["alpha", "beta"]}, {"const": "beta"}]}, "beta"),
        ({"$ref": "#/$defs/token", "minimum": 3}, 3),
    ],
)
def test_exclusive_union_and_intersection_witness(node, expected):
    root = tool(node).input_schema | {"$defs": {"token": {"enum": [1, 2, 3]}}}
    suite = MCPContractFuzzer().fuzz_tool(MCPToolSchema(name="s", input_schema=root))
    assert suite.passed and suite.cases[0].arguments["field"] == expected


def test_allof_at_object_root_and_nested_mutations():
    nested = {"type": "object", "properties": {"n": {"type": "integer"}}, "required": ["n"]}
    s = MCPToolSchema(
        name="s",
        input_schema={
            "allOf": [
                {"properties": {"inner": nested, "mode": {"const": "x"}}},
                {"required": ["inner", "mode"]},
            ]
        },
    )
    suite = MCPContractFuzzer().fuzz_tool(s)
    assert suite.passed
    assert any(
        c.target_field == "inner.n" and c.mutation_kind == "missing_required" for c in suite.cases
    )
    assert not indexed(suite)["invalid_const"].expect_valid


@pytest.mark.parametrize("size", [0, 1, 2, 4])
def test_arrays_item_count_and_uniqueness(size):
    s = tool(
        {
            "type": "array",
            "minItems": size,
            "maxItems": size,
            "uniqueItems": True,
            "items": {"type": "integer", "minimum": 5},
        }
    )
    suite = MCPContractFuzzer().fuzz_tool(s)
    cases = indexed(suite)
    assert suite.passed and len(set(cases["full_valid"].arguments["field"])) == size
    assert not cases["duplicate_items"].expect_valid
    assert len(cases["maxItems"].arguments["field"]) == size + 1
    if size:
        assert len(cases["minItems"].arguments["field"]) == size - 1


def test_bounded_seed_replay_and_no_mutation_of_caller_inputs():
    s = MCPToolSchema(
        name="s", input_schema={"properties": {k: {"enum": ["one", "two"]} for k in "abcdefgh"}}
    )
    initial = s.model_dump_json()
    f = MCPContractFuzzer(2)
    full = f.generate_cases(s)
    for limit in [1, 2, 3, len(full), 100]:
        assert f.generate_cases(s, max_cases=limit) == full[:limit]
    assert f.generate_cases(s) != MCPContractFuzzer(3).generate_cases(s)
    assert len({c.case_id for c in full}) == len(full)
    assert s.model_dump_json() == initial
    with pytest.raises(ValueError, match="positive"):
        f.generate_cases(s, max_cases=0)


def test_contract_mismatch_is_independent_of_the_checker(monkeypatch):
    monkeypatch.setattr(MCPContractVerifier, "verify_arguments", staticmethod(lambda *_: []))
    result = MCPContractFuzzer().fuzz_tool(tool({"type": "integer"}))
    assert not result.passed and result.contract_mismatches == result.invalid_cases_generated > 0


def test_crashes_and_output_violations_are_distinct_and_inputs_are_isolated():
    s = tool({"type": "integer"}, required=False, output_schema={"type": "integer"})

    def handler(args):
        if "field" in args:
            args.clear()
            raise RuntimeError("test")
        return True

    result = MCPContractFuzzer().fuzz_tool(s, handler)
    assert not result.passed and result.valid_cases_generated == 2
    assert result.contract_mismatches == result.handler_crashes == 1
    assert [f["kind"] for f in result.failures] == ["output_contract", "handler_crash"]
    assert "field" in result.cases[1].arguments


@pytest.mark.parametrize("schema", [{"$ref": "#"}, {"$ref": "missing"}, {"oneOf": [True, True]}])
def test_unsynthesizable_or_invalid_schema_never_claims_pass(schema):
    with pytest.raises(ValueError):
        MCPContractFuzzer().fuzz_tool(MCPToolSchema(name="s", input_schema=schema))


def test_nested_nonfinite_output_does_not_escape_unique_item_check():
    s = tool({"const": 1}, output_schema={"type": "array", "items": {}, "uniqueItems": True})
    result = MCPContractFuzzer().fuzz_tool(s, lambda _: [{"v": math.nan}])
    assert not result.passed and result.contract_mismatches == result.valid_cases_generated


@pytest.mark.parametrize(
    "prop,kind,code",
    [
        (
            {"type": "integer", "enum": [2, 3], "minimum": 0, "maximum": 8},
            "invalid_enum",
            "ARG_ENUM_MISMATCH",
        ),
        (
            {"type": "string", "const": "ab", "minLength": 2, "maxLength": 3},
            "invalid_const",
            "ARG_CONST_MISMATCH",
        ),
        (
            {
                "type": "array",
                "minItems": 4,
                "maxItems": 4,
                "uniqueItems": True,
                "items": {"type": "integer"},
            },
            "duplicate_items",
            "ARG_DUPLICATE_ITEM",
        ),
    ],
)
def test_mutation_isolates_target_constraint(prop, kind, code):
    schema = tool(prop)
    result = MCPContractFuzzer().fuzz_tool(schema)
    probe = indexed(result)[kind]
    assert [v.code for v in MCPContractVerifier.verify_arguments(schema, probe.arguments)] == [code]


def test_required_witness_with_overlapping_object_alternatives():
    def branch(rule):
        return {"type": "object", "properties": {"n": rule}, "required": ["n"]}

    s = tool({"oneOf": [branch({"enum": [1, 2]}), branch({"const": 1})]})
    result = MCPContractFuzzer().fuzz_tool(s)
    assert result.passed and result.cases[0].arguments["field"] == {"n": 2}


def test_large_unique_array_and_formats_with_length_constraints():
    for prop in [
        {
            "type": "array",
            "uniqueItems": True,
            "minItems": 80,
            "items": {"type": "integer", "minimum": 0},
        },
        *(
            {"type": "string", "format": fmt, "minLength": 40, "maxLength": 40}
            for fmt in ("uri", "email", "date-time")
        ),
    ]:
        suite = MCPContractFuzzer().fuzz_tool(tool(prop))
        assert suite.passed
        assert len(suite.cases[0].arguments["field"]) in (40, 80)
