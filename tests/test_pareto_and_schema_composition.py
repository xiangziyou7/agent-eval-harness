import pytest

from agent_eval_harness import (
    EvalRecord,
    MCPInvocation,
    MCPToolSpec,
    OODGateConfig,
    evaluate_ood_gate,
    verify_invocation,
    verify_tool_specs,
)


def row(**kwargs):
    return EvalRecord.model_validate(
        {"sample_id": "x", "group_id": "g", "slice_name": "clean", "score": 0.95, "passed": True}
        | kwargs
    )


@pytest.mark.parametrize(
    "quality, scale, category",
    [
        (1.0, 0.5, "strict_win"),
        (1.0, 1, "strict_win"),
        (1.0, 2, "quality_up_cost_up"),
        (0.95, 0.5, "efficiency_win"),
        (0.95, 1, "neutral"),
        (0.95, 2, "regression"),
        (0.91, 0.5, "regression"),
        (0.91, 2, "regression"),
    ],
)
def test_pareto_dominance(quality, scale, category):
    base = row(tokens=10, cost_usd=1, latency_ms=5)
    candidate = row(tokens=int(10 * scale), cost_usd=scale, latency_ms=5 * scale, score=quality)
    report = evaluate_ood_gate([candidate], baseline=[base])
    p = report.pareto
    assert p.classification == category
    assert (p.mean_token_ratio, p.mean_cost_ratio, p.p95_latency_ratio) == (scale,) * 3
    assert p.latency_delta_ci.lower == p.latency_delta_ci.upper == 5 * (scale - 1)
    assert p.token_delta_ci.mean == 10 * (scale - 1)


def test_nearest_rank_and_paired_intervals():
    base = [row(sample_id=str(i), latency_ms=i, tokens=i) for i in range(1, 21)]
    cand = [
        r.model_copy(update={"latency_ms": r.latency_ms + 3, "tokens": r.tokens - 1}) for r in base
    ]
    gate = evaluate_ood_gate(cand[::-1], baseline=base, config=OODGateConfig(confidence=0.8))
    p = gate.pareto
    assert (p.candidate.p50_latency_ms, p.candidate.p95_latency_ms, p.baseline.p95_latency_ms) == (
        13,
        22,
        19,
    )
    assert p.p50_latency_ratio == 13 / 10
    assert p.p95_latency_ratio == 22 / 19
    assert p.latency_delta_ci.confidence == 0.95
    assert (p.latency_delta_ci.lower, p.latency_delta_ci.upper, p.token_delta_ci.upper) == (
        3,
        3,
        -1,
    )
    assert p.candidate.mean_tokens == 9.5 and p.candidate.mean_cost_usd is None


@pytest.mark.parametrize(
    "field,limit,ratio",
    [
        ("latency_ms", "max_p95_latency_ratio", "p95_latency_ratio"),
        ("tokens", "max_mean_token_ratio", "mean_token_ratio"),
        ("cost_usd", "max_mean_cost_ratio", "mean_cost_ratio"),
    ],
)
def test_budget_boundaries_missing_and_zero(field, limit, ratio):
    cfg = OODGateConfig.model_validate({limit: 1.25})
    for reference, candidate, passed in ((4, 5, True), (4, 6, False), (0, 0, True), (0, 1, False)):
        report = evaluate_ood_gate(
            [row(**{field: candidate})], baseline=[row(**{field: reference})], config=cfg
        )
        assert report.passed == passed
        assert (limit in report.failure_reasons) != passed
        expected = candidate / reference if reference else (None if candidate else 1)
        assert getattr(report.pareto, ratio) == expected
    for baseline in (None, [row()]):
        with pytest.raises(ValueError, match="measurements"):
            evaluate_ood_gate([row(**{field: 1})], baseline=baseline, config=cfg)


def test_optional_metrics_and_manifest():
    assert evaluate_ood_gate([row()]).pareto is None
    p = evaluate_ood_gate([row(latency_ms=0)]).pareto
    assert p.candidate.p95_latency_ms == 0 and p.baseline is None
    legacy = evaluate_ood_gate([row(cost_usd=None)]).manifest_sha256
    assert legacy == evaluate_ood_gate([row()]).manifest_sha256
    assert legacy != evaluate_ood_gate([row(cost_usd=0)]).manifest_sha256


def invoke(schema, args, response=None):
    spec = MCPToolSpec(name="read", input_schema=schema)
    return verify_invocation(
        spec, MCPInvocation(tool_name="read", arguments=args, response_text=response)
    )


@pytest.mark.parametrize(
    "keyword,accepted,rejected",
    [
        ("anyOf", (1, 1.5), ("1", None)),
        ("oneOf", (1.5,), ("1", 1)),
        ("allOf", (1,), (1.5, "1")),
    ],
)
def test_composed_branch_count(keyword, accepted, rejected):
    schema = {"properties": {"n": {keyword: [{"type": "integer"}, {"type": "number"}]}}}
    for v in accepted:
        assert not invoke(schema, {"n": v})
    for v in rejected:
        assert invoke(schema, {"n": v})[0].code == "ARG_COMPOSITION_MISMATCH"


@pytest.mark.parametrize("defs", ["$defs", "definitions"])
def test_nested_and_escaped_shared_pointers(defs):
    ref = {"$ref": f"#/{defs}/a~1b~0c"}
    schema = {
        defs: {"a/b~c": {"$ref": "#/allOf/0/properties/x"}},
        "allOf": [
            {"properties": {"x": {"anyOf": [{"type": "integer"}, {"type": "null"}]}}},
            {"required": ["x"]},
        ],
        "properties": {"other": ref, "optional": ref},
    }
    assert verify_tool_specs([MCPToolSpec(name="x", input_schema=schema)]).passed
    assert not invoke(schema, {"x": None, "other": 4, "optional": None})
    assert invoke(schema, {"x": None, "other": "bad"}) and invoke(schema, {})
    assert not invoke(
        {
            "$defs": {"x": {"type": "integer"}},
            "properties": {"p": {"$ref": "#/$defs/x", "minimum": 4}},
        },
        {"p": 5},
    )
    assert invoke(
        {
            "$defs": {"x": {"type": "integer"}},
            "properties": {"p": {"$ref": "#/$defs/x", "minimum": 4}},
        },
        {"p": 3},
    )


@pytest.mark.parametrize(
    "schema",
    [
        {"$ref": "#"},
        {"$defs": {"A": {"$ref": "#/$defs/B"}, "B": {"$ref": "#/$defs/A"}}},
        {"properties": {"leaf": {"oneOf": [{"$ref": "#"}, {"type": "null"}]}}},
    ],
)
def test_active_chain_cycle_in_specs_and_calls(schema):
    spec = MCPToolSpec(name="r", input_schema=schema)
    assert "schema_ref_cycle" in {v.code for v in verify_tool_specs([spec]).violations}
    assert "schema_ref_cycle" in {v.code for v in invoke(schema, {})}


def test_long_flat_ref_chain_and_cycle():
    defs = {str(i): {"$ref": f"#/$defs/{i + 1}"} for i in range(1200)}
    defs["1200"] = {"type": "object"}
    schema = {"$defs": defs, "$ref": "#/$defs/0"}
    assert not invoke(schema, {})
    defs["1200"] = {"$ref": "#/$defs/0"}
    assert "schema_ref_cycle" in {v.code for v in invoke(schema, {})}


@pytest.mark.parametrize(
    "pointer", ["#/nope", "#/anyOf/01", "#/anyOf/5", "#/anyOf/-", "#/a~2", "somewhere.json", 12]
)
def test_unresolved_pointer_in_alternative(pointer):
    schema = {"anyOf": [{}, {"$ref": pointer}]}
    assert "schema_ref_unresolved" in {v.code for v in invoke(schema, {})}


@pytest.mark.parametrize(
    "constraint,valid,invalid",
    [
        ({"minLength": 2, "maxLength": 3}, "abc", "a"),
        ({"maxLength": 2}, "ab", "abc"),
        ({"pattern": "[A-Z]{2}[0-9]+"}, "id=AB12", "ab12"),
        ({"format": "uuid"}, "ca492032-7d1b-4d92-802b-a9c2c10747aa", "bad"),
        ({"format": "date-time"}, "2024-02-29T10:27:00+02:00", "2023-02-29T10:27:00Z"),
        ({"format": "date-time"}, "2024-02-29T10:27:00.2Z", "2024-02-29T10:27:00"),
        ({"format": "uri"}, "urn:example:stone", "relative/path"),
        ({"format": "email"}, "person+tag@example.invalid", "bad@@example.invalid"),
        ({"maxItems": 2, "minItems": 1}, [0], []),
        ({"maxItems": 1}, [0], [0, 1]),
        ({"uniqueItems": True}, [True, 1], [{"a": [1], "b": 0}, {"b": 0, "a": [1.0]}]),
    ],
)
def test_value_constraints(constraint, valid, invalid):
    schema = {"properties": {"v": constraint}}
    assert not invoke(schema, {"v": valid})
    assert invoke(schema, {"v": invalid})


@pytest.mark.parametrize(
    "invalid",
    [
        {"pattern": "["},
        {"pattern": "x" * 1025},
        {"pattern": 2},
        {"minLength": -1},
        {"maxItems": True},
        {"uniqueItems": 1},
        {"allOf": []},
        {"oneOf": {}},
        {"anyOf": [0]},
        {"$defs": None},
    ],
)
def test_invalid_composed_schema_fails_cleanly(invalid):
    assert invoke(invalid, {})[0].code == "INVALID_SCHEMA_TYPE"


def test_recursive_secret_scan_after_branch_selection_and_schema_errors():
    token = "sk-" + "sample" * 4
    for schema in ({"anyOf": [{}, {"type": "number"}]}, {"$ref": "#"}):
        issues = invoke(schema, {"nested": [{"value": token}]}, token)
        secret = [v for v in issues if v.code == "UNREDACTED_SECRET"]
        assert {v.field_path for v in secret} == {"arguments", "response_text"}
        assert all(token not in v.model_dump_json() for v in issues)


@pytest.mark.parametrize(
    "schema,value,valid",
    [
        ({"oneOf": [True, False]}, 0, True),
        ({"oneOf": [True, True]}, 0, False),
        ({"allOf": [True, False]}, 1, False),
        ({"anyOf": [False, {"const": 1}]}, True, False),
        ({"anyOf": [False, {"const": 1}]}, 1.0, True),
        ({"$defs": {"reject": False}, "$ref": "#/$defs/reject"}, "x", False),
    ],
)
def test_boolean_branches_and_typed_constants(schema, value, valid):
    spec = {"$defs": schema.get("$defs", {}), "properties": {"v": schema}}
    assert not verify_tool_specs([MCPToolSpec(name="read", input_schema=spec)]).violations
    assert (not invoke(spec, {"v": value})) == valid


def test_incomplete_comparison_cannot_claim_strict_win():
    report = evaluate_ood_gate([row(score=1.0, cost_usd=1)], baseline=[row(latency_ms=4)])
    assert report.pareto.classification == "neutral"


def test_cost_ratio_beyond_float_range_still_rejects_budget():
    report = evaluate_ood_gate(
        [row(cost_usd=1e200)],
        baseline=[row(cost_usd=1e-200)],
        config=OODGateConfig(max_mean_cost_ratio=2),
    )
    assert report.failure_reasons == ("max_mean_cost_ratio",)
    assert report.pareto.mean_cost_ratio is None
