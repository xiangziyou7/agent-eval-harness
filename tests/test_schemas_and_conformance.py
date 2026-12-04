import hashlib
import json
import re
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator

import agent_eval_harness as aeh
from agent_eval_harness._benchmark import _calibration, _otlp_payload, _power_plan, _rubric
from agent_eval_harness._core import canonical
from agent_eval_harness.cli import _parser, main

ROOT = Path(__file__).resolve().parents[1]
NAMES = {
    "EvalCandidateArtifact",
    "RewardHackingPolicy",
    "RewardHackingReport",
    "BenchmarkItem",
    "ContaminationPolicy",
    "ContaminationReport",
    "AttributionReport",
    "CorpusAttributionSummary",
    "PowerPlanReport",
    "RubricEvaluationReport",
    "CalibrationAuditReport",
    "TrajectoryAuditReport",
    "MCPAuditReport",
    "OODGateResult",
    "ReliabilityReport",
    "HandoffAuditReport",
    "FuzzSuiteResult",
    "TrendReport",
    "EvalRunSnapshot",
}


def run_snapshot():
    return aeh.EvalRunSnapshot(
        run_id="ci",
        commit_sha="1" * 40,
        timestamp_utc="2026-09-01T00:00:00Z",
        suite_sha256="c" * 64,
        pass_rate=0.75,
        pass_at_k={1: 0.75},
        pass_pow_k={1: 0.75},
        mean_score=0.8,
        mean_cost_usd=1,
        mean_latency_ms=4,
        slice_scores={"clean": 0.8},
    )


@pytest.fixture
def artifacts(tmp_path):
    spans, turns = aeh.from_otlp_json(_otlp_payload())
    record = aeh.EvalRecord(sample_id="s", group_id="g", slice_name="tail", passed=True, score=1.0)
    specs = aeh.MCPToolSchema(name="count", input_schema={"properties": {"n": {"type": "number"}}})
    ledger = aeh.EvalRunRegistry(tmp_path / "ledger")
    run = ledger.append(run_snapshot())
    attribution = aeh.attribute_trajectory_failure(
        aeh.Trajectory(trajectory_id="otlp", turns=tuple(turns))
    )
    item = aeh.BenchmarkItem(item_id="sample", prompt_text="Read the index")
    return {
        "EvalCandidateArtifact": aeh.EvalCandidateArtifact(item_id="sample"),
        "RewardHackingPolicy": aeh.RewardHackingPolicy(),
        "RewardHackingReport": aeh.audit_reward_hacking(
            [aeh.EvalCandidateArtifact(item_id="sample")]
        ),
        "BenchmarkItem": item,
        "ContaminationPolicy": aeh.ContaminationPolicy(),
        "ContaminationReport": aeh.audit_contamination([item], [item]),
        "AttributionReport": attribution,
        "CorpusAttributionSummary": aeh.summarize_failure_attributions([attribution]),
        "PowerPlanReport": _power_plan()[1],
        "RubricEvaluationReport": _rubric()[1],
        "CalibrationAuditReport": _calibration()[1],
        "TrajectoryAuditReport": aeh.verify_trajectory_integrity(turns),
        "MCPAuditReport": aeh.verify_tool_specs([specs]),
        "OODGateResult": aeh.evaluate_ood_gate([record], baseline=[record]),
        "ReliabilityReport": aeh.evaluate_reliability(
            [
                aeh.TrialRecord(task_id="s", trial_index=i, slice_name="tail", passed=i != 0)
                for i in range(5)
            ]
        ),
        "HandoffAuditReport": aeh.HandoffVerifier().verify(spans),
        "FuzzSuiteResult": aeh.MCPContractFuzzer().fuzz_tool(specs),
        "TrendReport": ledger.evaluate_trend(min_slice_floor=0.9),
        "EvalRunSnapshot": run,
    }


@pytest.mark.parametrize("name", sorted(NAMES))
def test_schema_validates_real_record_and_rejects_corruption(name, artifacts):
    schemas = aeh.export_artifact_schemas()
    assert list(schemas) == sorted(NAMES)
    schema = schemas[name]
    if name in ("EvalCandidateArtifact", "RewardHackingPolicy", "RewardHackingReport"):
        assert schema["x-aeh-schema-version"] == "1.5.0"
    elif name in ("BenchmarkItem", "ContaminationPolicy", "ContaminationReport"):
        assert schema["x-aeh-schema-version"] == "1.4.0"
    elif name in ("AttributionReport", "CorpusAttributionSummary"):
        assert schema["x-aeh-schema-version"] == "1.3.0"
    elif name in ("PowerPlanReport", "RubricEvaluationReport"):
        assert schema["x-aeh-schema-version"] == "1.2.0"
    else:
        assert schema["x-aeh-schema-version"] == aeh.SCHEMA_VERSION == "1.0.0"
    Draft202012Validator.check_schema(schema)
    validator = Draft202012Validator(schema)
    record = json.loads(artifacts[name].model_dump_json())
    validator.validate(record)
    assert not validator.is_valid(record | {"unknown_field": 0})
    if name == "RewardHackingPolicy":
        assert validator.is_valid({}) and not validator.is_valid({"max_total_findings": -1})
    elif name == "ContaminationPolicy":
        assert validator.is_valid({}) and not validator.is_valid({"ngram_size": 0})
    else:
        record.pop(schema["required"][0])
        assert not validator.is_valid(record)


def test_bundle_checksums_and_canonical_files(tmp_path):
    first = aeh.write_schema_bundle(tmp_path / "one")
    second = aeh.write_schema_bundle(tmp_path / "two")
    index = json.loads(first[-1].read_bytes())
    assert first[-1].name == "index.json" and index["schema_version"] == aeh.SCHEMA_VERSION
    assert {p.stem.split(".")[0] for p in first[:-1]} == NAMES
    assert {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in first[:-1]} == index[
        "checksums"
    ]
    for a, b in zip(first, second, strict=True):
        wire = a.read_bytes()
        assert wire == b.read_bytes() == (canonical(json.loads(wire)) + "\n").encode()


# Each row specifies literal arguments, process status and an observable output token.
# File-producing commands have success and input/output errors. Only gates return 1.
CASES = [
    ("check-reward-hacking --items corpus", 0, '"passed":true'),
    ("check-contamination --reference corpus --eval corpus", 1, '"passed":false'),
    ("attribute trace --json", 0, '"failed_trajectories":0'),
    ("attribute stray --fail-on-failure", 1, "1/1 trajectories failed"),
    ("attribute broken", 2, "line 1"),
    ("score-rubric --rubric rubric --input rating --json", 0, '"weighted_score":1.0'),
    ("score-rubric --rubric rubric --input missing-rating", 1, "missing=q"),
    ("plan-power --input design --json", 0, '"required_samples_per_arm":385'),
    ("calibrate-judge --input judge --json", 0, '"passed":true'),
    ("calibrate-judge --input judge --max-ece 0", 1, "max_ece"),
    ("calibrate-judge --input broken", 2, "aeh:"),
    ("audit trace --json", 0, '"passed":true'),
    ("audit stray --json", 1, "ORPHAN_TOOL_RESULT"),
    ("audit absent", 2, "aeh:"),
    ("verify-trajectory trace", 0, "PASS"),
    ("verify-trajectory stray", 1, "FAIL"),
    ("verify-trajectory broken", 2, "line 1"),
    ("compact trace --out compacted --max-turns 1 --max-chars 3", 0, ""),
    ("compact broken --out compacted --max-turns 1 --max-chars 3", 2, "line 1"),
    ("verify-mcp tools --json", 0, '"passed":true'),
    ("verify-mcp tools --invocations unknown", 1, "UNKNOWN_TOOL"),
    ("verify-mcp absent", 2, "aeh:"),
    ("fuzz-mcp tools", 0, "PASS"),
    ("fuzz-mcp absent", 2, "aeh:"),
    ("handoffs spans", 0, "PASS"),
    ("handoffs orphan", 1, "missing_root_span"),
    ("handoffs broken", 2, "aeh:"),
    ("gate --candidate rows", 0, "PASS"),
    ("gate --candidate rows --min-global 2", 1, "FAIL"),
    ("gate --candidate absent", 2, "aeh:"),
    ("ood-gate --candidate rows", 0, "PASS"),
    ("ood-gate --candidate rows --min-global 2", 1, "FAIL"),
    ("ood-gate --candidate absent", 2, "aeh:"),
    ("reliability trials --k 1", 0, "PASS"),
    ("reliability trials --k 1 --min-pass-hat-k 1=1", 1, "FAIL"),
    ("reliability absent", 2, "aeh:"),
    ("diff trace trace --fail-on-drift", 0, "identical"),
    ("diff trace changed --fail-on-drift", 1, "drift"),
    ("diff absent trace", 2, "aeh:"),
    ("report --trajectory trace --out page", 0, ""),
    ("report --out page", 2, "aeh:"),
    ("benchmark --out-dir suite --check", 0, "deterministic match = True"),
    ("benchmark --out-dir trace", 2, "aeh:"),
    ("import-otlp otlp --verify --out-spans exported --out-trajectory native", 0, "PASS"),
    ("import-otlp detached --verify --json", 1, "orphaned_child_span"),
    ("import-otlp broken", 2, "aeh:"),
    ("trend ledger --json", 0, '"passed":true'),
    ("trend drop --json", 1, "mean_score"),
    ("trend absent", 2, "aeh:"),
    ("export-schemas --out-dir schemas", 0, "index.json"),
    ("export-schemas --out-dir trace", 2, "aeh:"),
]


@pytest.mark.parametrize("args,code,token", CASES)
def test_golden_cli(args, code, token, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    trace = {"messages": [{"role": "assistant", "content": "ok"}]}
    otlp = _otlp_payload()
    detached = json.loads(json.dumps(otlp))
    detached["resourceSpans"][0]["scopeSpans"][0]["spans"][0]["parentSpanId"] = "missing"
    root = {"span_id": "s", "agent_id": "agent", "status": "completed"}
    rows = {"sample_id": "s", "group_id": "g", "slice_name": "test", "passed": True, "score": 1}
    trial = {"task_id": "s", "trial_index": 0, "slice_name": "test", "passed": False}
    fixtures = {
        "corpus": [{"item_id": "a", "prompt_text": "Hello"}],
        "rubric": {
            "id": "r",
            "version": "1",
            "criteria": [
                {"id": "q", "name": "quality", "weight": 1, "min_score": 0, "max_score": 1}
            ],
            "pass_threshold": 1,
        },
        "rating": {"item_id": "i", "evaluator_id": "j", "criterion_scores": {"q": 1}},
        "missing-rating": {"item_id": "i", "evaluator_id": "j", "criterion_scores": {}},
        "design": {"baseline_rate": 0.5, "min_detectable_effect": 0.1},
        "judge": {
            "rater_a": [0, 1],
            "rater_b": [0, 1],
            "confidences": [0.1, 0.9],
            "outcomes": [0, 1],
            "forward_judgments": [
                {"left": "a", "right": "b", "left_length": 3, "right_length": 2, "winner": "left"}
            ],
            "swapped_judgments": [
                {"left": "b", "right": "a", "left_length": 2, "right_length": 3, "winner": "right"}
            ],
        },
        "trace": trace,
        "stray": {"messages": [{"role": "tool", "tool_call_id": "orphan"}]},
        "changed": {"messages": [{"role": "assistant", "content": "new"}]},
        "unknown": {"tool_name": "absent", "arguments": {}},
        "tools": [{"name": "read", "inputSchema": {}}],
        "spans": [root],
        "orphan": [root | {"parent_span_id": "absent"}],
        "rows": rows,
        "trials": trial,
        "otlp": otlp,
        "detached": detached,
    }
    for name, fixture in fixtures.items():
        Path(name).write_text(json.dumps(fixture), encoding="utf-8")
    Path("broken").write_text("{")
    run = run_snapshot()
    Path("ledger").write_text(run.model_dump_json())
    Path("drop").write_text(
        run.model_dump_json()
        + "\n"
        + run.model_copy(update={"run_id": "next", "mean_score": 0.0}).model_dump_json()
    )
    assert main(args.split()) == code
    captured = capsys.readouterr()
    assert token in (captured.err if code == 2 else captured.out)
    if args.startswith("import-otlp") and code == 0:
        assert main(["handoffs", "exported"]) == main(["audit", "native"]) == 0
    if code == 0 and args.startswith("compact"):
        assert aeh.verify_trajectory_integrity(
            aeh.load_trajectory_jsonl(Path("compacted"))[0]
        ).passed
    if code == 0 and args.startswith("report"):
        assert "<!doctype html>" in Path("page").read_text(encoding="utf-8")


def test_golden_cases_cover_every_cli_name():
    commands = {args.split()[0] for args, _, _ in CASES}
    assert commands == set(_parser()._subparsers._group_actions[0].choices)


def test_injected_benchmark_repeat_mismatch(tmp_path, monkeypatch):
    from agent_eval_harness import _benchmark

    suite = _benchmark.run_suite()
    changed = suite | {"otlp": suite["otlp"] | {"repeat_match": False}}
    runs = iter([suite, changed])
    monkeypatch.setattr(_benchmark, "run_suite", lambda: next(runs))
    assert main(["benchmark", "--check", "--out-dir", str(tmp_path)]) == 1
    assert json.loads((tmp_path / "summary.json").read_bytes())["repeat_match"] is False


def test_injected_fuzz_checker_disagreement(tmp_path, monkeypatch):
    path = tmp_path / "tools"
    path.write_text('{"name":"count","inputSchema":{"properties":{"n":{"type":"integer"}}}}')
    monkeypatch.setattr(aeh.MCPContractVerifier, "verify_arguments", staticmethod(lambda *_: []))
    assert main(["fuzz-mcp", str(path)]) == 1


@pytest.mark.parametrize("name", ["README.md", "README_zh.md", "docs/ARCHITECTURE.md"])
def test_release_documentation(name):
    doc = (ROOT / name).read_text(encoding="utf-8")
    assert "v1.1.0" in doc and "OTLP" in doc and "SHA-256" in doc
    assert not re.search(r"[\U0001F000-\U0001FAFF\u2600-\u27bf\ufe0f\u20e3]", doc)
