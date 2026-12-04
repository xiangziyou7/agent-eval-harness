import hashlib
import json

import pytest
from jsonschema import Draft202012Validator

import agent_eval_harness as aeh
from agent_eval_harness import attribution
from agent_eval_harness._benchmark import benchmark
from agent_eval_harness.cli import main

HEALTHY = {"trajectory_id": "healthy", "messages": [{"role": "user", "content": "hello"}]}
FAILED = {
    "trajectory_id": "failed",
    "turns": [
        {"role": "user", "content": "save"},
        {
            "role": "assistant",
            "tool_calls": [{"call_id": "c", "name": "save", "arguments": {"key": "a"}}],
        },
        {
            "role": "tool",
            "tool_results": [{"call_id": "c", "content": "policy denied", "is_error": True}],
        },
    ],
}


def jsonl_file(tmp_path, rows):
    path = tmp_path / "trajectories.jsonl"
    path.write_bytes("".join(json.dumps(row) + "\n" for row in rows).encode())
    return str(path)


def test_release_exports():
    assert aeh.__version__ == "1.5.0"
    for name in (
        "AttributionCategory",
        "CausalRelation",
        "CausalEdge",
        "TurnBlame",
        "CounterfactualPrefix",
        "AttributionReport",
        "CorpusAttributionSummary",
        "attribute_trajectory_failure",
        "locate_minimal_counterfactual_prefix",
        "summarize_failure_attributions",
    ):
        assert name in aeh.__all__
        assert getattr(aeh, name) is getattr(attribution, name)


@pytest.mark.parametrize("output", ["human", "json", "file", "json+file"])
@pytest.mark.parametrize("gate", [False, True], ids=["report", "gate"])
@pytest.mark.parametrize(
    "rows,failed",
    [([], 0), ([HEALTHY], 0), ([FAILED], 1), ([HEALTHY, FAILED], 1)],
    ids=["empty", "healthy", "failed", "mixed"],
)
def test_attribute_batch_output_and_exit(tmp_path, capsys, rows, failed, gate, output):
    source = jsonl_file(tmp_path, rows)
    dest = tmp_path / "nested" / "report.json"
    args = ["attribute", source]
    if gate:
        args.append("--fail-on-failure")
    if "json" in output:
        args.append("--json")
    if "file" in output:
        args.extend(["--out", str(dest)])
    assert main(args) == int(gate and failed > 0)
    captured = capsys.readouterr()
    assert captured.err == ""
    if output == "human":
        assert captured.out == f"{failed}/{len(rows)} trajectories failed\n"
        return
    batch = json.loads(captured.out)
    wire = json.dumps(batch, sort_keys=True, separators=(",", ":")) + "\n"
    assert captured.out == wire
    if "file" in output:
        assert dest.read_bytes() == wire.encode()
    assert set(batch) == {"reports", "summary"}
    assert [r["trajectory_id"] for r in batch["reports"]] == [row["trajectory_id"] for row in rows]
    assert batch["summary"]["total_trajectories"] == len(rows)
    assert batch["summary"]["failed_trajectories"] == failed
    assert batch["summary"]["category_counts"] == ({"policy_or_guard_block": 1} if failed else {})


@pytest.mark.parametrize(
    "turn,root,reason",
    [(0, None, None), (1, 1, "unpaired_tool_call"), (2, 2, "policy_or_guard_block")],
)
def test_failure_turn_is_inclusive(tmp_path, capsys, turn, root, reason):
    source = jsonl_file(tmp_path, [FAILED])
    assert main(["attribute", source, "--failure-turn", str(turn), "--json"]) == 0
    (report,) = json.loads(capsys.readouterr().out)["reports"]
    assert (report["root_cause_turn"], report["root_cause_category"]) == (root, reason)
    assert report["failed"] == (root is not None)


@pytest.mark.parametrize(
    "threshold,keys,expected",
    [
        (None, ["a", "a"], "tool_execution_error"),
        (2, ["a", "a"], "repeated_error_loop"),
        (2, ["a", "b"], "retry_exhaustion"),
        (None, ["a", "b", "c"], "retry_exhaustion"),
    ],
)
def test_loop_threshold_after_provider_normalization(tmp_path, capsys, threshold, keys, expected):
    messages = []
    for i, key in enumerate(keys):
        call = {"type": "tool_use", "id": str(i), "name": "read", "input": {"key": key}}
        result = {"type": "tool_result", "tool_use_id": str(i), "is_error": True, "content": "IO"}
        messages.extend(
            [
                {"role": "assistant", "content": [call]},
                {"role": "user", "content": [result]},
            ]
        )
    source = jsonl_file(tmp_path, [{"format": "anthropic", "messages": messages}])
    args = [] if threshold is None else ["--loop-threshold", str(threshold)]
    assert main(["attribute", source, "--json", *args]) == 0
    (report,) = json.loads(capsys.readouterr().out)["reports"]
    assert report["root_cause_category"] == expected


@pytest.mark.parametrize(
    "rows,extra,args,message",
    [
        ([], "", ["--loop-threshold", "1"], "at least 2"),
        ([FAILED], "", ["--loop-threshold", "-1"], "at least 2"),
        ([], "", ["--failure-turn", "-1"], "nonnegative"),
        ([FAILED, HEALTHY], "", ["--failure-turn", "2"], "outside trajectory"),
        ([HEALTHY], "{", [], "line 2"),
        ([], "[]", [], "expected an object"),
        ([], '{"turns":"invalid"}', [], "invalid trajectory"),
    ],
)
def test_invalid_batch_preserves_output(tmp_path, capsys, rows, extra, args, message):
    source = jsonl_file(tmp_path, rows)
    with open(source, "a", encoding="utf-8") as stream:
        stream.write(extra)
    dest = tmp_path / "report.json"
    dest.write_bytes(b"previous report\n")
    assert main(["attribute", source, "--out", str(dest), "--fail-on-failure", *args]) == 2
    captured = capsys.readouterr()
    assert captured.out == "" and message in captured.err
    assert dest.read_bytes() == b"previous report\n"


def test_cli_reports_round_trip_through_published_schemas(tmp_path, capsys):
    source = jsonl_file(tmp_path, [FAILED, HEALTHY])
    assert main(["attribute", source, "--json"]) == 0
    first = capsys.readouterr().out
    assert main(["attribute", source, "--json"]) == 0 and capsys.readouterr().out == first
    batch = json.loads(first)
    exported = aeh.export_artifact_schemas()
    paths = aeh.write_schema_bundle(tmp_path / "schemas")
    checksums = json.loads(paths[-1].read_bytes())["checksums"]
    assert len(exported) == len(checksums) == 19
    for name in (
        "EvalCandidateArtifact",
        "RewardHackingPolicy",
        "RewardHackingReport",
        "BenchmarkItem",
        "ContaminationPolicy",
        "ContaminationReport",
    ):
        checksums.pop(f"{name}.schema.json")
    for model, records in [
        (aeh.AttributionReport, batch["reports"]),
        (aeh.CorpusAttributionSummary, [batch["summary"]]),
    ]:
        name = model.__name__
        path = tmp_path / "schemas" / f"{name}.schema.json"
        assert path in paths
        schema = json.loads(path.read_bytes())
        assert schema == exported[name]
        assert schema["$schema"] == "https://json-schema.org/draft/2020-12/schema"
        assert schema["x-aeh-schema-version"] == "1.3.0"
        assert checksums.pop(path.name) == hashlib.sha256(path.read_bytes()).hexdigest()
        Draft202012Validator.check_schema(schema)
        validator = Draft202012Validator(schema)
        for record in records:
            validator.validate(record)
            assert model.model_validate_json(json.dumps(record)).model_dump(mode="json") == record
    # Digest of the eleven canonical file checksums in the v1.2.0 bundle index.
    legacy = json.dumps(checksums, sort_keys=True, separators=(",", ":")).encode()
    assert hashlib.sha256(legacy).hexdigest() == (
        "640a2badd532d8fb635dca0d5b55b35023278e1da36937101677bd10d3e516f3"
    )


def test_benchmark_failure_attribution(tmp_path, capsys):
    direct, cli = tmp_path / "direct", tmp_path / "cli"
    assert benchmark(direct, check=True) == 0
    stdout = capsys.readouterr().out
    assert main(["benchmark", "--check", "--out-dir", str(cli)]) == 0
    assert capsys.readouterr().out == stdout
    for name in ("summary.json", "summary.md"):
        assert (direct / name).read_bytes() == (cli / name).read_bytes()
    suite = json.loads((cli / "summary.json").read_bytes())
    assert suite["repeat_match"] and len(suite["scenarios"]) == 15
    scenario = suite["scenarios"]["failure_attribution"]
    assert scenario["passed"] and scenario["repeat_match"]
    assert scenario["downstream_cascade"] and scenario["recovered_history_pruned"]
    assert scenario["roots"] == {
        "denied": [1, "policy_or_guard_block"],
        "identical_retries": [0, "repeated_error_loop"],
        "malformed": [0, "malformed_tool_args"],
        "recovered": [None, None],
        "recovered_then_fatal": [5, "tool_execution_error"],
        "varying_retries": [0, "retry_exhaustion"],
    }
    prefix = scenario["monotonic_prefix"]
    assert scenario["prefix_turns"] == 64 and prefix["repair_turn_index"] == 37
    assert prefix["monotonic_verified"] and 0 < prefix["search_probes"] <= 9
    relapse = scenario["relapse_prefix"]
    assert relapse["repair_turn_index"] == 15 and not relapse["monotonic_verified"]
    assert scenario["summary"]["summary_sha256"] == (
        "9bbccd2867638df917ad8f9339ee36536448269e53642acd5f9084d3c5c40b64"
    )
