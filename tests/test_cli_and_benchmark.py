import hashlib
import json
import re
import runpy
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest
import yaml

from agent_eval_harness._benchmark import benchmark_table, run_suite
from agent_eval_harness.cli import main

ROOT = Path(__file__).resolve().parents[1]


def write(path, row):
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    return str(path)


def test_verify_and_compact_cli(tmp_path, capsys):
    src = write(tmp_path / "chat.jsonl", {"messages": [{"role": "user", "content": "hello"}]})
    assert main(["verify-trajectory", src, "--json"]) == 0
    assert json.loads(capsys.readouterr().out)[0]["passed"]
    dest = tmp_path / "out.jsonl"
    assert main(["compact", src, "--out", str(dest), "--max-turns", "0", "--max-chars", "0"]) == 0
    assert json.loads(dest.read_text())["turns"][0]["content"] == "hello"
    assert main(["verify-trajectory", str(dest)]) == 0 and "PASS" in capsys.readouterr().out


def test_protocol_failure_returns_one(tmp_path, capsys):
    path = write(tmp_path / "bad.jsonl", {"messages": [{"role": "tool", "tool_call_id": "stray"}]})
    assert main(["verify-trajectory", path]) == 1
    assert "ORPHAN_TOOL_RESULT@0" in capsys.readouterr().out


def test_bad_input_preserves_existing_output(tmp_path, capsys):
    path = tmp_path / "broken.jsonl"
    path.write_text('{"messages":[]}\n{')
    dest = tmp_path / "out.jsonl"
    dest.write_text("original")
    assert (
        main(["compact", str(path), "--out", str(dest), "--max-chars", "2", "--max-turns", "1"])
        == 2
    )
    assert "line 2" in capsys.readouterr().err and dest.read_text() == "original"


def test_mcp_list_tools_and_unknown_tool(tmp_path, capsys):
    path = write(
        tmp_path / "tools.json",
        {
            "tools": [
                {
                    "name": "x",
                    "inputSchema": {"properties": {"n": {"type": "integer"}}, "required": ["n"]},
                    "annotations": {"readOnlyHint": True},
                }
            ]
        },
    )
    inv = tmp_path / "inv.jsonl"
    assert main(["verify-mcp", path]) == 0
    capsys.readouterr()
    inv.write_text(
        "\n".join(
            [json.dumps({"tool_name": name, "arguments": {"n": True}}) for name in ("x", "y")]
        )
    )
    assert main(["verify-mcp", path, "--invocations", str(inv), "--json"]) == 1
    report = json.loads(capsys.readouterr().out)
    assert report["invocations_checked"] == 2 and report["tools_checked"] == 1
    assert [v["code"] for v in report["violations"]] == ["ARG_TYPE_MISMATCH", "UNKNOWN_TOOL"]


def test_gate_cli_report(tmp_path, capsys):
    data = {"sample_id": "a", "group_id": "g", "slice_name": "clean", "passed": True, "score": 0.95}
    path = write(tmp_path / "candidate.jsonl", data)
    baseline = write(tmp_path / "baseline.jsonl", data | {"score": 0.98})
    out = tmp_path / "gate.md"
    assert (
        main(
            [
                "gate",
                "--candidate",
                path,
                "--baseline",
                baseline,
                "--seed",
                "6",
                "--min-global",
                "0.9",
                "--min-slice",
                "0.9",
                "--out-md",
                str(out),
                "--json",
            ]
        )
        == 1
    )
    report = json.loads(capsys.readouterr().out)
    assert report["global_delta_ci"]["seed"] == 6 and report["manifest_sha256"] in out.read_text()


def test_missing_file_and_empty_input(tmp_path, capsys):
    path = tmp_path / "input.jsonl"
    assert main(["verify-trajectory", str(path)]) == 2
    path.write_bytes(b"")
    assert main(["verify-trajectory", str(path)]) == 2
    assert "no records" in capsys.readouterr().err


def test_benchmark_entry_points_and_readme_metrics(tmp_path, monkeypatch, capsys):
    args = ["--out-dir", str(tmp_path), "--check"]
    monkeypatch.setattr(sys, "argv", ["run_suite.py", *args])
    with pytest.raises(SystemExit) as exc:
        runpy.run_path(str(ROOT / "benchmarks" / "run_suite.py"), run_name="__main__")
    assert exc.value.code == 0
    summary = (tmp_path / "summary.json").read_bytes()
    md = (tmp_path / "summary.md").read_bytes().decode()
    assert capsys.readouterr().out == md
    assert main(["benchmark", *args]) == 0
    assert (tmp_path / "summary.json").read_bytes() == summary
    assert (tmp_path / "summary.md").read_bytes().decode() == md
    report = json.loads(summary)
    payload = json.dumps(report["scenarios"], sort_keys=True, separators=(",", ":")).encode()
    assert report["suite_sha256"] == hashlib.sha256(payload).hexdigest()
    assert report["passed"] and report["repeat_match"]
    live = run_suite()
    assert set(live) == {
        "trajectory",
        "mcp",
        "resilience",
        "ood",
        "adapters",
        "reliability",
        "handoffs",
        "otlp",
        "calibration",
        "rubric_veto_and_agreement",
        "eval_gate_power_planning",
        "failure_attribution",
        "contamination_clean",
        "contamination_leakage",
        "reward_hacking_gate",
    }
    assert (
        live["ood"]["manifest_sha256"]
        == "0773091894ff0d54257ae92af99b68eea6b6ab4a242ed4d8d07389601bdc6d14"
    )
    assert live["reliability"]["caught"] == live["reliability"]["schema_traps"] == 4
    assert live["reliability"]["plugin_calls"] == live["reliability"]["stream_count"] == 500
    assert live == report["scenarios"]
    h = live["handoffs"]
    o = live["otlp"]
    assert (o["spans"], o["turns"], o["defects"], o["runs"], o["schemas"]) == (2, 4, 0, 6, 19)
    assert o["drift_rejected"] and o["healthy_passed"] and o["repeat_match"]
    assert len(o["checksums"]) == 19
    assert live["calibration"]["bias_rejected"] and live["calibration"]["cyclic_triads"] == 1
    assert h["caught"] == 2 and h["p_two_sided"] == 2 / h["permutations"]
    assert h["mde"] > 0 and h["invalid"] > 0 and h["mismatches"] == 0
    table = benchmark_table(live)
    assert md.split("\n\n")[1] == table
    for name in ("README.md", "README_zh.md"):
        doc = (ROOT / name).read_text(encoding="utf-8")
        assert "v1.1.0" in doc
        start = doc.index("| Scenario | Observed result |")
        assert doc[start:].split("\n\n", 1)[0] == table


def test_version_and_exports():
    import agent_eval_harness as aeh

    assert (
        aeh.__version__
        == tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["version"]
        == "1.5.0"
    )
    assert all(hasattr(aeh, name) for name in aeh.__all__)
    assert aeh.OODGateReport is aeh.OODGateResult
    assert aeh.MCPToolSpec is aeh.MCPToolSchema


def test_handoffs_cli_budget_and_array_allowlist(tmp_path, capsys):
    root = {"span_id": "r", "agent_id": "a", "status": "completed", "allowed_delegatees": ["b"]}
    child = {"span_id": "c", "agent_id": "b", "parent_span_id": "r", "status": "completed"}
    path = write(tmp_path / "spans.json", [child, root])
    budget = write(
        tmp_path / "budget.json",
        {
            "max_depth": 0,
            "max_total_tokens": 0,
            "max_total_cost_usd": 0.0,
            "max_total_tool_calls": 0,
        },
    )
    assert main(["handoffs", path, "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["topological_order"] == ["r", "c"]
    assert main(["handoffs", path, "--budget", budget]) == 1
    assert "max_depth_exceeded c" in capsys.readouterr().out
    assert main(["handoffs", budget]) == 2


def test_fuzz_cli_wire_format_filter_and_limit(tmp_path, capsys):
    path = write(
        tmp_path / "tools.json",
        {
            "tools": [
                {
                    "name": "n",
                    "inputSchema": {"properties": {"n": {"type": "integer"}}},
                    "outputSchema": {"type": "integer"},
                },
                {"name": "empty", "input_schema": {}},
            ]
        },
    )
    args = ["fuzz-mcp", path, "--tool", "n", "--json", "--seed", "17"]
    assert main(args) == 0
    first = capsys.readouterr().out
    assert main(args) == 0 and capsys.readouterr().out == first
    (suite,) = json.loads(first)
    assert suite["passed"] and suite["seed"] == 17 and suite["tool_name"] == "n"
    assert any(c["mutation_kind"] == "non_finite" for c in suite["cases"])
    assert main(["fuzz-mcp", path, "--max-cases", "1"]) == 0
    assert "empty PASS / 1 cases" in capsys.readouterr().out
    assert main(["fuzz-mcp", path, "--tool", "absent"]) == 2


def test_ood_alias_and_significance_option(tmp_path, capsys):
    path = write(
        tmp_path / "rows",
        {"sample_id": "s", "group_id": "g", "slice_name": "s", "score": 1, "passed": True},
    )
    assert (
        main(
            ["ood-gate", "--candidate", path, "--baseline", path, "--max-p-value", ".05", "--json"]
        )
        == 1
    )
    report = json.loads(capsys.readouterr().out)
    assert (
        report["significance"]["two_sided_p_value"] == 1
        and "max_p_value" in report["failure_reasons"]
    )


@pytest.mark.parametrize("exit_code,status", [(0, "PASS"), (1, "FAIL"), (2, "ERROR")])
@pytest.mark.parametrize(
    "command", ["handoffs", "trend", "import-otlp", "calibrate-judge", "score-rubric", "plan-power"]
)
def test_composite_action_invokes_literal_arguments_and_propagates_status(
    tmp_path, monkeypatch, exit_code, status, command
):
    action = yaml.safe_load((ROOT / "action.yml").read_text(encoding="utf-8"))
    assert action["runs"]["using"] == "composite"
    setup, install, evaluate = action["runs"]["steps"]
    assert re.fullmatch(r"actions/setup-python@[0-9a-f]{40}", setup["uses"])
    assert setup["with"]["python-version"] == "${{ inputs.python-version }}"
    assert action["inputs"]["python-version"]["default"] == "3.11"
    assert "GITHUB_ACTION_PATH" in install["run"]
    argv = []

    def run(cmd):
        argv.extend(cmd)
        return subprocess.CompletedProcess(cmd, exit_code)

    monkeypatch.setattr(subprocess, "run", run)
    dest = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(dest))
    monkeypatch.setenv("AEH_COMMAND", command)
    monkeypatch.setenv("AEH_ARGS", json.dumps(["spans with spaces.json", "--json"]))
    step = tmp_path / "evaluate.py"
    step.write_text(evaluate["run"], encoding="utf-8")
    with pytest.raises(SystemExit) as exc:
        runpy.run_path(str(step), run_name="__main__")
    assert argv[-3:] == [command, "spans with spaces.json", "--json"]
    assert argv[:4] == [sys.executable, "-I", "-m", "agent_eval_harness.cli"]
    assert exc.value.code == exit_code and status in dest.read_text()
