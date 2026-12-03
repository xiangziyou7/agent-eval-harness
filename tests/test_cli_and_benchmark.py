import hashlib
import json
import runpy
import sys
from pathlib import Path

import pytest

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
    assert set(live) == {"trajectory", "mcp", "resilience", "ood", "adapters", "reliability"}
    assert (
        live["ood"]["manifest_sha256"]
        == "0773091894ff0d54257ae92af99b68eea6b6ab4a242ed4d8d07389601bdc6d14"
    )
    assert live["reliability"]["caught"] == live["reliability"]["schema_traps"] == 4
    assert live["reliability"]["plugin_calls"] == live["reliability"]["stream_count"] == 500
    assert live == report["scenarios"]
    table = benchmark_table(live)
    assert md.split("\n\n")[1] == table
    for name in ("README.md", "README_zh.md"):
        doc = (ROOT / name).read_text(encoding="utf-8")
        assert "v0.3.0" in doc
        start = doc.index("| Scenario | Observed result |")
        assert doc[start:].split("\n\n", 1)[0] == table
