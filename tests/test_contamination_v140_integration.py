import hashlib
import json
import runpy
import sys
from pathlib import Path

import pytest

import agent_eval_harness as aeh
from agent_eval_harness import contamination
from agent_eval_harness.cli import main


def test_contamination_exports():
    assert aeh.__version__ == "1.5.1"
    for name in (
        "ContaminationKind",
        "BenchmarkItem",
        "ContaminationPolicy",
        "ContaminationMatch",
        "ContaminationReport",
        "normalize_text",
        "tokenize_canonical",
        "audit_contamination",
        "verify_contamination_report",
    ):
        assert name in aeh.__all__
        assert getattr(aeh, name) is getattr(contamination, name)


@pytest.mark.parametrize("leak", [False, True])
def test_cli_gate_and_report_verification(tmp_path, monkeypatch, capsys, leak):
    monkeypatch.chdir(tmp_path)
    reference = {"item_id": "r", "prompt_text": "First prompt", "tool_sequence": ["Read"]}
    evaluation = {
        "item_id": "<eval>",
        "prompt_text": "ＦＩＲＳＴ prompt" if leak else "Independent",
    }
    Path("ref.json").write_text(json.dumps([reference]))
    Path("items.jsonl").write_text(json.dumps(evaluation) + "\n")
    Path("policy.json").write_text('{"max_contaminated_fraction":0}')
    args = [
        "check-contamination",
        "--reference",
        "ref.json",
        "--eval",
        "items.jsonl",
        "--policy",
        "policy.json",
    ]
    assert main([*args, "--out", "report.json"]) == int(leak)
    wire = Path("report.json").read_bytes()
    assert capsys.readouterr().out.encode() == wire
    report = json.loads(wire)
    assert report["passed"] is (not leak)
    assert report["contaminated_eval_ids"] == (["<eval>"] if leak else [])
    assert main([*args, "--verify-report", "report.json"]) == 0
    assert capsys.readouterr().out.encode() == wire

    assert main(["report", "--contamination", "report.json", "--out", "report.html"]) == 0
    html = Path("report.html").read_text(encoding="utf-8")
    assert "Evaluation split contamination" in html and "&lt;eval&gt;" in html
    assert ("FAIL / Split contamination" if leak else "PASS / Split contamination") in html

    Path("ambiguous.json").write_bytes(b'{"passed":' + json.dumps(leak).encode() + b"," + wire[1:])
    assert main([*args, "--verify-report", "ambiguous.json"]) == 2
    assert "duplicate field" in capsys.readouterr().err

    report["passed"] = not report["passed"]
    del report["report_sha256"]
    body = json.dumps(report, separators=(",", ":"), sort_keys=True)
    report["report_sha256"] = hashlib.sha256(body.encode()).hexdigest()
    Path("forged.json").write_text(json.dumps(report))
    assert main([*args, "--verify-report", "forged.json", "--out", "report.json"]) == 1
    assert "recomputed audit" in capsys.readouterr().err
    assert Path("report.json").read_bytes() == wire


@pytest.mark.parametrize(
    "name,data",
    [
        ("ref.json", "{}"),
        ("eval.jsonl", '{"prompt_text":"partial"}'),
        ("eval.jsonl", "{"),
        ("policy.json", '{"max_contaminated_fraction":2}'),
    ],
)
def test_invalid_input_preserves_output(tmp_path, monkeypatch, name, data):
    monkeypatch.chdir(tmp_path)
    Path("ref.json").write_text("[]")
    Path("eval.jsonl").write_text('{"item_id":"e","prompt_text":"x"}')
    Path("policy.json").write_text("{}")
    Path(name).write_text(data)
    Path("report.json").write_bytes(b"previous")
    assert (
        main(
            [
                "check-contamination",
                "--reference",
                "ref.json",
                "--eval",
                "eval.jsonl",
                "--policy",
                "policy.json",
                "--out",
                "report.json",
            ]
        )
        == 2
    )
    assert Path("report.json").read_bytes() == b"previous"


@pytest.mark.parametrize(
    "left,right,expected",
    [("task", "other", True), ("", "other", False), ("task", "", False), ("", "", False)],
)
def test_tool_case_in_prompt_and_standalone_traces(left, right, expected):
    reference = aeh.BenchmarkItem(item_id="r", prompt_text=left, tool_sequence=("Read",))
    evaluation = aeh.BenchmarkItem(item_id="e", prompt_text=right, tool_sequence=("READ",))
    report = aeh.audit_contamination(
        [reference], [evaluation], aeh.ContaminationPolicy(tool_ngram_size=1)
    )
    assert bool(report.matches) is expected


def test_schema_bundle_preserves_v130_bytes(tmp_path):
    assert main(["export-schemas", "--out-dir", str(tmp_path)]) == 0
    index = json.loads((tmp_path / "index.json").read_bytes())
    checksums = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in tmp_path.glob("*.schema.json")
    }
    assert len(checksums) == 19 and checksums == index["checksums"]
    for name in ("BenchmarkItem", "ContaminationPolicy", "ContaminationReport"):
        filename = f"{name}.schema.json"
        schema = json.loads((tmp_path / filename).read_bytes())
        assert schema["x-aeh-schema-version"] == "1.4.0"
        assert schema["$schema"] == "https://json-schema.org/draft/2020-12/schema"
        checksums.pop(filename)
    for name in ("EvalCandidateArtifact", "RewardHackingPolicy", "RewardHackingReport"):
        checksums.pop(f"{name}.schema.json")
    # Digest of the exact thirteen file checksums from the v1.3.0 bundle.
    legacy = json.dumps(checksums, sort_keys=True, separators=(",", ":")).encode()
    assert (
        hashlib.sha256(legacy).hexdigest()
        == "1ba494cee1c46584786fbb7bca2b0429cb7410293562c69b8749bcc11e0bbde9"
    )


def test_benchmark_entry_point_parity(tmp_path, monkeypatch):
    runner, cli = tmp_path / "runner", tmp_path / "cli"
    script = Path(__file__).resolve().parents[1] / "benchmarks" / "run_suite.py"
    monkeypatch.setattr(sys, "argv", [str(script), "--check", "--out-dir", str(runner)])
    with pytest.raises(SystemExit) as result:
        runpy.run_path(str(script), run_name="__main__")
    assert result.value.code == 0
    assert main(["benchmark", "--check", "--out-dir", str(cli)]) == 0
    for name in ("summary.json", "summary.md"):
        assert (runner / name).read_bytes() == (cli / name).read_bytes()
    suite = json.loads((cli / "summary.json").read_bytes())
    assert suite["passed"] and suite["repeat_match"] and len(suite["scenarios"]) == 15
    clean = suite["scenarios"]["contamination_clean"]
    assert clean["verified"] and clean["contaminated"] == 0 and clean["evaluated"] == 1
    leaked = suite["scenarios"]["contamination_leakage"]
    assert leaked["verified"] and leaked["forgery_rejected"] and not leaked["gate_passed"]
    assert leaked["inflation_pp"] == 50 and len(leaked["scores"]) == 4
