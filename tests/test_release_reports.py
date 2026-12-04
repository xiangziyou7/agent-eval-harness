import hashlib
import json
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator

from agent_eval_harness import write_schema_bundle
from agent_eval_harness.cli import main

# SHA-256 of the canonical files exported by v1.1.0, including the final LF.
FROZEN = {
    "CalibrationAuditReport": "a347ecf2feaba083f78e9143b5e5111c22c4cb569d2735497cc103cad4285984",
    "EvalRunSnapshot": "7322e91df417fe16aea32b085d4519d01bb138ef23dd3507657d9ea98f963fd6",
    "FuzzSuiteResult": "55f207a9e2f7d27ffac4e34a2ab7325dafb6a3f3ba910f0730e4ef62b3ce309a",
    "HandoffAuditReport": "e7790d8ebcd8da9345c17b12e4b3bcb7668726cc892df79585b2d338d145262d",
    "MCPAuditReport": "5270248a229fd4d93e9855ef991d3097f0c53e9be24fcab23b499808798980c2",
    "OODGateResult": "c38d622dacda05e36ae86f522d6908937101f77c3e0aa9ea094d1387618bb279",
    "ReliabilityReport": "5968c212a1bd3d1f47c4c3a358365e950bd8e72deb874fd94396456d9f5f8e6e",
    "TrajectoryAuditReport": "e68d31557d5629e261fae06a718b2fef9bdbcf46cc3419ad86c3857d55b1b420",
    "TrendReport": "cf8adf359abf5725edd6198140195346f899a9741984858f7375f6ee9145ffc3",
}


def test_release_schemas_from_cli_reports(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    paths = write_schema_bundle(Path("schemas"))
    assert len(paths) == 20
    for name, digest in FROZEN.items():
        assert (
            hashlib.sha256(Path(f"schemas/{name}.schema.json").read_bytes()).hexdigest() == digest
        )
    Path("rubric").write_text(
        json.dumps(
            {
                "id": "<unsafe>",
                "version": "1",
                "pass_threshold": 0.5,
                "criteria": [
                    {
                        "id": "q",
                        "name": "quality",
                        "min_score": -1,
                        "max_score": 1,
                        "weight": 1,
                        "veto_threshold": 1,
                    }
                ],
            }
        )
    )
    Path("rows").write_text('{"item_id":"i","evaluator_id":"j","criterion_scores":{"q":0.5}}')
    Path("design").write_text('{"baseline_rate":0.6,"min_detectable_effect":0.05}')
    for args, code, name, dest in [
        ("score-rubric --rubric rubric --input rows", 1, "RubricEvaluationReport", "score"),
        ("plan-power --input design", 0, "PowerPlanReport", "plan"),
    ]:
        assert main([*args.split(), "--json", "--out", dest]) == code
        report = json.loads(Path(dest).read_bytes())
        assert report == json.loads(capsys.readouterr().out)
        schema = json.loads(Path(f"schemas/{name}.schema.json").read_bytes())
        assert schema["x-aeh-schema-version"] == "1.2.0"
        Draft202012Validator.check_schema(schema)
        validator = Draft202012Validator(schema)
        validator.validate(report)
        assert not validator.is_valid(report | {"unknown_field": False})
    assert main(["report", "--rubric", "score", "--power", "plan", "--out", "page"]) == 0
    page = Path("page").read_text(encoding="utf-8")
    assert "Rubric decisions" in page and "Sample size and power" in page and "<svg" in page
    assert "<unsafe>" not in page and "&lt;unsafe&gt;" in page
    assert main(["report", "--from-benchmark", "--power", "plan", "--out", "page"]) == 2
    assert Path("page").read_text(encoding="utf-8") == page


@pytest.mark.parametrize("command", ["plan-power", "score-rubric"])
def test_invalid_cli_preserves_saved_report(tmp_path, monkeypatch, capsys, command):
    monkeypatch.chdir(tmp_path)
    Path("out").write_text("previous")
    Path("invalid").write_text("{}")
    args = ["--rubric", "invalid"] if command == "score-rubric" else []
    assert main([command, *args, "--input", "invalid", "--out", "out"]) == 2
    assert "Field required" in capsys.readouterr().err
    assert Path("out").read_text() == "previous"
