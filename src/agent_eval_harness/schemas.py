"""Versioned Draft 2020-12 contracts for persisted harness artifacts."""

import json
from pathlib import Path
from typing import Any

from ._core import Model, canonical, sha256, write_text
from .attribution import AttributionReport, CorpusAttributionSummary
from .calibration import CalibrationAuditReport
from .contamination import BenchmarkItem, ContaminationPolicy, ContaminationReport
from .handoff import HandoffAuditReport
from .mcp_fuzzer import FuzzSuiteResult
from .mcp_verifier import MCPAuditReport
from .ood_gate import OODGateResult
from .power import PowerPlanReport
from .registry import EvalRunSnapshot, TrendReport
from .reliability import ReliabilityReport
from .reward_hacking import EvalCandidateArtifact, RewardHackingPolicy, RewardHackingReport
from .rubric import RubricEvaluationReport
from .trajectory import TrajectoryAuditReport

SCHEMA_VERSION = "1.0.0"
_MODELS: dict[str, type[Model]] = {
    "AttributionReport": AttributionReport,
    "BenchmarkItem": BenchmarkItem,
    "CalibrationAuditReport": CalibrationAuditReport,
    "ContaminationPolicy": ContaminationPolicy,
    "ContaminationReport": ContaminationReport,
    "CorpusAttributionSummary": CorpusAttributionSummary,
    "EvalCandidateArtifact": EvalCandidateArtifact,
    "EvalRunSnapshot": EvalRunSnapshot,
    "FuzzSuiteResult": FuzzSuiteResult,
    "HandoffAuditReport": HandoffAuditReport,
    "MCPAuditReport": MCPAuditReport,
    "OODGateResult": OODGateResult,
    "PowerPlanReport": PowerPlanReport,
    "ReliabilityReport": ReliabilityReport,
    "RewardHackingPolicy": RewardHackingPolicy,
    "RewardHackingReport": RewardHackingReport,
    "RubricEvaluationReport": RubricEvaluationReport,
    "TrajectoryAuditReport": TrajectoryAuditReport,
    "TrendReport": TrendReport,
}
_SCHEMA_VERSIONS = {
    EvalCandidateArtifact: "1.5.0",
    RewardHackingPolicy: "1.5.0",
    RewardHackingReport: "1.5.0",
    BenchmarkItem: "1.4.0",
    ContaminationPolicy: "1.4.0",
    ContaminationReport: "1.4.0",
    AttributionReport: "1.3.0",
    CorpusAttributionSummary: "1.3.0",
    PowerPlanReport: "1.2.0",
    RubricEvaluationReport: "1.2.0",
}


def export_artifact_schemas() -> dict[str, dict[str, Any]]:
    result = {}
    for name, model in sorted(_MODELS.items()):
        schema = model.model_json_schema(mode="serialization")
        schema.update(
            {
                "$schema": "https://json-schema.org/draft/2020-12/schema",
                "title": name,
                "x-aeh-schema-version": _SCHEMA_VERSIONS.get(model, SCHEMA_VERSION),
            }
        )
        result[name] = json.loads(canonical(schema))
    return result


def write_schema_bundle(output_dir: Path) -> list[Path]:
    """Return sorted artifact paths followed by the index. Hash the exact UTF-8 files."""
    paths = []
    checksums = {}
    for name, schema in export_artifact_schemas().items():
        path = output_dir / f"{name}.schema.json"
        content = canonical(schema) + "\n"
        write_text(path, content)
        checksums[path.name] = sha256(content)
        paths.append(path)
    index = output_dir / "index.json"
    write_text(index, canonical({"schema_version": SCHEMA_VERSION, "checksums": checksums}) + "\n")
    return [*paths, index]
