"""Offline agent evaluation command-line interface."""

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any, TypeVar

from pydantic import TypeAdapter, ValidationError

from ._benchmark import benchmark, render_benchmark_report
from ._core import Model, canonical, jsonl, write_text
from .attribution import attribute_trajectory_failure, summarize_failure_attributions
from .calibration import (
    CalibrationAuditReport,
    CalibrationGateConfig,
    CalibrationInput,
    evaluate_calibration,
)
from .contamination import (
    BenchmarkItem,
    ContaminationPolicy,
    ContaminationReport,
    audit_contamination,
    verify_contamination_report,
)
from .diff import TrajectoryDiffReport, diff_trajectory_pairs
from .handoff import AgentSpan, HandoffTreeBudget, HandoffVerifier
from .html_report import render_html_report
from .mcp_fuzzer import MCPContractFuzzer
from .mcp_verifier import (
    ContractReport,
    ContractViolation,
    MCPInvocation,
    MCPToolSpec,
    verify_invocation,
    verify_tool_specs,
)
from .ood_gate import EvalRecord, OODGateConfig, evaluate_ood_gate, render_markdown_report
from .otlp import from_otlp_json
from .power import PowerPlanReport, PowerPlanRequest, plan_eval_sample_size
from .registry import EvalRunRegistry
from .reliability import (
    ReliabilityGateConfig,
    ReliabilityReport,
    evaluate_reliability,
    load_trial_records_jsonl,
)
from .reward_hacking import (
    EvalCandidateArtifact,
    RewardHackingPolicy,
    RewardHackingReport,
    audit_reward_hacking,
    verify_reward_hacking_report,
)
from .rubric import EvalRubric, RubricEvaluationReport, RubricScoreInput, evaluate_rubric
from .schemas import write_schema_bundle
from .trajectory import (
    Trajectory,
    compact_trajectory,
    load_trajectory_jsonl,
    verify_trajectory_integrity,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="aeh", description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    verify = subs.add_parser(
        "verify-trajectory", aliases=["audit"], help="audit each transcript in a JSONL file"
    )
    verify.add_argument("file", type=Path)
    verify.add_argument("--max-tool-output-chars", type=int, default=65536)
    attribute = subs.add_parser("attribute", help="locate root causes of trajectory failures")
    attribute.add_argument("trajectories_jsonl", type=Path)
    attribute.add_argument("--loop-threshold", type=int, default=3, help="minimum failing attempts")
    attribute.add_argument("--failure-turn", type=int, help="last turn to inspect (zero-based)")
    attribute.add_argument("--fail-on-failure", action="store_true")
    attribute.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    attribute.add_argument("--out", type=Path, help="save the canonical JSON batch")
    contamination = subs.add_parser("check-contamination", help="audit overlap across two splits")
    contamination.add_argument("--reference", required=True, type=Path, help="JSON array or JSONL")
    contamination.add_argument("--eval", required=True, type=Path, help="JSON array or JSONL")
    reward = subs.add_parser("check-reward-hacking", help="audit candidate evaluation artifacts")
    reward.add_argument("--items", required=True, type=Path, help="JSON array or JSONL")
    contamination.add_argument("--policy", type=Path, help="contamination policy JSON")
    reward.add_argument("--policy", type=Path, help="reward hacking policy JSON")
    for gate_parser in (contamination, reward):
        gate_parser.add_argument("--out", type=Path, help="save the canonical JSON report")
        gate_parser.add_argument(
            "--verify-report", type=Path, help="verify a saved report by recomputation"
        )
    compact = subs.add_parser("compact", help="retain whole tool exchanges")
    compact.add_argument("file", type=Path)
    compact.add_argument("--out", type=Path, required=True)
    compact.add_argument("--max-turns", type=int, required=True)
    compact.add_argument("--max-chars", type=int, required=True)
    mcp = subs.add_parser("verify-mcp", help="validate tool declarations and calls")
    mcp.add_argument("specs", type=Path)
    mcp.add_argument("--invocations", type=Path)
    fuzz = subs.add_parser("fuzz-mcp", help="probe MCP tool input contracts")
    fuzz.add_argument("schemas", type=Path)
    fuzz.add_argument("--tool")
    fuzz.add_argument("--seed", type=int, default=0)
    fuzz.add_argument("--max-cases", type=int, default=64)
    handoffs = subs.add_parser("handoffs", help="audit a JSON array of agent spans")
    handoffs.add_argument("spans", type=Path)
    handoffs.add_argument("--budget", type=Path)
    gate = subs.add_parser(
        "gate", aliases=["ood-gate"], help="evaluate paired regression and slice thresholds"
    )
    gate.add_argument("--candidate", type=Path, required=True)
    gate.add_argument("--baseline", type=Path)
    gate.add_argument("--min-global", type=float, default=0.90)
    gate.add_argument("--min-slice", type=float, default=0.85)
    gate.add_argument("--seed", type=int, default=20261203)
    gate.add_argument("--max-p-value", type=float)
    gate.add_argument("--out-md", type=Path)
    for flag in ("max-p95-latency-ratio", "max-mean-token-ratio", "max-mean-cost-ratio"):
        gate.add_argument("--" + flag, type=float)
    reliability = subs.add_parser(
        "reliability", help="measure repeated-trial success and consistency"
    )
    reliability.add_argument("file", type=Path)
    reliability.add_argument("--baseline", type=Path)
    reliability.add_argument("--k", default="1,3,5", help="comma-separated sample sizes")
    reliability.add_argument("--min-pass-hat-k", action="append", default=[], metavar="K=RATE")
    reliability.add_argument("--max-flaky-rate", type=float)
    reliability.add_argument("--max-pass-hat-drop", type=float)
    calibration = subs.add_parser("calibrate-judge", help="audit judge agreement and calibration")
    calibration.add_argument("--input", type=Path, required=True)
    calibration.add_argument("--out", type=Path)
    defaults = CalibrationGateConfig()
    calibration.add_argument("--min-kappa", type=float, default=defaults.min_kappa)
    calibration.add_argument("--max-position-bias", type=float, default=defaults.max_position_bias)
    calibration.add_argument("--max-ece", type=float, default=defaults.max_ece)
    rubric = subs.add_parser("score-rubric", help="apply a rubric to evaluator ratings")
    rubric.add_argument("--rubric", required=True, type=Path, help="rubric JSON")
    rubric.add_argument("--input", required=True, type=Path, help="one rating per JSONL line")
    power = subs.add_parser("plan-power", help="plan the sample size for an evaluation gate")
    power.add_argument("--input", required=True, type=Path, help="power plan request JSON")
    for command in (rubric, power):
        command.add_argument("--json", action="store_true")
        command.add_argument("--out", type=Path, help="save the report as JSON")
    bench = subs.add_parser("benchmark", help="run the offline reference suite")
    bench.add_argument("--out-dir", type=Path, default=Path("benchmark-results"))
    bench.add_argument("--check", action="store_true")
    diff = subs.add_parser("diff", help="compare tool decisions and final outputs by trajectory ID")
    diff.add_argument("baseline", type=Path)
    diff.add_argument("candidate", type=Path)
    diff.add_argument("--fail-on-drift", action="store_true")
    report = subs.add_parser("report", help="write a standalone HTML audit")
    report.add_argument("--out", type=Path, required=True)
    report.add_argument("--trajectory", type=Path)
    report.add_argument("--baseline", type=Path)
    report.add_argument("--candidate", type=Path)
    report.add_argument("--mcp-tools", type=Path)
    report.add_argument("--invocations", type=Path)
    report.add_argument("--reliability", type=Path, help="trial JSONL or reliability report JSON")
    report.add_argument("--calibration", type=Path, help="saved calibration audit JSON")
    report.add_argument("--rubric", type=Path, help="saved rubric evaluation JSON")
    report.add_argument("--power", type=Path, help="saved power plan JSON")
    report.add_argument("--contamination", type=Path, help="saved contamination report JSON")
    report.add_argument("--from-benchmark", action="store_true")
    otlp = subs.add_parser("import-otlp", help="convert an OTLP trace export")
    otlp.add_argument("otlp_json", type=Path)
    otlp.add_argument("--out-spans", type=Path)
    otlp.add_argument("--out-trajectory", type=Path)
    otlp.add_argument("--verify", action="store_true")
    trend = subs.add_parser("trend", help="check the latest evaluation against preceding runs")
    trend.add_argument("ledger_jsonl", type=Path)
    trend.add_argument("--window", type=int, default=5)
    trend.add_argument("--max-score-drop", type=float, default=0.02)
    schemas = subs.add_parser("export-schemas", help="write artifact schemas and checksum index")
    schemas.add_argument("--out-dir", type=Path, required=True)
    for cmd in (verify, mcp, gate, diff, reliability, handoffs, fuzz, otlp, trend, calibration):
        cmd.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    return parser


def _tool_specs(path: Path) -> list[MCPToolSpec]:
    raw = json.loads(path.read_text(encoding="utf-8-sig"))
    if isinstance(raw, dict):
        raw = raw.get("tools", [raw])
    if not isinstance(raw, list):
        raise TypeError("expected a tool list")
    specs = []
    for item in raw:
        if not isinstance(item, dict):
            raise TypeError("expected a tool declaration object")
        if "inputSchema" in item:
            item = {
                "name": item["name"],
                "description": item.get("description", ""),
                "input_schema": item["inputSchema"],
                "output_schema": item.get("outputSchema"),
                "read_only": item.get("annotations", {}).get("readOnlyHint", False),
            }
        specs.append(MCPToolSpec.model_validate(item))
    return specs


def _contracts(path: Path, invocations: Path | None) -> ContractReport:
    specs = _tool_specs(path)
    report = verify_tool_specs(specs)
    issues = list(report.violations)
    by_name = {s.name: s for s in specs}
    checked = 0
    if invocations is not None:
        for _, row in jsonl(invocations):
            inv = MCPInvocation.model_validate(row)
            checked += 1
            spec = by_name.get(inv.tool_name)
            if spec is None:
                issues.append(
                    ContractViolation(
                        code="UNKNOWN_TOOL",
                        severity="error",
                        tool_name=inv.tool_name,
                        field_path="$",
                        message="Tool name is undeclared",
                    )
                )
            else:
                issues.extend(verify_invocation(spec, inv))
    return ContractReport(
        passed=all(i.severity != "error" for i in issues),
        violations=tuple(issues),
        tools_checked=len(specs),
        invocations_checked=checked,
    )


def _records(path: Path) -> list[EvalRecord]:
    return [EvalRecord.model_validate(row) for _, row in jsonl(path)]


_Item = TypeVar("_Item", bound=Model)
_BENCHMARK_ITEMS: TypeAdapter[list[BenchmarkItem]] = TypeAdapter(list[BenchmarkItem])
_CANDIDATE_ARTIFACTS: TypeAdapter[list[EvalCandidateArtifact]] = TypeAdapter(
    list[EvalCandidateArtifact]
)


def _audit_items(path: Path, model: type[_Item], adapter: TypeAdapter[list[_Item]]) -> list[_Item]:
    if path.suffix.lower() == ".jsonl":
        return [model.model_validate_json(canonical(row)) for _, row in jsonl(path)]
    return adapter.validate_json(path.read_text(encoding="utf-8-sig"))


def _read_saved_report(path: Path) -> Any:
    def unique_fields(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        fields = dict(pairs)
        if len(fields) != len(pairs):
            raise ValueError("duplicate field in saved report")
        return fields

    return json.loads(path.read_bytes(), object_pairs_hook=unique_fields)


def _check_contamination(args: argparse.Namespace) -> int:
    references = _audit_items(args.reference, BenchmarkItem, _BENCHMARK_ITEMS)
    evaluation = _audit_items(args.eval, BenchmarkItem, _BENCHMARK_ITEMS)
    policy = (
        ContaminationPolicy.model_validate_json(args.policy.read_bytes()) if args.policy else None
    )
    if args.verify_report:
        raw = _read_saved_report(args.verify_report)
        verified, reasons = verify_contamination_report(raw, references, evaluation, policy)
        if not verified:
            print("aeh: " + ", ".join(reasons), file=sys.stderr)
            return 1
        wire = canonical(raw)
        status = 0
    else:
        report = audit_contamination(references, evaluation, policy)
        wire = canonical(report.model_dump(mode="json"))
        status = int(not report.passed)
    return _emit_gate(wire, args.out, status)


def _check_reward_hacking(args: argparse.Namespace) -> int:
    items = _audit_items(args.items, EvalCandidateArtifact, _CANDIDATE_ARTIFACTS)
    policy = (
        RewardHackingPolicy.model_validate_json(args.policy.read_bytes()) if args.policy else None
    )
    report = audit_reward_hacking(items, policy=policy)
    wire = canonical(report.model_dump(mode="json"))
    status = int(not report.passed)
    if args.verify_report:
        supplied = canonical(_read_saved_report(args.verify_report))
        if supplied != wire or not verify_reward_hacking_report(
            RewardHackingReport.model_validate_json(supplied)
        ):
            print("aeh: report differs from the recomputed audit", file=sys.stderr)
            return 1
        status = 0
    return _emit_gate(wire, args.out, status)


def _emit_gate(wire: str, out: Path | None, status: int) -> int:
    if out:
        write_text(out, wire + "\n")
    print(wire)
    return status


def _diff_files(baseline: Path, candidate: Path) -> tuple[TrajectoryDiffReport, ...]:
    reports = diff_trajectory_pairs(
        load_trajectory_jsonl(baseline), load_trajectory_jsonl(candidate)
    )
    if not reports:
        raise ValueError("trajectory files contain no records")
    return reports


def _read_reliability(path: Path) -> ReliabilityReport:
    if path.suffix.lower() != ".jsonl":
        raw = path.read_text(encoding="utf-8-sig")
        try:
            value = json.loads(raw)
        except json.JSONDecodeError:
            pass
        else:
            if isinstance(value, dict) and "task_id" not in value:
                return ReliabilityReport.model_validate_json(raw)
    return evaluate_reliability(load_trial_records_jsonl(path))


def _write_report(args: argparse.Namespace) -> None:
    if args.from_benchmark:
        if any(
            (
                args.trajectory,
                args.baseline,
                args.candidate,
                args.mcp_tools,
                args.invocations,
                args.reliability,
                args.calibration,
                args.rubric,
                args.power,
                args.contamination,
            )
        ):
            raise ValueError("--from-benchmark uses the bundled fixtures exclusively")
        html = render_benchmark_report()
    else:
        if bool(args.baseline) != bool(args.candidate):
            raise ValueError("--baseline and --candidate must be supplied together")
        if args.invocations and not args.mcp_tools:
            raise ValueError("--invocations requires --mcp-tools")
        if not any(
            (
                args.trajectory,
                args.baseline,
                args.mcp_tools,
                args.reliability,
                args.calibration,
                args.rubric,
                args.power,
                args.contamination,
            )
        ):
            raise ValueError("supply an audit input or --from-benchmark")
        audits = []
        if args.trajectory:
            audits = [
                verify_trajectory_integrity(t) for t in load_trajectory_jsonl(args.trajectory)
            ]
            if not audits:
                raise ValueError("trajectory file contains no records")
        html = render_html_report(
            trajectory_reports=audits,
            contamination_report=ContaminationReport.model_validate_json(
                args.contamination.read_bytes()
            )
            if args.contamination
            else None,
            rubric_report=RubricEvaluationReport.model_validate_json(args.rubric.read_bytes())
            if args.rubric
            else None,
            power_report=PowerPlanReport.model_validate_json(args.power.read_bytes())
            if args.power
            else None,
            calibration_report=CalibrationAuditReport.model_validate_json(
                args.calibration.read_bytes()
            )
            if args.calibration
            else None,
            reliability_report=_read_reliability(args.reliability) if args.reliability else None,
            diff_reports=_diff_files(args.baseline, args.candidate) if args.baseline else (),
            mcp_report=_contracts(args.mcp_tools, args.invocations) if args.mcp_tools else None,
        )
    write_text(args.out, html)


def _run(args: argparse.Namespace) -> int:
    if args.command == "check-contamination":
        return _check_contamination(args)
    if args.command == "check-reward-hacking":
        return _check_reward_hacking(args)
    if args.command == "export-schemas":
        for path in write_schema_bundle(args.out_dir):
            print(path.name)
        return 0
    if args.command == "benchmark":
        return benchmark(args.out_dir, args.check)
    if args.command == "attribute":
        if args.loop_threshold < 2:
            raise ValueError("loop_threshold must be at least 2")
        if args.failure_turn is not None and args.failure_turn < 0:
            raise ValueError("failure_turn must be nonnegative")
        attributions = [
            attribute_trajectory_failure(
                trace, failure_turn=args.failure_turn, loop_threshold=args.loop_threshold
            )
            for trace in load_trajectory_jsonl(args.trajectories_jsonl)
        ]
        summary = summarize_failure_attributions(attributions)
        if args.json or args.out:
            payload = canonical(
                {
                    "summary": summary.model_dump(mode="json"),
                    "reports": [report.model_dump(mode="json") for report in attributions],
                }
            )
            if args.out:
                write_text(args.out, payload + "\n")
            print(payload)
        else:
            print(f"{summary.failed_trajectories}/{summary.total_trajectories} trajectories failed")
        return int(args.fail_on_failure and summary.failed_trajectories > 0)
    if args.command == "report":
        _write_report(args)
        return 0
    if args.command == "diff":
        pairs = _diff_files(args.baseline, args.candidate)
        if args.json:
            print(canonical([p.model_dump() for p in pairs]))
        else:
            for p in pairs:
                first = p.first_divergence
                status = (
                    "identical"
                    if first is None
                    else f"{first.kind}@{first.turn_index}: {first.summary}"
                )
                print(f"{p.baseline_id} {status} ({len(p.divergences)} divergences)")
        return int(args.fail_on_drift and any(not p.identical for p in pairs))
    if args.command == "compact":
        trajectories = load_trajectory_jsonl(args.file)
        lines = (
            compact_trajectory(
                t, max_turns=args.max_turns, max_chars=args.max_chars
            ).model_dump_json()
            for t in trajectories
        )
        write_text(args.out, "".join(line + "\n" for line in lines))
        return 0
    data: Any
    if args.command == "score-rubric":
        rubric = EvalRubric.model_validate_json(args.rubric.read_bytes())
        result = evaluate_rubric(
            rubric, (RubricScoreInput.model_validate(row) for _, row in jsonl(args.input))
        )
        passed, data = result.passed, result.model_dump()
        rating_lines = [f"Rubric {'PASS' if passed else 'FAIL'} / {len(result.results)} ratings"]
        for rating in result.results:
            details = [
                f"{kind}={','.join(ids)}"
                for kind, ids in (
                    ("veto", rating.veto_failures),
                    ("missing", rating.missing_criteria),
                    ("unknown", rating.unknown_criteria),
                    ("invalid", rating.invalid_scores),
                )
                if ids
            ]
            rating_lines.append(
                f"{rating.item_id} / {rating.evaluator_id} "
                f"{'PASS' if rating.passed else 'FAIL'} {rating.weighted_score:.6f} "
                + " ".join(details)
            )
        human = "\n".join(rating_lines)
        if args.out:
            write_text(args.out, canonical(data) + "\n")
    elif args.command == "plan-power":
        plan = plan_eval_sample_size(PowerPlanRequest.model_validate_json(args.input.read_bytes()))
        passed, data = True, plan.model_dump()
        human = f"{plan.recommendation} Achieved power {plan.achieved_power:.4f}"
        if plan.warning_flags:
            human += "\n" + ", ".join(plan.warning_flags)
        if args.out:
            write_text(args.out, canonical(data) + "\n")
    elif args.command == "import-otlp":
        paths = [p.resolve() for p in (args.otlp_json, args.out_spans, args.out_trajectory) if p]
        if len(set(paths)) != len(paths):
            raise ValueError("input and output paths must be distinct")
        spans, turns = from_otlp_json(args.otlp_json.read_text(encoding="utf-8-sig"))
        trace = Trajectory(trajectory_id="otlp", turns=tuple(turns))
        data = {
            "spans": [s.model_dump(mode="json") for s in spans],
            "trajectory": trace.model_dump(mode="json"),
        }
        passed = True
        if args.verify:
            delegation = HandoffVerifier().verify(spans)
            integrity = verify_trajectory_integrity(trace)
            passed = delegation.passed and integrity.passed
            data.update(
                handoff_audit=delegation.model_dump(), trajectory_audit=integrity.model_dump()
            )
        if args.out_spans:
            write_text(args.out_spans, canonical(data["spans"]) + "\n")
        if args.out_trajectory:
            write_text(args.out_trajectory, canonical(data["trajectory"]) + "\n")
        human = f"Imported {len(spans)} spans, {len(turns)} turns"
        if args.verify:
            human += " / " + ("PASS" if passed else "FAIL")
    elif args.command == "trend":
        if not args.ledger_jsonl.is_file():
            raise ValueError("expected an existing JSONL ledger")
        trend = EvalRunRegistry(args.ledger_jsonl).evaluate_trend(
            window=args.window, max_score_drop=args.max_score_drop
        )
        passed, data = trend.passed, trend.model_dump()
        human = "\n".join(
            [
                f"Trend {'PASS' if passed else 'FAIL'} / {trend.total_runs} runs",
                *(f"{a.metric}: {a.message}" for a in trend.alerts),
            ]
        )
    elif args.command == "handoffs":
        spans = TypeAdapter(list[AgentSpan]).validate_json(
            args.spans.read_text(encoding="utf-8-sig")
        )
        budget = (
            HandoffTreeBudget.model_validate_json(args.budget.read_bytes()) if args.budget else None
        )
        handoff = HandoffVerifier(budget).verify(spans)
        passed, data = handoff.passed, handoff.model_dump()
        human = "\n".join(
            [
                f"Handoffs {'PASS' if passed else 'FAIL'} / {handoff.total_spans} spans",
                *(f"{v.code} {v.span_id or ''}" for v in handoff.defects),
            ]
        )
    elif args.command == "fuzz-mcp":
        specs = [s for s in _tool_specs(args.schemas) if args.tool is None or s.name == args.tool]
        if not specs or len({s.name for s in specs}) != len(specs):
            raise ValueError("expected one or more uniquely named matching tools")
        fuzzer = MCPContractFuzzer(args.seed)
        suites = [fuzzer.fuzz_tool(s, max_cases=args.max_cases) for s in specs]
        data = [s.model_dump(mode="json") for s in suites]
        passed = all(s.passed for s in suites)
        human = "\n".join(
            f"{s.tool_name} {'PASS' if s.passed else 'FAIL'} / {s.total_cases} cases, "
            f"{s.contract_mismatches} mismatches"
            for s in suites
        )
    elif args.command in ("verify-trajectory", "audit"):
        reports = [
            verify_trajectory_integrity(t, max_tool_output_chars=args.max_tool_output_chars)
            for t in load_trajectory_jsonl(args.file)
        ]
        if not reports:
            raise ValueError("trajectory file contains no records")
        data = [r.model_dump() for r in reports]
        passed = all(r.passed for r in reports)
        human = "\n".join(
            f"{r.trajectory_id} {'PASS' if r.passed else 'FAIL'} "
            + ", ".join(f"{v.code}@{v.turn_index}" for v in r.violations)
            for r in reports
        )
    elif args.command == "calibrate-judge":
        calibration = evaluate_calibration(
            CalibrationInput.model_validate_json(args.input.read_text(encoding="utf-8-sig")),
            CalibrationGateConfig(
                min_kappa=args.min_kappa,
                max_ece=args.max_ece,
                max_position_bias=args.max_position_bias,
            ),
        )
        passed, data = calibration.passed, calibration.model_dump()
        human = "\n".join(
            [
                f"Judge calibration {'PASS' if passed else 'FAIL'}",
                (
                    f"Cohen's kappa {calibration.cohens_kappa:.4f} / ECE {calibration.calibration.ece:.4f}"
                    f" / position bias {calibration.pairwise.position_bias_rate:.4f}"
                ),
                *calibration.failure_reasons,
            ]
        )
        if args.out:
            write_text(args.out, canonical(data) + "\n")
    elif args.command == "reliability":
        floors = {}
        for threshold in args.min_pass_hat_k:
            key, rate = threshold.split("=")
            if int(key) in floors:
                raise ValueError("duplicate pass^k threshold")
            floors[int(key)] = float(rate)
        reliability = evaluate_reliability(
            load_trial_records_jsonl(args.file),
            baseline=load_trial_records_jsonl(args.baseline) if args.baseline else None,
            config=ReliabilityGateConfig(
                ks=tuple(int(k) for k in args.k.split(",")),
                min_pass_hat_k=floors,
                max_flaky_rate=args.max_flaky_rate,
                max_pass_hat_drop=args.max_pass_hat_drop,
            ),
        )
        passed, data = reliability.passed, reliability.model_dump()
        human = "\n".join(
            [
                f"Reliability {'PASS' if passed else 'FAIL'} / {reliability.flaky_task_count} flaky of {reliability.task_count} tasks",
                *(
                    f"k={k} pass@k={reliability.overall_pass_at_k[k]:.6f} pass^k={reliability.overall_pass_hat_k[k]:.6f}"
                    for k in reliability.ks
                ),
                *reliability.failure_reasons,
            ]
        )
    elif args.command == "verify-mcp":
        contracts = _contracts(args.specs, args.invocations)
        data = contracts.model_dump()
        passed = contracts.passed
        human = "\n".join(
            [
                f"MCP {'PASS' if passed else 'FAIL'}",
                *(f"{v.code} {v.tool_name} {v.field_path}" for v in contracts.violations),
            ]
        )
    else:
        config = OODGateConfig(
            min_global_score=args.min_global,
            min_slice_score=args.min_slice,
            seed=args.seed,
            max_p_value=args.max_p_value,
            max_p95_latency_ratio=args.max_p95_latency_ratio,
            max_mean_token_ratio=args.max_mean_token_ratio,
            max_mean_cost_ratio=args.max_mean_cost_ratio,
        )
        gate = evaluate_ood_gate(
            _records(args.candidate),
            baseline=_records(args.baseline) if args.baseline else None,
            config=config,
        )
        human = render_markdown_report(gate)
        if args.out_md:
            write_text(args.out_md, human)
        passed, data = gate.passed, gate.model_dump()
    print(canonical(data) if args.json else human.rstrip())
    return 0 if passed else 1


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        return _run(args)
    except ValidationError as exc:
        if args.command in ("score-rubric", "plan-power"):
            for error in exc.errors(include_input=False):
                path = ".".join(map(str, error["loc"])) or "input"
                print(f"aeh: {path}: {error['msg']}", file=sys.stderr)
            return 2
        fields = ", ".join(".".join(map(str, e["loc"])) for e in exc.errors(include_input=False))
        print(f"aeh: invalid input at {fields}", file=sys.stderr)
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        print(f"aeh: {exc}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
