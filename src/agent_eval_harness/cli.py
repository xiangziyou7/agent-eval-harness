"""Offline agent evaluation command-line interface."""

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from ._benchmark import benchmark
from ._core import canonical, jsonl, write_text
from .mcp_verifier import (
    ContractReport,
    ContractViolation,
    MCPInvocation,
    MCPToolSpec,
    verify_invocation,
    verify_tool_specs,
)
from .ood_gate import EvalRecord, OODGateConfig, evaluate_ood_gate, render_markdown_report
from .trajectory import compact_trajectory, load_trajectory_jsonl, verify_trajectory_integrity


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="aeh", description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    verify = subs.add_parser("verify-trajectory", help="audit each transcript in a JSONL file")
    verify.add_argument("file", type=Path)
    verify.add_argument("--max-tool-output-chars", type=int, default=65536)
    compact = subs.add_parser("compact", help="retain whole tool exchanges")
    compact.add_argument("file", type=Path)
    compact.add_argument("--out", type=Path, required=True)
    compact.add_argument("--max-turns", type=int, required=True)
    compact.add_argument("--max-chars", type=int, required=True)
    mcp = subs.add_parser("verify-mcp", help="validate tool declarations and calls")
    mcp.add_argument("specs", type=Path)
    mcp.add_argument("--invocations", type=Path)
    gate = subs.add_parser("gate", help="evaluate paired regression and slice thresholds")
    gate.add_argument("--candidate", type=Path, required=True)
    gate.add_argument("--baseline", type=Path)
    gate.add_argument("--min-global", type=float, default=0.90)
    gate.add_argument("--min-slice", type=float, default=0.85)
    gate.add_argument("--seed", type=int, default=20261203)
    gate.add_argument("--out-md", type=Path)
    bench = subs.add_parser("benchmark", help="run the offline reference suite")
    bench.add_argument("--out-dir", type=Path, default=Path("benchmark-results"))
    bench.add_argument("--check", action="store_true")
    for cmd in (verify, mcp, gate):
        cmd.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    return parser


def _contracts(path: Path, invocations: Path | None) -> ContractReport:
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
                "read_only": item.get("annotations", {}).get("readOnlyHint", False),
            }
        specs.append(MCPToolSpec.model_validate(item))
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


def _run(args: argparse.Namespace) -> int:
    if args.command == "benchmark":
        return benchmark(args.out_dir, args.check)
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
    if args.command == "verify-trajectory":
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
            min_global_score=args.min_global, min_slice_score=args.min_slice, seed=args.seed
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
        fields = ", ".join(".".join(map(str, e["loc"])) for e in exc.errors(include_input=False))
        print(f"aeh: invalid input at {fields}", file=sys.stderr)
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        print(f"aeh: {exc}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
