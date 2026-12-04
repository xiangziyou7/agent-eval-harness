"""Standalone, script-free audit views over the same evidence returned by the Python API."""

import json
from collections.abc import Mapping, Sequence
from html import escape
from typing import Any

from ._core import canonical, sha256
from .budget_guard import RepairGateReport
from .calibration import CalibrationAuditReport
from .contamination import ContaminationReport
from .diff import TrajectoryDiffReport
from .handoff import HandoffAuditReport
from .mcp_fuzzer import FuzzSuiteResult
from .mcp_verifier import ContractReport
from .ood_gate import OODGateReport, PairedSignificanceReport
from .power import PowerPlanReport
from .reliability import ReliabilityReport
from .replay import ReplayReport
from .rubric import RubricEvaluationReport
from .trajectory import TrajectoryAuditReport

_STYLE = """
*{box-sizing:border-box}body{margin:0;background:#f5f6f2;color:#172d30;
font:1rem/1.5 Inter,system-ui,sans-serif}main{max-width:68rem;margin:auto;padding:2rem 4%}
h1,h2{line-height:1.2}h1{font-size:clamp(1.9rem,5vw,3.1rem);margin-bottom:1rem}
h2{font-size:1.3rem;margin-top:2rem}header{border-top:5px solid #146159}
section,header,details{padding:1rem;background:white;border-radius:.3rem;margin:.5rem 0}
section h2{margin:.3rem 0 1rem}.kpis,.row{display:flex;flex-wrap:wrap;align-items:center;gap:.7rem}
.kpis span,.badge{border-radius:.25rem;padding:.2rem .6rem;background:#e7efec}
.badge.pass{color:#085942;background:#def4e8}.badge.fail{color:#922c22;background:#ffe7df}
code,pre,h1,summary,.row span{overflow-wrap:anywhere}code{font-size:.85rem}
pre{background:#f4f6f5;padding:.8rem;white-space:pre-wrap}summary{cursor:pointer}
.row{margin:.65rem 0}.row span:first-child{flex:1 1 11rem}
.row svg{flex:2 1 10rem;width:100%;max-width:23rem;height:1rem}
section>svg{display:block;width:100%;max-width:38rem;height:auto;font:12px system-ui}small{color:#455b5e}svg line{stroke:#146159;stroke-width:3}svg circle,svg rect{fill:#146159}
"""


def _panel(label: str, data: Any) -> str:
    content = json.dumps(data, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False)
    return f"<details><summary>{escape(label, quote=True)}</summary><pre>{escape(content, quote=True)}</pre></details>"


def _badge(passed: bool) -> str:
    return '<b class="badge pass">PASS</b>' if passed else '<b class="badge fail">FAIL</b>'


def _bars(title: str, counts: Mapping[str, int]) -> str:
    maximum = max(1, *counts.values())
    rows = []
    for label, count in counts.items():
        rows.append(
            f'<div class="row"><span>{escape(label, quote=True)}</span>'
            f'<svg aria-hidden="true" viewBox="0 0 300 16" preserveAspectRatio="none">'
            f'<rect width="{300 * count / maximum:.3f}" height="12" y="2"/></svg>'
            f"<strong>{count}</strong></div>"
        )
    return f"<section><h2>{escape(title, quote=True)}</h2>{''.join(rows)}</section>"


def _intervals(report: OODGateReport) -> str:
    slices = report.slice_results
    if not slices:
        return ""
    lo = min(min(s.ci.lower, s.ci.mean) for s in slices)
    hi = max(max(s.ci.upper, s.ci.mean) for s in slices)

    def x(value: float) -> float:
        return 150 if hi == lo else 5 + 290 * (value - lo) / (hi - lo)

    label = "Paired score delta" if report.global_baseline is not None else "Candidate score"
    rows = []
    for s in slices:
        ci = s.ci
        rows.append(
            f'<div class="row"><span>{escape(s.slice_name, quote=True)}</span>'
            f'<svg aria-hidden="true" viewBox="0 0 300 16" preserveAspectRatio="none">'
            f'<line x1="{x(ci.lower):.3f}" x2="{x(ci.upper):.3f}" y1="8" y2="8"/>'
            f'<circle cx="{x(ci.mean):.3f}" cy="8" r="4"/></svg>'
            f"<small>Mean {ci.mean:.4f} ({ci.confidence:.1%} CI "
            f"{ci.lower:.4f} to {ci.upper:.4f})</small></div>"
        )
    return f"<section><h2>{label} by OOD slice</h2>{''.join(rows)}</section>"


def _reliability_curve(report: ReliabilityReport) -> str:
    ks = sorted(report.ks)

    def x(k: int) -> float:
        return 235 if ks[0] == ks[-1] else 46 + 378 * (k - ks[0]) / (ks[-1] - ks[0])

    svg = ['<svg role="img" aria-label="Reliability by trial count" viewBox="0 0 460 208">']
    for pct in (0, 25, 50, 75, 100):
        y = 151 - pct * 1.25
        svg.append(
            f'<path d="M46 {y} H424" stroke="#c9d3d1"/>'
            f'<text x="40" y="{y + 4}" text-anchor="end">{pct}%</text>'
        )
    svg.append('<path d="M46 26 V151 H424" stroke="#324b4e" fill="none"/>')
    ticks = ks if len(ks) <= 8 else [ks[0], ks[-1]]
    for k in ticks:
        svg.append(f'<text x="{x(k):.2f}" y="169" text-anchor="middle">{k}</text>')
    svg.append('<text x="235" y="194" text-anchor="middle">Trials sampled (k)</text>')
    for label, rates, color, dash in (
        ("pass@k", report.overall_pass_at_k, "#146159", ""),
        ("pass^k", report.overall_pass_hat_k, "#984b21", ' stroke-dasharray="6 3"'),
    ):
        points = " ".join(f"{x(k):.2f},{151 - 125 * rates[k]:.2f}" for k in ks)
        svg.append(
            f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="2.5"{dash}/>'
        )
        for k in ks:
            svg.append(
                f'<rect x="{x(k) - 2:.2f}" y="{149 - 125 * rates[k]:.2f}" width="4" height="4" '
                f'style="fill:{color}"><title>{label}, k={k}, {rates[k]:.2%}</title></rect>'
            )
    return (
        "<section><h2>Multi-trial reliability</h2>"
        '<p><b style="color:#146159">pass@k</b> (solid, any pass) &nbsp; '
        '<b style="color:#984b21">pass^k</b> (dashed, all pass)</p>'
        + "".join(svg)
        + "</svg></section>"
    )


def _pareto_panel(report: OODGateReport) -> str:
    pareto = report.pareto
    assert pareto is not None
    rows = []
    for label, candidate, baseline in (
        ("Mean quality score", report.global_candidate, report.global_baseline),
        (
            "p95 latency (ms)",
            pareto.candidate.p95_latency_ms,
            pareto.baseline.p95_latency_ms if pareto.baseline else None,
        ),
    ):
        values = [
            (key, value)
            for key, value in (("Baseline", baseline), ("Candidate", candidate))
            if value is not None
        ]
        if not values:
            rows.append(f"<h3>{label}</h3><p>Measurement unavailable</p>")
            continue
        lo = min(0.0, *(v for _, v in values))
        hi = max(0.0, *(v for _, v in values))
        scale = 296 / (hi - lo) if hi != lo else 0
        rows.append(f"<h3>{label}</h3>")
        for key, value in values:
            start = 2 + (min(0.0, value) - lo) * scale
            rows.append(
                f'<div class="row"><span>{key}</span><svg aria-hidden="true" viewBox="0 0 300 16">'
                f'<rect x="{start:.2f}" y="2" width="{abs(value) * scale:.2f}" height="12"/></svg>'
                f"<strong>{value:.4g}</strong></div>"
            )
    return (
        "<section><h2>Pareto quality and latency</h2><p>"
        + escape(pareto.classification.replace("_", " "))
        + "</p>"
        + "".join(rows)
        + "</section>"
    )


def _significance_panel(report: PairedSignificanceReport) -> str:
    delta = report.observed_mean_delta
    mde = report.mde_80_power
    scale = max(abs(delta), mde or 0.0)
    rows = []
    for label, value in (("Absolute mean change", abs(delta)), ("80% power MDE", mde)):
        if value is None:
            rows.append(f"<p>{label} unavailable for a single pair</p>")
        else:
            width = value / scale * 300 if scale else 0
            rows.append(
                f'<div class="row"><span>{label}</span><svg aria-hidden="true" viewBox="0 0 300 16">'
                f'<rect width="{width:.3f}" height="12" y="2"/></svg><strong>{value:.5g}</strong></div>'
            )
    return (
        "<section><h2>Paired permutation significance and MDE</h2>"
        f"<p>{report.n_pairs} pairs, {report.n_permutations} permutations ({report.exact_or_mc}). "
        f"Mean change {delta:+.5g}, two-sided p {report.two_sided_p_value:.5g}, "
        f"improvement p {report.one_sided_improvement_p_value:.5g}.</p>"
        + "".join(rows)
        + "</section>"
    )


def _calibration_diagram(report: CalibrationAuditReport) -> str:
    metrics = report.calibration
    points = []
    for b in metrics.bins:
        if b.count and b.mean_confidence is not None and b.accuracy is not None:
            points.append(
                f'<rect x="{56 + 300 * b.mean_confidence:.3f}" y="{186 - 160 * b.accuracy:.3f}" width="8" height="8">'
                f"<title>{b.count} observations, mean confidence {b.mean_confidence:.4f}, "
                f"accuracy {b.accuracy:.4f}</title></rect>"
            )
    return (
        "<section><h2>Calibration reliability diagram</h2>"
        '<svg viewBox="0 0 390 235" role="img" aria-label="Observed accuracy by mean confidence">'
        '<path d="M60 30V190H360" fill="none" stroke="currentColor"/>'
        '<path d="M60 190L360 30" stroke="#737373" stroke-dasharray="4 4"/>'
        '<text x="45" y="195">0</text><text x="45" y="35">1</text>'
        '<text x="57" y="207">0</text><text x="357" y="207">1</text>'
        '<text x="210" y="226" text-anchor="middle">Mean confidence</text>'
        '<text transform="translate(24 110) rotate(-90)" text-anchor="middle">Observed accuracy</text>'
        + "".join(points)
        + "</svg>"
        + f"<p>ECE {metrics.ece:.4f} / MCE {metrics.mce:.4f} / Brier {metrics.brier_score:.4f}</p></section>"
    )


def _trend_chart(scores: Sequence[float]) -> str:
    low, high = min(scores), max(scores)
    points = []
    markers = []
    for index, score in enumerate(scores):
        x = 20 + 360 * index / max(1, len(scores) - 1)
        y = 50 if high == low else 80 - 60 * (score - low) / (high - low)
        points.append(f"{x:.2f},{y:.2f}")
        markers.append(
            f'<circle cx="{x:.2f}" cy="{y:.2f}" r="3"><title>Run {index + 1}: '
            f"{score:.4g}</title></circle>"
        )
    return (
        "<section><h2>Multi-run score trend</h2>"
        f"<p>{len(scores)} runs, score range {low:.4g} to {high:.4g}, latest {scores[-1]:.4g}</p>"
        '<svg role="img" aria-label="Mean score by run in append order" viewBox="0 0 400 100">'
        f'<polyline points="{" ".join(points)}" fill="none" stroke="#146159" stroke-width="2"/>'
        + "".join(markers)
        + "</svg></section>"
    )


def render_html_report(
    *,
    trajectory_reports: Sequence[TrajectoryAuditReport] = (),
    mcp_report: ContractReport | None = None,
    replay_report: ReplayReport | None = None,
    repair_report: RepairGateReport[Any] | None = None,
    ood_report: OODGateReport | None = None,
    reliability_report: ReliabilityReport | None = None,
    calibration_report: CalibrationAuditReport | None = None,
    contamination_report: ContaminationReport | None = None,
    rubric_report: RubricEvaluationReport | None = None,
    power_report: PowerPlanReport | None = None,
    handoff_report: HandoffAuditReport | None = None,
    significance: PairedSignificanceReport | None = None,
    fuzz_result: FuzzSuiteResult | None = None,
    diff_reports: Sequence[TrajectoryDiffReport] = (),
    title: str = "Agent evaluation audit",
    metadata: Mapping[str, Any] | None = None,
    compaction_chars: tuple[int, int] | None = None,
    trend_scores: Sequence[float] = (),
    contract_counts: Mapping[str, int] | None = None,
) -> str:
    """Fingerprint the title and displayed evidence, including optional before/after char totals."""
    checks: list[tuple[str, bool, Any]] = []
    if contamination_report is not None:
        checks.append(
            ("Split contamination", contamination_report.passed, contamination_report.model_dump())
        )
    if rubric_report is not None:
        checks.append(("Rubric ratings", rubric_report.passed, rubric_report.model_dump()))
    if calibration_report is not None:
        checks.append(
            ("Judge calibration", calibration_report.passed, calibration_report.model_dump())
        )
    for t in trajectory_reports:
        checks.append((f"Trajectory violations / {t.trajectory_id}", t.passed, t.model_dump()))
    if mcp_report is not None:
        checks.append(("MCP contract violations", mcp_report.passed, mcp_report.model_dump()))
    if replay_report is not None:
        checks.append(("Replay events", replay_report.passed, replay_report.model_dump()))
    if repair_report is not None:
        checks.append(
            (
                "Repair decisions and rollbacks",
                repair_report.final_score.clean(),
                {
                    "initial_score": repair_report.initial_score.model_dump(),
                    "final_score": repair_report.final_score.model_dump(),
                    "committed_steps": repair_report.committed_steps,
                    "rolled_back_steps": repair_report.rolled_back_steps,
                    "trace": [d.model_dump() for d in repair_report.trace],
                },
            )
        )
    if ood_report is not None:
        checks.append(("OOD slice results", ood_report.passed, ood_report.model_dump()))
        if significance is None:
            significance = ood_report.significance
    if handoff_report is not None:
        checks.append(("Handoff audit", handoff_report.passed, handoff_report.model_dump()))
    if fuzz_result is not None:
        checks.append(("MCP fuzz cases", fuzz_result.passed, fuzz_result.model_dump(mode="json")))
    if reliability_report is not None:
        checks.append(
            ("Trial reliability", reliability_report.passed, reliability_report.model_dump())
        )
    for d in diff_reports:
        checks.append(
            (f"Divergences / {d.baseline_id} vs {d.candidate_id}", d.identical, d.model_dump())
        )
    info = dict(metadata or {})
    fingerprint = sha256(
        canonical(
            {
                "title": title,
                "checks": checks,
                "metadata": info,
                "compaction_chars": compaction_chars,
                **({"power_plan": power_report.model_dump()} if power_report else {}),
                **({"significance": significance.model_dump()} if significance else {}),
                **({"trend_scores": list(trend_scores)} if trend_scores else {}),
                **({"contract_counts": dict(contract_counts)} if contract_counts else {}),
            }
        )
    )
    passed = sum(ok for _, ok, _ in checks)
    safe_title = escape(title, quote=True)
    sections = [
        (
            '<!doctype html>\n<html lang="en"><head><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width, initial-scale=1">'
            f"<title>{safe_title}</title><style>{_STYLE}</style></head><body><main>"
            f'<header><h1>{safe_title}</h1><div class="kpis">'
            f"<span>{_badge(True)} {passed}</span><span>{_badge(False)} {len(checks) - passed}</span>"
            f"<span>{len(trajectory_reports)} trajectories</span><span>{len(diff_reports)} pairs</span>"
            f"</div><p>Report SHA-256 <code>{fingerprint}</code></p></header>"
        )
    ]
    if rubric_report is not None:
        results = rubric_report.results
        sections.append(
            _bars(
                "Rubric decisions",
                {
                    "Passed": sum(r.passed for r in results),
                    "Failed": sum(not r.passed for r in results),
                    "Ratings with a veto": sum(bool(r.veto_failures) for r in results),
                },
            )
        )
    if contamination_report is not None:
        inflation = contamination_report.contamination_inflation_pp
        change = "unavailable" if inflation is None else f"{inflation:+.2f} pp"
        sections.append(
            "<section><h2>Evaluation split contamination</h2>"
            f"<p>{_badge(contamination_report.passed)} "
            f"{len(contamination_report.contaminated_eval_ids)} of {contamination_report.eval_count} "
            f"evaluation items flagged. Pass-rate inflation: {change}.</p></section>"
        )
    if power_report is not None:
        rows = []
        for label, rate in (
            ("Target power", power_report.request.target_power),
            ("Achieved power", power_report.achieved_power),
        ):
            rows.append(
                f'<div class="row"><span>{label}</span><svg aria-hidden="true" '
                f'viewBox="0 0 100 12" preserveAspectRatio="none">'
                f'<rect width="{rate * 100:.5f}" height="12"/></svg>'
                f"<strong>{rate:.2%}</strong></div>"
            )
        sections.append(
            "<section><h2>Sample size and power</h2><p>"
            + escape(power_report.recommendation)
            + "</p>"
            + "".join(rows)
            + "</section>"
        )
        sections.append(
            _panel("Power planning assumptions and warnings", power_report.model_dump())
        )
    if trajectory_reports or diff_reports:
        sections.append(
            _bars(
                "Trajectory findings",
                {
                    "Integrity violations": sum(len(t.violations) for t in trajectory_reports),
                    "Divergences": sum(len(d.divergences) for d in diff_reports),
                },
            )
        )
    if compaction_chars is not None:
        sections.append(
            _bars(
                "Compaction (payload characters)",
                dict(zip(("Original", "Retained"), compaction_chars, strict=True)),
            )
        )
    if ood_report is not None:
        sections.append(_intervals(ood_report))
        if ood_report.pareto is not None:
            sections.append(_pareto_panel(ood_report))
    if reliability_report is not None:
        sections.append(_reliability_curve(reliability_report))
    if calibration_report is not None:
        sections.append(_calibration_diagram(calibration_report))
    if handoff_report:
        sections.append(
            _bars(
                "Multi-agent handoff DAG",
                {
                    "Spans": handoff_report.total_spans,
                    "Roots": len(handoff_report.root_span_ids),
                    "Maximum depth": handoff_report.max_observed_depth,
                    "Defects": len(handoff_report.defects),
                },
            )
        )
    if significance:
        sections.append(_significance_panel(significance))
    if fuzz_result:
        sections.append(
            _bars(
                "MCP fuzzer coverage",
                {
                    "Valid cases": fuzz_result.valid_cases_generated,
                    "Invalid cases": fuzz_result.invalid_cases_generated,
                    "Contract mismatches": fuzz_result.contract_mismatches,
                    "Handler crashes": fuzz_result.handler_crashes,
                },
            )
        )
    if trend_scores:
        sections.append(_trend_chart(trend_scores))
    if contract_counts:
        sections.append(_bars("OTLP and schema contracts", dict(sorted(contract_counts.items()))))
    if checks:
        sections.append("<h2>Inspection</h2>")
        for label, ok, data in checks:
            sections.append(_panel(f"{'PASS' if ok else 'FAIL'} / {label}", data))
    if info:
        sections.append(_panel("Report metadata", info))
    return "\n".join([*sections, "</main></body></html>\n"])
