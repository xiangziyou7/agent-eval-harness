import hashlib
import json
import re
from html import escape
from html.parser import HTMLParser

import pytest

from agent_eval_harness import (
    AgentSpan,
    EvalRecord,
    HandoffVerifier,
    MCPContractFuzzer,
    MCPToolSchema,
    OODGateConfig,
    ReplayDriver,
    Trajectory,
    Turn,
    compute_paired_significance,
    diff_trajectories,
    evaluate_ood_gate,
    render_html_report,
    verify_trajectory_integrity,
)
from agent_eval_harness.cli import main

INJECTION = "<script>alert(1)</script>\"'&"


class Page(HTMLParser):
    def __init__(self, html):
        super().__init__()
        self.tags = []
        self.content = []
        self.feed(html)
        self.close()

    def handle_starttag(self, tag, attrs):
        self.tags.append(tag)
        assert all(not name.startswith("on") for name, _ in attrs)
        assert all(name not in ("src", "href") for name, _ in attrs)

    def handle_data(self, data):
        self.content.append(data)


def test_escaping_across_text_details_and_svg():
    t = Trajectory(trajectory_id=INJECTION, turns=(Turn(role="assistant", content=INJECTION),))
    tape = ReplayDriver.record("t", {"read": lambda: INJECTION}, lambda p: p.call("read", {}))
    replay = ReplayDriver.replay(tape, lambda p: p.call("read", {}))
    record = EvalRecord(sample_id="s", group_id="g", slice_name=INJECTION, score=0.75, passed=True)
    gate = evaluate_ood_gate([record])
    html = render_html_report(
        trajectory_reports=[verify_trajectory_integrity(t)],
        replay_report=replay,
        diff_reports=[diff_trajectories(t, t)],
        ood_report=gate,
        title=INJECTION,
        metadata={INJECTION: {"text": INJECTION}},
    )
    page = Page(html)
    assert {"html", "svg", "circle", "line", "details", "summary"} <= set(page.tags)
    assert (
        "script" not in page.tags
        and "<script>" not in html
        and escape(INJECTION, quote=True) in html
    )
    assert INJECTION in "".join(page.content) and "95.0% CI" in html


def test_report_hash_is_canonical_and_sensitive_to_displayed_evidence():
    a = render_html_report(metadata={"x": {"a": 1, "b": 2}, "y": 0})
    b = render_html_report(metadata={"y": 0, "x": {"b": 2, "a": 1}})
    changed = render_html_report(metadata={"x": {"a": 2, "b": 2}, "y": 0})
    assert (
        a.encode() == b.encode()
        and hashlib.sha256(a.encode()).digest() == hashlib.sha256(b.encode()).digest()
    )
    pattern = r"Report SHA-256 <code>([a-f0-9]{64})"
    assert re.search(pattern, a)[1] != re.search(pattern, changed)[1]


@pytest.mark.parametrize("paired", [True, False])
def test_ood_chart_labels_use_actual_interval_and_estimand(paired):
    base = EvalRecord(sample_id="s", group_id="g", slice_name="clean", score=0.75, passed=True)
    report = evaluate_ood_gate(
        [base.model_copy(update={"score": 0.875})],
        baseline=[base] if paired else None,
        config=OODGateConfig(confidence=0.9),
    )
    html = render_html_report(ood_report=report)
    assert ("Paired score delta" if paired else "Candidate score") in html
    assert f"Mean {(0.125 if paired else 0.875):.4f} (90.0% CI" in html


def test_benchmark_report_cli(tmp_path):
    out = tmp_path / "audit.html"
    args = ["report", "--from-benchmark", "--out", str(out)]
    assert main(args) == 0
    html = out.read_bytes()
    assert main(args) == 0 and out.read_bytes() == html
    page = Page(html.decode())
    assert page.tags.count("polyline") == 3
    assert page.tags.count("details") > 10 and page.tags.count("circle") == 9
    assert "script" not in page.tags and b"://" not in html
    text = "".join(page.content)
    for label in [
        "Offline benchmark / PASS",
        "Multi-trial reliability",
        "Multi-run score trend",
        "OTLP and schema contracts",
        "Multi-agent handoff DAG",
        "Paired permutation significance and MDE",
        "80% power MDE",
        "MCP fuzzer coverage",
        "pass@k",
        "pass^k",
        "Pareto quality and latency",
        "MCP contract violations",
        "Replay events",
        "Repair decisions and rollbacks",
        "retention_floor",
        "OOD slice results",
        "Divergences",
        "Original",
        "Retained",
        "html_sha256",
    ]:
        assert label in text


def test_report_cli_combines_evidence_and_renders_failed_checks(tmp_path):
    trace, tools, calls, out = [tmp_path / name for name in ("trace", "tools", "calls", "audit")]
    trace.write_text(json.dumps({"messages": [{"role": "tool", "tool_call_id": "stray"}]}))
    tools.write_text('{"tools":[]}')
    calls.write_text('{"tool_name":"unknown","arguments":{}}')
    assert (
        main(
            [
                "report",
                "--trajectory",
                str(trace),
                "--baseline",
                str(trace),
                "--candidate",
                str(trace),
                "--mcp-tools",
                str(tools),
                "--invocations",
                str(calls),
                "--out",
                str(out),
            ]
        )
        == 0
    )
    html = out.read_text(encoding="utf-8")
    assert "ORPHAN_TOOL_RESULT" in html and "UNKNOWN_TOOL" in html and "Divergences" in html


def test_trend_cards_bind_scores_and_escape_contract_labels():
    scores = [0.8, 0.795, 0.79]
    counts = {"Spans": 2, INJECTION: 8}
    page = render_html_report(trend_scores=scores, contract_counts=counts)
    assert page == render_html_report(
        trend_scores=scores, contract_counts=dict(reversed(counts.items()))
    )
    assert "script" not in Page(page).tags and escape(INJECTION, quote=True) in page
    assert "Run 3: 0.79" in page
    pattern = r"Report SHA-256 <code>([0-9a-f]{64})"
    fingerprint = re.search(pattern, page)[1]
    for history, totals in [(scores[::-1], counts), (scores, counts | {"Spans": 3})]:
        changed = render_html_report(trend_scores=history, contract_counts=totals)
        assert re.search(pattern, changed)[1] != fingerprint


@pytest.mark.parametrize(
    "args",
    [
        [],
        ["--baseline", "b"],
        ["--candidate", "c"],
        ["--invocations", "i"],
        ["--trajectory", "absent"],
    ],
)
def test_bad_cli_input_preserves_output(tmp_path, args):
    out = tmp_path / "report"
    out.write_bytes(b"original")
    assert main(["report", "--out", str(out), *args]) == 2 and out.read_bytes() == b"original"


def test_reliability_cli_report_roundtrip(tmp_path, capsys):
    rows = tmp_path / "trials.jsonl"
    rows.write_text(
        "\n".join(
            json.dumps(
                {"task_id": "task", "slice_name": INJECTION, "trial_index": i, "passed": i < 3}
            )
            for i in range(5)
        ),
        encoding="utf-8",
    )
    assert main(["reliability", str(rows), "--min-pass-hat-k", "5=1", "--json"]) == 1
    summary = tmp_path / "report.json"
    summary.write_text(capsys.readouterr().out, encoding="utf-8")
    for source in (rows, summary):
        dest = tmp_path / "page.html"
        assert main(["report", "--reliability", str(source), "--out", str(dest)]) == 0
        html = dest.read_text(encoding="utf-8")
        page = Page(html)
        assert page.tags.count("polyline") == 2
        assert "script" not in page.tags and escape(json.dumps(INJECTION), quote=True) in html
        assert ("FAIL / Trial reliability" in html) == (source == summary)
    assert main(["report", "--reliability", str(rows), "--from-benchmark", "--out", str(dest)]) == 2


def test_scenario_seven_panels_escape_inputs_and_bind_all_evidence():
    audit = HandoffVerifier().verify([AgentSpan(span_id=INJECTION, agent_id="a", status="running")])
    fuzzer = MCPContractFuzzer()
    schema = MCPToolSchema(name=INJECTION, input_schema={"properties": {"n": {"type": "integer"}}})
    sig = compute_paired_significance([1.0], [1.0])
    kwargs = {"handoff_report": audit, "fuzz_result": fuzzer.fuzz_tool(schema), "significance": sig}
    html = render_html_report(**kwargs)
    page = Page(html)
    assert "script" not in page.tags and "<script>" not in html
    assert "80% power MDE unavailable for a single pair" in "".join(page.content)
    assert html == render_html_report(**kwargs)
    pattern = r"Report SHA-256 <code>([0-9a-f]{64})"
    digest = re.search(pattern, html)[1]
    for field, alternate in (
        ("handoff_report", HandoffVerifier().verify([])),
        ("fuzz_result", fuzzer.fuzz_tool(schema, max_cases=1)),
        ("significance", compute_paired_significance([0.0, 0.0], [0.25, 0.5])),
    ):
        assert re.search(pattern, render_html_report(**(kwargs | {field: alternate})))[1] != digest
