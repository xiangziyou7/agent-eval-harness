import hashlib
import json
import re
from html import escape
from html.parser import HTMLParser

import pytest

from agent_eval_harness import (
    EvalRecord,
    OODGateConfig,
    ReplayDriver,
    Trajectory,
    Turn,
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
    assert page.tags.count("polyline") == 2
    assert page.tags.count("details") > 10 and page.tags.count("circle") == 3
    text = "".join(page.content)
    for label in [
        "Offline benchmark / PASS",
        "Multi-trial reliability",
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
