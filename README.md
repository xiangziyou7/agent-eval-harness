# agent-eval-harness

[简体中文](README_zh.md)

Audit an agent transcript, replay a tool failure on demand, and decide whether a candidate regressed on a held-out slice. The library runs offline on Python 3.11+ with Pydantic v2. A model endpoint, provider SDK, or live MCP server is unnecessary.

## Architecture

```mermaid
flowchart LR
    Messages[Provider messages] --> Trace[Trajectory audit]
    Trace --> Compact[Whole-exchange compaction]
    Trace --> Diff[Paired trajectory diff]
    Diff --> HTML[Standalone HTML audit]
    OOD --> HTML
    Tools[Tool schemas and payloads] --> MCP[Contract checks]
    Workflow[Workflow] --> Recorder[Recording proxy]
    Recorder --> Tape[Replay tape]
    Tape --> Replay[Offline replay]
    Faults[Fault rules] --> Replay
    Guards[Budget and circuit breaker] --> Replay
    Verifier[State verifier] --> Repair[Monotonic repair gate]
    Pairs[Paired evaluation records] --> OOD[Leakage and slice gate]
```

Trajectories, tool contracts and evaluation records each have their own verifier. The benchmark exercises them through the same public Python APIs available to a workflow or CI job.

## Quickstart

From the repository root, install with `python -m pip install .`. In an offline environment, supply the build and runtime dependencies from a local wheelhouse. Run `aeh benchmark --check` for a self-contained demonstration.

```python
from pathlib import Path

from agent_eval_harness import from_openai_messages, verify_trajectory_integrity

messages = [
    {"role": "user", "content": "Read the index."},
    {"role": "assistant", "tool_calls": [
        {"id": "q", "type": "function",
         "function": {"name": "read_index", "arguments": "{}"}}
    ]},
    {"role": "tool", "tool_call_id": "q", "content": "ready"},
]
trace = from_openai_messages("index", messages)
assert verify_trajectory_integrity(trace).passed
Path("trace.jsonl").write_text(trace.model_dump_json() + "\n", encoding="utf-8")
```

## CLI and inputs

```sh
aeh verify-trajectory trace.jsonl --json
aeh compact trace.jsonl --out compact.jsonl --max-turns 8 --max-chars 8000
aeh verify-mcp tools.json --invocations calls.jsonl --json
aeh gate --candidate candidate.jsonl --baseline baseline.jsonl --out-md gate.md
aeh benchmark --out-dir benchmark-results --check
aeh diff base.jsonl trace.jsonl --json --fail-on-drift
aeh report --trajectory trace.jsonl --baseline base.jsonl --candidate trace.jsonl --out audit.html
aeh report --from-benchmark --out benchmark.html
```

- **Transcripts.** Use one transcript per JSONL line. In v0.3.0, the row’s `format` or the Python loader’s `format=` selects one of the seven formats below. Distinctive payloads are detected automatically. Set the format explicitly for ambiguous role-only histories. The audit reports zero-based turn indices. Size warnings use `--max-tool-output-chars`. Compaction preserves leading system turns and the latest complete span, which can exceed the requested budgets. The truncation marker also survives tiny output limits.
- **MCP.** Supply a JSON array of native tool declarations or an MCP list-tools object with a `tools` array. Each invocation line contains `tool_name`, `arguments`, and optional `response_text`. The verifier covers primitive types and unions, properties, required keys, additional properties, array items, enums, numeric bounds and typed defaults. Credential detection uses string patterns in keys, values and responses. A passing scan applies only to the covered patterns.
- **Gate.** Each JSONL row supplies `sample_id`, `group_id`, `slice_name`, numeric `score` and boolean `passed`. Optional `latency_ms` and `tokens` enter the manifest. Baseline and candidate must have unique matching sample/slice keys and stable group identities. Thresholds apply to mean scores. With a baseline, intervals resample paired per-sample score differences within each slice and globally. Without one, slice intervals describe the candidate mean. Use `splits_for_leakage_check` in Python to check group separation.
- **Exit codes.** A successful check returns `0`, a failed evaluation returns `1`, and invalid input or a file error returns `2`. Verification commands support `--json`.

| Format | Row payload |
|---|---|
| `native` | `trajectory_id` and `turns` |
| `openai`, `anthropic` | `messages` from Chat Completions or Anthropic Messages |
| `openai_responses` | `items` in execution order, or `input` and `output` item arrays |
| `inspect_ai` | EvalSample with `id` and `messages`, optionally wrapped in `sample` |
| `langgraph` | State with `messages` or `channel_values.messages`, optionally wrapped in `state` |
| `mcp_jsonrpc` | `frames` array containing JSON-RPC requests and responses |

Inspect scores and sample metadata, Responses reasoning summaries and LangGraph artifacts are available in `Trajectory.metadata`. MCP call IDs link concurrent responses to their requests. Missing partners remain visible to the integrity check.

`diff` matches unique trajectory IDs, aligns turns and tool calls in order, and reports the earliest changed decision. Argument digests use canonical JSON. Changed keys refer to the top level of the argument object. A comparison covers tool choices, arguments, error flags, final assistant text and turn counts. Turn indices refer to the candidate for additions and replacements and to the baseline for omissions. Drift returns exit code 1 only with `--fail-on-drift`.

`report` writes a standalone HTML file with expandable evidence, inline charts and a SHA-256 fingerprint. Supply one or more file inputs, or run the bundled benchmark. A successful export returns 0 even when the report includes failed checks. The benchmark deliberately includes defective fixtures.

## Replay and execution guards

```python
from agent_eval_harness import ReplayDriver

tools = {"read": lambda key: key.upper()}
tape = ReplayDriver.record("lookup", tools, lambda p: p.call("read", {"key": "index"}))
report = ReplayDriver.replay(tape, lambda p: p.call("read", {"key": "index"}))
assert report.passed and report.final_output == "INDEX"
```

A tape stores canonical arguments, their SHA-256 and recorded text outcomes in sequential call order. Use `to_jsonl()` and `ReplayTape.from_jsonl()` to persist it. Async workflows use `arecord`, `areplay` and `acall`. Fault ordinals count admitted calls per tool from one. An injected fault leaves its step available for retry, including malformed or truncated text. The workflow must validate that text. Recorded exceptions replay as `RecordedToolError`.

Pass an `ExecutionBudget` or a `BudgetTracker` to replay to limit attempts. Token and cost limits use caller-supplied usage in the tracker. Wall-time checks run at admission. A circuit breaker tracks the calls routed through that instance. `with breaker.probe()` accounts for success, exceptions and cancellation. For repairs, supply deterministic `RepairTool` functions and a verifier to `MonotonicRepairGate.run`. Tools receive isolated state copies. The report records retention failures, rank comparisons and the final committed state.

## Repeated trials and resource budgets in v0.3.0

Write one trial per JSONL line. Each row needs a task ID, a stable slice, a unique nonnegative trial index within the task and a boolean outcome.

```json
{"task_id":"lookup","slice_name":"clean","trial_index":0,"passed":true}
```

```sh
aeh reliability trials.jsonl --baseline base-trials.jsonl --k 1,3,5 --min-pass-hat-k 3=0.6 --max-flaky-rate 0.2 --max-pass-hat-drop 0.05 --json
aeh report --reliability trials.jsonl --out reliability.html
aeh gate --candidate candidate.jsonl --baseline baseline.jsonl --max-p95-latency-ratio 1.25 --max-mean-token-ratio 1.2 --max-mean-cost-ratio 1.1
```

For each task, `pass@k` estimates the probability of at least one success in k distinct trials. `pass^k` estimates the probability that all k succeed. Every task needs at least k trials on each side. Overall and slice scores weight tasks equally. Mixed outcomes mark a task as flaky. Each task includes its 95% Wilson interval. The drop budget compares overall consistency at each requested k. HTML export accepts trial JSONL with the default k values or saved reliability JSON with custom thresholds.

The Pareto panel compares mean quality and nearest-rank p95 latency. The JSON also includes p50 latency, mean tokens, mean USD cost and paired bootstrap 95% intervals for mean latency and token changes. A budget requires complete measurements on both sides. An explicitly reported zero counts as a measurement. Two zeros give ratio 1. An increase from zero exceeds any finite budget and has a null JSON ratio.

## Streaming and contract rules

```python
from agent_eval_harness import IntegrityViolation, RuleRegistry, stream_audit_jsonl

registry = RuleRegistry()

def require_turns(trace):
    if trace.turns:
        return []
    return [IntegrityViolation(code="EMPTY_TRACE", severity="error",
                               turn_index=0, message="Expected at least one turn")]

registry.register_trajectory_rule(require_turns)
summary = stream_audit_jsonl("trace.jsonl", registry=registry, max_sample_violations=5)
print(summary.total_trajectories, summary.violation_histogram)
```

`iter_trajectory_jsonl` accepts a path or an open text stream. The audit holds one trajectory at a time and keeps the first requested findings. After 256 distinct codes it counts new codes under `__other__`. Use `register_invocation_rule` to append a rule taking a tool spec and invocation to `verify_invocation`.

MCP verification resolves internal JSON Pointers and checks every schema branch for dangling or circular references. It validates `anyOf`, `oneOf`, `allOf`, string length and format (UUID, date-time, email, URI), item counts and unique items. Patterns use Pydantic's linear-time Rust regex engine and accept up to 1,024 pattern characters. Credential checks cover the complete argument tree and response text.

## Verified offline benchmark

| Scenario | Observed result |
|---|---|
| Trajectory | 6/6 defects (100%), 0 false positives, 6/6 compacted exchanges valid (100%), 1536/14142 payload chars retained (10.86%) |
| MCP | 10 schemas, 12 invocations, 13/13 traps caught (100%), 0 false positives |
| Replay and repair | 3 steps matched, 2/2 faults recovered, circuit CLOSED, loop blocked True, 1 rolled back, 1 committed |
| OOD | 60 pairs, 3 slices, 0.9000 to 0.9250, delta +0.0250 (95% CI +0.0222 to +0.0278), 2/2 controls rejected (100%) |
| Adapters, diff and HTML | 4 adapters, 3/3 drifts identified, reordered keys identical True, HTML escaped True, SVG True, repeat SHA-256 match True |
| Reliability, schema composition and streaming | k=1/3/5 pass@k 0.533/0.667/0.667, pass^k 0.533/0.367/0.333, 1 flaky task, drop rejected True, 4/4 schema traps caught, 0 false positives, 500 traces, 500 plugin calls, 0 findings, budget rejected True |

These measurements describe the bundled synthetic fixtures. The trajectory ratio counts message content, canonical argument text and result content. It excludes serialization overhead. The OOD negative controls separately introduce a shared group and a regression confined to the adversarial slice. The reported confidence interval uses sample-level percentile bootstrap resampling.

Reproduce with `python benchmarks/run_suite.py --check` after installation. The command writes `benchmark-results/summary.json` and `benchmark-results/summary.md`. Check mode reruns the suite and compares canonical summary hashes. The JSON includes the bootstrap settings, manifest hash and individual control outcomes in the scenario totals.

## License

Apache License 2.0. See [LICENSE](LICENSE).
