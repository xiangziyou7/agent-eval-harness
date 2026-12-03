# agent-eval-harness

[简体中文](README_zh.md)

Audit an agent transcript, replay a tool failure on demand, and decide whether a candidate regressed on a held-out slice. The library runs offline on Python 3.11+ with Pydantic v2. A model endpoint, provider SDK, or live MCP server is unnecessary.

## Architecture

```mermaid
flowchart LR
    Messages[Provider messages] --> Trace[Trajectory audit]
    Trace --> Compact[Whole-exchange compaction]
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
```

- **Transcripts.** Each line is a native trajectory or an object with `trajectory_id` and `messages`. Set `format` to `openai`, `anthropic`, or `native` to select a parser explicitly. The audit reports zero-based turn indices. Size warnings use `--max-tool-output-chars`. Compaction preserves leading system turns and the latest complete span, which can exceed the requested budgets. The truncation marker also survives tiny output limits.
- **MCP.** Supply a JSON array of native tool declarations or an MCP list-tools object with a `tools` array. Each invocation line contains `tool_name`, `arguments`, and optional `response_text`. The verifier covers primitive types and unions, properties, required keys, additional properties, array items, enums, numeric bounds and typed defaults. Credential detection uses string patterns in keys, values and responses. A passing scan applies only to the covered patterns.
- **Gate.** Each JSONL row supplies `sample_id`, `group_id`, `slice_name`, numeric `score` and boolean `passed`. Optional `latency_ms` and `tokens` enter the manifest. Baseline and candidate must have unique matching sample/slice keys and stable group identities. Thresholds apply to mean scores. With a baseline, intervals resample paired per-sample score differences within each slice and globally. Without one, slice intervals describe the candidate mean. Use `splits_for_leakage_check` in Python to check group separation.
- **Exit codes.** A successful check returns `0`, a failed evaluation returns `1`, and invalid input or a file error returns `2`. Verification commands support `--json`.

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

## Verified offline benchmark

| Scenario | Observed result |
|---|---|
| Trajectory | 6/6 defects (100%), 0 false positives, 6/6 compacted exchanges valid (100%), 1536/14142 payload chars retained (10.86%) |
| MCP | 10 schemas, 12 invocations, 13/13 traps caught (100%), 0 false positives |
| Replay and repair | 3 steps matched, 2/2 faults recovered, circuit CLOSED, loop blocked True, 1 rolled back, 1 committed |
| OOD | 60 pairs, 3 slices, 0.9000 to 0.9250, delta +0.0250 (95% CI +0.0222 to +0.0278), 2/2 controls rejected (100%) |

These measurements describe the bundled synthetic fixtures. The trajectory ratio counts message content, canonical argument text and result content. It excludes serialization overhead. The OOD negative controls separately introduce a shared group and a regression confined to the adversarial slice. The reported confidence interval uses sample-level percentile bootstrap resampling.

Reproduce with `python benchmarks/run_suite.py --check` after installation. The command writes `benchmark-results/summary.json` and `benchmark-results/summary.md`. Check mode reruns the suite and compares canonical summary hashes. The JSON includes the bootstrap settings, manifest hash and individual control outcomes in the scenario totals.

## License

Apache License 2.0. See [LICENSE](LICENSE).
