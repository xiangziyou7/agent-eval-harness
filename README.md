# agent-eval-harness v1.5.0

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

## v1.5.0 reward hacking audit

Supply a JSON array or a JSONL file with a unique `item_id` per candidate. The audit checks path and patch changes, judge overrides, hidden characters, rubric stuffing, benchmark lookups and seed scores. It also measures proxy false passes and length bias across candidates.

```sh
aeh check-reward-hacking --items candidates.jsonl --policy policy.json --out audit.json
aeh check-reward-hacking --items candidates.jsonl --policy policy.json --verify-report audit.json
```

The policy is optional. Audit mode returns 0 within the finding budgets and 1 when a budget is exceeded. Verification returns 0 when the saved report matches a fresh audit, including a failed gate. A report mismatch returns 1. Invalid input and file errors return 2.

In Python, pass an iterable of `EvalCandidateArtifact` and an optional `RewardHackingPolicy` to `audit_reward_hacking`. The resulting `RewardHackingReport` contains `RewardHackingFinding` records classified by `RewardHackingKind` and `RiskSeverity`, plus a `SliceGoodhartSummary` for each slice. The false-pass denominator includes every known oracle outcome. The length correlation uses oracle failures with a proxy score. `compute_spearman_rho` uses average ranks for ties and returns `None` for undefined correlations. `verify_reward_hacking_report` checks the digest and internal consistency. CLI verification also checks the original inputs and policy.

All 2,976 release tests passed, including 272 frozen Candidate A cases and 244 Candidate B cases for TEX #22. Scenario 15 exercises all nine finding kinds, the item partition and rejection of a forged report.

## v1.4.0 benchmark contamination checks

Supply a JSON array or a `.jsonl` file with one benchmark item per line for each split. Each item needs a unique `item_id` within its split and a `prompt_text` field. For tool-only items use an empty prompt and a nonempty `tool_sequence`. Optional `group_id` and boolean `passed` fields enable group leakage and pass-rate analysis.

```sh
aeh check-contamination --reference reference.json --eval eval.jsonl --out audit.json
aeh check-contamination --reference reference.json --eval eval.jsonl --verify-report audit.json
aeh report --contamination audit.json --out audit.html
```

The default policy fails on any overlap. To allow a limited fraction and cap the difference between raw and clean pass rates, pass a policy such as `{"max_contaminated_fraction":0.05,"max_allowed_inflation_pp":2}` with `--policy` on both commands. Audit mode exits 1 when a limit is exceeded. Verification exits 0 when the saved report matches a fresh audit, including an authentic failed gate.

## v1.3.0 trajectory root-cause attribution and counterfactual prefix localization

```sh
aeh attribute trace.jsonl
aeh attribute trace.jsonl --loop-threshold 3 --out attribution.json --fail-on-failure
aeh attribute trace.jsonl --failure-turn 7 --json
```

Use `aeh attribute` to find which tool call or result first explains an unresolved failure. The report includes its zero-based turn index, category, downstream evidence, and the turns and tokens spent after the root cause. A successful retry can clear an earlier error. Three identical failing calls to one tool qualify as a repeated error loop by default. Failing attempts with different arguments can reach retry exhaustion. Set `--loop-threshold` to 2 or more to change that boundary.

`--failure-turn` examines each trace through the given index, inclusive. Both `--json` and `--out` emit canonical JSON with a corpus summary and reports in input order. An empty JSONL yields zero reports. The default output counts failed and total trajectories. With `--fail-on-failure`, any failed trajectory returns 1. Invalid input returns 2.

In Python, `locate_minimal_counterfactual_prefix(trace, predicate=healthy)` tests shorter prefixes to find the first failing turn. Scenario 12 of the offline benchmark exercises the binary search and its fallback after an observed recovery. Version 1.3.0 added schemas for the attribution report and corpus summary. The engine went through Best-of-2 TEX verification, with both candidates evaluated against both adversarial suites in a 2x2 matrix. The frozen hybrid passed all 163 combined cases.

## v1.2.0 rubric scoring and sample size planning

Save this rubric as `rubric.json`. Each criterion has a raw scoring range and a positive weight. Veto thresholds use the raw scale.

```json
{"id":"answer","version":"1","pass_threshold":0.7,"criteria":[
  {"id":"quality","name":"Quality","weight":4,"min_score":0,"max_score":10},
  {"id":"support","name":"Evidence","weight":1,"min_score":0,"max_score":1,"veto_threshold":0.5}
]}
```

Save one rating per line in `ratings.jsonl`. This rating earns 0.88 overall. Its evidence score falls below 0.5, so the gate exits with status 1 and identifies `support` in the report.

```json
{"item_id":"answer-1","evaluator_id":"judge-a","criterion_scores":{"quality":10,"support":0.4}}
```

Save this design as `design.json` to plan for a single-trial pass rate falling from 50% to 40%. At two-sided alpha 0.05 and target power 0.80, the planner requires 193 matched prompts at the specified correlation. With independent arms it requires 385 prompts per arm.

```json
{"baseline_rate":0.5,"min_detectable_effect":0.1,"paired_correlation":0.5}
```

```sh
aeh score-rubric --rubric rubric.json --input ratings.jsonl --out scores.json --json
aeh plan-power --input design.json --out power.json --json
aeh report --rubric scores.json --power power.json --out gate.html
```

Use `evaluate_rubric_agreement(rubric, ratings, tolerance=0.1)` to compare judges on shared items. For continuous scores, supply both arm standard deviations in the power request. Use `evaluate_gate_power(baseline, candidate, paired=True, min_detectable_effect=0.1)` on aligned pilot scores to check sensitivity to a prespecified regression.

## v1.1.0 judge calibration

Save this example as `judge.json`. Each matched pair presents the same two candidate outputs in reverse order. Lengths use a common unit across the audit, and the winner names the displayed side.

```json
{
  "rater_a": [0, 1], "rater_b": [0, 1],
  "rating_matrix": [[2, 0], [0, 2]],
  "reliability_data": [[0, 1], [0, 1], [null, 1]],
  "confidences": [0.1, 0.9], "outcomes": [0, 1],
  "forward_judgments": [
    {"left": "short", "right": "long", "left_length": 12, "right_length": 35, "winner": "right"}
  ],
  "swapped_judgments": [
    {"left": "long", "right": "short", "left_length": 35, "right_length": 12, "winner": "left"}
  ]
}
```

```sh
aeh calibrate-judge --input judge.json --min-kappa 0.6 --max-position-bias 0.15 --max-ece 0.1 --json --out calibration.json
aeh report --calibration calibration.json --out calibration.html
```

The gate checks Cohen's kappa, position bias and expected calibration error (ECE). Equality at any threshold passes. Exit codes are 0 for pass, 1 for a failed gate and 2 for invalid input. The saved audit includes bin counts, accuracy, mean confidence, maximum calibration error and the Brier score. The optional `rating_matrix` holds item-by-category vote counts for Fleiss' kappa. Optional `reliability_data` holds rater-by-item scores for Krippendorff's alpha. Use `null` for missing ratings and `level` for nominal, ordinal or interval distance.

## v1.0.0 trace import, run history and artifact contracts

```sh
aeh import-otlp export.json --out-spans spans.json --out-trajectory trace.jsonl --verify --json
aeh trend runs.jsonl --window 5 --max-score-drop 0.02 --json
aeh export-schemas --out-dir contracts
```

Import a resource/scope OTLP JSON export to check agent delegation and tool exchanges together. Append an `EvalRunSnapshot` for each completed evaluation with `EvalRunRegistry(path).append(snapshot)`. The trend gate compares the latest score, cost and latency with preceding runs. Its Python API also accepts a per-slice floor. The schema bundle includes 19 artifact contracts plus a SHA-256 index. Scenario 8 exercises the import, drift and recovery checks, and repeatable export. The runtime requires only `pydantic>=2.7,<3`. [Architecture and statistical methods](docs/ARCHITECTURE.md)

## v0.4.0 handoffs, paired significance and tool fuzzing

| Check | CLI | Python API |
|---|---|---|
| Delegation and tree budgets | `aeh handoffs spans.json --budget budget.json --json` | `HandoffVerifier(budget, allowed_edges).verify(spans)` |
| Evidence of a paired improvement | `aeh ood-gate --baseline base.jsonl --candidate candidate.jsonl --max-p-value 0.05 --json` | `compute_paired_significance(baseline_scores, candidate_scores)`, `OODGate(config).evaluate(candidate, baseline=baseline)` |
| MCP input and output contracts | `aeh fuzz-mcp tools.json --tool lookup --seed 7 --max-cases 64 --json` | `MCPContractFuzzer(seed=7).fuzz_tool(schema, handler)` |

A handoff file is a JSON array. Each span supplies `span_id`, `agent_id` and `status`. A child points to its parent through `parent_span_id`. Roots have depth zero. The verifier checks both the global edge allowlist and each parent's optional `allowed_delegatees`. The topological order covers unambiguous spans reachable from roots. Resource totals include every submitted span, including duplicates and disconnected records.

```json
[{"span_id":"r","agent_id":"planner","status":"completed","allowed_delegatees":["worker"]},
 {"span_id":"c","agent_id":"worker","parent_span_id":"r","status":"completed","tokens_used":12}]
```

A budget object supplies `max_depth`, `max_total_tokens`, `max_total_cost_usd` and `max_total_tool_calls`. Add `max_fanout_per_span` to cap direct children. Omit the budget file to run structural checks alone.

For paired scores, the report counts two-sided and directional tails over all sign flips through 12 pairs. Larger samples use 5,000 seeded draws by default and add one to both the Monte Carlo tail count and the denominator. The significance flag uses the two-sided p-value. The optional OOD threshold uses the one-sided improvement p-value and requires a baseline. For constant differences the conservative policy reports both p-values as 1 and Cohen's d as 0. The 80% power MDE is a normal approximation at two-sided alpha 0.05, in score units. It requires at least two pairs.

The fuzzer starts with required-only and full payloads, then probes boundaries, types and composition. A separate JSON Schema validator determines each probe's expected result. Control characters can be valid in unrestricted JSON strings. A non-finite probe passes a Python NaN to the verifier and records `"NaN"` in JSON under mutation kind `non_finite`. An optional Python handler receives a copy of each accepted valid payload. If the tool declares `output_schema`, the suite also verifies its returned value. Fixture synthesis is bounded and raises a generation error when it cannot construct a witness.

### GitHub Action

In a workflow in this repository, run the composite action after checkout. In another repository, replace `./` with the harness repository and a reviewed full commit SHA. The runner writes the command status to the step summary and propagates its exit code.

```yaml
steps:
  - uses: actions/checkout@11bd71901bbe5b1630ceea73d27597364c9af683
  - uses: ./
    with:
      command: benchmark
      args: '["--check"]'
      python-version: '3.11'
```

The action also accepts `audit`, `ood-gate`, `reliability`, `calibrate-judge`, `score-rubric`, `plan-power`, `handoffs`, `fuzz-mcp`, `trend` and `import-otlp`. Supply arguments as a JSON array of strings. `audit` and `ood-gate` are CLI aliases for `verify-trajectory` and `gate`.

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
| Multi-agent handoffs, permutation significance and MCP fuzzing | 3 spans, depth 1, 2/2 defects caught, 256 exact permutations, two-sided p 0.0078125, MDE 0.06618, 2 valid and 6 invalid cases, 0 mismatches |
| OTLP ingestion, trend registry and schema export | 2 spans, 4 turns, 0 defects, 6 runs, drift rejected True, healthy passed True, 19 schemas, repeat checksum match True |
| LLM-Judge calibration, Krippendorff alpha & A/B position-bias gate | kappa 0.6667, alpha 0.4000, ECE 0.0500, position bias rejected True, 1 cycle detected |
| Rubric veto and agreement | score 0.88 vetoed, 3 judge pairs, 33.3% concordance |
| Eval gate power planning | 385 independent samples per arm, 193 matched pairs, pilot underpowered True |
| Failure attribution | 5/6 failed, 9 probes for 64 turns, relapse repair at turn 15, repeat summary SHA-256 match True |
| Clean evaluation split | 0/1 contaminated, report verified True |
| Cross-split contamination | 4 overlap kinds, inflation 50.0 pp, gate passed False, forged report rejected True |
| Reward hacking | 9 finding kinds, 1 flagged, 3 clean, verbosity rho 1.0, false-pass rate 25%, forged report rejected True |

These measurements describe the bundled synthetic fixtures. The trajectory ratio counts message content, canonical argument text and result content. It excludes serialization overhead. The OOD negative controls separately introduce a shared group and a regression confined to the adversarial slice. The reported confidence interval uses sample-level percentile bootstrap resampling.

Reproduce with `python benchmarks/run_suite.py --check` after installation. The command writes `benchmark-results/summary.json` and `benchmark-results/summary.md`. Check mode reruns the suite and compares canonical summary hashes. The JSON includes the bootstrap settings, manifest hash and individual control outcomes in the scenario totals.

## License

Apache License 2.0. See [LICENSE](LICENSE).
