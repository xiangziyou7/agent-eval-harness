# Agent evaluation harness v1.1.0

The CLI, Python API and composite action use the same offline evaluators. Python 3.11+ and Pydantic 2.7+ (within major version 2) provide the runtime. The benchmark constructs its evidence locally.

## Inputs and module invariants

| Module | Input and invariant | Persisted evidence |
|---|---|---|
| `adapters`, `otlp`, `trajectory` | Normalize provider messages and resource/scope batches. Tool IDs link assistant declarations to immediate tool results. Compaction retains whole exchanges. | Native trajectory JSONL, trajectory audit, span array |
| `handoff` | Resolve parent IDs before computing depth, delegation policy and resource totals. Report duplicate IDs and disconnected nodes. | Handoff audit |
| `mcp_verifier`, `mcp_fuzzer` | Resolve local schema references. Generate seeded boundary cases and compare the invocation checker with a separate predicate over the supported schema subset. | MCP audit and fuzz suite |
| `replay`, `budget_guard` | Match recorded steps in order by tool and canonical arguments. Enforce resource and retry limits. Accept repairs against score and retention thresholds. | Replay tape and repair decisions |
| `diff`, `streaming` | Pair trajectories by ID or audit records incrementally with registered rules. | Divergence records and stream counts |
| `ood_gate`, `reliability` | Pair held-out observations by sample identity and group repeated trials by task. | Slice, significance and reliability reports |
| `registry` | Treat append order as run order and require a unique run ID. A sibling lock serializes writers. Each append validates existing rows before atomically replacing the ledger. | UTF-8 JSONL snapshots and trend report |
| `calibration` | Pair ratings by item and compare reversed presentations by candidate ID. | Judge agreement, reliability bins, bias and gate decisions |
| `schemas`, `html_report` | Export nine serialization schemas in Draft 2020-12. The index hashes the exact UTF-8 bytes including the final LF. HTML escapes evidence and embeds its SVGs. | Versioned schema bundle and standalone HTML |

An OTLP import retains nanosecond timestamps in span metadata and computes latency from their integer difference. Resource-level agent identity provides a fallback for spans. Prompts appear at span start and completions at span end. Sorted event times and span IDs provide reproducible ordering. A tool call and its recorded output form one exchange at the tool start, including when tools overlap. A missing output leaves an open call for the integrity audit. When a batch contains multiple trace IDs, the adapter emits each trace contiguously and prefixes span, parent and call IDs with the trace ID and a slash. Span metadata retains the source IDs. A single-trace batch keeps the original IDs.

## Exit-code contract

| Code | CLI behavior |
|---|---|
| 0 | A check passed or an import, compaction, report or schema export completed. A rendered report may contain failed checks. |
| 1 | A completed evaluation failed its gate. This includes verified OTLP defects, trend alerts, fuzz mismatches and a diff with `--fail-on-drift`. |
| 2 | Invalid arguments, unreadable files, malformed data or an output error prevented the command from completing. |

The action passes an argument vector to the same CLI process and propagates its exit status. Consumers can verify schema files against `index.json` before validating JSON artifacts.

## Statistical methodology

- **Agreement.** Cohen's kappa estimates chance agreement using the two empirical rater marginals. Linear and quadratic weights use rank gaps among observed categories in ascending numeric or lexical order. Fleiss' kappa uses pooled category frequencies and a fixed rater count. For Krippendorff's alpha, items with at least two observations contribute ordered coincidences with weight 1/(m-1) for m observed ratings. Expected disagreement draws two pooled ratings without replacement. Ordinal distance is squared distance between pooled category midranks. Interval distance is squared score difference. A constant shared class scores one. Missing all pairable evidence raises an input error.
- **Probability calibration.** Confidence estimates the probability of outcome 1. Equal-width bins include their lower bound and the final bin includes 1. ECE weights absolute bin gaps by sample count, MCE takes the largest occupied-bin gap, and Brier averages squared probability errors over individual observations. Empty bins carry null means. The reliability diagram plots occupied bins against the identity line.
- **Pairwise judgments.** Each comparison has two decisive votes in reverse presentation orders. The position bias rate counts comparisons whose winning candidate changes. The consistency rate counts the rest. Pearson correlation uses both presentations, signed left-minus-right length and a left-win indicator. Constant inputs give null correlation. Across repeated comparisons, a strict majority of all votes determines each pair's edge. The cycle rate counts directed three-cycles among complete, decisive unordered triples. An empty denominator yields null. The audit records numerator and denominator. Gate comparisons use unrounded metrics and inclusive thresholds.

- **OOD evaluation.** The percentile bootstrap resamples paired sample deltas with a local seed. Report the confidence level, resample count and sample grouping when interpreting a slice. The frozen reference manifest SHA-256 is `0773091894ff0d54257ae92af99b68eea6b6ab4a242ed4d8d07389601bdc6d14`.
- **Paired significance.** Sign-flip permutation tails are exact through 12 pairs. Larger samples use seeded Monte Carlo with a plus-one correction. A normal approximation gives the 80% power minimum detectable effect at two-sided alpha 0.05.
- **Reliability.** For a task with n trials and c successes, pass@k is 1 - C(n-c,k)/C(n,k). All-pass probability (pass^k) is C(c,k)/C(n,k). Report the macro average across eligible tasks.
- **Trends.** Keep comparable suites in the same ledger. The rolling mean covers up to `window` preceding runs. The slope is ordinary least squares of mean score on equally spaced run index across that history plus the latest run. A score below the mean minus its tolerance or a cost/latency above its mean times (1 + tolerance) raises an alert. A positive measurement after a zero cost/latency baseline exceeds that limit. Three strictly descending trailing scores within the window raise a drift warning. Any alert fails the gate. Slice floors apply to each reported latest slice even on the first run. Empty history gives a null baseline and zero slope. Trend alerts are operational thresholds with no associated p-value.
