# Agent evaluation harness v1.5.0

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
| `rubric` | Normalize each criterion on its declared scale, apply weights, then check vetoes. Match judges by item and evaluator ID. | Per-rating decisions, pair counts and judge agreement |
| `power` | Plan equal-sized arms under a declared effect and covariance. Use pilot scores to estimate achievable power at existing arm sizes. | Sample size, achieved power, detectable effect and assumptions |
| `attribution` | Link normalized calls, results and retries by occurrence. Resolve recovered attempts before scoring the remaining evidence. | Attribution report and corpus summary |
| `contamination` | Compare each evaluation item with the reference split. Each evaluation ID belongs to exactly one of the clean and contaminated sets. | Matched IDs, overlap evidence, pass rates, gate result and policy/report digests |
| `reward_hacking` | Audit candidate artifacts and compare proxy scores to oracle outcomes by slice. Item findings determine the clean and flagged partitions. | Finding kinds, slice rates, Spearman correlation and a verifiable report |
| `schemas`, `html_report` | Export 19 Draft 2020-12 schemas. The index hashes the exact UTF-8 bytes including the final LF. HTML escapes evidence and embeds its SVGs. | Versioned schema bundle and standalone HTML |

The eight v1.0.0 artifacts and the v1.1.0 calibration artifact carry schema version `1.0.0`. Power planning and rubric evaluation use `1.2.0`. The two attribution schemas use `1.3.0`. Benchmark items, contamination policies and contamination reports use `1.4.0`. Candidate artifacts, reward hacking policies and reward hacking reports use `1.5.0`. The bundle index uses format `1.0.0`.

An OTLP import retains nanosecond timestamps in span metadata and computes latency from their integer difference. Resource-level agent identity provides a fallback for spans. Prompts appear at span start and completions at span end. Sorted event times and span IDs provide reproducible ordering. A tool call and its recorded output form one exchange at the tool start, including when tools overlap. A missing output leaves an open call for the integrity audit. When a batch contains multiple trace IDs, the adapter emits each trace contiguously and prefixes span, parent and call IDs with the trace ID and a slash. Span metadata retains the source IDs. A single-trace batch keeps the original IDs.

## Failure attribution and prefix localization

`aeh attribute trajectories.jsonl --out batch.json` normalizes each input row and writes a batch containing `reports` and `summary`. Each report records the earliest unresolved origin, weighted turn-level evidence, causal edges and a repair index. The prefix before that index is preserved. Wasted turns and tokens count only the suffix after the repair turn. The corpus summary counts root causes and averages prefix and waste metrics across failed trajectories. Each model's SHA-256 covers its canonical JSON with the digest field omitted.

`--failure-turn` supplies an inclusive zero-based cutoff for every trace. With a custom healthy-prefix predicate, `locate_minimal_counterfactual_prefix` first checks the full trajectory. For a failing trace it bisects prefix lengths, then audits additional samples. On long traces, `monotonic_verified` describes the observed samples. A conflicting sample triggers a scan from the beginning to locate the earliest failure.

Best-of-2 TEX verification crossed two candidate implementations with two adversarial suites. Each suite exercised both candidates, and the frozen hybrid passed the combined 163 cases. Scenario 12 exercises those behaviors at the release boundary with malformed arguments, guard denials, recovery on a different tool from the fatal error, identical and varying retries, both prefix search paths and a repeatable summary digest.

## Cross-split contamination

The audit compares item IDs, group IDs, normalized prompt digests, token n-grams, contiguous token spans and ordered tool n-grams. Prompt normalization applies Unicode NFKC, removes format characters, folds case and collapses whitespace. A suffix automaton indexes each reference's tokens for longest-span lookup. Containment divides the number of shared distinct n-grams by the number of distinct evaluation n-grams. This detects a short excerpt embedded in a longer reference. When both items have normalized prompt text, tool names use the same normalization. If either is a standalone tool trace, its pair is compared using case-sensitive tool identifiers. Each tool name occupies one position in the sequence.

Pass rates use only known outcomes. Inflation in percentage points is the difference between the raw and clean pass rates multiplied by 100. If either rate is unavailable, inflation is null and only the fraction limit applies. Equality passes both limits. Report verification validates the supplied evidence and compares its complete canonical JSON with the audit recomputed from the two splits and policy. In verification mode a match exits 0 and a report mismatch exits 1.

Scenarios 13 and 14 exercise an independent split and a Unicode-obfuscated excerpt with tool and group leakage. In the latter, removing the leaked success drops the pass rate from 50% to 0%, triggering the inflation gate. The benchmark also changes the saved verdict, recomputes its digest and checks that verification rejects it.

## Exit-code contract

| Code | CLI behavior |
|---|---|
| 0 | A check passed or an import, compaction, report or schema export completed. A rendered report may contain failed checks. |
| 1 | A completed evaluation failed its gate. This includes verified OTLP defects, trend alerts, fuzz mismatches, a diff with `--fail-on-drift`, and attributed failures with `--fail-on-failure`. |
| 2 | Invalid arguments, unreadable files, malformed data or an output error prevented the command from completing. |

The action passes an argument vector to the same CLI process and propagates its exit status. Consumers can verify schema files against `index.json` before validating JSON artifacts.

## Statistical methodology

### Rubric scoring

Each valid rating receives the sum of `weight * (score - min) / (max - min)` divided by total weight. Decimal inputs are converted to rational values for threshold comparisons before the score is serialized as a float. Equality passes both weighted and veto thresholds. A missing, extra or out-of-range criterion produces a failed rating with score zero and named diagnostics. Nonfinite inputs and duplicate item/evaluator identities are invalid. A veto always fails the rating. With `require_all_vetoes=False`, the report records the first veto in criterion-ID order.

Agreement pools every unordered pair of evaluators on each shared item. For each criterion the denominator is the number of pairs, and absolute differences and tolerance use the original score units. An item with three judges contributes three pairs. Singletons contribute none. The pass/fail concordance includes veto decisions. Invalid ratings or a lack of shared items produce an error.

### Power planning

The planner uses an equal-arm normal approximation with variance evaluated at the design alternative. For binary scores the alternative single-trial rate is the baseline minus the requested absolute drop. For pass@k, independent trials within a prompt give endpoint probability `1 - (1-p)^k`. Sample counts refer to independent prompts per arm. The paired correlation applies to prompt-level endpoints and must be feasible for their marginal rates. For continuous outcomes supply `baseline_sd` and `candidate_sd` in score units.

For arm standard deviations a and b, the difference has standard error `sqrt((a*a + b*b - 2*rho*a*b) / n)`. With standardized effect d and critical value z, power is Φ(d−z) for one tail, plus Φ(−d−z) for a two-sided test. The standard library implements the AS 241 inverse normal quantile. The planner finds the smallest integer n reaching target power, then inverts the power function at that n for the detectable drop on the original scale. Sparse expected binary counts carry an approximation warning.

The pilot calculation estimates independent-arm variance as `s_a²/n_a + s_b²/n_b`. For aligned pairs it uses sample variance of within-prompt differences divided by the number of pairs. Specify a decision-relevant effect before looking at scores. Omitting the effect uses the observed difference and sets `observed_effect`. Zero empirical variance yields an indeterminate power estimate and a conservative underpowered flag.

- **Agreement.** Cohen's kappa estimates chance agreement using the two empirical rater marginals. Linear and quadratic weights use rank gaps among observed categories in ascending numeric or lexical order. Fleiss' kappa uses pooled category frequencies and a fixed rater count. For Krippendorff's alpha, items with at least two observations contribute ordered coincidences with weight 1/(m-1) for m observed ratings. Expected disagreement draws two pooled ratings without replacement. Ordinal distance is squared distance between pooled category midranks. Interval distance is squared score difference. A constant shared class scores one. Missing all pairable evidence raises an input error.
- **Probability calibration.** Confidence estimates the probability of outcome 1. Equal-width bins include their lower bound and the final bin includes 1. ECE weights absolute bin gaps by sample count, MCE takes the largest occupied-bin gap, and Brier averages squared probability errors over individual observations. Empty bins carry null means. The reliability diagram plots occupied bins against the identity line.
- **Pairwise judgments.** Each comparison has two decisive votes in reverse presentation orders. The position bias rate counts comparisons whose winning candidate changes. The consistency rate counts the rest. Pearson correlation uses both presentations, signed left-minus-right length and a left-win indicator. Constant inputs give null correlation. Across repeated comparisons, a strict majority of all votes determines each pair's edge. The cycle rate counts directed three-cycles among complete, decisive unordered triples. An empty denominator yields null. The audit records numerator and denominator. Gate comparisons use unrounded metrics and inclusive thresholds.

- **OOD evaluation.** The percentile bootstrap resamples paired sample deltas with a local seed. Report the confidence level, resample count and sample grouping when interpreting a slice. The frozen reference manifest SHA-256 is `0773091894ff0d54257ae92af99b68eea6b6ab4a242ed4d8d07389601bdc6d14`.
- **Paired significance.** Sign-flip permutation tails are exact through 12 pairs. Larger samples use seeded Monte Carlo with a plus-one correction. A normal approximation gives the 80% power minimum detectable effect at two-sided alpha 0.05.
- **Reliability.** For a task with n trials and c successes, pass@k is 1 - C(n-c,k)/C(n,k). All-pass probability (pass^k) is C(c,k)/C(n,k). Report the macro average across eligible tasks.
- **Trends.** Keep comparable suites in the same ledger. The rolling mean covers up to `window` preceding runs. The slope is ordinary least squares of mean score on equally spaced run index across that history plus the latest run. A score below the mean minus its tolerance or a cost/latency above its mean times (1 + tolerance) raises an alert. A positive measurement after a zero cost/latency baseline exceeds that limit. Three strictly descending trailing scores within the window raise a drift warning. Any alert fails the gate. Slice floors apply to each reported latest slice even on the first run. Empty history gives a null baseline and zero slope. Trend alerts are operational thresholds with no associated p-value.
