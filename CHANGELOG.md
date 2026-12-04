# Changelog

## v1.4.0

- Audit reference and evaluation splits with `aeh check-contamination`. Reports identify leaked items and quantify the change in pass rate after removing them.
- Recompute a saved report with `--verify-report`, including reports from failed gates. The two frozen TEX #10 suites cover 359 cases.
- Export 16 Draft 2020-12 schemas. The three additions describe benchmark items, contamination policies and contamination reports. Two new benchmark scenarios bring the total to 14 and cover a clean split, an inflation gate and a forged report.

## v1.3.0

- Locate the root cause of a failed trajectory and quantify the turns and tokens spent after it. Run `aeh attribute trace.jsonl --json` for per-trace evidence and a corpus summary. Add `--fail-on-failure` to gate on the result.
- Locate a repair boundary with a caller-supplied prefix predicate. The search audits sampled prefixes and falls back to a linear scan when it observes a recovery.
- Integrate the frozen Best-of-2 hybrid after TEX 2x2 cross-evaluation of both candidates against both adversarial suites. The hybrid passed all 163 cases.
- Export 13 Draft 2020-12 schemas, including `AttributionReport` and `CorpusAttributionSummary`. The 12th offline scenario covers attribution, prefix localization and the corpus digest.

## v1.2.0

- Score weighted rubrics, identify hard vetoes and compare multiple evaluators on shared items with per-criterion agreement and pass/fail concordance.
- Plan independent and paired evaluation sizes for pass rates, pass@k and continuous scores. Estimate pilot sensitivity to a specified regression.
- Run `aeh score-rubric` and `aeh plan-power`, save their JSON reports and inspect both in the offline HTML report.
- Export eleven Draft 2020-12 schemas and run eleven deterministic benchmark scenarios. The nine earlier artifact schemas retain their original bytes.

## v1.1.0

Added judge calibration, agreement and position-bias audits.

## v1.0.0

Added OTLP import, run history and versioned artifact schemas.
