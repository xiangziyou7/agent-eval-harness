import json
from itertools import combinations

import pytest

from agent_eval_harness import (
    ReliabilityGateConfig,
    ReliabilityReport,
    TrialRecord,
    evaluate_reliability,
    load_trial_records_jsonl,
    unbiased_pass_at_k,
    unbiased_pass_hat_k,
)
from agent_eval_harness.cli import main


@pytest.mark.parametrize(
    "n,c,k", [(n, c, k) for n in range(1, 8) for c in range(n + 1) for k in range(1, n + 1)]
)
def test_estimators_against_all_distinct_subsets(n, c, k):
    outcomes = list(combinations([True] * c + [False] * (n - c), k))
    assert unbiased_pass_at_k(n, c, k) == sum(map(any, outcomes)) / len(outcomes)
    assert unbiased_pass_hat_k(n, c, k) == sum(map(all, outcomes)) / len(outcomes)


@pytest.mark.parametrize(
    "args",
    [
        (0, 0, 1),
        (1, 2, 1),
        (5, -1, 3),
        (5, 1, 0),
        (5, 5, 6),
        (True, 1, 1),
        (1, False, 1),
        (2, 2, 1.5),
    ],
)
def test_invalid_sampling_parameters(args):
    for estimate in (unbiased_pass_at_k, unbiased_pass_hat_k):
        with pytest.raises(ValueError):
            estimate(*args)


def test_rare_success_and_large_integer_combinations():
    assert unbiased_pass_at_k(10**20, 1, 1) == 1e-20
    assert unbiased_pass_hat_k(2000, 2000, 1000) == 1
    assert unbiased_pass_at_k(2000, 1, 1000) == 0.5


def trials(task, n, c, slice_name="clean"):
    return [
        TrialRecord(task_id=task, trial_index=i, slice_name=slice_name, passed=i < c)
        for i in range(n)
    ]


def test_macro_averages_wilson_flakiness_and_order():
    records = trials("b", 10, 5) + trials("a", 5, 0) + trials("z", 5, 5, "edge")
    report = evaluate_reliability(records)
    assert report == evaluate_reliability(reversed(records))
    assert ReliabilityReport.model_validate_json(report.model_dump_json()) == report
    assert (report.task_count, report.total_trials, report.flaky_task_count, report.flaky_rate) == (
        3,
        20,
        1,
        1 / 3,
    )
    assert report.overall_pass_at_k[1] == report.overall_pass_hat_k[1] == 0.5
    a, b, z = report.tasks
    assert b.flaky and not (a.flaky or z.flaky)
    assert b.wilson_low == pytest.approx(0.23659309) and b.wilson_high == pytest.approx(0.76340691)
    assert a.wilson_low == 0 and z.wilson_high == 1
    clean, edge = report.slices
    assert (clean.mean_pass_rate, clean.total_trials, clean.flaky_tasks) == (0.25, 15, 1)
    assert edge.pass_hat_k[5] == 1
    assert report.baseline_overall_pass_hat_k is None


def test_baseline_gate_and_exact_thresholds():
    base, rows = trials("t", 5, 5), trials("t", 5, 3)
    report = evaluate_reliability(
        rows,
        baseline=base,
        config=ReliabilityGateConfig(
            min_pass_hat_k={3: 0.1, 5: 0.01}, max_flaky_rate=0.99, max_pass_hat_drop=0.4
        ),
    )
    assert not report.passed and report.baseline_overall_pass_hat_k == {1: 1, 3: 1, 5: 1}
    assert set(report.failure_reasons) == {
        "min_pass_hat_k[5]",
        "max_flaky_rate",
        "max_pass_hat_drop[3]",
        "max_pass_hat_drop[5]",
    }
    cfg = ReliabilityGateConfig(
        ks=(3,), min_pass_hat_k={3: 0.1}, max_flaky_rate=1, max_pass_hat_drop=0
    )
    assert evaluate_reliability(rows, baseline=rows, config=cfg).passed


@pytest.mark.parametrize(
    "rows,base",
    [
        ([], None),
        (trials("x", 4, 4), None),
        (trials("x", 5, 5) * 2, None),
        (trials("x", 5, 5), []),
        (trials("x", 5, 5), trials("y", 5, 5)),
        (trials("x", 5, 5), trials("x", 5, 5, "other")),
        (
            trials("x", 5, 5)
            + [TrialRecord(task_id="x", slice_name="other", trial_index=5, passed=True)],
            None,
        ),
    ],
)
def test_unpaired_or_invalid_trials(rows, base):
    with pytest.raises(ValueError):
        evaluate_reliability(rows, baseline=base)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"ks": ()},
        {"ks": (1, 1)},
        {"ks": (-1,)},
        {"min_pass_hat_k": {2: 0}},
        {"max_pass_hat_drop": -0.1},
        {"max_flaky_rate": 1.1},
        {"min_pass_hat_k": {1: float("nan")}},
    ],
)
def test_invalid_configs(kwargs):
    with pytest.raises(ValueError):
        ReliabilityGateConfig(**kwargs)


def test_reliability_cli(tmp_path, capsys):
    path = tmp_path / "trials.jsonl"
    rows = trials("read", 5, 3)
    path.write_text("\n".join(t.model_dump_json() for t in rows), encoding="utf-8-sig")
    assert load_trial_records_jsonl(path) == tuple(rows)
    cmd = ["reliability", str(path)]
    assert main([*cmd, "--baseline", str(path), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["overall_pass_hat_k"]["3"] == 0.1
    assert main([*cmd, "--k", "1,3", "--min-pass-hat-k", "1=0.6", "--min-pass-hat-k", "3=0.2"]) == 1
    assert "min_pass_hat_k[3]" in capsys.readouterr().out
    for extra in (
        ["--max-pass-hat-drop", "0.1"],
        ["--k", "3,7"],
        ["--min-pass-hat-k", "bad"],
        ["--min-pass-hat-k", "3=1", "--min-pass-hat-k", "3=0"],
    ):
        assert main([*cmd, *extra]) == 2
    path.write_text("[]")
    assert main(cmd) == 2
    assert main(["reliability", str(tmp_path / "missing")]) == 2
