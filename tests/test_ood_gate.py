import random
from statistics import fmean

import pytest
from pydantic import ValidationError

from agent_eval_harness import (
    EvalRecord,
    OODGateConfig,
    check_group_leakage,
    deterministic_bootstrap_ci,
    evaluate_ood_gate,
    render_markdown_report,
)


def record(i, score=1.0, **updates):
    data = {
        "sample_id": str(i),
        "group_id": f"group-{i}",
        "slice_name": "clean",
        "score": score,
        "latency_ms": 10.0,
        "passed": score >= 0.9,
    }
    return EvalRecord.model_validate(data | updates)


def test_leakage_all_splits_and_same_split_duplicates():
    r = record(1)
    safe = {"train": [r, r], "test": [record(2)]}
    assert check_group_leakage(safe).passed
    report = check_group_leakage(safe | {"dev": [r], "holdout": [r]})
    assert report.overlapping_groups == ("group-1",)
    assert report.details == {"group-1": ["dev", "holdout", "train"]}


def test_bootstrap_reference_and_no_global_rng_mutation():
    rng = random.Random(7)
    values = [0, 1, 8, -2]
    expected = sorted(fmean(rng.choices(values, k=4)) for _ in range(11))
    state = random.getstate()
    ci = deterministic_bootstrap_ci(values, seed=7, confidence=0.6, resamples=11)
    assert (ci.mean, ci.lower, ci.upper) == (1.75, expected[2], expected[8])
    assert random.getstate() == state


@pytest.mark.parametrize("values", [[], [float("inf")], [float("nan")]])
def test_empty_or_nonfinite_bootstrap(values):
    with pytest.raises(ValueError):
        deterministic_bootstrap_ci(values, seed=3)


@pytest.mark.parametrize("options", [{"confidence": 0.0}, {"confidence": 1.0}, {"resamples": 0}])
def test_invalid_bootstrap_config(options):
    with pytest.raises(ValueError):
        deterministic_bootstrap_ci([1.0], seed=0, **options)


def test_single_sample():
    ci = deterministic_bootstrap_ci([0.75], seed=1, resamples=1)
    assert ci.lower == ci.mean == ci.upper == 0.75


def test_pairs_order_invariant_and_constant_deltas():
    base = [record(1, 0.5), record(2, 0.75), record(3, 0.25)]
    cand = [b.model_copy(update={"score": b.score + 0.125}) for b in base]
    splits = {"test": cand, "train": [record(4)]}
    r = evaluate_ood_gate(cand[::-1], baseline=base, splits_for_leakage_check=splits)
    other = evaluate_ood_gate(
        cand,
        baseline=base[::-1],
        splits_for_leakage_check={"train": [record(4)], "test": cand[::-1]},
    )
    assert r == other
    assert r.global_delta_ci.lower == r.global_delta_ci.upper == 0.125


@pytest.mark.parametrize(
    ("cand", "base"),
    [
        ([], None),
        ([record(1)] * 2, None),
        ([record(1)], []),
        ([record(1)], [record(1, group_id="changed")]),
        ([record(1)], [record(1, slice_name="other")]),
    ],
)
def test_missing_or_ambiguous_pairs(cand, base):
    with pytest.raises(ValueError):
        evaluate_ood_gate(cand, baseline=base)


def test_manifest_binds_config_and_full_input():
    a, b = record(1), record(1, tokens=8)
    r = evaluate_ood_gate([a])
    assert r.manifest_sha256 != evaluate_ood_gate([b]).manifest_sha256
    assert r.manifest_sha256 != evaluate_ood_gate([a], config=OODGateConfig(seed=1)).manifest_sha256


def test_tail_regression_hidden_by_global_mean():
    base = [
        record(i, 0.95 if i == 9 else 0.90, slice_name="tail" if i == 9 else "core")
        for i in range(10)
    ]
    cand = [r.model_copy(update={"score": 0.90 if r.slice_name == "tail" else 0.96}) for r in base]
    report = evaluate_ood_gate(cand, baseline=base)
    assert report.global_delta > 0 and report.failure_reasons == ("tail/slice_regression",)
    assert "FAIL" in render_markdown_report(report)


def test_latency_ratio_zero_baseline():
    b = record(1, latency_ms=0)
    config = OODGateConfig(max_latency_ratio=1.1)
    assert evaluate_ood_gate([b], baseline=[b], config=config).passed
    assert (
        "clean/latency_ratio"
        in evaluate_ood_gate([record(1)], baseline=[b], config=config).failure_reasons
    )
    with pytest.raises(ValueError, match="baseline"):
        evaluate_ood_gate([b], config=config)


def test_score_only_run_and_leakage():
    r = record(1, 0.84)
    out = evaluate_ood_gate([r], splits_for_leakage_check={"test": [r], "train": [r]})
    assert set(out.failure_reasons) == {"global_score", "group_leakage", "clean/slice_score"}
    assert out.global_delta_ci is None and out.global_baseline is None
    assert out.slice_results[0].ci.lower == r.score


def test_strict_records():
    with pytest.raises(ValidationError):
        record(1, float("nan"))
    with pytest.raises(ValidationError):
        record(1, tokens=-1)
