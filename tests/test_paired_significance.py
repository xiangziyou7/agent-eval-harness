import math
import random
from itertools import pairwise, product
from statistics import mean, stdev

import pytest

from agent_eval_harness import (
    EvalRecord,
    OODGate,
    OODGateConfig,
    OODGateResult,
    compute_paired_significance,
    evaluate_ood_gate,
)


@pytest.mark.parametrize("n", range(2, 13))
@pytest.mark.parametrize("direction", [1, -1])
def test_exact_unanimous_changes_closed_form(n, direction):
    deltas = [direction * i / 16 for i in range(1, n + 1)]
    r = compute_paired_significance([0.5] * n, [0.5 + d for d in deltas])
    assert r.exact_or_mc == "exact" and r.n_permutations == 2**n
    assert r.two_sided_p_value == 2 / 2**n
    assert r.one_sided_improvement_p_value == (1 / 2**n if direction == 1 else 1)
    assert r.statistically_significant == (2 / 2**n <= 0.05)
    assert r.cohens_d == pytest.approx(mean(deltas) / stdev(deltas))
    assert r.mde_80_power == pytest.approx(2.8016 * stdev(deltas) / math.sqrt(n))


@pytest.mark.parametrize("deltas", list(product((-1, 0, 2), repeat=3)))
def test_exact_mixed_signs_and_ties(deltas):
    r = compute_paired_significance([0] * 3, deltas, alpha=0.5)
    totals = [
        sum(d * s for d, s in zip(deltas, signs, strict=True))
        for signs in product((-1, 1), repeat=3)
    ]
    t = sum(deltas)
    constant = len(set(deltas)) == 1
    assert r.two_sided_p_value == (1 if constant else sum(abs(x) >= abs(t) for x in totals) / 8)
    assert r.one_sided_improvement_p_value == (1 if constant else sum(x >= t for x in totals) / 8)
    assert r.statistically_significant == (r.two_sided_p_value <= 0.5)


@pytest.mark.parametrize("count", [1, 10, 80, 511])
def test_monte_carlo_replay_and_count_correction(count):
    n = 13
    deltas = list(range(-4, n - 4))
    r = compute_paired_significance([0] * n, deltas, n_permutations=count, seed=91)
    assert r == compute_paired_significance([0] * n, deltas, n_permutations=count, seed=91)
    assert r.exact_or_mc == "monte_carlo" and r.n_permutations == count
    rng = random.Random(91)
    totals = []
    for _ in range(count):
        mask = rng.getrandbits(n)
        totals.append(sum(d * (-1 if mask >> i & 1 else 1) for i, d in enumerate(deltas)))
    assert r.two_sided_p_value == (1 + sum(abs(t) >= abs(sum(deltas)) for t in totals)) / (
        count + 1
    )
    assert r.one_sided_improvement_p_value == (1 + sum(t >= sum(deltas) for t in totals)) / (
        count + 1
    )


@pytest.mark.parametrize("n", [1, 2, 12, 13])
@pytest.mark.parametrize("delta", [-1.0, 0.0, 0.25])
def test_zero_variance_policy(n, delta):
    r = compute_paired_significance([0.5] * n, [0.5 + delta] * n)
    assert r.std_delta == r.cohens_d == 0
    assert r.two_sided_p_value == r.one_sided_improvement_p_value == 1
    assert r.mde_80_power == (None if n == 1 else 0.0)
    assert not r.statistically_significant


def test_mde_decreases_as_pairs_accumulate():
    values = [
        compute_paired_significance([0] * n, [1.0, 2.0] * (n // 2), n_permutations=10).mde_80_power
        for n in (2, 4, 8, 16, 32)
    ]
    assert all(a > b for a, b in pairwise(values))


@pytest.mark.parametrize(
    "baseline,candidate,kwargs",
    [
        ([], [], {}),
        ([1], [], {}),
        ([math.inf], [0], {}),
        ([1], [math.nan], {}),
        ([0], [0], {"alpha": 0}),
        ([0], [0], {"alpha": 1}),
        ([0], [0], {"max_exact_n": -1}),
        ([0], [0], {"n_permutations": 0}),
    ],
)
def test_invalid_input(baseline, candidate, kwargs):
    with pytest.raises(ValueError):
        compute_paired_significance(baseline, candidate, **kwargs)


def test_gate_matches_pairs_by_id_and_gates_directional_evidence_only_on_request():
    rows = [
        EvalRecord(sample_id=str(i), group_id="g", slice_name="s", score=1.0, passed=True)
        for i in range(6)
    ]
    candidate = [r.model_copy(update={"score": 1 + (i + 1) / 64}) for i, r in enumerate(rows)]
    cfg = OODGateConfig(bootstrap_resamples=4, max_slice_regression=1)
    loose = evaluate_ood_gate(rows, baseline=candidate, config=cfg)
    assert isinstance(loose, OODGateResult) and loose.passed
    cutoff = 1 / 64
    gate = cfg.model_copy(update={"max_p_value": cutoff})
    passed = evaluate_ood_gate(candidate[::-1], baseline=rows, config=gate)
    assert passed == OODGate(gate).evaluate(candidate, baseline=rows)
    assert passed.passed and passed.significance.one_sided_improvement_p_value == cutoff
    assert evaluate_ood_gate(rows, baseline=candidate, config=gate).failure_reasons == (
        "max_p_value",
    )
    assert evaluate_ood_gate(rows, config=cfg).significance is None
    with pytest.raises(ValueError, match="baseline"):
        evaluate_ood_gate(rows, config=gate)
