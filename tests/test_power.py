from math import isclose, sqrt
from statistics import NormalDist, variance

import pytest

from agent_eval_harness import PowerPlanRequest, evaluate_gate_power, plan_eval_sample_size


def plan(**kwargs):
    return plan_eval_sample_size(
        PowerPlanRequest(**({"baseline_rate": 0.5, "min_detectable_effect": 0.1} | kwargs))
    )


def reference_power(n, delta, sd, alpha, two_sided):
    normal = NormalDist()
    critical = -normal.inv_cdf(alpha / (2 if two_sided else 1))
    shift = sqrt(n) * delta / sd
    return normal.cdf(shift - critical) + (normal.cdf(-shift - critical) if two_sided else 0)


@pytest.mark.parametrize("base,drop", [(0.5, 0.1), (0.8, 0.03), (0.2, 0.01)])
@pytest.mark.parametrize("rho", [-0.1, 0, 0.25])
@pytest.mark.parametrize("alpha", [0.01, 0.05])
@pytest.mark.parametrize("two_sided", [True, False])
@pytest.mark.parametrize("target", [0.7, 0.9])
def test_first_integer_meeting_prop_power_and_mde(base, drop, rho, alpha, two_sided, target):
    report = plan(
        baseline_rate=base,
        min_detectable_effect=drop,
        alpha=alpha,
        target_power=target,
        two_sided=two_sided,
        paired_correlation=rho,
    )
    n = report.required_samples_per_arm

    def power_at(count, effect):
        other = base - effect
        va, vb = base * (1 - base), other * (1 - other)
        return reference_power(
            count, effect, sqrt(va + vb - 2 * rho * sqrt(va * vb)), alpha, two_sided
        )

    assert power_at(n - 1, drop) < target <= power_at(n, drop)
    assert report.achieved_power == pytest.approx(power_at(n, drop), abs=1e-14)
    assert 0 < report.min_detectable_effect_at_n <= drop
    assert power_at(n, report.min_detectable_effect_at_n) == pytest.approx(target, abs=1e-13)


@pytest.mark.parametrize(
    "alpha,z",
    [
        (0.1, 1.6448536269514722),
        (0.05, 1.959963984540054),
        (0.001, 3.2905267314918945),
        (2e-12, 7.034483825301132),
        (2e-30, 11.464024688443615),
    ],
)
def test_normal_quantiles_against_reference(alpha, z):
    report = plan(alpha=alpha)
    assert abs(report.z_alpha - z) < 1e-9
    assert abs(report.z_beta - 0.8416212335729143) < 1e-9


@pytest.mark.parametrize("k", [1, 2, 3, 5, 8])
def test_pass_at_k_is_prompt_level_endpoint(k):
    report = plan(pass_k=k)
    p, q = 1 - 0.5**k, 1 - 0.6**k
    sd = sqrt(p * (1 - p) + q * (1 - q))
    n = report.required_samples_per_arm
    assert (
        reference_power(n - 1, p - q, sd, 0.05, True)
        < 0.8
        <= reference_power(n, p - q, sd, 0.05, True)
    )


@pytest.mark.parametrize("a,b", [(0.5, 0.5), (2, 3), (5, 1)])
@pytest.mark.parametrize("rho", [-1, 0, 0.5, 0.95])
def test_continuous_mean_design(a, b, rho):
    report = plan(baseline_rate=12, baseline_sd=a, candidate_sd=b, paired_correlation=rho)
    sd = sqrt(a * a + b * b - 2 * rho * a * b)
    n = report.required_samples_per_arm
    assert (
        reference_power(n - 1, 0.1, sd, 0.05, True) < 0.8 <= reference_power(n, 0.1, sd, 0.05, True)
    )


@pytest.mark.parametrize(
    "invalid",
    [
        {"alpha": 0},
        {"alpha": 1},
        {"target_power": 1},
        {"target_power": 0.04},
        {"baseline_rate": 1.1},
        {"min_detectable_effect": 0},
        {"min_detectable_effect": 0.6},
        {"min_detectable_effect": 1e-20},
        {"paired_correlation": -2},
        {"paired_correlation": 0.99},
        {"pass_k": 0},
        {"pass_k": 2.5},
        {"pass_k": 3000},
        {"baseline_sd": 1},
        {"candidate_sd": 0},
        {"baseline_sd": 1, "candidate_sd": 1, "pass_k": 2},
        *(
            {key: val}
            for key in (
                "baseline_rate",
                "min_detectable_effect",
                "alpha",
                "target_power",
                "paired_correlation",
            )
            for val in (float("nan"), float("inf"))
        ),
    ],
)
def test_invalid_or_unrepresentable_plan(invalid):
    with pytest.raises(ValueError):
        plan(**invalid)


@pytest.mark.parametrize("paired", [True, False])
@pytest.mark.parametrize("repeats", [1, 8, 100])
@pytest.mark.parametrize("effect", [0.01, 0.5, 1])
def test_pilot_power_from_paired_and_independent_sample_variances(paired, repeats, effect):
    a, b = [0, 0.5, 1, 0.3] * repeats, [0, 0.4, 0.8, 0.3] * repeats
    result = evaluate_gate_power(a, b, paired=paired, min_detectable_effect=effect)
    n = len(a)
    v = variance([y - x for x, y in zip(a, b)]) if paired else variance(a) + variance(b)
    expected = reference_power(n, effect, sqrt(v), 0.05, True)
    assert result.achieved_power == pytest.approx(expected, abs=1e-12)
    assert result.underpowered == (expected < result.target_power)
    assert isclose(result.standard_error, sqrt(v / n))
    assert result.warning_flags == ()


def test_pilot_unmatched_lengths_and_degenerate_evidence():
    a, b = [0, 1, 2], [3, 5, 7, 9]
    result = evaluate_gate_power(a, b)
    assert result.standard_error == pytest.approx(sqrt(variance(a) / 3 + variance(b) / 4))
    assert result.effect_evaluated == result.observed_difference == 5
    assert "observed_effect" in result.warning_flags
    constant = evaluate_gate_power([1, 2, 3], [2, 3, 4], paired=True)
    assert constant.underpowered and constant.min_detectable_effect_at_n is None
    assert "zero_pilot_variance" in constant.warning_flags
    sparse = plan(baseline_rate=1, min_detectable_effect=1)
    assert sparse.required_samples_per_arm == 1 and "sparse_expected_counts" in sparse.warning_flags


@pytest.mark.parametrize(
    "a,b,options",
    [
        ([], [], {}),
        ([1], [2, 3], {}),
        ([0, 1], [0, 1, 2], {"paired": True}),
        ([0, float("nan")], [0, 1], {}),
        ([0, 1], [float("inf"), 0], {}),
        ([0, 1], [0, 1], {"min_detectable_effect": -1}),
        ([0, 1], [0, 1], {"alpha": 1}),
    ],
)
def test_invalid_pilot(a, b, options):
    with pytest.raises(ValueError):
        evaluate_gate_power(a, b, **options)
