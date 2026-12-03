from fractions import Fraction
from itertools import permutations

import pytest
from pydantic import ValidationError

from agent_eval_harness import (
    EvalRubric,
    RubricCriterion,
    RubricScoreInput,
    evaluate_rubric,
    evaluate_rubric_agreement,
)


def criterion(cid="q", **kwargs):
    fields = {"id": cid, "name": cid, "weight": 1, "min_score": 0, "max_score": 1}
    return RubricCriterion(**(fields | kwargs))


def rubric(*criteria, **kwargs):
    return EvalRubric(
        **({"id": "r", "version": "1", "criteria": criteria, "pass_threshold": 0.5} | kwargs)
    )


def rating(scores, judge="a", item="i"):
    return RubricScoreInput(item_id=item, evaluator_id=judge, criterion_scores=scores)


@pytest.mark.parametrize("weight_a,weight_b", [(1, 1), (1, 5), (5, 1), (1e308, 1e308)])
@pytest.mark.parametrize("score_a", [-5, -1, 0, 5])
@pytest.mark.parametrize("score_b", [0, 1, 2])
def test_normalization_on_distinct_scales(weight_a, weight_b, score_a, score_b):
    r = rubric(
        criterion(weight=weight_a, min_score=-5, max_score=5),
        criterion("s", weight=weight_b, max_score=2),
    )
    row = rating({"q": score_a, "s": score_b})
    wa, wb = Fraction(str(weight_a)), Fraction(str(weight_b))
    expected = (wa * Fraction(score_a + 5, 10) + wb * Fraction(score_b, 2)) / (wa + wb)
    result = evaluate_rubric(r, [row])
    assert result.results[0].weighted_score == float(expected)
    assert result.results[0].passed == result.passed == (expected >= Fraction(1, 2))


@pytest.mark.parametrize("threshold", [0, 0.1, 0.3, 0.5, 1])
@pytest.mark.parametrize("score", [0, 0.1, 0.3, 0.5, 1])
def test_hard_veto_at_raw_boundary(threshold, score):
    r = rubric(criterion(veto_threshold=threshold), criterion("s", weight=99))
    result = evaluate_rubric(r, [rating({"q": score, "s": 1})]).results[0]
    assert result.weighted_score >= 0.99
    assert result.passed == (score >= threshold)
    assert result.veto_failures == (("q",) if score < threshold else ())


@pytest.mark.parametrize(
    "args",
    [
        {"weight": 0},
        {"weight": -1},
        {"min_score": 1},
        {"max_score": -1},
        {"veto_threshold": -0.1},
        {"veto_threshold": 1.1},
        {"name": ""},
        *(
            {field: value}
            for field in ("weight", "min_score", "max_score", "veto_threshold")
            for value in (float("nan"), float("inf"), -float("inf"))
        ),
    ],
)
def test_invalid_criterion(args):
    with pytest.raises(ValidationError):
        criterion(**args)


@pytest.mark.parametrize(
    "scores,missing,unknown,invalid",
    [
        ({}, ("q", "s"), (), ()),
        ({"q": 1}, ("s",), (), ()),
        ({"q": 1, "s": 1, "a": 0}, (), ("a",), ()),
        ({"q": 2, "s": -1}, (), (), ("q", "s")),
        ({"a": 1, "s": 2}, ("q",), ("a",), ("s",)),
    ],
)
def test_invalid_item_fails_closed_even_at_zero_threshold(scores, missing, unknown, invalid):
    report = evaluate_rubric(
        rubric(criterion(), criterion("s"), pass_threshold=0), [rating(scores)]
    )
    row = report.results[0]
    assert not report.passed and not row.passed and row.weighted_score == 0
    assert (row.missing_criteria, row.unknown_criteria, row.invalid_scores) == (
        missing,
        unknown,
        invalid,
    )


@pytest.mark.parametrize("score", [float("nan"), float("inf"), -float("inf"), True, "0.1"])
def test_invalid_scores_rejected_with_field(score):
    with pytest.raises(ValidationError, match="criterion_scores.q"):
        rating({"q": score})


@pytest.mark.parametrize("order", list(permutations(range(3))))
@pytest.mark.parametrize("tol,within", [(0, 1 / 3), (0.099, 1 / 3), (0.1, 1)])
def test_agreement_counts_every_within_item_pair_once(order, tol, within):
    r = rubric(criterion(veto_threshold=0.3), pass_threshold=0)
    rows = [rating({"q": score}, judge) for judge, score in zip("abc", [0.2, 0.3, 0.3])]
    shuffled = [rows[i] for i in order] + [rating({"q": 1}, item="singleton")]
    report = evaluate_rubric_agreement(r, shuffled, tol)
    observed = report.per_criterion["q"]
    assert report.pairs == observed.pairs == 3
    assert report.pass_fail_concordance == observed.exact_agreement == 1 / 3
    assert observed.within_tolerance_agreement == within
    assert observed.mean_absolute_disagreement == pytest.approx(1 / 15)
    assert evaluate_rubric(r, shuffled) == evaluate_rubric(r, reversed(shuffled))


@pytest.mark.parametrize("tol", [-1, float("inf"), float("nan")])
def test_invalid_tolerance(tol):
    with pytest.raises(ValueError, match="tolerance"):
        evaluate_rubric_agreement(rubric(criterion()), [], tol)


def test_invalid_groups_and_duplicate_definitions():
    r = rubric(criterion())
    a = rating({"q": 0})
    with pytest.raises(ValueError, match="duplicate criterion"):
        rubric(criterion(), criterion())
    with pytest.raises(ValueError, match="at least one"):
        evaluate_rubric(r, [])
    with pytest.raises(ValueError, match="duplicate rating"):
        evaluate_rubric_agreement(r, [a, a])
    with pytest.raises(ValueError, match="distinct evaluators"):
        evaluate_rubric_agreement(r, [a, rating({"q": 1}, item="j")])
    with pytest.raises(ValueError, match="invalid rating"):
        evaluate_rubric_agreement(r, [a, rating({}, "b")])


def test_multiple_vetoes_and_failed_mean_are_distinguishable():
    criteria = criterion("b", veto_threshold=1), criterion("a", veto_threshold=1)
    for collect_all, expected in ((True, ("a", "b")), (False, ("a",))):
        r = rubric(*criteria, pass_threshold=0, require_all_vetoes=collect_all)
        result = evaluate_rubric(r, [rating({"a": 0, "b": 0})]).results[0]
        assert not result.passed and result.veto_failures == expected
    result = evaluate_rubric(rubric(criterion()), [rating({"q": 0})]).results[0]
    assert not result.passed and not result.veto_failures
