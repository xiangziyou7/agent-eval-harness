"""Deterministic scoring and pairwise agreement on a shared evaluation rubric."""

from collections.abc import Iterable
from fractions import Fraction
from itertools import combinations, groupby
from math import isfinite
from typing import Annotated, Self

from pydantic import Field, model_validator

from ._core import Model

Identifier = Annotated[str, Field(min_length=1)]
Rate = Annotated[float, Field(ge=0, le=1)]


class RubricCriterion(Model):
    id: Identifier
    name: Identifier
    weight: float = Field(gt=0)
    min_score: float
    max_score: float
    veto_threshold: float | None = None
    description: str = ""

    @model_validator(mode="after")
    def check_scale(self) -> Self:
        if self.max_score <= self.min_score:
            raise ValueError("max_score must exceed min_score")
        if self.veto_threshold is not None and not (
            self.min_score <= self.veto_threshold <= self.max_score
        ):
            raise ValueError("veto_threshold must lie within the criterion scale")
        return self


class EvalRubric(Model):
    id: Identifier
    version: Identifier
    criteria: tuple[RubricCriterion, ...] = Field(min_length=1)
    pass_threshold: Rate
    require_all_vetoes: bool = True

    @model_validator(mode="after")
    def unique_criteria(self) -> Self:
        if len({c.id for c in self.criteria}) != len(self.criteria):
            raise ValueError("duplicate criterion ID")
        return self


class RubricScoreInput(Model):
    item_id: Identifier
    criterion_scores: dict[Identifier, float]
    evaluator_id: Identifier


class RubricItemResult(Model):
    item_id: Identifier
    evaluator_id: Identifier
    weighted_score: Rate
    passed: bool
    veto_failures: tuple[str, ...]
    missing_criteria: tuple[str, ...]
    unknown_criteria: tuple[str, ...]
    invalid_scores: tuple[str, ...]


class RubricEvaluationReport(Model):
    rubric_id: Identifier
    rubric_version: Identifier
    passed: bool
    results: tuple[RubricItemResult, ...] = Field(min_length=1)


class CriterionAgreement(Model):
    pairs: int = Field(gt=0)
    exact_agreement: Rate
    within_tolerance_agreement: Rate
    mean_absolute_disagreement: float = Field(ge=0)


class RubricAgreementReport(Model):
    per_criterion: dict[str, CriterionAgreement]
    pairs: int = Field(gt=0)
    pass_fail_concordance: Rate


def _decimal(value: float) -> Fraction:
    # Compare the decimal values carried by JSON, including at gate boundaries.
    return Fraction(str(value))


def evaluate_rubric(
    rubric: EvalRubric, inputs: Iterable[RubricScoreInput]
) -> RubricEvaluationReport:
    criteria = {c.id: c for c in sorted(rubric.criteria, key=lambda c: c.id)}
    weights = {key: _decimal(c.weight) for key, c in criteria.items()}
    total_weight = sum(weights.values(), Fraction())
    results = []
    seen = set()
    for row in sorted(inputs, key=lambda r: (r.item_id, r.evaluator_id)):
        key = row.item_id, row.evaluator_id
        if key in seen:
            raise ValueError(
                f"duplicate rating for item {row.item_id}, evaluator {row.evaluator_id}"
            )
        seen.add(key)
        scores = row.criterion_scores
        missing = tuple(sorted(criteria.keys() - scores.keys()))
        unknown = tuple(sorted(scores.keys() - criteria.keys()))
        invalid = []
        vetoes = []
        weighted = Fraction()
        for cid, c in criteria.items():
            if cid not in scores:
                continue
            score = scores[cid]
            if not isfinite(score) or not c.min_score <= score <= c.max_score:
                invalid.append(cid)
                continue
            if c.veto_threshold is not None and score < c.veto_threshold:
                vetoes.append(cid)
            minimum = _decimal(c.min_score)
            normalized = (_decimal(score) - minimum) / (_decimal(c.max_score) - minimum)
            weighted += weights[cid] * normalized
        valid = not (missing or unknown or invalid)
        mean = weighted / total_weight if valid else Fraction()
        results.append(
            RubricItemResult(
                item_id=row.item_id,
                evaluator_id=row.evaluator_id,
                weighted_score=float(mean),
                passed=bool(valid and not vetoes and mean >= _decimal(rubric.pass_threshold)),
                veto_failures=tuple(vetoes if rubric.require_all_vetoes else vetoes[:1]),
                missing_criteria=missing,
                unknown_criteria=unknown,
                invalid_scores=tuple(invalid),
            )
        )
    if not results:
        raise ValueError("rubric evaluation needs at least one rating")
    return RubricEvaluationReport(
        rubric_id=rubric.id,
        rubric_version=rubric.version,
        passed=all(r.passed for r in results),
        results=tuple(results),
    )


def evaluate_rubric_agreement(
    rubric: EvalRubric, inputs: Iterable[RubricScoreInput], tolerance: float = 0.0
) -> RubricAgreementReport:
    """Pool unordered evaluator pairs within each item, using raw criterion units."""
    if not isfinite(tolerance) or tolerance < 0:
        raise ValueError("tolerance must be finite and nonnegative")
    rows = sorted(inputs, key=lambda r: (r.item_id, r.evaluator_id))
    report = evaluate_rubric(rubric, rows)
    decisions = {}
    for r in report.results:
        if r.missing_criteria or r.unknown_criteria or r.invalid_scores:
            raise ValueError(f"invalid rating for agreement: {r.model_dump_json()}")
        decisions[r.item_id, r.evaluator_id] = r.passed
    limit = _decimal(tolerance)
    ids = sorted(c.id for c in rubric.criteria)
    exact = dict.fromkeys(ids, 0)
    within = dict.fromkeys(ids, 0)
    distance = dict.fromkeys(ids, Fraction())
    pairs = concordant = 0
    for item, group in groupby(rows, key=lambda r: r.item_id):
        for a, b in combinations(group, 2):
            pairs += 1
            concordant += decisions[item, a.evaluator_id] == decisions[item, b.evaluator_id]
            for cid in ids:
                gap = abs(_decimal(a.criterion_scores[cid]) - _decimal(b.criterion_scores[cid]))
                exact[cid] += gap == 0
                within[cid] += gap <= limit
                distance[cid] += gap
    if not pairs:
        raise ValueError("agreement needs an item rated by at least two distinct evaluators")
    return RubricAgreementReport(
        pairs=pairs,
        pass_fail_concordance=concordant / pairs,
        per_criterion={
            cid: CriterionAgreement(
                pairs=pairs,
                exact_agreement=exact[cid] / pairs,
                within_tolerance_agreement=within[cid] / pairs,
                mean_absolute_disagreement=float(distance[cid] / pairs),
            )
            for cid in ids
        },
    )
