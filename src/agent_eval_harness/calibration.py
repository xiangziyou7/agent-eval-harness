"""Agreement, probability calibration and matched presentation-order audits."""

from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from fractions import Fraction
from math import isfinite, sqrt
from typing import Annotated, Literal

from pydantic import Field

from ._core import Model

Label = int | float | str
Weights = Literal["linear", "quadratic"]
Level = Literal["nominal", "ordinal", "interval"]
Rate = Annotated[float, Field(ge=0, le=1)]
Count = Annotated[int, Field(ge=0)]


def _check_label(label: Label) -> None:
    if not isinstance(label, (int, str, float)) or isinstance(label, float) and not isfinite(label):
        raise ValueError("ratings must be finite numbers or string categories")


def _ordered(labels: Counter[Label]) -> list[Label]:
    if all(isinstance(v, str) for v in labels):
        return sorted(v for v in labels if isinstance(v, str))
    if any(isinstance(v, str) for v in labels):
        raise ValueError("ordered ratings require a common category order")
    return sorted(v for v in labels if not isinstance(v, str))


def cohens_kappa(
    rater_a: Sequence[Label], rater_b: Sequence[Label], weights: Weights | None = None
) -> float:
    """Use natural category order for weighted disagreement. Constant agreement scores one."""
    n = len(rater_a)
    if not n or len(rater_b) != n or weights not in (None, "linear", "quadratic"):
        raise ValueError("expected two nonempty aligned rating vectors and valid weights")
    for vector in (rater_a, rater_b):
        for label in vector:
            _check_label(label)
    a, b = Counter(rater_a), Counter(rater_b)
    if weights is None:
        observed = sum(x != y for x, y in zip(rater_a, rater_b, strict=True))
        expected = n * n - sum(count * b[x] for x, count in a.items())
    else:
        rank = {v: i for i, v in enumerate(_ordered(a + b))}

        def distance(x: Label, y: Label) -> int:
            gap = abs(rank[x] - rank[y])
            return gap if weights == "linear" else gap * gap

        observed = sum(distance(x, y) for x, y in zip(rater_a, rater_b, strict=True))
        expected = sum(nx * ny * distance(x, y) for x, nx in a.items() for y, ny in b.items())
    return (expected - n * observed) / expected if expected else 1.0


def fleiss_kappa(rating_matrix: Sequence[Sequence[int]]) -> float:
    """Rows are items and columns are category counts, with equal numbers of raters per item."""
    if not rating_matrix or not rating_matrix[0]:
        raise ValueError("expected a nonempty item by category count matrix")
    k = len(rating_matrix[0])
    totals = [0] * k
    raters = sum(rating_matrix[0])
    disagreements = 0
    for row in rating_matrix:
        if len(row) != k or any(type(c) is not int or c < 0 for c in row):
            raise ValueError("category counts must be rectangular nonnegative integers")
        if raters < 2 or sum(row) != raters:
            raise ValueError("every item needs the same number of ratings, at least two")
        for j, count in enumerate(row):
            totals[j] += count
            disagreements += count * (raters - count)
    total = raters * len(rating_matrix)
    expected = sum(c * (total - c) for c in totals) * (raters - 1)
    return (expected - total * disagreements) / expected if expected else 1.0


def krippendorffs_alpha(
    reliability_data: Sequence[Sequence[Label | None]], level: Level = "nominal"
) -> float:
    """Rater by item matrix. Only items with at least two ratings contribute coincidences."""
    if level not in ("nominal", "ordinal", "interval") or len(reliability_data) < 2:
        raise ValueError("expected a measurement level and at least two raters")
    items: list[Counter[Label]] = []
    pooled: Counter[Label] = Counter()
    for column in zip(*reliability_data, strict=True):
        values = [v for v in column if v is not None]
        for v in values:
            _check_label(v)
            if level == "interval" and isinstance(v, str):
                raise ValueError("interval ratings must be numeric")
        if len(values) >= 2:
            counts = Counter(values)
            items.append(counts)
            pooled.update(counts)
    if not pooled:
        raise ValueError("no item has two observed ratings")
    positions: dict[Label, Fraction] = {}
    if level == "ordinal":
        below = 0
        for v in _ordered(pooled):
            positions[v] = Fraction(2 * below + pooled[v], 2)
            below += pooled[v]
    elif level == "interval":
        positions = {v: Fraction(v) for v in pooled}

    def disagreement(freq: Counter[Label]) -> Fraction:
        n = freq.total()
        if level == "nominal":
            return Fraction(n * n - sum(c * c for c in freq.values()), n - 1)
        # Sum squared distances over ordered pairs using the first two moments.
        first = sum(c * positions[v] for v, c in freq.items())
        second = sum(c * positions[v] ** 2 for v, c in freq.items())
        return Fraction(2 * (n * second - first * first), n - 1)

    expected = disagreement(pooled)
    return float(1 - sum(map(disagreement, items)) / expected) if expected else 1.0


class CalibrationBin(Model):
    lower: Rate
    upper: Rate
    count: Count
    mean_confidence: Rate | None
    accuracy: Rate | None


class ConfidenceCalibration(Model):
    ece: Rate
    mce: Rate
    brier_score: Rate
    bins: tuple[CalibrationBin, ...]


def expected_calibration_error(
    confidences: Sequence[float], outcomes: Sequence[int | bool], num_bins: int = 10
) -> ConfidenceCalibration:
    """Equal-width bins are closed on the left. The final bin includes probability one."""
    n = len(confidences)
    if not n or len(outcomes) != n or type(num_bins) is not int or num_bins < 1:
        raise ValueError("expected aligned nonempty probabilities and outcomes, and positive bins")
    counts = [0] * num_bins
    hits = [0] * num_bins
    totals = [Fraction(0)] * num_bins
    squared_error = Fraction(0)
    for p, y in zip(confidences, outcomes, strict=True):
        if type(p) not in (float, int) or not 0 <= p <= 1:
            raise ValueError("confidence must be a finite probability")
        if not isinstance(y, int) or y not in (0, 1):
            raise ValueError("outcomes must be binary")
        prob = Fraction(str(p))
        i = min(int(prob * num_bins), num_bins - 1)
        totals[i] += prob
        counts[i] += 1
        hits[i] += y
        squared_error += (prob - y) ** 2
    bins = []
    absolute_error = Fraction(0)
    maximum = Fraction(0)
    for i, count in enumerate(counts):
        gap = abs(totals[i] - hits[i])
        if count:
            maximum = max(maximum, gap / count)
            absolute_error += gap
        bins.append(
            CalibrationBin(
                lower=i / num_bins,
                upper=(i + 1) / num_bins,
                count=count,
                mean_confidence=float(totals[i] / count) if count else None,
                accuracy=hits[i] / count if count else None,
            )
        )
    return ConfidenceCalibration(
        ece=float(absolute_error / n),
        mce=float(maximum),
        brier_score=float(squared_error / n),
        bins=tuple(bins),
    )


class PairwiseJudgment(Model):
    left: Annotated[str, Field(min_length=1)]
    right: Annotated[str, Field(min_length=1)]
    winner: Literal["left", "right"]
    left_length: Count
    right_length: Count


class PairwiseBiasReport(Model):
    pair_count: int
    position_bias_rate: Rate
    swap_consistency_rate: Rate
    verbosity_correlation: Annotated[float, Field(ge=-1, le=1)] | None
    complete_triads: Count
    cyclic_triads: Count
    transitivity_violation_rate: Rate | None


def audit_pairwise_bias(
    forward_judgments: Sequence[PairwiseJudgment | Mapping[str, object]],
    swapped_judgments: Sequence[PairwiseJudgment | Mapping[str, object]],
) -> PairwiseBiasReport:
    """Compare aligned swaps and count directed cycles among complete majority-win triads."""
    n = len(forward_judgments)
    if not n or len(swapped_judgments) != n:
        raise ValueError("expected nonempty aligned forward and swapped judgments")
    flips = sum_x = sum_y = sum_xx = sum_xy = 0
    margins: Counter[tuple[str, str]] = Counter()
    for f, s in zip(forward_judgments, swapped_judgments, strict=True):
        forward, swapped = PairwiseJudgment.model_validate(f), PairwiseJudgment.model_validate(s)
        if forward.left == forward.right or (
            forward.left,
            forward.right,
            forward.left_length,
            forward.right_length,
        ) != (swapped.right, swapped.left, swapped.right_length, swapped.left_length):
            raise ValueError(
                "expected the same two distinct candidates and lengths in reverse order"
            )
        flips += forward.winner == swapped.winner
        for row in (forward, swapped):
            x = row.left_length - row.right_length
            y = int(row.winner == "left")
            sum_x += x
            sum_y += y
            sum_xx += x * x
            sum_xy += x * y
            a, b = sorted((row.left, row.right))
            winner = row.left if y else row.right
            margins[a, b] += 1 if winner == a else -1
    m = 2 * n
    covariance = m * sum_xy - sum_x * sum_y
    variance_product = (m * sum_xx - sum_x**2) * (m * sum_y - sum_y**2)
    correlation = None
    if variance_product:
        magnitude = sqrt(covariance**2 / variance_product)
        correlation = magnitude if covariance >= 0 else -magnitude
    higher: dict[str, set[str]] = defaultdict(set)
    for (a, b), margin in margins.items():
        if margin:
            higher[a].add(b)
    complete = cycles = 0
    for a, neighbors in higher.items():
        for b in neighbors:
            for c in neighbors.intersection(higher.get(b, ())):
                complete += 1
                cycles += (margins[a, b] > 0) == (margins[b, c] > 0) == (margins[a, c] < 0)
    return PairwiseBiasReport(
        pair_count=n,
        position_bias_rate=flips / n,
        swap_consistency_rate=(n - flips) / n,
        verbosity_correlation=correlation,
        complete_triads=complete,
        cyclic_triads=cycles,
        transitivity_violation_rate=cycles / complete if complete else None,
    )


class CalibrationGateConfig(Model):
    min_kappa: Annotated[float, Field(ge=-1, le=1)] = 0.6
    max_position_bias: Rate = 0.15
    max_ece: Rate = 0.1


class CalibrationInput(Model):
    rater_a: tuple[Label, ...]
    rater_b: tuple[Label, ...]
    weights: Weights | None = None
    rating_matrix: tuple[tuple[int, ...], ...] | None = None
    reliability_data: tuple[tuple[Label | None, ...], ...] | None = None
    level: Level = "nominal"
    confidences: tuple[float, ...]
    outcomes: tuple[bool | int, ...]
    num_bins: Annotated[int, Field(gt=0)] = 10
    forward_judgments: tuple[PairwiseJudgment, ...]
    swapped_judgments: tuple[PairwiseJudgment, ...]


class CalibrationAuditReport(Model):
    cohens_kappa: float
    fleiss_kappa: float | None
    krippendorffs_alpha: float | None
    calibration: ConfidenceCalibration
    pairwise: PairwiseBiasReport
    config: CalibrationGateConfig
    passed: bool
    failure_reasons: tuple[str, ...]


def evaluate_calibration(
    data: CalibrationInput, config: CalibrationGateConfig | None = None
) -> CalibrationAuditReport:
    config = config or CalibrationGateConfig()
    kappa = cohens_kappa(data.rater_a, data.rater_b, data.weights)
    calibration = expected_calibration_error(data.confidences, data.outcomes, data.num_bins)
    pairwise = audit_pairwise_bias(data.forward_judgments, data.swapped_judgments)
    failures = []
    if kappa < config.min_kappa:
        failures.append("min_kappa")
    if pairwise.position_bias_rate > config.max_position_bias:
        failures.append("max_position_bias")
    if calibration.ece > config.max_ece:
        failures.append("max_ece")
    return CalibrationAuditReport(
        cohens_kappa=kappa,
        fleiss_kappa=fleiss_kappa(data.rating_matrix) if data.rating_matrix is not None else None,
        krippendorffs_alpha=krippendorffs_alpha(data.reliability_data, data.level)
        if data.reliability_data is not None
        else None,
        calibration=calibration,
        pairwise=pairwise,
        config=config,
        passed=not failures,
        failure_reasons=tuple(failures),
    )
