import json
from collections import Counter
from fractions import Fraction
from itertools import combinations, combinations_with_replacement, permutations, product
from math import comb
from statistics import correlation
from xml.etree import ElementTree

import pytest

from agent_eval_harness import (
    CalibrationGateConfig,
    CalibrationInput,
    audit_pairwise_bias,
    cohens_kappa,
    evaluate_calibration,
    expected_calibration_error,
    fleiss_kappa,
    krippendorffs_alpha,
)
from agent_eval_harness.cli import main


@pytest.mark.parametrize("a,b,c,d", [cells for cells in product(range(3), repeat=4) if any(cells)])
def test_binary_kappa_from_contingency_table(a, b, c, d):
    n = a + b + c + d
    left = [0] * (a + b) + [1] * (c + d)
    right = [0] * a + [1] * b + [0] * c + [1] * d
    chance = Fraction((a + b) * (a + c) + (c + d) * (b + d), n * n)
    expected = (Fraction(a + d, n) - chance) / (1 - chance) if chance < 1 else 1
    assert cohens_kappa(left, right) == float(expected)


@pytest.mark.parametrize("order", list(permutations(["bad", "fair", "good", "great"])))
@pytest.mark.parametrize("weights,power", [("linear", 1), ("quadratic", 2)])
def test_weighted_kappa_against_all_cross_rater_pairs(order, weights, power):
    labels = sorted(order)
    a = [*labels, labels[0]]
    b = [*order, order[-1]]

    def distance(x, y):
        return abs(labels.index(x) - labels.index(y)) ** power

    chance_cost = sum(distance(x, y) for x in a for y in b)
    paired_cost = sum(distance(x, y) for x, y in zip(a, b, strict=True))
    assert cohens_kappa(a, b, weights) == pytest.approx(1 - len(a) * paired_cost / chance_cost)


@pytest.mark.parametrize("votes", list(combinations_with_replacement(range(4), 3)))
def test_fleiss_from_expanded_votes(votes):
    items = [[1] * v + [0] * (3 - v) for v in votes]
    observed = Fraction(sum(x == y for item in items for x, y in combinations(item, 2)), 9)
    p = Fraction(sum(votes), 9)
    chance = p**2 + (1 - p) ** 2
    expected = (observed - chance) / (1 - chance) if chance < 1 else 1
    assert fleiss_kappa([[v, 3 - v] for v in votes]) == float(expected)


@pytest.mark.parametrize("missing", list(combinations(range(9), 2)))
@pytest.mark.parametrize("level", ["nominal", "ordinal", "interval"])
def test_alpha_against_direct_coincidence_enumeration(missing, level):
    # Unequal category spacing distinguishes ordinal and interval disagreement.
    data = [[0, 2, 9], [0, 9, 2], [2, 9, 9]]
    for index in missing:
        data[index // 3][index % 3] = None
    columns = [[v for v in col if v is not None] for col in zip(*data, strict=True)]
    paired = [col for col in columns if len(col) >= 2]
    pool = sorted(v for col in paired for v in col)

    def delta(x, y):
        if level == "nominal":
            return int(x != y)
        if level == "interval":
            return (x - y) ** 2

        # Average the individual rank positions of tied values.
        def rank(v):
            indices = [i for i, value in enumerate(pool) if value == v]
            return Fraction(sum(indices), len(indices))

        return (rank(x) - rank(y)) ** 2

    obs = sum(
        Fraction(sum(delta(x, y) for x, y in permutations(col, 2)), len(col) - 1) for col in paired
    )
    exp = Fraction(sum(delta(x, y) for x, y in permutations(pool, 2)), len(pool) - 1)
    assert krippendorffs_alpha(data, level) == float(1 - obs / exp)


@pytest.mark.parametrize("bins", [1, 2, 4, 5, 10, 20, 50, 100])
def test_decimal_bin_edges_and_endpoints(bins):
    points = [i / bins for i in range(bins + 1)]
    result = expected_calibration_error(points, [1] * len(points), bins)
    assert [b.count for b in result.bins] == [1] * (bins - 1) + [2]
    assert result.bins[-1].mean_confidence == pytest.approx(1 - 0.5 / bins)
    assert result.ece == 0.5
    assert result.mce == (1 if bins > 1 else 0.5)
    assert result.brier_score == pytest.approx(sum((1 - p) ** 2 for p in points) / len(points))


def judgments(votes):
    lengths = {"A": 2, "B": 4, "C": 10, "D": 5}
    return [
        {
            "left": a,
            "right": b,
            "left_length": lengths[a],
            "right_length": lengths[b],
            "winner": winner,
        }
        for a, b, winner in votes
    ]


def reverse(votes):
    return [(b, a, "right" if w == "left" else "left") for a, b, w in votes]


@pytest.mark.parametrize("winners", list(product(("left", "right"), repeat=6)))
def test_four_candidate_tournaments(winners):
    votes = [(a, b, w) for (a, b), w in zip(combinations("ABCD", 2), winners, strict=True)]
    forward, swapped = judgments(votes), judgments(reverse(votes))
    report = audit_pairwise_bias(forward, swapped)
    outdegree = Counter(a if w == "left" else b for a, b, w in votes)
    # Every transitive triple has exactly one vertex beating both others.
    transitive = sum(comb(k, 2) for k in outdegree.values())
    assert (report.complete_triads, report.cyclic_triads) == (4, 4 - transitive)
    assert report.transitivity_violation_rate == 1 - transitive / 4
    assert report.position_bias_rate == 0 and report.swap_consistency_rate == 1
    rows = [*forward, *swapped]
    assert report.verbosity_correlation == pytest.approx(
        correlation(
            [v["left_length"] - v["right_length"] for v in rows],
            [v["winner"] == "left" for v in rows],
        )
    )


def test_tied_edge_and_incomplete_triads():
    forward = judgments([("A", "B", "left"), ("B", "C", "left"), ("C", "A", "left")])
    swapped = judgments([("B", "A", "right"), ("C", "B", "right"), ("A", "C", "left")])
    report = audit_pairwise_bias(forward, swapped)
    assert report.position_bias_rate == 1 / 3 and report.swap_consistency_rate == 2 / 3
    assert report.complete_triads == report.cyclic_triads == 0
    assert report.transitivity_violation_rate is None
    # Two more votes break the tie on the final edge.
    repeat = audit_pairwise_bias(
        forward + forward[-1:], swapped + [swapped[-1] | {"winner": "right"}]
    )
    assert repeat.transitivity_violation_rate == 1


@pytest.mark.parametrize("level", ["nominal", "ordinal", "interval"])
def test_single_class_and_unpairable_items(level):
    assert krippendorffs_alpha([[1, None], [1, 9]], level) == 1
    assert cohens_kappa([1], [1]) == 1
    with pytest.raises(ValueError):
        krippendorffs_alpha([[1, None], [None, 9]], level)


@pytest.mark.parametrize(
    "fn,args",
    [
        (cohens_kappa, ([], [])),
        (cohens_kappa, ([0], [1, 1])),
        (cohens_kappa, ([0], [1], "bad")),
        (cohens_kappa, ([0], ["1"], "linear")),
        (cohens_kappa, ([float("nan")], [0])),
        (fleiss_kappa, ([],)),
        (fleiss_kappa, ([[1, 1], [3, 0]],)),
        (fleiss_kappa, ([[-1, 3]],)),
        (fleiss_kappa, ([[1, 0]],)),
        (fleiss_kappa, ([[2], [1, 1]],)),
        (fleiss_kappa, ([[True, 2]],)),
        (krippendorffs_alpha, ([[0, 1], [1]],)),
        (krippendorffs_alpha, ([["0"], ["1"]], "interval")),
        (krippendorffs_alpha, ([[0], [1]], "bad")),
        (expected_calibration_error, ([], [])),
        (expected_calibration_error, ([1], [0, 1])),
        (expected_calibration_error, ([0.5], [2])),
        (expected_calibration_error, ([float("nan")], [0])),
        (expected_calibration_error, ([1.1], [1])),
        (expected_calibration_error, ([0.5], [0], 0)),
        (expected_calibration_error, ([0.5], [0], True)),
        (audit_pairwise_bias, ([], [])),
    ],
)
def test_invalid_metrics(fn, args):
    with pytest.raises(ValueError):
        fn(*args)


def sample():
    votes = [("A", "B", "left")]
    return {
        "rater_a": [0, 1],
        "rater_b": [0, 1],
        "confidences": [0.1, 0.9],
        "outcomes": [0, 1],
        "forward_judgments": judgments(votes),
        "swapped_judgments": judgments(reverse(votes)),
    }


def test_gate_boundaries_and_all_reasons():
    obj = sample()
    data = CalibrationInput.model_validate_json(json.dumps(obj))
    report = evaluate_calibration(data, CalibrationGateConfig(min_kappa=1, max_position_bias=0))
    assert report.passed and report.failure_reasons == () and report.calibration.ece == 0.1
    assert report.fleiss_kappa is None and report.krippendorffs_alpha is None
    assert report.pairwise.verbosity_correlation == -1
    obj.update(rater_b=[1, 0], outcomes=[1, 0])
    obj["swapped_judgments"][0]["winner"] = "left"
    fail = evaluate_calibration(CalibrationInput.model_validate_json(json.dumps(obj)))
    assert not fail.passed and fail.failure_reasons == ("min_kappa", "max_position_bias", "max_ece")
    assert fail.pairwise.verbosity_correlation is None


def test_cli_report_roundtrip(tmp_path, capsys):
    src, out, html = (tmp_path / name for name in ("judge", "audit", "page"))
    src.write_text(json.dumps(sample()), encoding="utf-8")
    args = ["calibrate-judge", "--input", str(src), "--out", str(out), "--max-ece", "0", "--json"]
    assert main(args) == 1
    assert capsys.readouterr().out.encode() == out.read_bytes()
    assert main(["report", "--calibration", str(out), "--out", str(html)]) == 0
    page = html.read_text(encoding="utf-8")
    assert "FAIL / Judge calibration" in page
    start = page.index("<svg", page.index("Calibration reliability diagram"))
    svg = ElementTree.fromstring(page[start : page.index("</svg>", start) + 6])
    assert [(c.attrib["x"], c.attrib["y"]) for c in svg.findall("rect")] == [
        ("86.000", "186.000"),
        ("326.000", "26.000"),
    ]
    assert main(["report", "--calibration", str(out), "--out", str(html), "--from-benchmark"]) == 2


@pytest.mark.parametrize(
    "field,value",
    [
        ("left", "C"),
        ("right", "D"),
        ("left_length", -1),
        ("right_length", 6),
        ("winner", "other"),
    ],
)
def test_invalid_swap_preserves_output(tmp_path, field, value):
    src, out = tmp_path / "input", tmp_path / "out"
    obj = sample()
    obj["swapped_judgments"][0][field] = value
    src.write_text(json.dumps(obj), encoding="utf-8")
    out.write_bytes(b"previous")
    assert main(["calibrate-judge", "--input", str(src), "--out", str(out)]) == 2
    assert out.read_bytes() == b"previous"
