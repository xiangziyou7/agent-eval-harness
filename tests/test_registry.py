import json
from concurrent.futures import ThreadPoolExecutor
from statistics import mean

import pytest

from agent_eval_harness import EvalRunRegistry, EvalRunSnapshot
from agent_eval_harness._core import canonical


def snapshot(index, score=0.9, **updates):
    fields = {
        "run_id": f"run-{index}",
        "commit_sha": "0" * 40,
        "timestamp_utc": "2026-01-01T01:00:00+01:00",
        "suite_sha256": "a" * 64,
        "pass_rate": 0.9,
        "pass_at_k": {1: 0.9, 3: 0.99},
        "pass_pow_k": {1: 0.9},
        "mean_score": score,
        "mean_cost_usd": 0.5,
        "mean_latency_ms": 100,
        "metadata": {"z": 0, "a": 1},
    }
    return EvalRunSnapshot.model_validate(fields | updates)


def test_append_load_and_duplicate(tmp_path):
    registry = EvalRunRegistry(tmp_path / "nested" / "runs")
    first = snapshot(1)
    assert registry.append(first) == first
    original = registry.ledger_path.read_bytes()
    assert original == (canonical(first.model_dump(mode="json")) + "\n").encode()
    with pytest.raises(ValueError, match="duplicate run_id"):
        registry.append(snapshot(1, 0.3))
    assert registry.ledger_path.read_bytes() == original
    registry.ledger_path.write_bytes(original.rstrip())  # Imported ledger without final newline
    registry.append(snapshot(2))
    assert EvalRunRegistry(registry.ledger_path).load_all() == [first, snapshot(2)]
    assert first.timestamp_utc == "2026-01-01T00:00:00Z"


@pytest.mark.parametrize("window", [1, 2, 3, 5, 12])
@pytest.mark.parametrize("count", [0, 1, 2, 3, 6])
def test_baseline_and_ols(tmp_path, window, count):
    registry = EvalRunRegistry(tmp_path / "runs")
    scores = [i / 8 for i in range(count)]
    for i, value in enumerate(scores):
        registry.append(snapshot(i, value))
    report = registry.evaluate_trend(window=window)
    history = scores[-window - 1 : -1]
    assert report.window_size == len(history) and report.total_runs == count
    assert report.rolling_mean_score == (mean(history) if history else None)
    assert report.score_slope_per_run == pytest.approx(0.125 if history else 0)
    assert report.latest_run_id == (f"run-{count - 1}" if count else None)
    assert report.passed and not report.alerts


@pytest.mark.parametrize(
    "scores,metrics",
    [
        ([0.9, 0.9, 0.7], {"mean_score"}),
        ([0.9, 0.895, 0.89], {"score_drift"}),
        ([0.9, 0.7, 0.69], {"mean_score", "score_drift"}),
        ([0.9, 0.895, 0.895], set()),
        ([0.9, 0.895, 0.89, 0.91], set()),
        ([0.9, 0.89], set()),
    ],
)
def test_score_gate(tmp_path, scores, metrics):
    registry = EvalRunRegistry(tmp_path / "runs")
    for i, s in enumerate(scores):
        registry.append(snapshot(i, s))
    report = registry.evaluate_trend()
    assert {a.metric for a in report.alerts} == metrics and report.passed == (not metrics)
    for a in report.alerts:
        assert a.delta == pytest.approx(a.current_value - a.baseline_value) and a.delta < 0


@pytest.mark.parametrize("metric,ratio", [("mean_cost_usd", 0.20), ("mean_latency_ms", 0.25)])
@pytest.mark.parametrize("start", [0, 4, 10])
@pytest.mark.parametrize("offset", [-0.01, 0, 0.01])
def test_resource_limits(tmp_path, metric, ratio, start, offset):
    registry = EvalRunRegistry(tmp_path / "runs")
    current = max(0, start * (1 + ratio) + offset)
    registry.append(snapshot(0, **{metric: start}))
    registry.append(snapshot(1, **{metric: current}))
    report = registry.evaluate_trend()
    assert [a.metric for a in report.alerts] == ([metric] if offset > 0 else [])
    if report.alerts:
        assert (
            report.alerts[0].baseline_value == start and report.alerts[0].current_value == current
        )


def test_slice_floor_applies_to_latest_first_run(tmp_path):
    registry = EvalRunRegistry(tmp_path / "runs")
    registry.append(snapshot(0, slice_scores={"tail": 0.59, "common": 0.9, "edge": 0.6}))
    report = registry.evaluate_trend(min_slice_floor=0.6)
    (a,) = report.alerts
    assert not report.passed and (a.metric, a.baseline_value, a.current_value) == (
        "slice:tail",
        0.6,
        0.59,
    )


@pytest.mark.parametrize(
    "key,bad",
    [
        ("window", 0),
        ("window", -2),
        ("window", True),
        ("window", 3.5),
        ("max_score_drop", -1),
        ("max_score_drop", float("nan")),
        ("max_cost_increase_ratio", -1),
        ("max_latency_increase_ratio", float("inf")),
        ("min_slice_floor", float("nan")),
    ],
)
def test_invalid_configuration_even_with_empty_history(tmp_path, key, bad):
    with pytest.raises(ValueError):
        EvalRunRegistry(tmp_path / "runs").evaluate_trend(**{key: bad})


@pytest.mark.parametrize("tail", ["[]", "{", "{}", "duplicate"])
def test_bad_history_cannot_be_overwritten(tmp_path, tail):
    path = tmp_path / "runs"
    row = json.dumps(snapshot(0).model_dump(mode="json"))
    path.write_text(row + "\n" + (row if tail == "duplicate" else tail))
    original = path.read_bytes()
    with pytest.raises(ValueError, match="line 2"):
        EvalRunRegistry(path).append(snapshot(1))
    assert path.read_bytes() == original


def test_independent_concurrent_writers(tmp_path):
    path = tmp_path / "runs"

    def append(i):
        try:
            EvalRunRegistry(path).append(snapshot(i))
        except ValueError as exc:
            assert "duplicate run_id" in str(exc)
            return False
        return True

    with ThreadPoolExecutor(3) as pool:
        assert sum(pool.map(append, [1, 1, 2, 2, 3, 4])) == 4
    assert {r.run_id for r in EvalRunRegistry(path).load_all()} == {
        "run-1",
        "run-2",
        "run-3",
        "run-4",
    }
