"""Ordered JSONL evaluation snapshots and windowed regression checks."""

import math
import statistics
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import Field, field_validator

from ._core import Model, canonical, jsonl, write_text

Probability = Annotated[float, Field(ge=0, le=1)]


class EvalRunSnapshot(Model):
    run_id: str = Field(min_length=1)
    commit_sha: str = Field(min_length=1)
    timestamp_utc: str
    suite_sha256: str = Field(min_length=1)
    pass_rate: Probability
    pass_at_k: Probability | dict[int, Probability]
    pass_pow_k: Probability | dict[int, Probability]
    mean_score: float
    mean_cost_usd: float = Field(ge=0)
    mean_latency_ms: float = Field(ge=0)
    slice_scores: dict[str, float] = Field(default_factory=dict)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("timestamp_utc")
    @classmethod
    def _utc(cls, value: str) -> str:
        stamp = datetime.fromisoformat(value)
        if stamp.tzinfo is None:
            raise ValueError("timestamp_utc requires a timezone")
        return stamp.astimezone(UTC).isoformat().replace("+00:00", "Z")


class TrendAlert(Model):
    metric: str
    severity: Literal["warning", "error"]
    baseline_value: float
    current_value: float
    delta: float
    message: str


class TrendReport(Model):
    total_runs: int
    window_size: int
    latest_run_id: str | None
    alerts: tuple[TrendAlert, ...]
    rolling_mean_score: float | None
    score_slope_per_run: float
    passed: bool


@contextmanager
def _locked(path: Path, *, reading: bool = False) -> Iterator[None]:
    # A stable sibling inode serializes read/modify/replace across processes.
    with path.with_name(path.name + ".lock").open("rb" if reading else "a+b") as lock:
        lock.seek(0)
        if sys.platform == "win32":
            import msvcrt

            msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl

            fcntl.flock(lock, fcntl.LOCK_EX)
        yield
        # Closing the descriptor releases the lock even after an exception.


class EvalRunRegistry:
    def __init__(self, ledger_path: Path) -> None:
        self.ledger_path = ledger_path

    def _read(self) -> list[EvalRunSnapshot]:
        if not self.ledger_path.exists():
            return []
        records = []
        seen = set()
        for number, row in jsonl(self.ledger_path):
            try:
                run = EvalRunSnapshot.model_validate_json(canonical(row))
                if run.run_id in seen:
                    raise ValueError(f"duplicate run_id {run.run_id}")
            except ValueError as exc:
                raise ValueError(f"{self.ledger_path.name} line {number}: {exc}") from exc
            seen.add(run.run_id)
            records.append(run)
        return records

    def load_all(self) -> list[EvalRunSnapshot]:
        if not self.ledger_path.exists():
            return []
        # POSIX readers see either complete generation. Windows readers must
        # release their file handle before a writer can replace the ledger.
        if (
            sys.platform == "win32"
            and self.ledger_path.with_name(self.ledger_path.name + ".lock").exists()
        ):
            with _locked(self.ledger_path, reading=True):
                return self._read()
        return self._read()

    def append(self, snapshot: EvalRunSnapshot) -> EvalRunSnapshot:
        line = canonical(snapshot.model_dump(mode="json"))
        snapshot = EvalRunSnapshot.model_validate_json(line)
        self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
        with _locked(self.ledger_path):
            runs = self._read()
            if any(run.run_id == snapshot.run_id for run in runs):
                raise ValueError(f"duplicate run_id {snapshot.run_id}")
            previous = self.ledger_path.read_bytes().decode("utf-8-sig") if runs else ""
            if previous and not previous.endswith("\n"):
                previous += "\n"
            write_text(self.ledger_path, previous + line + "\n")
        return snapshot

    def evaluate_trend(
        self,
        *,
        window: int = 5,
        max_score_drop: float = 0.02,
        max_cost_increase_ratio: float = 0.20,
        max_latency_increase_ratio: float = 0.25,
        min_slice_floor: float | None = None,
    ) -> TrendReport:
        if type(window) is not int or window < 1:
            raise ValueError("window must be a positive integer")
        for limit in (max_score_drop, max_cost_increase_ratio, max_latency_increase_ratio):
            if not math.isfinite(limit) or limit < 0:
                raise ValueError("trend thresholds must be finite and nonnegative")
        if min_slice_floor is not None and not math.isfinite(min_slice_floor):
            raise ValueError("min_slice_floor must be finite")
        runs = self.load_all()
        history = runs[-window - 1 : -1]
        latest = runs[-1] if runs else None
        scores = [r.mean_score for r in runs[-window - 1 :]]
        baseline = statistics.mean(r.mean_score for r in history) if history else None
        slope = statistics.linear_regression(range(len(scores)), scores).slope if history else 0.0
        alerts = []

        def alert(
            metric: str,
            before: float,
            after: float,
            message: str,
            severity: Literal["warning", "error"] = "error",
        ) -> None:
            alerts.append(
                TrendAlert(
                    metric=metric,
                    severity=severity,
                    baseline_value=before,
                    current_value=after,
                    delta=after - before,
                    message=message,
                )
            )

        if latest and baseline is not None:
            if latest.mean_score < baseline - max_score_drop:
                alert(
                    "mean_score",
                    baseline,
                    latest.mean_score,
                    "Mean score fell below its rolling limit",
                )
            if len(scores) >= 3 and scores[-3] > scores[-2] > scores[-1]:
                alert(
                    "score_drift",
                    scores[-3],
                    scores[-1],
                    "Mean score declined across three runs",
                    "warning",
                )
            for metric, limit in (
                ("mean_cost_usd", max_cost_increase_ratio),
                ("mean_latency_ms", max_latency_increase_ratio),
            ):
                mean = statistics.mean(getattr(r, metric) for r in history)
                current = getattr(latest, metric)
                if current > mean * (1 + limit):
                    alert(metric, mean, current, "Increase exceeds the rolling ratio limit")
        if latest and min_slice_floor is not None:
            for name, value in sorted(latest.slice_scores.items()):
                if value < min_slice_floor:
                    alert("slice:" + name, min_slice_floor, value, "Slice score below floor")
        return TrendReport(
            total_runs=len(runs),
            window_size=len(history),
            latest_run_id=latest.run_id if latest else None,
            alerts=tuple(alerts),
            rolling_mean_score=baseline,
            score_slope_per_run=slope,
            passed=not alerts,
        )
