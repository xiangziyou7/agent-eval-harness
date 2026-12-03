"""Compare tool decisions, outcomes and final assistant text in execution order."""

from collections.abc import Iterator, Sequence
from difflib import SequenceMatcher
from itertools import zip_longest
from typing import Literal

from ._core import Model, canonical, sha256
from .trajectory import ToolCall, Trajectory, Turn, _chars

DivergenceKind = Literal[
    "tool_choice_drift",
    "argument_drift",
    "extra_tool_call",
    "missing_tool_call",
    "tool_error_divergence",
    "output_drift",
    "turn_count_mismatch",
]


class StepDivergence(Model):
    turn_index: int
    kind: DivergenceKind
    tool_name_baseline: str | None = None
    tool_name_candidate: str | None = None
    summary: str
    baseline_digest: str | None = None
    candidate_digest: str | None = None
    changed_keys: tuple[str, ...] = ()


class TrajectoryDiffReport(Model):
    baseline_id: str
    candidate_id: str
    identical: bool
    first_divergence: StepDivergence | None
    divergences: tuple[StepDivergence, ...]
    baseline_tool_calls: int
    candidate_tool_calls: int
    baseline_chars: int
    candidate_chars: int
    char_delta: int


def _align(
    left: Sequence[tuple[str, str]], right: Sequence[tuple[str, str]]
) -> Iterator[tuple[int | None, int | None]]:
    """Anchor unchanged runs, then match roles or tool names inside changed runs."""
    for tag, a, b, c, d in SequenceMatcher(None, left, right, autojunk=False).get_opcodes():
        if tag == "replace":
            names = SequenceMatcher(
                None, [k for k, _ in left[a:b]], [k for k, _ in right[c:d]], autojunk=False
            )
            for _, i, j, k, m in names.get_opcodes():
                yield from zip_longest(range(a + i, a + j), range(c + k, c + m))
        else:
            yield from zip_longest(range(a, b), range(c, d))


def _turn_key(turn: Turn) -> tuple[str, str]:
    return turn.role, canonical(
        [
            turn.content,
            [(c.name, c.arguments) for c in turn.tool_calls],
            [(r.content, r.is_error) for r in turn.tool_results],
        ]
    )


def _outcomes(t: Trajectory) -> dict[str, tuple[int, bool]]:
    return {r.call_id: (i, r.is_error) for i, turn in enumerate(t.turns) for r in turn.tool_results}


def _final(t: Trajectory) -> tuple[int, str | None]:
    for i in reversed(range(len(t.turns))):
        turn = t.turns[i]
        if turn.role == "assistant" and (turn.content or not turn.tool_calls):
            return i, turn.content
    return 0, None


def _compare_calls(
    left: Sequence[ToolCall],
    right: Sequence[ToolCall],
    a_index: int,
    index: int,
    before: dict[str, tuple[int, bool]],
    after: dict[str, tuple[int, bool]],
) -> list[StepDivergence]:
    changes: list[StepDivergence] = []
    for ai, bi in _align(
        [(c.name, canonical(c.arguments)) for c in left],
        [(c.name, canonical(c.arguments)) for c in right],
    ):
        if ai is None:
            assert bi is not None
            call = right[bi]
            changes.append(
                StepDivergence(
                    turn_index=index,
                    kind="extra_tool_call",
                    tool_name_candidate=call.name,
                    summary="Candidate added a call",
                )
            )
            continue
        a = left[ai]
        if bi is None:
            changes.append(
                StepDivergence(
                    turn_index=a_index,
                    kind="missing_tool_call",
                    tool_name_baseline=a.name,
                    summary="Candidate omitted a call",
                )
            )
            continue
        b = right[bi]
        if a.name != b.name:
            changes.append(
                StepDivergence(
                    turn_index=index,
                    kind="tool_choice_drift",
                    tool_name_baseline=a.name,
                    tool_name_candidate=b.name,
                    summary="Selected tool changed",
                )
            )
        a_digest, b_digest = sha256(canonical(a.arguments)), sha256(canonical(b.arguments))
        if a_digest != b_digest or a.malformed_arguments != b.malformed_arguments:
            keys = tuple(
                sorted(
                    k
                    for k in a.arguments.keys() | b.arguments.keys()
                    if k not in a.arguments
                    or k not in b.arguments
                    or canonical(a.arguments[k]) != canonical(b.arguments[k])
                )
            )
            changes.append(
                StepDivergence(
                    turn_index=index,
                    kind="argument_drift",
                    tool_name_baseline=a.name,
                    tool_name_candidate=b.name,
                    baseline_digest=a_digest,
                    candidate_digest=b_digest,
                    changed_keys=keys,
                    summary="Call arguments changed",
                )
            )
        old, new = before.get(a.call_id), after.get(b.call_id)
        if old is not None and new is not None and old[1] != new[1]:
            changes.append(
                StepDivergence(
                    turn_index=new[0],
                    kind="tool_error_divergence",
                    tool_name_baseline=a.name,
                    tool_name_candidate=b.name,
                    summary=f"Tool error flag changed from {old[1]} to {new[1]}",
                )
            )
    return changes


def diff_trajectories(baseline: Trajectory, candidate: Trajectory) -> TrajectoryDiffReport:
    before, after = _outcomes(baseline), _outcomes(candidate)
    changes = []
    left, right = baseline.turns, candidate.turns
    count_index = None
    for ai, bi in _align(list(map(_turn_key, left)), list(map(_turn_key, right))):
        if count_index is None and (ai is None or bi is None):
            count_index = bi if ai is None else ai
        changes.extend(
            _compare_calls(
                left[ai].tool_calls if ai is not None else (),
                right[bi].tool_calls if bi is not None else (),
                ai or 0,
                bi or 0,
                before,
                after,
            )
        )
    old_index, old_text = _final(baseline)
    new_index, new_text = _final(candidate)
    if old_text != new_text:
        changes.append(
            StepDivergence(
                turn_index=old_index if new_text is None else new_index,
                kind="output_drift",
                summary="Final assistant output changed",
                baseline_digest=None if old_text is None else sha256(old_text),
                candidate_digest=None if new_text is None else sha256(new_text),
            )
        )
    if len(left) != len(right):
        assert count_index is not None
        changes.append(
            StepDivergence(
                turn_index=count_index,
                kind="turn_count_mismatch",
                summary=f"{len(left)} baseline turns, {len(right)} candidate turns",
            )
        )
    changes.sort(key=lambda d: d.turn_index)
    ac, bc = sum(map(_chars, baseline.turns)), sum(map(_chars, candidate.turns))
    return TrajectoryDiffReport(
        baseline_id=baseline.trajectory_id,
        candidate_id=candidate.trajectory_id,
        identical=not changes,
        first_divergence=changes[0] if changes else None,
        divergences=tuple(changes),
        baseline_tool_calls=sum(len(t.tool_calls) for t in left),
        candidate_tool_calls=sum(len(t.tool_calls) for t in right),
        baseline_chars=ac,
        candidate_chars=bc,
        char_delta=bc - ac,
    )


def diff_trajectory_pairs(
    baselines: Sequence[Trajectory], candidates: Sequence[Trajectory]
) -> tuple[TrajectoryDiffReport, ...]:
    left = {t.trajectory_id: t for t in baselines}
    right = {t.trajectory_id: t for t in candidates}
    if len(left) != len(baselines) or len(right) != len(candidates):
        raise ValueError("duplicate trajectory IDs")
    if left.keys() != right.keys():
        raise ValueError("baseline and candidate trajectory IDs must match")
    return tuple(diff_trajectories(left[k], right[k]) for k in sorted(left))
