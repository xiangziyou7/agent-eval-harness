"""Detect overlap between a reference corpus and an evaluation split."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Annotated, Literal, Self, overload

from pydantic import AfterValidator, Field, StringConstraints, model_validator

from ._core import Model, canonical, sha256

ContaminationKind = Literal[
    "SPLIT_ID_COLLISION",
    "GROUP_LEAKAGE",
    "EXACT_TEXT_LEAK",
    "NGRAM_CONTAINMENT_LEAK",
    "VERBATIM_SPAN_LEAK",
    "TOOL_SEQUENCE_LEAK",
]

_Stripped = Annotated[str, AfterValidator(str.strip)]
_Name = Annotated[_Stripped, StringConstraints(min_length=1)]
_WORDS = re.compile(r"[^\W]+", flags=re.UNICODE)


class BenchmarkItem(Model):
    item_id: _Name
    prompt_text: _Stripped
    group_id: _Name | None = None
    tool_sequence: tuple[_Name, ...] = ()
    passed: bool | None = None

    @model_validator(mode="after")
    def _require_content(self) -> Self:
        if not (self.prompt_text or self.tool_sequence):
            raise ValueError("an item requires prompt text or a tool sequence")
        return self


class ContaminationPolicy(Model):
    ngram_size: int = Field(default=5, ge=1)
    min_ngram_containment: float = Field(default=0.5, gt=0.0, le=1.0)
    min_verbatim_span_tokens: int = Field(default=8, ge=1)
    tool_ngram_size: int = Field(default=3, ge=1)
    min_tool_containment: float = Field(default=0.6, gt=0.0, le=1.0)
    max_contaminated_fraction: float = Field(default=0.0, ge=0.0, le=1.0)
    max_allowed_inflation_pp: float | None = Field(default=None, ge=0.0)
    check_group_leakage: bool = True
    check_tool_sequences: bool = True


class ContaminationMatch(Model):
    eval_item_id: str
    reference_item_id: str
    kind: ContaminationKind
    score: float = Field(ge=0.0, le=1.0)
    matched_tokens: int = Field(ge=0)
    detail: str


class ContaminationReport(Model):
    passed: bool
    reference_count: int = Field(ge=0)
    eval_count: int = Field(ge=0)
    contaminated_eval_ids: tuple[str, ...]
    clean_eval_ids: tuple[str, ...]
    contaminated_fraction: float = Field(ge=0.0, le=1.0)
    raw_pass_rate: float | None = Field(ge=0.0, le=1.0)
    clean_pass_rate: float | None = Field(ge=0.0, le=1.0)
    contamination_inflation_pp: float | None
    matches: tuple[ContaminationMatch, ...]
    policy_sha256: str
    report_sha256: str

    @model_validator(mode="after")
    def _validate_partition(self) -> Self:
        ids = self.contaminated_eval_ids + self.clean_eval_ids
        if len(ids) != self.eval_count or len(set(ids)) != self.eval_count:
            raise ValueError("clean and contaminated IDs must partition the evaluation split")
        return self


def normalize_text(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", text)
    visible = "".join(ch for ch in normalized if unicodedata.category(ch) != "Cf")
    return " ".join(visible.casefold().split())


def tokenize_canonical(text: str) -> tuple[str, ...]:
    return tuple(_WORDS.findall(normalize_text(text)))


@dataclass(slots=True)
class _State:
    length: int
    link: int
    edges: dict[str, int]


class _SpanIndex:
    """Suffix automaton for the contiguous token sequences of one reference."""

    def __init__(self, tokens: tuple[str, ...]) -> None:
        states = self.states = [_State(0, -1, {})]
        last = 0
        for token in tokens:
            current = len(states)
            states.append(_State(states[last].length + 1, 0, {}))
            parent = last
            last = current
            while parent >= 0 and token not in states[parent].edges:
                states[parent].edges[token] = current
                parent = states[parent].link
            if parent < 0:
                continue
            target = states[parent].edges[token]
            length = states[parent].length + 1
            if states[target].length == length:
                states[current].link = target
                continue
            # Split suffixes reaching target to give the shorter ones their own link.
            clone = len(states)
            states.append(_State(length, states[target].link, states[target].edges.copy()))
            states[current].link = states[target].link = clone
            while parent >= 0 and states[parent].edges.get(token) == target:
                states[parent].edges[token] = clone
                parent = states[parent].link

    def longest_span(self, tokens: tuple[str, ...]) -> int:
        state = length = best = 0
        for token in tokens:
            while state and token not in self.states[state].edges:
                state = self.states[state].link
                length = self.states[state].length
            target = self.states[state].edges.get(token)
            if target is None:
                length = 0
            else:
                state = target
                length += 1
                best = max(best, length)
        return best


def _ngrams(tokens: tuple[str, ...], size: int) -> set[tuple[str, ...]]:
    return {tokens[start : start + size] for start in range(len(tokens) - size + 1)}


@dataclass(slots=True)
class _Features:
    item: BenchmarkItem
    digest: str | None
    tokens: tuple[str, ...]
    grams: set[tuple[str, ...]]
    tool_grams: set[tuple[str, ...]]
    normalized_tool_grams: set[tuple[str, ...]]

    @classmethod
    def from_item(cls, item: BenchmarkItem, policy: ContaminationPolicy) -> Self:
        prompt = normalize_text(item.prompt_text)
        tokens = tuple(_WORDS.findall(prompt))
        tools = (
            _ngrams(item.tool_sequence, policy.tool_ngram_size)
            if policy.check_tool_sequences
            else set()
        )
        return cls(
            item,
            sha256(prompt) if prompt else None,
            tokens,
            _ngrams(tokens, policy.ngram_size),
            tools,
            _ngrams(
                tuple(normalize_text(name) for name in item.tool_sequence), policy.tool_ngram_size
            )
            if prompt and tools
            else set(),
        )


def _pair_matches(
    ev: _Features, ref: _Features, index: _SpanIndex | None, policy: ContaminationPolicy
) -> Iterable[ContaminationMatch]:
    def match(kind: ContaminationKind, score: float, count: int, detail: str) -> ContaminationMatch:
        return ContaminationMatch(
            eval_item_id=ev.item.item_id,
            reference_item_id=ref.item.item_id,
            kind=kind,
            score=score,
            matched_tokens=count,
            detail=detail,
        )

    if ev.item.item_id == ref.item.item_id:
        yield match("SPLIT_ID_COLLISION", 1.0, 0, "Identical item IDs across splits")
    if (
        policy.check_group_leakage
        and ev.item.group_id is not None
        and ev.item.group_id == ref.item.group_id
    ):
        yield match("GROUP_LEAKAGE", 1.0, 0, "Identical group IDs across splits")
    if ev.digest is not None and ev.digest == ref.digest:
        yield match("EXACT_TEXT_LEAK", 1.0, len(ev.tokens), "Identical normalized prompt digest")
    if ev.grams:
        overlap = len(ev.grams & ref.grams)
        score = overlap / len(ev.grams)
        if score >= policy.min_ngram_containment:
            yield match("NGRAM_CONTAINMENT_LEAK", score, overlap, "Shared distinct prompt n-grams")
    if index is not None and len(ev.tokens) >= policy.min_verbatim_span_tokens:
        span = index.longest_span(ev.tokens)
        if span >= policy.min_verbatim_span_tokens:
            yield match("VERBATIM_SPAN_LEAK", span / len(ev.tokens), span, "Contiguous token span")
    # Standalone tool traces carry case-sensitive identifiers.
    ev_tools, ref_tools = ev.tool_grams, ref.tool_grams
    if ev.digest is not None and ref.digest is not None:
        ev_tools, ref_tools = ev.normalized_tool_grams, ref.normalized_tool_grams
    if ev_tools:
        overlap = len(ev_tools & ref_tools)
        score = overlap / len(ev_tools)
        if score >= policy.min_tool_containment:
            yield match("TOOL_SEQUENCE_LEAK", score, overlap, "Shared distinct tool n-grams")


def _unique_items(items: Iterable[BenchmarkItem], split: str) -> list[BenchmarkItem]:
    rows = list(items)
    if len({row.item_id for row in rows}) != len(rows):
        raise ValueError(f"duplicate item_id within {split}")
    return rows


def _pass_rate(items: Iterable[BenchmarkItem]) -> float | None:
    known = [item.passed for item in items if item.passed is not None]
    return sum(known) / len(known) if known else None


def audit_contamination(
    reference_items: Iterable[BenchmarkItem],
    eval_items: Iterable[BenchmarkItem],
    policy: ContaminationPolicy | None = None,
) -> ContaminationReport:
    """Measure all supported kinds of cross-split overlap and apply the policy."""
    policy = policy or ContaminationPolicy()
    references = _unique_items(reference_items, "reference_items")
    evaluation = _unique_items(eval_items, "eval_items")
    features = [_Features.from_item(item, policy) for item in evaluation]
    matches: list[ContaminationMatch] = []
    for item in references:
        ref = _Features.from_item(item, policy)
        index = (
            _SpanIndex(ref.tokens) if len(ref.tokens) >= policy.min_verbatim_span_tokens else None
        )
        for ev in features:
            matches.extend(_pair_matches(ev, ref, index, policy))
    matches.sort(key=lambda m: (m.eval_item_id, m.reference_item_id, m.kind))
    contaminated = {match.eval_item_id for match in matches}
    clean = [row for row in evaluation if row.item_id not in contaminated]
    fraction = len(contaminated) / len(evaluation) if evaluation else 0.0
    raw_rate = _pass_rate(evaluation)
    clean_rate = _pass_rate(clean)
    inflation = (
        round((raw_rate - clean_rate) * 100.0, 6)
        if raw_rate is not None and clean_rate is not None
        else None
    )
    report = ContaminationReport(
        passed=fraction <= policy.max_contaminated_fraction
        and (
            policy.max_allowed_inflation_pp is None
            or inflation is None
            or inflation <= policy.max_allowed_inflation_pp
        ),
        reference_count=len(references),
        eval_count=len(evaluation),
        contaminated_eval_ids=tuple(sorted(contaminated)),
        clean_eval_ids=tuple(sorted(row.item_id for row in clean)),
        contaminated_fraction=fraction,
        raw_pass_rate=raw_rate,
        clean_pass_rate=clean_rate,
        contamination_inflation_pp=inflation,
        matches=tuple(matches),
        policy_sha256=sha256(canonical(policy.model_dump(mode="json"))),
        report_sha256="",
    )
    digest = sha256(canonical(report.model_dump(mode="json", exclude={"report_sha256"})))
    return report.model_copy(update={"report_sha256": digest})


@overload
def verify_contamination_report(
    report: object,
    reference_items: Iterable[BenchmarkItem],
    eval_items: Iterable[BenchmarkItem],
    policy: ContaminationPolicy | None = None,
) -> tuple[bool, tuple[str, ...]]: ...


@overload
def verify_contamination_report(
    references: Iterable[BenchmarkItem],
    evaluation: Iterable[BenchmarkItem],
    supplied: object,
    /,
    policy: ContaminationPolicy | None = None,
) -> tuple[bool, tuple[str, ...]]: ...


def verify_contamination_report(
    report: object,
    reference_items: Iterable[BenchmarkItem],
    eval_items: object,
    policy: ContaminationPolicy | None = None,
) -> tuple[bool, tuple[str, ...]]:
    """Recompute the evidence. Positional callers may supply the report first or last."""
    try:
        if isinstance(eval_items, (ContaminationReport, Mapping)) and not isinstance(
            report, (ContaminationReport, Mapping)
        ):
            if not isinstance(report, Iterable):
                return False, ("expected reference items",)
            return verify_contamination_report(eval_items, report, reference_items, policy)
        if isinstance(report, ContaminationReport):
            report = report.model_dump(mode="python", warnings="error")
        if not isinstance(report, Mapping):
            return False, ("expected a contamination report object",)
        if not isinstance(eval_items, Iterable):
            return False, ("expected evaluation items",)
        wire = canonical(dict(report))
        ContaminationReport.model_validate_json(wire)
        expected = audit_contamination(reference_items, eval_items, policy)
        if wire != canonical(expected.model_dump(mode="json")):
            return False, ("report differs from the recomputed audit",)
    except (AttributeError, TypeError, ValueError, OverflowError, RecursionError) as exc:
        return False, (str(exc),)
    return True, ()
