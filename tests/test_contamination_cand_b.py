"""Black-box tests for cross-split contamination detection and report verification."""

import hashlib
import json
import math
from itertools import permutations, product
from time import perf_counter
from typing import get_args

import pytest

from agent_eval_harness.contamination import (
    BenchmarkItem,
    ContaminationKind,
    ContaminationMatch,
    ContaminationPolicy,
    ContaminationReport,
    audit_contamination,
    normalize_text,
    tokenize_canonical,
    verify_contamination_report,
)


def item(key, text, **kwargs):
    return BenchmarkItem(item_id=key, prompt_text=text, **kwargs)


def pair(ref, ev, **options):
    return audit_contamination(
        reference_items=[ref], eval_items=[ev], policy=ContaminationPolicy(**options)
    ).matches


def evidence(matches, kind):
    return [(m.matched_tokens, m.score) for m in matches if m.kind == kind]


def digest(payload):
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@pytest.fixture
def audit():
    hits = item("same", "one two three four five six seven eight", group_id="shared", passed=True)
    refs = (hits, item("other", "elsewhere"))
    evs = (hits, item("clean", "independent", passed=False))
    policy = ContaminationPolicy(max_contaminated_fraction=0.5, max_allowed_inflation_pp=49)
    report = audit_contamination(reference_items=refs, eval_items=evs, policy=policy)
    return refs, evs, policy, report


def verify(report, refs, evs, policy):
    return verify_contamination_report(
        report=report, reference_items=refs, eval_items=evs, policy=policy
    )


def assert_rejected(result):
    ok, reasons = result
    assert ok is False
    assert isinstance(reasons, tuple) and reasons
    assert all(isinstance(reason, str) and reason for reason in reasons)


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("  \r\nOne\u2003 \tTwo\x85", "one two"),
        ("Ａ①ﬀ", "a1ff"),
        ("Straße", "strasse"),
        ("e\u0301", "é"),
        ("가", "가"),
        ("\u212a", "k"),
        ("中文，標點。", "中文,標點。"),
        ("a—b!", "a—b!"),
        ("  ", ""),
    ],
)
def test_normalize_unicode_and_whitespace(source, expected):
    assert normalize_text(source) == expected


@pytest.mark.parametrize(
    "character", ["\u00ad", "\u200b", "\u200c", "\u200d", "\u202e", "\u2067", "\ufeff"]
)
def test_format_controls_are_deleted_without_token_breaks(character):
    assert normalize_text(f"A{character}B") == "ab"
    assert tokenize_canonical(f"A{character}B") == ("ab",)


def test_nfkc_precedes_format_removal():
    # The format character blocks composition during the initial normalization.
    assert normalize_text("A\u200b\u030a") == "a\u030a"


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("ＡＩ_２—C++", ("ai_2", "c")),
        ("机器学习、模型３", ("机器学习", "模型3")),
        ("A.B/C+D", ("a", "b", "c", "d")),
        ("İ", ("i",)),
        ("_ __", ("_", "__")),
        ("…!?\u202d", ()),
    ],
)
def test_tokenize_unicode_word_runs(source, expected):
    assert tokenize_canonical(source) == expected


def test_item_strips_each_field():
    row = item(" id ", " Foo  Bar ", group_id=" group ", tool_sequence=(" A ", " b\t"))
    assert (row.item_id, row.prompt_text, row.group_id, row.tool_sequence) == (
        "id",
        "Foo  Bar",
        "group",
        ("A", "b"),
    )


def test_prompt_only_item_defaults():
    row = item("i", "x")
    assert row.tool_sequence == () and row.passed is None and row.group_id is None


@pytest.mark.parametrize("prompt", ["", " \t\r\n"])
def test_tool_only_item(prompt):
    row = item("i", prompt, tool_sequence=("tool",))
    assert row.prompt_text == "" and row.tool_sequence == ("tool",)


@pytest.mark.parametrize("prompt", ["", " \t", "\u3000"])
def test_both_content_channels_empty(prompt):
    with pytest.raises(ValueError):
        item("i", prompt)


@pytest.mark.parametrize("bad", ["", " ", "\n\u3000"])
def test_blank_item_ids(bad):
    with pytest.raises(ValueError):
        item(bad, "p")


@pytest.mark.parametrize("bad", ["", " ", "\n\u3000"])
def test_blank_group_ids(bad):
    with pytest.raises(ValueError):
        item("i", "p", group_id=bad)


@pytest.mark.parametrize("bad", [("",), ("good", " \t"), (1,), ("ok", None)])
def test_invalid_tool_elements(bad):
    with pytest.raises(ValueError):
        item("i", "p", tool_sequence=bad)


@pytest.mark.parametrize("value", [0, 1, "true", "False"])
def test_outcomes_are_strict_booleans(value):
    with pytest.raises(ValueError):
        item("i", "p", passed=value)


def test_policy_defaults():
    assert ContaminationPolicy().model_dump() == {
        "ngram_size": 5,
        "min_ngram_containment": 0.5,
        "min_verbatim_span_tokens": 8,
        "tool_ngram_size": 3,
        "min_tool_containment": 0.6,
        "max_contaminated_fraction": 0.0,
        "max_allowed_inflation_pp": None,
        "check_group_leakage": True,
        "check_tool_sequences": True,
    }


@pytest.mark.parametrize("field", ["ngram_size", "tool_ngram_size", "min_verbatim_span_tokens"])
@pytest.mark.parametrize("value", [0, -1, True, 2.5, "3"])
def test_policy_token_counts_are_positive_integers(field, value):
    with pytest.raises(ValueError):
        ContaminationPolicy(**{field: value})


@pytest.mark.parametrize("field", ["min_ngram_containment", "min_tool_containment"])
@pytest.mark.parametrize("value", [0, -0.5, 1.00001, True, math.nan, math.inf])
def test_policy_containment_bounds(field, value):
    with pytest.raises(ValueError):
        ContaminationPolicy(**{field: value})


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("max_contaminated_fraction", -0.1),
        ("max_contaminated_fraction", 1.1),
        ("max_contaminated_fraction", False),
        ("max_allowed_inflation_pp", -0.1),
        ("max_allowed_inflation_pp", True),
        ("max_allowed_inflation_pp", math.inf),
        ("check_group_leakage", 0),
        ("check_tool_sequences", 1),
    ],
)
def test_policy_gate_and_switch_types(field, value):
    with pytest.raises(ValueError):
        ContaminationPolicy(**{field: value})


def test_extra_fields_are_rejected():
    with pytest.raises(ValueError):
        item("i", "p", extra_field="x")
    with pytest.raises(ValueError):
        ContaminationPolicy(unused=0)


@pytest.mark.parametrize("which", ["reference", "evaluation"])
def test_duplicate_ids_rejected_after_stripping(which):
    rows = [item("a", "p"), item(" a ", "q")]
    refs, evs = (rows, []) if which == "reference" else ([], rows)
    with pytest.raises(ValueError):
        audit_contamination(reference_items=refs, eval_items=evs)


def test_all_six_kinds_for_one_pair():
    row = item(
        "id", "one two three four five six seven eight", group_id="g", tool_sequence=("a", "b", "c")
    )
    matches = pair(row, row)
    expected = {
        "SPLIT_ID_COLLISION": 0,
        "GROUP_LEAKAGE": 0,
        "EXACT_TEXT_LEAK": 8,
        "NGRAM_CONTAINMENT_LEAK": 4,
        "VERBATIM_SPAN_LEAK": 8,
        "TOOL_SEQUENCE_LEAK": 1,
    }
    assert set(get_args(ContaminationKind)) == expected.keys()
    assert [m.kind for m in matches] == sorted(expected)
    assert [(m.eval_item_id, m.reference_item_id, m.score, m.matched_tokens) for m in matches] == [
        ("id", "id", 1.0, expected[kind]) for kind in sorted(expected)
    ]


def test_split_id_collision_is_independent_of_content():
    matches = pair(item("same", "left"), item("same", "right"))
    assert [(m.kind, m.matched_tokens, m.score) for m in matches] == [
        ("SPLIT_ID_COLLISION", 0, 1.0)
    ]


@pytest.mark.parametrize(("ref_group", "ev_group"), [(None, None), (None, "g"), ("G", "g")])
def test_group_requires_equal_defined_ids(ref_group, ev_group):
    assert not pair(item("r", "p", group_id=ref_group), item("e", "q", group_id=ev_group))


def test_group_switch_only_disables_group_rule():
    row = item("id", "short", group_id="g")
    matches = pair(row, row, check_group_leakage=False)
    assert [m.kind for m in matches] == ["EXACT_TEXT_LEAK", "SPLIT_ID_COLLISION"]


def test_exact_text_uses_normalized_prompt_digest():
    matches = pair(item("r", "Straße Ｋ"), item("e", "STRAS\u200bSE\n k"))
    assert evidence(matches, "EXACT_TEXT_LEAK") == [(2, 1.0)]


def test_punctuation_changes_exact_match_but_preserves_token_span():
    matches = pair(item("r", "a.b!"), item("e", "a b"), min_verbatim_span_tokens=2)
    assert [(m.kind, m.matched_tokens, m.score) for m in matches] == [
        ("VERBATIM_SPAN_LEAK", 2, 1.0)
    ]


def test_nonempty_punctuation_only_exact_text_has_zero_tokens():
    matches = pair(item("r", "!!!"), item("e", "!!!"), ngram_size=1, min_verbatim_span_tokens=1)
    assert [(m.kind, m.matched_tokens) for m in matches] == [("EXACT_TEXT_LEAK", 0)]


def test_format_only_prompts_never_leak_empty_text():
    assert not pair(item("r", "\u200d"), item("e", "\ufeff"))


def test_distinct_ngrams_and_asymmetric_denominator():
    short = item("s", "a a a a a b")
    long = item("l", "a a a x y")
    assert evidence(pair(long, short, ngram_size=2), "NGRAM_CONTAINMENT_LEAK") == [(1, 0.5)]
    assert not evidence(pair(short, long, ngram_size=2), "NGRAM_CONTAINMENT_LEAK")


def test_ngram_threshold_one_float_above_boundary():
    matches = pair(
        item("r", "x"), item("e", "x y"), ngram_size=1, min_ngram_containment=math.nextafter(0.5, 1)
    )
    assert not evidence(matches, "NGRAM_CONTAINMENT_LEAK")


@pytest.mark.parametrize(("ref_text", "ev_text"), [("a", "a b"), ("a b", "a"), ("a", "a")])
def test_no_partial_ngrams_when_split_too_short(ref_text, ev_text):
    matches = pair(item("r", ref_text), item("e", ev_text), ngram_size=2)
    assert not evidence(matches, "NGRAM_CONTAINMENT_LEAK")


@pytest.mark.parametrize(("minimum", "expected"), [(2, [(3, 0.6)]), (3, [(3, 0.6)]), (4, [])])
def test_span_is_longest_contiguous_run(minimum, expected):
    matches = pair(
        item("r", "a b c gap d e"), item("e", "a b c d e"), min_verbatim_span_tokens=minimum
    )
    assert evidence(matches, "VERBATIM_SPAN_LEAK") == expected


def test_verbatim_spans_agree_with_exhaustive_substring_oracle():
    words = list(product(("a", "b"), repeat=4))
    rows = [item("".join(word), " ".join(word)) for word in words]
    report = audit_contamination(
        reference_items=rows,
        eval_items=rows,
        policy=ContaminationPolicy(min_verbatim_span_tokens=1),
    )
    actual = {
        (m.reference_item_id, m.eval_item_id): m.matched_tokens
        for m in report.matches
        if m.kind == "VERBATIM_SPAN_LEAK"
    }
    for ref, ev in product(words, repeat=2):
        lengths = [
            length
            for start in range(len(ref))
            for pos in range(len(ev))
            for length in range(1, min(len(ref) - start, len(ev) - pos) + 1)
            if ref[start : start + length] == ev[pos : pos + length]
        ]
        assert actual.get(("".join(ref), "".join(ev)), 0) == max(lengths, default=0)


def test_repetitive_corpora_find_exact_embedded_span_in_half_a_second():
    target = " ".join(f"target{i}" for i in range(12))
    ref = item("ref", "a " * 2500 + "left " + target + " right" + " a" * 2500)
    ev = item("ev", "a a a b " * 375 + "before " + target + " after" + " b a a a" * 375)
    start = perf_counter()
    matches = pair(ref, ev, min_verbatim_span_tokens=12)
    elapsed = perf_counter() - start
    assert evidence(matches, "VERBATIM_SPAN_LEAK") == [(12, 12 / 3014)]
    assert elapsed < 0.5, f"repetitive corpus took {elapsed:.3f}s"


def test_tool_only_distinct_sequence_containment():
    ref = item("r", "", tool_sequence=("read", "read", "read"))
    ev = item("e", "", tool_sequence=("read", "read", "read", "edit"))
    matches = pair(ref, ev, tool_ngram_size=2, min_tool_containment=0.5)
    assert [(m.kind, m.matched_tokens, m.score) for m in matches] == [
        ("TOOL_SEQUENCE_LEAK", 1, 0.5)
    ]
    assert evidence(pair(ev, ref, tool_ngram_size=2), "TOOL_SEQUENCE_LEAK") == [(1, 1.0)]


def test_tool_threshold_just_above_overlap():
    ref = item("r", "", tool_sequence=("a",))
    ev = item("e", "", tool_sequence=("a", "b"))
    assert not pair(ref, ev, tool_ngram_size=1, min_tool_containment=math.nextafter(0.5, 1))


@pytest.mark.parametrize("seq", [("b", "a"), ("a",), ("A", "b")])
def test_tool_order_length_and_case(seq):
    assert not pair(
        item("r", "", tool_sequence=("a", "b")), item("e", "", tool_sequence=seq), tool_ngram_size=2
    )


def test_tool_switch_preserves_text_leak():
    ref = item("r", "x", tool_sequence=("a", "b", "c"))
    ev = item("e", "x", tool_sequence=ref.tool_sequence)
    assert [m.kind for m in pair(ref, ev, check_tool_sequences=False)] == ["EXACT_TEXT_LEAK"]


def test_tool_only_versus_prompt_only():
    assert not pair(
        item("r", "", tool_sequence=("search",)), item("e", "search"), tool_ngram_size=1
    )


def test_two_references_hit_eval_id_once():
    refs = [item("z", "same"), item("a", "same")]
    evs = [item("hit", "same"), item("clean", "else")]
    report = audit_contamination(reference_items=refs, eval_items=evs)
    assert [(m.eval_item_id, m.reference_item_id) for m in report.matches] == [
        ("hit", "a"),
        ("hit", "z"),
    ]
    assert report.contaminated_eval_ids == ("hit",) and report.clean_eval_ids == ("clean",)
    assert report.contaminated_fraction == 0.5
    assert (report.eval_count, report.reference_count) == (2, 2)


def test_negative_inflation_passes_zero_inflation_gate():
    ref = item("ref", "seen", passed=True)
    evs = (item("hit", "seen", passed=False), item("clean", "fresh", passed=True))
    report = audit_contamination(
        reference_items=[ref],
        eval_items=evs,
        policy=ContaminationPolicy(max_contaminated_fraction=0.5, max_allowed_inflation_pp=0),
    )
    assert (report.raw_pass_rate, report.clean_pass_rate) == (0.5, 1.0)
    assert report.contamination_inflation_pp == -50.0 and report.passed


@pytest.mark.parametrize(("limit", "passes"), [(49.999999, False), (50.0, True), (None, True)])
def test_positive_inflation_gate_is_inclusive(audit, limit, passes):
    refs, evs, _, _ = audit
    report = audit_contamination(
        reference_items=refs,
        eval_items=evs,
        policy=ContaminationPolicy(max_contaminated_fraction=0.5, max_allowed_inflation_pp=limit),
    )
    assert (report.raw_pass_rate, report.clean_pass_rate, report.contamination_inflation_pp) == (
        0.5,
        0.0,
        50.0,
    )
    assert report.passed is passes


@pytest.mark.parametrize(
    ("limit", "passes"), [(math.nextafter(0.5, 0), False), (0.5, True), (1, True)]
)
def test_fraction_gate_is_inclusive(audit, limit, passes):
    refs, evs, _, _ = audit
    report = audit_contamination(
        reference_items=refs,
        eval_items=evs,
        policy=ContaminationPolicy(max_contaminated_fraction=limit),
    )
    assert report.contaminated_fraction == 0.5 and report.passed is passes


def test_all_contaminated_has_no_clean_denominator():
    evs = [item("a", "hit", passed=True), item("b", "hit", passed=False)]
    report = audit_contamination(
        reference_items=[item("r", "hit")],
        eval_items=evs,
        policy=ContaminationPolicy(max_contaminated_fraction=1, max_allowed_inflation_pp=0),
    )
    assert report.contaminated_fraction == 1 and report.clean_eval_ids == ()
    assert report.raw_pass_rate == 0.5 and report.clean_pass_rate is None
    assert report.contamination_inflation_pp is None and report.passed


def test_unlabeled_evaluation_has_no_rates():
    report = audit_contamination(
        reference_items=[item("r", "ref", passed=True)], eval_items=[item("e", "eval")]
    )
    assert (report.raw_pass_rate, report.clean_pass_rate, report.contamination_inflation_pp) == (
        None,
        None,
        None,
    )


def test_inflation_rounds_once_to_six_decimals():
    evs = (
        item("hit", "seen", passed=True),
        item("c1", "x", passed=False),
        item("c2", "y", passed=False),
    )
    report = audit_contamination(reference_items=[item("r", "seen")], eval_items=evs)
    assert report.contamination_inflation_pp == 33.333333


def test_clean_split_passes_default_zero_fraction_gate():
    report = audit_contamination(
        reference_items=[item("r", "left")], eval_items=[item("e", "right", passed=False)]
    )
    assert report.contaminated_eval_ids == () and report.clean_eval_ids == ("e",)
    assert report.passed and report.contaminated_fraction == report.contamination_inflation_pp == 0


def test_digest_matches_canonical_public_payload(audit):
    _, _, policy, report = audit
    assert report.policy_sha256 == digest(policy.model_dump(mode="json"))
    fields = report.model_dump(mode="json")
    claimed = fields.pop("report_sha256")
    assert digest(fields) == claimed


def test_exact_permutation_invariance():
    refs = (item("b", "hit"), item("a", "hit"), item("c", "other"))
    evs = (item("z", "hit"), item("y", "hit"), item("a", "miss"))
    baseline = audit_contamination(reference_items=refs, eval_items=evs)
    for ref_order, ev_order in product(permutations(refs), permutations(evs)):
        report = audit_contamination(reference_items=ref_order, eval_items=ev_order)
        assert report.report_sha256 == baseline.report_sha256
        assert report == baseline
    keys = [(m.eval_item_id, m.reference_item_id, m.kind) for m in baseline.matches]
    assert keys == sorted(keys)


def test_policy_digest_changes_even_when_decision_and_matches_agree(audit):
    refs, evs, policy, report = audit
    changed = policy.model_copy(update={"max_allowed_inflation_pp": 48.0})
    second = audit_contamination(reference_items=refs, eval_items=evs, policy=changed)
    assert (second.passed, second.matches) == (report.passed, report.matches)
    assert (
        second.policy_sha256 != report.policy_sha256
        and second.report_sha256 != report.report_sha256
    )


@pytest.mark.parametrize(
    ("contaminated", "clean", "count"),
    [
        (("a",), ("a",), 2),
        (("a", "a"), (), 2),
        ((), ("a", "a"), 2),
        (("a",), (), 2),
        (("a",), ("b", "c"), 2),
    ],
)
def test_report_schema_enforces_eval_partition(audit, contaminated, clean, count):
    body = audit[-1].model_dump()
    body.update(contaminated_eval_ids=contaminated, clean_eval_ids=clean, eval_count=count)
    with pytest.raises(ValueError):
        ContaminationReport.model_validate(body)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("score", True),
        ("score", -0.001),
        ("score", 1.001),
        ("score", math.nan),
        ("matched_tokens", False),
        ("matched_tokens", -1),
        ("kind", "OTHER"),
    ],
)
def test_match_schema_rejects_invalid_evidence(audit, field, value):
    body = audit[-1].matches[0].model_dump()
    body[field] = value
    with pytest.raises(ValueError):
        ContaminationMatch.model_validate(body)


def test_verification_accepts_genuine_failing_gate(audit):
    refs, evs, policy, report = audit
    assert report.passed is False
    assert verify(report, refs, evs, policy) == (True, ())


def test_verification_accepts_model_after_json_roundtrip(audit):
    refs, evs, policy, report = audit
    restored = ContaminationReport.model_validate_json(report.model_dump_json())
    assert verify(restored, refs, evs, policy) == (True, ())


def test_genuine_wire_report_verifies_before_mutation(audit):
    refs, evs, policy, report = audit
    body = json.loads(report.model_dump_json())
    assert verify(body, refs, evs, policy) == (True, ())


@pytest.mark.parametrize(
    ("field", "altered"),
    [
        ("passed", True),
        ("reference_count", 1),
        ("eval_count", 1),
        ("contaminated_eval_ids", ["clean"]),
        ("clean_eval_ids", ["same"]),
        ("contaminated_fraction", 0.0),
        ("raw_pass_rate", 1.0),
        ("clean_pass_rate", 1.0),
        ("contamination_inflation_pp", 0.0),
        ("matches", []),
        ("policy_sha256", "0" * 64),
        ("report_sha256", "1" * 64),
    ],
)
def test_verifier_rejects_each_mutated_wire_field(audit, field, altered):
    refs, evs, policy, report = audit
    body = report.model_dump(mode="json")
    assert body[field] != altered
    body[field] = altered
    assert_rejected(verify(body, refs, evs, policy))


@pytest.mark.parametrize(
    ("field", "altered"),
    [
        ("eval_item_id", "clean"),
        ("reference_item_id", "other"),
        ("kind", "TOOL_SEQUENCE_LEAK"),
        ("score", 0.75),
        ("matched_tokens", 999),
        ("detail", "different evidence"),
    ],
)
def test_verifier_rejects_altered_and_rehashed_match(audit, field, altered):
    refs, evs, policy, report = audit
    body = report.model_dump(mode="json")
    body["matches"][0][field] = altered
    del body["report_sha256"]
    body["report_sha256"] = digest(body)
    assert_rejected(verify(body, refs, evs, policy))


def test_verifier_rejects_rehashed_reordered_matches(audit):
    refs, evs, policy, report = audit
    body = report.model_dump(mode="json", exclude={"report_sha256"})
    body["matches"].reverse()
    body["report_sha256"] = digest(body)
    assert_rejected(verify(body, refs, evs, policy))


def test_verifier_rejects_rehashed_forged_gate(audit):
    refs, evs, policy, report = audit
    body = report.model_dump(mode="json", exclude={"report_sha256"})
    body["passed"] = not body["passed"]
    body["report_sha256"] = digest(body)
    assert_rejected(verify(body, refs, evs, policy))


def test_verifier_rejects_swapped_policy_even_when_outputs_agree(audit):
    refs, evs, policy, report = audit
    changed = policy.model_copy(update={"max_allowed_inflation_pp": 48.0})
    assert_rejected(verify(report, refs, evs, changed))


def test_verifier_binds_results_to_actual_corpora(audit):
    refs, evs, policy, report = audit
    assert_rejected(verify(report, refs, [item("same", "new"), evs[1]], policy))
    assert_rejected(verify(report, [item("other1", "unrelated"), refs[1]], evs, policy))


@pytest.mark.parametrize("nested", [False, True])
def test_verifier_rejects_unknown_keys(audit, nested):
    refs, evs, policy, report = audit
    body = report.model_dump(mode="json")
    target = body["matches"][0] if nested else body
    target["unexpected"] = "field"
    assert_rejected(verify(body, refs, evs, policy))


@pytest.mark.parametrize(
    "missing", ["matches", "clean_pass_rate", "report_sha256", "policy_sha256"]
)
def test_verifier_rejects_missing_keys(audit, missing):
    refs, evs, policy, report = audit
    body = report.model_dump(mode="json")
    del body[missing]
    assert_rejected(verify(body, refs, evs, policy))


@pytest.mark.parametrize("invalid", [None, "{}", [], 0, True, object()])
def test_nonmapping_reports_fail_closed(audit, invalid):
    refs, evs, policy, _ = audit
    assert_rejected(verify(invalid, refs, evs, policy))


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf])
@pytest.mark.parametrize("field", ["raw_pass_rate", "contamination_inflation_pp", "score"])
def test_verifier_fails_closed_on_nonfinite_numbers(audit, field, value):
    refs, evs, policy, report = audit
    body = report.model_dump(mode="json")
    target = body["matches"][0] if field == "score" else body
    target[field] = value
    assert_rejected(verify(body, refs, evs, policy))


def test_verifier_distinguishes_booleans_from_equal_python_numbers(audit):
    refs, evs, policy, report = audit
    body = report.model_dump(mode="json")
    original = report.model_dump(mode="json")
    for match in body["matches"]:
        if match["matched_tokens"] == 0:
            match["matched_tokens"] = False
        match["score"] = True
    assert body == original
    assert_rejected(verify(body, refs, evs, policy))


def test_model_copy_cannot_bypass_verification(audit):
    refs, evs, policy, report = audit
    tampered = report.model_copy(update={"passed": 0})
    assert tampered.passed == report.passed
    assert_rejected(verify(tampered, refs, evs, policy))
