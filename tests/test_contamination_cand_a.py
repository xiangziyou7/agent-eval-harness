"""Public contract tests for benchmark contamination auditing and report verification."""

import hashlib
import itertools
import json
import random

import pytest
from pydantic import ValidationError

from agent_eval_harness.contamination import (
    BenchmarkItem,
    ContaminationMatch,
    ContaminationPolicy,
    ContaminationReport,
    audit_contamination,
    normalize_text,
    tokenize_canonical,
    verify_contamination_report,
)


def item(identifier, text, **fields):
    return BenchmarkItem(item_id=identifier, prompt_text=text, **fields)


def compare(ref, evaluation, **policy):
    return audit_contamination([ref], [evaluation], ContaminationPolicy(**policy))


def texts(ref, evaluation, **policy):
    return compare(item("ref", ref), item("eval", evaluation), **policy)


def kinds(report):
    return {match.kind for match in report.matches}


def match_for(report, kind):
    (match,) = [m for m in report.matches if m.kind == kind]
    return match


def digest(value):
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


@pytest.mark.parametrize(
    "control", ["\u200b", "\ufeff", "\u202e", "\u200c", "\u200d", "\u2066", "\u00ad"]
)
def test_format_controls_are_removed_inside_words(control):
    assert normalize_text(f"AB{control}CD") == "abcd"


@pytest.mark.parametrize(
    "source,expected",
    [("ＡＢＣ１２", "abc12"), ("Straße", "strasse"), ("ﬁ", "fi"), ("Ⓐ", "a"), ("e\u0301", "é")],
)
def test_compatibility_normalization_and_casefold(source, expected):
    assert normalize_text(source) == expected


@pytest.mark.parametrize("space", ["  ", "\u2003\n", "\u00a0", "\r\n\t", "\u2028"])
def test_whitespace_collapses_to_ascii_space(space):
    assert normalize_text(f"{space}a{space}b{space}") == "a b"


def test_punctuation_survives_normalization():
    assert normalize_text("  A!?  B  ") == "a!? b"


def test_normalization_order():
    # NFKC sees separated code points, then the formatting character disappears.
    assert normalize_text("A\u200b\u030a") == "a\u030a"


@pytest.mark.parametrize(
    "source,expected",
    [
        ("模型_v２，CAFÉ!", ("模型_v2", "café")),
        ("ab...cd__9/ß", ("ab", "cd__9", "ss")),
        ("١٢٦;ΕΛΛΆΔΑ", ("١٢٦", "ελλάδα")),
        ("a\u200db ", ("ab",)),
        ("!? ", ()),
        ("", ()),
    ],
)
def test_canonical_word_tokens(source, expected):
    assert tokenize_canonical(source) == expected


def test_item_strips_fields_without_casefolding_identifiers():
    row = item("  ID ", "\n Text  ", group_id="\tGroup ", tool_sequence=(" Fetch ", "  Write\n"))
    assert (row.item_id, row.prompt_text, row.group_id, row.tool_sequence) == (
        "ID",
        "Text",
        "Group",
        ("Fetch", "Write"),
    )


@pytest.mark.parametrize(
    "fields",
    [
        {"item_id": " "},
        {"item_id": 1},
        {"group_id": ""},
        {"group_id": "\t"},
        {"prompt_text": "  "},
        {"prompt_text": None},
        {"tool_sequence": ("",)},
        {"tool_sequence": ("read", "\n")},
        {"tool_sequence": ["read"]},
        {"tool_sequence": (3,)},
        {"passed": 1},
        {"passed": "false"},
        {"extra": "field"},
    ],
)
def test_invalid_item_fields(fields):
    with pytest.raises(ValidationError):
        BenchmarkItem.model_validate({"item_id": "id", "prompt_text": "text", **fields})


def test_item_can_contain_only_tools():
    row = item("id", " \t", tool_sequence=("read",))
    assert row.prompt_text == ""
    assert row.tool_sequence == ("read",)


def test_item_optional_defaults():
    row = item("id", "text")
    assert (row.group_id, row.tool_sequence, row.passed) == (None, (), None)


def test_item_strips_python_whitespace_separators():
    row = item("\x1cid\x1f", "\x1e", group_id="\x1dg", tool_sequence=("read\x1e",))
    assert (row.item_id, row.prompt_text, row.group_id, row.tool_sequence) == (
        "id",
        "",
        "g",
        ("read",),
    )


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


@pytest.mark.parametrize(
    "key,value",
    [
        ("ngram_size", 0),
        ("ngram_size", 2.5),
        ("min_verbatim_span_tokens", -1),
        ("tool_ngram_size", 0),
        ("min_ngram_containment", 0.0),
        ("min_ngram_containment", 1.01),
        ("min_tool_containment", 0.0),
        ("min_tool_containment", 1.1),
        ("max_contaminated_fraction", -0.1),
        ("max_contaminated_fraction", 1.01),
        ("max_allowed_inflation_pp", -1.0),
        ("min_ngram_containment", float("nan")),
        ("max_allowed_inflation_pp", float("inf")),
        ("check_tool_sequences", 1),
        ("check_group_leakage", "false"),
        ("other_setting", True),
    ],
)
def test_policy_rejects_invalid_values(key, value):
    with pytest.raises(ValidationError):
        ContaminationPolicy.model_validate({key: value})


@pytest.mark.parametrize(
    "change", [{"score": -0.01}, {"score": 1.01}, {"matched_tokens": -1}, {"kind": "UNKNOWN"}]
)
def test_match_rejects_invalid_evidence(change):
    fields = {
        "eval_item_id": "e",
        "reference_item_id": "r",
        "kind": "GROUP_LEAKAGE",
        "score": 1.0,
        "matched_tokens": 0,
        "detail": "shared group",
    }
    with pytest.raises(ValidationError):
        ContaminationMatch.model_validate({**fields, **change})


def test_split_collision_without_content_overlap():
    report = compare(item("id", "first"), item(" id ", "second"))
    assert kinds(report) == {"SPLIT_ID_COLLISION"}
    (m,) = report.matches
    assert (m.score, m.matched_tokens, m.reference_item_id, m.eval_item_id) == (1.0, 0, "id", "id")


def test_group_leak_without_shared_id():
    report = compare(item("r", "first", group_id="g"), item("e", "second", group_id="g"))
    assert kinds(report) == {"GROUP_LEAKAGE"}
    assert (report.matches[0].score, report.matches[0].matched_tokens) == (1.0, 0)


@pytest.mark.parametrize("left,right", [(None, None), (None, "g"), ("g", None), ("G", "g")])
def test_group_absence_or_difference_is_clean(left, right):
    report = compare(item("R", "first", group_id=left), item("r", "second", group_id=right))
    assert report.matches == ()


def test_group_detection_switch_preserves_id_collision():
    report = compare(
        item("id", "a", group_id="g"), item("id", "b", group_id="g"), check_group_leakage=False
    )
    assert kinds(report) == {"SPLIT_ID_COLLISION"}


@pytest.mark.parametrize(
    "variant", ["ＭＯＤＥＬ test", "mo\u200bdel TEST", "\ufeffmodel T\u202eEST", "MODEL\n\t  TesT"]
)
def test_exact_leak_after_unicode_canonicalization(variant):
    report = texts("model test", variant)
    assert kinds(report) == {"EXACT_TEXT_LEAK"}
    assert (report.matches[0].score, report.matches[0].matched_tokens) == (1.0, 2)


def test_identical_punctuation_has_exact_leak_with_zero_tokens():
    report = texts("??!", "??!")
    assert kinds(report) == {"EXACT_TEXT_LEAK"}
    assert report.matches[0].matched_tokens == 0


def test_empty_canonical_prompts_do_not_match():
    report = compare(item("r", " ", tool_sequence=("read",)), item("e", "\ufeff"))
    assert report.matches == ()


def test_punctuation_change_preserves_ngram_and_span_only():
    report = texts("AB,CD?ＥＦ", "ab cd ef", ngram_size=2, min_verbatim_span_tokens=3)
    assert kinds(report) == {"NGRAM_CONTAINMENT_LEAK", "VERBATIM_SPAN_LEAK"}


def test_short_eval_embedded_in_long_reference():
    task = [f"query{i}" for i in range(20)]
    background = [f"background{i}" for i in range(4980)]
    training = " ".join(background[:2490] + task + background[2490:])
    report = texts(training, " ".join(task))
    ngram = match_for(report, "NGRAM_CONTAINMENT_LEAK")
    span = match_for(report, "VERBATIM_SPAN_LEAK")
    assert (ngram.score, ngram.matched_tokens) == (1.0, 16)
    assert (span.score, span.matched_tokens) == (1.0, 20)
    assert "NGRAM_CONTAINMENT_LEAK" not in kinds(texts(" ".join(task), training))


@pytest.mark.parametrize("threshold,detected", [(0.49, True), (0.5, True), (0.5000001, False)])
def test_ngram_threshold_is_inclusive(threshold, detected):
    report = texts("a b c", "a b c d e", ngram_size=2, min_ngram_containment=threshold)
    assert bool(report.matches) is detected
    if detected:
        assert (report.matches[0].matched_tokens, report.matches[0].score) == (2, 0.5)


def test_duplicate_ngrams_count_once():
    report = texts("x x x x", "x x x y", ngram_size=2)
    match = match_for(report, "NGRAM_CONTAINMENT_LEAK")
    assert (match.matched_tokens, match.score) == (1, 0.5)


@pytest.mark.parametrize("ref,evaluation", [("a", "a b c"), ("a b c", "b"), ("x y", "p q")])
def test_no_shared_full_ngram(ref, evaluation):
    assert texts(ref, evaluation, ngram_size=2).matches == ()


@pytest.mark.parametrize("limit,detected", [(2, True), (3, True), (4, False)])
def test_longest_span_threshold_and_eval_denominator(limit, detected):
    report = texts("head a b c tail d", "a b c d", min_verbatim_span_tokens=limit)
    assert bool(report.matches) is detected
    if detected:
        assert (report.matches[0].matched_tokens, report.matches[0].score) == (3, 0.75)


def test_scattered_tokens_do_not_form_a_span():
    assert texts("a z b z c z d", "a b c d", min_verbatim_span_tokens=2).matches == ()


def test_longest_span_can_come_from_a_later_occurrence():
    report = texts("a b x a b c a", "b a b c a y", min_verbatim_span_tokens=2)
    match = match_for(report, "VERBATIM_SPAN_LEAK")
    assert (match.matched_tokens, match.score) == (4, 4 / 6)


def test_repeated_tokens_in_long_documents():
    run = "same " * 8000
    report = texts("begin " + run + "finish", run + "stop")
    match = match_for(report, "VERBATIM_SPAN_LEAK")
    assert (match.matched_tokens, match.score) == (8000, 8000 / 8001)


def test_span_against_exhaustive_short_examples():
    rng = random.Random(731)
    for _ in range(100):
        left, right = (rng.choices("abc", k=rng.randint(1, 14)) for _ in range(2))
        spans = {tuple(left[i:j]) for i in range(len(left)) for j in range(i + 1, len(left) + 1)}
        expected = max(
            (
                j - i
                for i in range(len(right))
                for j in range(i + 1, len(right) + 1)
                if tuple(right[i:j]) in spans
            ),
            default=0,
        )
        report = texts(" ".join(left), " ".join(right), min_verbatim_span_tokens=1)
        found = [m.matched_tokens for m in report.matches if m.kind == "VERBATIM_SPAN_LEAK"]
        assert found == ([expected] if expected else [])


def test_paraphrased_prompts_reveal_normalized_tool_sequence():
    ref = item(
        "r",
        "Diagnose the invoice discrepancy",
        tool_sequence=("prepare", "ＦＥＴＣＨ", "read\u200b file", "SUM", "close"),
    )
    evaluation = item("e", "Compare billing totals", tool_sequence=("Fetch", "READ\t FILE", "sum"))
    report = compare(ref, evaluation)
    assert kinds(report) == {"TOOL_SEQUENCE_LEAK"}
    assert (report.matches[0].score, report.matches[0].matched_tokens) == (1.0, 1)


@pytest.mark.parametrize("lengths", [(0, 0), (2, 2), (2, 4), (4, 2)])
def test_tool_sequences_below_window_skip(lengths):
    ref_len, eval_len = lengths
    report = compare(
        item("r", "aa", tool_sequence=("x",) * ref_len),
        item("e", "bb", tool_sequence=("x",) * eval_len),
    )
    assert report.matches == ()


def test_tool_order_matters():
    report = compare(
        item("r", "aa", tool_sequence=("x", "y", "z")),
        item("e", "bb", tool_sequence=("z", "y", "x")),
    )
    assert report.matches == ()


def test_tool_names_do_not_split_into_words():
    report = compare(
        item("r", "", tool_sequence=("x y", "z")),
        item("e", "", tool_sequence=("x", "y z")),
        tool_ngram_size=2,
    )
    assert report.matches == ()


@pytest.mark.parametrize("limit,detected", [(0.5, True), (0.500001, False)])
def test_tool_distinct_containment_and_threshold(limit, detected):
    report = compare(
        item("r", "", tool_sequence=("a", "a", "a")),
        item("e", "", tool_sequence=("a", "a", "a", "b")),
        tool_ngram_size=2,
        min_tool_containment=limit,
    )
    assert bool(report.matches) is detected
    if detected:
        assert (report.matches[0].score, report.matches[0].matched_tokens) == (0.5, 1)


def test_disabling_tools_preserves_text_evidence():
    report = compare(
        item("r", "aa", tool_sequence=("x", "y", "z")),
        item("e", "aa", tool_sequence=("x", "y", "z")),
        check_tool_sequences=False,
    )
    assert kinds(report) == {"EXACT_TEXT_LEAK"}


def test_non_short_circuit_all_six_kinds():
    row = item("id", "a b c d e f g h", tool_sequence=("x", "y", "z"), group_id="g")
    report = compare(row, row)
    assert [(m.kind, m.matched_tokens) for m in report.matches] == [
        ("EXACT_TEXT_LEAK", 8),
        ("GROUP_LEAKAGE", 0),
        ("NGRAM_CONTAINMENT_LEAK", 4),
        ("SPLIT_ID_COLLISION", 0),
        ("TOOL_SEQUENCE_LEAK", 1),
        ("VERBATIM_SPAN_LEAK", 8),
    ]
    assert all(m.score == 1.0 for m in report.matches)
    assert report.contaminated_eval_ids == ("id",)
    assert report.contaminated_fraction == 1.0


def test_clean_split_with_disjoint_content():
    report = texts("prepare account summary", "inspect sensor records")
    assert report.matches == report.contaminated_eval_ids == ()
    assert report.clean_eval_ids == ("eval",)
    assert report.contaminated_fraction == 0.0 and report.passed


@pytest.mark.parametrize("reference", [[], [item("r", "a")]])
def test_empty_eval_always_passes(reference):
    report = audit_contamination(reference, [], ContaminationPolicy(max_allowed_inflation_pp=0.0))
    assert report.reference_count == len(reference) and report.eval_count == 0
    assert report.contaminated_eval_ids == report.clean_eval_ids == report.matches == ()
    assert (
        report.raw_pass_rate is report.clean_pass_rate is report.contamination_inflation_pp is None
    )
    assert report.passed and report.contaminated_fraction == 0.0


def test_no_references_keeps_all_scored_items():
    rows = [item("b", "text", passed=False), item("a", "text", passed=True)]
    report = audit_contamination([], rows)
    assert (report.reference_count, report.eval_count, report.clean_eval_ids) == (0, 2, ("a", "b"))
    assert report.raw_pass_rate == report.clean_pass_rate == 0.5
    assert report.contamination_inflation_pp == 0.0


@pytest.mark.parametrize("which", ["reference", "eval"])
def test_duplicate_ids_rejected_even_with_empty_other_split(which):
    duplicates = [item("same", "a"), item(" same ", "b")]
    with pytest.raises(ValueError):
        audit_contamination(
            duplicates if which == "reference" else [], duplicates if which == "eval" else []
        )


def test_shared_content_and_groups_within_split_are_allowed():
    rows = [item("a", "one", group_id="g"), item("b", "one", group_id="g")]
    report = audit_contamination([item("r", "two", group_id="other")], rows)
    assert report.clean_eval_ids == ("a", "b")


def test_multiple_references_count_contaminated_eval_once():
    report = audit_contamination(
        [item("r2", "same"), item("r1", "same")], [item("e2", "different"), item("e1", "same")]
    )
    assert report.contaminated_fraction == 0.5 and report.eval_count == 2
    assert report.clean_eval_ids == ("e2",) and report.contaminated_eval_ids == ("e1",)
    assert [m.reference_item_id for m in report.matches] == ["r1", "r2"]


def test_raw_and_clean_rates_use_only_observed_eval_outcomes():
    ref = [item("r", "leak", passed=False)]
    evaluation = [
        item("e1", "leak", passed=True),
        item("e2", "leak"),
        item("e3", "other", passed=False),
        item("e4", "fresh", passed=True),
        item("e5", "unknown"),
    ]
    report = audit_contamination(ref, evaluation)
    assert report.raw_pass_rate == 2 / 3 and report.clean_pass_rate == 0.5
    assert report.contamination_inflation_pp == 16.666667
    assert report.contaminated_fraction == 2 / 5


def test_unscored_clean_items_leave_adjusted_rate_unknown():
    report = audit_contamination([item("r", "a")], [item("e", "a", passed=True), item("f", "b")])
    assert report.clean_eval_ids == ("f",) and report.raw_pass_rate == 1.0
    assert report.clean_pass_rate is report.contamination_inflation_pp is None


def test_inflation_can_be_negative():
    report = audit_contamination(
        [item("r", "a")],
        [item("e", "a", passed=False), item("f", "b", passed=True)],
        ContaminationPolicy(max_contaminated_fraction=1.0, max_allowed_inflation_pp=0.0),
    )
    assert report.contamination_inflation_pp == -50.0 and report.passed


@pytest.mark.parametrize("limit,passed", [(None, True), (50.0, True), (49.999999, False)])
def test_inflation_gate_boundary(limit, passed):
    report = audit_contamination(
        [item("r", "a")],
        [item("e", "a", passed=True), item("f", "b", passed=False)],
        ContaminationPolicy(max_contaminated_fraction=0.5, max_allowed_inflation_pp=limit),
    )
    assert report.contamination_inflation_pp == 50.0 and report.passed is passed


@pytest.mark.parametrize("limit,passed", [(0.0, False), (0.49, False), (0.5, True), (1.0, True)])
def test_fraction_gate_includes_equality_even_with_id_and_group_overlap(limit, passed):
    ref = item("id", "old", group_id="g")
    report = audit_contamination(
        [ref],
        [item("id", "new", group_id="g"), item("clean", "fresh")],
        ContaminationPolicy(max_contaminated_fraction=limit),
    )
    assert report.contaminated_fraction == 0.5 and report.passed is passed


def test_undefined_inflation_does_not_veto_gate():
    report = compare(
        item("r", "same"),
        item("e", "same", passed=True),
        max_contaminated_fraction=1.0,
        max_allowed_inflation_pp=0.0,
    )
    assert report.raw_pass_rate == 1.0 and report.clean_pass_rate is None
    assert report.contamination_inflation_pp is None and report.passed


def test_report_invariant_under_all_split_permutations():
    refs = [item("r2", "a", group_id="same"), item("r1", "a", group_id="same")]
    rows = [
        item("b", "a", group_id="same", passed=True),
        item("a", "b", group_id="same"),
        item("c", "c", passed=False),
    ]
    expected = audit_contamination(refs, rows)
    keys = [(m.eval_item_id, m.reference_item_id, m.kind) for m in expected.matches]
    assert keys == sorted(keys)
    for reference, evaluation in itertools.product(
        itertools.permutations(refs), itertools.permutations(rows)
    ):
        assert audit_contamination(reference, evaluation) == expected


def test_policy_and_report_digests_cover_canonical_fields():
    policy = ContaminationPolicy(ngram_size=1)
    report = audit_contamination([item("源", "模型")], [item("题", "模型")], policy)
    assert report.policy_sha256 == digest(policy.model_dump(mode="json"))
    fields = report.model_dump(mode="json")
    assert fields.pop("report_sha256") == digest(fields)


def test_policy_change_affects_digest_even_without_matches():
    default = audit_contamination([], [])
    changed = audit_contamination([], [], ContaminationPolicy(check_group_leakage=False))
    assert (
        changed.policy_sha256 != default.policy_sha256
        and changed.report_sha256 != default.report_sha256
    )


@pytest.fixture
def audited():
    refs = [item("r", "alpha", group_id="g")]
    rows = [item("e", "alpha", group_id="g", passed=True), item("f", "beta", passed=False)]
    return refs, rows, audit_contamination(refs, rows)


def assert_rejected(refs, rows, supplied, policy=None):
    ok, reasons = verify_contamination_report(refs, rows, supplied, policy)
    assert ok is False and isinstance(reasons, tuple) and reasons
    assert all(isinstance(reason, str) and reason for reason in reasons)


def test_verify_authentic_failing_gate(audited):
    refs, rows, report = audited
    assert report.passed is False
    assert verify_contamination_report(refs, rows, report) == (True, ())


@pytest.mark.parametrize("mode", ["python", "json"])
def test_verify_authentic_serialized_mapping(audited, mode):
    refs, rows, report = audited
    assert verify_contamination_report(refs, rows, report.model_dump(mode=mode)) == (True, ())


def test_verify_report_roundtripped_through_json(audited):
    refs, rows, report = audited
    restored = ContaminationReport.model_validate_json(report.model_dump_json())
    assert verify_contamination_report(refs, rows, restored) == (True, ())


@pytest.mark.parametrize(
    "key,value",
    [
        ("passed", True),
        ("contaminated_fraction", 0.0),
        ("clean_eval_ids", ["e", "f"]),
        ("contaminated_eval_ids", []),
        ("raw_pass_rate", None),
        ("clean_pass_rate", 0.5),
        ("contamination_inflation_pp", 0.0),
        ("reference_count", 2),
        ("eval_count", 3),
        ("policy_sha256", "0" * 64),
        ("matches", []),
        ("report_sha256", "f" * 64),
    ],
)
def test_verify_rejects_forged_top_level_fields(audited, key, value):
    refs, rows, report = audited
    raw = report.model_dump(mode="json")
    raw[key] = value
    assert_rejected(refs, rows, raw)


@pytest.mark.parametrize(
    "key,value",
    [
        ("kind", "SPLIT_ID_COLLISION"),
        ("score", 0.5),
        ("matched_tokens", 7),
        ("eval_item_id", "x"),
        ("reference_item_id", "y"),
        ("detail", "changed detail"),
        ("unknown", True),
    ],
)
def test_verify_rejects_changed_match_with_recomputed_hash(audited, key, value):
    refs, rows, report = audited
    raw = report.model_dump(mode="json")
    raw["matches"][0][key] = value
    raw.pop("report_sha256")
    raw["report_sha256"] = digest(raw)
    assert_rejected(refs, rows, raw)


def test_verify_rejects_reordered_evidence_even_with_fresh_digest(audited):
    refs, rows, report = audited
    raw = report.model_dump(mode="json")
    raw["matches"].reverse()
    raw.pop("report_sha256")
    raw["report_sha256"] = digest(raw)
    assert_rejected(refs, rows, raw)


@pytest.mark.parametrize(
    "key,value",
    [
        ("passed", 0),
        ("reference_count", True),
        ("eval_count", "2"),
        ("raw_pass_rate", "0.5"),
        ("clean_pass_rate", False),
        ("matches", "[]"),
        ("extra_field", False),
        ("contaminated_fraction", float("nan")),
        ("clean_eval_ids", {"f"}),
    ],
)
def test_verify_fails_closed_on_invalid_field_types_or_extras(audited, key, value):
    refs, rows, report = audited
    raw = report.model_dump()
    raw[key] = value
    assert_rejected(refs, rows, raw)


@pytest.mark.parametrize("bad", [None, 0, [], "{}", {}, {"passed": False}, {"matches": [object()]}])
def test_verify_malformed_report_never_raises(audited, bad):
    refs, rows, _ = audited
    assert_rejected(refs, rows, bad)


def test_verify_rejects_missing_nullable_field(audited):
    refs, rows, report = audited
    raw = report.model_dump()
    del raw["clean_pass_rate"]
    assert_rejected(refs, rows, raw)


@pytest.mark.parametrize(
    "changes", [{"passed": True}, {"report_sha256": "0" * 64}, {"matches": ()}, {"eval_count": "2"}]
)
def test_verify_rejects_unvalidated_model_updates(audited, changes):
    refs, rows, report = audited
    assert_rejected(refs, rows, report.model_copy(update=changes))


def test_verify_rejects_mutated_nested_model(audited):
    refs, rows, report = audited
    object.__setattr__(report.matches[0], "matched_tokens", True)
    assert_rejected(refs, rows, report)


def test_verify_rejects_wrong_nested_type_in_model_instance(audited):
    refs, rows, report = audited
    copied = report.model_copy(update={"matches": tuple(m.model_dump() for m in report.matches)})
    assert_rejected(refs, rows, copied)


def test_verify_rejects_wrong_policy(audited):
    refs, rows, report = audited
    assert_rejected(refs, rows, report, ContaminationPolicy(max_contaminated_fraction=1.0))


def test_verify_recomputes_from_supplied_splits(audited):
    refs, rows, report = audited
    assert_rejected([item("r", "unrelated")], rows, report)
    assert_rejected(refs, [rows[0], item("f", "beta", passed=True)], report)
