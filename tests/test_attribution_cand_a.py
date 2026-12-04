"""Black-box attribution contract tests for the TEX cross-evaluation."""

import hashlib
import json
import math
import re

import pytest

from agent_eval_harness.attribution import (
    AttributionReport,
    CounterfactualPrefix,
    attribute_trajectory_failure,
    locate_minimal_counterfactual_prefix,
    summarize_failure_attributions,
)
from agent_eval_harness.trajectory import ToolCall, ToolResult, Trajectory, Turn


def trace(*turns, **metadata):
    return Trajectory(trajectory_id="trial", turns=turns, metadata=metadata)


def invoke(key, name="read", args=None, *, malformed=False):
    return ToolCall(
        call_id=key,
        name=name,
        arguments={} if args is None else args,
        malformed_arguments=malformed,
    )


def answer(key, error=False, text=""):
    # The provider may omit the tool name on every result.
    return ToolResult(call_id=key, is_error=error, content=text)


def calls(*items):
    return Turn(role="assistant", tool_calls=items)


def results(*items):
    return Turn(role="tool", tool_results=items)


def exchange(key, name="read", args=None, *, error=True, text="", malformed=False):
    return (calls(invoke(key, name, args, malformed=malformed)), results(answer(key, error, text)))


def note(index=0):
    return Turn(role="assistant", content=f"turn {index}", input_tokens=index, output_tokens=2)


def edges(report, relation):
    return {(e.source_turn, e.target_turn) for e in report.causal_edges if e.relation == relation}


def assert_root(report, index, category):
    assert report.failed
    assert (report.root_cause_turn, report.root_cause_category) == (index, category)
    assert [(b.turn_index, b.category) for b in report.blames if b.is_root_cause] == [
        (index, category)
    ]


def assert_healthy(report, length):
    assert (report.failed, report.root_cause_turn, report.root_cause_category) == (
        False,
        None,
        None,
    )
    assert report.blames == ()
    assert report.counterfactual == CounterfactualPrefix(
        preserved_prefix_turns=length, wasted_turns_after_root=0, wasted_tokens_after_root=0
    )


def digest(model, field):
    payload = model.model_dump(mode="json", exclude={field})
    wire = json.dumps(payload, sort_keys=True, ensure_ascii=True, separators=(",", ":"))
    return hashlib.sha256(wire.encode("utf-8")).hexdigest()


def test_empty():
    assert_healthy(attribute_trajectory_failure(trace()), 0)


def test_plain_conversation():
    turns = (Turn(role="system"), Turn(role="user"), note())
    assert_healthy(attribute_trajectory_failure(trace(*turns)), len(turns))


def test_parallel_reverse_delivery():
    t = trace(calls(invoke("a"), invoke("b", "save")), results(answer("b")), results(answer("a")))
    r = attribute_trajectory_failure(t)
    assert_healthy(r, 3)
    assert {
        (e.target_turn, e.call_id) for e in r.causal_edges if e.relation == "call_to_result"
    } == {(1, "b"), (2, "a")}


def test_failed_parallel_result_matches_specific_invocation():
    t = trace(
        calls(invoke("a")),
        calls(invoke("b", "save")),
        results(answer("b", True)),
        results(answer("a")),
    )
    r = attribute_trajectory_failure(t)
    assert_root(r, 2, "tool_execution_error")
    assert edges(r, "call_to_result") == {(0, 3), (1, 2)}


def test_batch_success_does_not_erase_other_tool_failure():
    t = trace(calls(invoke("a"), invoke("b", "save")), results(answer("a", True), answer("b")))
    assert_root(attribute_trajectory_failure(t), 1, "tool_execution_error")


def test_independent_parallel_failures_have_no_cascade_between_results():
    t = trace(
        calls(invoke("a"), invoke("b", "save")),
        results(answer("b", True, "disk full")),
        results(answer("a", True, "connection closed")),
    )
    r = attribute_trajectory_failure(t)
    assert_root(r, 1, "tool_execution_error")
    assert (1, 2) not in edges(r, "error_to_cascade")


def test_matched_error_root_is_observation():
    r = attribute_trajectory_failure(trace(note(), *exchange("f"), note()))
    assert_root(r, 2, "tool_execution_error")
    assert edges(r, "call_to_result") == {(1, 2)}


def test_malformed_arguments_precede_downstream_error():
    r = attribute_trajectory_failure(trace(note(), *exchange("bad", malformed=True)))
    assert_root(r, 1, "malformed_tool_args")
    assert (1, 2) in edges(r, "call_to_result")


def test_malformed_call_receiving_success_is_still_malformed():
    r = attribute_trajectory_failure(trace(*exchange("bad", malformed=True, error=False)))
    assert_root(r, 0, "malformed_tool_args")


def test_bad_call_with_an_intervening_parallel_exchange():
    t = trace(
        calls(invoke("a", malformed=True)),
        *exchange("b", "save", error=False),
        results(answer("a", True)),
    )
    r = attribute_trajectory_failure(t)
    assert_root(r, 0, "malformed_tool_args")
    assert (0, 3) in edges(r, "call_to_result")


def test_answer_after_retry_heals_trace():
    t = trace(*exchange("x"), *exchange("y", args={"path": "ok"}, error=False), note(), status="ok")
    assert_healthy(attribute_trajectory_failure(t), len(t.turns))


def test_malformed_then_valid_retry_recovers():
    t = trace(*exchange("x", malformed=True), *exchange("y", error=False), note())
    assert_healthy(attribute_trajectory_failure(t), 5)


def test_recovered_loop():
    t = trace(*exchange("x"), *exchange("y"), *exchange("z"), *exchange("ok", error=False), note())
    assert_healthy(attribute_trajectory_failure(t), 9)


def test_recovered_tool_then_other_tool_fails():
    t = trace(*exchange("a"), *exchange("b", error=False), *exchange("c", "save"), note())
    assert_root(attribute_trajectory_failure(t), 5, "tool_execution_error")


def test_recovered_malformed_then_other_tool_fails():
    t = trace(
        *exchange("a", malformed=True),
        *exchange("b", error=False),
        *exchange("c", "save", text="PERMISSION DENIED"),
    )
    assert_root(attribute_trajectory_failure(t), 5, "policy_or_guard_block")


def test_later_unrelated_success_does_not_heal():
    t = trace(*exchange("a"), *exchange("b", "save", error=False), note())
    assert_root(attribute_trajectory_failure(t), 1, "tool_execution_error")


def test_recovery_resets_retry_count_for_same_tool():
    t = trace(*exchange("f1"), *exchange("f2"), *exchange("ok", error=False), *exchange("f3"))
    assert_root(attribute_trajectory_failure(t), 7, "tool_execution_error")


@pytest.mark.parametrize("field", ["status", "outcome"])
def test_explicit_failed_overrides_successful_recovery(field):
    t = trace(*exchange("a"), *exchange("b", error=False), note(), **{field: "failed"})
    assert attribute_trajectory_failure(t).failed


def test_hanging_call_survives_later_success_on_same_tool():
    t = trace(calls(invoke("lost")), *exchange("ok", error=False), note())
    assert_root(attribute_trajectory_failure(t), 0, "unpaired_tool_call")


def test_last_parallel_call_is_missing():
    t = trace(calls(invoke("a"), invoke("b")), results(answer("a")))
    assert_root(attribute_trajectory_failure(t), 0, "unpaired_tool_call")


@pytest.mark.parametrize("error", [False, True])
def test_orphan_result_without_prior_call(error):
    assert_root(
        attribute_trajectory_failure(trace(note(), results(answer("never", error)))),
        1,
        "unpaired_tool_call",
    )


def test_future_call_cannot_pair_an_earlier_orphan():
    t = trace(results(answer("x")), *exchange("x", error=False))
    r = attribute_trajectory_failure(t)
    assert_root(r, 0, "unpaired_tool_call")
    assert edges(r, "call_to_result") == {(1, 2)}


def test_duplicate_result_consumes_only_one_invocation():
    t = trace(*exchange("a", error=False), results(answer("a")))
    assert_root(attribute_trajectory_failure(t), 2, "unpaired_tool_call")


def test_reused_id_pairs_disjoint_lifetimes():
    t = trace(*exchange("shared", "read", error=False), *exchange("shared", "write"))
    r = attribute_trajectory_failure(t)
    assert_root(r, 3, "tool_execution_error")
    assert edges(r, "call_to_result") == {(0, 1), (2, 3)}


def test_reused_id_with_missing_second_result():
    t = trace(*exchange("same", error=False), calls(invoke("same")))
    assert_root(attribute_trajectory_failure(t), 2, "unpaired_tool_call")


def test_overlapping_duplicate_ids_consume_distinct_calls():
    t = trace(
        calls(invoke("same")),
        calls(invoke("same")),
        results(answer("same")),
        results(answer("same")),
    )
    r = attribute_trajectory_failure(t)
    assert_healthy(r, 4)
    paired = edges(r, "call_to_result")
    assert len(paired) == 2
    assert {s for s, _ in paired} == {0, 1}
    assert {d for _, d in paired} == {2, 3}


def test_identical_arguments_form_loop():
    t = trace(note(), *exchange("a"), *exchange("b"), *exchange("c"), note())
    r = attribute_trajectory_failure(t)
    assert_root(r, 1, "repeated_error_loop")
    assert edges(r, "error_to_retry")


def test_nested_object_key_order_does_not_split_signature():
    t = trace(
        *exchange("one", args={"n": {"a": [1, 2], "b": 0}}),
        *exchange("two", args={"n": {"b": 0, "a": [1, 2]}}),
    )
    assert_root(attribute_trajectory_failure(t, loop_threshold=2), 0, "repeated_error_loop")


def test_array_order_is_part_of_signature():
    t = trace(*exchange("one", args={"n": [0, 1]}), *exchange("two", args={"n": [1, 0]}))
    assert_root(attribute_trajectory_failure(t, loop_threshold=2), 0, "retry_exhaustion")


def test_retry_exhaustion_with_distinct_arguments():
    t = trace(
        note(),
        *exchange("a", args={"n": 0}),
        *exchange("b", args={"n": 1}),
        *exchange("c", args={"n": 2}),
        note(),
    )
    assert_root(attribute_trajectory_failure(t), 1, "retry_exhaustion")


def test_identical_signature_can_recur_with_other_work_between():
    t = trace(*exchange("a"), *exchange("ok", "save", error=False), *exchange("b"), *exchange("c"))
    assert_root(attribute_trajectory_failure(t), 0, "repeated_error_loop")


def test_increasing_threshold_changes_root():
    t = trace(*exchange("a"), *exchange("b"), *exchange("c"))
    assert_root(attribute_trajectory_failure(t, loop_threshold=4), 1, "tool_execution_error")


def test_distinct_tools_do_not_pool_attempts():
    t = trace(*exchange("a", "read"), *exchange("b", "search"), *exchange("c", "save"))
    assert_root(attribute_trajectory_failure(t), 1, "tool_execution_error")


@pytest.mark.parametrize(
    "phrase",
    [
        "POLICY DENIED",
        "bLoCkEd By GuArD",
        "Permission denied",
        "SANDBOX DENIED",
        "GuardRail",
        "Budget exceeded",
        "circuit breaker OPEN",
    ],
)
def test_policy_phrases_in_error_result(phrase):
    t = trace(note(), *exchange("a", text=f"tool aborted ({phrase}): details"), note())
    assert_root(attribute_trajectory_failure(t), 2, "policy_or_guard_block")


def test_policy_marker_in_metadata_alone():
    t = trace(note(), reason="sandbox denied")
    assert_root(attribute_trajectory_failure(t), 0, "policy_or_guard_block")


def test_false_guard_flag():
    assert_healthy(attribute_trajectory_failure(trace(note(), guard_blocked=False)), 1)


def test_enabled_guard_configuration_contains_no_denial():
    assert_healthy(attribute_trajectory_failure(trace(note(), guardrail_enabled=True)), 1)


def test_success_returning_policy_documentation():
    t = trace(*exchange("ok", error=False, text="manual includes the term 'policy denied'"))
    assert_healthy(attribute_trajectory_failure(t), 2)


def test_failure_token_flows_to_subsequent_failing_call():
    t = trace(
        *exchange("a", text="Could not parse artifact E_ART_174"),
        *exchange("b", "save", {"ref": ["E_ART_174"]}, text="invalid reference"),
    )
    r = attribute_trajectory_failure(t)
    assert_root(r, 1, "tool_execution_error")
    assert (1, 2) in edges(r, "arg_or_artifact_flow")
    assert any(b.turn_index == 3 and b.category == "downstream_cascade" for b in r.blames)
    assert edges(r, "error_to_cascade")


def test_artifact_dependencies_point_forward_only():
    t = trace(
        *exchange("a", args={"ref": "AFTER_ONLY"}, text="FIRST_ONLY"),
        *exchange("b", "other", {"v": "FIRST_ONLY"}, text="AFTER_ONLY"),
    )
    r = attribute_trajectory_failure(t)
    assert (1, 2) in edges(r, "arg_or_artifact_flow")
    assert all(e.source_turn < e.target_turn for e in r.causal_edges)


def test_error_artifacts_from_two_sources_converge_on_one_call():
    t = trace(
        *exchange("a", "load", text="file ERR_A missing"),
        *exchange("b", "parse", text="record ERR_B corrupt"),
        *exchange("c", "merge", {"previous": ["ERR_A", "ERR_B"]}, text="merge failed"),
    )
    r = attribute_trajectory_failure(t)
    assert {(1, 4), (3, 4)} <= edges(r, "arg_or_artifact_flow")


@pytest.mark.parametrize("field", ["status", "outcome"])
def test_failed_metadata_without_concrete_error(field):
    t = trace(*exchange("ok", error=False), note(), **{field: "failed"})
    assert_root(attribute_trajectory_failure(t), 2, "unknown")


def test_empty_failed_metadata_has_no_imaginary_turn():
    r = attribute_trajectory_failure(trace(status="failed"))
    assert r.failed and r.root_cause_turn is None and r.blames == ()
    assert r.counterfactual.repair_turn_index is None
    assert r.counterfactual.wasted_turns_after_root == 0


def test_explicit_status_does_not_mask_specific_error():
    r = attribute_trajectory_failure(trace(*exchange("f"), note(), outcome="failed"))
    assert_root(r, 1, "tool_execution_error")


@pytest.mark.parametrize("index", [-50, -1, 1, 200])
def test_failure_turn_bounds(index):
    with pytest.raises(ValueError):
        attribute_trajectory_failure(trace(note()), failure_turn=index)


def test_empty_window_rejects_explicit_index_zero():
    with pytest.raises(ValueError):
        attribute_trajectory_failure(trace(), failure_turn=0)


@pytest.mark.parametrize("limit", [-4, 0, 1])
def test_invalid_loop_threshold_even_for_clean_trace(limit):
    with pytest.raises(ValueError):
        attribute_trajectory_failure(trace(), loop_threshold=limit)


def test_clean_cut_before_first_fault():
    assert_healthy(attribute_trajectory_failure(trace(note(), *exchange("f")), failure_turn=0), 1)


def test_cut_separates_call_and_its_result():
    t = trace(note(), *exchange("ok", error=False))
    assert_root(attribute_trajectory_failure(t, failure_turn=1), 1, "unpaired_tool_call")
    assert_healthy(attribute_trajectory_failure(t), 3)


def test_cut_separates_failure_and_recovery():
    t = trace(*exchange("a"), *exchange("b", error=False))
    assert_root(attribute_trajectory_failure(t, failure_turn=1), 1, "tool_execution_error")


def test_waste_counts_only_strict_suffix_of_window():
    t = trace(note(90), calls(invoke("x")), results(answer("x", True)), note(4), note(7), note(99))
    cf = attribute_trajectory_failure(t, failure_turn=4).counterfactual
    assert (
        cf.repair_turn_index,
        cf.preserved_prefix_turns,
        cf.wasted_turns_after_root,
        cf.wasted_tokens_after_root,
    ) == (2, 2, 2, 15)


def test_only_blame_is_unit_mass():
    r = attribute_trajectory_failure(trace(note(), status="failed"))
    assert [(b.turn_index, b.blame_score) for b in r.blames] == [(0, 1.0)]


def test_blame_mass_sorting_and_roles_on_many_failures():
    turns = tuple(t for i in range(31) for t in exchange(str(i), f"tool-{i}", text="E42"))
    r = attribute_trajectory_failure(trace(*turns))
    assert len(r.blames) > 1
    assert sum(b.is_root_cause for b in r.blames) == 1
    assert r.blames[0].is_root_cause
    assert r.blames[0].blame_score > max(b.blame_score for b in r.blames[1:])
    assert math.fsum(b.blame_score for b in r.blames) == pytest.approx(1.0, abs=1e-6)
    assert list(r.blames) == sorted(r.blames, key=lambda b: (-b.blame_score, b.turn_index))
    assert all(b.role == turns[b.turn_index].role for b in r.blames)


def test_report_round_trips_and_digest_covers_payload():
    t = trace(*exchange("id", text="échec"), note(2))
    r = attribute_trajectory_failure(t)
    assert r.schema_version == "1.3.0" and r.trajectory_id == t.trajectory_id
    assert re.fullmatch("[0-9a-f]{64}", r.report_sha256)
    assert r.report_sha256 == digest(r, "report_sha256")
    assert r == AttributionReport.model_validate_json(r.model_dump_json())
    assert r == attribute_trajectory_failure(Trajectory.model_validate_json(t.model_dump_json()))


def test_report_digest_depends_on_trajectory_id():
    t = trace(note())
    other = t.model_copy(update={"trajectory_id": "independent"})
    assert (
        attribute_trajectory_failure(t).report_sha256
        != attribute_trajectory_failure(other).report_sha256
    )


def test_default_locator_equals_report_prefix():
    t = trace(*exchange("x", malformed=True), note(6))
    assert locate_minimal_counterfactual_prefix(t) == attribute_trajectory_failure(t).counterfactual


def test_empty_locator_performs_no_probe():
    def forbidden(prefix):
        pytest.fail("predicate called for empty trajectory")

    cf = locate_minimal_counterfactual_prefix(trace(), predicate=forbidden)
    assert cf == CounterfactualPrefix(
        preserved_prefix_turns=0, wasted_turns_after_root=0, wasted_tokens_after_root=0
    )


def test_healthy_full_probe_short_circuits_even_if_shorter_prefix_would_fail():
    t = trace(note(1), note(2), note(3), label="a")
    seen = []

    def healthy(prefix):
        seen.append(prefix)
        return prefix == t

    cf = locate_minimal_counterfactual_prefix(t, predicate=healthy)
    assert seen == [t]
    assert cf == CounterfactualPrefix(
        preserved_prefix_turns=3,
        wasted_turns_after_root=0,
        wasted_tokens_after_root=0,
        search_probes=1,
    )


@pytest.mark.parametrize("bad_length", [1, 2, 15, 32, 33, 49, 63, 64])
def test_bisection_probe_count_and_boundary(bad_length):
    t = trace(*(note(i) for i in range(64)), batch="preserve")
    seen = []

    def healthy(prefix):
        length = len(prefix.turns)
        seen.append(length)
        assert prefix.turns == t.turns[:length]
        assert (prefix.trajectory_id, prefix.metadata) == (t.trajectory_id, t.metadata)
        return length < bad_length

    cf = locate_minimal_counterfactual_prefix(t, predicate=healthy)
    assert seen[0] == 64 and cf.search_probes == len(seen) <= 9
    assert cf.monotonic_verified
    assert cf.repair_turn_index == cf.preserved_prefix_turns == bad_length - 1
    assert cf.wasted_turns_after_root == 64 - bad_length
    assert cf.wasted_tokens_after_root == sum(i + 2 for i in range(bad_length, 64))


def test_nonmonotone_detects_failure_recovery_and_relapse():
    t = trace(*(note(i) for i in range(4)))
    seen = []

    def healthy(prefix):
        length = len(prefix.turns)
        seen.append(length)
        return length == 2

    cf = locate_minimal_counterfactual_prefix(t, predicate=healthy)
    assert cf.repair_turn_index == cf.preserved_prefix_turns == 0
    assert not cf.monotonic_verified and cf.search_probes == len(seen)
    assert (cf.wasted_turns_after_root, cf.wasted_tokens_after_root) == (3, 12)


def test_single_failing_turn_has_empty_suffix():
    cf = locate_minimal_counterfactual_prefix(trace(note(200)), predicate=lambda _: False)
    assert cf.repair_turn_index == 0 and cf.search_probes == 1 and cf.monotonic_verified
    assert (
        cf.preserved_prefix_turns == cf.wasted_turns_after_root == cf.wasted_tokens_after_root == 0
    )


def test_empty_summary_defaults_and_hash():
    s = summarize_failure_attributions([])
    assert s.schema_version == "1.3.0"
    assert s.total_trajectories == s.failed_trajectories == 0 and s.category_counts == {}
    assert (s.mean_wasted_turns, s.mean_wasted_tokens, s.mean_preserved_prefix_ratio) == (0, 0, 1)
    assert s.summary_sha256 == digest(s, "summary_sha256")


def test_all_healthy_summary():
    s = summarize_failure_attributions([attribute_trajectory_failure(trace(note()))] * 3)
    assert s.total_trajectories == 3 and s.failed_trajectories == 0
    assert s.category_counts == {}
    assert (s.mean_wasted_turns, s.mean_wasted_tokens, s.mean_preserved_prefix_ratio) == (0, 0, 1)


@pytest.mark.parametrize("append_clean", [False, True])
def test_failed_only_means_sorted_counts_rounding_and_order_independent_digest(append_clean):
    reports = [
        attribute_trajectory_failure(trace(note(), *exchange("bad"), note(9))),
        attribute_trajectory_failure(trace(*exchange("m", malformed=True), note(1))),
        attribute_trajectory_failure(trace(note(), note(), outcome="failed")),
    ]
    if append_clean:
        reports.append(attribute_trajectory_failure(trace(*(note(i) for i in range(50)))))
    s = summarize_failure_attributions(reports)
    assert (s.total_trajectories, s.failed_trajectories) == (len(reports), 3)
    assert list(s.category_counts.items()) == [
        ("malformed_tool_args", 1),
        ("tool_execution_error", 1),
        ("unknown", 1),
    ]
    assert s.mean_wasted_turns == 1.0
    assert s.mean_wasted_tokens == 4.666667
    assert s.mean_preserved_prefix_ratio == 0.333333
    assert s.summary_sha256 == digest(s, "summary_sha256")
    assert s == summarize_failure_attributions(tuple(reversed(reports)))


def test_summary_counts_repeated_category_and_excludes_recovered_loop():
    healed = trace(*exchange("e1"), *exchange("e2"), *exchange("e3"), *exchange("ok", error=False))
    failed = attribute_trajectory_failure(trace(results(answer("orphan"))))
    s = summarize_failure_attributions([failed, attribute_trajectory_failure(healed), failed])
    assert (s.total_trajectories, s.failed_trajectories) == (3, 2)
    assert s.category_counts == {"unpaired_tool_call": 2}
