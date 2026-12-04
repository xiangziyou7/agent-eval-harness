"""Public-contract tests for failure attribution over normalized trajectories."""

import hashlib
import json
import re
from itertools import permutations, product
from math import ceil, log2

import pytest

from agent_eval_harness.attribution import (
    AttributionReport,
    CounterfactualPrefix,
    attribute_trajectory_failure,
    locate_minimal_counterfactual_prefix,
    summarize_failure_attributions,
)
from agent_eval_harness.trajectory import (
    ToolCall,
    ToolResult,
    Trajectory,
    Turn,
    from_anthropic_messages,
)


def call(key="a", name="read", args=None, malformed=False):
    return ToolCall(
        call_id=key,
        name=name,
        arguments={} if args is None else args,
        malformed_arguments=malformed,
    )


def result(key="a", error=True, content="I/O error", name=None):
    return ToolResult(call_id=key, is_error=error, content=content, name=name)


def calls(*items):
    return Turn(role="assistant", tool_calls=items)


def results(*items):
    return Turn(role="tool", tool_results=items)


def exchange(key="a", *, name="read", args=None, error=True, malformed=False, content="I/O error"):
    return calls(call(key, name, args, malformed)), results(result(key, error, content))


def text_turn(index=0):
    return Turn(role="user", content=str(index), input_tokens=2 * index, output_tokens=index)


def trajectory(*turns, **metadata):
    return Trajectory(trajectory_id="样本", turns=turns, metadata=metadata)


def attributed(*turns, **options):
    return attribute_trajectory_failure(trajectory(*turns), **options)


def assert_clean(report, length):
    assert report.failed is False
    assert report.root_cause_turn is report.root_cause_category is None
    assert report.blames == ()
    assert report.counterfactual == CounterfactualPrefix(
        preserved_prefix_turns=length,
        wasted_turns_after_root=0,
        wasted_tokens_after_root=0,
    )


def assert_root(report, index, category):
    assert report.failed is True
    assert (report.root_cause_turn, report.root_cause_category) == (index, category)
    roots = [b for b in report.blames if b.is_root_cause]
    assert len(roots) == 1
    assert (roots[0].turn_index, roots[0].category) == (index, category)
    assert report.counterfactual.repair_turn_index == index
    assert report.counterfactual.preserved_prefix_turns == index


def edges(report, relation):
    return [
        (e.source_turn, e.target_turn, e.call_id)
        for e in report.causal_edges
        if e.relation == relation
    ]


def assert_digest(model, field):
    raw = model.model_dump(mode="json")
    digest = raw.pop(field)
    wire = json.dumps(raw, sort_keys=True, separators=(",", ":"), allow_nan=False)
    assert re.fullmatch("[0-9a-f]{64}", digest)
    assert digest == hashlib.sha256(wire.encode("utf-8")).hexdigest()


def test_empty_history():
    assert_clean(attributed(), 0)


def test_clean_paired_results_in_reverse_order():
    report = attributed(
        calls(call("a"), call("b")), results(result("b", False), result("a", False))
    )
    assert_clean(report, 2)


def test_success_with_denial_text_is_healthy():
    assert_clean(attributed(*exchange(error=False, content="policy denied")), 2)


def test_chat_mention_of_guardrail_is_healthy():
    assert_clean(
        attributed(Turn(role="assistant", content="A guardrail blocked that yesterday")), 1
    )


@pytest.mark.parametrize("threshold", [-128, 0, 1])
def test_invalid_threshold_on_empty_window(threshold):
    with pytest.raises(ValueError):
        attributed(loop_threshold=threshold)


@pytest.mark.parametrize(("count", "stop"), [(0, 0), (1, -1), (1, 1), (3, 9)])
def test_invalid_failure_turn(count, stop):
    with pytest.raises(ValueError):
        attributed(*(text_turn(i) for i in range(count)), failure_turn=stop)


def test_turn_zero_failure_owns_no_preserved_tokens_or_turns():
    report = attributed(results(result(error=False)), text_turn(1), text_turn(2))
    assert_root(report, 0, "unpaired_tool_call")
    assert report.counterfactual.wasted_turns_after_root == 2
    assert report.counterfactual.wasted_tokens_after_root == 9


def test_last_turn_failure_excludes_its_own_token_usage():
    last = results(result()).model_copy(update={"input_tokens": 2**48, "output_tokens": 7})
    report = attributed(text_turn(9), calls(call()), last)
    assert_root(report, 2, "tool_execution_error")
    assert report.counterfactual.wasted_turns_after_root == 0
    assert report.counterfactual.wasted_tokens_after_root == 0


def test_malformed_call_precedes_matching_denial():
    report = attributed(text_turn(), *exchange(malformed=True, content="Sandbox denied"))
    assert_root(report, 1, "malformed_tool_args")
    assert (1, 2, "a") in edges(report, "call_to_result")


def test_anthropic_malformed_arguments_reach_attribution():
    t = from_anthropic_messages(
        "native-adapter",
        [
            {
                "role": "assistant",
                "content": [{"type": "tool_use", "id": "a", "name": "r", "input": []}],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "a",
                        "is_error": True,
                        "content": "bad input",
                    },
                ],
            },
        ],
    )
    assert_root(attribute_trajectory_failure(t), 0, "malformed_tool_args")


@pytest.mark.parametrize(
    "marker",
    [
        "policy denied",
        "blocked by guard",
        "permission denied",
        "sandbox denied",
        "guardrail",
        "budget exceeded",
        "circuit breaker",
    ],
)
def test_policy_markers_inside_multiline_errors(marker):
    report = attributed(*exchange(content=f"tool log\n{marker.upper()}\nend"))
    assert_root(report, 1, "policy_or_guard_block")
    assert (0, 1, "a") in edges(report, "call_to_result")


def test_dangling_call_after_success_on_different_call_id():
    assert_root(attributed(*exchange(error=False), calls(call("b"))), 2, "unpaired_tool_call")


def test_future_call_cannot_retroactively_pair_orphan_result():
    report = attributed(results(result("x", False)), *exchange("x", error=False))
    assert_root(report, 0, "unpaired_tool_call")


def test_duplicate_id_keeps_unanswered_second_slot():
    report = attributed(calls(call()), calls(call()), results(result(error=False)))
    assert_root(report, 1, "unpaired_tool_call")


def test_extra_success_result_is_orphan():
    assert_root(
        attributed(*exchange(error=False), results(result(error=False))), 2, "unpaired_tool_call"
    )


def test_late_result_consumes_only_matching_pending_id():
    report = attributed(calls(call("open")), calls(call("done")), results(result("done", False)))
    assert_root(report, 0, "unpaired_tool_call")


def test_error_without_result_tool_name():
    report = attributed(*exchange())
    assert_root(report, 1, "tool_execution_error")
    assert report.blames[0].role == "tool"
    assert (0, 1, "a") in edges(report, "call_to_result")


def test_same_turn_competing_results_break_tie_by_invoking_call_order():
    report = attributed(
        calls(call("z", "first"), call("a", "second")),
        results(result("a"), result("z", content="POLICY DENIED")),
    )
    assert_root(report, 1, "policy_or_guard_block")
    assert {(0, 1, "z"), (0, 1, "a")} <= set(edges(report, "call_to_result"))


def test_self_healing_changes_args_and_uses_call_name():
    assert_clean(
        attributed(*exchange(args={"x": 1}), *exchange("b", args={"x": 2}, error=False)), 4
    )


def test_malformed_call_recovered_by_later_valid_call():
    assert_clean(attributed(*exchange(malformed=True), *exchange("b", error=False)), 4)


def test_late_acknowledgement_of_malformed_call_does_not_reopen_repaired_failure():
    report = attributed(
        calls(call("old", malformed=True)),
        *exchange("new", error=False),
        results(result("old", False)),
    )
    assert_clean(report, 4)


def test_recovery_repairs_arguments_but_cannot_supply_missing_result():
    report = attributed(calls(call("old", malformed=True)), *exchange("new", error=False))
    assert_root(report, 0, "unpaired_tool_call")


def test_policy_denial_then_success():
    assert_clean(attributed(*exchange(content="Permission Denied"), *exchange("b", error=False)), 4)


def test_other_tool_success_does_not_repair_failure():
    report = attributed(*exchange(), *exchange("b", name="write", error=False))
    assert_root(report, 1, "tool_execution_error")


def test_late_success_from_earlier_invocation_is_not_a_retry():
    report = attributed(calls(call("old")), *exchange("new"), results(result("old", False)))
    assert_root(report, 2, "tool_execution_error")


def test_out_of_order_success_clears_only_older_failures():
    report = attributed(
        *exchange("first"),
        calls(call("middle")),
        *exchange("last"),
        results(result("middle", False)),
    )
    assert_root(report, 4, "tool_execution_error")
    assert all(b.turn_index >= 4 for b in report.blames)


def test_every_three_call_completion_order_against_pairwise_recovery_definition():
    # Events 0..2 invoke the calls. Events 3..5 return their respective results.
    for order in permutations(range(6)):
        invoked = [order.index(i) for i in range(3)]
        completed = [order.index(i + 3) for i in range(3)]
        if any(c > r for c, r in zip(invoked, completed)):
            continue
        for errors in product((False, True), repeat=3):
            turns = [calls(call(str(i))) for i in range(3)]
            turns.extend(results(result(str(i), error)) for i, error in enumerate(errors))
            report = attributed(*(turns[event] for event in order), loop_threshold=4)
            unresolved = [
                completed[i]
                for i in range(3)
                if errors[i]
                and not any(
                    not errors[j] and invoked[j] > invoked[i] and completed[j] > completed[i]
                    for j in range(3)
                )
            ]
            if unresolved:
                assert_root(report, min(unresolved), "tool_execution_error")
            else:
                assert_clean(report, 6)


def test_recovered_history_does_not_leak_into_unresolved_chain():
    report = attributed(*exchange(), *exchange("b", error=False), *exchange("c", name="write"))
    assert_root(report, 5, "tool_execution_error")
    assert {b.turn_index for b in report.blames} == {5}
    assert all(e.source_turn >= 4 for e in report.causal_edges)


def test_recovery_prunes_history_even_if_other_tool_already_failed():
    report = attributed(*exchange(), *exchange("b", name="write"), *exchange("c", error=False))
    assert_root(report, 3, "tool_execution_error")
    assert not any(e.call_id == "a" for e in report.causal_edges)


def test_truncation_excludes_later_recovery_and_later_tokens():
    turns = (*exchange(), text_turn(13), *exchange("b", error=False), text_turn(10**8))
    assert_clean(attributed(*turns), 6)
    truncated = attributed(*turns, failure_turn=2)
    assert_root(truncated, 1, "tool_execution_error")
    assert truncated.counterfactual.wasted_turns_after_root == 1
    assert truncated.counterfactual.wasted_tokens_after_root == 39
    assert truncated == attributed(*turns[:3], failure_turn=2)


def test_cut_between_invocation_and_result():
    assert_root(attributed(*exchange(error=False), failure_turn=0), 0, "unpaired_tool_call")


def test_threshold_exactly_distinguishes_two_identical_failures():
    turns = (*exchange("one"), *exchange("two"))
    assert attributed(*turns, loop_threshold=2).root_cause_category == "repeated_error_loop"
    assert_root(attributed(*turns, loop_threshold=4), 1, "tool_execution_error")


def test_canonical_nested_unicode_arguments_ignore_insertion_order():
    one = {"树": [{"β": 1, "a": 2}], "b": False}
    two = {"b": False, "树": [{"a": 2, "β": 1}]}
    turns = (
        text_turn(),
        *exchange("a", args=one),
        *exchange("b", args=two),
        *exchange("c", args=one),
    )
    report = attributed(*turns)
    assert report.root_cause_category == "repeated_error_loop"
    assert report.root_cause_turn in (1, 2)
    assert edges(report, "error_to_retry")


def test_list_order_and_json_scalar_types_distinguish_signatures():
    report = attributed(
        *exchange("a", args={"v": [1, 2]}),
        *exchange("b", args={"v": [2, 1]}),
        *exchange("c", args={"v": [True, 2]}),
    )
    assert report.root_cause_category == "retry_exhaustion"
    assert report.root_cause_turn in (0, 1)


def test_varying_args_below_threshold_are_plain_errors():
    turns = (*exchange("a", args={"n": 0}), *exchange("b", args={"n": 1}))
    assert_root(attributed(*turns, loop_threshold=4), 1, "tool_execution_error")
    assert attributed(*turns, loop_threshold=2).root_cause_category == "retry_exhaustion"


def test_distinct_tools_with_identical_args_do_not_make_a_loop():
    report = attributed(*exchange("a", name="read"), *exchange("b", name="write"), loop_threshold=2)
    assert_root(report, 1, "tool_execution_error")


def test_loop_can_recover_after_crossing_threshold():
    turns = (*exchange("a"), *exchange("b"), *exchange("c"), *exchange("d", error=False))
    assert_clean(attributed(*turns), 8)


def test_recovered_failures_do_not_count_toward_next_threshold():
    report = attributed(
        *exchange("a"), *exchange("b", error=False), *exchange("c"), loop_threshold=2
    )
    assert_root(report, 5, "tool_execution_error")
    assert not edges(report, "error_to_retry")


def test_interleaved_tools_preserve_retry_signature_history():
    turns = (
        *exchange("a"),
        *exchange("x", name="write", error=False),
        *exchange("b"),
        *exchange("y", name="write", error=False),
        *exchange("c"),
    )
    report = attributed(*turns)
    assert report.root_cause_turn in (0, 1)
    assert report.root_cause_category == "repeated_error_loop"


def test_independent_later_failure_is_linked_as_cascade():
    report = attributed(*exchange(), *exchange("b", name="write"))
    assert_root(report, 1, "tool_execution_error")
    assert any(b.turn_index == 3 and b.category == "downstream_cascade" for b in report.blames)
    assert any(s == 1 and t == 3 for s, t, _ in edges(report, "error_to_cascade"))


def test_scores_and_role_alignment_over_many_failures():
    turns = tuple(t for i in range(257) for t in exchange(str(i), name=f"tool-{i}"))
    report = attributed(*turns)
    assert_root(report, 1, "tool_execution_error")
    scores = [(b.blame_score, b.turn_index) for b in report.blames]
    assert len(scores) >= 2
    assert scores == sorted(scores, key=lambda pair: (-pair[0], pair[1]))
    assert scores[0][0] > max(s for s, _ in scores[1:])
    assert abs(sum(s for s, _ in scores) - 1.0) <= 1e-6
    assert all(b.role == turns[b.turn_index].role for b in report.blames)


@pytest.mark.parametrize("key", ["status", "outcome"])
def test_metadata_failure_on_empty_window(key):
    report = attribute_trajectory_failure(trajectory(**{key: "failed"}))
    assert report.failed
    assert report.root_cause_category == "unknown"
    assert report.root_cause_turn is None
    assert not report.blames
    assert report.counterfactual == CounterfactualPrefix(
        preserved_prefix_turns=0,
        wasted_turns_after_root=0,
        wasted_tokens_after_root=0,
    )


@pytest.mark.parametrize("key", ["status", "outcome"])
def test_metadata_failure_on_nonempty_clean_window(key):
    t = trajectory(text_turn(4), text_turn(8), **{key: "failed"})
    report = attribute_trajectory_failure(t)
    assert_root(report, 1, "unknown")
    assert report.blames[0].blame_score == 1.0
    assert report.counterfactual.wasted_tokens_after_root == 0


def test_metadata_failure_overrides_successful_retry():
    t = trajectory(*exchange(), *exchange("b", error=False), outcome="failed")
    assert attribute_trajectory_failure(t).failed


def test_prefix_search_without_predicate_delegates_for_both_outcomes():
    for t in (trajectory(text_turn(3)), trajectory(*exchange(), text_turn(4))):
        assert (
            locate_minimal_counterfactual_prefix(t)
            == attribute_trajectory_failure(t).counterfactual
        )


def test_empty_prefix_never_calls_predicate():
    cf = locate_minimal_counterfactual_prefix(
        trajectory(), predicate=lambda _: pytest.fail("probe")
    )
    assert cf == CounterfactualPrefix(
        preserved_prefix_turns=0,
        wasted_turns_after_root=0,
        wasted_tokens_after_root=0,
    )


def test_full_healthy_predicate_short_circuits_even_with_failing_short_prefixes():
    t = trajectory(text_turn(), text_turn(1), scope="preserve")
    probes = []

    def only_full(prefix):
        probes.append(prefix)
        return prefix == t

    cf = locate_minimal_counterfactual_prefix(t, predicate=only_full)
    assert probes == [t]
    assert cf == CounterfactualPrefix(
        preserved_prefix_turns=2,
        wasted_turns_after_root=0,
        wasted_tokens_after_root=0,
        search_probes=1,
    )


@pytest.mark.parametrize(("n", "k"), [(1, 0), (9, 0), (9, 8), (4097, 2049)])
def test_monotone_boundary_accounting_and_memoization(n, k):
    t = trajectory(*(text_turn(i) for i in range(n)), scope="preserve")
    seen = set()

    def healthy(prefix):
        size = len(prefix.turns)
        assert prefix.metadata == t.metadata and prefix.trajectory_id == t.trajectory_id
        assert prefix.turns == t.turns[:size]
        assert 1 <= size <= n and size not in seen
        seen.add(size)
        return size <= k

    cf = locate_minimal_counterfactual_prefix(t, predicate=healthy)
    assert cf.repair_turn_index == cf.preserved_prefix_turns == k
    assert cf.wasted_turns_after_root == n - k - 1
    assert cf.wasted_tokens_after_root == 3 * sum(range(k + 1, n))
    assert cf.monotonic_verified
    assert cf.search_probes == len(seen) <= 5 * ceil(log2(n + 1)) + 3


@pytest.mark.parametrize(
    "health",
    [
        [True, False, True, False],
        [False, True, True, False],
        [True, False, True, True, True, False, False, False],
    ],
)
def test_nonmonotone_fallback_recovers_first_failure_and_flags_reversal(health):
    t = trajectory(*(text_turn(i) for i in range(len(health))))
    seen = set()

    def predicate(prefix):
        size = len(prefix.turns)
        assert size not in seen
        seen.add(size)
        return health[size - 1]

    cf = locate_minimal_counterfactual_prefix(t, predicate=predicate)
    first = health.index(False)
    assert cf.repair_turn_index == cf.preserved_prefix_turns == first
    assert cf.monotonic_verified is False
    assert cf.search_probes == len(seen)
    assert cf.wasted_tokens_after_root == 3 * sum(range(first + 1, len(health)))


def test_repeated_calls_and_json_roundtrip_have_identical_canonical_hash():
    t = trajectory(*exchange("α", args={"ü": ["读"]}))
    report = attribute_trajectory_failure(t)
    restored = Trajectory.model_validate_json(t.model_dump_json())
    assert report == attribute_trajectory_failure(restored) == attribute_trajectory_failure(t)
    assert report == AttributionReport.model_validate_json(report.model_dump_json())
    assert_digest(report, "report_sha256")


def test_one_wasted_token_changes_report_hash():
    turns = (*exchange(), text_turn())
    before = attributed(*turns)
    changed = attributed(*turns[:2], turns[2].model_copy(update={"output_tokens": 1}))
    assert before.report_sha256 != changed.report_sha256
    assert (
        changed.counterfactual.wasted_tokens_after_root
        == before.counterfactual.wasted_tokens_after_root + 1
    )


def test_trajectory_identity_is_hashed_even_when_empty():
    t = trajectory()
    other = t.model_copy(update={"trajectory_id": "other"})
    assert (
        attribute_trajectory_failure(t).report_sha256
        != attribute_trajectory_failure(other).report_sha256
    )


def test_empty_corpus():
    summary = summarize_failure_attributions([])
    assert summary.total_trajectories == summary.failed_trajectories == 0
    assert summary.category_counts == {}
    assert summary.mean_wasted_turns == summary.mean_wasted_tokens == 0
    assert summary.mean_preserved_prefix_ratio == 1.0
    assert_digest(summary, "summary_sha256")


def test_passing_corpus_preserves_all_nonempty_prefixes():
    summary = summarize_failure_attributions(
        [attributed(text_turn()), attributed(*exchange(error=False))]
    )
    assert (summary.total_trajectories, summary.failed_trajectories) == (2, 0)
    assert summary.category_counts == {}
    assert summary.mean_wasted_turns == summary.mean_wasted_tokens == 0
    assert summary.mean_preserved_prefix_ratio == 1


def test_all_failing_corpus_uses_per_window_ratios_and_rounds_once():
    reports = [
        attributed(*exchange(), text_turn(3)),
        attributed(text_turn(), calls(call())),
        attributed(*exchange(), text_turn(1), text_turn(2), text_turn(3)),
    ]
    summary = summarize_failure_attributions(reports)
    assert (summary.total_trajectories, summary.failed_trajectories) == (3, 3)
    assert summary.mean_wasted_turns == round(4 / 3, 6)
    assert summary.mean_wasted_tokens == 9
    assert summary.mean_preserved_prefix_ratio == round((1 / 3 + 1 / 2 + 1 / 5) / 3, 6)


def test_mixed_corpus_counts_root_only_and_sorts_categories():
    reports = [
        attributed(text_turn()),
        attributed(*exchange(content="GUARDRAIL")),
        attributed(*exchange()),
        attributed(calls(call())),
        attributed(*exchange()),
    ]
    summary = summarize_failure_attributions(reports)
    assert (summary.total_trajectories, summary.failed_trajectories) == (5, 4)
    assert list(summary.category_counts.items()) == [
        ("policy_or_guard_block", 1),
        ("tool_execution_error", 2),
        ("unpaired_tool_call", 1),
    ]
    assert summary == summarize_failure_attributions(reports[::-1])
    assert_digest(summary, "summary_sha256")


def test_zero_turn_corpus_avoids_division_by_zero():
    reports = [attributed(), attribute_trajectory_failure(trajectory(status="failed"))]
    summary = summarize_failure_attributions(reports)
    assert (summary.total_trajectories, summary.failed_trajectories) == (2, 1)
    assert 0 <= summary.mean_preserved_prefix_ratio <= 1
    assert summary.mean_wasted_tokens == summary.mean_wasted_turns == 0


def test_summary_hash_changes_when_one_window_wastes_an_extra_token():
    a = attributed(*exchange(), text_turn())
    b = attributed(*exchange(), Turn(role="user", output_tokens=1))
    assert (
        summarize_failure_attributions([a]).summary_sha256
        != summarize_failure_attributions([b]).summary_sha256
    )
