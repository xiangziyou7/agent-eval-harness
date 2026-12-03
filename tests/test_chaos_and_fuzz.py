import asyncio
import json
import random

import pytest

from agent_eval_harness import (
    CircuitState,
    HalfOpenCircuitBreaker,
    ReplayDriver,
    compact_trajectory,
    from_anthropic_messages,
    from_openai_messages,
    from_openai_responses,
    verify_trajectory_integrity,
)


def conversation(rng, provider):
    system = {"role": "system", "content": "rules"}
    messages = [system]
    for i in range(rng.randint(2, 7)):
        messages.append({"role": "user", "content": f"query {i}"})
        calls, results = [], []
        for j in range(rng.randint(1, 5)):
            key = f"{i}-{j}"
            name = rng.choice(["read", "find", "rank"])
            args = {"doc": key, "tags": [rng.randint(-5, 5), None]}
            output = rng.choice(["", "brief", "long text " * rng.randint(4, 80)])
            if provider == "openai":
                calls.append({"id": key, "function": {"name": name, "arguments": json.dumps(args)}})
                results.append({"role": "tool", "tool_call_id": key, "content": output})
            elif provider == "anthropic":
                calls.append({"type": "tool_use", "id": key, "name": name, "input": args})
                results.append(
                    {
                        "type": "tool_result",
                        "tool_use_id": key,
                        "content": output,
                        "is_error": rng.choice([True, False]),
                    }
                )
            else:
                calls.append(
                    {
                        "type": "function_call",
                        "call_id": key,
                        "name": name,
                        "arguments": json.dumps(args),
                    }
                )
                results.append({"type": "function_call_output", "call_id": key, "output": output})
        rng.shuffle(results)
        if provider == "openai":
            messages.extend([{"role": "assistant", "tool_calls": calls}, *results])
        elif provider == "anthropic":
            messages.extend(
                [{"role": "assistant", "content": calls}, {"role": "user", "content": results}]
            )
        else:
            messages.extend([*calls, *results])
        if rng.randrange(2):
            messages.append({"role": "assistant", "content": f"found {i}"})
    parse = {
        "openai": from_openai_messages,
        "anthropic": from_anthropic_messages,
        "responses": from_openai_responses,
    }[provider]
    return parse("tree", messages)


@pytest.mark.parametrize("provider", ["openai", "anthropic", "responses"])
@pytest.mark.parametrize("seed", range(40))
def test_seeded_exchange_compaction(provider, seed):
    rng = random.Random(seed)
    t = conversation(rng, provider)
    original = t.model_dump_json()
    assert verify_trajectory_integrity(t).passed
    limits = {
        "max_turns": rng.randrange(len(t.turns) + 1),
        "max_chars": rng.randint(0, 2500),
        "max_tool_result_chars": rng.choice([0, 4, 24, 80, 2048]),
    }
    compact = compact_trajectory(t, **limits)
    assert verify_trajectory_integrity(compact).passed
    assert compact.turns[0] == t.turns[0]
    assert compact_trajectory(compact, **limits) == compact
    assert t.model_dump_json() == original


def test_marker_survives_a_second_tiny_budget():
    t = from_openai_responses(
        "t",
        [
            {"type": "function_call", "call_id": "c", "name": "read", "arguments": "{}"},
            {"type": "function_call_output", "call_id": "c", "output": "x" * 200},
        ],
    )
    limits = {"max_turns": 2, "max_chars": 100, "max_tool_result_chars": 4}
    once = compact_trajectory(t, **limits)
    assert once.turns[-1].tool_results[0].content == "...[truncated 200 chars]"
    assert compact_trajectory(once, **limits) == once


def test_concurrent_replays_release_cancelled_half_open_probe():
    async def exercise():
        tape = ReplayDriver.record("stress", {"read": lambda: "ok"}, lambda p: p.call("read", {}))
        now = [0]
        breaker = HalfOpenCircuitBreaker(
            failure_threshold=1, cooldown_seconds=1, clock=lambda: now[0]
        )

        async def replay(proxy):
            return await proxy.acall("read", {})

        async def cancellation_round():
            breaker.record_failure(breaker.acquire())
            now[0] += 1
            acquired = asyncio.Event()
            release = asyncio.Event()

            async def held(proxy):
                with breaker.probe():
                    acquired.set()
                    await release.wait()
                return await replay(proxy)

            task = asyncio.create_task(ReplayDriver.areplay(tape, held, breaker=breaker))
            try:
                await acquired.wait()
                assert breaker.state == CircuitState.HALF_OPEN
                blocked = await asyncio.gather(
                    *(ReplayDriver.areplay(tape, replay, breaker=breaker) for _ in range(20))
                )
                assert all(not r.passed and r.events[0].status == "circuit_open" for r in blocked)
            finally:
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
            assert breaker.state == CircuitState.OPEN
            now[0] += 1
            recovered = await asyncio.gather(
                *(ReplayDriver.areplay(tape, replay, breaker=breaker) for _ in range(20))
            )
            assert all(
                r.passed and r.final_output == "ok" and r.matched_steps == 1 for r in recovered
            )
            assert breaker.state == CircuitState.CLOSED

        for _ in range(6):
            await cancellation_round()

    asyncio.run(asyncio.wait_for(exercise(), timeout=5))
