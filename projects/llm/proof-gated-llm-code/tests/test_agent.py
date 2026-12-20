"""The loop, offline. No API key is needed."""
import src.agent as agent
from src.agent import build_prompt, extract_code, solve
from src.tasks import TASKS


def test_every_task_is_accepted_offline():
    for name, task in TASKS.items():
        attempts = solve(task)
        assert attempts[-1].report.proved, name


def test_midpoint_needs_three_rounds_offline():
    attempts = solve(TASKS["midpoint"])
    assert [a.report.proved for a in attempts] == [False, False, True]


def test_feedback_from_a_failed_round_reaches_the_next_prompt(monkeypatch):
    prompts = []
    replies = iter([
        "```python\ndef midpoint(lo: u32, hi: u32) -> u32:\n    return (lo + hi) // 2\n```",
        "Here you go.\n```python\ndef midpoint(lo: u32, hi: u32) -> u32:\n    return lo + (hi - lo) // 2\n```",
    ])

    def fake(prompt):
        prompts.append(prompt)
        return next(replies)

    monkeypatch.setattr(agent, "_ask_gemini", fake)
    attempts = solve(TASKS["midpoint"], live=True)
    assert attempts[-1].report.proved and len(attempts) == 2
    assert "rejected" not in prompts[0]
    assert "lo + hi does not overflow u32: FAILED for lo = 1, hi = 4294967295" in prompts[1]


def test_prompt_states_contract_and_helpers():
    p = build_prompt(TASKS["max_u8"])
    assert "ensures: result == larger(x, y)" in p
    assert "larger(x, y) is the larger of x and y" in p
    assert "is_power_of_two(x)" not in p


def test_extract_code_without_fence():
    assert extract_code("def f(x: u8) -> u8:\n    return x") == "def f(x: u8) -> u8:\n    return x"
