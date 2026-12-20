"""The checker must accept correct code and reject wrong code, with the right
counterexample. No API key is needed."""
from pathlib import Path

import pytest

from src.checker import check
from src.tasks import TASKS, Task
from src.testing import random_tests

EX = Path(__file__).resolve().parent.parent / "examples"


def run(task, code):
    return check(TASKS[task] if isinstance(task, str) else task, code)


def example(name):
    return (EX / f"{name}.py").read_text(encoding="utf-8")


@pytest.mark.parametrize("task,name", [
    ("max_u8", "max_u8"), ("midpoint", "midpoint"), ("abs_diff", "abs_diff"),
    ("saturating_add", "saturating_add"), ("at", "at"), ("is_power_of_two", "is_power_of_two"),
])
def test_correct_examples_prove(task, name):
    r = run(task, example(name))
    assert r.proved, r.render()


@pytest.mark.parametrize("task,name,kind,ce", [
    ("midpoint", "midpoint_overflow", "overflow", {"lo": 1, "hi": 4294967295}),
    ("midpoint", "midpoint_halves", "ensures", {"lo": 1, "hi": 1}),
    ("abs_diff", "abs_diff_wrong", "underflow", {"a": 0, "b": 1}),
    ("saturating_add", "saturating_add_overflow", "overflow", {"a": 1, "b": 255}),
    ("is_power_of_two", "is_power_of_two_wrong", "underflow", {"x": 0}),
])
def test_wrong_examples_fail_with_smallest_counterexample(task, name, kind, ce):
    r = run(task, example(name))
    assert not r.proved
    failed = r.failed
    assert len(failed) == 1, r.render()
    assert failed[0].kind == kind
    assert failed[0].counterexample == ce


def test_tests_pass_where_the_proof_fails():
    # The point of the project. These pass 10,000 random tests and still have a bug.
    for task, name in [("midpoint", "midpoint_overflow"), ("saturating_add", "saturating_add_overflow"),
                       ("is_power_of_two", "is_power_of_two_wrong")]:
        t = random_tests(TASKS[task], example(name))
        assert t["failing_input"] is None and t["passed"] == 10_000
        assert not run(task, example(name)).proved


def test_requires_is_needed_for_bounds():
    no_requires = Task("at", (("xs", "list[u32]"), ("i", "usize")), "u32", "", ensures=("result == xs[i]",))
    r = run(no_requires, example("at"))
    assert not r.proved
    assert r.failed[0].kind == "bounds"
    assert r.failed[0].counterexample["len(xs)"] == 0


def test_wrong_index_fails_ensures():
    r = run("at", "def at(xs: list[u32], i: usize) -> u32:\n    return xs[0]\n")
    assert [g.kind for g in r.failed] == ["ensures"]
    assert r.failed[0].counterexample["i"] == 1


def test_short_circuit_guards_the_right_side():
    # x - 1 only runs when x != 0, so its goal proves.
    assert run("is_power_of_two", example("is_power_of_two")).proved
    # Without the guard it does not.
    assert not run("is_power_of_two", "def is_power_of_two(x: u32) -> bool:\n    return x & (x - 1) == 0 and x != 0\n").proved


def test_branches_and_annotated_locals():
    code = (
        "def midpoint(lo: u32, hi: u32) -> u32:\n"
        "    gap: u32 = hi - lo\n"
        "    half: u32 = gap // 2\n"
        "    if half == 0:\n"
        "        return lo\n"
        "    else:\n"
        "        return lo + half\n"
    )
    assert run("midpoint", code).proved


def test_assert_is_a_goal_that_later_code_can_use():
    code = (
        "def saturating_add(a: u8, b: u8) -> u8:\n"
        "    wide: u16 = u16(a) + u16(b)\n"
        "    if wide > 255:\n"
        "        return 255\n"
        "    assert wide <= 255\n"
        "    return u8(wide)\n"
    )
    r = run("saturating_add", code)
    assert r.proved, r.render()
    assert {g.kind for g in r.goals} >= {"overflow", "assert", "cast", "ensures"}


def test_narrowing_cast_needs_a_proof():
    code = "def saturating_add(a: u8, b: u8) -> u8:\n    return u8(u16(a) + u16(b))\n"
    r = run("saturating_add", code)
    assert [g.kind for g in r.failed] == ["cast"]


def test_shift_amount_is_checked():
    t = Task("shl", (("x", "u32"), ("n", "u32")), "u32", "", ensures=("result == result",))
    r = run(t, "def shl(x: u32, n: u32) -> u32:\n    return x << n\n")
    assert [g.kind for g in r.failed] == ["shift"]
    assert r.failed[0].counterexample["n"] == 32


@pytest.mark.parametrize("code,needle", [
    ("def midpoint(lo: u32, hi: u32) -> u32:\n    while lo < hi:\n        lo = lo + 1\n    return lo\n", "loops need an invariant"),
    ("def midpoint(lo: u32, hi: u32) -> u32:\n    return lo + -1\n", "negated"),
    ("import os\ndef midpoint(lo: u32, hi: u32) -> u32:\n    return lo\n", "only one function"),
    ("def midpoint(lo: u32, hi: u32) -> u32:\n    return print(lo)\n", "not supported"),
    ("def midpoint(lo: u32, hi: u32) -> u32:\n    return lo + 4294967296\n", "does not fit"),
    ("def midpoint(a: u32, b: u32) -> u32:\n    return a\n", "parameters must be"),
    ("def midpoint(lo: u32, hi: u32) -> u32:\n    if lo < hi:\n        return lo\n", "without a return"),
    ("def abs_diff(a: u32, b: u32) -> u32:\n    return u64(a) - b\n", "mixes u64 and u32"),
])
def test_unsupported_code_is_an_error_not_a_pass(code, needle):
    task = "abs_diff" if "abs_diff" in code else "midpoint"
    r = run(task, code)
    assert not r.proved
    assert r.errors and needle in r.errors[0], r.errors
