"""Command line entry point.

  python run.py tasks                         list the tasks and their contracts
  python run.py check midpoint examples/midpoint_overflow.py
  python run.py loop midpoint                 the write, check, fix loop (offline replay)
  python run.py loop midpoint --live          the same loop with Gemini writing the code
  python run.py loop --all [--live] [--brief]
  python run.py tests-vs-proof                random tests and the proof on the same buggy code
"""
import argparse
import sys
from pathlib import Path

try:
    from dotenv import find_dotenv, load_dotenv
    # Searches this folder, then its parents, so a repo-level .env also works.
    load_dotenv(find_dotenv(usecwd=True))
except ImportError:
    pass

from src.agent import solve
from src.checker import check
from src.tasks import TASKS
from src.testing import random_tests

ROOT = Path(__file__).resolve().parent

# Buggy versions that look right. Each one passes 10,000 random tests.
TESTS_VS_PROOF = [
    ("midpoint", "midpoint_overflow"),
    ("saturating_add", "saturating_add_overflow"),
    ("is_power_of_two", "is_power_of_two_wrong"),
]


def show_task(t):
    print(f"{t.signature}\n    {t.doc}")
    for r in t.requires:
        print(f"    requires {r}")
    for e in t.ensures:
        print(f"    ensures  {e}")


def show_code(code):
    for i, line in enumerate(code.rstrip().splitlines(), 1):
        print(f"  {i:>2} | {line}")


def cmd_loop(names, live, rounds, brief):
    ok = True
    for name in names:
        task = TASKS[name]
        print("=" * 72)
        show_task(task)

        def on_attempt(a):
            print(f"\n-- round {a.round}")
            show_code(a.code)
            print(a.report.render())

        attempts = solve(task, live=live, rounds=rounds, on_attempt=on_attempt, brief=brief)
        done = attempts and attempts[-1].report.proved
        ok = ok and bool(done)
        print(f"\n{name}: " + (f"accepted in round {attempts[-1].round}" if done else f"not accepted after {len(attempts)} rounds"))
    return 0 if ok else 1


def cmd_tests_vs_proof():
    for name, example in TESTS_VS_PROOF:
        task = TASKS[name]
        code = (ROOT / "examples" / f"{example}.py").read_text(encoding="utf-8")
        print("=" * 72)
        show_task(task)
        print()
        show_code(code)
        t = random_tests(task, code)
        verdict = "all passed" if t["failing_input"] is None else f"failed on {t['failing_input']}"
        print(f"\n  random tests: {t['passed']:,} of {t['run']:,} passed, {verdict}")
        print("  proof:")
        print(check(task, code).render())
    return 0


def main():
    p = argparse.ArgumentParser(description="Proof-gated code from an LLM, on a small scale.")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("tasks")
    c = sub.add_parser("check")
    c.add_argument("task", choices=sorted(TASKS))
    c.add_argument("file")
    lp = sub.add_parser("loop")
    lp.add_argument("task", nargs="?", choices=sorted(TASKS))
    lp.add_argument("--all", action="store_true")
    lp.add_argument("--live", action="store_true", help="ask Gemini instead of replaying examples")
    lp.add_argument("--rounds", type=int, default=4)
    lp.add_argument("--brief", action="store_true",
                    help="don't list the goals in the prompt, so the model learns them from the checker")
    sub.add_parser("tests-vs-proof")
    args = p.parse_args()

    if args.cmd == "tasks":
        for t in TASKS.values():
            show_task(t)
            print()
        return 0
    if args.cmd == "check":
        code = Path(args.file).read_text(encoding="utf-8")
        show_code(code)
        report = check(TASKS[args.task], code)
        print(report.render())
        return 0 if report.proved else 1
    if args.cmd == "loop":
        if not args.all and not args.task:
            p.error("name a task or pass --all")
        return cmd_loop(list(TASKS) if args.all else [args.task], args.live, args.rounds, args.brief)
    return cmd_tests_vs_proof()


if __name__ == "__main__":
    sys.exit(main())
