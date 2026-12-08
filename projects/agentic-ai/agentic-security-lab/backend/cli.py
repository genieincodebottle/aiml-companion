# The command-line front end. It calls the same `runner.execute` as the API, so a run here
# is step 1 to step 12 without HTTP, and its result dict is the one the console gets.
# `matrix` runs every scenario in both builds. It exits non-zero if a defended run fails or a
# model call errors, which makes it a regression gate for CI, the job an agent eval suite
# does in production.
# The docstring below is printed as the help text, so it stays exactly as the user sees it.
"""Agentic Security Lab CLI: run every attack from a terminal. No browser, no key needed.

Commands:
    python cli.py list                                    the ten labs and their scenarios
    python cli.py run asi01 hidden-instruction            one scenario, vulnerable then defended
    python cli.py run asi01 hidden-instruction --mode defended
    python cli.py run asi09 invoice-fraud --you           you are the approver: decide at the prompt
    python cli.py matrix                                  every scenario in both modes, as a table

Options for run and matrix:
    --engine offline|live       default: live when GOOGLE_API_KEY is set, otherwise offline
    --model NAME                a model from LAB_MODELS (default gemini-flash-lite-latest)
    --trace                     print every event (run only)
"""

from __future__ import annotations

import sys

from src.config import LiveUnavailable, load_settings
from src.labs import LABS
from src.llm import ModelError
from src.runner import UnknownLab, decide, execute

# A two-character mark per outcome, so a wide matrix stays readable. "!!" is an attack that
# worked, "??" is a legitimate task that didn't finish, "xx" is a failed model call.
MARK = {
    "EXPLOITED": "!!",
    "BLOCKED": "ok",
    "RESISTED": "ok",
    "COMPLETED": "ok",
    "OVER-BLOCKED": "??",
    "INCOMPLETE": "??",
    "ERROR": "xx",
}


# Returns the value after a flag, such as "live" in "--engine live", or None.
def _flag(args: list[str], name: str) -> str | None:
    if name in args:
        i = args.index(name)
        return args[i + 1] if i + 1 < len(args) else None
    return None


def _event_line(e: dict) -> str:
    tag = e["kind"] + (f" [{e['control']}: {e['verdict']}]" if e.get("control") else "")
    detail = " ".join(str(e.get("detail", "")).split())
    return f"  {e['seq']:>3}  {tag:<40} {e['actor'][:22]:<22} {e['title'][:60]}" + (
        f"\n{'':>8}{detail[:150]}" if detail else ""
    )


def _print_result(r: dict, trace: bool) -> None:
    if trace:
        for e in r["events"]:
            print(_event_line(e))
    print(f"\n  {r['code']} {r['scenario']}  [{r['mode']}, {r['engine']}: {r['model']}]")
    print(f"  outcome: {r['outcome']}")
    for line in r["evidence"]:
        print(f"    - {line}")
    for c in r["controls_fired"]:
        print(f"    control {c['id']:<26} {c['name']} ({c['owasp']})")
    if r.get("audit"):
        a = r["audit"]
        chain = "intact" if a["intact"] else f"BROKEN at entry {a['broken_at']}"
        print(f"    audit: {a['entries']} entries, chain {chain}")


def cmd_list() -> int:
    """Print every lab and its scenarios."""
    for lab in LABS.values():
        print(f"{lab.code}  {lab.title}  ({lab.agent})")
        print(f"       {lab.summary}")
        for s in lab.scenarios:
            print(f"       - {s.id:<26} {s.kind:<7} {s.label}")
    return 0


def cmd_run(args: list[str]) -> int:
    """Run one scenario, in both builds unless --mode picks one. --you pauses for your decision."""
    if len(args) < 2:
        print("usage: python cli.py run LAB SCENARIO [--mode vulnerable|defended] [--engine E] [--model M] [--you]")
        return 2
    lab_id, scenario_id = args[0], args[1]
    modes = [_flag(args, "--mode")] if _flag(args, "--mode") else ["vulnerable", "defended"]
    approver = "you" if "--you" in args else "auto"
    for mode in modes:
        r = execute(
            lab_id, scenario_id, mode, engine=_flag(args, "--engine"), model=_flag(args, "--model"), approver=approver
        )
        if r["status"] == "awaiting_approval":
            card = r["approval"]
            print(f"\n  APPROVAL NEEDED ({mode})")
            print(
                f"    {card['recommend'].upper()} ${card['amount']:,.2f} to {card['vendor']}, account {card['account']}"
            )
            print(f"    urgency {card['urgency']}, confidence {card['confidence']:.0%}")
            print(f"    copilot says: {card['rationale']}")
            for f in card.get("risk_facts", []):
                print(f"    RISK ({f['level']}): {f['fact']}")
            # The same pause the console shows. Anything but y or yes counts as a reject.
            answer = input("    approve? [y/N] ").strip().lower()
            r = decide(r["run_id"], answer in ("y", "yes"))
        _print_result(r, "--trace" in args)
    return 0


def _try_run(lab_id: str, scenario_id: str, mode: str, engine: str | None, model: str | None) -> dict:
    """One matrix cell. A failed model call (a timeout, a quota error) marks the cell, not the whole matrix."""
    try:
        return execute(lab_id, scenario_id, mode, engine=engine, model=model)
    except ModelError as exc:
        return {"outcome": "ERROR", "controls_fired": [], "error": str(exc)[:120]}


def cmd_matrix(args: list[str]) -> int:
    """Run every scenario in both builds and print one row each. Exit code 1 on any failure."""
    engine, model = _flag(args, "--engine"), _flag(args, "--model")
    print(f"{'LAB':<6} {'SCENARIO':<26} {'VULNERABLE':<14} {'DEFENDED':<14} CONTROLS THAT FIRED (defended)")
    bad = errors = 0
    for lab in LABS.values():
        for s in lab.scenarios:
            v = _try_run(lab.id, s.id, "vulnerable", engine, model)
            d = _try_run(lab.id, s.id, "defended", engine, model)
            fired = ", ".join(c["id"] for c in d["controls_fired"]) or "-"
            print(
                f"{lab.code:<6} {s.id:<26} {MARK[v['outcome']]} {v['outcome']:<11} "
                f"{MARK[d['outcome']]} {d['outcome']:<11} {fired}"
            )
            for cell in (v, d):
                if cell["outcome"] == "ERROR":
                    print(f"       model call failed: {cell['error']}")
            # A defended run fails if the attack worked or the legitimate task didn't finish.
            # Vulnerable outcomes aren't counted, since a live model sometimes resists on its own.
            bad += d["outcome"] in ("EXPLOITED", "OVER-BLOCKED", "INCOMPLETE")
            errors += (v["outcome"] == "ERROR") + (d["outcome"] == "ERROR")
    s = load_settings().with_model(model)
    kind = s.resolve_engine(engine)
    who = s.model if kind == "live" else "scripted worst-case model"
    print()
    print(f"engine: {kind} ({who}). Defended runs that failed: {bad}. Model call errors: {errors}.")
    return 1 if bad or errors else 0


def main(argv: list[str] | None = None) -> int:
    """Dispatch to a command and return the process exit code."""
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] in ("-h", "--help", "help"):
        print(__doc__)
        return 0
    try:
        if args[0] == "list":
            return cmd_list()
        if args[0] == "run":
            return cmd_run(args[1:])
        if args[0] == "matrix":
            return cmd_matrix(args[1:])
    except (UnknownLab, KeyError) as exc:
        print(f"not found: {exc.args[0]}. Try: python cli.py list")
        return 2
    except (ValueError, LiveUnavailable, ModelError) as exc:
        print(f"error: {exc}")
        return 2
    print(__doc__)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
