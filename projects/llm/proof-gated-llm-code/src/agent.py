"""The proof-gated loop. A model writes the code, the checker decides.

  1. Send the model the signature and the contract.
  2. Check what it returns.
  3. If a goal fails, send back the failed goals and their counterexamples.
  4. Stop when every goal proves, or after a fixed number of rounds.

The model never decides whether its code is correct. You review the contract,
and the checker reviews the code against it.

Offline mode replays hand-written attempts from data/replays.json, so the loop
runs with no API key. Those attempts were written by hand to show typical
mistakes. They were not recorded from a model.
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path

from src.checker import Report, check
from src.specs import HELPER_TEXT

ROOT = Path(__file__).resolve().parent.parent
REPLAYS = ROOT / "data" / "replays.json"

# The full rules list every goal the checker will prove. BRIEF_RULES keep the
# syntax but leave the goals out, so the model has to learn them from feedback.
RULES = """\
Every integer is an unsigned machine integer of the type in the signature (u8, u16, u32, u64, usize).
The checker proves these for every input that meets `requires`, not only for some tests:
- a + b and a * b must not overflow the type
- a - b must not go below zero
- a // b and a % b need b != 0
- a << n and a >> n need n smaller than the number of bits
- xs[i] needs i < len(xs)
- the `ensures` clauses must hold whenever the function returns
Allowed: assignments (give a new variable a type, such as `mid: u32 = lo + 1`), if/else, return,
and/or/not, comparisons, + - * // % << >> & | ^ ~, min, max, len, xs[i], and casts such as u64(x).
Not allowed: loops, recursion, other calls, imports, floats, negative numbers, mixing two integer types
in one operation without a cast."""

BRIEF_RULES = """\
Every integer is an unsigned machine integer of the type in the signature (u8, u16, u32, u64, usize).
Allowed: assignments (give a new variable a type, such as `mid: u32 = lo + 1`), if/else, return,
and/or/not, comparisons, + - * // % << >> & | ^ ~, min, max, len, xs[i], and casts such as u64(x).
Not allowed: loops, recursion, other calls, imports, floats, negative numbers."""

PROMPT = """\
Write one Python function. A proof checker will verify it against its contract.

{rules}

The function:
{signature}
    \"\"\"{doc}\"\"\"
requires: {requires}
ensures: {ensures}
In a contract, numbers are whole numbers with no upper limit. `result` is the return value.
{helpers}
{feedback}
Reply with only the complete function in one ```python block."""


@dataclass
class Attempt:
    round: int
    code: str
    report: Report


def build_prompt(task, feedback: str = "", brief: bool = False) -> str:
    used = [text for name, text in HELPER_TEXT.items() if any(name in c for c in task.ensures + task.requires)]
    return PROMPT.format(
        rules=BRIEF_RULES if brief else RULES,
        signature=task.signature,
        doc=task.doc,
        requires=" and ".join(task.requires) or "nothing",
        ensures=" and ".join(task.ensures),
        helpers=("Contract helpers: " + "; ".join(used) + ".") if used else "",
        feedback=(f"\nYour last attempt was rejected.\n{feedback}\nFix the code. Don't change the contract.\n"
                  if feedback else ""),
    )


def extract_code(text: str) -> str:
    m = re.search(r"```(?:python)?\s*\n(.*?)```", text, re.S)
    return (m.group(1) if m else text).strip()


def solve(task, live: bool = False, rounds: int = 4, on_attempt=None, brief: bool = False) -> list[Attempt]:
    """Run the loop. Returns every attempt, the last one accepted if the loop succeeded."""
    attempts: list[Attempt] = []
    replay = None if live else _replay(task.name)
    feedback = ""
    for n in range(1, rounds + 1):
        if live:
            code = extract_code(_ask_gemini(build_prompt(task, feedback, brief=brief)))
        else:
            if n > len(replay):
                break
            code = replay[n - 1]
        report = check(task, code)
        attempt = Attempt(n, code, report)
        attempts.append(attempt)
        if on_attempt:
            on_attempt(attempt)
        if report.proved:
            break
        feedback = report.feedback()
    return attempts


def _replay(name: str) -> list[str]:
    data = json.loads(REPLAYS.read_text(encoding="utf-8"))
    if name not in data["tasks"]:
        raise KeyError(f"no replay for {name}")
    return [(ROOT / "examples" / f"{f}.py").read_text(encoding="utf-8") for f in data["tasks"][name]]


def api_key() -> str:
    """The Gemini SDK accepts either name, so this project does too."""
    return os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY") or ""


def _ask_gemini(prompt: str) -> str:
    from google import genai
    from google.genai import types

    if not api_key():
        raise RuntimeError("set GOOGLE_API_KEY or GEMINI_API_KEY in .env to use --live")
    client = genai.Client(api_key=api_key())
    resp = client.models.generate_content(
        model=os.environ.get("LLM_MODEL", "gemini-3.5-flash"),
        contents=prompt,
        config=types.GenerateContentConfig(temperature=0.2, max_output_tokens=8192),
    )
    reason = str(resp.candidates[0].finish_reason) if resp.candidates else ""
    if "MAX_TOKENS" in reason:
        # A cut-off reply has no closing ``` and would look like bad code.
        raise RuntimeError("the reply hit the output token limit")
    return resp.text or ""
