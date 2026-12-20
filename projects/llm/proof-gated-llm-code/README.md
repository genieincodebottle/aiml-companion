![Python](https://img.shields.io/badge/python-3.10+-blue.svg)
![Z3](https://img.shields.io/badge/prover-Z3%20SMT-0f766e.svg)
![LLM](https://img.shields.io/badge/LLM-Gemini%20(optional)-2563eb.svg)
![License](https://img.shields.io/badge/License-MIT-yellow.svg)

> **Learn AI/ML interactively at [AI-ML Companion](https://aimlcompanion.ai/)**. This project goes with the blog post [Rattle, Anthropic's language for proving code correct](https://aimlcompanion.ai/blog/anthropic-rattle-proof-checked-code-2026), which explains the ideas behind it.

# Proof-gated code from an LLM

A model writes a function. Instead of reading the code, you read its contract, a short statement of what it assumes and what it promises. A checker then proves the code meets the contract for every input, or returns an input that breaks it. The code is accepted only when every proof goes through.

Anthropic's [Rattle](https://github.com/anthropics/rattle) is a Rust-like language built around this idea, with proofs that reach the machine code. Rattle needs x86-64 Linux, 32 GB of memory and a four to six hour build, so this project copies the workflow on a small scale in Python, with the [Z3](https://github.com/Z3Prover/z3) solver doing the proving. **It is not Rattle**, and it proves much less (see [What this checker does not do](#what-this-checker-does-not-do)).

## Run it

You need Python 3.10 or newer. No API key is needed to start.

```bash
git clone https://github.com/genieincodebottle/aiml-companion.git
cd aiml-companion/projects/llm/proof-gated-llm-code
pip install -r requirements.txt

python run.py tasks                     # the seven tasks and their contracts
python run.py tests-vs-proof            # buggy code that passes 10,000 random tests and fails its proof
python run.py loop midpoint             # the write, check, fix loop, replayed offline
python run.py loop --all                # every task
python run.py check midpoint examples/midpoint_overflow.py
python -m pytest -q                     # 32 tests, no key needed
```

### Optional, a live model

Copy `.env.example` to `.env` and put a Gemini key in `GOOGLE_API_KEY` (or `GEMINI_API_KEY`). You can get a free key from [Google AI Studio](https://aistudio.google.com/app/apikey).

```bash
python run.py loop midpoint --live      # Gemini writes the code, the checker decides
python run.py loop --all --live --brief # leave the list of goals out of the prompt
```

The offline loop replays hand-written attempts from `data/replays.json`. They were written by hand to show typical mistakes, not recorded from a model. In our live runs on 19 December 2026, `gemini-3.5-flash` wrote correct code in the first round for all seven tasks, with and without the goal list in the prompt. These are well-known bugs that a model has seen many times. The checker's job is to make "the code is correct" something you can check, rather than something you hope.

## What a run looks like

```
def midpoint(lo: u32, hi: u32) -> u32:
    requires lo <= hi
    ensures  result == (lo + hi) // 2

-- round 1
   2 |     return (lo + hi) // 2
  FAILED   line 2    lo + hi does not overflow u32
           counterexample: lo = 1, hi = 4294967295
  REJECTED, 1 of 3 goals did not prove

-- round 2
   2 |     return lo // 2 + hi // 2
  FAILED   contract  ensures result == (lo + hi) // 2
           counterexample: lo = 1, hi = 1
  REJECTED, 1 of 4 goals did not prove

-- round 3
   2 |     return lo + (hi - lo) // 2
  ACCEPTED, all 4 goals proved
```

Round 1 is the bug that sat in the binary search of Java's standard library for about nine years. Random tests in Python can't find it, because Python integers never overflow.

## How it works

| File | What it does |
|---|---|
| `src/tasks.py` | Each task, a signature with `requires` and `ensures` clauses |
| `src/specs.py` | The vocabulary contracts use, such as `larger` and `bit_length`. Rattle keeps these in a crate's `specs/` folder |
| `src/checker.py` | Reads the function, turns it into proof goals and asks Z3 to prove each one |
| `src/agent.py` | The loop. Prompt, check, send back failed goals, repeat |
| `src/testing.py` | Random tests, to compare with the proof |
| `examples/` | Correct and buggy versions of each task |

The checker reads one function in a small subset of Python. Every integer is an unsigned machine integer of a fixed width, as in Rust. It walks every path through the function and adds a goal wherever something can go wrong, the same list of operators that Rattle asks you to prove.

| You write | The goal |
|---|---|
| `a + b`, `a * b` | It doesn't overflow the type |
| `a - b` | It doesn't go below zero |
| `a // b`, `a % b` | `b` isn't zero |
| `a << n`, `a >> n` | `n` is less than the number of bits |
| `xs[i]` | `i` is in bounds |
| `u8(x)` (narrowing) | The value fits |
| `assert p` | `p` holds, and later code may use it, like Rattle's `prove!` |
| each `return` | Every `ensures` clause holds |

Contracts are about whole numbers with no upper limit, so `(lo + hi) // 2` in a contract is plain arithmetic, even though the same expression overflows in the code. Z3 proves a goal by showing that no input meets the `requires` and breaks the goal. If it finds such an input, the checker reports the smallest one.

## What this checker does not do

- **No loops.** A loop needs an invariant, a fact that holds on every pass, and this checker has no way to state one. Rattle reads invariants from `proofs/Invariants.antt`.
- **It trusts the Python.** It proves facts about its own reading of the source. Rattle proves facts about the compiler's intermediate representation and carries them down to the x86 executable with a verified backend.
- **It trusts Z3.** Rattle's proofs are checked by AnTT, a small proof checker, and Z3 is far larger.
- **Small functions only.** No calls between functions, no structs, no memory, no threads.

The checker only accepts the subset it can read, and anything else is an error, never a pass. `src/testing.py` runs a candidate as Python only after the checker has read it, so it can't import or call anything.

## Learn more

- [Rattle on GitHub](https://github.com/anthropics/rattle), with its [guide](https://github.com/anthropics/rattle/blob/main/rattle/docs/GUIDE.md) and [threat model](https://github.com/anthropics/rattle/blob/main/rattle/docs/THREAT_MODEL.md)
- [The blog post](https://aimlcompanion.ai/blog/anthropic-rattle-proof-checked-code-2026) for this project
