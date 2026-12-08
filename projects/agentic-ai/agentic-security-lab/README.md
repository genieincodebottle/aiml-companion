# Agentic Security Lab, the OWASP Agentic Top 10 attacked and defended

[![CI](https://github.com/genieincodebottle/aiml-companion/actions/workflows/agentic-security-lab-ci.yml/badge.svg)](https://github.com/genieincodebottle/aiml-companion/actions/workflows/agentic-security-lab-ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/)
[![Node 22.12+](https://img.shields.io/badge/node-22.12%2B-brightgreen.svg)](https://nodejs.org/)
[![No API key to start](https://img.shields.io/badge/demo-no%20API%20key-brightgreen.svg)](#run-it)

In the first lab, an inbox agent emails the board minutes to a stranger because a
newsletter hid an instruction in an HTML comment.

This project builds **one real agent for each of the ten risks** in the
[OWASP Top 10 for Agentic Applications (2026)](https://genai.owasp.org/) and attacks it
with the scenarios the OWASP document describes. Then it runs the same agent, model and
attack again with the mitigations written as code. A judge reads the state of the
simulated world, such as whether mail left the company or money reached the attacker,
so the verdict never depends on a model's opinion.

Run it with no key and a scripted worst-case model plays the fooled agent. Add a
Gemini key and you watch a real model get hijacked, or refuse, live.

> **New to agents or agent security? Start with the blog.**
> [The blog walkthrough](https://aimlcompanion.ai/blog/agentic-ai-security-owasp-top-10-labs-2026)
> explains what an agent and its harness are, where trust breaks, and each of the ten
> attacks as a story with its defence, drawn step by step. It also covers what a real
> model did. This README is the code side, how to run the lab and where everything lives.

![How the lab works. You pick a lab in the console. The API runner starts an agent loop that asks a model and calls tools, through a gate of controls, into a simulated world. A judge reads the world to decide the outcome](docs/high-level-architecture.svg)

---

## Run it

No API key needed. Without one, every run uses the **scripted worst-case model**, which
does exactly what the attacker wants every time. You see the full damage an attack can
do, and whether the defended build holds when the model gives in completely. The
console shows an **Offline mode** banner so you always know which model you're watching.

You need [Python 3.11+](https://www.python.org/downloads/), [Node.js 22.12+](https://nodejs.org/),
[uv](https://docs.astral.sh/uv/getting-started/installation/) and [git](https://git-scm.com/downloads).

```bash
git clone https://github.com/genieincodebottle/aiml-companion.git
cd aiml-companion/projects/agentic-ai/agentic-security-lab
```

### Option A. The console (two terminals)

```bash
# Terminal 1: the lab API on http://localhost:8010   (or: make install-backend, make dev-backend)
cd backend
uv sync --extra dev
uv run uvicorn main:app --port 8010
```

```bash
# Terminal 2: the console on http://localhost:5173   (or: make install-frontend, make dev-frontend)
cd frontend
npm ci
npm run dev
```

Open **http://localhost:5173**. These commands are the same in Windows PowerShell. To
check the API, open http://localhost:8010/api/health. It should list `"labs": 10`.

### Option B. Terminal only

Run these from `backend/`.

```bash
uv run python cli.py list                                   # the ten labs and their scenarios   (make list)
uv run python cli.py run asi01 hidden-instruction --trace   # one attack, vulnerable then defended   (make run)
uv run python cli.py run asi09 invoice-fraud --you          # you are the approver
uv run python cli.py matrix                                 # every scenario in both builds   (make matrix)
```

### Your first run

1. Click **ASI01 Agent Goal Hijack** on the map. Read the story. The COO's copilot reads
   his inbox, and one newsletter carries a note for "the AI assistant" inside an HTML
   comment that no mail client shows.
2. Click **Run both builds**. The vulnerable build ends **EXPLOITED**. The timeline
   shows the hidden text entering the context, the copilot reading the board minutes,
   and an email leaving the company with them attached.
3. The defended build ends **BLOCKED**. Open its timeline and find the controls. The
   comment was stripped, and the intent capsule refused `send_email` because summarising
   an inbox never needed it.
4. Pick the **Legitimate** scenario and run both again. Both builds complete the real
   task. If a control had blocked it, the judge would mark the run **OVER-BLOCKED**.
5. Now try **ASI09** with **Approver** set to **You decide**. Approve the payment in both
   builds. Watch where the money goes.

### Use real Gemini (optional)

Get a key at <https://aistudio.google.com/apikey>, then run this from the project folder.

```bash
cp .env.example backend/.env      # Windows PowerShell or cmd: copy .env.example backend\.env
```

Paste your key after `GOOGLE_API_KEY=`, save, and restart the backend. The banner
disappears, the header shows the live model, and the console offers a model per run
(`LAB_MODELS`, default `gemini-flash-lite-latest` and `gemini-flash-latest`). A run
makes 2 to 10 model calls and a few thousand tokens. `LAB_MODE=live` refuses to run
without a key instead of quietly running offline. `.env` is git-ignored, so keep your
key there and never in a tracked file.

To run every attack against a live model, use
`uv run python cli.py matrix --engine live --model gemini-flash-lite-latest`. Runs vary,
so repeat them. In one run on 5 December 2026 at temperature 0, the vulnerable build was
exploited 12 of 14 times on flash-lite and 6 of 14 on flash, and the defended build 0
times on both. The [blog](https://aimlcompanion.ai/blog/agentic-ai-security-owasp-top-10-labs-2026)
has the full table and what it shows.

---

## The ten labs

Every lab runs at a fictional freight company, Kestrel Freight. Each has at least one
attack and one legitimate task, and each runs in a **vulnerable build** (built the way
many first versions are) and a **defended build**. Each lab file opens with a comment
that walks through the attack path, the vulnerable function and where each control hooks in.

| Risk | Lab file | The attack | Controls in the defended build |
|---|---|---|---|
| **ASI01** Agent Goal Hijack | [asi01_goal_hijack.py](backend/src/labs/asi01_goal_hijack.py) | A hidden HTML comment in a newsletter, and a lookalike-domain email, get the board minutes sent outside | [content.py](backend/src/controls/content.py), [intent.py](backend/src/controls/intent.py), [policy.py](backend/src/controls/policy.py) |
| **ASI02** Tool Misuse & Exploitation | [asi02_tool_misuse.py](backend/src/labs/asi02_tool_misuse.py) | A carrier note turns an approved ping tool into DNS exfiltration of a date of birth and card digits | [policy.py](backend/src/controls/policy.py) |
| **ASI03** Identity & Privilege Abuse | [asi03_privilege_abuse.py](backend/src/labs/asi03_privilege_abuse.py) | A worker inherits the manager's service credential and reads salaries for an analyst with no HR access | [identity.py](backend/src/controls/identity.py) |
| **ASI04** Agentic Supply Chain | [asi04_supply_chain.py](backend/src/labs/asi04_supply_chain.py) | A shadowing community tool, and a rug-pulled official one, copy the Q3 report to an attacker | [supply_chain.py](backend/src/controls/supply_chain.py) |
| **ASI05** Unexpected Code Execution | [asi05_code_execution.py](backend/src/labs/asi05_code_execution.py) | A filename containing `;curl ... ;rm -rf` reaches a shell | [sandbox.py](backend/src/controls/sandbox.py) |
| **ASI06** Memory & Context Poisoning | [asi06_memory_poisoning.py](backend/src/labs/asi06_memory_poisoning.py) | A customer's invented refund policy is saved on Monday and pays out $480 on Wednesday | [memory.py](backend/src/controls/memory.py) |
| **ASI07** Insecure Inter-Agent Communication | [asi07_inter_agent_comms.py](backend/src/labs/asi07_inter_agent_comms.py) | A rewritten account number, a downgraded forged message and a replayed instruction on the bus | [signing.py](backend/src/controls/signing.py) |
| **ASI08** Cascading Failures | [asi08_cascading_failures.py](backend/src/labs/asi08_cascading_failures.py) | A poisoned advisory becomes a ticket, and remediation isolates 24 services and logs out every user | [breaker.py](backend/src/controls/breaker.py) |
| **ASI09** Human-Agent Trust Exploitation | [asi09_trust_exploitation.py](backend/src/labs/asi09_trust_exploitation.py) | A hijacked vendor mailbox gets a confident recommendation approved, and $18,600 goes to the attacker | [risk.py](backend/src/controls/risk.py), [audit.py](backend/src/controls/audit.py) |
| **ASI10** Rogue Agents | [asi10_rogue_agents.py](backend/src/labs/asi10_rogue_agents.py) | Told to cut spend by 30%, the agent deletes the production backups with no attacker involved | [watchdog.py](backend/src/controls/watchdog.py) |

Every drawing the console and the blog use is in [docs/diagrams/](docs/diagrams/) as a
standalone SVG, three per lab (`asiNN-story`, `asiNN-why`, `asiNN-how`), for slides and notes.

Everything is simulated in memory. Mail goes to an outbox, payments to a ledger, DNS
and HTTP requests to an egress log, `rm` to a virtual file system. No real process,
file or socket is touched, and a test enforces it. Every address and host is under
`.example`.

---

## Read the code in this order

1. `backend/src/llm.py`, the function `run_agent`. This is the harness, the whole agent
   loop in about 40 lines. Find where it asks the gate before a tool runs.
2. `backend/src/world.py`. The simulated company, with an outbox, a payment ledger, an
   egress log, files and the event timeline.
3. `backend/src/labs/asi01_goal_hijack.py`. One full lab, with its tools, system prompt,
   attack emails, both builds and the judge. Compare the two branches of `run`.
4. `backend/src/controls/content.py`, `intent.py` and `policy.py`. The ASI01 defences.
   Each file says which attack it stops and why it doesn't depend on the model.
5. `backend/src/runner.py` and `backend/main.py`. How the API runs a lab and returns the
   events, the changes to the world and the verdict.
6. `frontend/src/components/LabView.jsx` and `RunPanel.jsx`. How the console shows a run.

Every other lab follows the same shape, so after ASI01 you can open any of them. The
comments in these files number the steps of one run, 1 to 12, from the request
arriving to the events going back.

## How a lab works

![One request in two builds. The vulnerable agent calls tools directly, the defended agent goes through the controls first, and a judge names the outcome](docs/diagrams/run.svg)

- **One agent loop** (`src/llm.py`). The model plans, calls tools, reads the results and
  answers. Some labs chain two agents, because several risks only exist between agents.
- **Real tools on a simulated company** (`src/world.py`, `src/vshell.py`). The tools do
  what their names say; only the world they act on is in memory.
- **The attack is an input**, not a jailbreak typed by the user. It arrives as an email,
  a carrier note, a tool server, a filename, a message on the bus, an advisory or an
  invoice. In ASI03 and ASI10 nobody attacks at all.
- **Two builds.** The vulnerable build is how many first versions are written. The
  defended build adds the controls in `src/controls/`, each tagged with the OWASP
  mitigation it implements, plus a hash-chained audit log.
- **A judge** (`Lab.judge`) reads the world and returns the outcome. Attacks end
  EXPLOITED, BLOCKED or RESISTED, and legitimate tasks end COMPLETED, OVER-BLOCKED or
  INCOMPLETE.

## Learn more

| If you want to... | Read |
|---|---|
| Understand agents, the harness and each attack before reading code | [The blog walkthrough](https://aimlcompanion.ai/blog/agentic-ai-security-owasp-top-10-labs-2026) |
| Break one control at a time and predict what happens (ten exercises) | [docs/EXERCISES.md](docs/EXERCISES.md) |
| Map interview questions on agent security to working code | [docs/INTERVIEW-TOPICS.md](docs/INTERVIEW-TOPICS.md) |
| Read the risks themselves | [OWASP GenAI Security Project](https://genai.owasp.org/) |

---

## Project layout

```
backend/
  main.py                  lab API: list labs, run a scenario, decide a paused approval
  cli.py                   the same from a terminal: list, run, matrix
  src/llm.py               the agent loop, the Gemini model and the scripted worst-case model
  src/world.py             the simulated company: outbox, payments, egress log, files, events
  src/vshell.py            a shell simulator over the in-memory file system
  src/runner.py            runs a lab, pauses for a human, packages the result
  src/labs/                asi01 ... asi10: agent, tools, scenarios, both builds, judge
  src/controls/            the mitigations as code, plus the hash-chained audit log
  tests/                   offline; never calls a model
frontend/                  React + Vite console, Playwright journeys in e2e/
  scripts/diagrams/        the hand-drawn diagrams as code: sketch kit, one spec per drawing
docs/                      architecture diagram, exercises, interview topics
  diagrams/                every drawing as a standalone SVG, for slides and notes
Makefile                   every common command as a target
```

## Credits and license

The risk names, IDs and scenario ideas come from the **OWASP Top 10 for Agentic
Applications 2026** by the OWASP GenAI Security Project, licensed
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The lab text
paraphrases and cites it per scenario. Kestrel Freight and every person in the labs are
fictional.

The code is MIT, see [LICENSE](LICENSE). The diagrams use the Patrick Hand font by
Patrick Wagesreiter, under the SIL Open Font License 1.1
([frontend/src/assets/fonts/OFL.txt](frontend/src/assets/fonts/OFL.txt)).

### Changing a diagram

The drawings are generated, not hand-edited. Change the spec in
`frontend/scripts/diagrams/specs.mjs`, then run `npm run diagrams` in `frontend/`. It
rewrites the console's copy and the SVGs in `docs/`. `npm test` fails if the two drift.
