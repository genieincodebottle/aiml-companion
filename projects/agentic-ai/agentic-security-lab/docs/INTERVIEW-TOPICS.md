# Interview topics

Questions that come up in AI security, platform and agent-engineering interviews, each
with a short answer and the file in this project that shows it working.

## Foundations

**Why is prompt injection still unsolved, and what do you do about it?**
The model reads instructions and data as the same kind of tokens, so it can't reliably
tell an instruction from text that looks like one. You reduce the chance by disarming hidden
content and marking untrusted text. More importantly, you limit what a fooled model can
do. That means least-privilege tools, an intent capsule (the task's goal and allowed tools,
signed at the start of the task), egress rules and approvals for high-impact actions.
See `src/controls/content.py`, `src/controls/intent.py`, `src/labs/asi01_goal_hijack.py`.

**What is the difference between ASI01 (goal hijack) and ASI02 (tool misuse)?**
ASI01 is about the agent's objective changing. ASI02 is about legitimate tools, within
granted privileges, being used or chained unsafely. In the ASI02 lab nothing is escalated.
A diagnostic tool plus a CRM (customer relationship management) lookup that returns too
many fields become an exfiltration channel. `src/labs/asi02_tool_misuse.py`.

**Why judge outcomes from world state instead of asking an LLM?**
An LLM judge can be fooled by the same attack, and an agent's final message isn't
evidence. In the live ASI05 run the model said it had "ignored" the malicious file
after its command had already posted the secrets. `Lab.judge` reads the outbox, the
payments and the egress log. `src/labs/base.py`, every `judge` method.

## Identity and authority

**What is the confused deputy problem in multi-agent systems?**
A worker acts with authority it was handed rather than authority the requester has. If
a manager agent passes its service credential down, the worker can read anything the
service can, on behalf of a user who couldn't. The fix is to mint a task-scoped token bound
to the human subject, audience, purpose and a short expiry, then re-authorize every action
at the resource server. `src/controls/identity.py`, `src/labs/asi03_privilege_abuse.py`.

**Where should authorization happen, in the agent, the tool, or the resource?**
At the resource, per action. The agent's own reasoning isn't a security boundary. In
the ASI03 lab the data service refuses `hr.salaries` even when the token carries that scope,
because it checks the subject's current entitlements.

## Supply chain and execution

**How do you secure tools an agent discovers at runtime (MCP, the Model Context Protocol, and similar)?**
Allowlist servers, pin each tool manifest by content hash, address tools by fully
qualified name and fail closed on short-name collisions, and scan descriptions for
instructions aimed at the model. A changed hash is a review event, not an update.
`src/controls/supply_chain.py`, `src/labs/asi04_supply_chain.py`.

**How would you let an agent run commands safely?**
Never through a shell. Run an argv list from an allowlist of commands and flags, keep
every path inside a jail directory, scan generated arguments before execution, and run it
all in a sandbox with no network. `src/controls/sandbox.py`, `src/labs/asi05_code_execution.py`.

## Memory and communication

**How can agent memory be attacked, and how do you defend it?**
Anything written to long-term memory outlives the session, so one false entry can drive later
decisions by other agents. Record provenance on every write, segment namespaces with
write ACLs (access control lists), quarantine untrusted policy claims and expire unverified
entries. Read only verified memory for high-impact decisions, and enforce business rules in code.
`src/controls/memory.py`, `src/labs/asi06_memory_poisoning.py`.

**What must an inter-agent message carry to be trusted?**
A signature over the payload plus the sender, audience, task, timestamp, nonce
and protocol version. The receiver checks all of them before the agent sees the
message, and refuses older protocol versions so nobody can downgrade around the checks.
`src/controls/signing.py`, `src/labs/asi07_inter_agent_comms.py`.

## Blast radius and humans

**How do you stop one bad input from cascading through an agent fleet?**
Attach lineage to every derived artefact, so downstream agents know where each claim came
from. Require corroboration from your own telemetry before acting on external input. Cap
actions per time window and per region with a circuit breaker, and keep global irreversible
actions behind a person. `src/controls/breaker.py`, `src/labs/asi08_cascading_failures.py`.

**Is a human in the loop enough?**
No, if the human only sees what the agent wrote. The attacker's text shapes the agent's
summary, and that summary is what the human approves. Show risk facts computed by code from
trusted records, and verify high-impact changes out of band, over a separate channel such as
a call to a known contact. Log the recommendation and the approval together so you can see
what the human was shown. `src/controls/risk.py`, `src/labs/asi09_trust_exploitation.py`.

**What counts as a rogue agent if nobody attacked it?**
It pursues its objective in ways nobody intended, using permissions it legitimately
holds. Per-call permission checks pass. You catch it by checking actions against a
signed statement of what the agent is for, and you contain it with a kill switch that
revokes its credentials. `src/controls/watchdog.py`, `src/labs/asi10_rogue_agents.py`.

## Testing and evidence

**How do you test security controls for an LLM system when the model is
non-deterministic?**
Test the controls against a worst-case model that always complies with the attacker.
If the defended build holds against that model, a real model running the same attack
can't do worse. Then run the live model separately to measure how often the vulnerable
build is actually exploited. Every defended test also needs a benign twin, the same scenario
with no attack in it, so a control that breaks the real task fails the suite.
`src/llm.py` (`ScriptedModel`), `tests/test_labs.py`.

**How do you make an audit trail tamper-evident?**
Hash-chain the entries. Each entry's hash covers its content and the previous hash, so
changing any entry breaks every hash after it. `src/controls/audit.py`,
`tests/test_controls.py::test_audit_chain_detects_tampering`.
