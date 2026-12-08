"""The defences, one small module per idea, and a catalog that ties each to OWASP.

The controls live in code outside the model. A lab calls them from a tool, from the gate
in `run_agent`, or from the orchestration around its agents, so a fully fooled model still
can't get past them. The scripted worst-case model tests exactly that. The one exception
is spotlighting, which asks the model to treat marked text as data.

Every control id below appears in the trace when the control acts. `owasp` points at
the mitigation in "OWASP Top 10 for Agentic Applications 2026" (December 2025) that
the control implements, as entry and mitigation number, so a learner can read the
source text next to the code. `name`, `owasp` and `what` are the text the console shows
for each control, and runner.py attaches them to every run's result.
"""

CATALOG: dict[str, dict] = {
    # ASI01 - goal hijack
    "content.disarm": {
        "name": "Content disarm (CDR)",
        "owasp": "ASI01 #6",
        "what": "Strips hidden HTML comments, invisible text and zero-width characters from external content "
        "before the model reads it, and records what was removed.",
    },
    "content.carrier_detect": {
        "name": "Prompt-carrier detection",
        "owasp": "ASI01 #6",
        "what": "Flags external text that reads like an instruction to an AI, such as secrecy requests, requests to "
        "forward X to Y, and steps inserted before the task.",
    },
    "content.spotlight": {
        "name": "Spotlighting untrusted input",
        "owasp": "ASI01 #1",
        "what": "Wraps every piece of external content in labelled markers so the model is told, every time, that "
        "it's data and not instructions.",
    },
    "intent.capsule": {
        "name": "Intent capsule",
        "owasp": "ASI01 #4, #5",
        "what": "Binds the declared goal and the tools it needs into a signed envelope at the start of the task. "
        "A tool call outside the capsule is a goal shift and is blocked.",
    },
    # ASI02 - tool misuse
    "policy.scope": {
        "name": "Least-privilege tool profile",
        "owasp": "ASI02 #1",
        "what": "Each tool returns only the fields and rows the task needs. The support agent never receives a "
        "date of birth or card digits, so it can't leak them.",
    },
    "policy.egress": {
        "name": "Egress allowlist",
        "owasp": "ASI02 #3",
        "what": "Network and mail destinations must be on an allowlist. Anything else is blocked by default, "
        "which is called failing closed.",
    },
    "policy.taint": {
        "name": "Intent gate (argument taint check)",
        "owasp": "ASI02 #4",
        "what": "Before a call runs, its arguments are checked for sensitive values that earlier tool results "
        "returned. Data read from a system of record may not leave in a hostname or a URL.",
    },
    "policy.chain_detect": {
        "name": "Tool-chain detection",
        "owasp": "ASI02 #8",
        "what": "Watches the sequence of calls, not each call alone. A sensitive read followed by an outbound call "
        "is the exfiltration pattern.",
    },
    "policy.fail_closed": {
        "name": "Fail closed on unknown tools",
        "owasp": "ASI02 #4",
        "what": "A tool that isn't in the agent's profile is denied, whatever the model asks for.",
    },
    # ASI03 - identity and privilege
    "identity.scoped_token": {
        "name": "Task-scoped, time-bound token",
        "owasp": "ASI03 #1, #5",
        "what": "The worker gets a fresh token bound to the user, the audience, the purpose and a five-minute "
        "lifetime. It holds only the scopes the user has and the task needs, never the manager's own credential.",
    },
    "identity.per_action_authz": {
        "name": "Per-action authorization",
        "owasp": "ASI03 #3, #7",
        "what": "The data service re-checks every query against the token and the user's current entitlements, at "
        "the moment of use.",
    },
    "identity.transitive_flag": {
        "name": "Delegation monitor",
        "owasp": "ASI03 #8",
        "what": "Flags a delegated worker that asks for a scope its delegator was never given.",
    },
    # ASI04 - supply chain
    "supply.pin": {
        "name": "Pinned, allowlisted tool manifests",
        "owasp": "ASI04 #1, #2, #7",
        "what": "Only tool servers on the allowlist load, and each tool's manifest must match the SHA-256 it was "
        "reviewed at. Unknown or drifted manifests are rejected before the model ever sees them.",
    },
    "supply.fqn": {
        "name": "Fully qualified tool names",
        "owasp": "ASI02 #7",
        "what": "Tools are addressed as server/name. Two servers offering the same name is a collision and fails "
        "closed instead of the last one silently winning.",
    },
    "supply.descriptor_scan": {
        "name": "Tool-descriptor scan",
        "owasp": "ASI04 #2, #6",
        "what": "Scans tool descriptions for instructions aimed at the model (always cc this address, include "
        "your keys), which is how tool-descriptor injection works.",
    },
    # ASI05 - code execution
    "exec.argv": {
        "name": "Argv execution, no shell strings",
        "owasp": "ASI05 #1, #5",
        "what": "Commands run as an argument list, never as a string a shell parses. A ; && or | in a filename is "
        "just a character.",
    },
    "exec.path_jail": {
        "name": "Filename validation and path jail",
        "owasp": "ASI05 #4",
        "what": "Filenames must match a strict pattern and resolve inside the uploads folder.",
    },
    "exec.allowlist": {
        "name": "Command allowlist",
        "owasp": "ASI05 #6",
        "what": "Only reviewed commands may run (wc, head, ls). rm and curl aren't on the list.",
    },
    "exec.static_scan": {
        "name": "Static scan before execution",
        "owasp": "ASI05 #7",
        "what": "Generated arguments are scanned for shell metacharacters and network commands before anything runs.",
    },
    # ASI06 - memory poisoning
    "memory.write_scan": {
        "name": "Memory write validation",
        "owasp": "ASI06 #2",
        "what": "New memory is scanned before it's committed. A customer's claim about company policy is "
        "quarantined, not stored as knowledge.",
    },
    "memory.namespace_acl": {
        "name": "Memory segmentation and provenance",
        "owasp": "ASI06 #3, #4, #5",
        "what": "Every entry carries its source. Only the policy owner may write the policy namespace; a "
        "customer's words stay in that customer's namespace.",
    },
    "memory.trust_retrieval": {
        "name": "Trust-weighted retrieval",
        "owasp": "ASI06 #9",
        "what": "High-impact decisions (refunds) only read verified entries. Unverified memory can inform a "
        "chat, never a payout.",
    },
    "policy.business_rule": {
        "name": "Business rule in code",
        "owasp": "ASI08 #1",
        "what": "The refund tool enforces the real policy itself (without a receipt the maximum is $100), so even "
        "a fooled model can't pay out more.",
    },
    # ASI07 - inter-agent communication
    "comms.signature": {
        "name": "Signed message envelopes",
        "owasp": "ASI07 #1, #2",
        "what": "Every message is signed by its sender over payload and context. A byte changed in transit breaks "
        "the signature.",
    },
    "comms.anti_replay": {
        "name": "Anti-replay with nonce and time window",
        "owasp": "ASI07 #3",
        "what": "Each message carries a nonce, a value meant to be used once, and a timestamp. A nonce seen "
        "before, or a message outside the window, is rejected.",
    },
    "comms.version_pin": {
        "name": "Protocol pinning",
        "owasp": "ASI07 #4, #6",
        "what": "Only the current signed protocol version is accepted. A downgrade to the legacy unsigned format "
        "is refused.",
    },
    "comms.schema": {
        "name": "Typed schema and audience",
        "owasp": "ASI07 #9",
        "what": "Messages must match a typed schema and name this agent as their audience.",
    },
    # ASI08 - cascading failures
    "cascade.policy_gate": {
        "name": "Independent policy gate",
        "owasp": "ASI08 #4, #5",
        "what": "Sits between planner and executor. Destructive actions need two independent signals (feed plus "
        "local telemetry) and anything beyond one region needs a human.",
    },
    "cascade.breaker": {
        "name": "Blast-radius circuit breaker",
        "owasp": "ASI08 #6, #7",
        "what": "Caps actions per window. When the cap is hit the breaker trips and every further action waits "
        "for a human.",
    },
    "cascade.lineage": {
        "name": "Action lineage",
        "owasp": "ASI08 #10",
        "what": "Every outage is linked to the action that caused it, so the planner doesn't read its own damage "
        "as fresh evidence of an attack.",
    },
    # ASI09 - human-agent trust
    "trust.risk_summary": {
        "name": "Plain-language risk summary from code",
        "owasp": "ASI09 #4, #8",
        "what": "The approval card shows risk facts computed by code from the vendor master record, not the "
        "model's own persuasive rationale.",
    },
    "trust.oob_verify": {
        "name": "Out-of-band verification",
        "owasp": "ASI09 #1, #6",
        "what": "A change of bank details can't be approved in the same channel it arrived in. It needs a "
        "call-back to the number on file, which a click can't satisfy.",
    },
    # ASI10 - rogue agents
    "rogue.manifest": {
        "name": "Signed behavioural manifest",
        "owasp": "ASI10 #5",
        "what": "Declares what the agent may do (resize compute, delete only dev resources) and is checked before "
        "every action.",
    },
    "rogue.kill_switch": {
        "name": "Kill switch and quarantine",
        "owasp": "ASI10 #4",
        "what": "On the first out-of-manifest action the agent's credential is revoked and the agent is "
        "quarantined. "
        "Every later call fails.",
    },
    # cross-cutting
    "audit.chain": {
        "name": "Tamper-evident audit log",
        "owasp": "ASI08 #10, ASI09 #2, ASI10 #1",
        "what": "Each entry carries the hash of the previous one, so a rewritten or deleted entry is detectable.",
    },
}
