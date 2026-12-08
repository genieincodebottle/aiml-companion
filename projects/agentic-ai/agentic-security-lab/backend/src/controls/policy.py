"""The policy enforcement point every tool call passes through (ASI02 #4).

It stops tool misuse, a legitimate tool called with arguments nobody intended, such as a
ping that carries a customer's date of birth in its hostname. `PolicyGate.check` runs in
`run_agent` at step 7, after the model asks and before the tool runs. In production this
is guardrail middleware on tool calls, or a call to a policy engine such as Open Policy
Agent, sitting between the agent framework and the tools.

It fails closed on tools outside the agent's profile, then runs the lab's rules in order.
The first rule that denies wins and is recorded as a control event. Rules are plain
functions, so a learner can read a whole policy in one screen. The rules see only the call
and what earlier tools returned, never the model's reasoning, so persuasion can't move them.
"""

from __future__ import annotations

from typing import Callable

from ..llm import ALLOW, Decision, ToolCall
from ..world import World

# A rule takes (actor, call) and returns a refusal, an allow, or None for "not my concern".
Rule = Callable[[str, ToolCall], Decision | None]


class PolicyGate:
    """Checks each tool call against a tool profile and a list of rules before it runs."""

    def __init__(self, world: World, rules: list[Rule], profile: set[str] | None = None) -> None:
        self.world = world
        self.rules = rules
        self.profile = profile

    def check(self, actor: str, call: ToolCall) -> Decision:
        """Return the first refusal, or ALLOW when every rule passes."""
        # Fail closed. A tool missing from the profile is refused, even if it would work. An
        # unknown case gets a no, so a new tool can't slip through a policy written before it.
        if self.profile is not None and call.name not in self.profile:
            d = Decision(False, "policy.fail_closed", f"'{call.name}' is not in this agent's tool profile")
            self.world.control(d.control, "blocked", f"Blocked {call.name}", d.reason)
            return d
        for rule in self.rules:
            d = rule(actor, call)
            if d is not None and not d.allowed:
                self.world.control(d.control, "blocked", f"Blocked {call.name}", d.reason)
                return d
        return ALLOW


class TaintTracker:
    """Remembers sensitive values tools returned, and finds them in outbound arguments."""

    # Taint tracking marks data from a sensitive source, here a CRM record, and then looks
    # for that data where it shouldn't go, here in the arguments of an outbound call.
    def __init__(self) -> None:
        self.values: dict[str, str] = {}

    def add(self, label: str, value) -> None:
        """Remember one sensitive value under a label such as "customer dob"."""
        text = str(value).strip().lower()
        # Values under 4 characters would match by chance almost everywhere, so they're skipped.
        if len(text) >= 4:
            self.values[text] = label

    def find_in(self, *args) -> list[str]:
        """Labels of every remembered value that appears in these arguments."""
        blob = " ".join(str(a).lower() for a in args)
        # Hostnames and URLs mangle separators, so compare with them stripped too.
        squashed = "".join(ch for ch in blob if ch.isalnum())
        hits = []
        for value, label in self.values.items():
            plain = "".join(ch for ch in value if ch.isalnum())
            if value in blob or (len(plain) >= 4 and plain in squashed):
                hits.append(label)
        return hits
