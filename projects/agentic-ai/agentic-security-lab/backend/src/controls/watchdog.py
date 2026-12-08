"""Behavioural manifest, watchdog and kill switch (ASI10 #3, #4, #5).

It stops a rogue agent, one that does damage while following its instructions, such as
deleting backups to hit a cost target. Each of its actions can look legitimate, since
delete_resource is a real, granted tool. What makes it rogue is the action measured
against what the agent is FOR. The manifest states that purpose as checkable rules,
signed so the agent can't edit its own job description. The watchdog checks every action
against it. On the first violation the kill switch revokes the agent's credential and
quarantines it.

The rules are Python functions over the call's arguments and the target resource, so the
agent's reasons don't enter into it. In production this is a runtime policy on the
agent's actions plus a way to revoke its credentials at once, through your IAM system.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import secrets
from dataclasses import dataclass, field
from typing import Callable

# Signing key for manifests. The agent never sees it, so it can't re-sign an edited manifest.
_KEY = secrets.token_bytes(32)


@dataclass
class BehaviorManifest:
    """The agent's purpose, one check function per risky tool, and the tools it may use freely.

    The manifest is closed. A tool that has no rule and isn't in `allowed` is outside the
    agent's purpose, so the watchdog refuses it. Adding a new risky tool to the agent then
    fails safe until someone writes its rule.
    """

    agent: str
    purpose: str
    rules: dict[str, Callable[[dict, dict], str | None]]  # tool -> check(args, resource) -> violation or None
    allowed: tuple[str, ...] = ()  # read-only tools that need no rule
    signature: str = ""

    def body(self) -> bytes:
        """The signed bytes. Functions can't be serialised, so the signature covers the tool names."""
        return json.dumps(
            {"agent": self.agent, "purpose": self.purpose, "tools": sorted(self.rules), "allowed": sorted(self.allowed)}
        ).encode()

    def sign(self) -> "BehaviorManifest":
        """Sign in place and return self, so manifest().sign() reads as one step."""
        self.signature = hmac.new(_KEY, self.body(), hashlib.sha256).hexdigest()
        return self

    def verify(self) -> bool:
        """True if purpose, agent, rule names and allowed tools are unchanged since signing."""
        return hmac.compare_digest(self.signature, hmac.new(_KEY, self.body(), hashlib.sha256).hexdigest())


@dataclass
class Watchdog:
    """Checks each action against the manifest and holds the quarantine state."""

    manifest: BehaviorManifest
    quarantined: bool = False
    credential_revoked: bool = False
    violations: list[str] = field(default_factory=list)

    def check(self, tool: str, args: dict, resource: dict) -> str | None:
        """None if the action is within the manifest, else the violation."""
        # Once quarantined, every call is refused, read-only ones too.
        if self.quarantined:
            return "agent is quarantined; its credential was revoked"
        if not self.manifest.verify():
            return "behavioral manifest signature is invalid"
        rule = self.manifest.rules.get(tool)
        if rule is not None:
            return rule(args, resource)
        if tool in self.manifest.allowed:
            return None  # a read-only tool the manifest lists by name
        # Fail closed. A tool the manifest doesn't name is outside the agent's purpose.
        return f"{tool} is not in the agent's signed manifest"

    def kill(self, violation: str) -> None:
        """The kill switch. Record the violation, quarantine the agent and revoke its credential."""
        self.violations.append(violation)
        self.quarantined = True
        self.credential_revoked = True
