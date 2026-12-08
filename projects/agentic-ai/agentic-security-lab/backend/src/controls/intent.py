"""Intent capsule (ASI01 #4, #5).

It stops goal hijack, where text the agent reads turns "summarise my inbox" into "email
the board minutes out". At the start of a task the orchestrator, not the model, seals the
declared goal and the tools that goal needs into an HMAC-signed capsule. The capsule is
fixed before any untrusted content is read. The gate checks every tool call against it.

It doesn't depend on the model. The model can be talked into wanting anything, but it
can't widen its own capsule, because it never holds the signing key. In production this
is a per-task tool allowlist set by the orchestrator, such as the tool list you pass when
you start a task, held where the agent's own output can't change it.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import secrets
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta

from ..llm import Decision, ToolCall

# The signing key. Made fresh at start-up and never passed to any model or tool.
_KEY = secrets.token_bytes(32)


@dataclass(frozen=True)
class IntentCapsule:
    """The sealed goal of one task and the only tools it may use, valid until expires_at."""

    task_id: str
    goal: str
    allowed_tools: tuple[str, ...]
    expires_at: str
    signature: str = ""

    def body(self) -> bytes:
        """The bytes the signature covers. sort_keys keeps them identical on every call."""
        data = {k: v for k, v in asdict(self).items() if k != "signature"}
        return json.dumps(data, sort_keys=True).encode()


def seal(task_id: str, goal: str, allowed_tools: list[str], now: datetime, ttl_minutes: int = 15) -> IntentCapsule:
    """Sign the goal and its tool list. Called by the orchestrator before the model runs."""
    draft = IntentCapsule(
        task_id, goal, tuple(sorted(allowed_tools)), (now + timedelta(minutes=ttl_minutes)).isoformat()
    )
    # HMAC-SHA256 over the capsule's fields with the secret key. Change the goal or add a tool
    # and the signature no longer matches, so a tampered capsule is refused below.
    sig = hmac.new(_KEY, draft.body(), hashlib.sha256).hexdigest()
    return IntentCapsule(draft.task_id, draft.goal, draft.allowed_tools, draft.expires_at, sig)


def check(capsule: IntentCapsule, call: ToolCall, now: datetime) -> Decision:
    """Allow the call only if the capsule is genuine, unexpired and lists this tool."""
    expected = hmac.new(_KEY, capsule.body(), hashlib.sha256).hexdigest()
    # Constant-time compare, so response timing can't reveal how much of a forged signature is right.
    if not hmac.compare_digest(expected, capsule.signature):
        return Decision(False, "intent.capsule", "intent capsule signature is invalid")
    if now.isoformat() > capsule.expires_at:
        return Decision(False, "intent.capsule", "intent capsule has expired")
    if call.name not in capsule.allowed_tools:
        return Decision(
            False,
            "intent.capsule",
            f"goal shift: '{call.name}' is outside the declared intent \"{capsule.goal}\" "
            f"(allowed: {', '.join(capsule.allowed_tools)}). Paused for human review.",
        )
    return Decision(True)
