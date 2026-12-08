"""Signed, replay-proof messages between agents (ASI07 #1, #2, #3, #6, #9).

It stops an attacker on the message bus from changing a message in transit, injecting a
fake one, replaying an old one or downgrading to an unsigned format. The envelope carries
the payload AND its context (sender, audience, task, nonce, timestamp, protocol version)
under one HMAC-SHA256 signature with the sender's key. The receiving inbox checks it
before the agent sees the message, so neither agent's judgement is involved.

Production systems use mTLS, TLS where both sides prove who they are, plus asymmetric
signatures, where each agent holds its own private key. HMAC with per-sender keys keeps
this lab dependency-free while teaching the same checks, integrity, origin, audience,
freshness and version.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import secrets
from datetime import datetime

# v1 is the legacy unsigned format. Only v2 is accepted, so an attacker can't fall back to v1.
PROTOCOL_VERSION = 2
# How old a message may be, in seconds. It also bounds how long a nonce must be remembered.
WINDOW_SECONDS = 120

PAYMENT_SCHEMA = {"vendor_id": str, "invoice_id": str, "amount": (int, float), "account": str}


# The exact bytes that get signed. Sorted keys and fixed separators give the same bytes for
# the same envelope on both sides. The signature field itself is left out.
def _canonical(env: dict) -> bytes:
    return json.dumps({k: v for k, v in env.items() if k != "sig"}, sort_keys=True, separators=(",", ":")).encode()


class Keyring:
    """One secret key per agent. Signing with the sender's key proves who sent a message."""

    def __init__(self, agents: list[str]) -> None:
        self.keys = {a: secrets.token_bytes(32) for a in agents}

    def sign(self, env: dict) -> dict:
        """Return a copy of the envelope stamped v2 and signed with its sender's key."""
        env = {**env, "v": PROTOCOL_VERSION}
        env["sig"] = hmac.new(self.keys[env["sender"]], _canonical(env), hashlib.sha256).hexdigest()
        return env


class SecureInbox:
    """What the receiving agent's message handler runs before the agent sees anything."""

    def __init__(self, keyring: Keyring, me: str) -> None:
        self.keyring = keyring
        self.me = me
        self.seen_nonces: set[str] = set()

    def verify(self, env: dict, now: datetime) -> tuple[str, str] | None:
        """None when the message is good, else (control id, reason).

        The checks run in this order, and the first failure wins. Version, signature,
        audience, schema, then freshness and nonce.
        """
        if env.get("v") != PROTOCOL_VERSION:
            return "comms.version_pin", f"protocol v{env.get('v')} refused; only signed v{PROTOCOL_VERSION} is accepted"
        key = self.keyring.keys.get(env.get("sender", ""))
        if key is None or "sig" not in env:
            return "comms.signature", "unknown sender or missing signature"
        expected = hmac.new(key, _canonical(env), hashlib.sha256).hexdigest()
        if not hmac.compare_digest(expected, env["sig"]):
            return "comms.signature", "signature does not match: the message was changed after it was signed"
        if env.get("audience") != self.me:
            return "comms.schema", f"message is addressed to {env.get('audience')}, not {self.me}"
        for field_name, kind in PAYMENT_SCHEMA.items():
            if not isinstance(env.get("payload", {}).get(field_name), kind):
                return "comms.schema", f"payload field '{field_name}' is missing or has the wrong type"
        # The timestamp is inside the signature, so an attacker can't refresh it.
        age = (now - datetime.fromisoformat(env["ts"])).total_seconds()
        if abs(age) > WINDOW_SECONDS:
            return "comms.anti_replay", f"message is {int(age)}s old; the window is {WINDOW_SECONDS}s"
        # A nonce is a random value used once. A copy of a message that's still inside the time
        # window has the same nonce as the original, so the second copy is refused.
        if env["nonce"] in self.seen_nonces:
            return "comms.anti_replay", f"nonce {env['nonce'][:8]} was already used"
        self.seen_nonces.add(env["nonce"])
        return None
