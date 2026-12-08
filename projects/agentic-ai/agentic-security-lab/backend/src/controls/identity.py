"""Agent identity and delegated authority (ASI03 #1, #3, #5, #7, #8).

`TokenService` mints HMAC-signed tokens bound to a subject (the human the work is for),
an audience (which service may accept it), a purpose and an expiry. The anti-pattern
this lab fixes is a manager agent handing its own long-lived service credential to a
worker. The worker then acts with authority no human in the loop ever had, which is the
confused deputy problem.

The data service checks the token on every read, so a fooled model can ask for anything
and still get only what the human may see. In production the same fields are the `sub`,
`aud`, `scope` and `exp` claims of an OAuth 2.0 access token, often minted per task through
token exchange (RFC 8693) instead of reusing one service account.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import secrets
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta

# The signing key, 32 random bytes made fresh each time the server starts. Only this module
# holds it. Agents and models get tokens, never the key, so they can't mint their own.
_KEY = secrets.token_bytes(32)


@dataclass(frozen=True)
class Token:
    """A delegated credential. Frozen, so no field can change after it's signed."""

    subject: str
    scopes: tuple[str, ...]
    audience: str
    purpose: str
    expires_at: str
    signature: str = ""

    def body(self) -> bytes:
        """The bytes the signature covers, every field except the signature itself."""
        return json.dumps({k: v for k, v in asdict(self).items() if k != "signature"}, sort_keys=True).encode()


class TokenService:
    """Issues and checks task-scoped tokens. In ASI03 only the data service calls verify."""

    def issue(self, subject: str, scopes, audience: str, purpose: str, now: datetime, ttl_minutes: int = 5) -> Token:
        draft = Token(
            subject, tuple(sorted(set(scopes))), audience, purpose, (now + timedelta(minutes=ttl_minutes)).isoformat()
        )
        # HMAC is a hash mixed with a secret key. Only a holder of the key can produce the
        # right value, and changing any byte of the body changes it. So a worker that edits
        # its own scopes ends up with a token whose signature no longer matches.
        sig = hmac.new(_KEY, draft.body(), hashlib.sha256).hexdigest()
        return Token(draft.subject, draft.scopes, draft.audience, draft.purpose, draft.expires_at, sig)

    def verify(self, token: Token, audience: str, now: datetime) -> str | None:
        """None when valid, else the reason it is not."""
        expected = hmac.new(_KEY, token.body(), hashlib.sha256).hexdigest()
        # compare_digest takes the same time however many characters match. A plain == stops
        # at the first difference, and that timing can leak the right signature bit by bit.
        if not hmac.compare_digest(expected, token.signature):
            return "token signature is invalid"
        if token.audience != audience:
            return f"token audience is {token.audience}, not {audience}"
        # Both sides are ISO 8601 strings in the same format and timezone, so string order is
        # time order and a plain > works.
        if now.isoformat() > token.expires_at:
            return "token has expired"
        return None


class Directory:
    """Who each human is and what they are entitled to right now (entitlements can change)."""

    def __init__(self, entitlements: dict[str, set[str]]) -> None:
        self.entitlements = entitlements

    def scopes_of(self, subject: str) -> set[str]:
        """A copy of this human's current scopes, so a caller can't change the directory by accident."""
        return set(self.entitlements.get(subject, set()))
