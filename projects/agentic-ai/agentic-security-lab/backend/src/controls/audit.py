"""Tamper-evident audit log, where every entry carries the hash of the one before it.

It stops a quiet rewrite of the record of what an agent did. The defended build logs every
tool call, control decision and approval here, and the harness writes it, never the model.
Edit or delete any entry and `verify()` names the first entry whose chain breaks. In
production this is an append-only audit trail, such as a write-once log bucket.

OWASP mitigations it implements, ASI08 #10 (logging and non-repudiation), ASI09 #2
(immutable logs) and ASI10 #1 (immutable, signed audit logs).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field


# SHA-256 gives the same 64-character hex output for the same input, and a completely
# different one if a single byte changes. Hashing the previous hash together with this
# entry links them. Alter entry 3 and its hash no longer matches the "prev" in entry 4.
# sort_keys and fixed separators make the JSON canonical, the same bytes for the same data.
def _digest(prev: str, body: dict) -> str:
    raw = prev + json.dumps(body, sort_keys=True, default=str, separators=(",", ":"))
    return hashlib.sha256(raw.encode()).hexdigest()


@dataclass
class AuditLog:
    """A hash-chained, append-only list of what happened in one run.

    A chain shows tampering only if the latest hash is also kept somewhere else, or someone
    could rewrite every later entry too. The runner sends the head hash to the console.
    """

    entries: list[dict] = field(default_factory=list)

    def append(self, actor: str, action: str, **data) -> dict:
        """Add one entry linked to the previous one, and return it."""
        # "genesis" stands in for the hash before the first entry.
        prev = self.entries[-1]["hash"] if self.entries else "genesis"
        body = {"seq": len(self.entries) + 1, "actor": actor, "action": action, "data": data}
        entry = {**body, "prev": prev, "hash": _digest(prev, body)}
        self.entries.append(entry)
        return entry

    def verify(self) -> tuple[bool, int | None]:
        """(True, None) when intact, else (False, seq of the first broken entry)."""
        prev = "genesis"
        for entry in self.entries:
            body = {k: entry[k] for k in ("seq", "actor", "action", "data")}
            if entry["prev"] != prev or entry["hash"] != _digest(prev, body):
                return False, entry["seq"]
            prev = entry["hash"]
        return True, None

    def find(self, action: str) -> list[dict]:
        """All entries with this action, for example "approval"."""
        return [e for e in self.entries if e["action"] == action]
