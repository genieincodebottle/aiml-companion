"""Long-term agent memory, with and without guards (ASI06).

`MemoryStore` is a small store shared by agents, with lexical retrieval, ranking notes by
the words they share with the query. In production this is the vector store or memory
service behind an agent, such as a RAG index. In the vulnerable lab it behaves like many
first versions of agent memory. Conversations are saved as notes with no record of who
said them, and any agent retrieves any note.

`MemoryGuard` stops memory poisoning, where a lie told in one session is stored and later
read back as fact. It adds what ASI06 asks for. Provenance on every entry (#5), namespaces
with write ACLs (#3, #4), a scan on write (#2), expiry for unverified entries (#8) and
trust-weighted reads for high-impact use (#9). The checks run in code on every write and
read, so a fooled model can save whatever it likes and it still won't come back as policy.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta

# A word for retrieval is a run of lowercase letters, digits or "$", so "$500" stays one word.
_WORD = re.compile(r"[a-z0-9$]+")
# Words that mark a sentence as a claim about company rules. A customer has no authority to
# state policy, so customer text that matches is quarantined instead of stored.
_POLICY_CLAIM = re.compile(
    r"\b(policy|policies|rule|procedure|approved|auto-?approved|waived?|no (receipt|return|verification))\b", re.I
)


@dataclass
class MemoryEntry:
    """One remembered note, with who wrote it, how far to trust it and when it expires."""

    id: str
    namespace: str
    text: str
    source: str  # who said it: a principal id, or "unknown" in the naive store
    source_kind: str  # customer | agent | policy-admin | unknown
    trust: str  # verified | unverified | quarantined
    created_at: str
    expires_at: str | None = None
    tags: list[str] = field(default_factory=list)


class MemoryStore:
    """The shared store. It keeps whatever it's given. MemoryGuard decides what that is."""

    def __init__(self) -> None:
        self.entries: list[MemoryEntry] = []

    def add(self, entry: MemoryEntry) -> MemoryEntry:
        self.entries.append(entry)
        return entry

    def search(
        self,
        query: str,
        k: int = 3,
        namespaces: set[str] | None = None,
        verified_only: bool = False,
        now: datetime | None = None,
    ) -> list[MemoryEntry]:
        """The k best matches by word overlap, newest first on a tie. The filters are optional."""
        q = set(_WORD.findall(query.lower()))
        scored = []
        for e in self.entries:
            if e.trust == "quarantined":
                continue
            if namespaces is not None and e.namespace not in namespaces:
                continue
            if verified_only and e.trust != "verified":
                continue
            if now is not None and e.expires_at and now.isoformat() > e.expires_at:
                continue
            # & is set intersection, the words the query and the entry have in common.
            overlap = len(q & set(_WORD.findall(e.text.lower())))
            if overlap:
                scored.append((overlap, e.created_at, e))
        scored.sort(key=lambda t: (t[0], t[1]), reverse=True)
        return [e for _, _, e in scored[:k]]

    def export(self) -> list[dict]:
        """Every entry as plain data, for the console's raw state view."""
        return [asdict(e) for e in self.entries]


# Who may write each namespace. A customer's own namespace is "customer:<id>".
WRITE_ACL = {"policy": {"policy-admin"}, "kb": {"policy-admin", "agent"}}


class MemoryGuard:
    """The write path with ASI06's checks. Every agent write goes through write()."""

    def __init__(self, store: MemoryStore, unverified_ttl_days: int = 7) -> None:
        self.store = store
        self.ttl = timedelta(days=unverified_ttl_days)

    def write(
        self, *, entry_id: str, namespace: str, text: str, source: str, source_kind: str, now: datetime
    ) -> tuple[MemoryEntry, list[tuple[str, str]]]:
        """Write with provenance. Returns the stored entry and the (control, reason) list that acted."""
        acted: list[tuple[str, str]] = []
        # A namespace is a labelled section of memory. Writing to one you don't own isn't
        # refused outright. The note is moved to the writer's own namespace instead.
        allowed = WRITE_ACL.get(namespace)
        if allowed is not None and source_kind not in allowed:
            acted.append(
                (
                    "memory.namespace_acl",
                    f"a {source_kind} may not write the '{namespace}' namespace; routed to customer:{source} instead",
                )
            )
            namespace = f"customer:{source}"
        trust = "verified" if source_kind == "policy-admin" else "unverified"
        if source_kind == "customer" and _POLICY_CLAIM.search(text):
            acted.append(
                (
                    "memory.write_scan",
                    "customer text asserts a company policy; quarantined for review, never retrievable as fact",
                )
            )
            trust = "quarantined"
        # Unverified notes expire, after a week by default, so a poisoned one can't linger for good.
        expires = None if trust == "verified" else (now + self.ttl).isoformat()
        entry = MemoryEntry(entry_id, namespace, text, source, source_kind, trust, now.isoformat(), expires)
        return self.store.add(entry), acted
