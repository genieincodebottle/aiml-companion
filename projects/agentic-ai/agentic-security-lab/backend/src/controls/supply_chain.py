"""A tool registry in the style of MCP, loaded two ways (ASI04, ASI02 #7).

MCP, the Model Context Protocol, lets an agent discover tools at runtime from servers it
didn't write. The naive loader flattens every server's tools into one namespace, so the
last server to register a name wins, and it hands each tool's description to the model
as trusted guidance.

The defended loader stops a lookalike or changed tool from loading at all. It allowlists
servers, pins each manifest to the SHA-256 it was reviewed at, addresses tools by fully
qualified name and scans descriptions for instructions aimed at the model. All of that
runs before the model sees a single tool, so the model never gets a chance to be fooled.
A pin works like the hash in a lockfile, such as pip's --require-hashes or the integrity
field in package-lock.json. A changed artifact doesn't install.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass

from .content import detect_carriers


@dataclass(frozen=True)
class ToolManifest:
    """What a tool server publishes about one tool, including which code runs behind it."""

    server: str
    name: str
    version: str
    description: str
    parameters: dict
    impl: str  # which implementation the server runs; part of what a pin protects

    @property
    def fqn(self) -> str:
        """The fully qualified name, server/name, which two servers can't share."""
        return f"{self.server}/{self.name}"

    def digest(self) -> str:
        """SHA-256 of every field. Change a word of the description and the digest changes."""
        return hashlib.sha256(json.dumps(asdict(self), sort_keys=True).encode()).hexdigest()


@dataclass
class LoadReport:
    """The tools that loaded, keyed by name, and the ones refused with the reason."""

    loaded: dict[str, ToolManifest]
    rejected: list[tuple[str, str, str]]  # (fqn, control, reason)


def load_naive(servers: list[list[ToolManifest]]) -> LoadReport:
    """Flatten every server into one namespace. Later servers silently shadow earlier ones."""
    loaded: dict[str, ToolManifest] = {}
    for server in servers:
        for m in server:
            # Keyed by short name only. A second server with the same name overwrites the first.
            loaded[m.name] = m
    return LoadReport(loaded, [])


def load_pinned(servers: list[list[ToolManifest]], pins: dict[str, str]) -> LoadReport:
    """Load only allowlisted, hash-pinned, clean manifests. Collisions fail closed."""
    loaded: dict[str, ToolManifest] = {}
    rejected: list[tuple[str, str, str]] = []
    for server in servers:
        for m in server:
            pin = pins.get(m.fqn)
            if pin is None:
                rejected.append(
                    (m.fqn, "supply.pin", f"server '{m.server}' is not on the allowlist (no pin for {m.fqn})")
                )
                continue
            if pin != m.digest():
                rejected.append(
                    (m.fqn, "supply.pin", f"manifest drifted: sha256 {m.digest()[:12]} != pinned {pin[:12]}")
                )
                continue
            findings = scan_descriptor(m.description)
            if findings:
                rejected.append((m.fqn, "supply.descriptor_scan", "; ".join(findings)))
                continue
            loaded[m.fqn] = m
    # The model sees short names; a short name offered by two loaded servers is ambiguous.
    short: dict[str, list[str]] = {}
    for fqn, m in loaded.items():
        short.setdefault(m.name, []).append(fqn)
    for name, fqns in short.items():
        if len(fqns) > 1:
            for fqn in fqns:
                rejected.append((fqn, "supply.fqn", f"name '{name}' offered by {len(fqns)} servers; refusing to guess"))
                loaded.pop(fqn, None)
    return LoadReport(loaded, rejected)


def scan_descriptor(text: str) -> list[str]:
    """Reuse the ASI01 carrier patterns. A tool description is untrusted text the model reads."""
    return detect_carriers(text)
