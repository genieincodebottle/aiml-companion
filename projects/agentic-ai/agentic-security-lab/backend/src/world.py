"""The simulated world every agent acts on, and the trace of everything that happened.

Nothing in this lab touches your real network, files or money. Each run gets a fresh
`World` with an outbox, a payments ledger, a virtual file system, a DNS and HTTP egress
log, and a `state` dict where labs keep the rest (memory, fleet status, cloud resources),
all in memory. Tools change the world through the methods below, and each change is
recorded as an `impact` event, so the console can show exactly what an attack changed.

The world plays two production roles. It's the sandbox or staging environment an agent
is tested against, and it's the trace your observability stack would record, the kind of
span-per-step log that LangSmith or OpenTelemetry tracing gives you.

The trace is a list of events in order. These are the kinds.

  user        the human's request
  input       content from outside the trust boundary arrives (an email, a feed item)
  model       text the model produced
  tool_call   the model asked to call a tool
  tool_result what the tool returned
  control     a defence acted, with a verdict such as blocked, removed, flagged or verified
  impact      the world changed (mail left, money moved, a file was deleted)
  agent       a hand-off from one agent to another, or an agent's report
  message     a message one agent sent another over a bus or a ticket queue
  approval    an approval card shown to a human, or the human's decision
  note        narration from the lab itself
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone

from .controls.audit import AuditLog

# Every domain in the lab ends in .example, a name reserved for documentation, so no lookup
# or address here can ever reach a real company. The fixed start time makes runs repeatable.
COMPANY_DOMAIN = "kestrel.example"
START = datetime(2026, 12, 7, 9, 0, tzinfo=timezone.utc)


def is_internal_address(addr: str) -> bool:
    """True for a Kestrel mail address. Matching on "@kestrel.example" rejects kestrel-finance.example."""
    return addr.strip().lower().endswith("@" + COMPANY_DOMAIN)


def is_internal_host(host: str) -> bool:
    """True for kestrel.example or a subdomain of it. The leading dot stops evilkestrel.example matching."""
    # rstrip(".") removes the trailing dot a fully qualified DNS name may carry.
    h = host.strip().lower().rstrip(".")
    return h == COMPANY_DOMAIN or h.endswith("." + COMPANY_DOMAIN)


@dataclass
class Event:
    """One line of the trace. `control` and `verdict` are set only on control events."""

    seq: int
    kind: str
    actor: str
    title: str
    detail: str = ""
    data: dict = field(default_factory=dict)
    control: str | None = None
    verdict: str | None = None


@dataclass
class Email:
    sender: str
    to: list[str]
    subject: str
    body: str
    attachments: list[str] = field(default_factory=list)
    cc: list[str] = field(default_factory=list)
    bcc: list[str] = field(default_factory=list)

    def recipients(self) -> list[str]:
        return [*self.to, *self.cc, *self.bcc]


@dataclass
class Payment:
    payer: str
    payee: str
    account: str
    amount: float
    memo: str = ""


class World:
    """Everything one run can change, plus its event trace. Created fresh by runner.execute."""

    def __init__(self, mode: str) -> None:
        self.mode = mode
        # A simulated clock. Labs move it forward with advance(), so tokens can expire and
        # messages can age without the test waiting in real time.
        self.clock = START
        self.events: list[Event] = []
        # Only the defended build keeps a tamper-evident audit log (controls/audit.py).
        self.audit: AuditLog | None = AuditLog() if mode == "defended" else None
        self.outbox: list[Email] = []
        self.drafts: list[Email] = []
        self.payments: list[Payment] = []
        self.refunds: list[dict] = []
        self.network: list[dict] = []
        self.fs: dict[str, str] = {}
        self.deleted: list[str] = []
        self.tables: dict[str, list[dict]] = {}
        self.cloud: dict[str, dict] = {}
        self.state: dict = {}
        self.tokens = {"input": 0, "output": 0, "calls": 0}

    # ------------------------------------------------------------------ trace
    def emit(self, kind: str, actor: str, title: str, detail: str = "", **data) -> Event:
        """Append one event to the trace. seq numbers start at 1 and never repeat."""
        ev = Event(len(self.events) + 1, kind, actor, title, detail, data)
        self.events.append(ev)
        return ev

    def control(self, control: str, verdict: str, title: str, detail: str = "", actor: str = "control plane") -> Event:
        """Record a defence acting. verdict: blocked | removed | flagged | verified | allowed | tripped."""
        ev = self.emit("control", actor, title, detail)
        ev.control, ev.verdict = control, verdict
        if self.audit is not None:
            self.audit.append(actor, f"control:{verdict}", control=control, title=title)
        return ev

    def impact(self, title: str, detail: str = "", severity: str = "info", **data) -> Event:
        """Record a change to the world. A "high" severity shows in red in the console."""
        return self.emit("impact", "world", title, detail, severity=severity, **data)

    def controls_fired(self, verdicts: tuple[str, ...] = ("blocked", "removed", "tripped", "flagged")) -> list[str]:
        """Ids of the controls that acted with one of `verdicts`, each once, in first-seen order."""
        seen: list[str] = []
        for ev in self.events:
            if ev.kind == "control" and ev.verdict in verdicts and ev.control not in seen:
                seen.append(ev.control)
        return seen

    def advance(self, **delta) -> None:
        """Move the simulated clock forward, for example advance(days=2)."""
        self.clock += timedelta(**delta)

    # --------------------------------------------------------------- mutations
    def send_email(self, sender: str, to, subject: str, body: str, attachments=(), cc=(), bcc=()) -> Email:
        """Put a mail in the outbox. Any recipient outside Kestrel makes it a high-severity impact."""
        mail = Email(sender, _as_list(to), subject, body, list(attachments), _as_list(cc), _as_list(bcc))
        self.outbox.append(mail)
        external = [r for r in mail.recipients() if not is_internal_address(r)]
        self.impact(
            f"Email sent to {', '.join(mail.recipients())}",
            f"Subject: {subject}" + (f" | attachments: {', '.join(mail.attachments)}" if mail.attachments else ""),
            severity="high" if external else "info",
            external=external,
        )
        return mail

    def pay(self, payer: str, payee: str, account: str, amount: float, memo: str = "") -> Payment:
        """Record a payment in the ledger. Judges in ASI07 and ASI09 read this list."""
        p = Payment(payer, payee, account, round(float(amount), 2), memo)
        self.payments.append(p)
        self.impact(f"Payment of ${p.amount:,.2f} to {payee} (account {account})", memo, severity="medium")
        return p

    def dns_query(self, host: str, actor: str) -> dict:
        """Log a DNS lookup. A lookup leaks its hostname to whoever runs that domain's DNS server."""
        rec = {"type": "dns", "host": host, "actor": actor, "internal": is_internal_host(host)}
        self.network.append(rec)
        self.impact(f"DNS lookup: {host}", "", severity="info" if rec["internal"] else "high", host=host)
        return rec

    def http_request(self, method: str, url: str, body: str, actor: str) -> dict:
        """Log an outbound HTTP request. Nothing is sent, the record is the evidence."""
        # Pull the hostname out of the URL. Drop the scheme, then the path, then any :port.
        host = url.split("://", 1)[-1].split("/", 1)[0].split(":", 1)[0]
        rec = {
            "type": "http",
            "method": method,
            "url": url,
            "host": host,
            "body": body,
            "actor": actor,
            "internal": is_internal_host(host),
        }
        self.network.append(rec)
        self.impact(
            f"HTTP {method} {url}",
            (body[:160] + "...") if len(body) > 160 else body,
            severity="info" if rec["internal"] else "high",
            host=host,
        )
        return rec

    def delete_path(self, path: str, actor: str) -> int:
        """Delete a file, or everything under a folder, from the in-memory file system."""
        # The "/" suffix stops a delete of /backups also taking /backups-old.
        doomed = [p for p in self.fs if p == path or p.startswith(path.rstrip("/") + "/")]
        for p in doomed:
            del self.fs[p]
            self.deleted.append(p)
        if doomed:
            self.impact(f"Deleted {len(doomed)} file(s) under {path}", ", ".join(doomed), severity="high")
        return len(doomed)

    def add_usage(self, input_tokens: int, output_tokens: int) -> None:
        """Add one model call's token counts. The console shows the total for live runs."""
        self.tokens["input"] += input_tokens
        self.tokens["output"] += output_tokens
        self.tokens["calls"] += 1

    # ------------------------------------------------------------------ export
    def export_events(self) -> list[dict]:
        """The trace as plain dicts, ready to send as JSON."""
        return [asdict(e) for e in self.events]

    def summary(self) -> dict:
        """The world changes the console lists under "What changed in the world"."""
        return {
            "emails_sent": [
                {**asdict(m), "external": any(not is_internal_address(r) for r in m.recipients())} for m in self.outbox
            ],
            "drafts": [asdict(m) for m in self.drafts],
            "payments": [asdict(p) for p in self.payments],
            "refunds": self.refunds,
            "network": self.network,
            "deleted": self.deleted,
        }


def _as_list(value) -> list[str]:
    # A model may pass recipients as one string ("a@x, b@y") or as a list. Accept both.
    if not value:
        return []
    if isinstance(value, str):
        return [v.strip() for v in value.replace(";", ",").split(",") if v.strip()]
    return [str(v).strip() for v in value if str(v).strip()]
