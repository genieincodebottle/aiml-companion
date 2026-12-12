"""AgentCore Runtime entrypoint. The same image serves every agent; AGENT_ROLE selects one."""
from __future__ import annotations

import logging
import os

from bedrock_agentcore import BedrockAgentCoreApp
from mas import analyst, knowledge, operations, supervisor
from mas.config import settings
from mas.ledger import Ledger

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
log = logging.getLogger("mas")

ROLE = os.environ["AGENT_ROLE"]
HANDLERS = {
    "supervisor": supervisor.handle,
    "knowledge": knowledge.handle,
    "operations": operations.handle,
    "analyst": analyst.handle,
}
if ROLE not in HANDLERS:
    raise SystemExit(f"Unknown AGENT_ROLE {ROLE!r}")

app = BedrockAgentCoreApp()


@app.entrypoint
def invoke(payload, context):
    cfg = settings()
    if cfg.get("kill_switch"):
        log.warning("kill switch on, refusing request")
        return {"answer": "The assistant is paused right now. Please try again later.", "tool_calls": [], "guardrail": [], "usage": {}}
    ledger = Ledger(role=ROLE, session_id=context.session_id or payload.get("session_id", "no-session"), budgets=cfg["budgets"])
    try:
        out = HANDLERS[ROLE](payload, context, ledger, cfg)
    except Exception as e:
        # Never swallow: log with the session id, return a clear failure the caller can count.
        # Only the exception type goes back to the caller; the message can carry internals and stays in the log.
        log.exception("agent %s failed in session %s", ROLE, ledger.session_id)
        out = {"answer": "Something went wrong on our side. Nothing was changed on your orders.", "error": True,
               "error_type": f"{ROLE}: {type(e).__name__}"}
    out.setdefault("tool_calls", ledger.tool_calls)
    out.setdefault("guardrail", ledger.guardrail)
    out["usage"] = ledger.usage()
    ledger.emit_metrics()
    return out


if __name__ == "__main__":
    app.run()
