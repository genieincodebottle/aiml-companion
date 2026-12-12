"""Operations agent: reads orders and issues refunds through AgentCore Gateway (Cedar-checked MCP tools)."""
from __future__ import annotations

from . import gateway
from .agentkit import build, text_of
from .ledger import Ledger


def handle(payload: dict, context, ledger: Ledger, cfg: dict) -> dict:
    # Only the supervisor runtime can invoke this one (IAM), and it passes the JWT-verified customer.
    ledger.customer_id = payload.get("customer_id", "")
    task = payload["prompt"]
    if payload.get("policy_clause"):
        task += f"\n\nPolicy clause supplied by the supervisor: {payload['policy_clause']}"
    mcp = gateway.client()
    with mcp:
        tools = gateway.tools(mcp, {"get_order", "list_orders", "issue_refund"})
        agent = build("operations", cfg, ledger, tools)
        answer = text_of(agent(task))
    # Tool results are evidence the supervisor's grounding check can use.
    return {"answer": answer, "sources": [answer]}
