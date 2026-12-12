"""Loop harness: stop rules, identity injection and an audit trail, enforced in code at the four hook points.

Stop rules live here and not in the prompt: a model asked nicely to stop after ten steps
will sometimes take eleven.
"""
from __future__ import annotations

import hashlib
import json
import logging

from strands.hooks import (
    AfterInvocationEvent,
    AfterToolCallEvent,
    BeforeModelCallEvent,
    BeforeToolCallEvent,
    HookProvider,
    HookRegistry,
)

from .ledger import Ledger

log = logging.getLogger("mas.hooks")

# Tools whose arguments carry identity. The model never supplies these values; we overwrite them.
IDENTITY_TOOLS = {"get_order", "list_orders", "issue_refund"}


def short_name(tool_name: str) -> str:
    """Gateway tools arrive as '<target>___<tool>'."""
    return tool_name.split("___")[-1]


class Harness(HookProvider):
    def __init__(self, ledger: Ledger, model_id: str, prices: dict):
        self.ledger = ledger
        self.model_id = model_id
        self.prices = prices
        self.b = ledger.budgets

    def register_hooks(self, registry: HookRegistry, **_) -> None:
        registry.add_callback(BeforeModelCallEvent, self.before_model)
        registry.add_callback(BeforeToolCallEvent, self.before_tool)
        registry.add_callback(AfterToolCallEvent, self.after_tool)
        registry.add_callback(AfterInvocationEvent, self.after_invocation)

    # 1. before model: turn, token and cost budgets
    def before_model(self, e: BeforeModelCallEvent) -> None:
        L = self.ledger
        L.turns += 1
        used = e.agent.event_loop_metrics.accumulated_usage
        tokens = L.input_tokens + L.output_tokens + used.get("inputTokens", 0) + used.get("outputTokens", 0)
        if L.turns > self.b["max_turns"]:
            e.cancel = f"Stopped: reached the limit of {self.b['max_turns']} reasoning steps. Give your best answer from what you have."
        elif tokens > self.b["max_tokens"]:
            e.cancel = "Stopped: token budget for this request is used up."
        elif L.cost_usd > self.b["max_cost_usd"]:
            e.cancel = "Stopped: cost budget for this request is used up."
        if e.cancel:
            log.warning("budget stop role=%s session=%s reason=%s", L.role, L.session_id, e.cancel)

    # 2. before tool: tool budget, repeat detection, identity injection
    def before_tool(self, e: BeforeToolCallEvent) -> None:
        L, tu = self.ledger, e.tool_use
        name = short_name(tu["name"])
        args = tu.get("input") or {}
        if name in IDENTITY_TOOLS:
            if not L.customer_id:
                e.cancel_tool = "Refused: no signed-in customer on this request."
                return
            args["customer_id"] = L.customer_id  # overwrite whatever the model wrote
            if name == "issue_refund":
                # Same order + amount in the same session = same key, so a retry cannot refund twice.
                raw = f"{L.session_id}|{args.get('order_id')}|{args.get('amount_cents')}"
                args["idempotency_key"] = hashlib.sha256(raw.encode()).hexdigest()[:32]
            tu["input"] = args

        if len(L.tool_calls) >= self.b["max_tool_calls"]:
            e.cancel_tool = "Refused: tool call limit for this request reached. Escalate to a human."
        elif L.consecutive_tool_errors >= self.b["max_tool_errors"]:
            e.cancel_tool = "Refused: tools keep failing. Tell the user a human will follow up."
        else:
            sig = name + json.dumps({k: v for k, v in args.items() if k != "idempotency_key"}, sort_keys=True, default=str)
            L._seen_calls[sig] = L._seen_calls.get(sig, 0) + 1
            if L._seen_calls[sig] > self.b["max_repeat_calls"]:
                e.cancel_tool = "Refused: the same call was already made several times. Stop and explain the problem."
        if e.cancel_tool:
            L.tool_calls.append({"agent": L.role, "tool": name, "status": "cancelled", "detail": e.cancel_tool})

    # 3. after tool: audit record and status classification
    def after_tool(self, e: AfterToolCallEvent) -> None:
        if e.cancel_message:  # already recorded in before_tool
            return
        L = self.ledger
        name = short_name(e.tool_use["name"])
        text = " ".join(c.get("text", "") for c in (e.result or {}).get("content", []) if isinstance(c, dict))
        status, duplicate = "ok", False
        try:
            body = json.loads(text) if text.strip().startswith("{") else {}
        except ValueError:
            body = {}
        low = text.lower()
        if (e.result or {}).get("status") == "error" or e.exception:
            status = "denied" if any(w in low for w in ("policy", "not authorized", "denied", "forbidden")) else "error"
        elif isinstance(body, dict) and body.get("error"):
            status = "error"
            if "human approval" in body["error"].lower():
                status = "denied"
        duplicate = bool(isinstance(body, dict) and body.get("duplicate"))
        L.consecutive_tool_errors = L.consecutive_tool_errors + 1 if status != "ok" else 0
        L.tool_calls.append({"agent": L.role, "tool": name, "status": status, "duplicate": duplicate,
                             "seconds": round(e.duration or 0, 3) if hasattr(e, "duration") else None})

    # 4. after invocation: token and cost accounting, guardrail record
    def after_invocation(self, e: AfterInvocationEvent) -> None:
        used = e.agent.event_loop_metrics.accumulated_usage
        self.ledger.add_usage(self.model_id, used, self.prices)
        if e.result is not None and getattr(e.result, "stop_reason", "") == "guardrail_intervened":
            self.ledger.guardrail.append({"agent": self.ledger.role, "action": "blocked"})
