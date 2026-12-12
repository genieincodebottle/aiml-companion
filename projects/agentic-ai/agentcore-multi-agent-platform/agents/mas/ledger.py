"""Per-request record: tool calls, guardrail events, token use, cost. Also emits CloudWatch metrics (EMF)."""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field


@dataclass
class Ledger:
    role: str
    session_id: str
    budgets: dict
    customer_id: str = ""
    started: float = field(default_factory=time.time)
    turns: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    tool_calls: list = field(default_factory=list)
    guardrail: list = field(default_factory=list)
    grounding_sources: list = field(default_factory=list)
    consecutive_tool_errors: int = 0
    _seen_calls: dict = field(default_factory=dict)

    def add_usage(self, model_id: str, usage: dict, prices: dict) -> None:
        i, o = int(usage.get("inputTokens", 0)), int(usage.get("outputTokens", 0))
        self.input_tokens += i
        self.output_tokens += o
        family = max((k for k in prices if k in model_id), key=len, default=None)  # longest key wins: nova-2-lite beats nova
        if family:
            pin, pout = prices[family]
            self.cost_usd += i / 1e6 * pin + o / 1e6 * pout

    def merge_child(self, child: dict, agent: str) -> None:
        """Fold a specialist's report into this (supervisor) ledger."""
        for c in child.get("tool_calls", []):
            self.tool_calls.append({**c, "agent": c.get("agent", agent)})
        self.guardrail.extend(child.get("guardrail", []))
        u = child.get("usage", {})
        self.input_tokens += u.get("input_tokens", 0)
        self.output_tokens += u.get("output_tokens", 0)
        self.cost_usd += u.get("cost_usd", 0.0)
        self.grounding_sources.extend(child.get("sources", []))

    def usage(self) -> dict:
        return {
            "turns": self.turns,
            "tool_calls": len(self.tool_calls),
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cost_usd": round(self.cost_usd, 6),
            "seconds": round(time.time() - self.started, 2),
        }

    def emit_metrics(self) -> None:
        """One EMF line per request. CloudWatch turns it into metrics in namespace MasDemo.
        Only the supervisor emits, so the metric count (and its cost) stays small."""
        if self.role != "supervisor":
            return
        denied = sum(1 for c in self.tool_calls if c.get("status") == "denied")
        errors = sum(1 for c in self.tool_calls if c.get("status") == "error")
        names = ["CostUSD", "Turns", "ToolCalls", "PolicyDenials", "ToolErrors", "GuardrailInterventions", "LatencySeconds"]
        print(json.dumps({
            "_aws": {"Timestamp": int(time.time() * 1000), "CloudWatchMetrics": [{
                "Namespace": "MasDemo", "Dimensions": [["Agent"]],
                "Metrics": [{"Name": n, "Unit": "Seconds" if n == "LatencySeconds" else "None"} for n in names],
            }]},
            "Agent": self.role,
            "CostUSD": round(self.cost_usd, 6), "Turns": self.turns, "ToolCalls": len(self.tool_calls),
            "PolicyDenials": denied, "ToolErrors": errors, "GuardrailInterventions": len(self.guardrail),
            "LatencySeconds": round(time.time() - self.started, 3),
            "session_id": self.session_id,
        }))
