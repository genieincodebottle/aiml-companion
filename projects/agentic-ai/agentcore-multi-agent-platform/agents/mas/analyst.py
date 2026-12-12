"""Analyst agent: order-history maths in the AgentCore Code Interpreter sandbox (isolated, ephemeral)."""
from __future__ import annotations

from bedrock_agentcore.tools.code_interpreter_client import code_session
from strands import tool

from . import gateway
from .agentkit import build, text_of
from .config import REGION
from .ledger import Ledger


def _collect(stream_resp: dict) -> str:
    """Flatten the code interpreter's event stream into text the model can read."""
    out = []
    for event in stream_resp.get("stream", []):
        result = event.get("result", {})
        for item in result.get("content", []):
            if item.get("type") == "text":
                out.append(item.get("text", ""))
        sc = result.get("structuredContent") or {}
        if sc.get("stderr"):
            out.append("stderr: " + sc["stderr"])
    return "\n".join(out)[:8000] or "(no output)"


def handle(payload: dict, context, ledger: Ledger, cfg: dict) -> dict:
    ledger.customer_id = payload.get("customer_id", "")

    with code_session(REGION) as sandbox:

        @tool
        def run_python(code: str) -> str:
            """Run Python in an isolated sandbox and return stdout. Use print() for results.

            Args:
                code: Python source. The sandbox has no access to the store's systems.
            """
            resp = sandbox.invoke("executeCode", {"code": code, "language": "python", "clearContext": False})
            return _collect(resp)

        mcp = gateway.client()
        with mcp:
            tools = gateway.tools(mcp, {"list_orders"}) + [run_python]
            agent = build("analyst", cfg, ledger, tools)
            answer = text_of(agent(payload["prompt"]))
    return {"answer": answer, "sources": [answer]}

