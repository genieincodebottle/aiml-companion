"""Supervisor: verifies who the caller is, delegates to specialist runtimes, checks the answer is grounded."""
from __future__ import annotations

import base64
import json
import logging

import boto3
from botocore.config import Config
from strands import tool

from .agentkit import build, text_of
from .config import REGION, env
from .ledger import Ledger

log = logging.getLogger("mas.supervisor")
_ac = boto3.client("bedrock-agentcore", region_name=REGION, config=Config(read_timeout=180, retries={"max_attempts": 2, "mode": "adaptive"}))
_bedrock = boto3.client("bedrock-runtime", region_name=REGION)


def _customer_from_jwt(context) -> str:
    """The Runtime's JWT authorizer has ALREADY verified the Cognito token's signature, issuer and client
    before this code runs. We only read the username claim from it."""
    headers = {k.lower(): v for k, v in (getattr(context, "request_headers", None) or {}).items()}
    auth = headers.get("authorization", "")
    if not auth.lower().startswith("bearer "):
        return ""
    try:
        part = auth.split()[1].split(".")[1]
        claims = json.loads(base64.urlsafe_b64decode(part + "=" * (-len(part) % 4)))
        return claims.get("username") or claims.get("cognito:username") or ""
    except (IndexError, ValueError):
        log.warning("could not read claims from the bearer token")
        return ""


def _call_specialist(role: str, prompt: str, ledger: Ledger, extra: dict | None = None) -> dict:
    arn = json.loads(env("MAS_SPECIALIST_ARNS"))[role]
    payload = {"prompt": prompt, "customer_id": ledger.customer_id, "session_id": ledger.session_id, **(extra or {})}
    resp = _ac.invoke_agent_runtime(
        agentRuntimeArn=arn,
        runtimeSessionId=f"{ledger.session_id}-{role}"[:100],
        payload=json.dumps(payload).encode(),
        qualifier="DEFAULT",
    )
    body = json.loads(resp["response"].read())
    if body.get("error_type"):
        log.error("specialist %s failed: %s", role, body["error_type"])
    ledger.merge_child(body, role)
    return body


def _grounding(question: str, answer: str, ledger: Ledger, cfg: dict) -> str:
    """Contextual grounding check of the final answer against the evidence the specialists returned."""
    gid = env("MAS_GUARDRAIL_ID")
    gver = cfg.get("guardrail_version") or env("MAS_GUARDRAIL_VERSION")
    if not ledger.grounding_sources:
        return answer
    source = "\n\n".join(ledger.grounding_sources)[:30000]
    try:
        r = _bedrock.apply_guardrail(
            guardrailIdentifier=gid, guardrailVersion=gver, source="OUTPUT",
            content=[
                {"text": {"text": source, "qualifiers": ["grounding_source"]}},
                {"text": {"text": question, "qualifiers": ["query"]}},
                {"text": {"text": answer, "qualifiers": ["guard_content"]}},
            ],
        )
    except Exception:
        log.exception("grounding check failed; answer returned unchecked")
        ledger.guardrail.append({"agent": "supervisor", "check": "grounding", "action": "check_failed"})
        return answer
    scores = [f for a in r.get("assessments", []) for f in a.get("contextualGroundingPolicy", {}).get("filters", [])]
    flagged = r.get("action") == "GUARDRAIL_INTERVENED"
    rec = {"agent": "supervisor", "check": "grounding", "scores": {f["type"]: f.get("score") for f in scores}, "flagged": flagged}
    if flagged:
        ledger.guardrail.append(rec)
        if cfg.get("grounding_mode") == "block":
            return "I could not verify that answer against our records and policy, so a human agent will follow up."
    log.info("grounding %s", json.dumps(rec))
    return answer


def handle(payload: dict, context, ledger: Ledger, cfg: dict) -> dict:
    ledger.customer_id = _customer_from_jwt(context)
    if not ledger.customer_id:
        return {"answer": "Please sign in again.", "tool_calls": [], "guardrail": []}
    question = str(payload.get("prompt", ""))[:4000]

    @tool
    def ask_knowledge_agent(question: str) -> str:
        """Ask the policy specialist. Returns an answer with clause ids like (R1), or NO_POLICY_FOUND.

        Args:
            question: The policy question in plain words.
        """
        return _call_specialist("knowledge", question, ledger).get("answer", "")

    @tool
    def ask_operations_agent(task: str, policy_clause: str = "") -> str:
        """Ask the operations specialist to look up orders or issue a refund for the signed-in customer.

        Args:
            task: What to do, including the order id.
            policy_clause: The clause id and text that justifies a refund, from the knowledge agent.
        """
        return _call_specialist("operations", task, ledger, {"policy_clause": policy_clause}).get("answer", "")

    @tool
    def ask_analyst_agent(question: str) -> str:
        """Ask the analyst for calculations over the signed-in customer's order history.

        Args:
            question: The numeric question.
        """
        return _call_specialist("analyst", question, ledger).get("answer", "")

    tools = [ask_knowledge_agent, ask_operations_agent, ask_analyst_agent]
    agent = build("supervisor", cfg, ledger, tools, session_manager=_memory(ledger), store_name="Demo Electronics")
    answer = text_of(agent(question))
    if not ledger.guardrail:
        answer = _grounding(question, answer, ledger, cfg)
    return {"answer": answer}


def _memory(ledger: Ledger):
    """AgentCore Memory: short-term turns for this session, long-term facts per customer (namespaced)."""
    try:
        from bedrock_agentcore.memory.integrations.strands.config import AgentCoreMemoryConfig, RetrievalConfig
        from bedrock_agentcore.memory.integrations.strands.session_manager import AgentCoreMemorySessionManager
    except ImportError:
        log.exception("memory integration not installed")
        return None
    cfg = AgentCoreMemoryConfig(
        memory_id=env("MAS_MEMORY_ID"),
        session_id=ledger.session_id,
        actor_id=ledger.customer_id,
        retrieval_config={
            "/customers/{actorId}/facts": RetrievalConfig(top_k=5, relevance_score=0.5),
            "/customers/{actorId}/preferences": RetrievalConfig(top_k=3, relevance_score=0.5),
        },
    )
    return AgentCoreMemorySessionManager(cfg, region_name=REGION)

