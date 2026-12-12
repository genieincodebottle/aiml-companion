"""Shared agent construction: model with guardrail + prompt caching, harness hooks, trace attributes."""
from __future__ import annotations

import hashlib
import os

from strands import Agent
from strands.models import BedrockModel, CacheConfig

from .config import REGION
from .hooks import Harness
from .ledger import Ledger
from .prompts import load


def model_for(role: str, cfg: dict) -> tuple[BedrockModel, str]:
    model_id = cfg["models"][role]
    kwargs = dict(
        model_id=model_id,
        region_name=REGION,
        # No temperature: the model's default is used, so a tier change in AppConfig never trips over a sampling limit.
        # Nova 2 Lite has reasoning off unless a request turns it on, and nothing here does.
        max_tokens=8192,
        guardrail_trace="enabled",
        # Strands places the cache points for the model family: on Nova 2 Lite, after the system prompt and after the
        # text of the last three user messages, never on the tool definitions (Nova rejects that). It adds nothing for a
        # model without prompt caching, so this stays on whichever model AppConfig names. A prefix under 1,000
        # tokens is simply not cached (the call still succeeds).
        cache_config=CacheConfig(strategy="auto"),
    )
    # Version comes from AppConfig so a guardrail change ships without a redeploy; env is the fallback.
    gid = os.environ.get("MAS_GUARDRAIL_ID")
    gver = cfg.get("guardrail_version") or os.environ.get("MAS_GUARDRAIL_VERSION")
    if gid and gver:
        kwargs.update(guardrail_id=gid, guardrail_version=gver)
    return BedrockModel(**kwargs), model_id


def build(role: str, cfg: dict, ledger: Ledger, tools: list, session_manager=None, **prompt_vars: str) -> Agent:
    model, model_id = model_for(role, cfg)
    system, prompt_label = load(role, cfg, **prompt_vars)
    customer_hash = hashlib.sha256(ledger.customer_id.encode()).hexdigest()[:12] if ledger.customer_id else "none"
    return Agent(
        name=role,
        model=model,
        system_prompt=system,
        tools=tools,
        hooks=[Harness(ledger, model_id, cfg["prices"])],
        callback_handler=None,  # no stdout streaming inside the runtime
        session_manager=session_manager,
        trace_attributes={
            "session.id": ledger.session_id,
            "mas.agent": role,
            "mas.model": model_id,
            "mas.prompt_version": prompt_label,
            "mas.customer_hash": customer_hash,  # never the raw id in traces
        },
    )


def text_of(result) -> str:
    return str(result).strip()
