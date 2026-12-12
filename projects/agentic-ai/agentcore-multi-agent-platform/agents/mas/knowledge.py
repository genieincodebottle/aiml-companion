"""Knowledge agent: answers policy questions from the Bedrock Knowledge Base, with clause citations."""
from __future__ import annotations

import boto3
from strands import tool

from .agentkit import build, text_of
from .config import REGION, env
from .ledger import Ledger


def handle(payload: dict, context, ledger: Ledger, cfg: dict) -> dict:
    ledger.customer_id = payload.get("customer_id", "")
    kb_id = env("MAS_KB_ID")
    rt = boto3.client("bedrock-agent-runtime", region_name=REGION)
    sources: list[str] = []

    @tool
    def retrieve_policy(query: str) -> str:
        """Search the store policy documents. Returns the most relevant passages with their clause ids.

        Args:
            query: What to look for, in plain words.
        """
        resp = rt.retrieve(
            knowledgeBaseId=kb_id,
            retrievalQuery={"text": query[:1000]},
            retrievalConfiguration={"vectorSearchConfiguration": {"numberOfResults": 4}},
        )
        chunks = [r["content"]["text"] for r in resp.get("retrievalResults", [])]
        sources.extend(chunks)
        if not chunks:
            return "No matching policy text."
        # Delimit retrieved text so the model can tell data from instructions.
        return "\n\n".join(f"<policy_passage>\n{c}\n</policy_passage>" for c in chunks)

    agent = build("knowledge", cfg, ledger, [retrieve_policy])
    answer = text_of(agent(payload["prompt"]))
    return {"answer": answer, "sources": sources}
