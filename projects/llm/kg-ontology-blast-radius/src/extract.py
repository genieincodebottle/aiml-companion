"""Extract facts from documents with an LLM, limited to the ontology.

The response schema lists the allowed class and relation names, so the model
cannot answer with 'USES' or 'Microservice'. The schema cannot check
combinations (a Database that DEPENDS_ON a Service has valid names in a wrong
order), which is why validate.py runs after this.

Two modes:
  live     calls Gemini, needs GOOGLE_API_KEY or GEMINI_API_KEY
  offline  reads data/sample_extractions.json, so the project runs with no key
"""
import json
import os
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from .catalogue import DATA
from .ontology import CONCRETE_CLASSES, RELATIONS, schema_text

DOCS = DATA / "docs"
SAMPLE = DATA / "sample_extractions.json"

ClassName = Literal[tuple(CONCRETE_CLASSES)]
RelationName = Literal[tuple(RELATIONS)]


class Triple(BaseModel):
    subject: str = Field(description="the name exactly as the text writes it")
    subject_type: ClassName
    relation: RelationName
    object: str = Field(description="the name exactly as the text writes it")
    object_type: ClassName
    evidence: str = Field(description="the sentence the fact comes from, copied word for word")


class Extraction(BaseModel):
    triples: list[Triple]


PROMPT = """Extract facts from the document below as triples.

Use ONLY these node labels and relationships:
{schema}

Rules:
- Copy each name exactly as the document writes it. Do not shorten, expand or fix names.
- When the text refers back to something it named earlier ("the service", "the same
  database"), use that earlier name instead.
- Only extract a fact the document states. Do not guess.
- If a fact does not fit any relationship above, leave it out.
- evidence is the sentence the fact comes from, copied word for word.

Document ({doc_id}):
{text}
"""


def list_documents() -> dict:
    return {p.name: p.read_text(encoding="utf-8") for p in sorted(DOCS.glob("*.md"))}


def extract_offline() -> dict:
    """doc_id -> list of triple dicts, from the hand-written sample file."""
    raw = json.loads(SAMPLE.read_text(encoding="utf-8"))
    return {doc: [Triple(**t).model_dump() for t in triples]
            for doc, triples in raw["documents"].items()}


def extract_live(docs: dict | None = None) -> dict:
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=api_key())
    model = os.environ.get("LLM_MODEL", "gemini-3.5-flash")
    config = types.GenerateContentConfig(
        temperature=0.0,
        max_output_tokens=8192,
        response_mime_type="application/json",
        response_schema=Extraction,
        # Extraction is copying against a closed list. Thinking tokens come out
        # of the same output budget and can truncate the JSON, so turn it off.
        thinking_config=types.ThinkingConfig(
            thinking_budget=int(os.environ.get("EXTRACT_THINKING_BUDGET", "0"))),
    )
    out = {}
    for doc_id, text in (docs or list_documents()).items():
        resp = client.models.generate_content(
            model=model,
            contents=PROMPT.format(schema=schema_text(), doc_id=doc_id, text=text),
            config=config,
        )
        reason = str(resp.candidates[0].finish_reason) if resp.candidates else ""
        if "MAX_TOKENS" in reason:
            # Truncated JSON fails to parse and looks like a formatting bug.
            # It is a budget problem, and the facts after the cut are lost.
            raise RuntimeError(f"{doc_id}: output hit the token limit, split the document")
        out[doc_id] = [t.model_dump() for t in Extraction.model_validate_json(resp.text).triples]
    return out


def api_key() -> str:
    """The Gemini SDK accepts either name, so this project does too."""
    return os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY") or ""


def live_available() -> bool:
    return bool(api_key())
