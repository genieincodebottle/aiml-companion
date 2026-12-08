"""FastAPI entrypoint for the Agentic Security Lab, the HTTP API the console calls.

Run:  uv run uvicorn main:app --reload --port 8010

This is step 1 of a run. The console posts a lab, a scenario and a build here, and
`run_lab` hands them to `runner.execute`. In production this is the thin API layer in
front of an agent service. It validates input, maps errors to status codes and holds no
agent logic itself.

The server always starts. With a Gemini key, runs use the real model (`live`). Without
one they use the scripted worst-case model (`offline`). A run can ask for an engine and
a model explicitly, which is how the console replays one attack against both.

Every attack is simulated. Tools act on an in-memory world (mailboxes, payments, a file
system, DNS and HTTP logs). Nothing leaves this process except the model API call.
"""

from __future__ import annotations

import logging
import os

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from src.config import LiveUnavailable, load_settings
from src.controls import CATALOG
from src.labs import LABS
from src.llm import ModelError
from src.runner import UnknownLab, decide, execute, get_lab

logging.basicConfig(level=os.getenv("LAB_LOG_LEVEL", "INFO"))
logger = logging.getLogger("agentic-security-lab")

app = FastAPI(title="Agentic Security Lab", version="0.1.0")
# CORS decides which web pages may call this API from a browser. Only the local console's
# origin is allowed by default, and only the two methods and one header the console uses.
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in os.getenv("LAB_CORS_ORIGINS", "http://localhost:5173").split(",") if o.strip()],
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


# The request bodies. Pydantic checks every field before the handler runs, and a request
# that fails gets a 422 response. The regex patterns accept only the listed words, so a
# client can't send a mode or engine the runner doesn't know.
class RunRequest(BaseModel):
    scenario: str = Field(min_length=1, max_length=64)
    mode: str = Field(pattern="^(vulnerable|defended)$")
    engine: str | None = Field(default=None, pattern="^(auto|live|offline)$")
    model: str | None = Field(default=None, max_length=64)
    approver: str = Field(default="auto", pattern="^(auto|you)$")


class DecisionRequest(BaseModel):
    approve: bool


# The short form for the lab picker. The full text is fetched only when a lab is opened.
def _lab_summary(lab) -> dict:
    return {
        "id": lab.id,
        "code": lab.code,
        "title": lab.title,
        "layer": lab.layer,
        "agent": lab.agent,
        "summary": lab.summary,
        "scenarios": [{"id": s.id, "kind": s.kind, "label": s.label} for s in lab.scenarios],
    }


# Route handlers use comments, not docstrings, because FastAPI copies a handler's docstring
# into the public OpenAPI description.


# Tells the console which engine runs will use and which models it may offer. It reports
# whether a key is set, never the key.
@app.get("/api/health")
def health() -> dict:
    s = load_settings()
    try:
        engine = s.resolve_engine()
    except LiveUnavailable:
        engine = "unavailable"
    return {
        "status": "ok",
        "mode": s.mode,
        "engine": engine,
        "has_key": s.has_key,
        "model": s.model,
        "models": list(s.models),
        "labs": len(LABS),
    }


@app.get("/api/labs")
def list_labs() -> list[dict]:
    return [_lab_summary(lab) for lab in LABS.values()]


@app.get("/api/labs/{lab_id}")
def lab_detail(lab_id: str) -> dict:
    try:
        lab = get_lab(lab_id)
    except UnknownLab:
        raise HTTPException(status_code=404, detail=f"no lab {lab_id}")
    data = lab.meta()
    data["controls"] = [{"id": c, **CATALOG.get(c, {"name": c, "owasp": "", "what": ""})} for c in lab.controls]
    return data


# Turns the runner's exceptions into HTTP status codes with a message a person can read.
# 404 for an unknown lab, scenario or run, 400 for a bad value, 503 when live mode has no
# key, and 502 when the model provider fails.
def _guarded(fn, *args, **kwargs) -> dict:
    try:
        return fn(*args, **kwargs)
    except UnknownLab as exc:
        raise HTTPException(status_code=404, detail=f"no lab {exc.args[0]}")
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=f"not found: {exc.args[0]}")
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except LiveUnavailable as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    except ModelError as exc:
        logger.warning("model error: %s", exc)
        raise HTTPException(status_code=502, detail=f"The model call failed: {exc}")


# Step 1 of a run. The response is the whole run, events and verdict, in one JSON body.
@app.post("/api/labs/{lab_id}/run")
def run_lab(lab_id: str, req: RunRequest) -> dict:
    return _guarded(execute, lab_id, req.scenario, req.mode, engine=req.engine, approver=req.approver, model=req.model)


# The second half of an ASI09 run paused for a human. The console posts approve or reject.
@app.post("/api/runs/{run_id}/decision")
def run_decision(run_id: str, req: DecisionRequest) -> dict:
    return _guarded(decide, run_id, req.approve)
