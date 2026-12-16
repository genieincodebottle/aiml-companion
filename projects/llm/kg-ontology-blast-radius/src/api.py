"""HTTP API for the UI. All logic lives in the other modules; this file only
translates between HTTP and them."""
import os
from datetime import date
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import ask as ask_mod
from . import extract as ex
from .ontology import CLASSES, CONCRETE_CLASSES, DEFINITIONS, RELATIONS, SOURCE_OF_RECORD, schema_text
from .pipeline import STAGES, Pipeline
from .store import IMPACT_CYPHER, open_store

# The sample on-call schedule covers 1 to 15 December 2026, so the demo opens on
# a date inside it. Change it in .env when you load your own schedule.
DEMO_DATE = os.environ.get("DEMO_DATE", "2026-12-10")
APP_DIR = Path(__file__).resolve().parent.parent / "app"

app = FastAPI(title="Knowledge graph with an ontology")
pipe = Pipeline(open_store())


def status():
    return {
        "store": pipe.store.kind,
        "live_llm": ex.live_available(),
        "model": os.environ.get("LLM_MODEL", "gemini-3.5-flash"),
        "stages": STAGES,
        "done": pipe.done,
        "mode": pipe.mode,
        "run_id": pipe.run_id,
        "counts": pipe.counts(),
        "demo_date": DEMO_DATE,
    }


def _call(fn, *args):
    try:
        return {"result": fn(*args), "status": status()}
    except RuntimeError as exc:
        raise HTTPException(409, str(exc)) from exc
    except (ValueError, KeyError) as exc:
        raise HTTPException(400, str(exc)) from exc


@app.get("/api/status")
def get_status():
    return status()


@app.get("/api/ontology")
def get_ontology():
    return {
        "classes": [{"name": c, "parent": p, "concrete": c in CONCRETE_CLASSES}
                    for c, p in CLASSES.items()],
        "relations": [{"name": r, "domain": d, "range": rg, "max_per_subject": m,
                       "definition": DEFINITIONS[r], "source_of_record": SOURCE_OF_RECORD[r]}
                      for r, (d, rg, m) in RELATIONS.items()],
        "schema_text": schema_text(),
    }


@app.get("/api/documents")
def get_documents():
    return {"documents": [{"id": k, "text": v} for k, v in ex.list_documents().items()]}


@app.post("/api/reset")
def reset():
    return _call(pipe.reset)


class ExtractBody(BaseModel):
    live: bool = False


@app.post("/api/stage/catalogue")
def stage_catalogue():
    return _call(pipe.load_catalogue)


@app.post("/api/stage/extract")
def stage_extract(body: ExtractBody):
    if body.live and not ex.live_available():
        raise HTTPException(400, "Live extraction needs GOOGLE_API_KEY or GEMINI_API_KEY in .env")
    return _call(pipe.extract, body.live)


@app.post("/api/stage/resolve")
def stage_resolve():
    return _call(pipe.resolve)


@app.post("/api/stage/validate")
def stage_validate():
    return _call(pipe.validate)


@app.post("/api/stage/load")
def stage_load():
    return _call(pipe.load)


@app.get("/api/facts")
def get_facts():
    return {"facts": pipe.facts}


@app.get("/api/graph")
def get_graph():
    return pipe.store.snapshot()


@app.get("/api/impact")
def get_impact(id: str, at: str | None = None):
    try:
        day = date.fromisoformat(at or DEMO_DATE)
    except ValueError as exc:
        raise HTTPException(400, "at must be a date like 2026-12-10") from exc
    return {"component": id, "at": day.isoformat(), "rows": pipe.store.impact(id, day),
            "cypher": IMPACT_CYPHER.strip()}


class AliasBody(BaseModel):
    alias: str
    type: str
    id: str


class DismissBody(BaseModel):
    key: str


@app.post("/api/review/alias")
def review_alias(body: AliasBody):
    return _call(pipe.approve_alias, body.alias, body.type, body.id)


@app.post("/api/review/dismiss")
def review_dismiss(body: DismissBody):
    fact = next((f for f in pipe.facts if f["key"] == body.key), None)
    if fact is None or fact.get("status") != "review":
        raise HTTPException(400, "only a fact waiting for review can be dismissed")
    return _call(pipe.dismiss, body.key)


@app.post("/api/undo-run")
def undo_run():
    return _call(pipe.undo_run)


class AskBody(BaseModel):
    question: str
    cypher: str | None = None   # send a query to run it through the guard without the LLM


@app.post("/api/ask")
def ask(body: AskBody):
    if pipe.store.kind != "neo4j":
        raise HTTPException(400, "Asking in plain English runs Cypher, so it needs Neo4j. "
                                 "Start it with docker compose up -d and set NEO4J_URI in .env.")
    if body.cypher is None and not ex.live_available():
        raise HTTPException(400, "Writing Cypher from a question needs GOOGLE_API_KEY or GEMINI_API_KEY in .env")
    raw = body.cypher if body.cypher is not None else ask_mod.write_cypher(body.question, DEMO_DATE)
    final, checks = ask_mod.guard(raw, explain=ask_mod.explain_with(pipe.store))
    out = {"question": body.question, "cypher_raw": raw, "cypher_final": final,
           "checks": checks, "rows": [], "error": None}
    if final is None:
        out["error"] = "The query was blocked. See the failed check."
        return out
    try:
        out["rows"] = ask_mod.run_read_only(pipe.store, final)
    except Exception as exc:  # noqa: BLE001, report it to the UI, do not 500
        out["error"] = f"The database refused the query: {str(exc)[:300]}"
    return out


class GuardBody(BaseModel):
    cypher: str


@app.post("/api/guard")
def guard_only(body: GuardBody):
    """Run a query through the guard without running it. Works without Neo4j;
    the EXPLAIN check is added only when Neo4j is connected."""
    explain = ask_mod.explain_with(pipe.store) if pipe.store.kind == "neo4j" else None
    final, checks = ask_mod.guard(body.cypher, explain=explain)
    return {"cypher_final": final, "checks": checks}


@app.get("/")
def index():
    return FileResponse(APP_DIR / "index.html")


app.mount("/static", StaticFiles(directory=APP_DIR), name="static")
