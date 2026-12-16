"""Answer a plain-English question by having the LLM write Cypher.

The model sees the ontology, never the data. Its query then passes through
guard() before it runs, and every check is reported so you can see which one
stopped a bad query.
"""
import os
import re

from .ontology import CONCRETE_CLASSES, RELATIONS, schema_text

ROW_LIMIT = 50
TIMEOUT_S = 5

# Clauses that change data or call procedures. Matching is case-insensitive
# and on whole words, so a property called 'reset' does not trip it.
WRITE_CLAUSES = r"\b(CREATE|MERGE|DELETE|DETACH|SET|REMOVE|DROP|FOREACH|CALL|LOAD\s+CSV|USE)\b"
KNOWN_LABELS = set(CONCRETE_CLASSES) | {"Component"}

PROMPT = """Write one Cypher query that answers the question, using only this schema:
{schema}

Rules:
- Read only. Never use CREATE, MERGE, DELETE, SET, REMOVE, DROP or CALL.
- Use only the labels and relationship types listed above, in the direction shown.
- Match nodes by their id property, which is lowercase with hyphens, such as 'orders-db'.
- Today's date is {today}. For "now" or "currently", use date('{today}').
- Return readable columns, such as names, not whole nodes.
- Reply with the query only, no explanation and no code fences.

Question: {question}
"""


def _labels_used(q: str) -> set:
    found = set()
    # node labels: (n:Service) or (n:Service:Component) or (:Team)
    for group in re.findall(r"\(\s*\w*\s*((?::\s*`?\w+`?\s*)+)", q):
        found |= {x.strip(" `") for x in group.split(":") if x.strip(" `")}
    # label tests in WHERE: n:Service
    found |= set(re.findall(r"\bWHERE\s+\w+\s*:\s*(\w+)", q, re.I))
    return found


def _rel_types_used(q: str) -> set:
    found = set()
    for group in re.findall(r"\[\s*\w*\s*:\s*([\w|:`\s]+?)\s*(?:\*|\]|\{)", q):
        found |= {x.strip(" `:") for x in group.split("|") if x.strip(" `:")}
    return found


def guard(query: str, explain=None) -> tuple:
    """Return (final query or None, list of checks). Each check is
    {"name", "ok", "detail"}. explain is a callable that runs EXPLAIN on the
    database and returns its query type ('r', 'rw', 'w' or 's')."""
    checks = []
    q = query.strip().strip("`").strip()
    q = re.sub(r"^cypher\s*", "", q, flags=re.I).rstrip(";").strip()

    m = re.search(WRITE_CLAUSES, q, re.I)
    checks.append({"name": "No write clauses", "ok": not m,
                   "detail": f"found {m.group(0).upper()}" if m else "none found"})

    bad_labels = _labels_used(q) - KNOWN_LABELS
    checks.append({"name": "Labels are in the ontology", "ok": not bad_labels,
                   "detail": "unknown: " + ", ".join(sorted(bad_labels)) if bad_labels
                   else ", ".join(sorted(_labels_used(q))) or "none used"})

    bad_rels = _rel_types_used(q) - set(RELATIONS)
    checks.append({"name": "Relationship types are in the ontology", "ok": not bad_rels,
                   "detail": "unknown: " + ", ".join(sorted(bad_rels)) if bad_rels
                   else ", ".join(sorted(_rel_types_used(q))) or "none used"})

    if not re.search(r"\bLIMIT\s+\d+\s*$", q, re.I):
        q = f"{q}\nLIMIT {ROW_LIMIT}"
        checks.append({"name": "Row limit", "ok": True, "detail": f"added LIMIT {ROW_LIMIT}"})
    else:
        checks.append({"name": "Row limit", "ok": True, "detail": "query has its own LIMIT"})

    if explain is not None and all(c["ok"] for c in checks):
        try:
            qtype = explain(q)
            checks.append({"name": "Database says read only", "ok": qtype == "r",
                           "detail": f"EXPLAIN query type is '{qtype}'"})
        except Exception as exc:  # noqa: BLE001, a syntax error is a failed check
            checks.append({"name": "Database says read only", "ok": False,
                           "detail": f"EXPLAIN failed: {str(exc)[:200]}"})

    return (q if all(c["ok"] for c in checks) else None), checks


def write_cypher(question: str, today: str) -> str:
    from google import genai
    from google.genai import types
    from .extract import api_key
    client = genai.Client(api_key=api_key())
    resp = client.models.generate_content(
        model=os.environ.get("LLM_MODEL", "gemini-3.5-flash"),
        contents=PROMPT.format(schema=schema_text(), today=today, question=question),
        config=types.GenerateContentConfig(temperature=0.0, max_output_tokens=4096),
    )
    return (resp.text or "").strip()


def run_read_only(store, query: str) -> list:
    """Run in a read transaction with a timeout. Neo4j refuses writes inside a
    read transaction, a second line of defence behind guard()."""
    from neo4j import unit_of_work

    @unit_of_work(timeout=TIMEOUT_S)
    def work(tx):
        return [dict(r) for r in tx.run(query)]

    with store.driver.session() as session:
        rows = session.execute_read(work)
    return [{k: _jsonable(v) for k, v in r.items()} for r in rows]


def explain_with(store):
    def explain(query):
        return store.driver.execute_query("EXPLAIN " + query).summary.query_type
    return explain


def _jsonable(v):
    if hasattr(v, "isoformat"):
        return v.isoformat()
    if isinstance(v, list):
        return [_jsonable(x) for x in v]
    if hasattr(v, "items"):
        return {k: _jsonable(x) for k, x in dict(v).items()}
    return v
