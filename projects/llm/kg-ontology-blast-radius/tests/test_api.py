"""The HTTP API, with the in-memory graph and the sample extraction."""
import pytest
from fastapi.testclient import TestClient

from src import resolve as resolve_mod


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.delenv("NEO4J_URI", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    alias_copy = tmp_path / "aliases.csv"
    alias_copy.write_text(resolve_mod.ALIAS_FILE.read_text(encoding="utf-8"), encoding="utf-8")
    monkeypatch.setattr(resolve_mod.load_aliases, "__defaults__", (alias_copy,))
    monkeypatch.setattr(resolve_mod.add_alias, "__defaults__", (alias_copy,))
    from src import api
    api.pipe.reset()
    return TestClient(api.app)


def test_stages_in_order(client):
    assert client.post("/api/stage/resolve").status_code == 409    # nothing extracted yet
    for stage in ("catalogue", "extract", "resolve", "validate", "load"):
        r = client.post(f"/api/stage/{stage}", json={"live": False} if stage == "extract" else None)
        assert r.status_code == 200, (stage, r.text)
    s = client.get("/api/status").json()
    assert s["done"] == ["catalogue", "extract", "resolve", "validate", "load"]
    assert s["counts"]["accepted"] == 6 and s["store"] == "memory" and not s["live_llm"]


def test_impact_and_review_loop(client):
    for stage in ("catalogue", "extract", "resolve", "validate", "load"):
        client.post(f"/api/stage/{stage}", json={"live": False} if stage == "extract" else None)
    rows = client.get("/api/impact", params={"id": "orders-db"}).json()["rows"]
    assert [r["service"] for r in rows] == ["checkout-service", "payments-service", "web-frontend"]

    r = client.post("/api/review/alias", json={"alias": "Checkout", "type": "Service", "id": "checkout-service"})
    assert r.json()["result"]["accepted"] == 7
    assert client.post("/api/review/alias", json={"alias": "x", "type": "Service", "id": "nope"}).status_code == 400

    key = next(f["key"] for f in client.get("/api/facts").json()["facts"] if f["subject"] == "legacy-billing")
    assert client.post("/api/review/dismiss", json={"key": key}).json()["result"]["dismissed"] == 1
    accepted_key = next(f["key"] for f in client.get("/api/facts").json()["facts"] if f["status"] == "accepted")
    assert client.post("/api/review/dismiss", json={"key": accepted_key}).status_code == 400


def test_ask_explains_what_it_needs(client):
    r = client.post("/api/ask", json={"question": "who is on call?"})
    assert r.status_code == 400 and "Neo4j" in r.json()["detail"]


def test_ontology_and_documents(client):
    o = client.get("/api/ontology").json()
    assert {c["name"] for c in o["classes"]} >= {"Component", "Service", "Database"}
    assert len(client.get("/api/documents").json()["documents"]) == 4


def test_guard_endpoint_works_without_neo4j(client):
    r = client.post("/api/guard", json={"cypher": "MATCH (n) DETACH DELETE n"}).json()
    assert r["cypher_final"] is None and not r["checks"][0]["ok"]
    r = client.post("/api/guard", json={"cypher": "MATCH (t:Team) RETURN t.name"}).json()
    assert r["cypher_final"].endswith("LIMIT 50")
