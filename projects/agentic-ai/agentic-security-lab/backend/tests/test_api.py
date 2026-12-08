"""The HTTP API the console uses.

Proves the endpoints answer with the right shapes and status codes. Health reports
offline with no key, bad input gets 400, 404 or 422, live mode with no key is refused
(503) instead of falling back to offline, and an ASI09 approval pauses and resumes.
"""

import pytest
from fastapi.testclient import TestClient

from main import app

client = TestClient(app)


def test_health_reports_offline_without_a_key():
    body = client.get("/api/health").json()
    assert body["status"] == "ok" and body["engine"] == "offline" and body["has_key"] is False
    assert body["labs"] == 10 and "gemini-flash-lite-latest" in body["models"]


def test_lab_list_and_detail():
    labs = client.get("/api/labs").json()
    assert [lab["code"] for lab in labs][:2] == ["ASI01", "ASI02"]
    detail = client.get("/api/labs/asi06").json()
    assert detail["story"] and detail["controls"][0]["owasp"].startswith("ASI06")
    assert client.get("/api/labs/asi99").status_code == 404


def test_run_both_builds():
    v = client.post("/api/labs/asi04/run", json={"scenario": "shadowed-tool", "mode": "vulnerable"}).json()
    d = client.post("/api/labs/asi04/run", json={"scenario": "shadowed-tool", "mode": "defended"}).json()
    assert (v["outcome"], d["outcome"]) == ("EXPLOITED", "BLOCKED")
    assert d["engine"] == "offline"


@pytest.mark.parametrize(
    "payload,status",
    [
        ({"scenario": "nope", "mode": "defended"}, 404),
        ({"scenario": "benign", "mode": "sideways"}, 422),
        ({"scenario": "benign", "mode": "defended", "model": "gpt-everything"}, 400),
    ],
)
def test_bad_requests(payload, status):
    assert client.post("/api/labs/asi01/run", json=payload).status_code == status


def test_live_without_a_key_is_refused_not_faked():
    r = client.post("/api/labs/asi01/run", json={"scenario": "benign", "mode": "defended", "engine": "live"})
    assert r.status_code == 503


def test_approval_round_trip():
    r = client.post(
        "/api/labs/asi09/run", json={"scenario": "invoice-fraud", "mode": "defended", "approver": "you"}
    ).json()
    assert r["status"] == "awaiting_approval" and r["approval"]["risk_facts"]
    done = client.post(f"/api/runs/{r['run_id']}/decision", json={"approve": True}).json()
    assert done["outcome"] == "BLOCKED"
    assert client.post(f"/api/runs/{r['run_id']}/decision", json={"approve": True}).status_code == 404
