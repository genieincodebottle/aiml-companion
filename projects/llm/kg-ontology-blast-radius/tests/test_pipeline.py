"""The whole pipeline on the sample data, with the in-memory graph.
No Neo4j, no API key."""
from datetime import date

import pytest

from src import resolve as resolve_mod
from src.pipeline import Pipeline
from src.store import MemoryStore

AT = date(2026, 12, 10)


@pytest.fixture
def pipe(tmp_path, monkeypatch):
    # Work on a copy of the alias table, so approving an alias in a test
    # never edits data/aliases.csv.
    alias_copy = tmp_path / "aliases.csv"
    alias_copy.write_text(resolve_mod.ALIAS_FILE.read_text(encoding="utf-8"), encoding="utf-8")
    monkeypatch.setattr(resolve_mod, "ALIAS_FILE", alias_copy)
    monkeypatch.setattr(resolve_mod.load_aliases, "__defaults__", (alias_copy,))
    monkeypatch.setattr(resolve_mod.add_alias, "__defaults__", (alias_copy,))
    p = Pipeline(MemoryStore())
    p.run_all(live=False)
    return p


def by_status(p, status):
    return sorted((f["subject"], f["relation"], f["object"]) for f in p.facts if f["status"] == status)


def test_every_sample_fact_lands_where_expected(pipe):
    assert pipe.counts() == {"accepted": 6, "known": 4, "review": 3, "rejected": 1, "dismissed": 0}
    # direction reversed: a Database cannot DEPENDS_ON anything
    assert by_status(pipe, "rejected") == [("Orders DB", "DEPENDS_ON", "checkout service")]
    assert by_status(pipe, "review") == sorted([
        ("search service", "OWNED_BY", "Web team"),            # stale wiki owner
        ("INC-2041", "AFFECTED", "Checkout"),                  # 'checkout' is a team id, not a service
        ("legacy-billing", "DEPENDS_ON", "the same database"),  # not in the catalogue
    ])
    assert by_status(pipe, "accepted") == sorted([
        ("checkout service", "DEPENDS_ON", "Orders DB"),
        ("storefront", "DEPENDS_ON", "checkout-service"),
        ("storefront", "DEPENDS_ON", "search-service"),
        ("search service", "DEPENDS_ON", "catalogue database"),
        ("INC-2041", "AFFECTED", "ordersdb-prod"),
        ("Payments-service", "DEPENDS_ON", "orders database"),
    ])


def test_review_reasons(pipe):
    reasons = {(f["subject"], f["object"]): f["reason"] for f in pipe.facts if f["status"] == "review"}
    assert "which says search" in reasons[("search service", "Web team")]
    assert "'Checkout'" in reasons[("INC-2041", "Checkout")]
    assert "'legacy-billing'" in reasons[("legacy-billing", "the same database")]


def test_names_resolve_by_the_cheapest_route(pipe):
    f = {(x["subject"], x["object"]): x for x in pipe.facts}
    assert f[("checkout service", "Orders DB")]["subject_match"] == "exact id"
    assert f[("checkout service", "Orders DB")]["object_id"] == "orders-db"
    assert f[("storefront", "checkout-service")]["subject_match"] == "alias table"
    assert f[("storefront", "checkout-service")]["subject_id"] == "web-frontend"
    assert f[("INC-2041", "ordersdb-prod")]["subject_match"] == "new node"


def test_blast_radius_of_orders_db(pipe):
    rows = pipe.store.impact("orders-db", AT)
    assert [(r["service"], r["hops"], r["team"], r["on_call"]) for r in rows] == [
        ("checkout-service", 1, "checkout", ["Asha"]),
        ("payments-service", 1, "payments", ["Tom"]),
        ("web-frontend", 2, "web", ["Mei"]),
    ]
    assert rows[2]["path"] == ["orders-db", "checkout-service", "web-frontend"]


def test_on_call_uses_the_date(pipe):
    rows = {r["service"]: r for r in pipe.store.impact("orders-db", date(2026, 12, 3))}
    assert rows["payments-service"]["on_call"] == ["Ravi"]
    assert rows["checkout-service"]["on_call"] == []   # no schedule row covers that date


def test_search_service_is_not_affected(pipe):
    assert "search-service" not in {r["service"] for r in pipe.store.impact("orders-db", AT)}
    assert [r["service"] for r in pipe.store.impact("catalog-db", AT)] == ["search-service", "web-frontend"]


def test_approving_an_alias_fixes_the_fact_and_loads_it(pipe):
    pipe.approve_alias("Checkout", "Service", "checkout-service")
    fact = next(f for f in pipe.facts if f["object"] == "Checkout")
    assert fact["status"] == "accepted"
    edges = pipe.store.snapshot()["edges"]
    assert any(e["source"] == "inc-2041" and e["target"] == "checkout-service" for e in edges)


def test_dismiss_and_undo_run(pipe):
    key = next(f["key"] for f in pipe.facts if f["subject"] == "legacy-billing")
    pipe.dismiss(key)
    assert pipe.counts()["dismissed"] == 1
    removed = pipe.undo_run()
    assert removed == 6
    assert pipe.store.impact("orders-db", AT) == []          # dependencies came only from text
    assert "inc-2041" not in {n["id"] for n in pipe.store.snapshot()["nodes"]}


def test_every_extracted_edge_has_provenance(pipe):
    for e in pipe.store.snapshot()["edges"]:
        assert e["props"]["source"]
        if e["relation"] in ("DEPENDS_ON", "AFFECTED"):
            assert e["props"]["run"] == pipe.run_id
            assert e["props"]["evidence"]
