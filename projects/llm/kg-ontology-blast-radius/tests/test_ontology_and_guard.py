"""The ontology, the resolver's normaliser, the validator's rules and the
Cypher guard, each on its own."""
from typing import get_args

from src import extract
from src.ask import guard
from src.catalogue import load_catalogue
from src.ontology import CLASSES, CONCRETE_CLASSES, RELATIONS, SOURCE_OF_RECORD, is_a, schema_text
from src.resolve import normalise
from src.validate import check


def test_hierarchy():
    assert is_a("Service", "Component") and is_a("Database", "Component")
    assert not is_a("Team", "Component")
    assert is_a("Team", "Team")


def test_every_relation_uses_known_classes():
    for rel, (dom, rng, _) in RELATIONS.items():
        assert dom in CLASSES and rng in CLASSES, rel
        assert rel in SOURCE_OF_RECORD and rel in schema_text()


def test_extraction_schema_offers_exactly_the_ontology():
    fields = extract.Triple.model_fields
    assert set(get_args(fields["relation"].annotation)) == set(RELATIONS)
    assert set(get_args(fields["subject_type"].annotation)) == set(CONCRETE_CLASSES)
    assert "Component" not in get_args(fields["object_type"].annotation)


def test_normalise():
    assert normalise("Orders DB") == "orders-db"
    assert normalise("  checkout_service ") == "checkout-service"
    assert normalise("Payments-service") == "payments-service"
    assert normalise("The storefront") == "storefront"
    assert normalise("Theatre-db") == "theatre-db"      # only a whole leading word


def _fact(st, rel, ot, sid="x", oid="y"):
    return {"subject": "s", "object": "o", "subject_type": st, "relation": rel,
            "object_type": ot, "subject_id": sid, "object_id": oid}


def test_domain_and_range():
    cat = load_catalogue()
    assert check(_fact("Service", "DEPENDS_ON", "Database"), cat)[0] == "accepted"
    assert check(_fact("Service", "DEPENDS_ON", "Service"), cat)[0] == "accepted"   # via Component
    assert check(_fact("Database", "DEPENDS_ON", "Service"), cat)[0] == "rejected"
    assert check(_fact("Service", "DEPENDS_ON", "Team"), cat)[0] == "rejected"
    assert check(_fact("Service", "USES", "Database"), cat)[0] == "rejected"


def test_text_never_overwrites_the_source_of_record():
    cat = load_catalogue()
    status, reason = check(_fact("Service", "OWNED_BY", "Team", "search-service", "web"), cat)
    assert status == "review" and "search" in reason
    assert check(_fact("Service", "OWNED_BY", "Team", "search-service", "search"), cat)[0] == "known"


# --- Cypher guard -----------------------------------------------------------
GOOD = ("MATCH (s:Service)-[:DEPENDS_ON*1..3]->(c:Component {id: 'orders-db'}) "
        "RETURN s.name AS service")


def test_guard_accepts_a_read_query_and_adds_a_limit():
    q, checks = guard(GOOD)
    assert q is not None and q.endswith("LIMIT 50")
    assert all(c["ok"] for c in checks)


def test_guard_blocks_writes():
    for bad in ["MATCH (n) DETACH DELETE n",
                "MATCH (s:Service) SET s.name = 'x' RETURN s",
                "CALL db.labels()",
                "LOAD CSV FROM 'file:///x.csv' AS row RETURN row",
                "merge (t:Team {id: 'x'}) return t"]:
        q, checks = guard(bad)
        assert q is None, bad
        assert not checks[0]["ok"]


def test_guard_does_not_trip_on_words_inside_names():
    q, _ = guard("MATCH (s:Service {id: 'reset-service'}) RETURN s.name")
    assert q is not None


def test_guard_blocks_labels_and_types_outside_the_ontology():
    q, checks = guard("MATCH (m:Microservice)-[:USES]->(d:Database) RETURN m.name")
    assert q is None
    detail = " ".join(c["detail"] for c in checks if not c["ok"])
    assert "Microservice" in detail and "USES" in detail


def test_guard_uses_the_database_answer_when_given():
    q, checks = guard(GOOD, explain=lambda _: "rw")
    assert q is None and checks[-1]["name"] == "Database says read only"
    q, _ = guard(GOOD, explain=lambda _: "r")
    assert q is not None


def test_guard_strips_fences_and_semicolons():
    q, _ = guard("```cypher\nMATCH (t:Team) RETURN t.name LIMIT 5;\n```")
    assert q == "MATCH (t:Team) RETURN t.name LIMIT 5"
