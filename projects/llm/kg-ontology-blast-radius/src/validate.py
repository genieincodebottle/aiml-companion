"""Check every extracted fact against the ontology before it reaches the graph.

Each fact ends in one of four states:
  accepted  -> loaded into the graph
  known     -> a structured source already says this, nothing to load
  review    -> could be right, but a person has to decide
  rejected  -> breaks the ontology, never loaded
"""
from .catalogue import Catalogue
from .ontology import CLASSES, RELATIONS, SOURCE_OF_RECORD, is_a


def check(fact: dict, cat: Catalogue) -> tuple:
    """fact has subject_type, relation, object_type, subject_id, object_id.
    Returns (status, reason)."""
    rel = fact["relation"]
    st, ot = fact["subject_type"], fact["object_type"]

    # 1. The words must exist in the ontology.
    if rel not in RELATIONS:
        return "rejected", f"unknown relation {rel}"
    for t in (st, ot):
        if t not in CLASSES:
            return "rejected", f"unknown class {t}"

    # 2. Domain and range: what the relation may start from and point to.
    domain, range_, max_per_subject = RELATIONS[rel]
    if not is_a(st, domain):
        return "rejected", f"{rel} must start at a {domain}, not a {st}"
    if not is_a(ot, range_):
        return "rejected", f"{rel} must point to a {range_}, not a {ot}"

    # 3. Both ends must be real nodes.
    missing = [name for name, i in ((fact["subject"], fact["subject_id"]),
                                    (fact["object"], fact["object_id"])) if i is None]
    if missing:
        return "review", "no matching node for " + " and ".join(f"'{m}'" for m in missing)

    # 4. Relations owned by a structured source: compare, never overwrite.
    record = SOURCE_OF_RECORD[rel]
    if record != "text":
        if cat.has_edge(fact["subject_id"], rel, fact["object_id"]):
            return "known", f"already in the {record}"
        if max_per_subject == 1 and rel == "OWNED_BY":
            current = cat.owner_of(fact["subject_id"])
            return "review", f"conflicts with the {record}, which says {current}"
        return "review", f"only the {record} may set {rel}"

    return "accepted", "matches the ontology"
