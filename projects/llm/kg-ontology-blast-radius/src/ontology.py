"""The ontology: which kinds of things exist, and how they may connect.

Everything else in this project reads from here. The extractor only offers the
model these types, the validator rejects anything that breaks these rules, and
the question-answering step shows the model this schema and nothing else.

Change the ontology here first. Then re-run the tests, which check that every
other module still agrees with it.
"""

# Each class maps to its parent class, or None for a top-level class.
# Service and Database are both kinds of Component, so a rule that accepts a
# Component accepts either of them.
CLASSES = {
    "Component": None,
    "Service": "Component",
    "Database": "Component",
    "Team": None,
    "Person": None,
    "Incident": None,
}

# Classes that real nodes can have. Component is only a parent, so nothing is
# stored as a plain Component and the extractor never offers it.
CONCRETE_CLASSES = ["Service", "Database", "Team", "Person", "Incident"]

# relation name -> (domain, range, max per subject or None for no limit)
# domain is the class the relation starts from, range the class it points to.
RELATIONS = {
    "DEPENDS_ON": ("Service", "Component", None),
    "OWNED_BY": ("Service", "Team", 1),
    "MEMBER_OF": ("Person", "Team", None),
    "ON_CALL_FOR": ("Person", "Team", None),
    "AFFECTED": ("Incident", "Component", None),
}

# One line per relation, given to the model so it knows what each one means.
DEFINITIONS = {
    "DEPENDS_ON": "the service stops working properly when the target is down",
    "OWNED_BY": "the team responsible for the service; every service has exactly one",
    "MEMBER_OF": "the person works in the team",
    "ON_CALL_FOR": "the person answers pages for the team between the dates 'from' and 'to'",
    "AFFECTED": "the incident made the component fail or slow down",
}


def is_a(cls: str, parent: str) -> bool:
    """True when cls is parent or a subclass of it."""
    while cls is not None:
        if cls == parent:
            return True
        cls = CLASSES.get(cls)
    return False


def schema_text() -> str:
    """The ontology as plain text, for prompts."""
    lines = ["Node labels: " + ", ".join(CONCRETE_CLASSES)]
    lines.append("Service and Database are both kinds of Component.")
    lines.append("Relationships (direction is always left to right):")
    for rel, (dom, rng, _) in RELATIONS.items():
        lines.append(f"  (:{dom})-[:{rel}]->(:{rng})  {DEFINITIONS[rel]}")
    lines.append("Every Service and Database node also has the label Component.")
    lines.append("Every node has 'id' and 'name' properties. "
                 "ON_CALL_FOR has 'valid_from' and 'valid_to' dates (valid_to is exclusive).")
    return "\n".join(lines)


# Which source is the record for each relation. Text may ADD the relations
# listed under "text". The others come from a structured system, and a claim
# found in text is only compared with that system, never loaded over it.
SOURCE_OF_RECORD = {
    "DEPENDS_ON": "text",
    "AFFECTED": "text",
    "OWNED_BY": "service catalogue",
    "MEMBER_OF": "people directory",
    "ON_CALL_FOR": "on-call schedule",
}

# Classes whose nodes text may create. Everything else must already exist in a
# structured source, so a typo in a wiki page cannot invent a new service.
TEXT_MAY_CREATE = {"Incident"}
