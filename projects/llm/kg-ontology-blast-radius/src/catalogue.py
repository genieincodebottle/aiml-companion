"""Structured sources: the service catalogue, the people directory and the
on-call schedule. These are the source of record, so they load first and text
extraction links to the nodes they create.
"""
import csv
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data"


def _rows(path: Path) -> list[dict]:
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


@dataclass
class Catalogue:
    # type -> {id: name}
    nodes: dict = field(default_factory=dict)
    # facts from structured sources, as (subject_id, relation, object_id, props)
    edges: list = field(default_factory=list)

    def has(self, node_type: str, node_id: str) -> bool:
        return node_id in self.nodes.get(node_type, {})

    def owner_of(self, service_id: str):
        for s, rel, o, _ in self.edges:
            if rel == "OWNED_BY" and s == service_id:
                return o
        return None

    def has_edge(self, subject: str, relation: str, obj: str) -> bool:
        return any(s == subject and r == relation and o == obj for s, r, o, _ in self.edges)


def load_catalogue(folder: Path = DATA / "catalogue") -> Catalogue:
    cat = Catalogue()
    services = _rows(folder / "services.csv")
    cat.nodes["Service"] = {r["id"]: r["name"] for r in services}
    cat.nodes["Database"] = {r["id"]: r["name"] for r in _rows(folder / "databases.csv")}
    cat.nodes["Team"] = {r["id"]: r["name"] for r in _rows(folder / "teams.csv")}
    people = _rows(folder / "people.csv")
    cat.nodes["Person"] = {r["id"]: r["name"] for r in people}
    cat.nodes["Incident"] = {}

    for r in services:
        cat.edges.append((r["id"], "OWNED_BY", r["owner"], {"source": "service catalogue"}))
    for r in people:
        cat.edges.append((r["id"], "MEMBER_OF", r["team"], {"source": "people directory"}))
    for r in _rows(folder / "oncall.csv"):
        cat.edges.append((r["person"], "ON_CALL_FOR", r["team"], {
            "source": "on-call schedule",
            "valid_from": date.fromisoformat(r["valid_from"]),
            "valid_to": date.fromisoformat(r["valid_to"]),
        }))

    # A broken catalogue must fail loudly here, not produce a quietly wrong graph.
    for s, rel, o, _ in cat.edges:
        if rel == "OWNED_BY":
            assert cat.has("Service", s) and cat.has("Team", o), f"bad owner row {s} -> {o}"
        else:
            assert cat.has("Person", s) and cat.has("Team", o), f"bad {rel} row {s} -> {o}"
    return cat
