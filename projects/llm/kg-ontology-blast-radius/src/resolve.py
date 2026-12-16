"""Entity resolution: turn the name a document used into the id of a node.

Three steps, cheapest first:
  1. normalise the name and look for an id of the same type
  2. look the name up in the alias table
  3. otherwise leave it unresolved, for a person to review

The lookup is always done within one type. "Checkout" the team and
"checkout-service" the service are different nodes, and a match across types
would join facts to the wrong thing.
"""
import csv
import re
from pathlib import Path

from .catalogue import DATA, Catalogue
from .ontology import TEXT_MAY_CREATE

ALIAS_FILE = DATA / "aliases.csv"


def normalise(name: str) -> str:
    """'Orders DB' -> 'orders-db', 'The storefront' -> 'storefront'."""
    s = name.strip().lower()
    # Models often keep the article ("The storefront"). Without this, the name
    # misses the alias table and every fact about that service sits in review.
    s = re.sub(r"^(the|a|an)\s+", "", s)
    s = re.sub(r"[\s_]+", "-", s)
    s = re.sub(r"[^a-z0-9-]", "", s)
    return re.sub(r"-+", "-", s).strip("-")


def load_aliases(path: Path = ALIAS_FILE) -> dict:
    """(type, normalised alias) -> id"""
    if not path.exists():
        return {}
    with open(path, newline="", encoding="utf-8") as fh:
        return {(r["type"], normalise(r["alias"])): r["id"] for r in csv.DictReader(fh)}


def add_alias(alias: str, node_type: str, node_id: str, path: Path = ALIAS_FILE) -> None:
    """Called when a reviewer confirms that a name means an existing node."""
    new_file = not path.exists()
    with open(path, "a", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        if new_file:
            writer.writerow(["alias", "type", "id"])
        writer.writerow([alias.strip().lower(), node_type, node_id])


def resolve(name: str, node_type: str, cat: Catalogue, aliases: dict) -> tuple:
    """Return (id or None, how it was matched)."""
    key = normalise(name)
    if cat.has(node_type, key):
        return key, "exact id"
    if (node_type, key) in aliases:
        return aliases[(node_type, key)], "alias table"
    if node_type in TEXT_MAY_CREATE and key:
        return key, "new node"
    return None, "unresolved"
