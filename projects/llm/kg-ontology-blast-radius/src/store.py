"""Where the graph lives. Two stores with the same methods:

  MemoryStore  plain Python, no setup, used by the tests and the no-Docker mode
  Neo4jStore   a real graph database, queried with Cypher

The Cypher in Neo4jStore is the version to learn from. MemoryStore does the
same work in Python so you can run everything before installing anything.
"""
import itertools
import os
from collections import deque
from datetime import date, datetime, timezone

from .ontology import CLASSES, CONCRETE_CLASSES, RELATIONS, TEXT_MAY_CREATE, is_a

MAX_HOPS = 4


def _labels(node_type: str) -> list:
    """Service -> ['Service', 'Component']: the node also carries its parent class."""
    out, t = [], node_type
    while t is not None:
        out.append(t)
        t = CLASSES[t]
    return out


def _on_call(edge_props: dict, at: date) -> bool:
    return edge_props["valid_from"] <= at < edge_props["valid_to"]


# --------------------------------------------------------------------------
class MemoryStore:
    kind = "memory"

    def __init__(self):
        self.reset()

    def reset(self):
        self.nodes = {}   # id -> {"id", "type", "labels", "name"}
        self.edges = {}   # edge id -> {"id", "source", "target", "relation", "props"}
        self._ids = itertools.count(1)

    def _add_node(self, node_id, node_type, name):
        self.nodes.setdefault(node_id, {"id": node_id, "type": node_type,
                                        "labels": _labels(node_type), "name": name})

    def _merge_edge(self, a, rel, b, props):
        for e in self.edges.values():
            if (e["source"], e["relation"], e["target"]) == (a, rel, b) and \
                    e["props"].get("source") == props.get("source") and \
                    e["props"].get("valid_from") == props.get("valid_from"):
                e["props"].update(props)
                return
        eid = f"e{next(self._ids)}"
        self.edges[eid] = {"id": eid, "source": a, "target": b, "relation": rel, "props": dict(props)}

    def load_catalogue(self, cat):
        for node_type, items in cat.nodes.items():
            for node_id, name in items.items():
                self._add_node(node_id, node_type, name)
        for a, rel, b, props in cat.edges:
            self._merge_edge(a, rel, b, props)

    def load_facts(self, facts, run_id):
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        for f in facts:
            for end in ("subject", "object"):
                t, i = f[f"{end}_type"], f[f"{end}_id"]
                if t in TEXT_MAY_CREATE:
                    self._add_node(i, t, f[end])
            self._merge_edge(f["subject_id"], f["relation"], f["object_id"], {
                "source": f["doc"], "run": run_id, "evidence": f["evidence"], "extracted_at": now})

    def delete_run(self, run_id):
        doomed = [k for k, e in self.edges.items() if e["props"].get("run") == run_id]
        for k in doomed:
            del self.edges[k]
        used = {e["source"] for e in self.edges.values()} | {e["target"] for e in self.edges.values()}
        for i in [i for i, n in self.nodes.items() if n["type"] in TEXT_MAY_CREATE and i not in used]:
            del self.nodes[i]
        return len(doomed)

    def snapshot(self):
        return {"nodes": list(self.nodes.values()),
                "edges": [{**e, "props": _plain(e["props"])} for e in self.edges.values()]}

    def impact(self, component_id, at):
        """Services that depend on component_id within MAX_HOPS, shortest path first."""
        if component_id not in self.nodes or not is_a(self.nodes[component_id]["type"], "Component"):
            return []
        dependants = {}
        for e in self.edges.values():
            if e["relation"] == "DEPENDS_ON":
                dependants.setdefault(e["target"], set()).add(e["source"])
        path_to = {component_id: [component_id]}
        queue = deque([component_id])
        while queue:
            cur = queue.popleft()
            if len(path_to[cur]) > MAX_HOPS:
                continue
            for s in sorted(dependants.get(cur, ())):
                if s not in path_to:
                    path_to[s] = path_to[cur] + [s]
                    queue.append(s)
        rows = []
        for sid, path in path_to.items():
            if sid == component_id or self.nodes[sid]["type"] != "Service":
                continue
            team = next((e["target"] for e in self.edges.values()
                         if e["source"] == sid and e["relation"] == "OWNED_BY"), None)
            on_call = sorted({self.nodes[e["source"]]["name"] for e in self.edges.values()
                              if e["relation"] == "ON_CALL_FOR" and e["target"] == team
                              and _on_call(e["props"], at)})
            rows.append({"service": sid, "name": self.nodes[sid]["name"], "hops": len(path) - 1,
                         "path": path, "team": team, "on_call": on_call})
        return sorted(rows, key=lambda r: (r["hops"], r["service"]))


# --------------------------------------------------------------------------
IMPACT_CYPHER = """
MATCH path = (c:Component {id: $id})<-[:DEPENDS_ON*1..4]-(s:Service)
WITH s, path ORDER BY length(path)
WITH s, collect(path)[0] AS p
MATCH (s)-[:OWNED_BY]->(t:Team)
OPTIONAL MATCH (person:Person)-[oc:ON_CALL_FOR]->(t)
  WHERE oc.valid_from <= date($at) AND date($at) < oc.valid_to
RETURN s.id AS service, s.name AS name, length(p) AS hops,
       [n IN nodes(p) | n.id] AS path, t.id AS team,
       collect(DISTINCT person.name) AS on_call
ORDER BY hops, service
"""


class Neo4jStore:
    kind = "neo4j"

    def __init__(self, uri=None, user=None, password=None):
        from neo4j import GraphDatabase
        self.driver = GraphDatabase.driver(
            uri or os.environ.get("NEO4J_URI", "bolt://localhost:7687"),
            auth=(user or os.environ.get("NEO4J_USER", "neo4j"),
                  password or os.environ.get("NEO4J_PASSWORD", "kgontology123")))
        self.driver.verify_connectivity()
        self._constraints()

    def run(self, query, **params):
        return self.driver.execute_query(query, params).records

    def _constraints(self):
        # One id per node of each class. MERGE relies on this to find, not duplicate.
        for label in CONCRETE_CLASSES:
            self.run(f"CREATE CONSTRAINT {label.lower()}_id IF NOT EXISTS "
                     f"FOR (n:{label}) REQUIRE n.id IS UNIQUE")

    def reset(self):
        self.run("MATCH (n) DETACH DELETE n")

    def load_catalogue(self, cat):
        for node_type, items in cat.nodes.items():
            labels = ":".join(_labels(node_type)[1:])
            rows = [{"id": i, "name": n} for i, n in items.items()]
            extra = f", n:{labels}" if labels else ""
            self.run(f"UNWIND $rows AS row MERGE (n:{node_type} {{id: row.id}}) "
                     f"SET n.name = row.name{extra}", rows=rows)
        for rel in ("OWNED_BY", "MEMBER_OF"):
            dom, rng, _ = RELATIONS[rel]
            rows = [{"a": a, "b": b, "source": p["source"]} for a, r, b, p in cat.edges if r == rel]
            self.run(f"UNWIND $rows AS row MATCH (a:{dom} {{id: row.a}}), (b:{rng} {{id: row.b}}) "
                     f"MERGE (a)-[r:{rel} {{source: row.source}}]->(b)", rows=rows)
        rows = [{"a": a, "b": b, "source": p["source"], "valid_from": p["valid_from"].isoformat(),
                 "valid_to": p["valid_to"].isoformat()} for a, r, b, p in cat.edges if r == "ON_CALL_FOR"]
        self.run("UNWIND $rows AS row MATCH (a:Person {id: row.a}), (b:Team {id: row.b}) "
                 "MERGE (a)-[r:ON_CALL_FOR {valid_from: date(row.valid_from)}]->(b) "
                 "SET r.valid_to = date(row.valid_to), r.source = row.source", rows=rows)

    def load_facts(self, facts, run_id):
        for f in facts:
            # Labels and relation types are written into the query text here
            # (newer Neo4j versions also accept dynamic labels with $(...)).
            # Either way, only names that exist in the ontology get this far,
            # never raw model output.
            st, rel, ot = f["subject_type"], f["relation"], f["object_type"]
            assert st in CONCRETE_CLASSES and ot in CONCRETE_CLASSES and rel in RELATIONS
            for end, t in (("subject", st), ("object", ot)):
                if t in TEXT_MAY_CREATE:
                    self.run(f"MERGE (n:{t} {{id: $id}}) ON CREATE SET n.name = $name",
                             id=f[f"{end}_id"], name=f[end])
            self.run(
                f"MATCH (a:{st} {{id: $a}}), (b:{ot} {{id: $b}}) "
                f"MERGE (a)-[r:{rel} {{source: $source}}]->(b) "
                "SET r.run = $run, r.evidence = $evidence, r.extracted_at = datetime()",
                a=f["subject_id"], b=f["object_id"], source=f["doc"], run=run_id,
                evidence=f["evidence"])

    def delete_run(self, run_id):
        n = self.run("MATCH ()-[r]->() WHERE r.run = $run DELETE r RETURN count(r) AS n",
                     run=run_id)[0]["n"]
        self.run("MATCH (i:Incident) WHERE NOT (i)--() DELETE i")
        return n

    def snapshot(self):
        nodes = [{"id": r["id"], "type": r["labels"][0] if len(r["labels"]) == 1 else
                  next(l for l in r["labels"] if l != "Component"),
                  "labels": r["labels"], "name": r["name"]}
                 for r in self.run("MATCH (n) RETURN n.id AS id, labels(n) AS labels, n.name AS name")]
        edges = [{"id": r["eid"], "source": r["a"], "target": r["b"], "relation": r["rel"],
                  "props": _plain(r["props"])}
                 for r in self.run("MATCH (a)-[r]->(b) RETURN elementId(r) AS eid, a.id AS a, "
                                   "type(r) AS rel, b.id AS b, properties(r) AS props")]
        return {"nodes": nodes, "edges": edges}

    def impact(self, component_id, at):
        return [dict(r) for r in self.run(IMPACT_CYPHER, id=component_id, at=at.isoformat())]


def _plain(props):
    """Dates and datetimes to ISO strings, for JSON."""
    return {k: (v.isoformat() if hasattr(v, "isoformat") else v) for k, v in props.items()}


def open_store():
    """Neo4j when NEO4J_URI is set and reachable, otherwise the in-memory store."""
    if os.environ.get("NEO4J_URI"):
        try:
            return Neo4jStore()
        except Exception as exc:  # noqa: BLE001, fall back but say why
            print(f"Neo4j not reachable ({exc}); using the in-memory graph instead.")
    return MemoryStore()
