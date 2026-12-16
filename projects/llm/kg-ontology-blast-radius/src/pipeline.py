"""The build pipeline, one stage at a time:

  1. catalogue  load the structured sources (the source of record)
  2. extract    pull facts out of documents with the LLM, limited to the ontology
  3. resolve    turn each name into the id of an existing node
  4. validate   check every fact against the ontology and the source of record
  5. load       write accepted facts to the graph, each edge tagged with its run

Each stage keeps its output, so the UI and the tests can look at any of them.
"""
from datetime import datetime, timezone

from . import extract as ex
from .catalogue import load_catalogue
from .resolve import add_alias, load_aliases, resolve
from .validate import check

STAGES = ["catalogue", "extract", "resolve", "validate", "load"]


class Pipeline:
    def __init__(self, store):
        self.store = store
        self.reset()

    def reset(self):
        self.store.reset()
        self.cat = None
        self.extractions = None   # doc -> [triple]
        self.facts = []           # one dict per triple, filled in stage by stage
        self.dismissed = set()
        self.run_id = None
        self.done = []
        self.mode = None

    # 1 ---------------------------------------------------------------------
    def load_catalogue(self):
        self.cat = load_catalogue()
        self.store.load_catalogue(self.cat)
        self._mark("catalogue")
        return {"nodes": {t: len(v) for t, v in self.cat.nodes.items()},
                "edges": len(self.cat.edges)}

    # 2 ---------------------------------------------------------------------
    def extract(self, live=False):
        self._need("catalogue")
        self.mode = "live" if live else "offline"
        self.extractions = ex.extract_live() if live else ex.extract_offline()
        self.facts = [{**t, "key": f"{doc}#{i}", "doc": doc}
                      for doc, triples in self.extractions.items()
                      for i, t in enumerate(triples)]
        self._mark("extract")
        return {"mode": self.mode, "documents": len(self.extractions), "facts": len(self.facts)}

    # 3 ---------------------------------------------------------------------
    def resolve(self):
        self._need("extract")
        aliases = load_aliases()
        for f in self.facts:
            for end in ("subject", "object"):
                f[f"{end}_id"], f[f"{end}_match"] = resolve(f[end], f[f"{end}_type"], self.cat, aliases)
        self._mark("resolve")
        counts = {}
        for f in self.facts:
            for end in ("subject", "object"):
                counts[f[f"{end}_match"]] = counts.get(f[f"{end}_match"], 0) + 1
        return counts

    # 4 ---------------------------------------------------------------------
    def validate(self):
        self._need("resolve")
        for f in self.facts:
            if f["key"] in self.dismissed:
                f["status"], f["reason"] = "dismissed", "dismissed by a reviewer"
            else:
                f["status"], f["reason"] = check(f, self.cat)
        self._mark("validate")
        return self.counts()

    # 5 ---------------------------------------------------------------------
    def load(self):
        self._need("validate")
        if self.run_id is None:
            self.run_id = "run-" + datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
        accepted = [f for f in self.facts if f["status"] == "accepted"]
        self.store.load_facts(accepted, self.run_id)
        self._mark("load")
        return {"run": self.run_id, "loaded": len(accepted)}

    def run_all(self, live=False):
        for step in (self.load_catalogue, lambda: self.extract(live), self.resolve,
                     self.validate, self.load):
            step()

    # review ----------------------------------------------------------------
    def approve_alias(self, alias, node_type, node_id):
        """A reviewer says this name means that node. Save it, then re-run the
        later stages so every fact using the name is fixed, not just one."""
        if not self.cat.has(node_type, node_id):
            raise ValueError(f"no {node_type} with id {node_id}")
        add_alias(alias, node_type, node_id)
        return self._rerun_after_review()

    def dismiss(self, key):
        self.dismissed.add(key)
        return self._rerun_after_review()

    def _rerun_after_review(self):
        was_loaded = "load" in self.done
        self.resolve()
        self.validate()
        if was_loaded:
            self.load()
        return self.counts()

    def undo_run(self):
        if self.run_id is None:
            return 0
        n = self.store.delete_run(self.run_id)
        self.run_id = None
        self.done = [s for s in self.done if s != "load"]
        return n

    # helpers ---------------------------------------------------------------
    def counts(self):
        out = {"accepted": 0, "known": 0, "review": 0, "rejected": 0, "dismissed": 0}
        for f in self.facts:
            if "status" in f:
                out[f["status"]] += 1
        return out

    def _mark(self, stage):
        i = STAGES.index(stage)
        # finishing a stage invalidates the ones after it, except a reload
        self.done = [s for s in self.done if STAGES.index(s) < i] + [stage]

    def _need(self, stage):
        if stage not in self.done:
            raise RuntimeError(f"run the '{stage}' stage first")
