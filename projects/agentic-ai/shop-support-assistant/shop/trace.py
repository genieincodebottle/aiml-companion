"""Skill 8, tracing. Write down every step of a run, with its result and how long it took."""

import json
import time
from contextlib import contextmanager


class Trace:
    def __init__(self):
        self.steps = []

    @contextmanager
    def step(self, name, **details):
        entry = {"name": name, "result": "ok", **details}
        self.steps.append(entry)
        start = time.perf_counter()
        try:
            yield entry
        except TimeoutError:
            entry["result"] = "no reply"
            raise
        except Exception as error:
            entry["result"] = f"error, {error}"
            raise
        finally:
            entry.setdefault("seconds", round(time.perf_counter() - start, 2))

    def show(self):
        return "\n".join(f"{i:>2}  {s['name']:<15} {s['result']}" for i, s in enumerate(self.steps, 1))

    def save(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.steps, indent=2), encoding="utf-8")
