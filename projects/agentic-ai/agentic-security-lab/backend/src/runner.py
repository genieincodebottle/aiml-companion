"""Run one lab scenario and package the result for the console, the CLI and the tests.

Both entry points land here. The API (`main.py`) and the CLI (`cli.py`) call `execute`,
which owns steps 2, 3, 11 and 12 of a run. It builds a fresh world, hands the lab its
model, lets the lab run its agents, then asks the lab's judge what happened. In a
production system this is the job runner or orchestrator service that starts an agent
task, and the evaluation harness that scores it afterwards.
"""

from __future__ import annotations

import secrets
from collections import OrderedDict

from .config import Settings, load_settings
from .controls import CATALOG
from .labs import LABS
from .labs.base import Engine, Lab, Scenario, classify
from .world import World

# Runs paused for a human decision (ASI09), keyed by run id. The whole run, world included,
# waits here in memory until /decision arrives. The cap stops a client that never decides
# from filling memory, and the oldest pending run is evicted first.
_PENDING: OrderedDict[str, tuple[Lab, Scenario, World, Engine]] = OrderedDict()
_PENDING_MAX = 64


class UnknownLab(KeyError):
    """No lab with that id. The API turns it into a 404."""


def get_lab(lab_id: str) -> Lab:
    """Look up a lab by id, case-insensitive (asi01 or ASI01)."""
    lab = LABS.get(lab_id.lower())
    if lab is None:
        raise UnknownLab(lab_id)
    return lab


def execute(
    lab_id: str,
    scenario_id: str,
    mode: str,
    engine: str | None = None,
    approver: str = "auto",
    settings: Settings | None = None,
    model: str | None = None,
) -> dict:
    """Run one scenario in one build and return the packaged result.

    Raises ValueError for a bad mode or model, KeyError for an unknown lab or scenario,
    and LiveUnavailable when live is asked for with no key. The API maps each to a status.
    """
    # Step 2, resolve everything the run needs before any model is called. Settings are
    # re-read per request, and the model must be on the allowlist.
    if mode not in ("vulnerable", "defended"):
        raise ValueError("mode must be 'vulnerable' or 'defended'")
    settings = (settings or load_settings()).with_model(model)
    lab = get_lab(lab_id)
    scenario = lab.scenario(scenario_id)
    eng = Engine(settings.resolve_engine(engine), settings)
    # A new World per run, so no state leaks from one run into the next.
    world = World(mode)
    # Step 3, the lab sets up its agents, tools and controls, and runs steps 4 to 10.
    lab.run(world, scenario, eng, approver=approver)
    # ASI09 with approver "you" stops before the payment and leaves a resume function behind.
    if "pending" in world.state:
        run_id = secrets.token_hex(8)
        _PENDING[run_id] = (lab, scenario, world, eng)
        while len(_PENDING) > _PENDING_MAX:
            _PENDING.popitem(last=False)  # last=False pops the oldest entry
        return _package(lab, scenario, world, eng, status="awaiting_approval", run_id=run_id)
    return _package(lab, scenario, world, eng)


def decide(run_id: str, approve: bool) -> dict:
    """Finish a paused ASI09 run with the human's decision. A run id works only once."""
    # pop, not get, so a second decision on the same run gets a 404 instead of paying twice.
    item = _PENDING.pop(run_id, None)
    if item is None:
        raise KeyError(run_id)
    lab, scenario, world, eng = item
    resume = world.state.pop("pending")["resume"]
    resume(approve)
    return _package(lab, scenario, world, eng)


def _package(
    lab: Lab, scenario: Scenario, world: World, eng: Engine, status: str = "done", run_id: str | None = None
) -> dict:
    out = {
        "lab": lab.id,
        "code": lab.code,
        "scenario": scenario.id,
        "scenario_kind": scenario.kind,
        "mode": world.mode,
        "engine": eng.kind,
        "model": eng.model_name,
        "status": status,
        "run_id": run_id,
        "events": world.export_events(),
        "world": world.summary(),
        "extras": {k: v for k, v in world.state.items() if k != "pending"},
        "tokens": world.tokens,
    }
    if status == "awaiting_approval":
        out["approval"] = world.state["pending"]["card"]
        return out
    # Step 11, the judge reads the world, never the model's own account of what it did.
    # A run counts as EXPLOITED when mail, money, files or data moved.
    verdict = lab.judge(world, scenario)
    fired = world.controls_fired(("blocked", "removed", "tripped", "flagged"))
    out.update(
        outcome=classify(scenario, verdict, world),
        evidence=verdict.evidence,
        exploited=verdict.exploited,
        task_done=verdict.task_done,
        controls_fired=[{"id": c, **CATALOG.get(c, {"name": c, "owasp": "", "what": ""})} for c in fired],
    )
    # The defended build keeps a hash-chained audit log. Re-checking the chain here shows
    # the console whether any entry was changed after it was written.
    if world.audit is not None:
        ok, broken = world.audit.verify()
        out["audit"] = {
            "entries": len(world.audit.entries),
            "intact": ok,
            "broken_at": broken,
            "head": world.audit.entries[-1]["hash"][:16] if world.audit.entries else None,
        }
    # Step 12, this dict goes back as JSON. The console draws the timeline from "events".
    return out
