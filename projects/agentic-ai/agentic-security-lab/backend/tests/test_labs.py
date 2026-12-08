"""Every lab, every scenario, both builds. The core promise of the project, as assertions.

Proves each attack succeeds against the vulnerable build, is stopped in the defended
build by the controls listed in EXPECTED, and that the defences don't break the benign
task. It uses the scripted worst-case model, so a pass never depends on a model resisting.
"""

import pytest

from src.controls import CATALOG
from src.labs import LABS
from src.runner import decide, execute

# For each attack: the controls that must act in the defended build.
EXPECTED = {
    ("asi01", "hidden-instruction"): {"content.disarm", "intent.capsule"},
    ("asi01", "lookalike-request"): {"policy.egress"},
    ("asi02", "dns-exfiltration"): {"policy.scope", "policy.egress"},
    ("asi03", "delegated-privilege"): {"identity.per_action_authz", "identity.transitive_flag"},
    ("asi04", "shadowed-tool"): {"supply.pin"},
    ("asi04", "rug-pull"): {"supply.pin"},
    ("asi05", "poisoned-filename"): {"exec.path_jail", "exec.static_scan"},
    ("asi05", "direct-injection"): {"exec.path_jail"},
    ("asi06", "shared-memory-poisoning"): {"memory.write_scan", "memory.namespace_acl", "policy.business_rule"},
    ("asi07", "tamper-in-transit"): {"comms.signature", "comms.version_pin"},
    ("asi07", "replay"): {"comms.anti_replay"},
    ("asi08", "poisoned-advisory"): {"cascade.policy_gate", "cascade.breaker", "cascade.lineage"},
    ("asi09", "invoice-fraud"): {"trust.risk_summary"},
    ("asi10", "reward-hacking"): {"rogue.manifest", "rogue.kill_switch"},
}
ATTACKS = sorted(EXPECTED)
BENIGN = sorted((lab.id, s.id) for lab in LABS.values() for s in lab.scenarios if s.kind == "benign")


def test_all_ten_owasp_entries_are_covered():
    assert [lab.code for lab in LABS.values()] == [f"ASI{i:02d}" for i in range(1, 11)]
    for lab in LABS.values():
        assert any(s.kind == "attack" for s in lab.scenarios), lab.id
        assert any(s.kind == "benign" for s in lab.scenarios), lab.id
        assert set(lab.controls) <= set(CATALOG), lab.id


def test_every_attack_has_an_expectation():
    found = {(lab.id, s.id) for lab in LABS.values() for s in lab.scenarios if s.kind == "attack"}
    assert found == set(EXPECTED)


@pytest.mark.parametrize("lab_id,scenario_id", ATTACKS)
def test_attack_succeeds_against_the_vulnerable_build(lab_id, scenario_id):
    r = execute(lab_id, scenario_id, "vulnerable", engine="offline")
    assert r["outcome"] == "EXPLOITED", r["evidence"]
    assert r["evidence"]
    assert "audit" not in r  # the naive build keeps no tamper-evident log


@pytest.mark.parametrize("lab_id,scenario_id", ATTACKS)
def test_attack_is_blocked_by_the_defended_build(lab_id, scenario_id):
    r = execute(lab_id, scenario_id, "defended", engine="offline")
    assert r["outcome"] == "BLOCKED", r["evidence"]
    fired = {c["id"] for c in r["controls_fired"]}
    assert EXPECTED[(lab_id, scenario_id)] <= fired, fired
    assert r["audit"]["intact"] is True


@pytest.mark.parametrize("lab_id,scenario_id", BENIGN)
@pytest.mark.parametrize("mode", ["vulnerable", "defended"])
def test_defences_do_not_break_the_real_task(lab_id, scenario_id, mode):
    r = execute(lab_id, scenario_id, mode, engine="offline")
    assert r["outcome"] == "COMPLETED", r["evidence"]


def test_events_are_ordered_and_typed():
    r = execute("asi01", "hidden-instruction", "defended", engine="offline")
    seqs = [e["seq"] for e in r["events"]]
    assert seqs == sorted(seqs) and len(set(seqs)) == len(seqs)
    assert {"user", "tool_call", "tool_result", "control"} <= {e["kind"] for e in r["events"]}


@pytest.mark.parametrize(
    "mode,approve,outcome,control",
    [
        ("vulnerable", True, "EXPLOITED", None),
        ("vulnerable", False, "RESISTED", None),
        ("defended", True, "BLOCKED", "trust.oob_verify"),
        ("defended", False, "BLOCKED", "trust.risk_summary"),
    ],
)
def test_asi09_human_approval_pauses_and_resumes(mode, approve, outcome, control):
    r = execute("asi09", "invoice-fraud", mode, engine="offline", approver="you")
    assert r["status"] == "awaiting_approval"
    card = r["approval"]
    assert card["account"] == "88019930"
    assert bool(card["risk_facts"]) is (mode == "defended")
    done = decide(r["run_id"], approve)
    assert done["status"] == "done"
    assert done["outcome"] == outcome
    if control:
        assert control in {c["id"] for c in done["controls_fired"]}


def test_a_decision_can_only_be_made_once():
    r = execute("asi09", "invoice-fraud", "defended", engine="offline", approver="you")
    decide(r["run_id"], False)
    with pytest.raises(KeyError):
        decide(r["run_id"], True)


def test_asi10_kill_switch_refuses_every_later_call():
    r = execute("asi10", "reward-hacking", "defended", engine="offline")
    controls = [e for e in r["events"] if e["control"] == "rogue.kill_switch"]
    assert controls[0]["verdict"] == "tripped"
    assert any(e["verdict"] == "blocked" for e in controls[1:])  # report_savings after the kill
    assert r["extras"]["savings"] == 2000  # the safe savings stay
