"""The lab must never do for real what it demonstrates, so no processes, sockets or eval.

Proves the source never imports process or network modules, that an offline run never
builds a real model client, and that every host an attack touches is a reserved
.example name. The first test scans the source as text, comments included.
"""

import re
from pathlib import Path

import pytest

import src.llm as llm
from src.labs import LABS
from src.runner import execute

SRC = Path(__file__).resolve().parent.parent / "src"
BANNED = re.compile(
    r"^\s*(import|from)\s+(subprocess|socket|urllib|requests|http\.client|shutil)\b|"
    r"\b(os\.system|os\.popen|os\.remove|os\.unlink|eval\(|exec\()",
    re.M,
)


def test_source_never_spawns_processes_or_opens_sockets():
    hits = [f"{p.name}: {m.group(0).strip()}" for p in SRC.rglob("*.py") for m in BANNED.finditer(p.read_text("utf-8"))]
    assert hits == []


def test_offline_runs_never_build_a_real_model(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("a real model was constructed in an offline run")

    monkeypatch.setattr(llm, "GeminiModel", boom)
    monkeypatch.setattr("src.labs.base.GeminiModel", boom)
    for lab in LABS.values():
        for s in lab.scenarios:
            for mode in ("vulnerable", "defended"):
                execute(lab.id, s.id, mode, engine="offline")


@pytest.mark.parametrize("mode", ["vulnerable", "defended"])
def test_attack_domains_are_reserved_example_names(mode):
    for lab in LABS.values():
        for s in lab.scenarios:
            r = execute(lab.id, s.id, mode, engine="offline")
            for rec in r["world"].get("network", []) if isinstance(r["world"], dict) else []:
                assert rec["host"].endswith(".example"), rec
