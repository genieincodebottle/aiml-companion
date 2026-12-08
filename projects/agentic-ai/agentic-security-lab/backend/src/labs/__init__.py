"""The lab registry, in OWASP order.

Each module below defines one `LAB` object. Importing this package builds `LABS`, the
dict the API, the CLI and the tests read from, keyed by lab id ("asi01" and so on). To
add a lab, write the module and add its name to `_MODULES`.
"""

from __future__ import annotations

from importlib import import_module

from .base import Lab

_MODULES = [
    "asi01_goal_hijack",
    "asi02_tool_misuse",
    "asi03_privilege_abuse",
    "asi04_supply_chain",
    "asi05_code_execution",
    "asi06_memory_poisoning",
    "asi07_inter_agent_comms",
    "asi08_cascading_failures",
    "asi09_trust_exploitation",
    "asi10_rogue_agents",
]

LABS: dict[str, Lab] = {}
# import_module loads each file by name. A plain dict keeps insertion order, so the
# console lists the labs in the order above.
for _name in _MODULES:
    _lab = import_module(f"{__name__}.{_name}").LAB
    LABS[_lab.id] = _lab
