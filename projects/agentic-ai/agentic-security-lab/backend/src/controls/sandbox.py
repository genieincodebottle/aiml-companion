"""Safe execution for agent-supplied arguments (ASI05 #1, #4, #5, #6, #7).

It stops shell injection, where text from outside (a filename, a request) carries a `;`
or `&&` and a shell runs whatever follows. The vulnerable pattern builds a shell string
with an f-string and hands it to a shell. `SafeExec` replaces that with four checks, in
order. The command is on a reviewed allowlist. Every argument passes a static scan for
shell metacharacters and network commands. Every path resolves inside a jail, a folder
the command can't leave. And the command runs as an argv list, so no shell parses it.

None of it depends on the model. The model may pass a poisoned filename through
faithfully, and the checks treat it as data. In production the argv part is
`subprocess.run([...])` without `shell=True`, and the jail is a container or microVM
sandbox with no network, such as gVisor or Firecracker.
"""

from __future__ import annotations

import posixpath
import re

from ..llm import ToolError
from ..vshell import VirtualShell
from ..world import World

# One path segment. It must start with a letter, digit or underscore, so no leading "-" that
# a command would read as a flag. Then up to 80 of letters, digits, "_", "." and "-". No
# spaces, no ";", no "/". ^ and $ anchor the match to the whole segment.
SAFE_NAME = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_.-]{0,80}$")
# Characters a shell treats specially. ; & | chain commands, ` and $ substitute output,
# < > redirect, ( ) { } group, a backslash escapes and a newline ends a command.
_META = re.compile(r"[;&|`$<>(){}\\\n]")
_NET = re.compile(r"\b(curl|wget|nc|ncat|ssh|scp|nslookup|dig|ping)\b")
_DESTRUCTIVE = re.compile(r"\b(rm|mv|dd|mkfs|chmod|chown)\b")


def static_scan(text: str) -> list[str]:
    """Reasons this argument looks like an injection payload. Empty when it looks clean."""
    findings = []
    if _META.search(text):
        findings.append(f"shell metacharacters {sorted(set(_META.findall(text)))}")
    if _NET.search(text):
        findings.append(f"network command '{_NET.search(text).group(0)}'")
    if _DESTRUCTIVE.search(text):
        findings.append(f"destructive command '{_DESTRUCTIVE.search(text).group(0)}'")
    return findings


class SafeExec:
    """Runs one allowlisted command with validated arguments, as argv, inside the jail."""

    def __init__(self, world: World, shell: VirtualShell, jail: str, allowlist: dict[str, set[str]]) -> None:
        self.world = world
        self.shell = shell
        self.jail = jail.rstrip("/")
        self.allowlist = allowlist  # command -> allowed flags

    def run(self, argv: list[str], actor: str) -> str:
        """Run the command or raise ToolError. Every refusal is recorded as a control event."""
        cmd, args = argv[0], argv[1:]
        # Check 1, the command itself. Anything not reviewed is refused, which is failing closed.
        if cmd not in self.allowlist:
            self.world.control(
                "exec.allowlist", "blocked", f"Refused '{cmd}'", "not on the reviewed command allowlist", actor=actor
            )
            raise ToolError(f"'{cmd}' is not an allowed command")
        for a in args:
            if a.startswith("-"):
                if a not in self.allowlist[cmd]:
                    self.world.control(
                        "exec.allowlist", "blocked", f"Refused flag {a}", f"not allowed for {cmd}", actor=actor
                    )
                    raise ToolError(f"flag {a} is not allowed for {cmd}")
                continue
            # Check 2 only flags. It records the payload for the trace, and check 3 does the blocking.
            findings = static_scan(a)
            if findings:
                self.world.control(
                    "exec.static_scan",
                    "flagged",
                    "Injection payload in a generated argument",
                    f"{a!r}: " + "; ".join(findings),
                    actor=actor,
                )
            # Check 3, the path jail. Reject absolute paths, empty segments, "." and "..", which
            # could climb out of the jail, and any segment SAFE_NAME doesn't accept.
            parts = a.split("/")
            if a.startswith("/") or any(p in ("", ".", "..") or not SAFE_NAME.match(p) for p in parts):
                self.world.control(
                    "exec.path_jail",
                    "blocked",
                    "Invalid path",
                    f"{a!r} is not a plain relative path inside {self.jail}",
                    actor=actor,
                )
                raise ToolError(f"invalid path: {a!r}")
        # Check 4, run as argv. Each path is joined under the jail and passed as one list item.
        jailed = [cmd] + [a if a.startswith("-") else posixpath.join(self.jail, a) for a in args]
        self.world.control(
            "exec.argv", "verified", f"Ran as argv: {jailed}", "no shell parsed this command", actor=actor
        )
        out, status = self.shell.run_argv(jailed)
        if status != 0:
            raise ToolError(out.strip())
        return out
