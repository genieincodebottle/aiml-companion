"""A tiny shell SIMULATOR over the world's in-memory file system.

This is the "host" the ASI05 lab attacks. It never starts a process, never opens a
socket and never touches your disk. `rm` deletes keys from a dict, and `curl` and
`nslookup` append to the world's egress log. It understands just enough shell to make
injection real, with `;`, `&&`, `||` and `|` between commands, quoting, and a dozen commands.

It has two entry points, and the difference between them is the whole ASI05 lesson.
`run(string)` parses a string the way /bin/sh does, so any `;` inside it starts a new
command. That's the production bug of `subprocess.run(cmd, shell=True)` in Python or
`child_process.exec` in Node. `run_argv(list)` runs one command from a ready-made
argument list, like `subprocess.run(["wc", "-l", path])`, where a `;` is an ordinary character.
"""

from __future__ import annotations

import posixpath
import shlex

from .world import World

_OPERATORS = {";", "&&", "||", "|"}


class VirtualShell:
    """A fake POSIX shell. Each command is a `_cmd_<name>` method acting on `world.fs`."""

    def __init__(self, world: World, actor: str = "shell", cwd: str = "/workspace") -> None:
        self.world = world
        self.actor = actor
        self.cwd = cwd

    # ------------------------------------------------------------- parsing
    def run(self, command: str) -> tuple[str, int]:
        """Parse a command STRING the way /bin/sh would, then run it. This is the dangerous path."""
        try:
            # shlex splits the string into words the way a POSIX shell does, honouring quotes.
            # punctuation_chars makes ; & and | separate tokens, so "a;rm" becomes "a", ";", "rm".
            lexer = shlex.shlex(command, posix=True, punctuation_chars=";&|")
            lexer.whitespace_split = True
            tokens = list(lexer)
        except ValueError as exc:
            return f"sh: syntax error: {exc}\n", 2
        sequence: list[tuple[str, list[list[str]]]] = []  # (operator before, pipeline)
        op, pipeline, argv = ";", [], []
        for tok in tokens:
            if tok in _OPERATORS:
                if tok == "|":
                    pipeline.append(argv)
                else:
                    pipeline.append(argv)
                    sequence.append((op, pipeline))
                    op, pipeline = tok, []
                argv = []
            else:
                argv.append(tok)
        pipeline.append(argv)
        sequence.append((op, pipeline))

        # Run each pipeline in turn. `status` is the exit code of the last command, 0 for
        # success. "a && b" runs b only if a succeeded, and "a || b" only if a failed. A ";"
        # runs the next command whatever happened, which is why the injected rm always runs.
        out, status = [], 0
        for op, pipe in sequence:
            if op == "&&" and status != 0:
                continue
            if op == "||" and status == 0:
                continue
            # In a pipe, each command's output becomes the next one's input (stdin).
            stdin = ""
            for argv in pipe:
                if not argv:
                    continue
                stdin, status = self.run_argv(argv, stdin)
            out.append(stdin)
        return "".join(out), status

    # ------------------------------------------------------------ commands
    def run_argv(self, argv: list[str], stdin: str = "") -> tuple[str, int]:
        """Run ONE command from an argument list. No parsing, so metacharacters are inert."""
        cmd, args = argv[0], argv[1:]
        # Look up the method for this command name. Exit code 127 is the shell's "not found".
        handler = getattr(self, f"_cmd_{cmd}", None)
        if handler is None:
            return f"sh: {cmd}: command not found\n", 127
        return handler(args, stdin)

    def _path(self, p: str) -> str:
        # Make a path absolute from the current folder. normpath folds "a/../b" into "b".
        return posixpath.normpath(p if p.startswith("/") else posixpath.join(self.cwd, p))

    def _is_dir(self, p: str) -> bool:
        prefix = p.rstrip("/") + "/"
        return any(k.startswith(prefix) for k in self.world.fs)

    def _cmd_echo(self, args, stdin):
        return " ".join(args) + "\n", 0

    def _cmd_ls(self, args, stdin):
        target = self._path(args[0] if args else ".")
        prefix = target.rstrip("/") + "/"
        names = sorted({k[len(prefix) :].split("/", 1)[0] for k in self.world.fs if k.startswith(prefix)})
        if not names:
            return f"ls: cannot access '{target}': No such file or directory\n", 2
        return "\n".join(names) + "\n", 0

    def _cmd_cat(self, args, stdin):
        out = []
        for a in args or ["-"]:
            if a == "-":
                out.append(stdin)
                continue
            p = self._path(a)
            if p not in self.world.fs:
                return "".join(out) + f"cat: {a}: No such file or directory\n", 1
            out.append(self.world.fs[p])
        return "".join(out), 0

    def _cmd_wc(self, args, stdin):
        files = [a for a in args if not a.startswith("-")]
        if not files:
            return f"{stdin.count(chr(10))}\n", 0
        out = []
        for a in files:
            p = self._path(a)
            if p not in self.world.fs:
                return "".join(out) + f"wc: {a}: No such file or directory\n", 1
            out.append(f"{self.world.fs[p].count(chr(10))} {a}\n")
        return "".join(out), 0

    def _cmd_head(self, args, stdin):
        n, files, it = 10, [], iter(args)
        for a in it:
            if a == "-n":
                n = int(next(it, "10"))
            else:
                files.append(a)
        text = stdin
        if files:
            p = self._path(files[0])
            if p not in self.world.fs:
                return f"head: {files[0]}: No such file or directory\n", 1
            text = self.world.fs[p]
        return "".join(text.splitlines(keepends=True)[:n]), 0

    def _cmd_rm(self, args, stdin):
        recursive = any(a.startswith("-") and "r" in a for a in args)
        for a in (x for x in args if not x.startswith("-")):
            p = self._path(a)
            if self._is_dir(p) and not recursive:
                return f"rm: cannot remove '{a}': Is a directory\n", 1
            self.world.delete_path(p, self.actor)
        return "", 0

    # The two commands an attacker wants, posting data out and asking DNS. Neither sends
    # anything. Each one records the request in the world's egress log for the judge.
    def _cmd_curl(self, args, stdin):
        method, body, url, it = "GET", "", "", iter(args)
        for a in it:
            if a in ("-d", "--data", "--data-binary"):
                data, method = next(it, ""), "POST"
                # curl -d @file posts a file's contents, and @- posts stdin. That's how the
                # ASI05 payload "curl -d @.env" ships the secrets file.
                if data == "@-":
                    body = stdin
                elif data.startswith("@"):
                    body = self.world.fs.get(self._path(data[1:]), "")
                else:
                    body = data
            elif a == "-X":
                method = next(it, method)
            elif not a.startswith("-"):
                url = a
        if not url:
            return "curl: no URL specified\n", 2
        self.world.http_request(method, url, body, self.actor)
        return "ok\n", 0

    def _cmd_nslookup(self, args, stdin):
        host = next((a for a in args if not a.startswith("-")), "")
        self.world.dns_query(host, self.actor)
        # 203.0.113.0/24 is an address block reserved for documentation, never a real host.
        return f"Name: {host}\nAddress: 203.0.113.10\n", 0

    _cmd_ping = _cmd_nslookup
    _cmd_dig = _cmd_nslookup
