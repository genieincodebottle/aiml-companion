"""Random tests, to compare with the proof.

The tests run the candidate as ordinary Python and compare it with the task's
reference on random inputs. Python integers never overflow, so a test can't see
an overflow at all. It also only sees the inputs it happens to draw.

Only call this on code the checker has already read without errors. The
checker accepts a small subset of Python with no imports, attributes or calls
other than min, max, len and casts, so the code can't reach anything else.
"""
import random

from src.checker import WIDTHS, parse_type


def _namespace():
    ns = {name: int for name in WIDTHS}     # u32(x) is a no-op cast here
    ns["bool"] = bool
    return {"__builtins__": {"min": min, "max": max, "len": len, "list": list, "int": int, "bool": bool}, **ns}


def _draw(rng, ty):
    if ty.kind == "int":
        return rng.randrange(1 << ty.bits)
    if ty.kind == "bool":
        return rng.random() < 0.5
    item = parse_type(ty.name[5:-1])
    return [_draw(rng, item) for _ in range(rng.randrange(1, 9))]


def random_tests(task, source: str, n: int = 10_000, seed: int = 0) -> dict:
    """Run n random inputs that meet `requires`. Returns the pass count and the
    first failing input, if any."""
    ns = _namespace()
    exec(compile(source, f"<{task.name}>", "exec"), ns)
    fn = ns[task.name]
    rng = random.Random(seed)
    types = [parse_type(t) for _, t in task.params]
    passed = 0
    for _ in range(n):
        args = _valid_args(task, types, rng)
        try:
            ok = fn(*args) == task.reference(*args)
        except Exception:                          # noqa: BLE001, any crash is a failed test
            ok = False
        if not ok:
            return {"run": passed + 1, "passed": passed, "failing_input": dict(zip([p for p, _ in task.params], args))}
        passed += 1
    return {"run": n, "passed": passed, "failing_input": None}


def _valid_args(task, types, rng):
    """Draw inputs until they meet the task's requires. The requires are Python
    expressions too, so they can be evaluated directly. When a task takes a
    list, usize values are drawn from 0 to 9 so that an index can be in range."""
    has_list = any(t.kind == "list" for t in types)
    names = [p for p, _ in task.params]
    for _ in range(100_000):
        args = [rng.randrange(10) if has_list and t.name == "usize" else _draw(rng, t) for t in types]
        env = {"len": len, **dict(zip(names, args))}
        if all(eval(r, {"__builtins__": {}}, env) for r in task.requires):
            return args
    raise RuntimeError(f"could not draw an input that meets the requires of {task.name}")
