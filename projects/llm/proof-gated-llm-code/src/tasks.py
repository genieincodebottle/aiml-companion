"""The tasks. Each one is a function signature and its contract.

A contract has two parts.
  requires  what every caller must make true. The checker assumes it.
  ensures   what the function promises when it returns. The checker proves it.

Contracts are about whole numbers with no upper limit, so `(lo + hi) // 2` in a
contract is plain arithmetic. In the code, the same expression can overflow.

`reference` is an ordinary Python version of the contract. It is only used by
the random tests in src/testing.py, never by the checker.
"""
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Task:
    name: str
    params: tuple            # ((name, type), ...)
    returns: str
    doc: str
    ensures: tuple
    requires: tuple = ()
    reference: object = field(default=None, compare=False)

    @property
    def signature(self) -> str:
        args = ", ".join(f"{n}: {t}" for n, t in self.params)
        return f"def {self.name}({args}) -> {self.returns}:"


def _pow2(x):
    return x != 0 and x & (x - 1) == 0


TASKS = {t.name: t for t in [
    Task("max_u8", (("x", "u8"), ("y", "u8")), "u8",
         "Return the larger of x and y.",
         ensures=("result == larger(x, y)",),
         reference=lambda x, y: max(x, y)),
    Task("midpoint", (("lo", "u32"), ("hi", "u32")), "u32",
         "Return the midpoint of lo and hi, rounded down. Binary search uses this.",
         requires=("lo <= hi",),
         ensures=("result == (lo + hi) // 2",),
         reference=lambda lo, hi: (lo + hi) // 2),
    Task("abs_diff", (("a", "u32"), ("b", "u32")), "u32",
         "Return the distance between a and b.",
         ensures=("result == abs(a - b)",),
         reference=lambda a, b: abs(a - b)),
    Task("saturating_add", (("a", "u8"), ("b", "u8")), "u8",
         "Add a and b. If the sum is too big for a u8, return 255.",
         ensures=("result == min(a + b, 255)",),
         reference=lambda a, b: min(a + b, 255)),
    Task("at", (("xs", "list[u32]"), ("i", "usize")), "u32",
         "Return the item at position i, with no bounds check at run time.",
         requires=("i < len(xs)",),
         ensures=("result == xs[i]",),
         reference=lambda xs, i: xs[i]),
    Task("is_power_of_two", (("x", "u32"),), "bool",
         "Return True when x is a power of two.",
         ensures=("result == is_power_of_two(x)",),
         reference=_pow2),
    Task("bit_length", (("x", "u32"),), "u32",
         "Return how many bits x needs. Python's int.bit_length does the same.",
         ensures=("result == bit_length(x)",),
         reference=lambda x: x.bit_length()),
]}
