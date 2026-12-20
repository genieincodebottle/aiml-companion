"""The vocabulary that contracts use.

Rattle keeps these definitions in a crate's specs/ folder, written in AnTT.
Contracts can't call the code they describe, so anything a contract needs to
say gets defined here, as mathematics. Each helper takes and returns Z3
expressions over whole numbers with no upper limit.
"""
import z3


def larger(x, y):
    """The larger of x and y. Rattle's guide defines the same thing in AnTT."""
    return z3.If(x < y, y, x)


def is_power_of_two(x):
    """True when x is 1, 2, 4, 8 and so on. 0 is not a power of two."""
    return z3.Or([x == 2 ** k for k in range(64)])


def bit_length(x):
    """How many bits x needs: 0 for 0, 1 for 1, 2 for 2 and 3, 3 for 4 to 7, and so on."""
    out = z3.BitVecVal(0, x.size())
    for k in range(64):
        out = z3.If(x >= 2 ** k, k + 1, out)
    return out


HELPERS = {"larger": larger, "is_power_of_two": is_power_of_two, "bit_length": bit_length}

# Shown to the model, so it knows what each helper means.
HELPER_TEXT = {
    "larger": "larger(x, y) is the larger of x and y",
    "is_power_of_two": "is_power_of_two(x) is true when x is 1, 2, 4, 8, ... (0 is not a power of two)",
    "bit_length": "bit_length(x) is how many bits x needs: 0 for 0, 1 for 1, 2 for 2 and 3, 3 for 4 to 7, and so on",
}
