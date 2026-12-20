"""A small proof checker for functions with contracts.

It reads one function written in a small subset of Python. Every integer is an
unsigned machine integer of a fixed width, as in Rust. The checker turns the
function into proof goals, the facts that must hold for every input, and asks
the Z3 solver to prove each one or find an input that breaks it.

This copies the shape of Rattle's checker on a tiny scale. Rattle turns each
operator into a goal (a + b must not overflow, xs[i] must be in bounds), and
adds one goal for the function's `ensures`. Rattle proves its goals in AnTT,
down to machine code. This checker proves them with an SMT solver, about the
Python source, and trusts that source to mean what the checker thinks it means.
"""
from __future__ import annotations

import ast
from dataclasses import dataclass, field

import z3

from src import specs

WIDTHS = {"u8": 8, "u16": 16, "u32": 32, "u64": 64, "usize": 64}
MAX_PATHS = 64
# Contracts are about whole numbers. They're computed with 256-bit signed
# bitvectors, which are big enough that no contract here can overflow them, and
# are far faster for Z3 than converting to unbounded integers.
MATH_BITS = 256
SOLVER_TIMEOUT_MS = 20_000


# ---- types -----------------------------------------------------------------

@dataclass(frozen=True)
class Ty:
    kind: str            # "int", "bool" or "list"
    bits: int = 0        # width of an int, or of a list's items
    name: str = ""

    def __str__(self):
        return self.name


def parse_type(text: str) -> Ty:
    text = text.strip()
    if text in WIDTHS:
        return Ty("int", WIDTHS[text], text)
    if text == "bool":
        return Ty("bool", 0, "bool")
    if text.startswith("list[") and text.endswith("]") and text[5:-1] in WIDTHS:
        item = text[5:-1]
        return Ty("list", WIDTHS[item], f"list[{item}]")
    raise ValueError(f"unknown type {text!r}")


def item_type(list_ty: Ty) -> Ty:
    return parse_type(list_ty.name[5:-1])


USIZE = parse_type("usize")
BOOL = parse_type("bool")


# ---- values ----------------------------------------------------------------

@dataclass
class Val:
    ty: Ty
    expr: object          # z3 BitVec, z3 Bool, or (array, length) for a list


@dataclass
class Lit:
    """An integer literal that has no type yet. It takes the type of the value
    it meets, like `2` in `lo + 2` when lo is a u32."""
    value: int


class CheckError(Exception):
    def __init__(self, line: int, message: str):
        super().__init__(f"line {line}: {message}")
        self.line = line
        self.message = message


# ---- goals and reports ------------------------------------------------------

@dataclass
class Goal:
    kind: str                 # overflow, underflow, division, shift, bounds, cast, assert, ensures
    line: int
    text: str                 # what must hold, in words
    formula: object           # z3 Bool that must hold
    path: object              # z3 Bool, the branch conditions that lead here
    status: str = "open"      # proved, failed or unknown
    counterexample: dict | None = None
    safety: bool = True       # later goals may assume a safety goal


@dataclass
class Report:
    task: str
    goals: list = field(default_factory=list)
    errors: list = field(default_factory=list)   # code the checker could not read

    @property
    def proved(self) -> bool:
        return not self.errors and bool(self.goals) and all(g.status == "proved" for g in self.goals)

    @property
    def failed(self) -> list:
        return [g for g in self.goals if g.status != "proved"]

    def feedback(self) -> str:
        """The part of the report a model needs to fix its code."""
        if self.errors:
            return "The checker could not read the code:\n" + "\n".join(f"- {e}" for e in self.errors)
        lines = []
        for g in self.failed:
            ce = ", ".join(f"{k} = {v}" for k, v in (g.counterexample or {}).items())
            lines.append(f"- line {g.line}, {g.text}: {g.status.upper()}" + (f" for {ce}" if ce else ""))
        return "These goals did not prove:\n" + "\n".join(lines)

    def render(self) -> str:
        out = []
        for e in self.errors:
            out.append(f"  ERROR    {e}")
        for g in self.goals:
            where = f"line {g.line}" if g.line else "contract"
            mark = {"proved": "proved", "failed": "FAILED", "unknown": "UNKNOWN"}.get(g.status, g.status)
            row = f"  {mark:<8} {where:<9} {g.text}"
            if g.counterexample:
                row += "\n           counterexample: " + ", ".join(f"{k} = {v}" for k, v in g.counterexample.items())
            out.append(row)
        if self.proved:
            out.append(f"  ACCEPTED, all {len(self.goals)} goals proved")
        elif self.errors:
            out.append("  REJECTED, the checker could not read the code")
        else:
            out.append(f"  REJECTED, {len(self.failed)} of {len(self.goals)} goals did not prove")
        return "\n".join(out)


# ---- the checker ------------------------------------------------------------

class Checker:
    def __init__(self, task, source: str):
        self.task = task
        self.source = source
        self.goals: list[Goal] = []
        self.params: dict[str, Val] = {}
        self.ret_ty = parse_type(task.returns)

    # -- entry point
    def run(self) -> Report:
        report = Report(task=self.task.name)
        try:
            fn = self._find_function()
            env = self._bind_params(fn)
            assumptions = [self._spec(r, extra={}) for r in self.task.requires]
            paths = self._block(fn.body, env, z3.BoolVal(True))
            for pc, _env, ret in paths:
                if ret is None:
                    raise CheckError(fn.lineno, "a path reaches the end of the function without a return")
            for clause in self.task.ensures:
                for pc, _env, ret in paths:
                    self.goals.append(Goal(
                        kind="ensures", line=0, text=f"ensures {clause}",
                        formula=self._spec(clause, extra={"result": ret}), path=pc, safety=False))
            report.goals = self._merge(self.goals)
            self._prove(report.goals, assumptions)
        except CheckError as e:
            report.errors.append(str(e))
        except SyntaxError as e:
            report.errors.append(f"line {e.lineno}: not valid Python ({e.msg})")
        return report

    def _find_function(self) -> ast.FunctionDef:
        tree = ast.parse(self.source)
        fns = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
        others = [n for n in tree.body if not isinstance(n, ast.FunctionDef)
                  and not (isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant))]
        if others:
            raise CheckError(others[0].lineno, "only one function, with nothing else around it")
        if len(fns) != 1 or fns[0].name != self.task.name:
            raise CheckError(1, f"expected exactly one function named {self.task.name}")
        return fns[0]

    def _bind_params(self, fn: ast.FunctionDef) -> dict:
        names = [a.arg for a in fn.args.args]
        expected = [p for p, _ in self.task.params]
        if names != expected or fn.args.vararg or fn.args.kwarg or fn.args.kwonlyargs:
            raise CheckError(fn.lineno, f"the parameters must be ({', '.join(expected)})")
        env = {}
        for name, tname in self.task.params:
            ty = parse_type(tname)
            if ty.kind == "int":
                v = Val(ty, z3.BitVec(name, ty.bits))
            elif ty.kind == "bool":
                v = Val(ty, z3.Bool(name))
            else:
                arr = z3.Array(name, z3.BitVecSort(64), z3.BitVecSort(ty.bits))
                v = Val(ty, (arr, z3.BitVec(f"len({name})", 64)))
            env[name] = v
            self.params[name] = v
        return env

    # -- statements. Each path is (path condition, variables, returned value or None).
    def _block(self, stmts, env, pc):
        paths = [(pc, dict(env), None)]
        for st in stmts:
            nxt = []
            for p, e, r in paths:
                if r is not None:
                    nxt.append((p, e, r))
                else:
                    nxt.extend(self._stmt(st, e, p))
            if len(nxt) > MAX_PATHS:
                raise CheckError(st.lineno, f"more than {MAX_PATHS} paths, split the function")
            paths = nxt
        return paths

    def _stmt(self, st, env, pc):
        if isinstance(st, ast.Expr) and isinstance(st.value, ast.Constant) and isinstance(st.value.value, str):
            return [(pc, env, None)]                      # docstring
        if isinstance(st, ast.Pass):
            return [(pc, env, None)]
        if isinstance(st, ast.Return):
            if st.value is None:
                raise CheckError(st.lineno, "return a value")
            v = self._coerce(self._expr(st.value, env, pc), self.ret_ty, st)
            if v.ty != self.ret_ty:
                raise CheckError(st.lineno, f"returns {v.ty}, the function returns {self.ret_ty}")
            return [(pc, env, v)]
        if isinstance(st, ast.AnnAssign) and isinstance(st.target, ast.Name) and st.value is not None:
            ty = parse_type(ast.unparse(st.annotation))
            v = self._coerce(self._expr(st.value, env, pc), ty, st)
            if v.ty != ty:
                raise CheckError(st.lineno, f"{st.target.id} is declared {ty} but the value is {v.ty}")
            env = dict(env)
            env[st.target.id] = v
            return [(pc, env, None)]
        if isinstance(st, ast.Assign) and len(st.targets) == 1 and isinstance(st.targets[0], ast.Name):
            name = st.targets[0].id
            v = self._expr(st.value, env, pc)
            if isinstance(v, Lit):
                if name not in env:
                    raise CheckError(st.lineno, f"give {name} a type, for example `{name}: u32 = {v.value}`")
                v = self._coerce(v, env[name].ty, st)
            env = dict(env)
            env[name] = v
            return [(pc, env, None)]
        if isinstance(st, ast.AugAssign) and isinstance(st.target, ast.Name):
            fake = ast.BinOp(left=ast.Name(st.target.id, ast.Load()), op=st.op, right=st.value)
            ast.copy_location(fake, st)
            ast.copy_location(fake.left, st)
            v = self._expr(fake, env, pc, seg=f"{st.target.id} {self._op_text(st.op)} {self._seg(st.value)}")
            env = dict(env)
            env[st.target.id] = v
            return [(pc, env, None)]
        if isinstance(st, ast.If):
            cond = self._bool(self._expr(st.test, env, pc), st.test)
            yes = self._block(st.body, env, z3.And(pc, cond))
            no = self._block(st.orelse, env, z3.And(pc, z3.Not(cond))) if st.orelse else [(z3.And(pc, z3.Not(cond)), env, None)]
            return yes + no
        if isinstance(st, ast.Assert):
            # Like Rattle's prove!, a fact stated in the body. It becomes a goal,
            # and the code after it may use it.
            cond = self._bool(self._expr(st.test, env, pc), st.test)
            self._goal("assert", st, f"assert {self._seg(st.test)}", cond, pc)
            return [(pc, env, None)]
        if isinstance(st, (ast.For, ast.While)):
            raise CheckError(st.lineno, "loops need an invariant, and this checker has no way to state one. "
                             "Rattle asks for one in proofs/Invariants.antt. Write the function without a loop")
        raise CheckError(st.lineno, f"`{ast.unparse(st).splitlines()[0]}` is not supported")

    # -- expressions in the code, as machine integers
    def _expr(self, node, env, pc, seg=None):
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool):
                return Val(BOOL, z3.BoolVal(node.value))
            if isinstance(node.value, int):
                return Lit(node.value)
            raise CheckError(node.lineno, f"only integers and booleans, not {node.value!r}")
        if isinstance(node, ast.Name):
            if node.id not in env:
                raise CheckError(node.lineno, f"unknown name {node.id}")
            return env[node.id]
        if isinstance(node, ast.BinOp):
            return self._binop(node, env, pc, seg or self._seg(node))
        if isinstance(node, ast.UnaryOp):
            v = self._expr(node.operand, env, pc)
            if isinstance(node.op, ast.Not):
                return Val(BOOL, z3.Not(self._bool(v, node)))
            if isinstance(node.op, ast.Invert):
                v = self._need_int(v, node)
                return Val(v.ty, ~v.expr)
            raise CheckError(node.lineno, "unsigned values can't be negated")
        if isinstance(node, ast.BoolOp):
            # Short-circuit, as in Python and Rust. The right side is only
            # evaluated, and its goals only apply, when the left side allows it.
            acc = self._bool(self._expr(node.values[0], env, pc), node)
            for right in node.values[1:]:
                if isinstance(node.op, ast.And):
                    r = self._bool(self._expr(right, env, z3.And(pc, acc)), right)
                    acc = z3.And(acc, r)
                else:
                    r = self._bool(self._expr(right, env, z3.And(pc, z3.Not(acc))), right)
                    acc = z3.Or(acc, r)
            return Val(BOOL, acc)
        if isinstance(node, ast.Compare):
            return self._compare(node, env, pc)
        if isinstance(node, ast.IfExp):
            cond = self._bool(self._expr(node.test, env, pc), node.test)
            a = self._expr(node.body, env, z3.And(pc, cond))
            b = self._expr(node.orelse, env, z3.And(pc, z3.Not(cond)))
            a, b = self._unify(a, b, node)
            return Val(a.ty, z3.If(cond, a.expr, b.expr))
        if isinstance(node, ast.Subscript):
            xs = self._expr(node.value, env, pc)
            if not isinstance(xs, Val) or xs.ty.kind != "list":
                raise CheckError(node.lineno, "only lists can be indexed")
            i = self._coerce(self._expr(node.slice, env, pc), USIZE, node)
            if i.ty != USIZE:
                raise CheckError(node.lineno, f"an index must be usize, not {i.ty}. Cast it, for example usize(i)")
            arr, length = xs.expr
            self._goal("bounds", node, f"{self._seg(node)}, the index is in bounds", z3.ULT(i.expr, length), pc)
            return Val(item_type(xs.ty), z3.Select(arr, i.expr))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
            return self._call(node, env, pc)
        raise CheckError(getattr(node, "lineno", 0), f"`{ast.unparse(node)}` is not supported")

    def _call(self, node, env, pc):
        name, args = node.func.id, node.args
        if name in ("min", "max") and len(args) == 2:
            a, b = self._unify(self._expr(args[0], env, pc), self._expr(args[1], env, pc), node)
            self._need_int(a, node)
            pick = z3.ULT(a.expr, b.expr) if name == "min" else z3.UGT(a.expr, b.expr)
            return Val(a.ty, z3.If(pick, a.expr, b.expr))
        if name == "len" and len(args) == 1:
            xs = self._expr(args[0], env, pc)
            if not isinstance(xs, Val) or xs.ty.kind != "list":
                raise CheckError(node.lineno, "len() takes a list")
            return Val(USIZE, xs.expr[1])
        if name in WIDTHS and len(args) == 1:
            # A cast, like `x as u64` in Rust. Widening is free, narrowing needs a proof.
            to = parse_type(name)
            v = self._expr(args[0], env, pc)
            if isinstance(v, Lit):
                return self._coerce(v, to, node)
            v = self._need_int(v, node)
            if to.bits >= v.ty.bits:
                return Val(to, z3.ZeroExt(to.bits - v.ty.bits, v.expr))
            fits = z3.ULT(v.expr, z3.BitVecVal(1 << to.bits, v.ty.bits))
            self._goal("cast", node, f"{self._seg(node)}, the value fits in {to}", fits, pc)
            return Val(to, z3.Extract(to.bits - 1, 0, v.expr))
        raise CheckError(node.lineno, f"calls to {name}() are not supported, only min, max, len and casts")

    def _binop(self, node, env, pc, seg):
        op = node.op
        a = self._expr(node.left, env, pc)
        b = self._expr(node.right, env, pc)
        if isinstance(a, Lit) and isinstance(b, Lit):
            return Lit(_fold(op, a.value, b.value, node))
        if isinstance(op, (ast.LShift, ast.RShift)):
            a = self._need_int(a, node)
            if isinstance(b, Lit):
                if not 0 <= b.value < (1 << 64):
                    raise CheckError(node.lineno, "the shift amount is out of range")
                b = Val(parse_type("u64"), z3.BitVecVal(b.value, 64))
            b = self._need_int(b, node)
            amount = _resize(b.expr, b.ty.bits, a.ty.bits)
            in_range = z3.ULT(z3.ZeroExt(64, b.expr), z3.BitVecVal(a.ty.bits, b.ty.bits + 64))
            self._goal("shift", node, f"{seg}, the shift is less than {a.ty.bits}", in_range, pc)
            return Val(a.ty, a.expr << amount if isinstance(op, ast.LShift) else z3.LShR(a.expr, amount))
        a, b = self._unify(a, b, node)
        self._need_int(a, node)
        x, y, ty = a.expr, b.expr, a.ty
        if isinstance(op, ast.Add):
            self._goal("overflow", node, f"{seg} does not overflow {ty}", z3.BVAddNoOverflow(x, y, False), pc)
            return Val(ty, x + y)
        if isinstance(op, ast.Sub):
            self._goal("underflow", node, f"{seg} does not go below zero", z3.UGE(x, y), pc)
            return Val(ty, x - y)
        if isinstance(op, ast.Mult):
            self._goal("overflow", node, f"{seg} does not overflow {ty}", z3.BVMulNoOverflow(x, y, False), pc)
            return Val(ty, x * y)
        if isinstance(op, (ast.FloorDiv, ast.Mod)):
            self._goal("division", node, f"{seg}, the divisor is not zero", y != 0, pc)
            return Val(ty, z3.UDiv(x, y) if isinstance(op, ast.FloorDiv) else z3.URem(x, y))
        if isinstance(op, ast.BitAnd):
            return Val(ty, x & y)
        if isinstance(op, ast.BitOr):
            return Val(ty, x | y)
        if isinstance(op, ast.BitXor):
            return Val(ty, x ^ y)
        raise CheckError(node.lineno, f"the operator in `{seg}` is not supported")

    def _compare(self, node, env, pc):
        ops = {ast.Lt: z3.ULT, ast.LtE: z3.ULE, ast.Gt: z3.UGT, ast.GtE: z3.UGE}
        parts = []
        left = self._expr(node.left, env, pc)
        for op, right_node in zip(node.ops, node.comparators):
            right = self._expr(right_node, env, pc)
            a, b = self._unify(left, right, node)
            if isinstance(op, (ast.Eq, ast.NotEq)):
                parts.append(a.expr == b.expr if isinstance(op, ast.Eq) else a.expr != b.expr)
            elif type(op) in ops:
                self._need_int(a, node)
                parts.append(ops[type(op)](a.expr, b.expr))
            else:
                raise CheckError(node.lineno, "only == != < <= > >= comparisons")
            left = right
        return Val(BOOL, z3.And(*parts) if len(parts) > 1 else parts[0])

    # -- helpers for the code side
    def _unify(self, a, b, node):
        if isinstance(a, Lit) and isinstance(b, Lit):
            raise CheckError(node.lineno, "give one side a type")
        if isinstance(a, Lit):
            a = self._coerce(a, b.ty, node)
        if isinstance(b, Lit):
            b = self._coerce(b, a.ty, node)
        if a.ty != b.ty:
            raise CheckError(node.lineno, f"`{self._seg(node)}` mixes {a.ty} and {b.ty}. Cast one side, for example u64(x)")
        return a, b

    def _coerce(self, v, ty, node):
        if not isinstance(v, Lit):
            return v
        if ty.kind != "int":
            raise CheckError(node.lineno, f"{v.value} is not a {ty}")
        if not 0 <= v.value < (1 << ty.bits):
            raise CheckError(node.lineno, f"{v.value} does not fit in {ty}")
        return Val(ty, z3.BitVecVal(v.value, ty.bits))

    def _need_int(self, v, node):
        if isinstance(v, Lit) or v.ty.kind != "int":
            raise CheckError(node.lineno, f"`{self._seg(node)}` needs an integer")
        return v

    def _bool(self, v, node):
        if isinstance(v, Lit) or v.ty.kind != "bool":
            raise CheckError(node.lineno, f"`{self._seg(node)}` needs a bool, write a comparison such as x != 0")
        return v.expr

    def _goal(self, kind, node, text, formula, pc):
        self.goals.append(Goal(kind=kind, line=node.lineno, text=text, formula=formula, path=pc))

    def _seg(self, node):
        return ast.get_source_segment(self.source, node) or ast.unparse(node)

    @staticmethod
    def _op_text(op):
        return {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.FloorDiv: "//", ast.Mod: "%",
                ast.LShift: "<<", ast.RShift: ">>", ast.BitAnd: "&", ast.BitOr: "|", ast.BitXor: "^"}.get(type(op), "?")

    # -- the contract side, as mathematical integers (no overflow)
    def _spec(self, text, extra):
        names = {}
        for name, v in {**self.params, **extra}.items():
            names[name] = _to_math(v)
        try:
            tree = ast.parse(text, mode="eval")
        except SyntaxError as e:
            raise CheckError(0, f"contract `{text}` is not valid: {e.msg}")
        return _math(tree.body, names, text)

    # -- proving
    @staticmethod
    def _merge(goals):
        """One goal per place in the code. A line reached on several paths, or an
        ensures clause checked at several returns, becomes one goal that must hold
        on every path that reaches it."""
        out, merged = [], {}
        for g in goals:
            key = (g.kind, g.line, g.text)
            part = z3.Implies(g.path, g.formula)
            if key in merged:
                merged[key].formula = z3.And(merged[key].formula, part)
            else:
                m = Goal(kind=g.kind, line=g.line, text=g.text, formula=part,
                         path=z3.BoolVal(True), safety=g.safety)
                merged[key] = m
                out.append(m)
        return out

    def _prove(self, goals, assumptions):
        for i, g in enumerate(goals):
            s = z3.Solver()
            s.set("timeout", SOLVER_TIMEOUT_MS)
            s.add(*assumptions)
            # A goal may assume the safety goals before it. If one of those
            # fails, the program is rejected anyway, so this only stops one
            # bug from showing up as several failed goals.
            for prev in goals[:i]:
                if prev.safety:
                    s.add(z3.Implies(prev.path, prev.formula))
            s.add(g.path, z3.Not(g.formula))
            result = s.check()
            if result == z3.unsat:
                g.status = "proved"
            elif result == z3.sat:
                g.status = "failed"
                g.counterexample = self._counterexample(self._smallest(s))
            else:
                g.status = "unknown"

    def _smallest(self, solver):
        """The smallest failing input, so a counterexample is easy to read and
        the same on every run. Falls back to any failing input."""
        opt = z3.Optimize()
        opt.set("timeout", SOLVER_TIMEOUT_MS)
        opt.add(*solver.assertions())
        for v in self.params.values():
            if v.ty.kind == "int":
                opt.minimize(v.expr)
            elif v.ty.kind == "list":
                opt.minimize(v.expr[1])
        if opt.check() == z3.sat:
            return opt.model()
        solver.check()
        return solver.model()

    def _counterexample(self, model):
        out = {}
        for name, v in self.params.items():
            if v.ty.kind == "int":
                out[name] = model.eval(v.expr, model_completion=True).as_long()
            elif v.ty.kind == "bool":
                out[name] = z3.is_true(model.eval(v.expr, model_completion=True))
            else:
                arr, length = v.expr
                n = model.eval(length, model_completion=True).as_long()
                shown = [model.eval(z3.Select(arr, z3.BitVecVal(k, 64)), model_completion=True).as_long()
                         for k in range(min(n, 6))]
                out[f"len({name})"] = n
                out[name] = "[" + ", ".join(map(str, shown)) + (", ...]" if n > 6 else "]")
        return out


# ---- contracts as mathematics ----------------------------------------------

@dataclass
class MathList:
    array: object
    length: object      # a whole number


def _widen(expr, bits):
    return z3.ZeroExt(MATH_BITS - bits, expr)


def _to_math(v: Val):
    if v.ty.kind == "int":
        return _widen(v.expr, v.ty.bits)
    if v.ty.kind == "bool":
        return v.expr
    arr, length = v.expr
    return MathList(arr, _widen(length, 64))


def _floor_div(a, b):
    """Python's // rounds down. Z3's signed division rounds toward zero, so fix the
    result when the signs differ and there is a remainder."""
    q = a / b
    return z3.If(z3.And(z3.SRem(a, b) != 0, (a < 0) != (b < 0)), q - 1, q)


def _floor_mod(a, b):
    return a - b * _floor_div(a, b)


def _math(node, names, text):
    """Evaluate a contract. Numbers here are whole numbers with no upper limit,
    so `a + b` in a contract never overflows, the way `+` on ℕ never does in AnTT."""
    rec = lambda n: _math(n, names, text)
    if isinstance(node, ast.Constant) and isinstance(node.value, (bool, int)):
        return z3.BoolVal(node.value) if isinstance(node.value, bool) else z3.BitVecVal(node.value, MATH_BITS)
    if isinstance(node, ast.Name):
        if node.id in names:
            return names[node.id]
        raise CheckError(0, f"contract `{text}` uses an unknown name {node.id}")
    if isinstance(node, ast.BinOp):
        a, b = rec(node.left), rec(node.right)
        ops = {ast.Add: lambda: a + b, ast.Sub: lambda: a - b, ast.Mult: lambda: a * b,
               ast.FloorDiv: lambda: _floor_div(a, b), ast.Mod: lambda: _floor_mod(a, b)}
        if type(node.op) in ops:
            return ops[type(node.op)]()
    if isinstance(node, ast.UnaryOp):
        v = rec(node.operand)
        if isinstance(node.op, ast.Not):
            return z3.Not(v)
        if isinstance(node.op, ast.USub):
            return -v
    if isinstance(node, ast.BoolOp):
        vals = [rec(v) for v in node.values]
        return z3.And(*vals) if isinstance(node.op, ast.And) else z3.Or(*vals)
    if isinstance(node, ast.Compare):
        parts, left = [], rec(node.left)
        for op, rn in zip(node.ops, node.comparators):
            right = rec(rn)
            parts.append({ast.Eq: lambda: left == right, ast.NotEq: lambda: left != right,
                          ast.Lt: lambda: left < right, ast.LtE: lambda: left <= right,
                          ast.Gt: lambda: left > right, ast.GtE: lambda: left >= right}[type(op)]())
            left = right
        return z3.And(*parts) if len(parts) > 1 else parts[0]
    if isinstance(node, ast.IfExp):
        return z3.If(rec(node.test), rec(node.body), rec(node.orelse))
    if isinstance(node, ast.Subscript):
        xs = rec(node.value)
        i = rec(node.slice)
        bits = xs.array.range().size()
        return _widen(z3.Select(xs.array, z3.Extract(63, 0, i)), bits)
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        args = [rec(a) for a in node.args]
        name = node.func.id
        if name == "len":
            return args[0].length
        if name == "abs":
            return z3.If(args[0] < 0, -args[0], args[0])
        if name in ("min", "max"):
            a, b = args
            return z3.If(a < b, a, b) if name == "min" else z3.If(a > b, a, b)
        if name in specs.HELPERS:
            return specs.HELPERS[name](*args)
    raise CheckError(0, f"contract `{text}` uses `{ast.unparse(node)}`, which contracts don't support")


def _fold(op, a, b, node):
    """Work out an expression made only of literals, such as 2 ** 8 - 1 written as 255."""
    table = {ast.Add: lambda: a + b, ast.Sub: lambda: a - b, ast.Mult: lambda: a * b,
             ast.FloorDiv: lambda: a // b, ast.Mod: lambda: a % b, ast.LShift: lambda: a << b,
             ast.RShift: lambda: a >> b, ast.BitAnd: lambda: a & b, ast.BitOr: lambda: a | b,
             ast.BitXor: lambda: a ^ b}
    if type(op) not in table:
        raise CheckError(node.lineno, "this operator is not supported")
    try:
        return table[type(op)]()
    except (ZeroDivisionError, ValueError):
        raise CheckError(node.lineno, "this constant expression has no value")


def _resize(expr, from_bits, to_bits):
    if from_bits == to_bits:
        return expr
    if from_bits < to_bits:
        return z3.ZeroExt(to_bits - from_bits, expr)
    return z3.Extract(to_bits - 1, 0, expr)


def check(task, source: str) -> Report:
    """Check one candidate function against a task's contract."""
    return Checker(task, source).run()
