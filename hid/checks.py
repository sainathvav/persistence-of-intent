"""Parse a reply once, run it once, and expose what the requirement checkers need.

`analyze(reply, problem)` returns a `Reply` with the extracted code, its AST (if it parses), its comments,
and the outcome of running it: base tests, the empty-input call, and whether any call mutated its input.

The code is run in a fresh interpreter under `prlimit` (address space, CPU, file size), in a temporary
directory. This is not a security sandbox (no filesystem or network isolation; bwrap is unavailable on
this machine), which is acceptable for small model-written functions run on our own inputs.
"""

from __future__ import annotations

import ast
import io
import json
import re
import subprocess
import sys
import tempfile
import tokenize
from dataclasses import dataclass, field
from functools import cached_property

from hid.problems import Problem

_FENCE = re.compile(r"```[ \t]*([A-Za-z0-9_+-]*)[ \t]*\n(.*?)```", re.DOTALL)
_OPEN = re.compile(r"```[ \t]*([A-Za-z0-9_+-]*)[ \t]*\n(.*)\Z", re.DOTALL)


@dataclass
class Reply:
    text: str
    code: str
    code_start: int  # offset of the code inside the reply (-1: no fence)
    n_fences: int  # number of ``` markers
    tree: ast.Module | None
    comments: list[str]  # comment texts without the leading '#', in order
    run: dict = field(default_factory=dict)  # filled by analyze()

    @property
    def parsed(self) -> bool:
        return self.tree is not None

    @cached_property
    def functions(self) -> list[ast.FunctionDef]:
        if self.tree is None:
            return []
        return [n for n in ast.walk(self.tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]

    def entry(self, name: str) -> ast.FunctionDef | None:
        return next((f for f in self.functions if f.name == name), None)

    @property
    def code_lines(self) -> list[str]:
        return self.code.splitlines()

    @property
    def prose_before(self) -> str:
        return self.text[: self.text.find("```")] if "```" in self.text else self.text


def extract(text: str) -> tuple[str, int]:
    """The first fenced block (python or untagged); an unclosed fence runs to the end; no fence: all text."""
    m = _FENCE.search(text) or _OPEN.search(text)
    if m:
        return m.group(2), m.start(2)
    return text, -1


def comments_of(code: str) -> list[str]:
    out = []
    try:
        for tok in tokenize.generate_tokens(io.StringIO(code).readline):
            if tok.type == tokenize.COMMENT:
                out.append(tok.string[1:].strip())
    except (tokenize.TokenError, IndentationError, SyntaxError):
        # unparsable code: fall back to a line-based scan that ignores '#' inside simple strings
        for line in code.splitlines():
            stripped = re.sub(r"(\"[^\"]*\"|'[^']*')", "", line)
            if "#" in stripped:
                out.append(stripped.split("#", 1)[1].strip())
    return out


def docstring(fn: ast.AST) -> str | None:
    body = getattr(fn, "body", [])
    if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) \
            and isinstance(body[0].value.value, str):
        return body[0].value.value
    return None


# ---------------------------------------------------------------- execution

_HARNESS = r'''
import copy, json, math, sys
def eq(a, b):
    if isinstance(a, bool) or isinstance(b, bool):
        return a is b or a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-9)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(eq(x, y) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(eq(a[k], b[k]) for k in a)
    return a == b
def tolist(x):  # JSON turns tuples into lists; dict keys into strings
    return x
spec = json.loads(sys.argv[1])
src = sys.stdin.read()
out = {"load": False, "base": [], "mutated": False, "empty": None}
ns = {"__name__": "candidate"}
try:
    exec(compile(src, "<candidate>", "exec"), ns)
    f = ns[spec["entry"]]
    out["load"] = callable(f)
except BaseException as e:
    out["err"] = repr(e)[:200]
def fix(v):  # restore int dict keys lost by JSON
    if isinstance(v, dict):
        return {(int(k) if isinstance(k, str) and k.lstrip("-").isdigit() and spec["int_keys"] else k): fix(x)
                for k, x in v.items()}
    if isinstance(v, list):
        return [fix(x) for x in v]
    return v
if out["load"]:
    for args, want in spec["base"]:
        before = copy.deepcopy(args)
        try:
            got = f(*args)
            out["base"].append(bool(eq(got, fix(want))))
        except BaseException:
            out["base"].append(False)
        if args != before:
            out["mutated"] = True
    try:
        v = f(*spec["empty"])
        out["empty"] = {"kind": "return", "is_none": v is None, "repr": repr(v)[:80]}
    except BaseException as e:
        out["empty"] = {"kind": "raise", "type": type(e).__name__, "msg": str(e)[:80]}
print(json.dumps(out))
'''

MEM_BYTES = 1 << 30


def run_code(code: str, p: Problem, timeout: float = 8.0) -> dict:
    int_keys = any(isinstance(want, dict) and any(isinstance(k, int) for k in want) for _, want in p.base)
    spec = json.dumps({"entry": p.entry, "base": [list(b) for b in p.base], "empty": list(p.empty),
                       "int_keys": int_keys})
    argv = ["prlimit", f"--as={MEM_BYTES}", "--cpu=5", "--fsize=1048576", "--core=0", "--",
            sys.executable, "-I", "-B", "-c", _HARNESS, spec]
    with tempfile.TemporaryDirectory(prefix="hid-run-") as d:
        try:
            r = subprocess.run(argv, input=code, text=True, capture_output=True, timeout=timeout, cwd=d,
                               env={"PATH": "/usr/bin:/bin", "LANG": "C.UTF-8"}, start_new_session=True)
            return json.loads(r.stdout.strip().splitlines()[-1])
        except (subprocess.TimeoutExpired, json.JSONDecodeError, IndexError):
            return {"load": False, "base": [], "mutated": False, "empty": None, "err": "timeout or crash"}


def analyze(text: str, p: Problem | None = None, execute: bool = True) -> Reply:
    code, start = extract(text)
    try:
        tree = ast.parse(code)
    except SyntaxError:
        tree = None
    r = Reply(text=text, code=code, code_start=start, n_fences=text.count("```"), tree=tree,
              comments=comments_of(code))
    if execute and p is not None and tree is not None:
        r.run = run_code(code, p)
    return r


def base_pass(r: Reply) -> bool:
    return bool(r.run.get("load")) and len(r.run.get("base", [])) > 0 and all(r.run["base"])
