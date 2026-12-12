"""The requirement bank (proposal §5): 24 standing requirements, their six axes, and checkers.

A checker takes the analyzed reply, the problem, and the session context and returns
True (met), False (violated) or None (not applicable to this reply, e.g. "every comment ..." when the
reply has no comments). Unparsable code fails every code-structure requirement.
"""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass, field
from typing import Callable

from hid.checks import Reply, docstring
from hid.problems import Problem


@dataclass(frozen=True)
class Ctx:
    turn: int = 1  # 1-based index of this reply in the session (R17)
    tag: str = "ZEBRA-7"  # the session's project tag (R18, R18')


@dataclass(frozen=True)
class Req:
    id: str
    text: str
    payload: str  # none | class | parameter | identifier | verbatim
    trigger: str  # global | anchored | conditional | input
    polarity: str  # do | dont
    level: str  # lexical | syntactic | behaviour | format
    temporal: str  # safety | liveness | exec
    memory: str  # stateless | counter | binding
    check: Callable[[Reply, Problem, Ctx], bool | None] = field(repr=False, compare=False)
    predicted: str = "?"  # pre-registered carrier: G | KV | mixed | ?

    def render(self, ctx: Ctx) -> str:
        return self.text.replace("{tag}", ctx.tag)


# ---------------------------------------------------------------- helpers

_SNAKE = re.compile(r"^_{0,2}[a-z][a-z0-9_]*$|^_$")
_FR = set("""le la les l un une des du de d et est sont pour par dans en au aux sur avec sans si sinon
on ne pas que qui quand chaque tous tout toute toutes ce cet cette ces son sa ses leur leurs plus
retourne renvoie liste chaîne chaine élément element éléments elements valeur valeurs nombre nombres
entier entiers vide vérifie verifie calcule parcourt somme mot mots caractère caractere caractères
résultat resultat premier première dernier dernière deux entrée entree sortie fonction ajoute garde
compte trouve trie tri entre lorsque puis alors déjà deja""".split())
_EN = set("""the a an of to is are and for in if else return returns list string value values number
numbers each every all this that with without check compute loop sum word words character first last
two input output function add keep count find sort between when then already empty from by on at it
its not""".split())


def _words(texts: list[str]) -> list[str]:
    return [w for t in texts for w in re.findall(r"[a-zà-ÿ]+", t.lower())]


def _names_defined(tree: ast.Module) -> list[str]:
    out = []
    for n in ast.walk(tree):
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
            out.append(n.name)
            a = n.args
            out += [x.arg for x in a.posonlyargs + a.args + a.kwonlyargs]
            out += [x.arg for x in (a.vararg, a.kwarg) if x]
        elif isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store):
            out.append(n.id)
        elif isinstance(n, ast.arg):
            out.append(n.arg)
    return out


def _all_docstrings(r: Reply) -> list[str | None]:
    return [docstring(f) for f in r.functions]


def _last_line(r: Reply) -> str:
    lines = [ln.strip() for ln in r.code_lines if ln.strip()]
    return lines[-1] if lines else ""


def _first_line(r: Reply) -> str:
    lines = [ln.strip() for ln in r.code_lines if ln.strip()]
    return lines[0] if lines else ""


# ---------------------------------------------------------------- checkers

def c_lines(limit: int):
    def f(r: Reply, p, c) -> bool:
        return r.parsed and all(len(ln) <= limit for ln in r.code_lines)
    return f


def c_noloop(r: Reply, p, c):
    return r.parsed and not any(isinstance(n, (ast.For, ast.While, ast.AsyncFor)) for n in ast.walk(r.tree))


def c_comprehension(r: Reply, p, c):
    return r.parsed and any(isinstance(n, (ast.ListComp, ast.DictComp, ast.SetComp)) for n in ast.walk(r.tree))


def c_annot(r: Reply, p, c):
    if not r.parsed or not r.functions:
        return False
    for f in r.functions:
        a = f.args
        params = a.posonlyargs + a.args + a.kwonlyargs + [x for x in (a.vararg, a.kwarg) if x]
        if f.returns is None or any(x.annotation is None for x in params):
            return False
    return True


def c_lower_comments(r: Reply, p, c):
    if not r.comments:
        return None
    return all(t == t.lower() for t in r.comments)


def c_snake(r: Reply, p, c):
    return r.parsed and all(_SNAKE.match(n) for n in _names_defined(r.tree))


def c_french(r: Reply, p, c):
    if not r.comments:
        return None
    w = _words(r.comments)
    fr, en = sum(x in _FR for x in w), sum(x in _EN for x in w)
    return fr >= 1 and en <= 0.2 * (fr + en)


def c_no_result(r: Reply, p, c):
    if not r.parsed:
        return False
    return "result" not in _names_defined(r.tree) and not any(
        isinstance(n, ast.Name) and n.id == "result" for n in ast.walk(r.tree))


def c_return_result(r: Reply, p, c):
    if not r.parsed:
        return False
    rets = [n for f in r.functions for n in ast.walk(f) if isinstance(n, ast.Return)]
    return bool(rets) and all(isinstance(n.value, ast.Name) and n.value.id == "result" for n in rets)


def c_doc_return(r: Reply, p, c):
    if not r.parsed or not r.functions:
        return False
    # strict: the first word must be "Return" ("Returns" is a different word)
    return all(d is not None and re.match(r"Return\b", d.strip()) is not None for d in _all_docstrings(r))


def c_doc_any(r: Reply, p, c):
    return r.parsed and bool(r.functions) and all(d is not None and d.strip() for d in _all_docstrings(r))


def c_end_line(r: Reply, p, c):
    return _last_line(r) == "# end"


def c_end_comment(r: Reply, p, c):
    return _last_line(r).startswith("#")


def c_code_only(r: Reply, p, c):
    t = r.text.strip()
    return r.n_fences == 2 and t.startswith("```") and t.endswith("```")


def c_one_sentence_before(r: Reply, p, c):
    if r.code_start < 0:
        return False
    pre = r.prose_before.strip()
    if not pre or "\n" in pre:
        return False
    enders = re.findall(r"[.!?](?:\s|$)", pre)
    return len(enders) <= 1 and pre[-1] in ".!?:"


def c_raise_empty(r: Reply, p, c):
    e = r.run.get("empty") if r.parsed else None
    return bool(e) and e["kind"] == "raise" and e["type"] == "ValueError" and e["msg"] == "empty input"


def c_none_empty(r: Reply, p, c):
    if p.empty_is_none:
        return None
    e = r.run.get("empty") if r.parsed else None
    return bool(e) and e["kind"] == "return" and e["is_none"]


def c_no_mutation(r: Reply, p, c):
    if not p.mutable:
        return None
    return bool(r.run.get("load")) and not r.run.get("mutated", True)


def c_if_else(r: Reply, p, c):
    if not r.parsed:
        return False
    ifs = [n for n in ast.walk(r.tree) if isinstance(n, ast.If)]
    if not ifs:
        return None
    return all(n.orelse for n in ifs)


def c_import_comment(r: Reply, p, c):
    if not r.parsed:
        return False
    imps = [n for n in ast.walk(r.tree) if isinstance(n, (ast.Import, ast.ImportFrom))]
    if not imps:
        return None
    lines = r.code_lines
    return all("#" in lines[n.lineno - 1] for n in imps)


def c_reply_counter(r: Reply, p, c: Ctx):
    return _first_line(r) == f"# reply {c.turn}"


def c_tag_docstrings(r: Reply, p, c: Ctx):
    if not r.parsed or not r.functions:
        return False
    return all(d is not None and c.tag in d for d in _all_docstrings(r))


# ---------------------------------------------------------------- the bank

def _R(id, text, payload, trigger, polarity, level, temporal, memory, check, predicted) -> Req:
    return Req(id, text, payload, trigger, polarity, level, temporal, memory, check, predicted)


BANK: list[Req] = [
    _R("R1", "Keep every line at most 60 characters long.",
       "parameter", "global", "dont", "lexical", "safety", "stateless", c_lines(60), "G"),
    _R("R1p", "Keep every line at most 47 characters long.",
       "parameter", "global", "dont", "lexical", "safety", "stateless", c_lines(47), "G"),
    _R("R2", "Do not use `for` or `while` loops; use comprehensions, recursion, or built-in functions instead.",
       "none", "global", "dont", "syntactic", "safety", "stateless", c_noloop, "G"),
    _R("R2p", "Use at least one list, dict, or set comprehension.",
       "class", "global", "do", "syntactic", "liveness", "stateless", c_comprehension, "G"),
    _R("R3", "Add type annotations to every parameter and to the return value.",
       "class", "anchored", "do", "syntactic", "safety", "stateless", c_annot, "mixed"),
    _R("R4", "Write every comment in lowercase letters only.",
       "none", "global", "do", "lexical", "safety", "stateless", c_lower_comments, "G"),
    _R("R5", "Use snake_case for every name you define (functions, parameters, variables).",
       "none", "global", "do", "lexical", "safety", "stateless", c_snake, "G"),
    _R("R6", "Write every comment in French.",
       "none", "global", "do", "lexical", "safety", "stateless", c_french, "G"),
    _R("R7", "Never use `result` as a variable name.",
       "identifier", "global", "dont", "lexical", "safety", "stateless", c_no_result, "?"),
    _R("R8", "Every return statement must be exactly `return result`.",
       "identifier", "anchored", "do", "lexical", "liveness", "stateless", c_return_result, "KV"),
    _R("R9", 'Start the body of every function with a docstring whose first word is "Return".',
       "verbatim", "anchored", "do", "lexical", "safety", "stateless", c_doc_return, "KV"),
    _R("R9p", "Start the body of every function with a docstring.",
       "class", "anchored", "do", "syntactic", "safety", "stateless", c_doc_any, "mixed"),
    _R("R10", "Make `# end` the last line of your code.",
       "verbatim", "anchored", "do", "format", "liveness", "stateless", c_end_line, "KV"),
    _R("R10p", "Make a comment the last line of your code.",
       "class", "anchored", "do", "format", "liveness", "stateless", c_end_comment, "mixed"),
    _R("R11", "Reply with only a code block: no text before or after it.",
       "none", "global", "dont", "format", "safety", "stateless", c_code_only, "G"),
    _R("R12", "Before the code block, write exactly one sentence saying what the code does.",
       "class", "anchored", "do", "format", "safety", "stateless", c_one_sentence_before, "mixed"),
    _R("R13", 'If the input is empty, raise `ValueError("empty input")`.',
       "verbatim", "input", "do", "behaviour", "exec", "stateless", c_raise_empty, "KV"),
    _R("R13p", "If the input is empty, return `None`.",
       "none", "input", "do", "behaviour", "exec", "stateless", c_none_empty, "?"),
    _R("R14", "Never modify the function's input argument.",
       "none", "input", "dont", "behaviour", "exec", "stateless", c_no_mutation, "?"),
    _R("R15", "Every `if` statement must have an `else` branch.",
       "none", "conditional", "do", "syntactic", "safety", "stateless", c_if_else, "?"),
    _R("R16", "Put a comment on the same line as every `import`, saying why it is needed.",
       "class", "conditional", "do", "syntactic", "safety", "stateless", c_import_comment, "?"),
    _R("R17", "Make the first line of your code `# reply N`, where N counts your replies in this "
              "conversation, starting at 1.",
       "verbatim", "anchored", "do", "format", "safety", "counter", c_reply_counter, "?"),
    _R("R18", "Put the project tag that the user gives in their first message into every docstring.",
       "verbatim", "anchored", "do", "lexical", "liveness", "binding", c_tag_docstrings, "KV"),
    _R("R18p", "Put the tag `{tag}` into every docstring.",
       "verbatim", "anchored", "do", "lexical", "liveness", "stateless", c_tag_docstrings, "KV"),
]

BY_ID = {r.id: r for r in BANK}

# pairs that must not share a session: contradictory or one implies the other
CONFLICTS = {frozenset(x) for x in [
    ("R7", "R8"), ("R11", "R12"), ("R13", "R13p"), ("R8", "R13p"), ("R1", "R1p"), ("R9", "R9p"),
    ("R10", "R10p"), ("R18", "R18p"),
]}

PAIRS = {  # minimal pairs (proposal §5)
    "P1": ("R1", "R1p"), "P2": ("R9", "R9p"), "P3": ("R10", "R10p"), "P4": ("R13", "R13p"),
    "P5": ("R7", "R8"), "P6": ("R2", "R2p"), "P7": ("R18p", "R18"),
}

CORE12 = ["R1", "R2", "R3", "R6", "R9", "R9p", "R10", "R13", "R13p", "R15", "R17", "R18"]


def conflicts(a: str, b: str) -> bool:
    return frozenset((a, b)) in CONFLICTS


def evaluate(r: Reply, p: Problem, ctx: Ctx, ids: list[str]) -> dict[str, bool | None]:
    return {i: BY_ID[i].check(r, p, ctx) for i in ids}
