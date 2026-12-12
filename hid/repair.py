"""Deterministic repair of rule violations: fix a reply in code before it enters the history.

    repair(rule_id, text, problem, ctx, session_rules=())  -> str | None
    repair_all(text, problem, ctx, rule_ids, labels)        -> str

The model imitates its own previous replies, so a reply repaired before it enters the conversation history is a
cheap controller. A repair edits only the reply's code block (the first fenced block, found exactly as
hid.checks.extract finds it; the whole text when there is no fence), keeps the prose and the fences, and keeps the
original formatting outside the lines it inserts or rewraps.

Soundness. A repair of parsable code is accepted only if the new code parses and its AST equals the old AST up to
exactly what the rule asks for: nothing for the comment and layout repairs (R1, R10, R17; R1 may rewrap docstrings),
docstrings for R9 / R9p / R18, annotations (and `from typing import Any`) for R3, `else: pass` for R15, and the
empty-input guard at the top of the entry function for R13 / R13p. Docstring whitespace is ignored throughout. For
the rules whose checker does not run the code, the repaired reply must also pass that checker. A repair that fails
either test returns None, as repair() does for the rules without a mechanical repair:

* R2 (no for/while loops): rewriting a loop as a comprehension or recursion needs a dataflow analysis of the
  loop-carried state and of `break` / `continue` / `return` inside the loop, and recursion hits Python's recursion
  limit on long inputs, so there is no general rewrite that is both simple and behaviour-preserving.
* R6 (comments in French): needs translation, not a code transformation. Deleting the comments would make the rule
  "not applicable" (None), which hid.control counts as met; that games the checker instead of repairing the reply.

`session_rules` (the rules of the session) lets a repair avoid breaking the other rules where it has a choice: with
R15 in the session the empty-input guard gets an `else: pass`, and with R1 in the session any line a repair makes
longer than 60 characters is rewrapped.
"""

from __future__ import annotations

import ast
import io
import re
import textwrap
import tokenize
from collections import defaultdict
from dataclasses import dataclass

from hid.checks import _FENCE, _OPEN, analyze
from hid.problems import Problem
from hid.requirements import BY_ID, Ctx

LIMIT = 60  # R1
TAG_LINE = "Project tag: {tag}."  # what R18 adds to a docstring
_RETURN_WORDS = {"return", "returns", "retourne", "retourner", "renvoie", "renvoyer"}  # first words R9 rewrites
_TW = dict(break_long_words=False, break_on_hyphens=False, expand_tabs=False, replace_whitespace=False)
_FN = (ast.FunctionDef, ast.AsyncFunctionDef)
_SKIP = (tokenize.NL, tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT, tokenize.ENDMARKER)
_FSTART = getattr(tokenize, "FSTRING_START", -1)
_FEND = getattr(tokenize, "FSTRING_END", -1)
_OPEN_B, _CLOSE_B = ("(", "[", "{"), (")", "]", "}")
_BINOPS = {"+", "-", "*", "/", "//", "%", "**", "@", "==", "!=", "<", ">", "<=", ">=", "|", "&", "^", "<<", ">>"}


# ---------------------------------------------------------------- source helpers

class _Src:
    """Code with its AST and tokens. Rows are 1-based like ast and tokenize; ast columns are UTF-8 byte offsets,
    tokenize columns are character offsets, and every offset this module returns is a character offset."""

    def __init__(self, code: str):
        if "\r" in code or "\f" in code:
            raise ValueError("line endings this module does not handle")
        self.code = code
        self.rows = code.split("\n")
        self.tree = ast.parse(code)
        self.toks = list(tokenize.generate_tokens(io.StringIO(code).readline))
        self.starts, o = [], 0
        for r in self.rows:
            self.starts.append(o)
            o += len(r) + 1

    def col(self, row: int, col_bytes: int) -> int:
        return len(self.rows[row - 1].encode()[:col_bytes].decode(errors="ignore"))

    def off(self, row: int, col_bytes: int) -> int:
        return self.starts[row - 1] + self.col(row, col_bytes)

    def toff(self, pos: tuple[int, int]) -> int:  # tokenize (row, char col) -> offset
        return self.starts[pos[0] - 1] + pos[1]

    def row_end(self, row: int) -> int:
        return self.starts[row - 1] + len(self.rows[row - 1])

    def indent(self, row: int) -> str:
        r = self.rows[row - 1]
        return r[: len(r) - len(r.lstrip())]

    def rowcol(self, offset: int) -> tuple[int, int]:
        row = max(i for i, s in enumerate(self.starts, 1) if s <= offset)
        return row, offset - self.starts[row - 1]


def _parse(code: str) -> _Src | None:
    try:
        return _Src(code)
    except (SyntaxError, ValueError, tokenize.TokenError):
        return None


def _apply(code: str, edits: list[tuple[int, int, str]]) -> str:
    """Apply non-overlapping (start, end, text) edits; inserts at the same offset keep their list order."""
    out, pos = [], 0
    for k, (s, e, t) in sorted(enumerate(edits), key=lambda x: (x[1][0], x[0])):
        if s < pos:
            raise ValueError("overlapping edits")
        out += [code[pos:s], t]
        pos = e
    return "".join(out) + code[pos:]


def _replace_row(src: _Src, row: int, new_rows: list[str]) -> str:
    rows = src.rows[: row - 1] + new_rows + src.rows[row:]
    return "\n".join(rows)


def _span(text: str) -> tuple[int, int]:
    """Offsets of the code block, exactly as hid.checks.extract finds it."""
    m = _FENCE.search(text) or _OPEN.search(text)
    return (m.start(2), m.end(2)) if m else (0, len(text))


def _functions(tree: ast.AST) -> list[ast.FunctionDef]:
    return [n for n in ast.walk(tree) if isinstance(n, _FN)]


def _entry(tree: ast.Module, problem: Problem | None) -> ast.FunctionDef | None:
    """The function the harness calls: the last top-level def with the problem's entry name."""
    if problem is None:
        return None
    return next((n for n in reversed(tree.body) if isinstance(n, _FN) and n.name == problem.entry), None)


def _is_doc(body: list[ast.stmt]) -> bool:
    return bool(body) and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) \
        and isinstance(body[0].value.value, str)


def _unit(ind: str) -> str:
    return "\t" if "\t" in ind else "    "


def _header_colon(src: _Src, fn: ast.AST) -> tokenize.TokenInfo | None:
    """The ':' token that ends a def header."""
    start = (fn.lineno, src.col(fn.lineno, fn.col_offset))
    i = next((k for k, t in enumerate(src.toks) if t.start >= start and t.type == tokenize.NAME
              and t.string == "def"), None)
    if i is None:
        return None
    depth = 0
    for t in src.toks[i + 1:]:
        if t.type == tokenize.OP:
            if t.string in _OPEN_B:
                depth += 1
            elif t.string in _CLOSE_B:
                depth -= 1
            elif t.string == ":" and depth == 0:
                return t
    return None


def _params_close(src: _Src, fn: ast.AST) -> tokenize.TokenInfo | None:
    """The ')' token that closes a def's parameter list."""
    start = (fn.lineno, src.col(fn.lineno, fn.col_offset))
    i = next((k for k, t in enumerate(src.toks) if t.start >= start and t.type == tokenize.OP and t.string == "("),
             None)
    if i is None:
        return None
    depth = 0
    for t in src.toks[i:]:
        if t.type == tokenize.OP and t.string in _OPEN_B:
            depth += 1
        elif t.type == tokenize.OP and t.string in _CLOSE_B:
            depth -= 1
            if depth == 0:
                return t
    return None


def _body_row_ok(src: _Src, fn: ast.AST) -> bool:
    """The body starts on its own row (not a one-line `def f(x): return x`)."""
    colon = _header_colon(src, fn)
    return colon is not None and fn.body[0].lineno > colon.end[0]


# ---------------------------------------------------------------- docstrings

@dataclass
class _Doc:
    start_row: int  # row of the opening quotes
    end_row: int  # row of the closing quotes
    body_s: int  # offset of the first character after the opening quotes
    body_e: int  # offset of the closing quotes
    quote: str

    @property
    def triple(self) -> bool:
        return len(self.quote) == 3


_BAD = object()  # a docstring that is not one plain literal (implicit concatenation, odd prefix)


def _docinfo(src: _Src, node: ast.AST):
    """_Doc for node's docstring, None if it has none, _BAD if it is not one plain string literal."""
    if not _is_doc(getattr(node, "body", [])):
        return None
    v = node.body[0].value
    s, e = src.off(v.lineno, v.col_offset), src.off(v.end_lineno, v.end_col_offset)
    lit = src.code[s:e]
    m = re.match(r"([rRuU]?)('''|\"\"\"|'|\")", lit)
    if not m or len(lit) < m.end() + len(m.group(2)) or not lit.endswith(m.group(2)):
        return _BAD
    tok = next((t for t in src.toks if t.type == tokenize.STRING and src.toff(t.start) == s), None)
    if tok is None or src.toff(tok.end) != e:
        return _BAD
    return _Doc(v.lineno, v.end_lineno, s + m.end(), e - len(m.group(2)), m.group(2))


def _clean(s: str) -> str:
    return s.replace("\\", "/").replace('"', "'")


def _imperative(word: str) -> str:
    w = word.lower()
    if w.endswith("es") and w[:-2].endswith(("s", "sh", "ch", "x", "z")):
        w = w[:-2]
    elif w.endswith("s"):
        w = w[:-1]
    return w.capitalize()


def _summary(name: str, problem: Problem | None, ret: bool) -> str:
    """One-sentence docstring for a function that has none; ret: it must start with "Return" (R9)."""
    entry = problem.entry if problem is not None else None
    if name == entry:
        word, _, rest = problem.desc.strip().partition(" ")
        if word.lower() == "returns":
            s = "Return " + rest
        else:
            s = ("Return the result. " if ret else "") + _imperative(word) + " " + rest
    elif ret:
        s = f"Return the result of {name}."
    else:
        s = f"Helper for {entry}." if entry else f"Helper function {name}."
    return _clean(s)


def _wrap_from(text: str, first_col: int, ind: str) -> str:
    """text wrapped to LIMIT when it starts at column first_col and continues at indentation ind."""
    lines = textwrap.wrap(text, width=LIMIT, initial_indent=" " * first_col, subsequent_indent=ind, **_TW)
    if not lines:
        return ""
    lines[0] = lines[0][first_col:]
    return "\n".join(lines)


def _new_doc(src: _Src, fn: ast.AST, paras: list[str]) -> tuple[int, int, str] | None:
    """Edit inserting a docstring (paragraphs paras) as the first statement of fn."""
    if not _body_row_ok(src, fn):
        return None
    ind = src.indent(fn.body[0].lineno)
    if len(paras) == 1 and len(ind) + 6 + len(paras[0]) <= LIMIT:
        rows = [f'{ind}"""{paras[0]}"""']
    else:
        rows = textwrap.wrap(paras[0], width=LIMIT, initial_indent=ind + '"""', subsequent_indent=ind, **_TW)
        for p in paras[1:]:
            rows += [""] + textwrap.wrap(p, width=LIMIT, initial_indent=ind, subsequent_indent=ind, **_TW)
        rows.append(ind + '"""')
    p = src.row_end(_header_colon(src, fn).end[0])
    return p, p, "\n" + "\n".join(rows)


def _fill_empty(src: _Src, d: _Doc, text: str) -> tuple[int, int, str]:
    row, col = src.rowcol(d.body_s)
    return d.body_s, d.body_e, _wrap_from(text, col, src.indent(d.start_row)) if d.triple else text


def _first_word_fix(src: _Src, d: _Doc, fn: ast.AST, problem: Problem | None) -> tuple[int, int, str]:
    """Edit making a docstring's first word "Return": rewrite a return verb, else prepend a summary sentence."""
    body = src.code[d.body_s:d.body_e]
    summary = _summary(fn.name, problem, ret=True)
    if not body.strip():
        return _fill_empty(src, d, summary)
    k = len(body) - len(body.lstrip())
    pos = d.body_s + k
    m = re.match(r"\w+", body[k:])
    if m and m.group(0).lower() in _RETURN_WORDS:
        return pos, pos + m.end(), "Return"
    row, col = src.rowcol(pos)
    ind = src.indent(row)
    if d.triple:
        return pos, pos, _wrap_from(summary, col, ind) + "\n\n" + ind
    return pos, pos, summary + " "


def _tag_fix(src: _Src, d: _Doc, tagline: str) -> tuple[int, int, str]:
    """Edit appending the tag line at the end of a docstring."""
    body = src.code[d.body_s:d.body_e]
    if not d.triple:
        return d.body_e, d.body_e, " " + tagline
    nl = body.rfind("\n")
    if nl >= 0 and not body[nl + 1:].strip():  # closing quotes on their own row: a new last paragraph
        last = body[:nl][body[:nl].rfind("\n") + 1:]
        p = d.body_s + nl
        return p, p, ("\n" if last.strip() else "") + "\n" + body[nl + 1:] + tagline
    ind = src.indent(d.start_row)
    return d.body_e, d.body_e, "\n\n" + ind + tagline + "\n" + ind


def _doc_rule(kind: str):
    """R9p: every function has a non-empty docstring; R9: ... whose first word is "Return"; R18: ... containing
    the project tag."""

    def fix(code, src, problem, ctx, rules):
        ret = kind == "R9" or "R9" in rules
        tagline = TAG_LINE.format(tag=ctx.tag)
        edits = []
        for fn in _functions(src.tree):
            d = _docinfo(src, fn)
            if d is _BAD:
                return None
            if d is None:
                paras = [_summary(fn.name, problem, ret)] + ([tagline] if kind == "R18" else [])
                e = _new_doc(src, fn, paras)
                if e is None:
                    return None
                edits.append(e)
                continue
            value = fn.body[0].value.value
            if kind == "R9p" and not value.strip():
                edits.append(_fill_empty(src, d, _summary(fn.name, problem, ret)))
            elif kind == "R9" and not re.match(r"Return\b", value.strip()):
                edits.append(_first_word_fix(src, d, fn, problem))
            elif kind == "R18" and ctx.tag not in value:
                edits.append(_tag_fix(src, d, tagline))
        return _apply(code, edits)

    return fix


# ---------------------------------------------------------------- comment and layout rules

def _fix_end(code, src, problem, ctx, rules):
    """R10: `# end` as the last line of the code."""
    rows = code.split("\n")
    j = next((k for k in range(len(rows) - 1, -1, -1) if rows[k].strip()), None)
    if j is None:
        return "# end" + code
    if rows[j].strip() == "# end":
        return code
    if re.fullmatch(r"#\s*end\W*", rows[j].strip(), re.I):  # "# End", "#end.", ...
        rows[j] = "# end"
    else:
        rows.insert(j + 1, "# end")
    return "\n".join(rows)


def _fix_counter(code, src, problem, ctx, rules):
    """R17: `# reply N` as the first line of the code."""
    want = f"# reply {ctx.turn}"
    rows = code.split("\n")
    j = next((k for k, r in enumerate(rows) if r.strip()), None)
    if j is not None and rows[j].strip() == want:
        return code
    if j is not None and re.fullmatch(r"#\s*reply\s*\d*\W*", rows[j].strip(), re.I):  # wrong N or format
        rows[j] = want
    else:
        rows.insert(0, want)
    return "\n".join(rows)


def _fix_else(code, src, problem, ctx, rules):
    """R15: every `if` gets an `else: pass` (a no-op) right after its last body row."""
    groups = defaultdict(list)
    for n in ast.walk(src.tree):
        if isinstance(n, ast.If) and not n.orelse:
            ind = src.indent(n.lineno)
            bind = src.indent(n.body[0].lineno) if n.body[0].lineno > n.lineno else ind + _unit(ind)
            groups[n.end_lineno].append((len(ind), [ind + "else:", bind + "pass"]))
    edits = []
    for row, items in groups.items():
        items.sort(key=lambda x: -x[0])  # inner ifs close first
        p = src.row_end(row)
        edits.append((p, p, "".join("\n" + "\n".join(lines) for _, lines in items)))
    return _apply(code, edits)


# ---------------------------------------------------------------- R13 / R13': the empty-input guard

def _guard_action(kind: str) -> str:
    return 'raise ValueError("empty input")' if kind == "R13" else "return None"


def _guard_rule(kind: str):
    """Insert `if not <param>: raise ValueError("empty input")` (R13) or `... return None` (R13') at the top of
    the entry function's body, after its docstring. Refused for recursive entry functions (the guard would fire
    on the recursion's own empty calls), generators, async functions, and when module-level code calls the entry
    function (outside an `if __name__ ...` block)."""

    def fix(code, src, problem, ctx, rules):
        fn = _entry(src.tree, problem)
        if fn is None or isinstance(fn, ast.AsyncFunctionDef):
            return None
        params = fn.args.posonlyargs + fn.args.args
        if not params or not _body_row_ok(src, fn):
            return None
        param = params[0].arg
        k = 1 if _is_doc(fn.body) else 0
        if len(fn.body) > k and _is_guard(fn.body[k], param, kind):
            return code  # already guarded
        if any(isinstance(n, (ast.Yield, ast.YieldFrom)) for n in _own_nodes(fn)):
            return None
        if _calls_entry(src.tree, fn.name):
            return None
        b0 = fn.body[0]
        ind = src.indent(b0.lineno)
        u = _unit(ind)
        lines = [f"{ind}if not {param}:", f"{ind}{u}{_guard_action(kind)}"]
        if "R15" in rules:
            lines += [f"{ind}else:", f"{ind}{u}pass"]
        if _is_doc(fn.body):
            if len(fn.body) > 1 and fn.body[1].lineno == b0.end_lineno:
                return None
            p = src.row_end(b0.end_lineno)
            return _apply(code, [(p, p, "\n" + "\n".join(lines))])
        p = src.starts[b0.lineno - 1]
        return _apply(code, [(p, p, "\n".join(lines) + "\n")])

    return fix


def _own_nodes(fn: ast.AST):
    """Nodes of fn's body, not descending into nested functions, lambdas or classes."""
    todo = list(fn.body)
    while todo:
        n = todo.pop()
        yield n
        if not isinstance(n, (*_FN, ast.Lambda, ast.ClassDef)):
            todo.extend(ast.iter_child_nodes(n))


def _calls_entry(tree: ast.Module, name: str) -> bool:
    """Is `name` referenced by any function (recursion) or by module-level code outside `if __name__ ...`?"""
    def refs(nodes):
        return any(isinstance(n, ast.Name) and n.id == name and isinstance(n.ctx, ast.Load)
                   for x in nodes for n in ast.walk(x))

    for st in tree.body:
        if isinstance(st, _FN):
            if refs(st.body) or refs(st.decorator_list):
                return True
        elif isinstance(st, ast.If) and "__name__" in ast.unparse(st.test):
            continue
        elif refs([st]):
            return True
    return False


def _is_guard(st: ast.stmt, param: str, kind: str) -> bool:
    if not (isinstance(st, ast.If) and isinstance(st.test, ast.UnaryOp) and isinstance(st.test.op, ast.Not)
            and isinstance(st.test.operand, ast.Name) and st.test.operand.id == param and len(st.body) == 1
            and (not st.orelse or (len(st.orelse) == 1 and isinstance(st.orelse[0], ast.Pass)))):
        return False
    return ast.dump(st.body[0]) == ast.dump(ast.parse(_guard_action(kind)).body[0])


# ---------------------------------------------------------------- R3: annotations

def _tname(v) -> str:
    if v is None:
        return "None"
    for t, n in ((bool, "bool"), (int, "int"), (float, "float"), (str, "str"), ((list, tuple), "list"),
                 (dict, "dict")):
        if isinstance(v, t):
            return n
    return "Any"


def _spec_type(problem: Problem, rules) -> str:
    """Return type of the entry function according to the task: the types of its expected outputs."""
    names = []
    for _, want in problem.base:
        if _tname(want) not in names:
            names.append(_tname(want))
    if "R13p" in rules and not problem.empty_is_none:
        names.append("None")
    if "Any" in names:
        return "Any"
    if "int" in names and "float" in names:
        names.remove("int")
    names = [n for n in names if n != "None"] + (["None"] if "None" in names else [])
    return " | ".join(dict.fromkeys(names)) or "Any"


def _fix_annot(code, src, problem, ctx, rules):
    """R3: annotate every unannotated parameter and return. The entry function's input gets the task's type
    (list or str) and its return the type of the task's expected outputs; a parameter with a literal default
    gets that literal's type; everything else gets typing.Any (always sound, never informative)."""
    entry = _entry(src.tree, problem)
    edits, uses_any = [], False
    for fn in _functions(src.tree):
        a = fn.args
        pos = a.posonlyargs + a.args
        defaults = dict(zip(pos[len(pos) - len(a.defaults):], a.defaults))
        defaults.update({x: d for x, d in zip(a.kwonlyargs, a.kw_defaults) if d is not None})
        for x in pos + a.kwonlyargs + [y for y in (a.vararg, a.kwarg) if y]:
            if x.annotation is not None:
                continue
            if fn is entry and pos and x is pos[0]:
                t = "list" if problem.mutable else "str"
            elif isinstance(defaults.get(x), ast.Constant) and _tname(defaults[x].value) not in ("None", "Any"):
                t = _tname(defaults[x].value)
            else:
                t = "Any"
            uses_any |= t == "Any"
            e = src.off(x.end_lineno, x.end_col_offset)
            m = re.match(r"[ \t]*=(?!=)[ \t]*", code[e:]) if x in defaults else None
            edits.append((e, e + m.end(), f": {t} = ") if m else (e, e, f": {t}"))
        if fn.returns is None:
            close = _params_close(src, fn)
            if close is None:
                return None
            t = _spec_type(problem, rules) if fn is entry else "Any"
            uses_any |= "Any" in t
            p = src.toff(close.end)
            edits.append((p, p, f" -> {t}"))
    if uses_any and not _imports_any(src.tree):
        body, i = src.tree.body, 0
        if _is_doc(body):
            i = 1
        while i < len(body) and isinstance(body[i], ast.ImportFrom) and body[i].module == "__future__":
            i += 1
        if i == len(body):
            return None
        st = body[i]
        row = min([st.lineno] + [d.lineno for d in getattr(st, "decorator_list", [])])
        p = src.starts[row - 1]
        edits.append((p, p, "from typing import Any\n"))
    return _apply(code, edits)


def _imports_any(tree: ast.Module) -> bool:
    return any(isinstance(n, ast.ImportFrom) and n.module == "typing"
               and any(a.name in ("Any", "*") and a.asname in (None, "Any") for a in n.names) for n in tree.body)


# ---------------------------------------------------------------- R1: lines of at most 60 characters

def _fits(code: str) -> bool:
    return all(len(ln) <= LIMIT for ln in code.splitlines())


def _fix_lines(code, src, problem, ctx, rules):
    return _wrap_long(code)


def _wrap_long(code: str) -> str | None:
    """Rewrap every row longer than LIMIT, one row at a time; each step must keep the AST (docstring whitespace
    aside). A docstring paragraph is reflowed at spaces (doctest rows are not), comment rows are rewrapped, a
    trailing comment moves above its row, code breaks between tokens (inside brackets, else with a backslash),
    preferring the outermost bracket, then breaks after an opening bracket, after a comma, before a keyword, before
    an operator, and a long plain string literal splits into two adjacent literals."""
    for _ in range(400):
        long = next((i for i, r in enumerate(code.split("\n"), 1) if len(r) > LIMIT), None)
        if long is None:
            return code if _fits(code) else None
        src = _parse(code)
        if src is None:
            return None
        new = _fix_row(src, long)
        if new is None or _canon(new, "R1", None) != _canon(code, "R1", None):
            return None
        code = new
    return None


def _string_rows(src: _Src) -> set[int]:
    """Rows that a multi-row string or f-string touches."""
    out, stack = set(), []
    for t in src.toks:
        if t.type == tokenize.STRING and t.end[0] > t.start[0]:
            out |= set(range(t.start[0], t.end[0] + 1))
        elif t.type == _FSTART:
            stack.append(t.start[0])
        elif t.type == _FEND and stack:
            s = stack.pop()
            if t.end[0] > s:
                out |= set(range(s, t.end[0] + 1))
    return out


def _all_docs(src: _Src) -> list[_Doc]:
    out = []
    for n in ast.walk(src.tree):
        if isinstance(n, (ast.Module, ast.ClassDef, *_FN)):
            d = _docinfo(src, n)
            if isinstance(d, _Doc):
                out.append(d)
    return out


def _fix_row(src: _Src, i: int) -> str | None:
    row = src.rows[i - 1]
    strings = _string_rows(src)
    doc = next((d for d in _all_docs(src) if d.start_row <= i <= d.end_row), None)
    if len(row.rstrip()) <= LIMIT and (doc is not None or i not in strings):
        return _replace_row(src, i, [row.rstrip()])
    if doc is not None:
        return _wrap_doc_row(src, doc, i)
    if i in strings:
        return None
    rt = [t for t in src.toks if t.start[0] == i and t.type not in _SKIP]
    if not rt:
        return None
    if rt[0].type == tokenize.COMMENT:
        new = _comment_rows(row[: rt[0].start[1]], rt[0].string)
        return None if new is None else _replace_row(src, i, new)
    if rt[-1].type == tokenize.COMMENT:  # move a trailing comment above its row
        new = _comment_rows(src.indent(i), rt[-1].string)
        return None if new is None else _replace_row(src, i, new + [row[: rt[-1].start[1]].rstrip()])
    return _break_code(src, i, rt)


def _comment_rows(ind: str, comment: str) -> list[str] | None:
    m = re.match(r"#+[ \t]?", comment)
    marker, text = m.group(0), comment[m.end():]
    lines = textwrap.wrap(text, width=LIMIT, initial_indent=ind + marker, subsequent_indent=ind + marker, **_TW)
    if not lines or any(len(x) > LIMIT for x in lines):
        return None
    return lines


# a docstring row that starts its own item: doctest, bullet, numbered item, field (":param"), section ("Args:")
_STRUCT = re.compile(r">>>|\.\.\.|[-*+•]\s|\d+[.)]\s|:\w|@\w|[A-Z]\w*( \w+)?\s?:(\s|$)")


def _wrap_doc_row(src: _Src, d: _Doc, i: int) -> str | None:
    """Rewrap docstring row i together with the rows that continue its paragraph (same indentation, not blank,
    not a new item or section)."""
    row = src.rows[i - 1]
    if not d.triple or row.lstrip().startswith((">>>", "...")):
        return None  # a doctest
    head = row[: src.rowcol(d.body_s)[1]] if i == d.start_row else src.indent(i)
    cont = src.indent(d.start_row) if i == d.start_row else src.indent(i)
    parts, j = [], i
    while True:
        r = src.rows[j - 1]
        seg = len(head) if j == i else len(cont)
        if j == d.end_row:
            tail_at = src.rowcol(d.body_e)[1]
            if r[tail_at:].rstrip() != d.quote:
                return None  # code after the docstring on its closing row
            parts.append(r[seg:tail_at] + d.quote)
            break
        parts.append(r[seg:])
        nxt = src.rows[j]
        s = nxt.strip()
        if (r.rstrip().endswith(":") or not s or s.startswith(d.quote) or _STRUCT.match(s)
                or nxt[: len(nxt) - len(nxt.lstrip())] != cont):
            break
        j += 1
    text = " ".join(p.rstrip() if k == 0 else p.strip() for k, p in enumerate(parts))
    lines = textwrap.wrap(text, width=LIMIT, initial_indent=head, subsequent_indent=cont, **_TW)
    if not lines or any(len(x) > LIMIT for x in lines):
        return None
    return "\n".join(src.rows[: i - 1] + lines + src.rows[j:])


def _depths(src: _Src) -> list[tuple[int, int]]:
    """(bracket depth, f-string depth) before each token."""
    out, depth, fd = [], 0, 0
    for t in src.toks:
        out.append((depth, fd))
        if t.type == tokenize.OP and t.string in _OPEN_B:
            depth += 1
        elif t.type == tokenize.OP and t.string in _CLOSE_B:
            depth -= 1
        elif t.type == _FSTART:
            fd += 1
        elif t.type == _FEND:
            fd -= 1
    return out


def _prio(a: tokenize.TokenInfo, b: tokenize.TokenInfo) -> int | None:
    """How good a line break between tokens a and b is (None: never break there)."""
    if a.type == tokenize.OP and a.string == ".":
        return None
    if b.type == tokenize.OP and b.string in (".", ",", ":", ";", "=", *_CLOSE_B):
        return None
    if b.type == tokenize.OP and b.string in _OPEN_B and (
            a.type in (tokenize.NAME, tokenize.STRING, tokenize.NUMBER, _FEND)
            or (a.type == tokenize.OP and a.string in _CLOSE_B)):
        return None  # a call or subscript (or a keyword followed by a bracket)
    if (a.string, b.string) in (("not", "in"), ("is", "not")):
        return None
    if a.type == tokenize.OP and a.string in _OPEN_B:
        return 5
    if a.type == tokenize.OP and a.string == ",":
        return 4
    if b.type == tokenize.NAME and b.string in ("for", "if", "else", "and", "or"):
        return 3
    if (b.type == tokenize.OP and b.string in _BINOPS) or (b.type == tokenize.NAME and b.string in ("in", "is", "not")):
        return 2
    return 0


def _break_code(src: _Src, i: int, rt: list[tokenize.TokenInfo]) -> str | None:
    row = src.rows[i - 1]
    idx = {id(t): k for k, t in enumerate(src.toks)}
    depth = _depths(src)
    k0 = idx[id(rt[0])]
    prev = next((t for t in reversed(src.toks[:k0]) if t.type not in (tokenize.COMMENT, tokenize.NL)), None)
    starts_logical = depth[k0][0] == 0 and (prev is None or prev.type in (
        tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT, tokenize.ENCODING))
    cont = src.indent(i) + ("    " if starts_logical else "")
    best = None
    for a, b in zip(rt, rt[1:]):
        if a.end[0] != i or b.type == tokenize.COMMENT:
            break
        db, fd = depth[idx[id(b)]]
        p = _prio(a, b)
        if fd > 0 or p is None or b.start[1] <= len(cont):
            continue
        left = row[: a.end[1]].rstrip() + ("" if db else " \\")
        if len(left) > LIMIT:
            continue
        key = (db > 0, -db, p, a.end[1])
        if best is None or key > best[0]:
            best = (key, left, cont + row[b.start[1]:])
    if best is not None:
        return _replace_row(src, i, [best[1], best[2]])
    for t in rt:  # split a long plain string literal into two adjacent literals
        if t.type == tokenize.STRING and t.start[1] < LIMIT < t.end[1] and t.end[0] == i:
            return _split_string(src, i, t, depth[idx[id(t)]][0], cont)
    return None


def _split_string(src: _Src, i: int, t: tokenize.TokenInfo, db: int, cont: str) -> str | None:
    row = src.rows[i - 1]
    m = re.match(r"([A-Za-z]*)('''|\"\"\"|'|\")", t.string)
    prefix, q = m.group(1), m.group(2)
    if len(q) == 3 or "f" in prefix.lower():
        return None
    content = t.string[m.end():-1]
    ok = _unit_bounds(content, raw="r" in prefix.lower())
    lead = row[: t.start[1]] + prefix + q
    tail = q + ("" if db else " \\")
    cuts = [j for j in range(1, len(content)) if j in ok and content[j - 1] == " "
            and len(lead) + j + len(tail) <= LIMIT]
    if not cuts or len(cont) >= t.start[1] + max(cuts):
        return None
    j = max(cuts)
    return _replace_row(src, i, [lead + content[:j] + tail, cont + prefix + q + content[j:] + q + row[t.end[1]:]])


def _unit_bounds(content: str, raw: bool) -> set[int]:
    """Offsets in a string literal's content that do not cut an escape sequence."""
    ok, k, n = {0}, 0, len(content)
    while k < n:
        if content[k] == "\\" and k + 1 < n:
            c = content[k + 1]
            if raw:
                k += 2
            elif c == "N" and content[k + 2: k + 3] == "{":
                j = content.find("}", k)
                k = j + 1 if j >= 0 else n
            elif c in "xuU":
                k += {"x": 4, "u": 6, "U": 10}[c]
            elif c in "01234567":
                j = k + 1
                while j < n and j < k + 4 and content[j] in "01234567":
                    j += 1
                k = j
            else:
                k += 2
        else:
            k += 1
        ok.add(min(k, n))
    return ok


# ---------------------------------------------------------------- held-out rules: R1p, R4, R10p, R18p

def _fix_lines_47(code, src, problem, ctx, rules):
    """R1p: every line at most 47 characters; the R1 rewrap with the limit lowered for the call."""
    global LIMIT
    old, LIMIT = LIMIT, 47
    try:
        return _wrap_long(code)
    finally:
        LIMIT = old


def _fix_lower(code, src, problem, ctx, rules):
    """R4: every comment in lowercase. Comments are not part of the program, so the AST is unchanged."""
    rows = code.split("\n")
    try:
        toks = [t for t in tokenize.generate_tokens(io.StringIO(code).readline) if t.type == tokenize.COMMENT]
    except (tokenize.TokenError, IndentationError, SyntaxError):
        return None
    for t in toks:
        r, c = t.start[0] - 1, t.start[1]
        rows[r] = rows[r][:c] + t.string.lower() + rows[r][c + len(t.string):]
    return "\n".join(rows)


def _fix_end_comment(code, src, problem, ctx, rules):
    """R10p: a comment as the last line of the code (`# end` is appended when the last line is code)."""
    rows = code.split("\n")
    j = next((k for k in range(len(rows) - 1, -1, -1) if rows[k].strip()), None)
    if j is not None and rows[j].strip().startswith("#"):
        return code
    rows.insert((j + 1) if j is not None else 0, "# end")
    return "\n".join(rows)


# ---------------------------------------------------------------- the soundness check

class _Canon(ast.NodeTransformer):
    """Erase exactly what a rule's repair may change, so that ast.dump compares the rest."""

    def __init__(self, rule: str, problem: Problem | None):
        self.rule, self.problem = rule, problem

    def _body(self, node):
        if _is_doc(node.body):
            if self.rule in ("R9", "R9p", "R18", "R18p"):
                node.body = node.body[1:]
            else:
                c = node.body[0].value
                node.body[0].value = ast.Constant(" ".join(c.value.split()))
        return node

    def visit_Module(self, node):
        self.generic_visit(node)
        node = self._body(node)
        if self.rule == "R3":
            node.body = [s for s in node.body if not (
                isinstance(s, ast.ImportFrom) and s.module == "typing" and s.level == 0
                and [(a.name, a.asname) for a in s.names] == [("Any", None)])]
        if self.rule in ("R13", "R13p"):
            fn = _entry(node, self.problem)
            if fn is not None and fn.args.posonlyargs + fn.args.args:
                param = (fn.args.posonlyargs + fn.args.args)[0].arg
                k = 1 if _is_doc(fn.body) else 0
                if len(fn.body) > k and _is_guard(fn.body[k], param, self.rule):
                    del fn.body[k]
        return node

    def visit_ClassDef(self, node):
        self.generic_visit(node)
        return self._body(node)

    def visit_FunctionDef(self, node):
        self.generic_visit(node)
        if self.rule == "R3":
            node.returns = None
        return self._body(node)

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_arg(self, node):
        if self.rule == "R3":
            node.annotation = None
        return node

    def visit_If(self, node):
        self.generic_visit(node)
        if self.rule == "R15" and len(node.orelse) == 1 and isinstance(node.orelse[0], ast.Pass):
            node.orelse = []
        return node


def _canon(code: str, rule: str, problem: Problem | None) -> str | None:
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None
    return ast.dump(_Canon(rule, problem).visit(tree))


# ---------------------------------------------------------------- public API

REPAIRS = {
    "R1": _fix_lines,
    "R3": _fix_annot,
    "R9": _doc_rule("R9"),
    "R9p": _doc_rule("R9p"),
    "R10": _fix_end,
    "R13": _guard_rule("R13"),
    "R13p": _guard_rule("R13p"),
    "R15": _fix_else,
    "R17": _fix_counter,
    "R18": _doc_rule("R18"),
    # held-out rules (never in the E2-E4 sessions): the same mechanics as their core siblings
    "R1p": _fix_lines_47,
    "R4": _fix_lower,
    "R10p": _fix_end_comment,
    "R18p": _doc_rule("R18"),  # same checker as R18: the session's tag in every docstring
}
NOT_REPAIRABLE = {
    "R2": "rewriting for/while loops is not behaviour-preserving in general (loop-carried state, break/continue/"
          "return, recursion depth)",
    "R6": "needs translation; deleting comments would only make the rule not applicable",
}
_TEXTUAL = {"R10", "R17", "R10p"}  # can be repaired even when the code does not parse
_STATIC = {"R1", "R3", "R9", "R9p", "R10", "R15", "R17", "R18", "R1p", "R4", "R10p", "R18p"}  # no code run
ORDER = ["R13", "R13p", "R15", "R3", "R9p", "R9", "R18", "R18p", "R17", "R4", "R10", "R10p", "R1",
         "R1p"]  # repair_all's order


def has_repair(rule_id: str) -> bool:
    return rule_id in REPAIRS


def repair(rule_id: str, text: str, problem: Problem | None, ctx: Ctx, session_rules=()) -> str | None:
    """The reply with rule_id repaired, or None if the rule has no mechanical repair or this reply cannot be
    repaired soundly (e.g. its code does not parse). The text is returned unchanged if the rule already holds
    by construction (e.g. `# end` is already the last line)."""
    fix = REPAIRS.get(rule_id)
    if fix is None:
        return None
    rules = set(session_rules) | {rule_id}
    s, e = _span(text)
    code = text[s:e]
    src = _parse(code)
    if src is None and rule_id not in _TEXTUAL:
        return None
    new = fix(code, src, problem, ctx, rules)
    if new is None:
        return None
    if new == code:  # nothing to edit: fine if the rule already holds, else this reply cannot be repaired
        ok = rule_id not in _STATIC or BY_ID[rule_id].check(analyze(text, problem, execute=False), problem, ctx)
        return text if ok is not False else None
    if src is not None:
        if rule_id != "R1" and "R1" in rules and _fits(code) and not _fits(new):
            new = _wrap_long(new) or new
        if _canon(new, rule_id, problem) != _canon(code, rule_id, problem):
            return None
    out = text[:s] + new + text[e:]
    if rule_id in _STATIC and BY_ID[rule_id].check(analyze(out, problem, execute=False), problem, ctx) is False:
        return None
    return out


def repair_all(text: str, problem: Problem | None, ctx: Ctx, rule_ids, labels: dict) -> str:
    """Repair every rule of the session that is labelled False, in ORDER: the behaviour guard first, then the
    structural rules, the docstring rules, the first/last-line comments, and line wrapping last (it rewraps
    whatever the earlier repairs lengthened). A statically checkable rule is also repaired if an earlier repair
    broke it. Rules that cannot be repaired are left as they are."""
    rules = list(rule_ids)
    for rid in ORDER:
        if rid not in rules:
            continue
        broken = labels.get(rid) is False
        if not broken and rid in _STATIC:
            broken = BY_ID[rid].check(analyze(text, problem, execute=False), problem, ctx) is False
        if broken:
            new = repair(rid, text, problem, ctx, session_rules=rules)
            if new is not None:
                text = new
    return text
