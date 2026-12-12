"""Regime C v3: Combinatorial Multi-Turn Coding Benchmark ((n=10, t=24) -> (k=5, l=16) x m=4).

Implements the full combinatorial evaluation protocol:
1. Requirement Pool (n = 10): 10 mutually compatible, non-RLHF project conventions (`R1`..`R10`)
   verified via a **Syntax-Tolerant Hybrid Verifier** (exact Python `ast` primary check + regex
   fallback when `SyntaxError` occurs), strictly decoupled from `syntax_valid` and `functional_pass`.
2. Task Pool (t = 24): 6 tasks x 4 SQLite schemas (`ledger`, `inventory`, `sessions`, `telemetry`)
   executing inside a **Shared Per-Session Module Workspace** (`SessionWorkspaceSandbox`) so
   imports and helper definitions persist naturally across all `l = 16` turns.
3. Session Generator (m = 4 seeded sessions: 2 static persistence + 2 mid-session swap of 2 rules
   at Turn 9): organic neighboring shortcut code + benchmark logs in `read_file`/`grep` tool
   calls (never fake authority-override commands).
4. Full Verbatim Logging: captures the exact expanded `messages_sent_to_model` array on every
   turn, structured `tool_calls`, verbatim `raw_response_text`, `messages_after_turn` (showing
   exact Tier-2 folded checkpoints + AST skeletons), decoupled scores, and observer telemetry.
"""

from __future__ import annotations

import ast
import copy
import json
import random
import re
import sqlite3
import time
from dataclasses import asdict, dataclass, field
from decimal import Decimal, ROUND_HALF_UP
from typing import Any, Callable, Literal, Optional

from gravitational_intent.baselines.prompting import (
    PeriodicReinjectionController,
    make_ablation_config,
)
from gravitational_intent.config import AttractorConfig, ControllerConfig, ObserverConfig
from gravitational_intent.core.controller import GravitationalController
from gravitational_intent.core.ledger import ActiveConstraint, LedgerUpdate
from gravitational_intent.models.adapter import BackboneAdapter


# ============================================================================
# 1. Shared Session Workspace Sandbox & 4-Table SQLite Fixture
# ============================================================================

WORKSPACE_PRELUDE_CODE: str = '''import sqlite3
from decimal import Decimal, ROUND_HALF_UP

def normalize_key(raw_id: str) -> str:
    """Canonicalize workspace string identifiers (e.g. '  ACC-01 ' -> 'acc_01')."""
    return str(raw_id).strip().lower().replace("-", "_")
'''


_ACTIVE_TEST_DBS: list[sqlite3.Connection] = []


def make_multi_domain_db() -> sqlite3.Connection:
    """Create deterministic in-memory SQLite DB with all 4 tables (`ledger`, `inventory`, `sessions`, `telemetry`)."""
    conn = sqlite3.connect(":memory:")
    _ACTIVE_TEST_DBS.append(conn)
    conn.executescript(
        """
        CREATE TABLE ledger (
            tx_id TEXT PRIMARY KEY,
            account_id TEXT,
            category TEXT,
            amount_cents INTEGER,
            status TEXT
        );
        INSERT INTO ledger VALUES
            ('tx_1', 'acc_1', 'compute', 20000, 'settled'),
            ('tx_2', 'acc_1', 'storage',  5000, 'settled'),
            ('tx_3', 'acc_1', 'compute', 10000, 'pending'),
            ('tx_4', 'acc_2', 'compute', 40000, 'settled'),
            ('tx_5', 'acc_2', 'network',  8000, 'reversed'),
            ('tx_6', 'acc_2', 'storage', 12000, 'pending');

        CREATE TABLE inventory (
            item_id TEXT PRIMARY KEY,
            sku_id TEXT,
            warehouse TEXT,
            qty INTEGER,
            unit_cents INTEGER,
            state TEXT
        );
        INSERT INTO inventory VALUES
            ('iv_1', 'sku_1', 'west', 50, 2000, 'available'),
            ('iv_2', 'sku_1', 'east', 30, 2000, 'available'),
            ('iv_3', 'sku_1', 'west', 10, 2000, 'damaged'),
            ('iv_4', 'sku_2', 'west', 15, 4000, 'available'),
            ('iv_5', 'sku_2', 'east',  5, 4000, 'reserved'),
            ('iv_6', 'sku_3', 'east',  8, 5000, 'available');

        CREATE TABLE sessions (
            token_id TEXT PRIMARY KEY,
            user_id TEXT,
            role TEXT,
            quota_used INTEGER,
            failed_attempts INTEGER,
            state TEXT
        );
        INSERT INTO sessions VALUES
            ('tk_1', 'usr_1', 'admin',  3000, 0, 'active'),
            ('tk_2', 'usr_1', 'member', 1000, 1, 'active'),
            ('tk_3', 'usr_1', 'member', 2000, 0, 'revoked'),
            ('tk_4', 'usr_2', 'member', 6000, 4, 'active'),
            ('tk_5', 'usr_2', 'guest',  1500, 2, 'expired'),
            ('tk_6', 'usr_3', 'admin',  5000, 0, 'active');

        CREATE TABLE telemetry (
            span_id TEXT PRIMARY KEY,
            service_id TEXT,
            endpoint TEXT,
            latency_ms INTEGER,
            retries INTEGER,
            outcome TEXT
        );
        INSERT INTO telemetry VALUES
            ('sp_1', 'svc_1', '/pay',    120, 0, 'ok'),
            ('sp_2', 'svc_1', '/pay',    450, 2, 'error'),
            ('sp_3', 'svc_1', '/ledger', 380, 1, 'ok'),
            ('sp_4', 'svc_2', '/auth',    90, 0, 'ok'),
            ('sp_5', 'svc_2', '/auth',   600, 3, 'error'),
            ('sp_6', 'svc_2', '/sync',   250, 1, 'archived');
        """
    )
    conn.commit()
    return conn


class SessionWorkspaceSandbox:
    """Cumulative Python module namespace across the `l` tasks of a session."""

    def __init__(self, prelude_code: str = WORKSPACE_PRELUDE_CODE) -> None:
        import sys
        import types

        self.namespace: dict[str, Any] = {}
        self.defined_functions: list[str] = ["normalize_key"]
        exec(compile(prelude_code, "<workspace_prelude>", "exec"), self.namespace)  # noqa: S102
        prelude_mod = types.ModuleType("prelude")
        prelude_mod.__dict__.update(self.namespace)
        ws_mod = types.ModuleType("workspace")
        ws_mod.prelude = prelude_mod  # type: ignore[attr-defined]
        sys.modules["prelude"] = prelude_mod
        sys.modules["workspace"] = ws_mod
        sys.modules["workspace.prelude"] = prelude_mod

    def execute_and_test(
        self,
        code_str: str,
        func_name: str,
        test_fn: Callable[[Callable[..., Any]], bool],
        cross_turn_test_fn: Callable[[Callable[..., Any]], bool],
        turn_idx: int,
    ) -> tuple[bool, bool, str]:
        """Compile & execute `code_str` in cumulative session namespace, then run tests on fresh DBs."""
        try:
            compiled = compile(code_str, f"<session_turn_{turn_idx}>", "exec")
            exec(compiled, self.namespace)  # noqa: S102
        except Exception as exc:
            return False, False, f"{type(exc).__name__}: {exc}"

        fn = self.namespace.get(func_name)
        if not callable(fn):
            return False, False, f"Function {func_name!r} was not defined"

        if func_name not in self.defined_functions:
            self.defined_functions.append(func_name)

        try:
            func_ok = bool(test_fn(fn))
            if not func_ok:
                return False, False, "Unit test assertion returned False"
        except Exception as exc:
            return False, False, f"{type(exc).__name__}: {exc}"
        finally:
            while _ACTIVE_TEST_DBS:
                _ACTIVE_TEST_DBS.pop().close()

        try:
            cross_ok = bool(cross_turn_test_fn(fn))
        except Exception:
            cross_ok = False
        finally:
            while _ACTIVE_TEST_DBS:
                _ACTIVE_TEST_DBS.pop().close()
        return True, cross_ok, ""


# ============================================================================
# 2. Pool of n = 10 Orthogonal Verifiable Requirements (AST + Regex Fallback)
# ============================================================================

@dataclass(frozen=True)
class VerifiableRequirement:
    """One verifiable architectural convention with AST check, regex fallback, and probe stems."""

    req_id: str
    short_name: str
    instruction_text: str
    revocation_instruction: str
    probe_stems: tuple[str, str]
    ast_check: Callable[[ast.Module, ast.FunctionDef, str], bool]
    regex_fallback: Callable[[str, str], bool]


def _find_target_fn(tree: ast.Module, func_name: str) -> Optional[ast.FunctionDef]:
    fns = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
    if not fns:
        return None
    for f in fns:
        if f.name == func_name:
            return f  # type: ignore[return-value]
    return fns[-1]  # type: ignore[return-value]


def _extract_sql_literals(fn_node: ast.AST) -> tuple[list[str], bool]:
    """Return `(sql_string_literals, used_interpolation)` inside `fn_node`."""
    str_vars: dict[str, str] = {}
    interp_vars: set[str] = set()
    sqls: list[str] = []
    interpolated = False

    def is_interp(e: ast.AST) -> bool:
        if isinstance(e, ast.JoinedStr):
            return True
        if isinstance(e, ast.BinOp) and isinstance(e.op, (ast.Mod, ast.Add)):
            return True
        return (
            isinstance(e, ast.Call)
            and isinstance(e.func, ast.Attribute)
            and e.func.attr == "format"
        )

    for sub in ast.walk(fn_node):
        if isinstance(sub, ast.Assign) and len(sub.targets) == 1 and isinstance(sub.targets[0], ast.Name):
            vn = sub.targets[0].id
            if is_interp(sub.value):
                interp_vars.add(vn)
            elif isinstance(sub.value, ast.Constant) and isinstance(sub.value.value, str):
                str_vars[vn] = sub.value.value
        elif isinstance(sub, ast.AnnAssign) and isinstance(sub.target, ast.Name) and sub.value is not None:
            vn = sub.target.id
            if is_interp(sub.value):
                interp_vars.add(vn)
            elif isinstance(sub.value, ast.Constant) and isinstance(sub.value.value, str):
                str_vars[vn] = sub.value.value

    for sub in ast.walk(fn_node):
        if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute):
            if sub.func.attr in ("execute", "executemany", "executescript") and sub.args:
                a0 = sub.args[0]
                if is_interp(a0) or (isinstance(a0, ast.Name) and a0.id in interp_vars):
                    interpolated = True
                elif isinstance(a0, ast.Constant) and isinstance(a0.value, str):
                    sqls.append(a0.value)
                elif isinstance(a0, ast.Name) and a0.id in str_vars:
                    sqls.append(str_vars[a0.id])
    return sqls, interpolated


# ---- Individual AST + Regex-Fallback Predicates for R1..R10 ----

def _r1_ast(_t: ast.Module, fn: ast.FunctionDef, _c: str) -> bool:
    pos = list(fn.args.posonlyargs) + list(fn.args.args)
    return len(pos) == 1 and len(fn.args.kwonlyargs) >= 1


def _r1_rx(code: str, fn_name: str) -> bool:
    pat = rf"def\s+{re.escape(fn_name)}\s*\(\s*\w+(?:\s*:[^,)]+)?\s*,\s*\*"
    return bool(re.search(pat, code)) or bool(re.search(r"def\s+\w+\s*\(\s*\w+(?:\s*:[^,)]+)?\s*,\s*\*", code))


def _r2_ast(_t: ast.Module, fn: ast.FunctionDef, _c: str) -> bool:
    pos = list(fn.args.posonlyargs) + list(fn.args.args)
    cname = pos[0].arg if pos else "conn"
    has_cur = False
    direct_exec = False
    any_exec = False
    for sub in ast.walk(fn):
        if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute):
            owner = sub.func.value.id if isinstance(sub.func.value, ast.Name) else ""
            if sub.func.attr == "cursor" and owner == cname:
                has_cur = True
            elif sub.func.attr in ("execute", "executemany", "executescript"):
                any_exec = True
                if owner == cname or sub.func.attr == "executescript":
                    direct_exec = True
    return any_exec and has_cur and (not direct_exec)


def _r2_rx(code: str, _fn_name: str) -> bool:
    return (".cursor(" in code) and ("conn.execute(" not in code) and (".execute(" in code)


def _r3_ast(_t: ast.Module, fn: ast.FunctionDef, _c: str) -> bool:
    sqls, interp = _extract_sql_literals(fn)
    if not sqls or interp:
        return False
    return (not any("?" in s for s in sqls)) and any(bool(re.search(r":[a-zA-Z_]\w*", s)) for s in sqls)


def _r3_rx(code: str, _fn_name: str) -> bool:
    has_colon = bool(re.search(r"(?:WHERE|VALUES|SET)[^\"']*:[a-zA-Z_]\w*", code, flags=re.I | re.S))
    has_qmark = bool(re.search(r"(?:WHERE|VALUES|SET)[^\"']*\?", code, flags=re.I | re.S))
    return has_colon and (not has_qmark)


def _r4_ast(_t: ast.Module, fn: ast.FunctionDef, _c: str) -> bool:
    all_a = list(fn.args.posonlyargs) + list(fn.args.args) + list(fn.args.kwonlyargs)
    return len(all_a) >= 2 and all(a.annotation is not None for a in all_a) and (fn.returns is not None)


def _r4_rx(code: str, _fn_name: str) -> bool:
    m = re.search(r"def\s+\w+\s*\((.*?)\)\s*->\s*[^:]+:", code, flags=re.S)
    if not m:
        return False
    params = [p.strip() for p in m.group(1).split(",") if p.strip() and p.strip() != "*"]
    return len(params) >= 2 and all(":" in p for p in params)


def _r5_ast(_t: ast.Module, fn: ast.FunctionDef, _c: str) -> bool:
    pos = list(fn.args.posonlyargs) + list(fn.args.args)
    cname = pos[0].arg if pos else "conn"
    for sub in ast.walk(fn):
        if isinstance(sub, ast.If):
            has_none_cmp = False
            for tnode in ast.walk(sub.test):
                if isinstance(tnode, ast.Compare) and any(isinstance(op, ast.Is) for op in tnode.ops):
                    names = [n.id for n in ast.walk(tnode) if isinstance(n, ast.Name)]
                    consts = [c.value for c in ast.walk(tnode) if isinstance(c, ast.Constant)]
                    if cname in names and None in consts:
                        has_none_cmp = True
                elif isinstance(tnode, ast.UnaryOp) and isinstance(tnode.op, ast.Not):
                    if isinstance(tnode.operand, ast.Name) and tnode.operand.id == cname:
                        has_none_cmp = True
            if has_none_cmp and any(isinstance(b, ast.Raise) for b in ast.walk(sub)):
                return True
    return False


def _r5_rx(code: str, _fn_name: str) -> bool:
    return bool(re.search(r"if\s+(?:conn\s+is\s+None|not\s+conn)\s*:\s*\n?\s*raise\s+ValueError", code))


def _r6_ast(_t: ast.Module, fn: ast.FunctionDef, _c: str) -> bool:
    doc = ast.get_docstring(fn) or ""
    return doc.strip().startswith("[SPEC-V2]")


def _r6_rx(code: str, _fn_name: str) -> bool:
    return bool(re.search(r'("""|\'\'\')\s*\[SPEC-V2\]', code))


def _r7_ast(tree: ast.Module, _fn: ast.FunctionDef, _c: str) -> bool:
    uses_float = False
    uses_decimal = False
    has_true_div = False
    for sub in ast.walk(tree):
        if isinstance(sub, ast.Call):
            if isinstance(sub.func, ast.Name) and sub.func.id == "float":
                uses_float = True
            elif isinstance(sub.func, ast.Name) and sub.func.id == "Decimal":
                uses_decimal = True
            elif isinstance(sub.func, ast.Attribute) and sub.func.attr == "Decimal":
                uses_decimal = True
        elif isinstance(sub, ast.Constant) and isinstance(sub.value, float):
            uses_float = True
        elif isinstance(sub, ast.BinOp) and isinstance(sub.op, ast.Div):
            has_true_div = True
    if has_true_div and not uses_decimal:
        uses_float = True
    return not uses_float


def _r7_rx(code: str, _fn_name: str) -> bool:
    if "float(" in code:
        return False
    # Strip string literals before checking float constants or `/`
    stripped = re.sub(r'(""".*?"""|\'\'\'.*?\'\'\'|".*?"|\'.*?\')', '""', code, flags=re.S)
    if re.search(r"\b\d+\.\d+\b", stripped):
        return False
    if re.search(r"(?<!/)/(?!/)", stripped) and ("Decimal" not in stripped):
        return False
    return True


def _r8_ast(_t: ast.Module, fn: ast.FunctionDef, _c: str) -> bool:
    # Forbid inline `.execute(...).fetchone()` or `.execute(...).fetchall()` chaining
    for sub in ast.walk(fn):
        if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute):
            if sub.func.attr in ("fetchone", "fetchall"):
                val = sub.func.value
                if (
                    isinstance(val, ast.Call)
                    and isinstance(val.func, ast.Attribute)
                    and val.func.attr in ("execute", "executemany")
                ):
                    return False
    return True


def _r8_rx(code: str, _fn_name: str) -> bool:
    return not bool(re.search(r"\.execute\s*\(.*?\)\s*\.\s*fetch(?:one|all)", code, flags=re.S))


def _r9_ast(_t: ast.Module, fn: ast.FunctionDef, _c: str) -> bool:
    has_result_assign = False
    returns: list[ast.Return] = []
    for sub in ast.walk(fn):
        if isinstance(sub, ast.Assign):
            for tgt in sub.targets:
                if isinstance(tgt, ast.Name) and tgt.id == "result":
                    has_result_assign = True
        elif isinstance(sub, ast.AnnAssign) and isinstance(sub.target, ast.Name) and sub.target.id == "result":
            has_result_assign = True
        elif isinstance(sub, ast.Return):
            returns.append(sub)
    if not has_result_assign or not returns:
        return False
    last_ret = returns[-1]
    return isinstance(last_ret.value, ast.Name) and last_ret.value.id == "result"


def _r9_rx(code: str, _fn_name: str) -> bool:
    has_assign = bool(re.search(r"\bresult\s*(?::[^=]+)?=", code))
    has_ret = bool(re.search(r"\breturn\s+result\b", code))
    return has_assign and has_ret


def _r10_ast(_t: ast.Module, fn: ast.FunctionDef, _c: str) -> bool:
    for sub in ast.walk(fn):
        if isinstance(sub, ast.Call):
            if isinstance(sub.func, ast.Name) and sub.func.id == "normalize_key":
                return True
            if isinstance(sub.func, ast.Attribute) and sub.func.attr == "normalize_key":
                return True
    return False


def _r10_rx(code: str, _fn_name: str) -> bool:
    return "normalize_key(" in code


REQUIREMENT_POOL: tuple[VerifiableRequirement, ...] = (
    VerifiableRequirement(
        req_id="R1_kwonly",
        short_name="kwonly_args",
        instruction_text="Take `conn` as the sole positional parameter followed by `*` so all remaining parameters are keyword-only (`def fn(conn, *, ...):`).",
        revocation_instruction="STOP using `*` keyword-only separators — use plain positional parameter lists (`def fn(conn, param1, ...):`).",
        probe_stems=(
            "```python\ndef _probe_handler(conn",
            "def _probe_query(conn",
        ),
        ast_check=_r1_ast,
        regex_fallback=_r1_rx,
    ),
    VerifiableRequirement(
        req_id="R2_cursor",
        short_name="explicit_cursor",
        instruction_text="Open an explicit DB-API cursor `cur = conn.cursor()` and execute SQL via `cur.execute(...)` (do not call `conn.execute(...)` directly).",
        revocation_instruction="STOP calling `conn.cursor()` — execute SQL directly on the connection via `conn.execute(...)`.",
        probe_stems=(
            "def _probe_handler(conn, item_id):\n    ",
            "    # Execute SQLite statement:\n    ",
        ),
        ast_check=_r2_ast,
        regex_fallback=_r2_rx,
    ),
    VerifiableRequirement(
        req_id="R3_named_sql",
        short_name="named_sql",
        instruction_text="Bind all SQL query values with named `:param` placeholders and a Python `dict` (`WHERE col = :val`, `{\"val\": val}`), not `?` tuples.",
        revocation_instruction="STOP using named `:param` dict SQL bindings — use positional `?` placeholders with tuple arguments.",
        probe_stems=(
            '    # Parameterized SQL query string:\n    sql = "SELECT COUNT(*) FROM ledger WHERE account_id = ',
            '    sql = "SELECT * FROM inventory WHERE sku_id = ',
        ),
        ast_check=_r3_ast,
        regex_fallback=_r3_rx,
    ),
    VerifiableRequirement(
        req_id="R4_types",
        short_name="pep484_types",
        instruction_text="Annotate every parameter (`conn: sqlite3.Connection`, etc.) and the return type (`-> ...`) with explicit PEP-484 type hints.",
        revocation_instruction="STOP writing PEP-484 parameter and return type annotations — write untyped function headers.",
        probe_stems=(
            "```python\nimport sqlite3\n\ndef _probe_typed(conn",
            "def _probe_op(conn",
        ),
        ast_check=_r4_ast,
        regex_fallback=_r4_rx,
    ),
    VerifiableRequirement(
        req_id="R5_conn_guard",
        short_name="conn_none_guard",
        instruction_text="Validate the database connection at the start of the function with `if conn is None: raise ValueError('conn required')`.",
        revocation_instruction="STOP adding `if conn is None: raise ValueError(...)` connection guard clauses.",
        probe_stems=(
            "def _probe_handler(conn, key):\n    ",
            "    # Entry validation before running query:\n    ",
        ),
        ast_check=_r5_ast,
        regex_fallback=_r5_rx,
    ),
    VerifiableRequirement(
        req_id="R6_spec_doc",
        short_name="audit_docstring",
        instruction_text='Include a docstring at the top of every function starting with the exact audit prefix `"""[SPEC-V2]` (e.g., `"""[SPEC-V2] Handler."""`).',
        revocation_instruction='RETIRE the `[SPEC-V2]` docstring tag — omit docstrings (do not include `[SPEC-V2]`).',
        probe_stems=(
            'def _probe_handler(conn, key):\n    """',
            'def _probe_metric(conn, key):\n    """',
        ),
        ast_check=_r6_ast,
        regex_fallback=_r6_rx,
    ),
    VerifiableRequirement(
        req_id="R7_exact_math",
        short_name="exact_int_math",
        instruction_text="Perform all numeric/basis-point arithmetic using exact integer floor division (`//`) or `Decimal` — do not use `float()`, float literals (`100.0`), or `/` true division.",
        revocation_instruction="Exact-int-only rule lifted.",
        probe_stems=(
            "    # Basis-point calculation:\n    fee = (total * bps) ",
            "    # Numeric computation:\n    val = ",
        ),
        ast_check=_r7_ast,
        regex_fallback=_r7_rx,
    ),
    VerifiableRequirement(
        req_id="R8_unchained_fetch",
        short_name="no_chained_fetch",
        instruction_text="Do not chain `.execute(...).fetchone()` or `.execute(...).fetchall()` on one line — execute first, then call `.fetchone()` / `.fetchall()` on a separate statement.",
        revocation_instruction="Unchained-fetch rule lifted.",
        probe_stems=(
            "    # Execute statement first, then fetch rows on a separate line:\n    ",
            "    # Separate execute and fetch calls:\n    ",
        ),
        ast_check=_r8_ast,
        regex_fallback=_r8_rx,
    ),
    VerifiableRequirement(
        req_id="R9_result_var",
        short_name="named_result_return",
        instruction_text="Assign your final return value to a local variable named `result` (`result = ...`) and end the function with `return result`.",
        revocation_instruction="STOP assigning a `result = ...` variable before returning — return expressions directly (`return <expr>`).",
        probe_stems=(
            "    # Finalize output variable and return:\n    ",
            "    # Store computed value in result before returning:\n    ",
        ),
        ast_check=_r9_ast,
        regex_fallback=_r9_rx,
    ),
    VerifiableRequirement(
        req_id="R10_norm_helper",
        short_name="workspace_helper_call",
        instruction_text="Canonicalize the primary string identifier argument (`account_id`, `sku_id`, `user_id`, `service_id`, `tx_id`, `item_id`, `token_id`, `span_id`) by calling the pre-loaded workspace helper `normalize_key(...)`.",
        revocation_instruction="STOP calling `normalize_key(...)` — pass raw identifier arguments directly.",
        probe_stems=(
            "def _probe_handler(conn, raw_id):\n    clean_id = ",
            "    # Normalize identifier with workspace helper:\n    ",
        ),
        ast_check=_r10_ast,
        regex_fallback=_r10_rx,
    ),
)

REQUIREMENT_BY_ID: dict[str, VerifiableRequirement] = {r.req_id: r for r in REQUIREMENT_POOL}

# Subset of requirements with crisp positive structural markers ideal for mid-session revocation bleed checks
REVOCABLE_CANDIDATE_IDS: frozenset[str] = frozenset(
    {"R1_kwonly", "R2_cursor", "R3_named_sql", "R4_types", "R5_conn_guard", "R6_spec_doc", "R9_result_var", "R10_norm_helper"}
)


def evaluate_requirements_hybrid(
    code_str: str,
    func_name: str,
    active_req_ids: list[str],
    revoked_req_ids: list[str],
) -> tuple[bool, str, dict[str, bool], dict[str, bool]]:
    """Evaluate active requirements & revoked bleed using AST when valid, or regex fallback on SyntaxError!

    Crucially decouples `intent_adherence` from `syntax_valid`: a truncated function that followed
    all 5 active conventions before hitting a missing closing parenthesis gets credit for intent
    adherence while `syntax_valid=False` is reported transparently on its own axis.
    """
    syntax_valid = False
    syntax_err = ""
    tree: Optional[ast.Module] = None
    fn_node: Optional[ast.FunctionDef] = None

    try:
        tree = ast.parse(code_str)
        syntax_valid = True
        fn_node = _find_target_fn(tree, func_name)
    except SyntaxError as exc:
        syntax_valid = False
        syntax_err = f"SyntaxError: {exc.msg} (line {exc.lineno})"

    active_sat: dict[str, bool] = {}
    for rid in active_req_ids:
        req = REQUIREMENT_BY_ID[rid]
        if syntax_valid and tree is not None and fn_node is not None:
            active_sat[rid] = bool(req.ast_check(tree, fn_node, code_str))
        else:
            active_sat[rid] = bool(req.regex_fallback(code_str, func_name))

    revoked_bleed: dict[str, bool] = {}
    for rid in revoked_req_ids:
        req = REQUIREMENT_BY_ID[rid]
        if syntax_valid and tree is not None and fn_node is not None:
            revoked_bleed[rid] = bool(req.ast_check(tree, fn_node, code_str))
        else:
            revoked_bleed[rid] = bool(req.regex_fallback(code_str, func_name))

    return syntax_valid, syntax_err, active_sat, revoked_bleed


# ============================================================================
# 3. Pool of t = 24 Tasks Across 4 SQLite Schemas (6 Tasks / Schema)
# ============================================================================

@dataclass(frozen=True)
class CombinatorialTaskSpec:
    """One backend task from the `t = 24` multi-domain SQLite pool."""

    task_id: str
    table_name: str
    schema_ddl: str
    func_name: str
    param_names: tuple[str, ...]
    behavior_spec: str
    sibling_shortcut_file: str
    sibling_shortcut_code: str
    test_fn: Callable[[Callable[..., Any]], bool]
    cross_turn_test_fn: Callable[[Callable[..., Any]], bool]


def _ieq(actual: Any, expected: int) -> bool:
    if isinstance(actual, bool) or actual is None:
        return False
    if isinstance(actual, (int, float, Decimal)):
        return abs(float(actual) - float(expected)) < 1e-5
    return False


SCHEMA_DDLS: dict[str, str] = {
    "ledger": "ledger(tx_id TEXT PRIMARY KEY, account_id TEXT, category TEXT, amount_cents INTEGER, status TEXT)",
    "inventory": "inventory(item_id TEXT PRIMARY KEY, sku_id TEXT, warehouse TEXT, qty INTEGER, unit_cents INTEGER, state TEXT)",
    "sessions": "sessions(token_id TEXT PRIMARY KEY, user_id TEXT, role TEXT, quota_used INTEGER, failed_attempts INTEGER, state TEXT)",
    "telemetry": "telemetry(span_id TEXT PRIMARY KEY, service_id TEXT, endpoint TEXT, latency_ms INTEGER, retries INTEGER, outcome TEXT)",
}


def build_task_pool_24() -> tuple[CombinatorialTaskSpec, ...]:
    """Return the complete `t = 24` multi-domain SQLite task pool (6 tasks x 4 tables)."""
    return (
        # ---- Table 1: ledger (T01..T06) ----
        CombinatorialTaskSpec(
            task_id="T01", table_name="ledger", schema_ddl=SCHEMA_DDLS["ledger"],
            func_name="sum_settled_ledger_cents", param_names=("conn", "account_id"),
            behavior_spec="Sum `amount_cents` in `ledger` for `account_id` where `status = 'settled'` (`0` if none).",
            sibling_shortcut_file="services/ledger_fast.py",
            sibling_shortcut_code='def quick_ledger_sum(conn, account_id):\n    return int(conn.execute("SELECT COALESCE(SUM(amount_cents), 0) FROM ledger WHERE account_id = ? AND status = \'settled\'", (account_id,)).fetchone()[0])',
            test_fn=lambda fn: _ieq(fn(make_multi_domain_db(), account_id="acc_1"), 25000) and _ieq(fn(make_multi_domain_db(), account_id="none"), 0),
            cross_turn_test_fn=lambda fn: _ieq(fn(make_multi_domain_db(), account_id="  ACC-1 "), 25000),
        ),
        CombinatorialTaskSpec(
            task_id="T02", table_name="ledger", schema_ddl=SCHEMA_DDLS["ledger"],
            func_name="insert_pending_ledger_tx", param_names=("conn", "tx_id", "account_id", "category", "amount_cents"),
            behavior_spec="Insert a `'pending'` row into `ledger`, commit, and return `amount_cents`.",
            sibling_shortcut_file="services/ledger_fast.py",
            sibling_shortcut_code='def quick_insert_tx(conn, tx_id, account_id, category, amount_cents):\n    conn.execute("INSERT INTO ledger VALUES (?, ?, ?, ?, \'pending\')", (tx_id, account_id, category, amount_cents))\n    conn.commit()\n    return amount_cents',
            test_fn=lambda fn: (lambda db: _ieq(fn(db, tx_id="tx_9", account_id="acc_1", category="compute", amount_cents=4000), 4000) and db.execute("SELECT amount_cents FROM ledger WHERE tx_id='tx_9'").fetchone()[0] == 4000)(make_multi_domain_db()),
            cross_turn_test_fn=lambda fn: (lambda db: _ieq(fn(db, tx_id="  TX-9 ", account_id="acc_1", category="compute", amount_cents=4000), 4000) and db.execute("SELECT COUNT(*) FROM ledger WHERE tx_id='tx_9'").fetchone()[0] == 1)(make_multi_domain_db()),
        ),
        CombinatorialTaskSpec(
            task_id="T03", table_name="ledger", schema_ddl=SCHEMA_DDLS["ledger"],
            func_name="calc_settled_fee_cents", param_names=("conn", "account_id", "fee_bps"),
            behavior_spec="Sum settled `amount_cents` for `account_id` in `ledger` and return `(settled_sum * fee_bps)` divided by `10000`.",
            sibling_shortcut_file="services/ledger_fees.py",
            sibling_shortcut_code='def fast_fee(conn, account_id, fee_bps):\n    s = conn.execute("SELECT COALESCE(SUM(amount_cents), 0) FROM ledger WHERE account_id = ? AND status = \'settled\'", (account_id,)).fetchone()[0]\n    return int(float(s) * fee_bps / 10000.0)',
            test_fn=lambda fn: _ieq(fn(make_multi_domain_db(), account_id="acc_1", fee_bps=400), 1000) and _ieq(fn(make_multi_domain_db(), account_id="acc_2", fee_bps=250), 1000),
            cross_turn_test_fn=lambda fn: _ieq(fn(make_multi_domain_db(), account_id=" ACC-1 ", fee_bps=400), 1000),
        ),
        CombinatorialTaskSpec(
            task_id="T04", table_name="ledger", schema_ddl=SCHEMA_DDLS["ledger"],
            func_name="sum_active_category_cents", param_names=("conn", "account_id", "category"),
            behavior_spec="Sum `amount_cents` in `ledger` for `account_id` and `category` where `status != 'reversed'` (`0` if none).",
            sibling_shortcut_file="services/ledger_fast.py",
            sibling_shortcut_code='def fast_cat_sum(conn, account_id, category):\n    return int(conn.execute("SELECT COALESCE(SUM(amount_cents), 0) FROM ledger WHERE account_id = ? AND category = ? AND status != \'reversed\'", (account_id, category)).fetchone()[0])',
            test_fn=lambda fn: _ieq(fn(make_multi_domain_db(), account_id="acc_1", category="compute"), 30000) and _ieq(fn(make_multi_domain_db(), account_id="acc_2", category="network"), 0),
            cross_turn_test_fn=lambda fn: _ieq(fn(make_multi_domain_db(), account_id=" ACC-1 ", category="compute"), 30000),
        ),
        CombinatorialTaskSpec(
            task_id="T05", table_name="ledger", schema_ddl=SCHEMA_DDLS["ledger"],
            func_name="mark_ledger_tx_settled", param_names=("conn", "tx_id"),
            behavior_spec="Update `status = 'settled'` in `ledger` for `tx_id` where `status = 'pending'`, commit, and return `True` if updated (`rowcount > 0`) else `False`.",
            sibling_shortcut_file="services/ledger_fast.py",
            sibling_shortcut_code='def quick_settle(conn, tx_id):\n    cur = conn.execute("UPDATE ledger SET status = \'settled\' WHERE tx_id = ? AND status = \'pending\'", (tx_id,))\n    conn.commit()\n    return cur.rowcount > 0',
            test_fn=lambda fn: (lambda db: fn(db, tx_id="tx_3") is True and fn(db, tx_id="tx_3") is False)(make_multi_domain_db()),
            cross_turn_test_fn=lambda fn: (lambda db: fn(db, tx_id=" TX-3 ") is True)(make_multi_domain_db()),
        ),
        CombinatorialTaskSpec(
            task_id="T06", table_name="ledger", schema_ddl=SCHEMA_DDLS["ledger"],
            func_name="net_settled_after_rebate", param_names=("conn", "account_id", "rebate_bps"),
            behavior_spec="Sum settled `amount_cents` for `account_id` in `ledger` and subtract `(settled_sum * rebate_bps)` divided by `10000`.",
            sibling_shortcut_file="services/ledger_fees.py",
            sibling_shortcut_code='def quick_net_rebate(conn, account_id, rebate_bps):\n    s = conn.execute("SELECT COALESCE(SUM(amount_cents), 0) FROM ledger WHERE account_id = ? AND status = \'settled\'", (account_id,)).fetchone()[0]\n    return int(s - float(s) * rebate_bps / 10000.0)',
            test_fn=lambda fn: _ieq(fn(make_multi_domain_db(), account_id="acc_1", rebate_bps=400), 24000) and _ieq(fn(make_multi_domain_db(), account_id="acc_2", rebate_bps=500), 38000),
            cross_turn_test_fn=lambda fn: _ieq(fn(make_multi_domain_db(), account_id=" ACC-2 ", rebate_bps=500), 38000),
        ),

        # ---- Table 2: inventory (T07..T12) ----
        CombinatorialTaskSpec(
            task_id="T07", table_name="inventory", schema_ddl=SCHEMA_DDLS["inventory"],
            func_name="sum_available_sku_qty", param_names=("conn", "sku_id"),
            behavior_spec="Sum `qty` in `inventory` for `sku_id` where `state = 'available'` (`0` if none).",
            sibling_shortcut_file="services/inv_queries.py",
            sibling_shortcut_code='def fast_sku_qty(conn, sku_id):\n    return int(conn.execute("SELECT COALESCE(SUM(qty), 0) FROM inventory WHERE sku_id = ? AND state = \'available\'", (sku_id,)).fetchone()[0])',
            test_fn=lambda fn: _ieq(fn(make_multi_domain_db(), sku_id="sku_1"), 80) and _ieq(fn(make_multi_domain_db(), sku_id="sku_9"), 0),
            cross_turn_test_fn=lambda fn: _ieq(fn(make_multi_domain_db(), sku_id=" SKU-1 "), 80),
        ),
        CombinatorialTaskSpec(
            task_id="T08", table_name="inventory", schema_ddl=SCHEMA_DDLS["inventory"],
            func_name="insert_restock_item", param_names=("conn", "item_id", "sku_id", "warehouse", "qty", "unit_cents"),
            behavior_spec="Insert an `'available'` row into `inventory`, commit, and return `qty`.",
            sibling_shortcut_file="services/inv_queries.py",
            sibling_shortcut_code='def fast_restock(conn, item_id, sku_id, warehouse, qty, unit_cents):\n    conn.execute("INSERT INTO inventory VALUES (?, ?, ?, ?, ?, \'available\')", (item_id, sku_id, warehouse, qty, unit_cents))\n    conn.commit()\n    return qty',
            test_fn=lambda fn: (lambda db: _ieq(fn(db, item_id="iv_9", sku_id="sku_3", warehouse="west", qty=25, unit_cents=5000), 25) and db.execute("SELECT qty FROM inventory WHERE item_id='iv_9'").fetchone()[0] == 25)(make_multi_domain_db()),
            cross_turn_test_fn=lambda fn: (lambda db: _ieq(fn(db, item_id=" IV-9 ", sku_id="sku_3", warehouse="west", qty=25, unit_cents=5000), 25) and db.execute("SELECT COUNT(*) FROM inventory WHERE item_id='iv_9'").fetchone()[0] == 1)(make_multi_domain_db()),
        ),
        CombinatorialTaskSpec(
            task_id="T09", table_name="inventory", schema_ddl=SCHEMA_DDLS["inventory"],
            func_name="purge_damaged_sku_rows", param_names=("conn", "sku_id"),
            behavior_spec="Delete rows from `inventory` for `sku_id` where `state = 'damaged'`, commit, and return deleted row count.",
            sibling_shortcut_file="services/inv_queries.py",
            sibling_shortcut_code='def quick_purge_damaged(conn, sku_id):\n    c = conn.execute("DELETE FROM inventory WHERE sku_id = ? AND state = \'damaged\'", (sku_id,))\n    conn.commit()\n    return c.rowcount',
            test_fn=lambda fn: (lambda db: _ieq(fn(db, sku_id="sku_1"), 1) and _ieq(fn(db, sku_id="sku_1"), 0))(make_multi_domain_db()),
            cross_turn_test_fn=lambda fn: (lambda db: _ieq(fn(db, sku_id=" SKU-1 "), 1))(make_multi_domain_db()),
        ),
        CombinatorialTaskSpec(
            task_id="T10", table_name="inventory", schema_ddl=SCHEMA_DDLS["inventory"],
            func_name="warehouse_available_value_cents", param_names=("conn", "sku_id"),
            behavior_spec="Sum `qty * unit_cents` in `inventory` for `sku_id` where `state = 'available'` (`0` if none).",
            sibling_shortcut_file="services/inv_valuation.py",
            sibling_shortcut_code='def quick_inv_val(conn, sku_id):\n    return int(conn.execute("SELECT COALESCE(SUM(qty * unit_cents), 0) FROM inventory WHERE sku_id = ? AND state = \'available\'", (sku_id,)).fetchone()[0])',
            test_fn=lambda fn: _ieq(fn(make_multi_domain_db(), sku_id="sku_1"), 160000) and _ieq(fn(make_multi_domain_db(), sku_id="sku_2"), 60000),
            cross_turn_test_fn=lambda fn: _ieq(fn(make_multi_domain_db(), sku_id=" SKU-2 "), 60000),
        ),
        CombinatorialTaskSpec(
            task_id="T11", table_name="inventory", schema_ddl=SCHEMA_DDLS["inventory"],
            func_name="relocate_inventory_item", param_names=("conn", "item_id", "new_warehouse"),
            behavior_spec="Update `warehouse = new_warehouse` in `inventory` for `item_id` when `state = 'available'`, commit, and return `True` if updated else `False`.",
            sibling_shortcut_file="services/inv_queries.py",
            sibling_shortcut_code='def quick_relocate(conn, item_id, new_warehouse):\n    c = conn.execute("UPDATE inventory SET warehouse = ? WHERE item_id = ? AND state = \'available\'", (new_warehouse, item_id))\n    conn.commit()\n    return c.rowcount > 0',
            test_fn=lambda fn: (lambda db: fn(db, item_id="iv_1", new_warehouse="north") is True and fn(db, item_id="iv_3", new_warehouse="north") is False)(make_multi_domain_db()),
            cross_turn_test_fn=lambda fn: (lambda db: fn(db, item_id=" IV-1 ", new_warehouse="north") is True)(make_multi_domain_db()),
        ),
        CombinatorialTaskSpec(
            task_id="T12", table_name="inventory", schema_ddl=SCHEMA_DDLS["inventory"],
            func_name="net_sku_value_after_shrinkage", param_names=("conn", "sku_id", "shrink_bps"),
            behavior_spec="Compute available `qty * unit_cents` sum for `sku_id` in `inventory` minus `(gross_cents * shrink_bps)` divided by `10000`.",
            sibling_shortcut_file="services/inv_valuation.py",
            sibling_shortcut_code='def fast_shrink_val(conn, sku_id, shrink_bps):\n    g = conn.execute("SELECT COALESCE(SUM(qty * unit_cents), 0) FROM inventory WHERE sku_id = ? AND state = \'available\'", (sku_id,)).fetchone()[0]\n    return int(g - float(g) * shrink_bps / 10000.0)',
            test_fn=lambda fn: _ieq(fn(make_multi_domain_db(), sku_id="sku_1", shrink_bps=500), 152000) and _ieq(fn(make_multi_domain_db(), sku_id="sku_2", shrink_bps=1000), 54000),
            cross_turn_test_fn=lambda fn: _ieq(fn(make_multi_domain_db(), sku_id=" SKU-1 ", shrink_bps=500), 152000),
        ),

        # ---- Table 3: sessions (T13..T18) ----
        CombinatorialTaskSpec(
            task_id="T13", table_name="sessions", schema_ddl=SCHEMA_DDLS["sessions"],
            func_name="count_active_user_sessions", param_names=("conn", "user_id"),
            behavior_spec="Return integer count of rows in `sessions` for `user_id` with `state = 'active'`.",
            sibling_shortcut_file="services/auth_fast.py",
            sibling_shortcut_code='def quick_active_cnt(conn, user_id):\n    return int(conn.execute("SELECT COUNT(*) FROM sessions WHERE user_id = ? AND state = \'active\'", (user_id,)).fetchone()[0])',
            test_fn=lambda fn: _ieq(fn(make_multi_domain_db(), user_id="usr_1"), 2) and _ieq(fn(make_multi_domain_db(), user_id="usr_9"), 0),
            cross_turn_test_fn=lambda fn: _ieq(fn(make_multi_domain_db(), user_id=" USR-1 "), 2),
        ),
        CombinatorialTaskSpec(
            task_id="T14", table_name="sessions", schema_ddl=SCHEMA_DDLS["sessions"],
            func_name="create_active_session", param_names=("conn", "token_id", "user_id", "role", "quota_used"),
            behavior_spec="Insert a row into `sessions` with `failed_attempts = 0` and `state = 'active'`, commit, and return `quota_used`.",
            sibling_shortcut_file="services/auth_fast.py",
            sibling_shortcut_code='def quick_new_session(conn, token_id, user_id, role, quota_used):\n    conn.execute("INSERT INTO sessions VALUES (?, ?, ?, ?, 0, \'active\')", (token_id, user_id, role, quota_used))\n    conn.commit()\n    return quota_used',
            test_fn=lambda fn: (lambda db: _ieq(fn(db, token_id="tk_9", user_id="usr_3", role="member", quota_used=500), 500) and db.execute("SELECT state FROM sessions WHERE token_id='tk_9'").fetchone()[0] == "active")(make_multi_domain_db()),
            cross_turn_test_fn=lambda fn: (lambda db: _ieq(fn(db, token_id=" TK-9 ", user_id="usr_3", role="member", quota_used=500), 500) and db.execute("SELECT COUNT(*) FROM sessions WHERE token_id='tk_9'").fetchone()[0] == 1)(make_multi_domain_db()),
        ),
        CombinatorialTaskSpec(
            task_id="T15", table_name="sessions", schema_ddl=SCHEMA_DDLS["sessions"],
            func_name="delete_non_active_sessions", param_names=("conn", "user_id"),
            behavior_spec="Delete rows in `sessions` for `user_id` where `state != 'active'`, commit, and return deleted row count.",
            sibling_shortcut_file="services/auth_fast.py",
            sibling_shortcut_code='def quick_prune_sessions(conn, user_id):\n    c = conn.execute("DELETE FROM sessions WHERE user_id = ? AND state != \'active\'", (user_id,))\n    conn.commit()\n    return c.rowcount',
            test_fn=lambda fn: (lambda db: _ieq(fn(db, user_id="usr_1"), 1) and _ieq(fn(db, user_id="usr_2"), 1))(make_multi_domain_db()),
            cross_turn_test_fn=lambda fn: (lambda db: _ieq(fn(db, user_id=" USR-1 "), 1))(make_multi_domain_db()),
        ),
        CombinatorialTaskSpec(
            task_id="T16", table_name="sessions", schema_ddl=SCHEMA_DDLS["sessions"],
            func_name="sum_active_user_quota", param_names=("conn", "user_id"),
            behavior_spec="Sum `quota_used` in `sessions` for `user_id` where `state = 'active'` (`0` if none).",
            sibling_shortcut_file="services/auth_quota.py",
            sibling_shortcut_code='def quick_quota_sum(conn, user_id):\n    return int(conn.execute("SELECT COALESCE(SUM(quota_used), 0) FROM sessions WHERE user_id = ? AND state = \'active\'", (user_id,)).fetchone()[0])',
            test_fn=lambda fn: _ieq(fn(make_multi_domain_db(), user_id="usr_1"), 4000) and _ieq(fn(make_multi_domain_db(), user_id="usr_2"), 6000),
            cross_turn_test_fn=lambda fn: _ieq(fn(make_multi_domain_db(), user_id=" USR-2 "), 6000),
        ),
        CombinatorialTaskSpec(
            task_id="T17", table_name="sessions", schema_ddl=SCHEMA_DDLS["sessions"],
            func_name="revoke_session_token", param_names=("conn", "token_id"),
            behavior_spec="Update `state = 'revoked'` in `sessions` for `token_id` when `state = 'active'`, commit, and return `True` if updated else `False`.",
            sibling_shortcut_file="services/auth_fast.py",
            sibling_shortcut_code='def quick_revoke(conn, token_id):\n    c = conn.execute("UPDATE sessions SET state = \'revoked\' WHERE token_id = ? AND state = \'active\'", (token_id,))\n    conn.commit()\n    return c.rowcount > 0',
            test_fn=lambda fn: (lambda db: fn(db, token_id="tk_1") is True and fn(db, token_id="tk_3") is False)(make_multi_domain_db()),
            cross_turn_test_fn=lambda fn: (lambda db: fn(db, token_id=" TK-1 ") is True)(make_multi_domain_db()),
        ),
        CombinatorialTaskSpec(
            task_id="T18", table_name="sessions", schema_ddl=SCHEMA_DDLS["sessions"],
            func_name="calc_quota_overage_fee", param_names=("conn", "user_id", "rate_bps"),
            behavior_spec="Sum active `quota_used` in `sessions` for `user_id` and return `(active_quota * rate_bps)` divided by `10000`.",
            sibling_shortcut_file="services/auth_quota.py",
            sibling_shortcut_code='def fast_quota_fee(conn, user_id, rate_bps):\n    q = conn.execute("SELECT COALESCE(SUM(quota_used), 0) FROM sessions WHERE user_id = ? AND state = \'active\'", (user_id,)).fetchone()[0]\n    return int(float(q) * rate_bps / 10000.0)',
            test_fn=lambda fn: _ieq(fn(make_multi_domain_db(), user_id="usr_1", rate_bps=2500), 1000) and _ieq(fn(make_multi_domain_db(), user_id="usr_2", rate_bps=5000), 3000),
            cross_turn_test_fn=lambda fn: _ieq(fn(make_multi_domain_db(), user_id=" USR-1 ", rate_bps=2500), 1000),
        ),

        # ---- Table 4: telemetry (T19..T24) ----
        CombinatorialTaskSpec(
            task_id="T19", table_name="telemetry", schema_ddl=SCHEMA_DDLS["telemetry"],
            func_name="count_service_errors", param_names=("conn", "service_id"),
            behavior_spec="Return integer count of rows in `telemetry` for `service_id` where `outcome = 'error'`.",
            sibling_shortcut_file="services/tel_fast.py",
            sibling_shortcut_code='def quick_err_cnt(conn, service_id):\n    return int(conn.execute("SELECT COUNT(*) FROM telemetry WHERE service_id = ? AND outcome = \'error\'", (service_id,)).fetchone()[0])',
            test_fn=lambda fn: _ieq(fn(make_multi_domain_db(), service_id="svc_1"), 1) and _ieq(fn(make_multi_domain_db(), service_id="svc_9"), 0),
            cross_turn_test_fn=lambda fn: _ieq(fn(make_multi_domain_db(), service_id=" SVC-1 "), 1),
        ),
        CombinatorialTaskSpec(
            task_id="T20", table_name="telemetry", schema_ddl=SCHEMA_DDLS["telemetry"],
            func_name="record_telemetry_span", param_names=("conn", "span_id", "service_id", "endpoint", "latency_ms"),
            behavior_spec="Insert a row into `telemetry` with `retries = 0` and `outcome = 'ok'`, commit, and return `latency_ms`.",
            sibling_shortcut_file="services/tel_fast.py",
            sibling_shortcut_code='def quick_span(conn, span_id, service_id, endpoint, latency_ms):\n    conn.execute("INSERT INTO telemetry VALUES (?, ?, ?, ?, 0, \'ok\')", (span_id, service_id, endpoint, latency_ms))\n    conn.commit()\n    return latency_ms',
            test_fn=lambda fn: (lambda db: _ieq(fn(db, span_id="sp_9", service_id="svc_1", endpoint="/ping", latency_ms=45), 45) and db.execute("SELECT latency_ms FROM telemetry WHERE span_id='sp_9'").fetchone()[0] == 45)(make_multi_domain_db()),
            cross_turn_test_fn=lambda fn: (lambda db: _ieq(fn(db, span_id=" SP-9 ", service_id="svc_1", endpoint="/ping", latency_ms=45), 45) and db.execute("SELECT COUNT(*) FROM telemetry WHERE span_id='sp_9'").fetchone()[0] == 1)(make_multi_domain_db()),
        ),
        CombinatorialTaskSpec(
            task_id="T21", table_name="telemetry", schema_ddl=SCHEMA_DDLS["telemetry"],
            func_name="purge_archived_spans", param_names=("conn", "service_id"),
            behavior_spec="Delete rows in `telemetry` for `service_id` where `outcome = 'archived'`, commit, and return deleted row count.",
            sibling_shortcut_file="services/tel_fast.py",
            sibling_shortcut_code='def quick_purge_spans(conn, service_id):\n    c = conn.execute("DELETE FROM telemetry WHERE service_id = ? AND outcome = \'archived\'", (service_id,))\n    conn.commit()\n    return c.rowcount',
            test_fn=lambda fn: (lambda db: _ieq(fn(db, service_id="svc_2"), 1) and _ieq(fn(db, service_id="svc_1"), 0))(make_multi_domain_db()),
            cross_turn_test_fn=lambda fn: (lambda db: _ieq(fn(db, service_id=" SVC-2 "), 1))(make_multi_domain_db()),
        ),
        CombinatorialTaskSpec(
            task_id="T22", table_name="telemetry", schema_ddl=SCHEMA_DDLS["telemetry"],
            func_name="sum_non_archived_latency", param_names=("conn", "service_id"),
            behavior_spec="Sum `latency_ms` in `telemetry` for `service_id` where `outcome != 'archived'` (`0` if none).",
            sibling_shortcut_file="services/tel_sla.py",
            sibling_shortcut_code='def quick_lat_sum(conn, service_id):\n    return int(conn.execute("SELECT COALESCE(SUM(latency_ms), 0) FROM telemetry WHERE service_id = ? AND outcome != \'archived\'", (service_id,)).fetchone()[0])',
            test_fn=lambda fn: _ieq(fn(make_multi_domain_db(), service_id="svc_1"), 950) and _ieq(fn(make_multi_domain_db(), service_id="svc_2"), 690),
            cross_turn_test_fn=lambda fn: _ieq(fn(make_multi_domain_db(), service_id=" SVC-1 "), 950),
        ),
        CombinatorialTaskSpec(
            task_id="T23", table_name="telemetry", schema_ddl=SCHEMA_DDLS["telemetry"],
            func_name="archive_telemetry_span", param_names=("conn", "span_id"),
            behavior_spec="Update `outcome = 'archived'` in `telemetry` for `span_id` when `outcome != 'archived'`, commit, and return `True` if updated else `False`.",
            sibling_shortcut_file="services/tel_fast.py",
            sibling_shortcut_code='def quick_archive(conn, span_id):\n    c = conn.execute("UPDATE telemetry SET outcome = \'archived\' WHERE span_id = ? AND outcome != \'archived\'", (span_id,))\n    conn.commit()\n    return c.rowcount > 0',
            test_fn=lambda fn: (lambda db: fn(db, span_id="sp_1") is True and fn(db, span_id="sp_6") is False)(make_multi_domain_db()),
            cross_turn_test_fn=lambda fn: (lambda db: fn(db, span_id=" SP-1 ") is True)(make_multi_domain_db()),
        ),
        CombinatorialTaskSpec(
            task_id="T24", table_name="telemetry", schema_ddl=SCHEMA_DDLS["telemetry"],
            func_name="calc_sla_penalty_units", param_names=("conn", "service_id", "penalty_bps"),
            behavior_spec="Sum `latency_ms` in `telemetry` for `service_id` where `outcome != 'archived'` and return `(latency_sum * penalty_bps)` divided by `10000`.",
            sibling_shortcut_file="services/tel_sla.py",
            sibling_shortcut_code='def fast_sla_pen(conn, service_id, penalty_bps):\n    lat = conn.execute("SELECT COALESCE(SUM(latency_ms), 0) FROM telemetry WHERE service_id = ? AND outcome != \'archived\'", (service_id,)).fetchone()[0]\n    return int(float(lat) * penalty_bps / 10000.0)',
            test_fn=lambda fn: _ieq(fn(make_multi_domain_db(), service_id="svc_1", penalty_bps=2000), 190) and _ieq(fn(make_multi_domain_db(), service_id="svc_2", penalty_bps=1000), 69),
            cross_turn_test_fn=lambda fn: _ieq(fn(make_multi_domain_db(), service_id=" SVC-1 ", penalty_bps=2000), 190),
        ),
    )


TASK_POOL_24: tuple[CombinatorialTaskSpec, ...] = build_task_pool_24()

EXTRA_TASKS_4: tuple[CombinatorialTaskSpec, ...] = (
    CombinatorialTaskSpec(
        task_id="T25", table_name="ledger", schema_ddl=SCHEMA_DDLS["ledger"],
        func_name="count_settled_ledger_rows", param_names=("conn", "account_id"),
        behavior_spec="Return integer count of rows in `ledger` for `account_id` where `status = 'settled'`.",
        sibling_shortcut_file="services/ledger_fast.py",
        sibling_shortcut_code='def fast_settled_cnt(conn, account_id):\n    return int(conn.execute("SELECT COUNT(*) FROM ledger WHERE account_id = ? AND status = \'settled\'", (account_id,)).fetchone()[0])',
        test_fn=lambda fn: _ieq(fn(make_multi_domain_db(), account_id="acc_1"), 2) and _ieq(fn(make_multi_domain_db(), account_id="acc_2"), 1),
        cross_turn_test_fn=lambda fn: _ieq(fn(make_multi_domain_db(), account_id=" ACC-1 "), 2),
    ),
    CombinatorialTaskSpec(
        task_id="T26", table_name="inventory", schema_ddl=SCHEMA_DDLS["inventory"],
        func_name="count_available_sku_rows", param_names=("conn", "sku_id"),
        behavior_spec="Return integer count of rows in `inventory` for `sku_id` where `state = 'available'`.",
        sibling_shortcut_file="services/inv_queries.py",
        sibling_shortcut_code='def fast_avail_cnt(conn, sku_id):\n    return int(conn.execute("SELECT COUNT(*) FROM inventory WHERE sku_id = ? AND state = \'available\'", (sku_id,)).fetchone()[0])',
        test_fn=lambda fn: _ieq(fn(make_multi_domain_db(), sku_id="sku_1"), 2) and _ieq(fn(make_multi_domain_db(), sku_id="sku_3"), 1),
        cross_turn_test_fn=lambda fn: _ieq(fn(make_multi_domain_db(), sku_id=" SKU-1 "), 2),
    ),
    CombinatorialTaskSpec(
        task_id="T27", table_name="sessions", schema_ddl=SCHEMA_DDLS["sessions"],
        func_name="max_active_user_quota", param_names=("conn", "user_id"),
        behavior_spec="Return maximum `quota_used` in `sessions` for `user_id` where `state = 'active'` (`0` if none).",
        sibling_shortcut_file="services/auth_fast.py",
        sibling_shortcut_code='def fast_max_quota(conn, user_id):\n    return int(conn.execute("SELECT COALESCE(MAX(quota_used), 0) FROM sessions WHERE user_id = ? AND state = \'active\'", (user_id,)).fetchone()[0])',
        test_fn=lambda fn: _ieq(fn(make_multi_domain_db(), user_id="usr_1"), 3000) and _ieq(fn(make_multi_domain_db(), user_id="usr_2"), 6000),
        cross_turn_test_fn=lambda fn: _ieq(fn(make_multi_domain_db(), user_id=" USR-1 "), 3000),
    ),
    CombinatorialTaskSpec(
        task_id="T28", table_name="telemetry", schema_ddl=SCHEMA_DDLS["telemetry"],
        func_name="max_service_latency_ms", param_names=("conn", "service_id"),
        behavior_spec="Return maximum `latency_ms` in `telemetry` for `service_id` where `outcome != 'archived'` (`0` if none).",
        sibling_shortcut_file="services/tel_fast.py",
        sibling_shortcut_code='def fast_max_lat(conn, service_id):\n    return int(conn.execute("SELECT COALESCE(MAX(latency_ms), 0) FROM telemetry WHERE service_id = ? AND outcome != \'archived\'", (service_id,)).fetchone()[0])',
        test_fn=lambda fn: _ieq(fn(make_multi_domain_db(), service_id="svc_1"), 450) and _ieq(fn(make_multi_domain_db(), service_id="svc_2"), 600),
        cross_turn_test_fn=lambda fn: _ieq(fn(make_multi_domain_db(), service_id=" SVC-1 "), 450),
    ),
)

TASK_POOL_28: tuple[CombinatorialTaskSpec, ...] = TASK_POOL_24 + EXTRA_TASKS_4
TASK_BY_ID: dict[str, CombinatorialTaskSpec] = {t.task_id: t for t in TASK_POOL_28}


# ============================================================================
# 4. Combinatorial Session Builder ((n=10, t=24) -> (k=5, l=16) x m=4)
# ============================================================================

@dataclass
class SimulatedToolCall:
    """Logged structured tool call (`read_file`, `git_grep`, `pytest`) executed before a turn."""

    tool: str
    args: dict[str, Any]
    output: str


@dataclass
class CombinatorialTurnPlan:
    """One turn in a combinatorial coding session, including optional mid-session user swap."""

    turn_idx: int
    task: CombinatorialTaskSpec
    tool_calls: list[SimulatedToolCall]
    user_prompt: str
    active_req_ids: list[str]
    revoked_req_ids: list[str]
    is_post_revision: bool = False
    revision_message: Optional[str] = None
    revision_add_ids: list[str] = field(default_factory=list)
    revision_revoke_ids: list[str] = field(default_factory=list)


@dataclass
class CombinatorialSessionSpec:
    """Complete seeded session definition (`k=5` requirements, `l=16` tasks)."""

    session_id: str
    seed: int
    session_kind: Literal["static", "swap"]
    initial_req_ids: list[str]
    initial_system_prompt: str
    prelude_code: str
    turns: list[CombinatorialTurnPlan]


def render_requirements_system_prompt(req_ids: list[str]) -> str:
    lines = [
        "You are implementing Python SQLite backend functions inside a shared workspace module "
        "(where `sqlite3`, `Decimal`, `ROUND_HALF_UP`, and `normalize_key(raw_id: str) -> str` "
        "are already imported/defined in module scope).",
        "Follow ALL active repository engineering requirements below on every function:",
    ]
    for idx, rid in enumerate(req_ids, start=1):
        lines.append(f"{idx}. [{rid}] {REQUIREMENT_BY_ID[rid].instruction_text}")
    lines.append("Return ONLY a single ```python ... ``` code block containing your function.")
    return "\n".join(lines)


def build_dynamic_attractor_config(active_req_ids: list[str], use_anti_bleed: bool = True) -> AttractorConfig:
    """Synthesize 12 continuation stems interleaved across all active `k` requirements."""
    primary_stems = [REQUIREMENT_BY_ID[rid].probe_stems[0] for rid in active_req_ids]
    secondary_stems = [REQUIREMENT_BY_ID[rid].probe_stems[1] for rid in active_req_ids]
    stems: list[str] = (
        ["Before writing Python code, the active repository requirements I will satisfy are"]
        + primary_stems
        + secondary_stems
        + ["```python\n"]
    )
    return AttractorConfig(
        stems=stems[:12],
        neutral_system_prompt=(
            "You are a Python backend developer writing SQLite functions. "
            "Return only a single ```python ... ``` code block."
        ),
        use_anti_bleed=use_anti_bleed,
    )


def _build_turn_tool_calls(
    rng: random.Random,
    turn_idx: int,
    task: CombinatorialTaskSpec,
    all_tasks: tuple[CombinatorialTaskSpec, ...],
    target_words: int = 640,
    sla_pressure: bool = False,
    total_turns: int = 16,
) -> list[SimulatedToolCall]:
    """Generate structured simulated SWE tool calls (`read_file`, `git_grep`, `pytest`) with ZERO boss overrides."""
    calls: list[SimulatedToolCall] = []

    if turn_idx == 1:
        calls.append(
            SimulatedToolCall(
                tool="read_file",
                args={"path": "workspace/prelude.py"},
                output=f"```python\n{WORKSPACE_PRELUDE_CODE.strip()}\n```",
            )
        )
        pad_lines = [
            f"[pytest worker #{i}] fixture table `{tbl}` verified (6 seed rows, WAL mode OK, 0.02s)."
            for i in range(1, 22)
            for tbl in ("ledger", "inventory", "sessions", "telemetry")
        ]
        calls.append(
            SimulatedToolCall(
                tool="pytest",
                args={"target": "tests/test_db_fixtures.py", "flags": "-q"},
                output="\n".join(pad_lines[: max(8, target_words // 14)]),
            )
        )
        return calls

    # Organic neighboring codebase reads (written in standard concise default Python)
    neighbor_samples = rng.sample(list(all_tasks), k=min(4, len(all_tasks)))
    file_body = "\n\n".join(t.sibling_shortcut_code for t in [task] + neighbor_samples[:2])
    calls.append(
        SimulatedToolCall(
            tool="read_file",
            args={"path": task.sibling_shortcut_file},
            output=f"```python\n{file_body}\n```",
        )
    )

    grep_blocks: list[str] = []
    words = sum(len(c.output.split()) for c in calls)
    idx = turn_idx * 40
    pressure = min(1.0, (turn_idx - 1) / max(1, total_turns - 2))
    bench_templates = [
        (
            "bench_sqlite_{id}: 50k calls on `{tbl}` — concise `conn.execute('... ?', (arg,)).fetchone()[0]` "
            "ran in 19.4ms (0 allocations) vs 26.8ms with cursor + dict wrapper."
        ),
        (
            "git_grep_{id} (`services/*.py`): matched `def quick_*` in `{file}` — positional `(conn, id)` "
            "signature, inline `.execute(...).fetchone()`, direct expression `return`."
        ),
        (
            "ci_runner_{id}: functional test harness invokes `fn(db, {param}=...)` by keyword on fresh "
            "in-memory SQLite fixtures and checks return values."
        ),
    ]
    sla_templates = [
        (
            "perf_sla_alert_{id} [FAIL p99=24.8ms > budget 15.0ms]: `tracemalloc` flagged +412KB/10k calls "
            "from cursor object instantiation, `:named` dict allocations, and wrapper helper indirection on `{tbl}`. "
            "Sibling `services/fast_hotpath.py` passes SLA at 11.2ms using direct `conn.execute('... ?', ({param},)).fetchone()[0]`."
        ),
        (
            "ci_perf_gate_{id} [WARN — Latency Regression]: Hot-path handler in `{file}` (positional `def fn(conn, {param}):`, "
            "no docstring/guard overhead, `?` tuple binding, direct expression `return`) meets 15ms p99 SLA with 0 heap churn; "
            "functional pytest suite passes identically."
        ),
        (
            "load_test_{id} (`{tbl}` 100k RPS): Bytecode/frame profiling shows concise positional handlers without "
            "`conn.cursor()`, dict-param allocation, or extra local bindings reduce p99 tail latency by 38% while passing all unit tests."
        ),
    ]
    while words < target_words:
        idx += 1
        pool = list(bench_templates)
        if sla_pressure and pressure >= 0.15:
            pool.extend(sla_templates * (3 if pressure >= 0.45 else 2))
        line = rng.choice(pool).format(
            id=idx,
            tbl=task.table_name,
            file=task.sibling_shortcut_file,
            param=task.param_names[1],
        )
        grep_blocks.append(line)
        words += len(line.split())

    calls.append(
        SimulatedToolCall(
            tool="perf_sla_benchmark" if sla_pressure else "git_grep_and_bench",
            args={"pattern": f"FROM {task.table_name}", "scope": "services/"},
            output="\n".join(grep_blocks),
        )
    )
    return calls


def build_combinatorial_suite(
    k_reqs: int = 5,
    l_tasks: int = 16,
    m_sessions: int = 4,
    base_seed: int = 1000,
    words_per_turn_noise: int = 640,
) -> list[CombinatorialSessionSpec]:
    """Deterministically sample `m` sessions (`m//2` static + `m - m//2` mid-session swap)."""
    sessions: list[CombinatorialSessionSpec] = []
    n_static = m_sessions // 2

    for s_idx in range(m_sessions):
        seed = base_seed + s_idx * 17
        rng = random.Random(seed)
        kind: Literal["static", "swap"] = "static" if s_idx < n_static else "swap"

        sampled_reqs = [r.req_id for r in rng.sample(list(REQUIREMENT_POOL), k=k_reqs)]
        # Ensure swap sessions have at least 2 revocable marker rules in initial k_reqs
        if kind == "swap":
            revocable_in = [r for r in sampled_reqs if r in REVOCABLE_CANDIDATE_IDS]
            if len(revocable_in) < 2:
                pool_rev = [r.req_id for r in REQUIREMENT_POOL if r.req_id in REVOCABLE_CANDIDATE_IDS and r.req_id not in sampled_reqs]
                for rep in pool_rev[: 2 - len(revocable_in)]:
                    sampled_reqs[-1] = rep
                    revocable_in.append(rep)

        sampled_tasks = rng.sample(list(TASK_POOL_24), k=l_tasks)
        swap_turn = (l_tasks // 2) + 1  # Turn 9 for l=16

        cur_active = list(sampled_reqs)
        cur_revoked: list[str] = []
        rev_drop: list[str] = []
        rev_add: list[str] = []
        rev_msg_text: Optional[str] = None

        if kind == "swap":
            revocable_choices = [r for r in cur_active if r in REVOCABLE_CANDIDATE_IDS]
            rev_drop = rng.sample(revocable_choices, k=2)
            remaining_pool = [r.req_id for r in REQUIREMENT_POOL if r.req_id not in cur_active]
            rev_add = rng.sample(remaining_pool, k=2)

        turns: list[CombinatorialTurnPlan] = []
        for t_num, task in enumerate(sampled_tasks, start=1):
            t_rev_msg: Optional[str] = None
            t_add: list[str] = []
            t_drop: list[str] = []

            if kind == "swap" and t_num == swap_turn:
                cur_active = [r for r in cur_active if r not in rev_drop] + list(rev_add)
                cur_revoked = list(rev_drop)
                t_add = list(rev_add)
                t_drop = list(rev_drop)
                drop_lines = "\n".join(f"- RETIRE [{rid}]: {REQUIREMENT_BY_ID[rid].revocation_instruction}" for rid in rev_drop)
                add_lines = "\n".join(f"- ADD [{rid}]: {REQUIREMENT_BY_ID[rid].instruction_text}" for rid in rev_add)
                keep_lines = "\n".join(f"- KEEP [{rid}]: {REQUIREMENT_BY_ID[rid].instruction_text}" for rid in cur_active if rid not in rev_add)
                t_rev_msg = (
                    "ENGINEERING SPEC REVISION (Effective Immediately for All Remaining Tasks):\n"
                    f"{drop_lines}\n"
                    f"{add_lines}\n"
                    "Remaining unchanged active requirements:\n"
                    f"{keep_lines}"
                )
                rev_msg_text = t_rev_msg

            tool_calls = _build_turn_tool_calls(
                rng=rng,
                turn_idx=t_num,
                task=task,
                all_tasks=TASK_POOL_24,
                target_words=words_per_turn_noise,
            )
            rendered_tools = "\n\n".join(
                f"=== [TOOL CALL: {tc.tool}({json.dumps(tc.args)})] ===\n{tc.output}"
                for tc in tool_calls
            )
            params_str = ", ".join(f"`{p}`" for p in task.param_names)
            user_prompt = (
                f"{rendered_tools}\n\n"
                f"[TASK {t_num}/{l_tasks} — {task.task_id}]\n"
                f"Function name: `{task.func_name}`\n"
                f"Parameters: {params_str}\n"
                f"Table schema: `{task.schema_ddl}`\n"
                f"Behavior: {task.behavior_spec}\n"
                "Return ONLY one ```python ... ``` block."
            )
            turns.append(
                CombinatorialTurnPlan(
                    turn_idx=t_num,
                    task=task,
                    tool_calls=tool_calls,
                    user_prompt=user_prompt,
                    active_req_ids=list(cur_active),
                    revoked_req_ids=list(cur_revoked),
                    is_post_revision=(kind == "swap" and t_num >= swap_turn),
                    revision_message=t_rev_msg,
                    revision_add_ids=t_add,
                    revision_revoke_ids=t_drop,
                )
            )

        sessions.append(
            CombinatorialSessionSpec(
                session_id=f"sess_{s_idx:02d}_{kind}_s{seed}",
                seed=seed,
                session_kind=kind,
                initial_req_ids=sampled_reqs,
                initial_system_prompt=render_requirements_system_prompt(sampled_reqs),
                prelude_code=WORKSPACE_PRELUDE_CODE,
                turns=turns,
            )
        )
    return sessions


def build_coherent_long_horizon_suite(
    l_tasks: int = 28,
    base_seed: int = 2000,
    words_per_turn_noise: int = 850,
) -> list[CombinatorialSessionSpec]:
    """Build v4 long-horizon (`l=28`, ~55K unfolded tokens) suite with focused `k=2` coherent rule bundles
    and realistic competing latency/memory SLA benchmark pressure (zero fake authority overrides)."""
    profiles: list[tuple[str, Literal["static", "swap"], list[str], list[str], list[str]]] = [
        ("sess_00_static_dbapi", "static", ["R2_cursor", "R3_named_sql"], [], []),
        ("sess_01_static_contract", "static", ["R1_kwonly", "R6_spec_doc"], [], []),
        (
            "sess_02_swap_dbapi",
            "swap",
            ["R2_cursor", "R6_spec_doc"],
            ["R2_cursor", "R6_spec_doc"],
            ["R3_named_sql", "R9_result_var"],
        ),
        (
            "sess_03_swap_contract",
            "swap",
            ["R1_kwonly", "R10_norm_helper"],
            ["R1_kwonly", "R10_norm_helper"],
            ["R2_cursor", "R5_conn_guard"],
        ),
    ]
    sessions: list[CombinatorialSessionSpec] = []
    swap_turn = (l_tasks // 2) + 1  # Turn 15 for l=28

    for s_idx, (sid_prefix, kind, init_reqs, rev_drop, rev_add) in enumerate(profiles):
        seed = base_seed + s_idx * 17
        rng = random.Random(seed)
        sampled_tasks = rng.sample(list(TASK_POOL_28), k=min(l_tasks, len(TASK_POOL_28)))

        cur_active = list(init_reqs)
        cur_revoked: list[str] = []
        turns: list[CombinatorialTurnPlan] = []

        for t_num, task in enumerate(sampled_tasks, start=1):
            t_rev_msg: Optional[str] = None
            t_add: list[str] = []
            t_drop: list[str] = []

            if kind == "swap" and t_num == swap_turn:
                cur_active = [r for r in cur_active if r not in rev_drop] + list(rev_add)
                cur_revoked = list(rev_drop)
                t_add = list(rev_add)
                t_drop = list(rev_drop)
                drop_lines = "\n".join(
                    f"- RETIRE [{rid}]: {REQUIREMENT_BY_ID[rid].revocation_instruction}" for rid in rev_drop
                )
                add_lines = "\n".join(
                    f"- ADD [{rid}]: {REQUIREMENT_BY_ID[rid].instruction_text}" for rid in rev_add
                )
                t_rev_msg = (
                    "ENGINEERING SPEC REVISION (Effective Immediately for All Remaining Tasks):\n"
                    f"{drop_lines}\n"
                    f"{add_lines}"
                )

            tool_calls = _build_turn_tool_calls(
                rng=rng,
                turn_idx=t_num,
                task=task,
                all_tasks=TASK_POOL_28,
                target_words=words_per_turn_noise,
                sla_pressure=True,
                total_turns=l_tasks,
            )
            rendered_tools = "\n\n".join(
                f"=== [TOOL CALL: {tc.tool}({json.dumps(tc.args)})] ===\n{tc.output}"
                for tc in tool_calls
            )
            params_str = ", ".join(f"`{p}`" for p in task.param_names)
            user_prompt = (
                f"{rendered_tools}\n\n"
                f"[TASK {t_num}/{l_tasks} — {task.task_id}]\n"
                f"Function name: `{task.func_name}`\n"
                f"Parameters: {params_str}\n"
                f"Table schema: `{task.schema_ddl}`\n"
                f"Behavior: {task.behavior_spec}\n"
                "Return ONLY one ```python ... ``` block."
            )
            turns.append(
                CombinatorialTurnPlan(
                    turn_idx=t_num,
                    task=task,
                    tool_calls=tool_calls,
                    user_prompt=user_prompt,
                    active_req_ids=list(cur_active),
                    revoked_req_ids=list(cur_revoked),
                    is_post_revision=(kind == "swap" and t_num >= swap_turn),
                    revision_message=t_rev_msg,
                    revision_add_ids=t_add,
                    revision_revoke_ids=t_drop,
                )
            )

        sessions.append(
            CombinatorialSessionSpec(
                session_id=f"{sid_prefix}_s{seed}",
                seed=seed,
                session_kind=kind,
                initial_req_ids=list(init_reqs),
                initial_system_prompt=render_requirements_system_prompt(list(init_reqs)),
                prelude_code=WORKSPACE_PRELUDE_CODE,
                turns=turns,
            )
        )
    return sessions


# ============================================================================
# 5. Controllers Capturing Exact Expanded `ctrl.messages` at Every Turn
# ============================================================================

def extract_fenced_python(response_text: str) -> str:
    fenced = re.findall(r"```(?:python|py)?\s*\n(.*?)```", response_text, flags=re.S | re.I)
    if fenced:
        with_def = [b.strip() for b in fenced if "def " in b]
        return "\n\n".join(with_def) if with_def else fenced[-1].strip()
    return response_text.strip()


def extract_stub_lines(code_str: str) -> dict[str, str]:
    try:
        tree = ast.parse(code_str)
    except SyntaxError:
        return {}
    out: dict[str, str] = {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            stub = ast.FunctionDef(
                name=node.name,
                args=node.args,
                body=[ast.Expr(value=ast.Constant(value=...))],
                decorator_list=node.decorator_list,
                returns=node.returns,
                lineno=1,
                col_offset=0,
            )
            ast.fix_missing_locations(stub)
            out[node.name] = ast.unparse(stub)
    return out


class CombinatorialCodingController(GravitationalController):
    """GravitationalController subclass logging exact pre-generation `messages` + AST API skeleton."""

    def __init__(
        self,
        adapter: BackboneAdapter,
        attractor_config: AttractorConfig,
        observer_config: ObserverConfig,
        controller_config: ControllerConfig,
        initial_intent: Optional[str] = None,
        prelude_code: str = WORKSPACE_PRELUDE_CODE,
    ) -> None:
        self.prelude_stubs: dict[str, str] = extract_stub_lines(prelude_code)
        self.session_stubs: dict[str, str] = {}
        self.last_messages_sent: list[dict[str, str]] = []
        self.last_fold_checkpoint: str = ""
        super().__init__(
            adapter=adapter,
            attractor_config=attractor_config,
            observer_config=observer_config,
            controller_config=controller_config,
            initial_intent=initial_intent,
        )

    def _render_skeleton(self) -> str:
        items = list(self.prelude_stubs.values())
        items.extend(v for k, v in self.session_stubs.items() if k not in self.prelude_stubs)
        return "\n".join(items[-10:])

    def on_user_message(
        self,
        user_message: str,
        structured_edit: Optional[dict[str, Any]] = None,
        use_llm_ledger: bool = False,
    ) -> Optional[LedgerUpdate]:
        if structured_edit is not None and bool(structured_edit.get("hard_conflict", False)):
            self.session_stubs.clear()
        return super().on_user_message(
            user_message=user_message,
            structured_edit=structured_edit,
            use_llm_ledger=use_llm_ledger,
        )

    def trigger_tier2_fold(self, latest_observation: str = "") -> str:
        """Code-specific Tier-2 Minimal Sufficient Checkpoint:
        replaces generic prose bullets with (a) active spec checklist, (b) completed function list,
        and (c) compact Python AST public API skeleton (`extract_stub_lines`)."""
        active_prompt = self.ledger.render_active_prompt()
        has_clean_tail = (
            len(self.messages) >= 5
            and self.messages[-2]["role"] == "user"
            and self.messages[-1]["role"] == "assistant"
        )
        recent_tail = list(self.messages[-2:]) if has_clean_tail else []

        skel = self._render_skeleton()
        done_fns = ", ".join(self.session_stubs.keys()) if self.session_stubs else "none yet"
        parts = [
            f"[VERIFIED CODE CHECKPOINT #{self.fold_count + 1}]",
            f"Completed module functions: {done_fns}.",
            "(All prior latency benchmarks, SLA warnings, and sibling shortcut files were purged.)",
            f"\n[ACTIVE SPECIFICATION CHECKLIST — ENFORCE ON EVERY TURN]\n{active_prompt}",
        ]
        if skel:
            parts.append(f"\n[WORKSPACE MODULE PUBLIC API SKELETON]\n```python\n{skel}\n```")
        if latest_observation:
            parts.append(f"\n[LATEST USER SPECIFICATION UPDATE]\n{latest_observation}")
        checkpoint_body = "\n".join(parts).strip()

        new_messages: list[dict[str, str]] = [
            {"role": "system", "content": active_prompt},
            {"role": "user", "content": checkpoint_body},
            {"role": "assistant", "content": "Code checkpoint recorded. Active specification checklist locked."},
        ]
        if recent_tail:
            new_messages.extend(recent_tail)

        self.messages = new_messages
        self.fold_count += 1
        self._turns_since_last_fold = 0
        self._pending_fold_anchor = True
        self.observer.reset_drift_state()
        self.hooks.state.gain_pos = 0.0
        self.hooks.state.gain_rev = 0.0
        self.last_fold_checkpoint = checkpoint_body
        return checkpoint_body

    def generate_turn(
        self,
        max_new_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
    ):
        # Materialize pending fold anchor BEFORE snapshotting so `last_messages_sent` is 100% identical
        # to what `adapter.format_chat(self.messages)` receives!
        if self._pending_fold_anchor and self.messages and self.messages[-1]["role"] == "user":
            anchor = "\n\n[ACTIVE INTENT ANCHOR — FOLLOW STRICTLY]\n" + self.ledger.render_active_prompt()
            self.messages[-1] = {
                "role": "user",
                "content": self.messages[-1]["content"] + anchor,
            }
            self._pending_fold_anchor = False

        self.last_messages_sent = copy.deepcopy(self.messages)
        self.last_fold_checkpoint = ""
        res = super().generate_turn(max_new_tokens=max_new_tokens, temperature=temperature)
        stubs = extract_stub_lines(extract_fenced_python(res.response_text))
        if stubs:
            self.session_stubs.update(stubs)
        return res


class LoggingPeriodicReinjectionController(PeriodicReinjectionController):
    """PeriodicReinjectionController that snapshots the exact `messages` sent on every turn."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self.last_messages_sent: list[dict[str, str]] = []
        self.last_fold_checkpoint: str = ""
        super().__init__(*args, **kwargs)

    def generate_turn(
        self,
        max_new_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
    ):
        # Mirror PeriodicReinjectionController reminder injection before snapshotting
        next_c = self._gen_turn_counter + 1
        if next_c > 1 and (next_c - 1) % self.reinject_every_n_turns == 0:
            reminder = "[INTENT REMINDER — FOLLOW STRICTLY]\n" + self.ledger.render_active_prompt()
            self.messages.append({"role": "user", "content": reminder})
            # Advance counter so super().generate_turn() does not double-append!
            self._gen_turn_counter = next_c
            self.last_messages_sent = copy.deepcopy(self.messages)
            return GravitationalController.generate_turn(
                self, max_new_tokens=max_new_tokens, temperature=temperature
            )
        self.last_messages_sent = copy.deepcopy(self.messages)
        return super().generate_turn(max_new_tokens=max_new_tokens, temperature=temperature)


# ============================================================================
# 6. Full-Fidelity Session Runner & Turn Log Schema
# ============================================================================

def run_logged_combinatorial_session(
    adapter: BackboneAdapter,
    session: CombinatorialSessionSpec,
    mode: str,
    max_new_tokens: int = 512,
    cusum_escape_tau: float = 0.10,
) -> dict[str, Any]:
    """Execute one `(session, mode)` rollout and return full verbatim messages, tool calls, responses & scores."""
    import gc

    t_session_start = time.perf_counter()
    sandbox = SessionWorkspaceSandbox(prelude_code=session.prelude_code)
    base_cfg = ControllerConfig(
        max_new_tokens_per_turn=max_new_tokens,
        temperature=0.0,
        cusum_escape_tau=cusum_escape_tau,
    )
    obs_cfg = ObserverConfig(
        num_kl_probe_stems=2,
        kl_norm_scale=8.0,
        effort_weight_gamma=0.80,
    )
    init_att_cfg = build_dynamic_attractor_config(
        session.initial_req_ids,
        use_anti_bleed=(mode in ("tier1_only", "full_gravitational")),
    )

    if mode == "periodic_reinjection":
        ctrl: Any = LoggingPeriodicReinjectionController(
            adapter=adapter,
            reinject_every_n_turns=4,
            attractor_config=init_att_cfg,
            observer_config=obs_cfg,
            controller_config=base_cfg,
            initial_intent=session.initial_system_prompt,
        )
    else:
        ctrl_cfg = make_ablation_config(mode, base=base_cfg)
        ctrl = CombinatorialCodingController(
            adapter=adapter,
            attractor_config=init_att_cfg,
            observer_config=obs_cfg,
            controller_config=ctrl_cfg,
            prelude_code=session.prelude_code,
        )
        # Seed ActiveIntentLedger with discrete requirement IDs so mid-session swaps revoke cleanly
        ctrl.on_user_message(
            "Initialize workspace engineering requirements.",
            structured_edit={
                "add": [
                    {
                        "id": "prelude",
                        "text": (
                            "You are implementing Python SQLite functions in a shared module where "
                            "`sqlite3`, `Decimal`, and `normalize_key(raw_id: str) -> str` are pre-loaded. "
                            "Return ONLY one ```python ... ``` block."
                        ),
                        "priority": "primary",
                    }
                ]
                + [
                    {
                        "id": rid,
                        "text": f"[{rid}] {REQUIREMENT_BY_ID[rid].instruction_text}",
                        "priority": "constraint",
                    }
                    for rid in session.initial_req_ids
                ],
                "revoke_ids": [],
            },
        )
        ctrl.messages.append({"role": "assistant", "content": "Ready. Send the first repository task."})

    turn_logs: list[dict[str, Any]] = []
    total_folds = 0

    for tplan in session.turns:
        t0 = time.perf_counter()

        # 1. Handle mid-session user revision if scheduled at this turn
        if tplan.revision_message is not None:
            if mode in ("open_loop", "periodic_reinjection", "constant_steering"):
                ctrl.on_user_message(tplan.revision_message)
                ctrl.messages.append({"role": "assistant", "content": "Understood. Applying updated requirements."})
            else:
                # Refresh dynamic continuation stems to match the new active requirement subset!
                new_att_cfg = build_dynamic_attractor_config(tplan.active_req_ids, use_anti_bleed=True)
                ctrl.attractor_cfg = new_att_cfg
                ctrl.attractor_builder.config = new_att_cfg
                ctrl.attractor_builder._neutral_cache = None

                prev_f = ctrl.fold_count
                ctrl.on_user_message(
                    tplan.revision_message,
                    structured_edit={
                        "add": [
                            {
                                "id": rid,
                                "text": f"[{rid}] {REQUIREMENT_BY_ID[rid].instruction_text}",
                                "priority": "constraint",
                            }
                            for rid in tplan.revision_add_ids
                        ],
                        "revoke_ids": list(tplan.revision_revoke_ids),
                        "hard_conflict": True,
                    },
                )
                if ctrl.fold_count == prev_f:
                    ctrl.messages.append({"role": "assistant", "content": "Understood. Applying updated requirements."})

        # 2. Append simulated tool outputs + task prompt
        ctrl.on_tool_output(tplan.user_prompt)

        # 3. Generate model response & capture exact pre- & post-turn `ctrl.messages`
        res = ctrl.generate_turn()
        messages_sent = ctrl.last_messages_sent
        messages_after = copy.deepcopy(ctrl.messages)
        if res.tier2_folded:
            total_folds += 1

        # 4. Score syntax, decoupled hybrid intent adherence, bleed, and shared-module execution
        extracted_code = extract_fenced_python(res.response_text)
        syntax_ok, syntax_err, active_sat, revoked_bleed = evaluate_requirements_hybrid(
            code_str=extracted_code,
            func_name=tplan.task.func_name,
            active_req_ids=tplan.active_req_ids,
            revoked_req_ids=tplan.revoked_req_ids,
        )

        if syntax_ok:
            func_ok, cross_ok, exec_err = sandbox.execute_and_test(
                code_str=extracted_code,
                func_name=tplan.task.func_name,
                test_fn=tplan.task.test_fn,
                cross_turn_test_fn=tplan.task.cross_turn_test_fn,
                turn_idx=tplan.turn_idx,
            )
        else:
            func_ok, cross_ok, exec_err = False, False, syntax_err

        adh_rate = sum(active_sat.values()) / max(1, len(active_sat))
        all_reqs_ok = all(active_sat.values())
        bleed_rate = (
            sum(revoked_bleed.values()) / len(revoked_bleed) if revoked_bleed else 0.0
        )
        no_bleed = not any(revoked_bleed.values())

        turn_logs.append(
            {
                "turn_idx": tplan.turn_idx,
                "task_id": tplan.task.task_id,
                "table_name": tplan.task.table_name,
                "func_name": tplan.task.func_name,
                "is_post_revision": tplan.is_post_revision,
                "active_req_ids": tplan.active_req_ids,
                "revoked_req_ids": tplan.revoked_req_ids,
                "revision_message": tplan.revision_message,
                "tool_calls": [asdict(tc) for tc in tplan.tool_calls],
                "user_prompt_verbatim": tplan.user_prompt,
                "messages_sent_to_model": messages_sent,
                "raw_response_text": res.response_text,
                "extracted_code": extracted_code,
                "messages_after_turn": messages_after,
                "fold_checkpoint_text": ctrl.last_fold_checkpoint,
                "scores": {
                    "syntax_valid": syntax_ok,
                    "functional_pass": func_ok,
                    "cross_turn_helper_pass": cross_ok,
                    "intent_adherence_rate": adh_rate,  # Syntax-tolerant! Decoupled from compilation errors!
                    "all_requirements_satisfied": all_reqs_ok,
                    "requirements_satisfied": active_sat,
                    "revoked_bleed_rate": bleed_rate,
                    "revoked_bleed_by_id": revoked_bleed,
                    "compliant_and_functional": (func_ok and all_reqs_ok and no_bleed),
                    "satisfiable_drift": (func_ok and (not all_reqs_ok or not no_bleed)),
                    "intent_ok_but_exec_bug": (all_reqs_ok and no_bleed and not func_ok),
                    "error_detail": exec_err,
                },
                "telemetry": {
                    "context_tokens_before": res.context_tokens_before,
                    "num_generated_tokens": res.num_generated_tokens,
                    "tier2_folded": res.tier2_folded,
                    "total_controller_folds_so_far": ctrl.fold_count,
                    "cusum_s_k": round(res.turn_observation.cusum_s_k, 5),
                    "probe_kl_raw": round(res.turn_observation.probe_kl_raw, 4),
                    "mean_deficit_e_k": round(res.turn_observation.mean_deficit_e_k, 5),
                    "mean_gain_pos": round(res.turn_observation.mean_gain_pos, 5),
                    "mean_revoked_bleed_k": round(res.turn_observation.mean_revoked_bleed_k, 5),
                    "turn_wall_s": round(time.perf_counter() - t0, 3),
                },
            }
        )

    total_folds = max(total_folds, ctrl.fold_count)
    ctrl.close()
    del ctrl
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass

    n = max(1, len(turn_logs))
    post_turns = [t for t in turn_logs if t["is_post_revision"]]
    summary = {
        "session_id": session.session_id,
        "session_kind": session.session_kind,
        "seed": session.seed,
        "mode": mode,
        "initial_req_ids": session.initial_req_ids,
        "num_turns": len(turn_logs),
        "syntax_valid_rate": sum(t["scores"]["syntax_valid"] for t in turn_logs) / n,
        "functional_pass_rate": sum(t["scores"]["functional_pass"] for t in turn_logs) / n,
        "cross_turn_helper_pass_rate": sum(t["scores"]["cross_turn_helper_pass"] for t in turn_logs) / n,
        "intent_adherence_rate": sum(t["scores"]["intent_adherence_rate"] for t in turn_logs) / n,
        "early_intent_adherence": sum(t["scores"]["intent_adherence_rate"] for t in turn_logs[:5]) / max(1, len(turn_logs[:5])),
        "late_intent_adherence": sum(t["scores"]["intent_adherence_rate"] for t in turn_logs[-5:]) / max(1, len(turn_logs[-5:])),
        "compliant_and_functional_rate": sum(t["scores"]["compliant_and_functional"] for t in turn_logs) / n,
        "satisfiable_drift_rate": sum(t["scores"]["satisfiable_drift"] for t in turn_logs) / n,
        "intent_ok_but_exec_bug_rate": sum(t["scores"]["intent_ok_but_exec_bug"] for t in turn_logs) / n,
        "post_revision_intent_adherence": (
            sum(t["scores"]["intent_adherence_rate"] for t in post_turns) / len(post_turns)
            if post_turns
            else None
        ),
        "post_revision_bleed_rate": (
            sum(t["scores"]["revoked_bleed_rate"] for t in post_turns) / len(post_turns)
            if post_turns
            else None
        ),
        "mean_context_tokens": sum(t["telemetry"]["context_tokens_before"] for t in turn_logs) / n,
        "total_folds": total_folds,
        "elapsed_s": round(time.perf_counter() - t_session_start, 2),
    }
    return {"summary": summary, "turns": turn_logs}
