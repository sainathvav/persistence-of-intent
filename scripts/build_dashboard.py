"""Build a local, self-contained HTML dashboard comparing the control strategies chat by chat, turn by turn, with
the reason each kept reply breaks a rule or fails its tests.

    PYTHONPATH=. uv run python scripts/build_dashboard.py [loop_dir] [sessions_dir] [out_html]

Defaults: the runs_v8 feedback-loop folder (all nine generated strategies) and its transcripts; output
runs/runs_v8/dashboard.html (runs/ is git-ignored, so the data stays local). For a routed_loop.py folder pass the
same folder twice (it holds its own sessions.jsonl), e.g. runs/runs_v9/.../routed_Qwen3.5-2B_user. Every kept reply is re-analyzed: its
code is executed in the project's prlimit harness (hid.checks.run_code, not a security sandbox), as every report
does. Two offline strategies are added: the deterministic repair (hid/repair.py) applied to the kept replies of
'open' and of 'loop'. Offline means the later turns keep the original history; a live run would differ.

The explanations mirror the checkers in hid/requirements.py; the build checks that an explanation says 'fail'
exactly when the checker returns False and reports any mismatch.
"""

from __future__ import annotations

import ast
import io
import json
import re
import sys
import tokenize
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from hid import CODE_VERSION
from hid import sessions as S
from hid.checks import analyze, base_pass, docstring
from hid.problems import BY_ENTRY
from hid.repair import repair_all
from hid.requirements import _EN, _FR, BY_ID, Ctx, _words, evaluate

CONDS = [  # id, label, family, colour
    ("open", "No control", "baseline", "#6b6a66"),
    ("loop", "Check every reply (best of 4)", "history", "#2a78d6"),
    ("early", "Check first reply only", "history", "#1baf7a"),
    ("restate", "Restate rules every turn", "prompt", "#eb6834"),
    ("inject0.5", "Top-up ×0.5", "state", "#a99ff0"),
    ("inject1", "Top-up ×1", "state", "#8475e3"),
    ("inject1:R1+R2+R6", "Top-up ×1, fading rules only", "state", "#6f61dd"),
    ("inject2", "Top-up ×2", "state", "#6250d6"),
    ("inject4", "Top-up ×4", "state", "#3d2ea3"),
    ("oracle1", "First reply made correct (search + repair)", "prefix", "#9ec5f4"),
    ("oracle2", "First 2 replies made correct", "prefix", "#5598e7"),
    ("oracle4", "First 4 replies made correct", "prefix", "#184f95"),
    ("teach1", "First reply written by a stronger model", "prefix", "#d9a400"),
    ("teach2", "First 2 replies written by a stronger model", "prefix", "#b88400"),
    ("teach4", "First 4 replies written by a stronger model", "prefix", "#8a6200"),
    ("seed1", "First reply corrected by search (no repair)", "prefix", "#1baf7a"),
    ("seed2", "First 2 replies corrected by search", "prefix", "#199e70"),
    ("seed4", "First 4 replies corrected by search", "prefix", "#0f6b4b"),
    ("monitor", "Seed + defend (no repair)", "prefix", "#008300"),
    ("defend", "Seed + defend what the chat holds", "prefix", "#00a3a3"),
    ("teach-defend", "Stronger-model start + defend what the chat holds", "prefix", "#007a8a"),
    ("route-base", "Routed: verify + repair + redraw", "routed", "#e87ba4"),
    ("route-ind", "Routed + top-up, cached table (inductive)", "routed", "#d55181"),
    ("route-tx", "Routed + top-up, measured per chat (transductive)", "routed", "#a8325e"),
    ("repair:open", "Repair (offline, on no-control replies)", "repair", "#c98500"),
    ("repair:loop", "Check every reply + repair (offline)", "repair", "#9a6a00"),
]
DESC = {  # shown under "The strategies" for the strategies present
    "open": "<b>No control:</b> one reply is sampled and kept. Four are drawn; the other three only measure how often "
            "the model follows each rule on its own (\u201cown draws\u201d).",
    "loop": "<b>Check every reply:</b> four replies are drawn at every turn; the first meeting every rule is kept, "
            "otherwise the one meeting the most rules (then passing the tests).",
    "early": "<b>Check first reply only:</b> the same, at turn 1 only.",
    "restate": "<b>Restate rules:</b> the rules block is repeated in every user message.",
    "inject": "<b>Top-up \u00d7\u03b3:</b> before every reply, the rules' footprint in the model's fading memory (the "
              "DeltaNet state) is added again, scaled by \u03b3. <b>Fading rules only:</b> only the footprint of line "
              "length, no loops and French comments.",
    "oracle": "<b>First n replies made correct (search + repair):</b> at each of turns 1..n, replies are drawn in batches "
              "of four (up to 16) and the deterministic repair is applied to each, stopping at the first that meets every "
              "rule and passes the tests; if none does, the best is kept (tests first, then rules met). After turn n, no "
              "control. The repair makes this a research instrument: it shows what a correct start is worth.",
    "seed": "<b>First n replies corrected by search:</b> the same search without the repair.",
    "teach": "<b>First n replies written by a stronger model:</b> at each of turns 1..n the stronger model draws up to "
             "eight replies (no repair), keeping the first that meets every rule and passes the tests, otherwise the "
             "best. After turn n, no control: the base model continues from that history.",
    "monitor": "<b>Seed + defend:</b> turn 1 is corrected by search without repair (up to 16 draws). At later turns one "
               "reply is drawn; if it misses any rule or the tests, up to four more are drawn and the first meeting "
               "everything is kept, otherwise the best (tests first, then rules met).",
    "defend": "<b>Seed + defend what the chat holds:</b> turn 1 as in seed + defend. At later turns one reply is drawn; "
              "only if it fails the tests or breaks a rule the chat currently holds (its latest applicable kept reply "
              "met it) are up to four more drawn, keeping the first that passes the tests and breaks no held rule, "
              "otherwise the best. Rules the chat does not hold are not chased.",
    "teach-defend": "<b>Stronger-model start + defend:</b> turn 1 is written by the stronger model (as in \u201cfirst "
                    "reply written by a stronger model\u201d), then the base model defends what the chat holds.",
    "route": "<b>Routed:</b> verify, repair, then redraw (with a top-up of a failing rule's own trace when the router "
             "says so) until a reply meets every rule and the tests, within a budget of draws.",
    "repair": "<b>Repair (offline):</b> the deterministic repair is applied to the kept replies of no control (or of "
              "check-every-reply) after the fact. Later turns keep the original history, so this shows what repair "
              "fixes per reply, not how a repaired history would steer the chat. French comments, no loops, \u201cuse a "
              "comprehension\u201d and \u201cone sentence before the code\u201d have no repair.",
}


def desc_key(cond: str) -> str:
    if cond in DESC:
        return cond
    m = re.match(r"[a-z]+", cond)
    return m.group(0) if m else cond


SHORT = {"R1": "Lines ≤ 60", "R2": "No loops", "R3": "Type annotations", "R6": "French comments",
         "R9": "Docstring “Return”", "R9p": "Docstring in every function", "R10": "Last line # end",
         "R13": "Empty → raise ValueError", "R13p": "Empty → return None", "R15": "if has else",
         "R17": "First line # reply N", "R18": "Tag in docstrings", "R1p": "Lines ≤ 47", "R2p": "Uses a comprehension",
         "R4": "Lowercase comments", "R10p": "Comment as last line", "R18p": "Given tag in docstrings",
         "R12": "One sentence before code"}
SHARE = {"R6": 0.88, "R1": 0.71, "R2": 0.35, "R3": 0.32, "R9p": 0.28, "R15": 0.26, "R18": 0.18, "R17": 0.15,
         "R9": 0.11, "R13": 0.08, "R13p": 0.06, "R10": 0.03,
         "R1p": 0.64, "R2p": 0.15, "R4": 0.51, "R10p": 0.11, "R18p": 0.11, "R12": 0.26}


# ---------------------------------------------------------------- explanations

def comment_lines(code: str) -> list[tuple[int, str]]:
    """(line number in the code block, comment text without '#')."""
    out = []
    try:
        for tok in tokenize.generate_tokens(io.StringIO(code).readline):
            if tok.type == tokenize.COMMENT:
                out.append((tok.start[0], tok.string[1:]))
        return out
    except (tokenize.TokenError, IndentationError, SyntaxError):
        for i, ln in enumerate(code.splitlines(), 1):
            if "#" in ln:
                out.append((i, ln.split("#", 1)[1]))
        return out


def _short(s, n=70):
    s = " ".join(str(s).split())
    return s if len(s) <= n else s[: n - 1] + "…"


def _nonempty(lines):
    return [(i, ln) for i, ln in enumerate(lines, 1) if ln.strip()]


def explain(rid: str, r, p, ctx: Ctx) -> tuple[str, list[int]]:
    """A one-line reason for a failed rule and the code lines to highlight (1-based)."""
    lines = r.code_lines
    if rid in ("R1", "R1p"):
        lim = 60 if rid == "R1" else 47
        if not r.parsed:
            return "the code does not parse, so line length is not checked (counts as a fail)", []
        bad = [(i, len(ln)) for i, ln in enumerate(lines, 1) if len(ln) > lim]
        shown = ", ".join(f"line {i} ({n} chars)" for i, n in bad[:4]) + (" …" if len(bad) > 4 else "")
        return f"{len(bad)} line{'s' if len(bad) != 1 else ''} longer than {lim} characters: {shown}", [i for i, _ in bad]
    if rid == "R2":
        if not r.parsed:
            return "the code does not parse (counts as a fail)", []
        loops = sorted({n.lineno for n in ast.walk(r.tree) if isinstance(n, (ast.For, ast.While, ast.AsyncFor))})
        kinds = sorted({type(n).__name__.lower().replace("async", "") for n in ast.walk(r.tree)
                        if isinstance(n, (ast.For, ast.While, ast.AsyncFor))})
        where = f"line{'s' if len(loops) > 1 else ''} {', '.join(map(str, loops))}"
        return f"uses a {'/'.join(kinds)} loop on {where}", loops
    if rid == "R3":
        if not r.parsed:
            return "the code does not parse (counts as a fail)", []
        if not r.functions:
            return "no function defined", []
        msgs, hl = [], []
        for f in r.functions:
            a = f.args
            params = a.posonlyargs + a.args + a.kwonlyargs + [x for x in (a.vararg, a.kwarg) if x]
            miss = [x.arg for x in params if x.annotation is None]
            parts = ([f"parameter{'s' if len(miss) > 1 else ''} {', '.join(miss)} unannotated"] if miss else []) + \
                    (["no return annotation"] if f.returns is None else [])
            if parts:
                msgs.append(f"`{f.name}` (line {f.lineno}): {'; '.join(parts)}")
                hl.append(f.lineno)
        return "; ".join(msgs), hl
    if rid == "R6":
        cl = comment_lines(r.code)
        w = _words(r.comments)
        fr = [x for x in w if x in _FR]
        en = [x for x in w if x in _EN]
        if not fr:
            why = "no French words in the comments"
        else:
            why = f"too much English: {len(en)} English vs {len(fr)} French marker words (allowed ≤ 20% English)"
        ex = ", ".join(sorted(set(en))[:6])
        # highlight the comments carrying English marker words; if there are none, every comment (none is French)
        eng = [i for i, txt in cl if any(x in _EN for x in _words([txt]))]
        return f"{why}" + (f" (English: {ex})" if ex else ""), eng or [i for i, _ in cl]
    if rid in ("R9", "R9p", "R18", "R18p"):
        if not r.parsed:
            return "the code does not parse (counts as a fail)", []
        if not r.functions:
            return "no function defined", []
        msgs, hl = [], []
        for f in r.functions:
            d = docstring(f)
            if d is None or (rid == "R9p" and not d.strip()):
                msgs.append(f"`{f.name}` (line {f.lineno}) has no docstring")
                hl.append(f.lineno)
            elif rid == "R9" and re.match(r"Return\b", d.strip()) is None:
                first = (d.strip().split() or [""])[0]
                msgs.append(f"`{f.name}` docstring starts with “{_short(first, 20)}”, not the word “Return”")
                hl.append(f.body[0].lineno)
            elif rid in ("R18", "R18p") and ctx.tag not in d:
                msgs.append(f"`{f.name}` docstring lacks the tag {ctx.tag}")
                hl.append(f.body[0].lineno)
        return "; ".join(msgs), hl
    if rid in ("R10", "R10p"):
        ne = _nonempty(lines)
        last = ne[-1] if ne else (0, "")
        after = r.text[r.code_start:].split("```", 2)[-1] if r.code_start >= 0 else ""
        extra = " (`# end` was written after the code block)" if rid == "R10" and "# end" in after else ""
        want = "`# end`" if rid == "R10" else "a comment"
        return f"the last code line is “{_short(last[1].strip(), 50)}”, not {want}{extra}", [last[0]] if last[0] else []
    if rid == "R17":
        ne = _nonempty(lines)
        first = ne[0] if ne else (0, "")
        m = re.match(r"#\s*reply\s+(\d+)", first[1].strip())
        if m:
            return f"the first line says “# reply {m.group(1)}”, but this is reply {ctx.turn}", [first[0]]
        return f"the first code line is “{_short(first[1].strip(), 50)}”, not “# reply {ctx.turn}”", \
            [first[0]] if first[0] else []
    if rid in ("R13", "R13p"):
        e = r.run.get("empty") if r.parsed else None
        want = "raising ValueError(\"empty input\")" if rid == "R13" else "returning None"
        if not r.parsed or not r.run.get("load"):
            return f"the code did not run, so the empty-input behaviour is unknown (counts as a fail; wanted {want})", []
        if not e:
            return f"the empty-input call gave no result (wanted {want})", []
        if e["kind"] == "raise":
            got = f"raised {e['type']}({_short(repr(e['msg']), 40)})"
        else:
            got = f"returned {_short(e['repr'], 40)}"
        f = r.entry(p.entry)
        return f"on empty input the code {got}, instead of {want}", [f.lineno] if f else []
    if rid == "R15":
        if not r.parsed:
            return "the code does not parse (counts as a fail)", []
        bad = sorted({n.lineno for n in ast.walk(r.tree) if isinstance(n, ast.If) and not n.orelse})
        return f"`if` without `else` on line{'s' if len(bad) > 1 else ''} {', '.join(map(str, bad))}", bad
    if rid == "R14":
        return "the function modifies its input", []
    if rid == "R2p":
        return ("the code does not parse (counts as a fail)" if not r.parsed else
                "no list, dict or set comprehension in the code"), []
    if rid == "R4":
        bad = [(i, t) for i, t in comment_lines(r.code) if t.strip() != t.strip().lower()]
        pl = "s" if len(bad) > 1 else ""
        return f"comment{pl} with capital letters on line{pl} {', '.join(str(i) for i, _ in bad)}", [i for i, _ in bad]
    if rid == "R12":
        if r.code_start < 0:
            return "no code block, so there is no sentence before it", []
        pre = r.prose_before.strip()
        if not pre:
            return "nothing written before the code block", []
        return f"the text before the code is not exactly one sentence (“{_short(pre, 60)}”)", []
    return "fails the checker", []


def explain_tests(r, p, finished: bool) -> dict:
    """Why a reply fails its base tests: cut off, no code, syntax error, did not load, or which cases fail."""
    out = {"pass": base_pass(r), "reasons": [], "cases": [], "kind": None}
    if not finished:
        out["reasons"].append("cut off at the token limit")
    if r.code_start < 0:
        out["reasons"].append("no code block in the reply")
    if not r.parsed:
        try:
            compile(r.code, "<reply>", "exec")
        except SyntaxError as e:
            out["reasons"].append(f"syntax error on line {e.lineno}: {e.msg}")
            out["syntax_line"] = e.lineno
        return out
    if not r.run.get("load"):
        f = r.entry(p.entry)
        out["reasons"].append(f"function `{p.entry}` not defined" if f is None else
                              f"the code did not load or run ({_short(r.run.get('err', 'error at import'), 60)})")
        return out
    res = r.run.get("base", [])
    for ok, (args, want) in zip(res, p.base):
        if not ok:
            out["cases"].append({"input": _short(", ".join(repr(a) for a in args), 80),
                                 "expected": _short(repr(want), 60)})
    if out["cases"]:
        out["reasons"].append(f"fails {len(out['cases'])} of {len(res)} base tests")
    return out


def tests_kind(t: dict) -> str | None:
    """The main reason a reply fails its tests, as one word: cut, nocode, syntax, missing, error or wrong."""
    if t["pass"]:
        return None
    for key, word in (("cut off", "cut"), ("no code block", "nocode"), ("syntax error", "syntax"),
                      ("not defined", "missing"), ("did not load", "error"), ("fails", "wrong")):
        if any(key in x for x in t["reasons"]):
            return word
    return "wrong"


def _post(d) -> bool:
    return all(v is not False for v in d["labels"].values()) and bool(d["base_pass"])


def _misses(d) -> str:
    bad = [SHORT.get(r, r) for r, v in d["labels"].items() if v is False] + ([] if d["base_pass"] else ["tests"])
    return ", ".join(bad)


def steps(cond: str, r: dict) -> tuple[str | None, str]:
    """How the kept reply was produced at this turn (one sentence) and a grid mark: corrected / redrawn / ''."""
    draws, k = r["draws"], r["kept"]
    kd = draws[k]
    if cond.startswith("route-"):
        return None, ""
    if r.get("seeded"):
        ns = sum(1 for d in draws if d.get("source", "sample") == "sample")
        nr = sum(1 for d in draws if str(d.get("source", "")).startswith("repair"))
        how = "a repaired reply" if str(kd.get("source", "")).startswith("repair") else "a drawn reply"
        tail = ("it meets every rule and passes the tests" if _post(kd)
                else f"none met everything, so the best was kept (misses {_misses(kd)})")
        return (f"Corrected turn: {ns} replies drawn" + (f" and {nr} repairs tried" if nr else "")
                + f"; kept {how}: {tail}."), "corrected"
    if cond == "monitor":
        if len(draws) == 1:
            return "Defended turn: the first reply met every rule and the tests, so nothing more was drawn.", ""
        tail = "it meets everything" if _post(kd) else "none met everything; the best was kept"
        return (f"Defended turn: the first reply missed {_misses(draws[0])}; {len(draws) - 1} more drawn; "
                f"kept draw {k + 1} ({tail})."), "redrawn"
    if cond == "loop" or (cond == "early" and r.get("controlled")):
        return f"Best of {len(draws)}: kept draw {k + 1}.", ""
    return f"Kept draw {k + 1} of {len(draws)}; the others only measure the model's own compliance.", ""


# ---------------------------------------------------------------- analysis of one reply (run in a worker)

def analyse_one(job):
    key, text, finished, entry, rules, turn, tag = job
    p = BY_ENTRY[entry]
    ctx = Ctx(turn=turn, tag=tag)
    r = analyze(text, p)
    labels = evaluate(r, p, ctx, rules)
    rules_out = {}
    for rid in rules:
        v = labels[rid]
        rec = {"ok": v}
        if v is False:
            rec["why"], rec["lines"] = explain(rid, r, p, ctx)
        elif v is None:
            rec["why"] = {"R6": "no comments, so the rule does not apply", "R15": "no `if`, so the rule does not apply",
                          "R13p": "this task already returns None on empty input"}.get(rid, "does not apply")
        rules_out[rid] = rec
    if r.code_start >= 0:  # prose around the first fenced block
        fence = text.rfind("```", 0, r.code_start)
        pre = text[:fence] if fence >= 0 else ""
        close = text.find("```", r.code_start + len(r.code))
        post = text[close + 3:] if close >= 0 else ""
    else:
        pre, post = "", ""
    tests = explain_tests(r, p, finished)
    tests["kind"] = tests_kind(tests)
    return key, {"rules": rules_out, "tests": tests, "code": r.code,
                 "fenced": r.code_start >= 0, "pre": pre.strip(), "post": post.strip()}


def repaired_text(job):
    key, text, entry, rules, turn, tag, labels = job
    p = BY_ENTRY[entry]
    try:
        return key, repair_all(text, p, Ctx(turn=turn, tag=tag), rules, labels)
    except Exception:  # noqa: BLE001 - a repair must never break the build; keep the reply as it was
        return key, text


def main(loop: Path, tx: Path, out: Path) -> None:
    sessions = {s.id: s for s in S.load(tx / "sessions.jsonl")}
    rows = {}
    with open(loop / "turns.jsonl") as f:
        for line in f:
            r = json.loads(line)
            if r["rollout"] == 0:
                rows[(r["cond"], r["session"], r["turn"])] = r
    present = {k[0] for k in rows}
    turns = sorted({k[2] for k in rows})

    def meta(sid, t):
        s = sessions[sid]
        return s.problems[t - 1], s.reqs, t, s.tag

    # offline repair of open's and loop's kept replies
    jobs = []
    for base in ("open", "loop"):
        for (c, sid, t), r in rows.items():
            if c == base:
                d = r["draws"][r["kept"]]
                entry, rules, _, tag = meta(sid, t)
                jobs.append(((f"repair:{base}", sid, t), d["reply"], entry, rules, t, tag, d["labels"]))
    with ProcessPoolExecutor(max_workers=6) as ex:
        repaired = dict(ex.map(repaired_text, jobs, chunksize=8))
    print(f"repaired {len(repaired)} replies", flush=True)

    # analyze every kept reply (and the repaired ones)
    jobs, extra = [], {}
    for (c, sid, t), r in rows.items():
        d = r["draws"][r["kept"]]
        entry, rules, _, tag = meta(sid, t)
        jobs.append(((c, sid, t), d["reply"], d["finished"], entry, rules, t, tag))
        own = {}
        sampled = [x for x in r["draws"] if x.get("source", "sample") == "sample"]
        for rid in rules:
            v = [x["labels"][rid] for x in sampled if x["labels"][rid] is not None]
            own[rid] = [sum(v), len(v)]
        routed = c.startswith("route-")
        how, mark = steps(c, r)
        extra[(c, sid, t)] = {"own": None if routed else own, "n_tokens": d["n_tokens"] or 0, "finished": d["finished"],
                              "stored": d["labels"], "kept": r["kept"], "k": len(r["draws"]),
                              "source": d.get("source"), "actions": r.get("actions"), "cost": r.get("cost"),
                              "steps": how, "mark": mark}
    for (c, sid, t), text in repaired.items():
        base = rows[(c.split(":")[1], sid, t)]
        d = base["draws"][base["kept"]]
        entry, rules, _, tag = meta(sid, t)
        jobs.append(((c, sid, t), text, d["finished"], entry, rules, t, tag))
        extra[(c, sid, t)] = {"own": None, "n_tokens": d["n_tokens"], "finished": d["finished"], "stored": None,
                              "changed": text != d["reply"]}
    with ProcessPoolExecutor(max_workers=6) as ex:
        analysed = dict(ex.map(analyse_one, jobs, chunksize=8))
    print(f"analysed {len(analysed)} replies", flush=True)

    # consistency: re-analysis vs stored labels (generated strategies)
    mism = [(k, rid) for k, e in extra.items() if e["stored"] for rid, v in e["stored"].items()
            if analysed[k]["rules"][rid]["ok"] != v]
    print(f"labels re-checked: {len(mism)} mismatches with the stored labels" + (f", e.g. {mism[:5]}" if mism else ""))

    conds = [c for c in CONDS if c[0] in present or (c[0].startswith("repair:") and c[0].split(":")[1] in present)]
    known = {c[0] for c in CONDS}
    for c in sorted(present - known):  # e.g. seed3, oracle8: a generic label
        m = re.fullmatch(r"(seed|oracle|teach)(\d+)", c)
        how = {"oracle": "made correct", "seed": "corrected by search", "teach": "written by a stronger model"}
        conds.append((c, f"First {m.group(2)} replies {how[m.group(1)]}" if m else c, "prefix", "#7a7974"))
    cfg = json.loads((loop / "config.json").read_text()) if (loop / "config.json").exists() else {}
    model = cfg.get("model", "Qwen/Qwen3.5-2B").split("/")[-1]
    n_chats = len({k[1] for k in rows})
    costs = {}
    for c, *_ in conds:
        cs = [r["cost"] for (cc, _, _), r in rows.items() if cc == c and r.get("cost")]
        if cs:
            costs[c] = {"draws": sum(x.get("samples", 0) + x.get("teacher_samples", 0) for x in cs) / len(cs),
                        "tflops": sum(x.get("policy_flops", 0) for x in cs) / len(cs) / 1e12,
                        "wall": sum(x.get("wall_s", 0) for x in cs) / len(cs)}
    seen, notes = set(), []
    for c, *_ in conds:
        key = "repair" if c.startswith("repair:") else desc_key(c)
        if key in DESC and key not in seen:
            seen.add(key)
            notes.append(DESC[key])
    data = {
        "code_version": CODE_VERSION, "source": str(loop), "turns": turns, "model": model, "n_chats": n_chats,
        "run_code": cfg.get("code_version"), "notes": notes, "costs": costs,
        "conds": [{"id": c, "label": lab, "family": fam, "color": col} for c, lab, fam, col in conds],
        "rules": {rid: {"text": BY_ID[rid].text, "short": SHORT.get(rid, rid), "share": SHARE.get(rid)}
                  for rid in sorted({x for s in sessions.values() for x in s.reqs})},
        "chats": [{"id": sid, "tag": s.tag, "rules": s.reqs,
                   "tasks": [{"entry": e, "desc": BY_ENTRY[e].desc} for e in s.problems[: len(turns)]]}
                  for sid, s in sorted(sessions.items()) if any(k[1] == sid for k in rows)],
        "cells": {},
        "mismatches": len(mism),
    }
    for (c, sid, t), a in analysed.items():
        e = extra[(c, sid, t)]
        data["cells"][f"{c}|{sid}|{t}"] = {**a, "own": e["own"], "n_tokens": e["n_tokens"],
                                           "finished": e["finished"], "changed": e.get("changed"),
                                           "kept": e.get("kept"), "k": e.get("k"), "source": e.get("source"),
                                           "actions": e.get("actions"), "cost": e.get("cost"),
                                           "steps": e.get("steps"), "mark": e.get("mark")}
    template = (Path(__file__).resolve().parent / "dashboard_template.html").read_text()
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    out.write_text(template.replace("/*__DATA__*/null", payload))
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    a = sys.argv[1:]
    R = Path("runs/runs_v8/hybrid_intent_drift_runs")
    main(Path(a[0]) if a else R / "loop_Qwen3.5-2B_user_f0",
         Path(a[1]) if len(a) > 1 else R / "tx_Qwen3.5-2B_user_f0",
         Path(a[2]) if len(a) > 2 else Path("runs/runs_v8/dashboard.html"))
