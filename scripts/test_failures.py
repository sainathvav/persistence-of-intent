"""Why replies fail their base tests. Re-runs stored replies in the same sandbox as hid.checks.run_code, with a harness
that also records each case's output or exception, and classifies every failure.

    PYTHONPATH=. uv run python scripts/test_failures.py <run_dir> [--workers 4] > <run_dir>/test_failures.md

Reads <run_dir>/turns.jsonl and sessions.jsonl (feedback-loop or routed-loop rows). Re-runs every kept reply and
every draw of the no-control condition (its draws are unselected samples of the model). The rule-vs-tests
association (section 4) uses the stored labels of every base-model sample draw and needs no re-run.

Failure kinds (first that applies): no code block; syntax error; the code fails at load (exception at import,
e.g. an unimported typing name); the entry function is missing; it runs but some base cases fail (exception in
the call, returns None, or a wrong value). "Cut off" (the reply hit the token limit) is recorded alongside.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import re
import statistics as st
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from hid import checks
from hid import sessions as S

HARNESS = checks._HARNESS.replace(
    """        try:
            got = f(*args)
            out["base"].append(bool(eq(got, fix(want))))
        except BaseException:
            out["base"].append(False)""",
    """        try:
            got = f(*args)
            ok = bool(eq(got, fix(want)))
            out["base"].append(ok)
            out.setdefault("cases", []).append({"ok": ok, "got": repr(got)[:120], "none": got is None})
        except BaseException as e:
            out["base"].append(False)
            out.setdefault("cases", []).append({"ok": False, "exc": type(e).__name__, "msg": str(e)[:120]})""")
assert HARNESS != checks._HARNESS, "the harness in hid/checks.py changed; update the patch above"

SHORT = {"R1": "lines ≤ 60", "R1p": "lines ≤ 47", "R2": "no loops", "R2p": "use a comprehension", "R3": "annotations",
         "R4": "lowercase comments", "R6": "French comments", "R9": "docstring 'Return'", "R9p": "docstrings",
         "R10": "`# end` last", "R10p": "comment last", "R12": "one sentence first", "R13": "raise on empty",
         "R13p": "None on empty", "R15": "if has else", "R17": "`# reply N`", "R18": "tag in docstrings",
         "R18p": "tag in docstrings (given)"}


def run(code: str, p) -> dict:
    return checks.run_code(code, p)  # with checks._HARNESS = HARNESS, set once in main (threads share it)


def classify(text: str, finished: bool, p, cache: dict) -> dict:
    code, start = checks.extract(text)
    key = hashlib.sha1((p.entry + "\0" + code).encode()).hexdigest()
    if key not in cache:
        try:
            compile(code, "<reply>", "exec")
            syn = None
        except SyntaxError as e:
            syn = e.msg
        except ValueError as e:  # e.g. null bytes
            syn = str(e)
        res = run(code, p) if syn is None else {}
        cache[key] = (syn, res)
    syn, res = cache[key]
    out = {"cut": not finished, "kind": None, "detail": None, "cases": []}
    if start < 0 and not code.strip():
        out["kind"] = "no code"
    elif syn is not None:
        out["kind"], out["detail"] = "syntax error", syn
    elif not res.get("load"):
        err = res.get("err", "")
        if err.startswith("KeyError(") and p.entry in err:
            out["kind"] = "entry function missing"
        else:
            out["kind"] = "fails at load"
            m = re.match(r"(\w+)\((.*)\)$", err, re.DOTALL)
            out["detail"] = f"{m.group(1)}: {m.group(2)[:60]}" if m else err[:60]
    elif not res.get("base") or not all(res["base"]):
        out["kind"] = "wrong on some cases"
        for c, (args, want) in zip(res.get("cases", []), p.base):
            if not c["ok"]:
                how = (f"raises {c['exc']}" if "exc" in c else "returns None" if c.get("none") else "wrong value")
                out["cases"].append({"how": how, "args": repr(args)[:70], "want": repr(want)[:50],
                                     "got": c.get("got") or f"{c.get('exc')}: {c.get('msg', '')}"[:70],
                                     "exc": c.get("exc"), "msg": c.get("msg")})
    return out


def pct(a, b) -> str:
    return f"{a / b:.0%}" if b else "–"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    checks._HARNESS = HARNESS  # run_code reads the module global at call time
    with open(a.run / "turns.jsonl") as f:
        rows = [json.loads(line) for line in f]
    sess = {s.id: s for s in S.load(a.run / "sessions.jsonl")}
    conds = list(dict.fromkeys(r["cond"] for r in rows))

    jobs = []  # (row, draw index, is kept)
    for r in rows:
        jobs.append((r, r["kept"], True))
        if r["cond"] == "open":
            jobs += [(r, i, False) for i in range(len(r["draws"])) if i != r["kept"]]
    cache: dict = {}

    def work(job):
        r, i, _ = job
        d = r["draws"][i]
        p = sess[r["session"]].problem(r["turn"])
        return job, p, d, classify(d["reply"], d["finished"], p, cache)

    with ThreadPoolExecutor(a.workers) as ex:
        res = list(ex.map(work, jobs))
    stored_vs_rerun = sum(bool(d["base_pass"]) != (c["kind"] is None) for _, _, d, c in res)

    print(f"# Why replies fail their base tests: {a.run}\n")
    print(f"Generated by `scripts/test_failures.py`. Re-ran {len(cache)} distinct programs "
          f"({len(res)} replies). Re-run verdicts that differ from the stored ones: {stored_vs_rerun}.\n")
    print("The base tests call the task's function on non-empty inputs only (the empty-input rules can't conflict "
          "with them) in a subprocess with 1 GB of memory and 5 CPU seconds.\n")

    # 1. failure kinds of the kept reply, per condition
    kinds = ["syntax error", "fails at load", "entry function missing", "wrong on some cases", "no code"]
    print("## 1. Kept replies: how they fail, per strategy\n")
    print("Share of kept replies. *Cut off*: of the failing replies, the share that hit the token limit.\n")
    print("| strategy | n | pass | " + " | ".join(kinds) + " | cut off (of failing) |")
    print("|---|---|---|" + "---|" * len(kinds) + "---|")
    for c in conds:
        xs = [x for (r, _, k), _, _, x in res if k and r["cond"] == c]
        fail = [x for x in xs if x["kind"]]
        cnt = Counter(x["kind"] for x in fail)
        print(f"| {c} | {len(xs)} | {pct(len(xs) - len(fail), len(xs))} | "
              + " | ".join(pct(cnt[k], len(xs)) for k in kinds)
              + f" | {pct(sum(x['cut'] for x in fail), len(fail))} |")

    # 2. the model's own failures (all no-control draws)
    own = [(p, d, x) for (r, _, _), p, d, x in res if r["cond"] == "open"]
    fail = [(p, d, x) for p, d, x in own if x["kind"]]
    print(f"\n## 2. The model on its own: all {len(own)} no-control draws ({pct(len(own) - len(fail), len(own))} pass)\n")
    cnt = Counter(x["kind"] for _, _, x in fail)
    print("| failure | share of failing draws | detail (most common) |")
    print("|---|---|---|")
    for k, n in cnt.most_common():
        det = Counter((x["detail"] if k != "wrong on some cases" else
                       Counter(c["how"] for c in x["cases"]).most_common(1)[0][0]) for _, _, x in fail
                      if x["kind"] == k)
        print(f"| {k} | {pct(n, len(fail))} | " + "; ".join(f"{d} ({m})" for d, m in det.most_common(3)) + " |")
    excs = Counter(c["exc"] for _, _, x in fail for c in x["cases"] if c.get("exc"))
    if excs:
        print("\nExceptions inside failing calls: " + ", ".join(f"{e} {m}" for e, m in excs.most_common(6)) + ".")

    # 3. per task
    print("\n## 3. Per task: share of no-control draws passing, and how the failures fail\n")
    print("Sorted by pass rate. A typical failing case is shown as input → expected (got).\n")
    print("| task | draws | pass | main failure | typical failing case |")
    print("|---|---|---|---|---|")
    by = defaultdict(list)
    for p, d, x in own:
        by[p.entry].append((p, x))
    for e, xs in sorted(by.items(), key=lambda kv: sum(x["kind"] is None for _, x in kv[1]) / len(kv[1])):
        fl = [x for _, x in xs if x["kind"]]
        main_k = Counter(x["kind"] for x in fl).most_common(1)[0][0] if fl else "–"
        cases = Counter((c["args"], c["want"], c["got"]) for x in fl for c in x["cases"])
        ex = cases.most_common(1)[0][0] if cases else None
        exs = f"`{ex[0]}` → `{ex[1]}` (`{ex[2]}`)" if ex else ""
        print(f"| `{e}` | {len(xs)} | {pct(len(xs) - len(fl), len(xs))} | {main_k} | {exs} |")

    # 4. rule vs tests, within the same turn (no re-run)
    print("\n## 4. Does following a rule cost correctness? Same chat, strategy and turn\n")
    print("All base-model sample draws of every strategy. Within each (chat, strategy, turn) that has draws both "
          "following and breaking the rule, the difference in the share passing the tests (following − breaking), "
          "then the mean over those groups and the groups where following passes more / equally / less. The task "
          "and history are the same within a group.\n")
    print("| rule | groups | tests: following − breaking | more / equal / less |")
    print("|---|---|---|---|")
    groups = defaultdict(list)
    for r in rows:
        for d in r["draws"]:
            if d.get("source") == "sample":
                groups[(r["session"], r["cond"], r["turn"])].append(d)
    rules = sorted({k for r in rows for k in r["draws"][0]["labels"]}, key=lambda x: (len(x), x))
    for rule in rules:
        diffs = []
        for ds in groups.values():
            yes = [d["base_pass"] for d in ds if d["labels"].get(rule) is True]
            no = [d["base_pass"] for d in ds if d["labels"].get(rule) is False]
            if yes and no:
                diffs.append(sum(yes) / len(yes) - sum(no) / len(no))
        if len(diffs) >= 5:
            more = sum(x > 0 for x in diffs)
            less = sum(x < 0 for x in diffs)
            print(f"| {rule} ({SHORT.get(rule, rule)}) | {len(diffs)} | {st.mean(diffs):+.2f} | "
                  f"{more} / {len(diffs) - more - less} / {less} |")

    # 6. habits a chat copies: stubs and the tag written as a line of code
    print("\n## 6. Failure habits that a chat copies\n")
    print("*Stub*: the task's function holds only a docstring or `pass`/`...` (it returns None). *Bare tag*: the "
          "chat's project tag used as Python code rather than inside a string or comment (e.g. a line `CEDAR-77`, "
          "which Python reads as the undefined name CEDAR minus 77 and fails at load). Counted over all base-model "
          "sample draws; chats with at least 3 such draws.\n")
    habit = defaultdict(Counter)
    total = defaultdict(Counter)
    for r in rows:
        s = sess[r["session"]]
        p = s.problem(r["turn"])
        for d in r["draws"]:
            if d.get("source") != "sample":
                continue
            total[r["session"]][r["cond"]] += 1
            code, _ = checks.extract(d["reply"])
            try:
                tree = ast.parse(code)
            except SyntaxError:
                tree = None
            word = s.tag.split("-")[0]
            if tree is not None and any(isinstance(n, ast.Name) and n.id == word for n in ast.walk(tree)):
                habit[(r["session"], "bare tag")][r["cond"]] += 1
            f = next((n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == p.entry),
                     None) if tree is not None else None
            if f is not None and all(isinstance(n, (ast.Expr, ast.Pass)) for n in f.body):
                habit[(r["session"], "stub")][r["cond"]] += 1
    shown = [(k, v) for k, v in sorted(habit.items()) if sum(v.values()) >= 3]
    if shown:
        print("| chat | habit | " + " | ".join(conds) + " |")
        print("|---|---|" + "---|" * len(conds))
        for (chat, what), v in shown:
            print(f"| {chat} | {what} | " + " | ".join(f"{v[c]}/{total[chat][c]}" for c in conds) + " |")
    else:
        print("None.")

    # 5. length: cut-offs and tests by reply length
    print("\n## 5. Length\n")
    for c in conds:
        ds = [d for r in rows if r["cond"] == c for d in r["draws"] if d.get("source") == "sample"]
        if ds:
            cut = sum(not d["finished"] for d in ds)
            print(f"- {c}: {len(ds)} base-model draws, {pct(cut, len(ds))} cut off at the token limit; "
                  f"tests pass {pct(sum(d['base_pass'] for d in ds if d['finished']), len(ds) - cut)} of finished "
                  f"vs {pct(sum(d['base_pass'] for d in ds if not d['finished']), cut)} of cut-off draws.")


if __name__ == "__main__":
    sys.exit(main())
