"""Step 1 analysis of docs/intent_direction_proposal.md: fit per-rule intent directions and test them.

Input: the folder written by scripts/intent_direction.py (contexts.jsonl + resid/). CPU only. Every vector is the
residual stream after a layer at the last prompt token, divided by its RMS (ĥ).

Directions for rule r, per layer, always fitted WITHOUT the chat they are scored on (leave one chat out):
  joint       (MAIN) ridge regression of ĥ on every rule's own pass rate k/4, within (chat, turn) cells (so the
              task is held fixed); r's coefficient. Separates rules whose outcomes move together: on synthetic
              vectors with a planted direction, dm was pulled toward co-moving rules and fell below chance.
  dm          paired difference of means: over the groups of r (same chat, turn and rules; a history with own
              k >= 3/4 vs one with k <= 1/4), mean ĥ(good) − mean ĥ(bad), summed, unit length (the simple version)
  joint+prev  the same with the previous reply's labels as extra regressors; r's OUTCOME coefficient, i.e. the
              part of the outcome direction not explained by the memory of the last reply
  mem         ridge on the previous reply's labels only (the memory direction; comparison)
Fits use only histories the base model wrote itself (no repair, no 4B). The layer is chosen per rule class by an
inner leave-one-chat-out inside the training chats (nested), so the held-out chat never picks its own layer.

Tests (proposal §4): T1 paired accuracy on held-out groups with baselines (previous label, track record, random
directions; nulls: outcomes permuted within (chat, turn) cells for joint, group signs flipped for dm); T2 the same on pairs whose last replies share the label; z by outcome;
E2 cosines with the memory direction and with the rule line's own direction (ĥ with the line − without it); T5 how
often the good and bad contexts' likeliest first token differs, and (--lens) the logit lens of each direction; T6
transfer to repaired / 4B histories, to the precedent swap (H+ vs H−) and to turn 1.

Outputs in --dir: report.md, results.json, directions.pt (full-data directions per method, chosen layers, and the
mean z of good and bad contexts per rule and layer: the set-points for step 2's clamp).

    PYTHONPATH=. uv run python scripts/intent_report.py --dir <intent run> [--lens] [--perms 200]
"""

from __future__ import annotations

import argparse
import collections
import dataclasses
import json
import random
import statistics as st
from pathlib import Path

import torch

from hid import intent as I
from hid.requirements import BY_ID

CLASS = {"G": "fading", "mixed": "mixed", "KV": "exact", "?": "unclassed"}
ORDER = ["fading", "mixed", "exact", "unclassed"]
METHODS = ["joint", "dm", "joint+prev", "mem"]
MAIN = "joint"  # the proposal's E1: all rules fitted together, so rules whose outcomes move together are separated
GATE = 0.75  # proposal T1 bar


def cls(r: str) -> str:
    return CLASS.get(BY_ID[r].predicted, "unclassed")


def unit(v: torch.Tensor) -> torch.Tensor:
    return v / v.norm(dim=-1, keepdim=True).clamp_min(1e-12)


def load(d: Path):
    meta = [json.loads(line) for line in open(d / "contexts.jsonl")]
    seen, rows = set(), []
    for m in meta:  # a key saved twice (interrupted shard write) keeps its first copy
        if m["key"] not in seen:
            seen.add(m["key"])
            rows.append(m)
    shards, H = {}, []
    for m in rows:
        if m["shard"] not in shards:
            shards[m["shard"]] = torch.load(d / "resid" / m["shard"])
        H.append(shards[m["shard"]][m["index"]].float())
    X = torch.stack(H)
    X = X / X.pow(2).mean(-1, keepdim=True).sqrt().clamp_min(1e-12)
    names = {f.name for f in dataclasses.fields(I.Context)} - {"replies"}
    ctxs = [I.Context(replies=[], **{k: m[k] for k in names if k in m}) for m in rows]
    return rows, ctxs, X


def boot(vals: list[tuple[str, float]], B: int = 2000, seed: int = 0) -> tuple[float, float]:
    """95% interval of the mean over groups, resampling chats."""
    by = collections.defaultdict(list)
    for c, v in vals:
        by[c].append(v)
    chats = sorted(by)
    if len(chats) < 2:
        return float("nan"), float("nan")
    rng = random.Random(seed)
    means = []
    for _ in range(B):
        xs = [v for c in rng.choices(chats, k=len(chats)) for v in by[c]]
        means.append(sum(xs) / len(xs))
    means.sort()
    return means[int(0.025 * B)], means[int(0.975 * B) - 1]


def auroc(pos: list[float], neg: list[float]) -> float | None:
    if not pos or not neg:
        return None
    s = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return s / (len(pos) * len(neg))


def fmt(x, nd=2) -> str:
    return "–" if x is None or (isinstance(x, float) and x != x) else f"{x:.{nd}f}"


class Fits:
    """Sufficient statistics per chat, so a fit leaving out any set of chats is a subtraction."""

    def __init__(self, X, idx, ctxs, g_own, rules):
        L, d = X.shape[1:]
        self.rules, self.L, self.d = rules, L, d
        self.col = {r: i for i, r in enumerate(rules)}
        # dm: per (chat, rule) sum of the group differences; the per-group differences are kept for the null
        self.D, self.D_key = [], []
        self.S = collections.defaultdict(lambda: torch.zeros(L, d))
        self.n = collections.Counter()
        for g in g_own:
            dg = X[[idx[k] for k in g.good]].mean(0) - X[[idx[k] for k in g.bad]].mean(0)
            self.D.append(dg)
            self.D_key.append((g.chat_id, g.rule))
            self.S[(g.chat_id, g.rule)] += dg
            self.n[(g.chat_id, g.rule)] += 1
        self.tot = {r: sum((v for (c, q), v in self.S.items() if q == r), torch.zeros(L, d)) for r in rules}
        self.tot_n = {r: sum(v for (c, q), v in self.n.items() if q == r) for r in rules}
        # joint: within-cell demeaned regressors [k/4 of every rule, previous label of every rule]
        R = len(rules)
        cells = collections.defaultdict(list)
        for c in ctxs:
            if c.kind == "hist" and c.own:
                cells[(c.chat_id, c.turn)].append(c)
        self.cells = []  # (chat, context indices, within-cell demeaned regressors) for the permutation null
        self.A = collections.defaultdict(lambda: torch.zeros(2 * R, 2 * R, dtype=torch.float64))
        self.B = collections.defaultdict(lambda: torch.zeros(2 * R, L * d, dtype=torch.float64))
        for (chat, _), cs in cells.items():
            if len(cs) < 2:
                continue
            P = torch.full((len(cs), 2 * R), float("nan"), dtype=torch.float64)
            for i, c in enumerate(cs):
                for r, v in c.rules.items():
                    if r in self.col:
                        P[i, self.col[r]] = v["k"] / v["n"]
                        P[i, R + self.col[r]] = float(v["prev"]) if v["prev"] is not None else float("nan")
            ok = ~torch.isnan(P)
            mean = torch.where(ok, P, 0).sum(0) / ok.sum(0).clamp_min(1)
            P = torch.where(ok, P - mean, 0)
            self.cells.append((chat, [idx[c.key] for c in cs], P))
            Xc = X[[idx[c.key] for c in cs]].double().reshape(len(cs), -1)
            Xc = Xc - Xc.mean(0)
            self.A[chat] += P.T @ P
            self.B[chat] += P.T @ Xc
        self.A_tot = sum(self.A.values(), torch.zeros(2 * R, 2 * R, dtype=torch.float64))
        self.B_tot = sum(self.B.values(), torch.zeros(2 * R, L * d, dtype=torch.float64))

    def dm(self, exclude=(), S=None, tot=None) -> dict:
        S, tot = S or self.S, tot or self.tot
        out = {}
        for r in self.rules:
            v, n = tot[r].clone(), self.tot_n[r]
            for c in exclude:
                if (c, r) in S:
                    v -= S[(c, r)]
                    n -= self.n[(c, r)]
            out[r] = unit(v) if n > 0 and v.abs().sum() > 0 else None
        return out

    def ridge(self, method: str, exclude=(), coef: str = "out") -> dict:
        """method joint (outcomes), joint+prev (outcomes and previous labels) or mem (previous labels). Returns r's
        outcome coefficient, or with coef="prev" its previous-label coefficient (joint+prev and mem)."""
        R = len(self.rules)
        cols = {"joint": list(range(R)), "joint+prev": list(range(2 * R)), "mem": list(range(R, 2 * R))}[method]
        A, B = self.A_tot.clone(), self.B_tot.clone()
        for c in exclude:
            if c in self.A:
                A -= self.A[c]
                B -= self.B[c]
        A, B = A[cols][:, cols], B[cols]
        lam = 1e-3 * A.diagonal().sum() / len(cols) + 1e-9
        U = torch.linalg.solve(A + lam * torch.eye(len(cols), dtype=A.dtype), B).float()
        U = U.reshape(len(cols), self.L, self.d)
        pos = {c: i for i, c in enumerate(cols)}
        out = {}
        for r, j in self.col.items():
            src = j if method == "joint" or (method == "joint+prev" and coef == "out") else R + j
            i = pos.get(src)
            out[r] = unit(U[i]) if i is not None and A[i, i] > 1e-6 else None
        return out

    def fit(self, method: str, exclude=()) -> dict:
        return self.dm(exclude) if method == "dm" else self.ridge(method, exclude)


def z_layers(X, idx, keys, dirs: dict, rules_of: dict) -> dict:
    """key -> rule -> (L,) projection of ĥ on the rule's direction at every layer."""
    out = {}
    for k in keys:
        x = X[idx[k]]
        out[k] = {r: (x * dirs[r]).sum(-1) for r in rules_of[k] if dirs.get(r) is not None}
    return out


def group_acc_layers(z: dict, g: I.Group, pairs) -> torch.Tensor | None:
    vals = [(z[p.good][g.rule] > z[p.bad][g.rule]).float() + 0.5 * (z[p.good][g.rule] == z[p.bad][g.rule]).float()
            for p in pairs if g.rule in z.get(p.good, {}) and g.rule in z.get(p.bad, {})]
    return torch.stack(vals).mean(0) if vals else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--perms", type=int, default=200, help="sign-permutation null draws (dm)")
    ap.add_argument("--randoms", type=int, default=20, help="random-direction baseline draws")
    ap.add_argument("--lens", action="store_true", help="logit lens (reads the unembedding from the checkpoint)")
    ap.add_argument("--model", default=None, help="for --lens (default: the collect run's model)")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    d = Path(a.dir)
    rows, ctxs, X = load(d)
    L = X.shape[1]
    idx = {c.key: i for i, c in enumerate(ctxs)}
    by_key = {c.key: c for c in ctxs}
    meta = {m["key"]: m for m in rows}
    hist = [c for c in ctxs if c.kind == "hist"]
    g_all, g_own = I.groups(hist), I.groups(hist, own_only=True)
    rules = sorted({g.rule for g in g_own})
    chats = sorted({c.chat_id for c in hist})
    fits = Fits(X, idx, ctxs, g_own, rules)
    scored = [c for c in ctxs if c.kind in ("hist", "turn1", "swap")]
    keys_of = collections.defaultdict(list)
    for c in scored:
        keys_of[c.chat_id].append(c.key)
    rules_of = {c.key: [r for r in c.rules if r in fits.col] for c in scored}
    groups_of = collections.defaultdict(list)
    for g in g_all:
        groups_of[g.chat_id].append(g)

    # ------------------------------------------------ nested layer choice and held-out scores
    Z = {m: {} for m in METHODS}  # method -> key -> rule -> (L,) from the fold that holds the key's chat out
    lstar = {m: {} for m in METHODS}  # method -> chat -> class -> layer
    for m in METHODS:
        for c in chats:
            acc = collections.defaultdict(lambda: torch.zeros(L))
            cnt = collections.Counter()
            for c2 in chats:
                if c2 == c:
                    continue
                dirs = fits.fit(m, exclude=(c, c2))
                z = z_layers(X, idx, keys_of[c2], dirs, rules_of)
                for g in groups_of[c2]:
                    v = group_acc_layers(z, g, [p for p in g.pairs if p.own])
                    if v is not None:
                        acc[cls(g.rule)] += v
                        cnt[cls(g.rule)] += 1
            pooled = sum(acc.values(), torch.zeros(L)) / max(1, sum(cnt.values()))
            lstar[m][c] = {k: int((acc[k] / cnt[k]).argmax()) if cnt[k] else int(pooled.argmax()) for k in ORDER}
            Z[m].update(z_layers(X, idx, keys_of[c], fits.fit(m, exclude=(c,)), rules_of))
        print(f"{m}: nested layer choice done", flush=True)

    def zsel(m: str, key: str, r: str):
        v = Z[m].get(key, {}).get(r)
        return None if v is None else float(v[lstar[m][by_key[key].chat_id][cls(r)]])

    # ------------------------------------------------ paired accuracy on subsets, with baselines
    SUBSETS = {
        "own": lambda p: p.own,
        "same last label (own)": lambda p: p.own and p.same_label,
        "rule-specific (own)": lambda p: p.own and p.specific,
        "open vs early": lambda p: p.free,
        "transfer: repaired / 4B histories": lambda p: not p.own,
    }

    def scores(z_of):  # z_of(key, rule) -> float | None
        return lambda g: {k: z_of(k, g.rule) for k in set(g.good) | set(g.bad)}

    readouts = {m: scores(lambda k, r, m=m: zsel(m, k, r)) for m in METHODS}
    readouts["previous label"] = scores(lambda k, r: float(by_key[k].rules[r]["prev"]))
    readouts["track record"] = scores(lambda k, r: by_key[k].rules[r]["track"])

    def table(readout, filt, groups=g_all):
        vals = []
        for g in groups:
            ps = [p for p in g.pairs if filt(p)]
            if ps:
                v = I.pair_acc(readout(g), ps)
                if v is not None:
                    vals.append((g, v))
        return vals

    def summarize(vals, by=lambda g: cls(g.rule)):
        out = {}
        for k in ORDER + ["all"]:
            vs = [(g.chat_id, v) for g, v in vals if k == "all" or by(g) == k]
            if vs:
                lo, hi = boot(vs, seed=a.seed)
                out[k] = {"acc": sum(v for _, v in vs) / len(vs), "n": len(vs),
                          "chats": len({c for c, _ in vs}), "lo": lo, "hi": hi}
        return out

    res = {"subsets": {}}
    for sname, filt in SUBSETS.items():
        res["subsets"][sname] = {name: summarize(table(f, filt)) for name, f in readouts.items()}

    # ------------------------------------------------ baselines: random directions and permutation nulls
    gen = torch.Generator().manual_seed(a.seed)
    dim = X.shape[2]

    def pct(xs, q):
        xs = sorted(xs)
        return xs[min(len(xs) - 1, int(q * len(xs)))] if xs else None

    def own_summary(zfun):  # zfun(key, rule) -> float | None  ->  class -> accuracy on own pairs
        return {k: v["acc"] for k, v in summarize(table(scores(zfun), SUBSETS["own"])).items()}

    rand_acc = collections.defaultdict(list)
    for _ in range(a.randoms):
        Rd = {r: unit(torch.randn(L, dim, generator=gen)) for r in rules}
        zr = {}
        for c in chats:
            zr.update(z_layers(X, idx, keys_of[c], Rd, rules_of))
        for k, v in own_summary(lambda k, r: None if r not in zr.get(k, {}) else
                                float(zr[k][r][lstar[MAIN][by_key[k].chat_id][cls(r)]])).items():
            rand_acc[k].append(v)

    # joint: the outcome rows permuted within each (chat, turn) cell (only the layers some fold chose are refitted)
    perm = {"joint": collections.defaultdict(list), "dm": collections.defaultdict(list)}
    layers = sorted({ell for c in chats for ell in lstar["joint"][c].values()})
    lpos = {ell: i for i, ell in enumerate(layers)}
    R = len(rules)
    Xsel = []
    for chat, rows_i, P in fits.cells:
        xc = X[rows_i][:, layers].double().reshape(len(rows_i), -1)
        Xsel.append(xc - xc.mean(0))
    A_c = {c: fits.A[c][:R, :R] for c in fits.A}
    A_t = fits.A_tot[:R, :R]
    for b in range(a.perms):
        Bc = collections.defaultdict(lambda: torch.zeros(R, len(layers) * dim, dtype=torch.float64))
        for (chat, rows_i, P), xc in zip(fits.cells, Xsel):
            pi = torch.randperm(len(rows_i), generator=gen)
            Bc[chat] += P[pi][:, :R].T @ xc
        Bt = sum(Bc.values(), torch.zeros(R, len(layers) * dim, dtype=torch.float64))
        zp = {}
        for c in chats:
            A = A_t - A_c.get(c, 0)
            B = Bt - Bc[c] if c in Bc else Bt
            lam = 1e-3 * A.diagonal().sum() / R + 1e-9
            U = unit(torch.linalg.solve(A + lam * torch.eye(R, dtype=A.dtype), B).float().reshape(R, len(layers), dim))
            for k in keys_of[c]:
                zp[k] = {r: float((X[idx[k], lstar["joint"][c][cls(r)]] * U[fits.col[r], lpos[lstar["joint"][c][cls(r)]]]).sum())
                         for r in rules_of[k] if A[fits.col[r], fits.col[r]] > 1e-6}
        for k, v in own_summary(lambda k, r: zp.get(k, {}).get(r)).items():
            perm["joint"][k].append(v)
        if b % 50 == 49:
            print(f"joint null: {b + 1}/{a.perms}", flush=True)
    # dm: the sign of every group's difference flipped at random
    D = torch.stack(fits.D) if fits.D else None
    for b in range(a.perms if D is not None else 0):
        s = (torch.randint(0, 2, (len(fits.D),), generator=gen) * 2 - 1).float()
        S = collections.defaultdict(lambda: torch.zeros(L, dim))
        for i, key in enumerate(fits.D_key):
            S[key] += s[i] * D[i]
        tot = {r: sum((v for (c, q), v in S.items() if q == r), torch.zeros(L, dim)) for r in rules}
        zp = {}
        for c in chats:
            zp.update(z_layers(X, idx, keys_of[c], fits.dm((c,), S=S, tot=tot), rules_of))
        for k, v in own_summary(lambda k, r: None if r not in zp.get(k, {}) else
                                float(zp[k][r][lstar["dm"][by_key[k].chat_id][cls(r)]])).items():
            perm["dm"][k].append(v)
        if b % 50 == 49:
            print(f"dm null: {b + 1}/{a.perms}", flush=True)
    res["random"] = {k: {"mean": st.mean(v), "p95": pct(v, 0.95)} for k, v in rand_acc.items()}
    res["perm"] = {m: {k: {"mean": st.mean(v), "p95": pct(v, 0.95), "p975": pct(v, 0.975)} for k, v in perm[m].items()}
                   for m in perm}

    # per rule (own pairs)
    per_rule = {}
    for name in (MAIN, "dm", "previous label", "track record"):
        for g, v in table(readouts[name], SUBSETS["own"]):
            per_rule.setdefault(g.rule, collections.defaultdict(list))[name].append((g.chat_id, v))

    # layer profile: outer (not nested) paired accuracy per layer, own pairs
    profile = {}
    for m in (MAIN, "dm"):
        prof = collections.defaultdict(lambda: torch.zeros(L))
        pcnt = collections.Counter()
        for g in g_all:
            v = group_acc_layers(Z[m], g, [p for p in g.pairs if p.own])
            if v is not None:
                prof[cls(g.rule)] += v
                pcnt[cls(g.rule)] += 1
        profile[m] = {k: (prof[k] / pcnt[k]).tolist() for k in ORDER if pcnt[k]}

    # ------------------------------------------------ z by outcome within the task (own hist contexts, MAIN)
    # every score is centred within its (chat, turn) cell, so the task drops out, then scaled per rule
    def centred(fn):
        cells = collections.defaultdict(list)
        for c in hist:
            if c.own:
                for r in c.rules:
                    v = fn(c, r)
                    if v is not None:
                        cells[(c.chat_id, c.turn, r)].append((c, v))
        out = {}
        for (_, _, r), cv in cells.items():
            if len(cv) > 1:
                m0 = st.mean(v for _, v in cv)
                for c, v in cv:
                    out[(c.key, r)] = v - m0
        return out

    zc = centred(lambda c, r: zsel(MAIN, c.key, r))
    sd = collections.defaultdict(list)
    for (k, r), v in zc.items():
        sd[r].append(v)
    sd = {r: (st.pstdev(v) or 1.0) for r, v in sd.items()}
    pc = centred(lambda c, r: float(c.rules[r]["prev"]))
    tc = centred(lambda c, r: c.rules[r]["track"])
    by_k = collections.defaultdict(lambda: collections.defaultdict(list))
    au = collections.defaultdict(lambda: collections.defaultdict(lambda: ([], [])))
    for (key, r), v in zc.items():
        c = by_key[key]
        kk = c.rules[r]["k"]
        by_k[cls(r)][round(kk)].append(v / sd[r])
        for name, s in ((f"z ({MAIN})", v), ("previous label", pc.get((key, r))), ("track record", tc.get((key, r)))):
            if s is not None and kk >= I.GOOD:
                au[cls(r)][name][0].append(s)
            elif s is not None and kk <= I.BAD:
                au[cls(r)][name][1].append(s)
    zk = {k: {b: (st.mean(v), len(v)) for b, v in sorted(by_k[k].items())} for k in ORDER if by_k[k]}
    aurocs = {k: {n: auroc(*au[k][n]) for n in au[k]} for k in ORDER if au[k]}

    # ------------------------------------------------ full-data directions, set-points, E2 cosines
    full = {m: fits.fit(m) for m in METHODS}
    lmode = {m: {k: collections.Counter(lstar[m][c][k] for c in chats).most_common(1)[0][0] for k in ORDER}
             for m in METHODS}
    good_z, bad_z = {}, {}
    for m in METHODS:
        gz, bz = {}, {}
        for r in rules:
            v = full[m][r]
            if v is None:
                continue
            gk = sorted({k for g in g_own if g.rule == r for k in g.good})
            bk = sorted({k for g in g_own if g.rule == r for k in g.bad})
            gz[r] = (X[[idx[k] for k in gk]] * v).sum(-1).mean(0).tolist()
            bz[r] = (X[[idx[k] for k in bk]] * v).sum(-1).mean(0).tolist()
        good_z[m], bad_z[m] = gz, bz
    # the rule line's own direction: ĥ(with the line) − ĥ(without it), open's turns 1-2, mean over chats
    dl = collections.defaultdict(list)
    for c in ctxs:
        if c.kind == "drop" and c.base_key in idx:
            dl[c.drop].append(X[idx[c.base_key]] - X[idx[c.key]])
    d_rule = {r: unit(torch.stack(v).mean(0)) for r, v in dl.items()}

    def cos_at(u, v, layer):
        return float((u[layer] * v[layer]).sum()) if u is not None and v is not None else None

    e2 = {}
    for r in rules:
        lay = lmode[MAIN][cls(r)]
        u = full[MAIN][r]
        others = [abs(x) for x in (cos_at(u, d_rule[q], lay) for q in d_rule if q != r) if x is not None]
        prof_rule = [cos_at(u, d_rule.get(r), ell) for ell in range(L)] if r in d_rule else []
        e2[r] = {"layer": lay,
                 "cos(joint, dm)": cos_at(u, full["dm"][r], lay),
                 "cos(joint, mem)": cos_at(u, full["mem"][r], lay),
                 "cos(joint, joint+prev)": cos_at(u, full["joint+prev"][r], lay),
                 "cos(joint, rule line)": cos_at(u, d_rule.get(r), lay),
                 "max over layers": max((x for x in prof_rule if x is not None), default=None),
                 "cos(mem, rule line)": cos_at(full["mem"][r], d_rule.get(r), lay),
                 "other rules' lines (mean |cos|)": st.mean(others) if others else None}

    # ------------------------------------------------ T5: first-token difference; logit lens
    first_diff = collections.defaultdict(list)
    for g in g_all:
        for p in g.pairs:
            if p.own:
                first_diff[cls(g.rule)].append(meta[p.good]["first"]["ids"][0] != meta[p.bad]["first"]["ids"][0])
    first_share = {k: (sum(v) / len(v), len(v)) for k, v in first_diff.items()}
    lens = {}
    if a.lens:
        lens = logit_lens(a.model or json.load(open(d / "config.json"))["model"], full[MAIN], lmode[MAIN], rules)

    # ------------------------------------------------ T6: precedent swap and turn 1
    units = collections.defaultdict(dict)
    for c in ctxs:
        if c.kind == "swap":
            units[(c.chat_id, next(iter(c.rules)))][c.sign] = c
    swap = {}
    for m in (MAIN, "dm"):
        sw = collections.defaultdict(list)
        for (chat, r), u in units.items():
            if "+" in u and "-" in u:
                zp, zm = zsel(m, u["+"].key, r), zsel(m, u["-"].key, r)
                if zp is None or zm is None:
                    continue
                kp, km = (u[s].rules[r]["k"] / u[s].rules[r]["n"] for s in "+-")
                hit = 1.0 if zp > zm else 0.5 if zp == zm else 0.0
                for k in ("all", cls(r)) + (("outcome flipped",) if kp >= 0.75 and km <= 0.25 else ()):
                    sw[k].append(hit)
        swap[m] = {k: {"acc": sum(v) / len(v), "n": len(v)} for k, v in sw.items()}
    # turn 1: one context per chat, so no within-task pairs: z scaled per rule over the own hist contexts
    zs = collections.defaultdict(list)
    for c in hist:
        if c.own:
            for r in c.rules:
                v = zsel(MAIN, c.key, r)
                if v is not None:
                    zs[r].append(v)
    mu = {r: (st.mean(v), st.pstdev(v) or 1.0) for r, v in zs.items() if len(v) > 1}
    t1 = ([], [])
    for c in ctxs:
        if c.kind == "turn1":
            for r, v in c.rules.items():
                z = zsel(MAIN, c.key, r)
                if z is None or r not in mu:
                    continue
                z = (z - mu[r][0]) / mu[r][1]
                if v["k"] >= I.GOOD:
                    t1[0].append(z)
                elif v["k"] <= I.BAD:
                    t1[1].append(z)
    turn1 = {"auroc": auroc(*t1), "n_good": len(t1[0]), "n_bad": len(t1[1])}

    # ------------------------------------------------ save
    torch.save({"rules": rules, "layers": L, "main": MAIN, "norm": "h / rms(h) at the last prompt token",
                "directions": {m: {r: v for r, v in full[m].items() if v is not None} for m in METHODS},
                "rule_line": d_rule, "layer": lmode, "good_z": good_z, "bad_z": bad_z,
                "classes": {r: cls(r) for r in rules}}, d / "directions.pt")
    res.update(lstar={m: lstar[m] for m in METHODS}, layer_mode=lmode, profile=profile, z_by_k=zk, auroc=aurocs,
               e2=e2, first_token_differs=first_share, lens=lens, swap=swap, turn1=turn1,
               per_rule={r: {name: {"acc": st.mean(v for _, v in vs), "n": len(vs),
                                    "chats": len({c for c, _ in vs})} for name, vs in d_.items()}
                         for r, d_ in per_rule.items()},
               counts={"contexts": collections.Counter(c.kind for c in ctxs),
                       "length_ok": sum(m.get("len_ok", True) for m in rows), "groups": len(g_all),
                       "groups_own": len(g_own), "chats": len(chats)})
    json.dump(res, open(d / "results.json", "w"), indent=1, default=str)
    write_report(d / "report.md", res, rules)
    print(f"wrote {d / 'report.md'}")

def logit_lens(model: str, dirs: dict, layer: dict, rules: list[str], k: int = 8) -> dict:
    """Top / bottom tokens of W_U · ((1 + w_final) ⊙ v) and the largest |cos| with a token's unembedding row."""
    import glob

    import transformers
    from huggingface_hub import snapshot_download
    from safetensors import safe_open

    path = snapshot_download(model)
    E = w = None
    for f in glob.glob(f"{path}/*.safetensors"):
        with safe_open(f, "pt") as h:
            for name in h.keys():
                if name.endswith("embed_tokens.weight") and "mtp" not in name and "visual" not in name:
                    E = h.get_tensor(name).float()
                elif name.endswith("lm_head.weight"):
                    E = h.get_tensor(name).float()  # untied head takes precedence once read
                elif name.endswith("language_model.norm.weight") or name == "model.norm.weight":
                    w = h.get_tensor(name).float()
    tok = transformers.AutoTokenizer.from_pretrained(model)
    En = unit(E)
    out = {}
    gen = torch.Generator().manual_seed(0)
    base = float((En @ unit(torch.randn(E.shape[1], generator=gen))).abs().max())
    for r in rules:
        v = dirs.get(r)
        if v is None:
            continue
        u = v[layer[cls(r)]] * (1 + w)
        logits = E @ u
        top, bot = logits.topk(k).indices.tolist(), (-logits).topk(k).indices.tolist()
        c = En @ unit(u)
        out[r] = {"layer": layer[cls(r)], "top": [tok.decode([i]) for i in top],
                  "bottom": [tok.decode([i]) for i in bot], "max |cos| with a token": float(c.abs().max()),
                  "token": tok.decode([int(c.abs().argmax())]), "random direction max |cos|": base}
    return out


def write_report(path: Path, res: dict, rules: list[str]) -> None:
    W = []
    w = W.append
    cnt = res["counts"]
    w("# Intent direction, step 1: can a per-rule direction be read from good vs bad histories?\n")
    w(f"Contexts: {dict(cnt['contexts'])}; prompt lengths matching the runs' record: {cnt['length_ok']}. "
      f"Groups (same chat, turn and rules; own k ≥ 3/4 vs ≤ 1/4): {cnt['groups']} ({cnt['groups_own']} with "
      f"histories the base model wrote itself), {cnt['chats']} chats. Every number below is on chats held out of "
      f"the fit, with the layer chosen inside the training chats.\n")
    w(f"**Paired accuracy** = share of (good, bad) pairs where the good context scores higher (chance 0.50), averaged "
      f"over groups; 95% interval by resampling chats. Main estimator: **{MAIN}** (all rules' outcomes fitted "
      f"together within each chat and turn). dm = paired difference of means; joint+prev = {MAIN} with the previous "
      f"reply's labels as extra regressors (its outcome coefficient); mem = the previous-label direction alone.\n")

    own = res["subsets"]["own"]
    w("## T1. Readable? (own histories)\n")
    w(f"| class | groups | chats | {MAIN} | 95% CI | dm | joint+prev | mem | previous label | track record | "
      f"random (mean / p95) | null p97.5 ({MAIN} / dm) | gate |")
    w("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for k in ORDER + ["all"]:
        mn = own[MAIN].get(k)
        if not mn:
            continue
        rnd = res["random"].get(k, {})
        pj, pd = res["perm"]["joint"].get(k, {}), res["perm"]["dm"].get(k, {})
        dm = own["dm"].get(k, {}).get("acc")
        passed = [name for name, acc, null in ((MAIN, mn["acc"], pj.get("p975")), ("dm", dm, pd.get("p975")))
                  if acc is not None and acc >= GATE and (null is None or acc > null)]
        ok = ", ".join(passed)
        w(f"| {k} | {mn['n']} | {mn['chats']} | **{fmt(mn['acc'])}** | [{fmt(mn['lo'])}, {fmt(mn['hi'])}] | "
          + " | ".join(fmt(own[m].get(k, {}).get("acc")) for m in ["dm", "joint+prev", "mem", "previous label",
                                                                    "track record"])
          + f" | {fmt(rnd.get('mean'))} / {fmt(rnd.get('p95'))} | {fmt(pj.get('p975'))} / {fmt(pd.get('p975'))} | "
            f"{'**' + ok + '**' if ok else 'no'} |")
    w("")
    w(f"**Gate (proposal §8):** a class passes if {MAIN} or dm reaches {GATE} and beats its own permutation null at "
      "the 97.5th percentile (two estimators are tried, so each gets half the 5%); the cell names the one that passed. "
      "On synthetic vectors neither estimator was better everywhere: the joint fit resisted rules that move together, "
      "dm had less variance at d = 2048. Step 2 runs for the classes that pass. The previous label and the track record are "
      "what a checker on the history already knows; a direction that only matches them is a re-encoding of the "
      "history (see T2).\n")
    w("**Which number is the test.** The 95% interval resamples chats for the fitted directions; the folds' "
      "directions share most training chats, so it is too narrow (on synthetic vectors with nothing planted it "
      "excluded 0.50 once). The permutation null, which refits, is the test.\n")

    w("## Per rule (own histories)\n")
    w(f"| rule | class | groups | chats | {MAIN} | dm | previous label | track record |")
    w("|---|---|---|---|---|---|---|---|")
    for r, v in sorted(res["per_rule"].items(), key=lambda x: (ORDER.index(cls(x[0])), x[0])):
        mn = v.get(MAIN, {})
        w(f"| {r} | {cls(r)} | {mn.get('n', '–')} | {mn.get('chats', '–')} | {fmt(mn.get('acc'))} | "
          f"{fmt(v.get('dm', {}).get('acc'))} | {fmt(v.get('previous label', {}).get('acc'))} | "
          f"{fmt(v.get('track record', {}).get('acc'))} |")
    w("\nRules seen in ≤ 3 chats are fitted from very few chats when one is held out; read them as descriptive.\n")

    w("## T2 and other subsets\n")
    w(f"| subset | class | groups | {MAIN} | 95% CI | dm | joint+prev | mem | previous label | track record |")
    w("|---|---|---|---|---|---|---|---|---|---|")
    for sname, tab in res["subsets"].items():
        if sname == "own":
            continue
        for k in ORDER + ["all"]:
            mn = tab[MAIN].get(k)
            if mn:
                w(f"| {sname} | {k} | {mn['n']} | {fmt(mn['acc'])} | [{fmt(mn['lo'])}, {fmt(mn['hi'])}] | "
                  + " | ".join(fmt(tab[m].get(k, {}).get("acc")) for m in ["dm", "joint+prev", "mem",
                                                                           "previous label", "track record"]) + " |")
    w("\n**T2** is the 'same last label' rows: the two histories' last replies agree on the rule, so the previous "
      "label scores 0.50 by construction. A direction that still separates good from bad there carries more than "
      "the memory of the last reply. 'Transfer' = directions fitted on own histories, scored where one side was "
      "repaired or written by the 4B model (T6).\n")

    for m, prof in res["profile"].items():
        w(f"## Which layer? ({m}, own pairs, outer folds; not nested, for the shape only)\n")
        w("| layer | " + " | ".join(prof) + " |")
        w("|---|" + "---|" * len(prof))
        for ell in range(len(next(iter(prof.values())))):
            w(f"| {ell} | " + " | ".join(fmt(prof[k][ell]) for k in prof) + " |")
        w("")
    w(f"Chosen layers (most common over folds): {json.dumps(res['layer_mode'])}\n")

    w(f"## z by outcome, within the task ({MAIN}; centred in each chat and turn, scaled per rule)\n")
    w(f"| class | own k = 0 | 1 | 2 | 3 | 4 | AUROC z | AUROC previous label | AUROC track record |")
    w("|---|---|---|---|---|---|---|---|---|")
    for k, row in res["z_by_k"].items():
        au = res["auroc"].get(k, {})
        w(f"| {k} | " + " | ".join(f"{fmt(row[b][0])} (n={row[b][1]})" if b in row else "–" for b in range(5))
          + f" | {fmt(au.get(f'z ({MAIN})'))} | {fmt(au.get('previous label'))} | {fmt(au.get('track record'))} |")
    w("\nIf z is the decision variable, the mean rises with k and the locked ends (0 and 4) sit far apart.\n")

    w(f"## E2. What is the direction aligned with? (full-data fits, at the class's chosen layer)\n")
    cols = ["cos(joint, dm)", "cos(joint, mem)", "cos(joint, joint+prev)", "cos(joint, rule line)",
            "max over layers", "cos(mem, rule line)", "other rules' lines (mean |cos|)"]
    w("| rule | layer | " + " | ".join(cols) + " |")
    w("|---|---|" + "---|" * len(cols))
    for r, v in sorted(res["e2"].items(), key=lambda x: (ORDER.index(cls(x[0])), x[0])):
        w(f"| {r} | {v['layer']} | " + " | ".join(fmt(v[c]) for c in cols) + " |")
    w("\nRule line = ĥ with the rule's line − ĥ without it (open's turns 1–2, mean over chats). In d = 2048, two "
      "random directions have |cos| ≈ 0.02. High cos(joint, rule line) means the history pushes along the "
      "instruction's own direction (M2); high cos(joint, mem) with low rule-line cosine means a separate habit "
      "coordinate (M3).\n")

    w("## T5. Is it just the next token?\n")
    w("Share of own (good, bad) pairs whose likeliest first reply token differs: "
      + ", ".join(f"{k} {fmt(v[0])} (n={v[1]})" for k, v in res["first_token_differs"].items()) + ".\n")
    if res["lens"]:
        w("| rule | layer | top tokens | bottom tokens | max abs cos with a token (random ≈) |")
        w("|---|---|---|---|---|")
        for r, v in res["lens"].items():
            w(f"| {r} | {v['layer']} | {' '.join(repr(t) for t in v['top'])} | "
              f"{' '.join(repr(t) for t in v['bottom'])} | {fmt(v['max |cos| with a token'])} {v['token']!r} "
              f"({fmt(v['random direction max |cos|'])}) |")
        w("")

    w("## T6. Transfer\n")
    w("- Repaired / 4B histories: the 'transfer' rows above.")
    for m, sw in res["swap"].items():
        w(f"- Precedent swap, age 1 (H+ vs H−, rule line kept; {m}, fitted without the chat): "
          + ", ".join(f"{k} {fmt(v['acc'])} (n={v['n']})" for k, v in sw.items()) + ".")
    t1 = res["turn1"]
    w(f"- Turn 1 (no history; across chats, so the task is NOT held fixed), AUROC of z for own k ≥ 3 vs ≤ 1: "
      f"{fmt(t1['auroc'])} ({t1['n_good']} good, {t1['n_bad']} bad).\n")
    path.write_text("\n".join(W))

if __name__ == "__main__":
    main()
