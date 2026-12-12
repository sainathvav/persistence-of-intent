"""Two-pathway Shapley split of a requirement's effect (proposal §2).

Four contexts for one requirement r and one probe:
    F   prompt with r                         (both pathways carry r)       v(G,K)
    A   prompt without r                      (neither)                     v(0) = 0
    G   A's KV cache + F's GDN/conv states    (only fading memory carries r)  v(G)
    K   F's KV cache + A's GDN/conv states    (only eidetic memory carries r) v(K)

Effect v on a reply y, two versions:
    per string (bits):  v_c(y) = l(y|A) - l(y|c), so v_F(y) = I_w(y : r)   [handout Thm 2.11]
    KL (bits, diagnostic, as in the pilot): v_c = sum_t KL(F||A) - sum_t KL(F||c)

Shapley shares (exact: phi_G + phi_K = v_F):
    phi_G = (v_G + v_F - v_K) / 2,  phi_K = (v_K + v_F - v_G) / 2.

Memory: only the F and A caches exist. G and K are views: the other run's (small) GDN states are swapped
into A's or F's cache for the duration of a scoring pass and swapped back (`view`), and scoring itself runs
in place and rewinds (`model.score`), so no KV cache is ever copied. `G` / `K` attributes still return
separate copies for code that needs a cache object (e.g. sampling under a patched cache).
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass

import torch

from hid.model import LM, LN2, Prompt, gdn_states, gdn_swapped, kl_rows, prefill, score, with_gdn


@dataclass
class Caches:
    lm: LM
    F: object
    A: object
    sF: dict  # F's GDN states at the end of the prompt
    sA: dict
    lp0_F: torch.Tensor  # next-token log-probs at the last prompt position (first reply token), run F
    lp0_A: torch.Tensor  # same for run A (also the first-token distribution of G, whose KV is A's)

    def first_lp(self, name: str) -> torch.Tensor:
        return self.lp0_A if name in ("A", "G") else self.lp0_F

    @contextlib.contextmanager
    def view(self, name: str):
        """The cache for condition F, A, G or K, without copying any KV."""
        if name == "F":
            yield self.F
        elif name == "A":
            yield self.A
        elif name == "G":
            with gdn_swapped(self.lm, self.A, self.sF) as c:
                yield c
        elif name == "K":
            with gdn_swapped(self.lm, self.F, self.sA) as c:
                yield c
        else:
            raise ValueError(name)

    @property
    def G(self):  # a separate copy (memory: one more KV cache)
        return with_gdn(self.lm, self.A, self.sF)

    @property
    def K(self):
        return with_gdn(self.lm, self.F, self.sA)


def four_caches(lm: LM, pF: Prompt, pA: Prompt, F=None) -> Caches:
    """F and A are full-prompt caches; G and K swap the GDN (recurrent + conv) states as they are at the
    end of the prompt. F: an optional precomputed `prefill(lm, pF.ids)`, shared across the requirements of
    one probe (scoring rewinds it, and the K view restores its states, so it is left unchanged)."""
    cF, lpF = F if F is not None else prefill(lm, pF.ids)
    cA, lpA = prefill(lm, pA.ids)
    return Caches(lm=lm, F=cF, A=cA, sF=gdn_states(lm, cF), sA=gdn_states(lm, cA), lp0_F=lpF, lp0_A=lpA)


def shapley(vF: float, vG: float, vK: float) -> tuple[float, float]:
    return 0.5 * (vG + vF - vK), 0.5 * (vK + vF - vG)


@torch.no_grad()
def effects(lm: LM, c: Caches, reply: list[int], kl: bool = True, F_scored=None) -> dict:
    """Per-string code lengths (bits) under F, A, G, K, the per-string effects and Shapley shares, and
    (if kl) the KL-based effects with per-token KL(F||A) for top-k selection.

    F_scored: optional (token log-probs, full log-softmax) of the reply under F, from `score`, to reuse
    across the requirements of one session (F is the same full prompt for all of them). The full rows may
    live on the CPU; they are moved to the scoring device per comparison."""
    out: dict = {"n_tokens": len(reply) - 1}  # the first reply token is not scored (see model.prefill)
    if F_scored is None:
        with c.view("F") as cache:
            F_scored = score(lm, cache, reply, full=kl)
    lpF, fullF = F_scored
    ell = {"F": -lpF.sum().item() / LN2}
    kls = {}
    for name in ("A", "G", "K"):
        with c.view(name) as cache:
            lp, full = score(lm, cache, reply, full=kl)
        ell[name] = -lp.sum().item() / LN2
        if kl:
            kls[name] = kl_rows(fullF.to(full.device), full).cpu()
        del full
    out["ell"] = ell
    v = {k: ell["A"] - ell[k] for k in ("F", "G", "K")}
    out["v"] = v
    out["phi_G"], out["phi_K"] = shapley(v["F"], v["G"], v["K"])
    if kl:
        base = kls["A"]
        out["kl_tok_A"] = base.tolist()
        vk = {"F": base.sum().item(), "G": (base - kls["G"]).sum().item(), "K": (base - kls["K"]).sum().item()}
        out["v_kl"] = vk
        out["phi_G_kl"], out["phi_K_kl"] = shapley(vk["F"], vk["G"], vk["K"])
        top = base.topk(min(10, len(base))).indices
        bt = base[top].sum().item()
        out["recovery_kl"] = 1 - kls["G"].sum().item() / max(vk["F"], 1e-12)
        out["removal_kl"] = kls["K"].sum().item() / max(vk["F"], 1e-12)
        out["recovery_kl_top10"] = 1 - kls["G"][top].sum().item() / max(bt, 1e-12)
        out["removal_kl_top10"] = kls["K"][top].sum().item() / max(bt, 1e-12)
    return out
