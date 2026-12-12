"""Derivations D1 and D2 of the proposal, per GDN head.

Update (HF reference kernel order: decay, then delta write), S is d_k x d_v, |k| = 1:
    S_t = alpha_t (I - beta_t k_t k_t^T) S_{t-1} + beta_t k_t v_t^T.

D1  For two runs with the same layer inputs, dS_t = alpha_t (I - beta_t k_t k_t^T) dS_{t-1}.
D2  log|dS_t| - log|dS_0| = sum log alpha_t  (decay)
                          + sum 1/2 log(1 - beta_t (2 - beta_t) c_t^2)  (erase),
    c_t = |k_t^T dS_{t-1}| / |dS_{t-1}|: erase acts only along keys aligned with dS (alpha cancels in c_t).

Implementation: the direction of dS is renormalized every step and its log-norm is accumulated, so long
contexts never underflow and float32 is safe on GPU (float64 is used on CPU). Any number of heads can be
transported at once, e.g. all heads of all GDN layers stacked along the head dimension.
"""

from __future__ import annotations

import torch


@torch.no_grad()
def transport(dS0: torch.Tensor, g: torch.Tensor, beta: torch.Tensor, k: torch.Tensor,
              per_token: bool = False) -> dict:
    """dS0: (H, d_k, d_v); g = log alpha: (T, H); beta: (T, H); k: (T, H, d_k), L2-normalized.

    Returns per head (on CPU): `dir` (unit-norm final dS), `logn` (log |dS_T|), `dS` = dir * exp(logn),
    the total `decay` and `erase` (natural-log units; decay + erase = logn - log n0 exactly), `n0`, and if
    per_token the (T, H) increments and alignments. Heads with dS0 = 0 report zeros."""
    dt = torch.float64 if dS0.device.type == "cpu" else torch.float32
    dev = dS0.device
    tiny = 1e-300 if dt == torch.float64 else 1e-30
    D = dS0.to(dt).clone()
    n0 = D.flatten(1).norm(dim=1)
    live = n0 > 0
    D = D / n0.clamp_min(tiny)[:, None, None]
    T, H = g.shape
    g, beta = g.to(dev, dt), beta.to(dev, dt)
    dec = torch.zeros(T, H, dtype=dt, device=dev)
    ers = torch.zeros(T, H, dtype=dt, device=dev)
    aln = torch.zeros(T, H, dtype=dt, device=dev)
    for t in range(T):
        kt = k[t].to(dev, dt)
        kD = torch.einsum("hd,hdv->hv", kt, D)  # k^T D, with |D| = 1
        c = kD.norm(dim=1)
        D = D - beta[t][:, None, None] * kt[:, :, None] * kD[:, None, :]
        D = D / D.flatten(1).norm(dim=1).clamp_min(tiny)[:, None, None]
        dec[t] = g[t]
        ers[t] = 0.5 * torch.log1p(-(beta[t] * (2 - beta[t]) * c ** 2).clamp(max=1 - 1e-12))
        aln[t] = c
    dec, ers = dec * live, ers * live
    logn = torch.where(live, n0.clamp_min(tiny).log() + dec.sum(0) + ers.sum(0),
                       torch.full_like(n0, -float("inf")))
    out = {"dir": (D * live[:, None, None]).float().cpu(), "logn": logn.cpu(),
           "decay": dec.sum(0).cpu(), "erase": ers.sum(0).cpu(), "n0": n0.cpu()}
    out["dS"] = (out["dir"].double() * out["logn"].double().exp()[:, None, None]).float()
    if per_token:
        out.update(decay_t=dec.cpu(), erase_t=ers.cpu(), align_t=aln.cpu())
    return out


def halflife(g: torch.Tensor) -> torch.Tensor:
    """Median per-head half-life in tokens from g = log alpha (T, H)."""
    return (0.6931471805599453 / (-g.float()).clamp_min(1e-12)).median(0).values.cpu()
