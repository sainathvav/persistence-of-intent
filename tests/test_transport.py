"""D1 and D2 against a direct simulation of the HF update order (decay, then delta write)."""

import torch

from hid.transport import transport


def step(S, a, b, k, v):  # S: (H, dk, dv) ; reference kernel order
    S = S * a[:, None, None]
    kv_mem = torch.einsum("hd,hdv->hv", k, S)
    delta = (v - kv_mem) * b[:, None]
    return S + k[:, :, None] * delta[:, None, :]


def test_d1_d2_exact():
    torch.manual_seed(0)
    H, dk, dv, T = 3, 8, 8, 60  # keep |dS| far above float64 cancellation noise
    S1, S2 = torch.randn(H, dk, dv, dtype=torch.float64), torch.randn(H, dk, dv, dtype=torch.float64)
    dS0 = S1 - S2
    a = torch.rand(T, H, dtype=torch.float64) * 0.15 + 0.85
    b = torch.rand(T, H, dtype=torch.float64)
    k = torch.nn.functional.normalize(torch.randn(T, H, dk, dtype=torch.float64), dim=-1)
    v = torch.randn(T, H, dv, dtype=torch.float64)
    for t in range(T):
        S1, S2 = step(S1, a[t], b[t], k[t], v[t]), step(S2, a[t], b[t], k[t], v[t])
    out = transport(dS0, a.log(), b, k)
    assert torch.allclose(out["dS"].double(), S1 - S2, atol=1e-9, rtol=1e-6)  # D1
    lhs = (S1 - S2).flatten(1).norm(dim=1).log() - dS0.flatten(1).norm(dim=1).log()
    assert torch.allclose(lhs, out["decay"] + out["erase"], atol=1e-8)  # D2
    assert (out["erase"] <= 0).all() and (out["decay"] <= 0).all()


def test_erase_zero_for_orthogonal_keys():
    H, dk, dv, T = 1, 4, 4, 10
    dS0 = torch.zeros(H, dk, dv, dtype=torch.float64)
    dS0[0, 0, :] = 1.0  # the "requirement" lives on key direction e0
    k = torch.zeros(T, H, dk, dtype=torch.float64)
    k[:, 0, 1] = 1.0  # all new writes on e1, orthogonal
    out = transport(dS0, torch.full((T, H), -0.01, dtype=torch.float64), torch.full((T, H), 0.9, dtype=torch.float64), k)
    assert abs(out["erase"].item()) < 1e-12
    k[:, 0, :] = 0
    k[:, 0, 0] = 1.0  # writes on e0: full alignment, erase = T * 1/2 log((1-beta)^2)
    out = transport(dS0, torch.full((T, H), -0.01, dtype=torch.float64), torch.full((T, H), 0.9, dtype=torch.float64), k)
    assert abs(out["erase"].item() - T * torch.log(torch.tensor(0.1, dtype=torch.float64)).item()) < 1e-9


def test_long_horizon_no_underflow():
    """20k steps at alpha ~ 0.99: |dS| ~ e^-200, below float64's range for a naive product; the
    renormalized transport keeps a unit direction and the exact decay sum."""
    torch.manual_seed(1)
    H, dk, dv, T = 2, 8, 8, 20000
    dS0 = torch.randn(H, dk, dv, dtype=torch.float64)
    g = torch.full((T, H), -0.01, dtype=torch.float64)
    b = torch.rand(T, H, dtype=torch.float64) * 0.5
    k = torch.nn.functional.normalize(torch.randn(T, H, dk, dtype=torch.float64), dim=-1)
    out = transport(dS0, g, b, k)
    assert torch.allclose(out["dir"].flatten(1).norm(dim=1), torch.ones(H, dtype=torch.float32), atol=1e-5)
    assert torch.allclose(out["decay"], g.sum(0))
    assert (out["logn"] < -200).all() and torch.isfinite(out["logn"]).all()
    assert torch.allclose(out["logn"], out["n0"].log() + out["decay"] + out["erase"])
