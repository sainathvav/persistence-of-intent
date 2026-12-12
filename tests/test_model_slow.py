"""Real-model checks of the cache machinery (Qwen3.5-2B on CPU, a few minutes). Run with: pytest -m slow"""

import pytest
import torch

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def lm():
    from hid.model import load
    return load("Qwen/Qwen3.5-2B", threads=16)


@pytest.fixture(scope="module")
def session():
    from hid.sessions import draw_sessions
    return draw_sessions(1, m=5, seed=0, turns=1)[0]


def test_sampling_from_prefilled_cache_matches_plain_decoding(lm, session):
    from hid.model import prefill, prompt, sample
    p = prompt(lm, session.messages(1))
    plain = sample(lm, p.ids, 1, seed=0, temperature=0, max_new=24)[0][0]
    c, lp0 = prefill(lm, p.ids)
    cached = sample(lm, p.ids, 1, seed=0, temperature=0, max_new=24, cache=c, first_lp=lp0)[0][0]
    assert plain == cached
    batch = sample(lm, p.ids, 3, seed=0, temperature=0, max_new=24, cache=c, first_lp=lp0)
    assert all(x == plain for x, _ in batch)


def test_identity_patch_and_self_contrast(lm, session):
    from hid.measure import effects, four_caches
    from hid.model import gdn_states, prefill, prompt, score, with_gdn
    p = prompt(lm, session.messages(1))
    reply = lm.tok("```python\ndef f(x):\n    return x\n```", add_special_tokens=False).input_ids
    c, _ = prefill(lm, p.ids)
    a, _ = score(lm, c, reply)
    b, _ = score(lm, with_gdn(lm, c, gdn_states(lm, c)), reply)
    assert torch.allclose(a, b)
    e = effects(lm, four_caches(lm, p, p), reply, kl=False)  # F == A: every effect is zero
    assert abs(e["v"]["F"]) < 1e-6 and abs(e["phi_G"]) < 1e-6 and abs(e["phi_K"]) < 1e-6


def test_shapley_sums_and_patch_changes_something(lm, session):
    from hid.measure import effects, four_caches
    from hid.model import prompt
    rid = session.reqs[0]
    pF, pA = prompt(lm, session.messages(1)), prompt(lm, session.messages(1, drop=rid))
    reply = lm.tok("```python\ndef f(x):\n    return x\n```", add_special_tokens=False).input_ids
    e = effects(lm, four_caches(lm, pF, pA), reply, kl=True)
    assert abs(e["phi_G"] + e["phi_K"] - e["v"]["F"]) < 1e-6
    assert abs(e["phi_G_kl"] + e["phi_K_kl"] - e["v_kl"]["F"]) < 1e-6
    assert e["v"]["G"] != 0.0  # the GDN patch does change the reply's code length


def test_gate_recorder_shapes(lm, session):
    from hid.model import GateRecorder, prompt
    p = prompt(lm, session.messages(1))
    with GateRecorder(lm, k_dtype=torch.float32) as rec:
        with torch.no_grad():
            lm.model(input_ids=torch.tensor([p.ids]))
    assert sorted(rec.rec) == lm.linear_layers
    g, b, k = rec.cat(lm.linear_layers[0])
    T = len(p.ids)
    assert g.shape[0] == T and b.shape[0] == T and k.shape[0] == T
    assert (g <= 0).all() and ((b > 0) & (b < 1)).all()
    assert torch.allclose(k.norm(dim=-1), torch.ones_like(k[..., 0]), atol=1e-4)


def test_attention_mass(lm, session):
    from hid.model import attention_mass, prefill, prompt
    p = prompt(lm, session.messages(1))
    reply = lm.tok("```python\ndef f(x):\n    return x\n```", add_special_tokens=False).input_ids
    c, _ = prefill(lm, p.ids)
    rid = session.reqs[0]
    a, b = p.span(session.bullet(rid))
    m = attention_mass(lm, c, reply, {rid: (a, b), "everything": (0, len(p.ids))})
    L = len(lm.attn_layers)
    assert m[rid].shape[0] == L and m[rid].shape[-1] == len(reply) - 1
    assert (m[rid] >= 0).all() and (m[rid] <= m["everything"] + 1e-6).all()
    assert torch.allclose(m["everything"], m["_all_prompt"])
    assert (m["_all_prompt"] <= 1 + 1e-4).all()
    assert lm.model.config._attn_implementation == "sdpa"  # restored


def test_chunked_prefill_matches_single_pass(lm, session):
    from hid.model import gdn_states, prefill, prompt, score
    p = prompt(lm, session.messages(1))
    c1, lp1 = prefill(lm, p.ids, chunk=10**9)
    c2, lp2 = prefill(lm, p.ids, chunk=17)  # many uneven chunks
    assert torch.allclose(lp1, lp2, atol=1e-4)
    s1, s2 = gdn_states(lm, c1), gdn_states(lm, c2)
    for i in s1:
        assert torch.allclose(s1[i][0], s2[i][0], atol=1e-4, rtol=1e-3)
        assert torch.allclose(s1[i][1], s2[i][1], atol=1e-4, rtol=1e-3)  # float reassociation only
    reply = lm.tok("```python\ndef f(x):\n    return x\n```", add_special_tokens=False).input_ids
    assert torch.allclose(score(lm, c1, reply)[0], score(lm, c2, reply)[0], atol=1e-3)


def test_inplace_score_rewinds_and_views_match_copies(lm, session):
    import copy
    from hid.measure import effects, four_caches
    from hid.model import cache_len, gdn_states, prompt, score
    rid = session.reqs[0]
    pF, pA = prompt(lm, session.messages(1)), prompt(lm, session.messages(1, drop=rid))
    c = four_caches(lm, pF, pA)
    reply = lm.tok("```python\ndef f(x):\n    return x\n```", add_special_tokens=False).input_ids
    n0, s0 = cache_len(c.F), gdn_states(lm, c.F)
    a, _ = score(lm, c.F, reply)
    b, _ = score(lm, c.F, reply)  # the first call must have rewound the cache
    assert torch.equal(a, b) and cache_len(c.F) == n0
    assert all(torch.equal(s0[i][0], v[0]) for i, v in gdn_states(lm, c.F).items())
    ref = {name: score(lm, copy.deepcopy(getattr(c, name)), reply)[0].sum().item() for name in "AGK"}
    e = effects(lm, c, reply, kl=False)
    for name in "AGK":
        assert abs(-ref[name] / 0.6931471805599453 - e["ell"][name]) < 1e-3, name
    assert all(torch.equal(s0[i][0], v[0]) for i, v in gdn_states(lm, c.F).items())  # K view restored F


def test_sequential_sampling_matches_batched(lm, session):
    from hid.model import prefill, prompt, sample
    p = prompt(lm, session.messages(1))
    c, lp0 = prefill(lm, p.ids)
    batched = sample(lm, p.ids, 2, seed=0, temperature=0, max_new=16, cache=c, first_lp=lp0)
    seq = sample(lm, p.ids, 2, seed=0, temperature=0, max_new=16, cache=c, first_lp=lp0, max_batch_tokens=1)
    assert [x for x, _ in batched] == [x for x, _ in seq]
    again = sample(lm, p.ids, 1, seed=0, temperature=0, max_new=16, cache=c, first_lp=lp0, max_batch_tokens=1)
    assert again[0][0] == seq[0][0]  # the cache was rewound after sequential sampling
