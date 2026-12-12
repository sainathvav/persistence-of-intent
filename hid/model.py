"""Model loading, chat tokenization, sampling, and the hybrid-cache operations behind the measurements.

Cache layout (transformers 5.20, Qwen3.5): `DynamicCache.layers[i]` is a `LinearAttentionLayer` for Gated
DeltaNet layers (`recurrent_states[0]`: (1, H, d_k, d_v) fp32; `conv_states[0]`: the short-conv window)
and a `DynamicLayer` (`keys`, `values`) for the full-attention layers. GDN states cannot be truncated,
so every branch works on a deep copy.
"""

from __future__ import annotations

import contextlib
import copy
import math
import os
from dataclasses import dataclass

# Reduce CUDA memory fragmentation at long contexts (the allocator reads this at its first allocation,
# which happens after this import in every script).
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
import torch.nn.functional as F
import transformers
import transformers.models.qwen3_5.modeling_qwen3_5 as Q

LN2 = math.log(2)


@dataclass
class LM:
    tok: object
    model: object
    eos: list[int]
    linear_layers: list[int]  # indices of GDN layers
    attn_layers: list[int]

    @property
    def name(self) -> str:
        return self.model.config.name_or_path

    @property
    def device(self) -> torch.device:
        return next(self.model.parameters()).device

    def t(self, x) -> torch.Tensor:
        """A LongTensor of token ids (or positions) on the model's device."""
        return torch.as_tensor(x, dtype=torch.long, device=self.device)


def load(name: str = "Qwen/Qwen3.5-2B", threads: int | None = None, dtype=torch.float32,
         attn: str = "sdpa", device: str | None = None) -> LM:
    """device: None picks cuda when available. dtype may be a torch dtype or "float32" / "bfloat16"."""
    if threads:
        torch.set_num_threads(threads)
    if isinstance(dtype, str):
        dtype = getattr(torch, dtype)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    tok = transformers.AutoTokenizer.from_pretrained(name)
    model = transformers.AutoModelForCausalLM.from_pretrained(name, dtype=dtype, attn_implementation=attn)
    model = model.to(device).eval()
    cfg = getattr(model.config, "text_config", model.config)
    # pure-attention controls (e.g. Qwen3) may lack layer_types or use other attention names
    types = getattr(cfg, "layer_types", None) or ["full_attention"] * cfg.num_hidden_layers
    types = ["linear_attention" if t == "linear_attention" else "full_attention" for t in types]
    eos = sorted({tok.convert_tokens_to_ids(t) for t in ("<|im_end|>", "<|endoftext|>")})
    return LM(tok, model, eos, [i for i, t in enumerate(types) if t == "linear_attention"],
              [i for i, t in enumerate(types) if t == "full_attention"])


# ---------------------------------------------------------------- tokenization

@dataclass
class Prompt:
    ids: list[int]
    text: str
    offsets: list[tuple[int, int]]

    def span(self, substring: str, start_hint: int = 0) -> tuple[int, int]:
        """Token index range [a, b) covering the first occurrence of `substring` in the text."""
        c0 = self.text.index(substring, start_hint)
        c1 = c0 + len(substring)
        idx = [i for i, (a, b) in enumerate(self.offsets) if b > c0 and a < c1]
        return idx[0], idx[-1] + 1


def prompt(lm: LM, messages: list[dict]) -> Prompt:
    text = lm.tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=False, enable_thinking=False)
    enc = lm.tok(text, add_special_tokens=False, return_offsets_mapping=True)
    return Prompt(enc.input_ids, text, [tuple(o) for o in enc.offset_mapping])


def decode(lm: LM, ids: list[int]) -> str:
    return lm.tok.decode([t for t in ids if t not in lm.eos], skip_special_tokens=True)


# ---------------------------------------------------------------- sampling

@torch.no_grad()
def sample(lm: LM, ids: list[int], n: int, seed: int, temperature: float = 0.8, max_new: int = 384,
           cache=None, first_lp: torch.Tensor | None = None,
           max_batch_tokens: int = 65536) -> list[tuple[list[int], bool]]:
    """n samples; returns (token ids including the EOS if any, finished).

    With `cache` (a full-prompt cache, possibly patched): the first reply token is drawn from `first_lp`,
    the next-token log-probs at the last prompt position of the run that owns the KV cache (that position
    was computed before any patch), and generation continues from the cache. If n copies of the context
    would exceed `max_batch_tokens`, the samples are drawn one at a time on the cache itself (rewound after
    each), so memory does not grow with n at long contexts."""
    lm.model.generation_config = transformers.GenerationConfig(
        do_sample=temperature > 0, temperature=temperature if temperature > 0 else None, top_k=0, top_p=1.0,
        max_new_tokens=max_new - (1 if cache is not None else 0), eos_token_id=lm.eos,
        pad_token_id=lm.tok.pad_token_id if lm.tok.pad_token_id is not None else lm.eos[0])
    torch.manual_seed(seed)
    if cache is None:
        x = lm.t([ids])
        g = lm.model.generate(input_ids=x, attention_mask=torch.ones_like(x), num_return_sequences=n)
        rows = g[:, len(ids):].tolist()
    else:
        assert first_lp is not None and cache_len(cache) == len(ids)
        if temperature > 0:
            t0 = torch.multinomial(torch.softmax(first_lp / temperature, -1), n, replacement=True).tolist()
        else:
            t0 = [int(first_lp.argmax())] * n
        if n * len(ids) <= max_batch_tokens:
            c = expand_batch(cache, n)
            x = lm.t([ids + [t] for t in t0])
            g = lm.model.generate(input_ids=x, attention_mask=torch.ones_like(x), past_key_values=c)
            rows = g[:, len(ids):].tolist()
            del c
        else:
            rows = []
            for t in t0:
                with scratch(lm, cache) as c:
                    x = lm.t([ids + [t]])
                    g = lm.model.generate(input_ids=x, attention_mask=torch.ones_like(x), past_key_values=c)
                rows.append(g[0, len(ids):].tolist())
    out = []
    for row in rows:
        cut = next((i for i, t in enumerate(row) if t in lm.eos), None)
        out.append((row[: cut + 1] if cut is not None else row, cut is not None))
    return out


# ---------------------------------------------------------------- caches

PREFILL_CHUNK = 8192  # tokens per prefill forward: bounds activation memory at long contexts (exact: see note)


@torch.no_grad()
def prefill(lm: LM, ids: list[int], chunk: int = PREFILL_CHUNK):
    """Cache after the WHOLE prompt, and the next-token log-probs at its last position.

    Patching therefore swaps the GDN states as they are at the end of the prompt (the pilot's definition).
    The reply's first token is decided at the last prompt position, before any patch, so it is excluded
    from all scored comparisons (its KL(F||A) is ~0.003 bits in the gate).

    The prompt is fed in chunks; this is exact up to float reassociation: attention reads the cached keys,
    the GDN recurrence starts from the cached state, and the short conv prepends its cached inputs
    (`update_conv_state` in modeling_qwen3_5)."""
    cache, out = None, None
    for s in range(0, len(ids), chunk):
        part = ids[s:s + chunk]
        out = lm.model(input_ids=lm.t([part]), past_key_values=cache, use_cache=True, logits_to_keep=1,
                       position_ids=lm.t(range(s, s + len(part)))[None])
        cache = out.past_key_values
    return cache, torch.log_softmax(out.logits[0, -1].float(), -1)


def expand_batch(cache, n: int):
    """Deep copy of a batch-1 cache repeated n times along the batch dimension. (transformers 5.20's
    `batch_repeat_interleave` is not implemented for LinearAttentionLayer.)"""
    c = copy.deepcopy(cache)
    if n == 1:
        return c
    for layer in c.layers:
        if hasattr(layer, "recurrent_states"):
            for d in (layer.recurrent_states, layer.conv_states):
                for k in list(d):
                    if d[k] is not None:
                        d[k] = d[k].repeat_interleave(n, dim=0)
        else:
            layer.keys = layer.keys.repeat_interleave(n, dim=0)
            layer.values = layer.values.repeat_interleave(n, dim=0)
    return c


def gdn_states(lm: LM, cache) -> dict:
    return {i: (cache.layers[i].recurrent_states[0].clone(), cache.layers[i].conv_states[0].clone())
            for i in lm.linear_layers}


def set_gdn(lm: LM, cache, states: dict) -> None:
    """Install GDN (recurrent + conv) states into a cache, in place."""
    for i, (r, cv) in states.items():
        cache.layers[i].recurrent_states[0] = r.clone()
        cache.layers[i].conv_states[0] = cv.clone()


def with_gdn(lm: LM, cache, states: dict):
    """A deep copy of `cache` with the given GDN states (for code that needs a separate cache object)."""
    c = copy.deepcopy(cache)
    set_gdn(lm, c, states)
    return c


@contextlib.contextmanager
def gdn_swapped(lm: LM, cache, states: dict):
    """Temporarily install other GDN states into `cache` (no copy of its KV); restored on exit."""
    saved = gdn_states(lm, cache)
    set_gdn(lm, cache, states)
    try:
        yield cache
    finally:
        set_gdn(lm, cache, saved)


def cache_len(cache) -> int:
    return cache.get_seq_length()


def checkpoint(lm: LM, cache):
    """What `rewind` needs to undo a forward on `cache`: its length and its (small) GDN states."""
    return cache_len(cache), gdn_states(lm, cache)


def rewind(lm: LM, cache, cp) -> None:
    """Undo forwards run on `cache` since `checkpoint`: crop the KV of the attention layers back to the
    checkpointed length and restore the GDN states. Avoids deep-copying the KV (1.5 GB at 62k tokens, fp32)."""
    n0, states = cp
    for i, layer in enumerate(cache.layers):
        if i not in states and getattr(layer, "keys", None) is not None and layer.keys.numel():
            layer.keys = layer.keys[:, :, :n0]
            layer.values = layer.values[:, :, :n0]
    set_gdn(lm, cache, states)


@contextlib.contextmanager
def scratch(lm: LM, cache):
    """Run forwards on `cache` in place and rewind it afterwards (also on error)."""
    cp = checkpoint(lm, cache)
    try:
        yield cache
    finally:
        rewind(lm, cache, cp)


@torch.no_grad()
def score(lm: LM, cache, reply: list[int], full: bool = False):
    """Teacher-force reply[:-1] on a full-prompt cache (in place, rewound afterwards).
    Returns (log-probs of reply[1:] in nats, shape (R-1,), and, if full, the log-softmax rows (R-1, V)).
    The first reply token is not scored (see `prefill`)."""
    assert len(reply) >= 2, "need at least two reply tokens"
    with scratch(lm, cache) as c:
        n0 = cache_len(c)
        x = lm.t([reply[:-1]])
        out = lm.model(input_ids=x, past_key_values=c, use_cache=True,
                       position_ids=lm.t(range(n0, n0 + x.shape[1]))[None])
    lp = torch.log_softmax(out.logits[0].float(), -1)
    del out
    tok_lp = lp.gather(1, lm.t(reply[1:])[:, None])[:, 0]
    return tok_lp, (lp if full else None)


@torch.no_grad()
def extend(lm: LM, cache, ids: list[int]):
    """Feed more tokens into (a copy of) the cache; returns the new cache."""
    c = copy.deepcopy(cache)
    n0 = cache_len(c)
    lm.model(input_ids=lm.t([ids]), past_key_values=c, use_cache=True, logits_to_keep=1,
             position_ids=lm.t(range(n0, n0 + len(ids)))[None])
    return c


@torch.no_grad()
def attention_mass(lm: LM, cache, reply: list[int], spans: dict[str, tuple[int, int]]) -> dict:
    """E3-iii: softmax mass that the reply's queries put on prompt token spans, per full-attention layer
    and head (Li et al.'s pi(t), for a hybrid). Teacher-forces reply[:-1] on the cache (in place, rewound)
    with eager attention (switched back afterwards). Span sums are taken inside the hook, so only one
    layer's weights exist at a time.

    Returns {name: tensor (n_attn_layers, heads, R-1)} of masses on each span, plus "_all_prompt"."""
    n0 = cache_len(cache)
    sums: dict[int, dict[str, torch.Tensor]] = {}

    def hook(mod, args, out, _i):
        w = out[1][0].float()  # (heads, R-1, n0 + R-1)
        d = {name: w[..., a:b].sum(-1).cpu() for name, (a, b) in spans.items()}
        d["_all_prompt"] = w[..., :n0].sum(-1).cpu()
        sums[_i] = d

    hooks = []
    for m in lm.model.modules():
        # softmax-attention modules of any architecture (Qwen3_5Attention, Qwen3Attention, ...); GDN is excluded
        if type(m).__name__.endswith("Attention") and hasattr(m, "layer_idx") and hasattr(m, "o_proj"):
            hooks.append(m.register_forward_hook(lambda mod, args, out, _i=m.layer_idx: hook(mod, args, out, _i)))
    prev = lm.model.config._attn_implementation
    lm.model.set_attn_implementation("eager")
    try:
        with scratch(lm, cache) as c:
            lm.model(input_ids=lm.t([reply[:-1]]), past_key_values=c, use_cache=True, logits_to_keep=1,
                     position_ids=lm.t(range(n0, n0 + len(reply) - 1))[None])
    finally:
        lm.model.set_attn_implementation(prev)
        for h in hooks:
            h.remove()
    layers = sorted(sums)
    return {name: torch.stack([sums[i][name] for i in layers]) for name in [*spans, "_all_prompt"]}


def kl_rows(lp_p: torch.Tensor, lp_q: torch.Tensor) -> torch.Tensor:
    """Per-position KL(p || q) in bits."""
    return (lp_p.exp() * (lp_p - lp_q)).sum(-1) / LN2


# ---------------------------------------------------------------- gate recorder

class GateRecorder(contextlib.AbstractContextManager):
    """Records (g = log alpha, beta, L2-normalized k) of every GDN call, per layer, while active.

    Works with the reference kernels and with flash-linear-attention, because it wraps the module-level
    functions that the GDN forward calls. Records are appended per forward call, so a prefill followed by
    a decode produces several chunks per layer; `cat(layer)` concatenates them in time.

    Records are moved to CPU as they are made (`offload`), with k stored in `k_dtype` (bf16 by default:
    k is a unit vector, so bf16's ~3 significant digits suffice for the decay/erase accounting). At a
    33k-token context, float32 k on GPU would be ~5 GB.
    """

    def __init__(self, lm: LM, offload: bool = True, k_dtype=torch.bfloat16):
        self.lm = lm
        self.dev = "cpu" if offload else None
        self.k_dtype = k_dtype
        self.rec: dict[int, list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]] = {}
        self._cur = None
        self._hooks = []
        self._saved = {}

    def __enter__(self):
        mods = [m for m in self.lm.model.modules() if isinstance(m, Q.Qwen3_5GatedDeltaNet)]
        for m in mods:
            self._hooks.append(m.register_forward_pre_hook(lambda mod, *_: setattr(self, "_cur", mod.layer_idx)))
        for name in ("torch_chunk_gated_delta_rule", "torch_recurrent_gated_delta_rule"):
            orig = getattr(Q, name)
            self._saved[name] = orig

            def wrapped(query, key, value, g, beta, *a, _orig=orig, **kw):
                dev = self.dev or g.device
                self.rec.setdefault(self._cur, []).append(
                    (g[0].detach().float().to(dev), beta[0].detach().float().to(dev),
                     F.normalize(key[0].float(), dim=-1).detach().to(dev, self.k_dtype)))
                return _orig(query, key, value, *a, g=g, beta=beta, **kw)

            setattr(Q, name, wrapped)
        return self

    def __exit__(self, *exc):
        for h in self._hooks:
            h.remove()
        for name, f in self._saved.items():
            setattr(Q, name, f)
        return False

    def cat(self, layer: int):
        gs, bs, ks = zip(*self.rec[layer])
        return torch.cat(gs), torch.cat(bs), torch.cat(ks)  # (T,H), (T,H), (T,H,d)
