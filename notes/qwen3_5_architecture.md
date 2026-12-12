# Qwen3.5-2B: a code-verified account of the architecture

*Notes for CS 269, "AI agents as dynamical systems". Written 2026-11-24 against transformers 5.20.2 (the project venv) and the local `Qwen/Qwen3.5-2B` snapshot.*

## 0. Sources and conventions

Every claim below was checked against one of these local files:

- **Model code**: `modeling_qwen3_5.py` and `configuration_qwen3_5.py` in `.venv/lib/python3.12/site-packages/transformers/models/qwen3_5/`. Both are generated from `modular_qwen3_5.py`.
- **Cache code**: `transformers/cache_utils.py`. A few loader facts come from `models/auto/modeling_auto.py`, `models/auto/auto_factory.py`, `conversion_mapping.py`, `integrations/hub_kernels.py` and `masking_utils.py` in the same install.
- **Checkpoint**: `~/.cache/huggingface/hub/models--Qwen--Qwen3.5-2B/snapshots/<rev>/`, which holds `config.json`, the safetensors header (names, shapes and dtypes; 632 tensors), `tokenizer.json` and `chat_template.jinja`.
- **Project code**: `hid/model.py`, `hid/measure.py` and `hid/transport.py`.

How things are cited:

- `modeling_qwen3_5.py:N` means line $N$ of that file. Other files are cited the same way.
- A bare `:N` means `modeling_qwen3_5.py:N`.
- Config values are cited by key, e.g. `text_config.hidden_size`.
- **[unverified]** marks anything these files cannot confirm: training details, design rationale, or anything that is only in papers.
- *Derived* marks a statement that follows by algebra from the equations the code implements.
- The full model was never loaded. The only tensor data read were the 36 tiny `A_log` and `dt_bias` vectors (16 numbers each, through `safe_open`), used for the timescale table in §6.3.

**Notation.**

- Vectors are columns.
- For one GDN head the state is $S\in\mathbb R^{d_k\times d_v}$.
- $\sigma(x)=1/(1+e^{-x})$, $\mathrm{SiLU}(x)=x\,\sigma(x)$, $\mathrm{softplus}(x)=\log(1+e^x)$, and $\odot$ is the elementwise product.
- Layer indices $\ell\in\{0,\dots,23\}$ are 0-based, as in the code.
- Token positions $t$ are 1-based in the math.

## 1. Overview

### 1.1 Which class actually runs

`hid/model.py:54` calls `AutoModelForCausalLM.from_pretrained("Qwen/Qwen3.5-2B")`. The checkpoint's top-level `model_type` is `qwen3_5`, with `architectures = ["Qwen3_5ForConditionalGeneration"]` (a vision-language model). The causal-LM auto-map nevertheless sends `qwen3_5` to `Qwen3_5ForCausalLM` (`modeling_auto.py:875`, commented "VLM compatibility").

That class is declared with the *text* sub-config, so `from_pretrained` swaps in `config.text_config` (`auto_factory.py:399-405`). Checkpoint names are then renamed from `model.language_model.*` to `model.*` (`conversion_mapping.py:1121`). Keys matching `^mtp.*` or `^model.visual.*` are discarded (`_keys_to_ignore_on_load_unexpected`, `:1667`).

What we run is therefore a text-only decoder: `Qwen3_5ForCausalLM` = `Qwen3_5TextModel` + `lm_head` (`:1661-1673`, `:1208-1293`).

### 1.2 Hyperparameters of the 2B checkpoint

| Config key (`text_config.*`) | Value | Meaning |
|---|---|---|
| `hidden_size` | 2048 | residual width $d$ |
| `num_hidden_layers` | 24 | decoder layers |
| `layer_types` | 18 `linear_attention`, 6 `full_attention` | explicit list in `config.json` |
| `full_attention_interval` | 4 | used only if `layer_types` is absent: layer $i$ is full attention iff $(i+1)\bmod 4=0$ (`configuration_qwen3_5.py:112-117`); agrees with the explicit list |
| `vocab_size` | 248,320 | rows of the embedding |
| `tie_word_embeddings` | true | LM head = embedding matrix |
| `max_position_embeddings` | 262,144 | nominal context length (see §5.3) |
| `dtype` | bfloat16 | 596 tensors BF16; 36 tensors F32 (`A_log`, `linear_attn.norm.weight`) |
| `rms_norm_eps` | $10^{-6}$ | all RMSNorms, including the gated one |
| `hidden_act` | silu | MLP and GDN short-conv activation |
| `intermediate_size` | 6144 | MLP width $=3d$ |
| `linear_num_key_heads`, `linear_num_value_heads` | 16, 16 | GDN heads $H$ |
| `linear_key_head_dim`, `linear_value_head_dim` | 128, 128 | $d_k$, $d_v$ |
| `linear_conv_kernel_dim` | 4 | short-conv kernel $K$ |
| `num_attention_heads`, `num_key_value_heads` | 8, 2 | GQA, 4 query heads per KV head |
| `head_dim` | 256 | attention head width |
| `rope_parameters` | `rope_type` default, `rope_theta` $10^7$, `partial_rotary_factor` 0.25, `mrope_section` [11, 11, 10], `mrope_interleaved` true | §5.3 |
| `attention_bias` | false | no biases anywhere in the text model |
| `eos_token_id` | 248044 (`<\|endoftext\|>`) | the project also stops at `<\|im_end\|>` = 248046 (`hid/model.py:60`) |

### 1.3 Layer layout

Each row is one block of four layers. Every layer, of either type, also has the same SwiGLU MLP (§3). The cache stores a `LinearAttentionLayer` for each GDN layer and a `DynamicLayer` for each attention layer (`cache_utils.py:1264-1273`; dispatched by `DynamicCache.__init__`, `cache_utils.py:1822-1829`).

| Block $j$ | layer $4j$ | layer $4j+1$ | layer $4j+2$ | layer $4j+3$ |
|---|---|---|---|---|
| 0 | 0: GDN | 1: GDN | 2: GDN | 3: full attention |
| 1 | 4: GDN | 5: GDN | 6: GDN | 7: full attention |
| 2 | 8: GDN | 9: GDN | 10: GDN | 11: full attention |
| 3 | 12: GDN | 13: GDN | 14: GDN | 15: full attention |
| 4 | 16: GDN | 17: GDN | 18: GDN | 19: full attention |
| 5 | 20: GDN | 21: GDN | 22: GDN | 23: full attention |

The first token mixer (layer 0) is recurrent and the last one (layer 23) is softmax attention. There are no sliding-window layers.

### 1.4 Parts that exist in the checkpoint but do not run for text generation

- **Vision tower** `model.visual.*`: 24 ViT blocks of width 1024, a patch embedding, a learned position table of 2304 rows, and a merger that maps into width 2048. That is 331,416,576 parameters, all dropped at load (`:1667`).
- **MTP head** `mtp.*` (`text_config.mtp_num_hidden_layers` = 1). It consists of one full-attention decoder layer with its MLP (same shapes as layer 3), plus `mtp.fc` [2048, 4096], `mtp.pre_fc_norm_embedding`, `mtp.pre_fc_norm_hidden` and `mtp.norm`: 60,828,160 parameters in all.
  - No module in `modeling_qwen3_5.py` builds it, and its keys are discarded (`:911`, `:1667`).
  - The `fc` shape suggests it concatenates a normalized token embedding with a normalized hidden state ($2\times 2048\to 2048$). That pattern matches multi-token prediction for speculative decoding **[unverified]**.
- **Config keys the code never reads.** I grepped the three `qwen3_5` source files for each key:
  - `attn_output_gate`: the attention output gate is unconditional (§5.5).
  - `mamba_ssm_dtype`: the GDN recurrence always runs in fp32 anyway (§4.8).
  - `mtp_num_hidden_layers` and `mtp_use_dedicated_embeddings`.
  - `mrope_interleaved`: it is only listed in `ignore_keys_at_rope_validation` (`configuration_qwen3_5.py:108`); the interleaved layout is hard-coded at `:190-199`.
  - `mlp_only_layers`: the config class deletes it (`modular_qwen3_5.py:130,140`).
- **Unused embedding rows.** The tokenizer has 248,070 tokens including added ones, but the embedding has 248,320 rows. The last 250 rows are never produced by the tokenizer.

## 2. Embedding, norms and residual structure

### 2.1 Embedding

$$
h^{[0]}_t = E_{y_t,:}\in\mathbb R^{2048},\qquad E\in\mathbb R^{248320\times 2048}.
$$

The residual stream entering layer 0 is the embedding row of token $y_t$, with no $\sqrt d$ scaling and no positional term (`:1240`, `:1274`). Positions enter only through RoPE inside the 6 attention layers. The GDN layers have no positional encoding: order enters only through the sequential recurrence and the causal short convolution.

### 2.2 RMSNorm (the "zero-centred" variant)

$$
\mathrm{RMSNorm}_w(x) = \frac{x}{\sqrt{\tfrac1n\sum_{i=1}^n x_i^2+\varepsilon}}\odot(1+w),\qquad \varepsilon=10^{-6}.
$$

Each vector is divided by its root-mean-square and then scaled by $1+w$, not by $w$ (`:833-841`, `(1.0 + self.weight.float())` at `:840`). The weight is initialized to zero (`:831`, `:929-931`), so a fresh norm is a pure normalization. The arithmetic is done in fp32 and cast back at the end (`:837-841`).

This class is used for both per-layer norms, the final norm, and the attention `q_norm`/`k_norm`. The GDN output norm is a *different* class that scales by $w$ (§4.5).

### 2.3 The pre-norm decoder block

Write $h^{[\ell]}_t$ for the residual stream entering layer $\ell$. The block (`:860-900`) computes:

$$
u^{[\ell]}_t=\mathrm{RMSNorm}_{w^{[\ell]}_{\rm in}}\big(h^{[\ell]}_t\big),\qquad
\tilde h^{[\ell]}_t = h^{[\ell]}_t + \mathrm{Mix}^{[\ell]}\big(u^{[\ell]}_{\le t}\big),
$$

$$
h^{[\ell+1]}_t=\tilde h^{[\ell]}_t+\mathrm{MLP}^{[\ell]}\Big(\mathrm{RMSNorm}_{w^{[\ell]}_{\rm post}}\big(\tilde h^{[\ell]}_t\big)\Big).
$$

Each layer normalizes its input, mixes it across time with either a GDN or an attention layer, and adds the result back. It then normalizes again, applies a position-wise MLP, and adds that back too. $\mathrm{Mix}^{[\ell]}$ is the only place where position $t$ reads earlier positions. In incremental decoding it reads them only through the cache state of §6.

### 2.4 Final norm and LM head

$$
z_t = E\,\mathrm{RMSNorm}_{w_f}\big(h^{[24]}_t\big)\in\mathbb R^{248320},\qquad p_\theta(y_{t+1}=v\mid y_{\le t})=\mathrm{softmax}(z_t)_v .
$$

The last residual state is normalized once more (`:1288`). It is then multiplied by the same matrix $E$ that embeds tokens, because `lm_head.weight` is tied to `model.embed_tokens.weight` (`_tied_weights_keys`, `:1662`; `text_config.tie_word_embeddings` = true). The checkpoint contains no `lm_head` tensor. `logits_to_keep` only chooses which positions get logits (`:1721-1722`). The project samples with temperature $\tau$ and `top_k=0, top_p=1` (`hid/model.py:101-104`).

## 3. MLP (SwiGLU)

$$
\mathrm{MLP}(x)=W_{\rm down}\Big(\mathrm{SiLU}(W_{\rm gate}x)\odot W_{\rm up}x\Big),\qquad W_{\rm gate},W_{\rm up}\in\mathbb R^{6144\times 2048},\ W_{\rm down}\in\mathbb R^{2048\times 6144}.
$$

Two parallel projections widen the vector to 6144 dimensions. One is passed through SiLU and used as a multiplicative gate on the other. The product is projected back to 2048 (`:810-823`). There is no bias, and the MLP is identical in GDN and attention layers. It is dense: no mixture-of-experts, unlike the Qwen3-Next code in the same install, which has `num_experts` (default 512, `configuration_qwen3_next.py:117`).

## 4. The Gated DeltaNet (GDN) layer

This section follows `Qwen3_5GatedDeltaNet` (`:486-649`) and the two kernels it calls (`:286-483`). For the 2B model, $H=16$ heads, $d_k=d_v=128$, key width $Hd_k=2048$, value width $Hd_v=2048$, and conv width $2Hd_k+Hd_v=6144$ (`:494-507`).

### 4.1 Parameters and shapes (per GDN layer)

| Parameter | Shape (PyTorch `out x in`) | Ckpt dtype | Role |
|---|---|---|---|
| `in_proj_qkv.weight` | [6144, 2048] | BF16 | $W_{qkv}$: pre-conv queries, keys, values (`:530`) |
| `conv1d.weight` | [6144, 1, 4] | BF16 | depthwise causal conv, no bias (`:508-515`) |
| `in_proj_z.weight` | [2048, 2048] | BF16 | $W_z$: output-gate pre-activation (`:531`) |
| `in_proj_b.weight` | [16, 2048] | BF16 | $W_b$: write-strength logits (`:532`) |
| `in_proj_a.weight` | [16, 2048] | BF16 | $W_a$: decay-rate input (`:533`) |
| `A_log` | [16] | F32 | per-head log decay scale (`:522-523`) |
| `dt_bias` | [16] | BF16 | per-head bias inside the softplus (`:519`) |
| `norm.weight` | [128] | F32 | gated RMSNorm scale, shared by all 16 heads (`:525`) |
| `out_proj.weight` | [2048, 2048] | BF16 | $W_{\rm out}$ (`:526`) |

None of the linear layers has a bias.

### 4.2 Step by step

Let $u_t\in\mathbb R^{2048}$ be the normalized layer input $u^{[\ell]}_t$ from §2.3.

**Step 1: projections** (`:551-558`).

$$
m_t=W_{qkv}u_t\in\mathbb R^{6144},\quad z_t=W_z u_t\in\mathbb R^{2048},\quad b_t=W_b u_t\in\mathbb R^{16},\quad a_t=W_a u_t\in\mathbb R^{16}.
$$

Four linear maps of the current input produce: the raw material for queries, keys and values; a gate for the output; one write-strength logit per head; and one decay input per head.

**Step 2: causal depthwise short convolution, then SiLU** (`:255-275` for prefill, `:235-252` for decode; activation `self.activation = config.hidden_act`, `:503`).

$$
\bar m_t=\mathrm{SiLU}\Big(\sum_{i=0}^{3} w_i\odot m_{t-3+i}\Big),\qquad w_i=\texttt{conv1d.weight}[:,0,i]\in\mathbb R^{6144},\quad m_s:=0\ \text{for}\ s\le 0.
$$

Each of the 6144 channels is filtered separately with its own 4-tap causal kernel; $w_3$ multiplies the current token. The result goes through SiLU. Only $q,k,v$ pass through this conv. The gates $b_t,a_t$ and the output gate $z_t$ depend on $u_t$ alone.

**Step 3: split into heads** (`:589-601`).

$$
\bar m_t=(\hat q_t,\hat k_t,\hat v_t),\quad \hat q_t,\hat k_t,\hat v_t\in\mathbb R^{2048},\qquad \hat q_{t,h}=\hat q_t[128h:128h+128],\ h=0,\dots,15 .
$$

The conv output is cut into contiguous query, key and value blocks, and each block into 16 contiguous heads of 128. The code repeats key heads to match value heads when $H_v>H_k$ (`repeat_interleave`, `:606-608`). For the 2B checkpoint $H_v/H_k=16/16=1$, so that branch never runs. The class default is 16 key and 32 value heads (`configuration_qwen3_5.py:101-102`), so this is a real difference between the 2B checkpoint and the default.

**Step 4: L2-normalize $q$ and $k$, then scale $q$** (`l2norm` at `:280-283`, applied inside the kernels because `use_qk_l2norm_in_kernel=True` at `:620,633`; scaling at `:333-334` and `:454`).

$$
k_{t,h}=\frac{\hat k_{t,h}}{\sqrt{\lVert\hat k_{t,h}\rVert^2+10^{-6}}},\qquad
q_{t,h}=\frac{1}{\sqrt{128}}\,\frac{\hat q_{t,h}}{\sqrt{\lVert\hat q_{t,h}\rVert^2+10^{-6}}},\qquad v_{t,h}=\hat v_{t,h}.
$$

Keys become (almost exactly) unit vectors and queries become vectors of length $1/\sqrt{128}\approx 0.088$. Values are not normalized. The $\varepsilon$ means $\lVert k\rVert^2=s/(s+10^{-6})$ with $s=\lVert\hat k\rVert^2$, which is 1 up to $O(10^{-6}/s)$. Because SiLU comes first, every coordinate of $\hat q,\hat k$ is at least $\min_x \mathrm{SiLU}(x)\approx-0.278$.

**Step 5: gates** (`:603`, `:605`; computed in fp32).

$$
\beta_{t,h}=\sigma(b_{t,h})\in(0,1),\qquad g_{t,h}=-e^{A_{\log,h}}\;\mathrm{softplus}\big(a_{t,h}+\delta_h\big)<0,\qquad \alpha_{t,h}=e^{g_{t,h}}\in(0,1),
$$

where $\delta=$ `dt_bias`. $\beta$ is a per-head, per-token write strength. $g$ is a per-head, per-token log-decay. It has the Mamba-2-style form $-A\,\Delta$ with $A=e^{A_{\log}}>0$ and step size $\Delta=\mathrm{softplus}(a+\delta)>0$. So $\alpha$ is strictly between 0 and 1. Both gates are scalars per head and are shared across the $128\times128$ entries of that head's state.

**Step 6: the recurrence** (decode kernel `:466-477`; the chunked kernel computes the same thing, §4.6).

$$
\boxed{\,S_{t,h}=\alpha_{t,h}\big(I-\beta_{t,h}\,k_{t,h}k_{t,h}^{\top}\big)S_{t-1,h}+\beta_{t,h}\,k_{t,h}v_{t,h}^{\top},\qquad o_{t,h}=S_{t,h}^{\top}q_{t,h}\,}
$$

Each head keeps a $128\times128$ matrix. Rows are indexed by the **key** dimension and columns by the **value** dimension, matching the code's state shape `(B, H, d_k, d_v)` (`:309`, `:319`, `:459`). At each token the matrix is shrunk by $\alpha$, its response along the current key is partly erased, and the new key-value association is written. Reading is $S^\top q$, i.e. "which value does this query retrieve" (`:477` sums over the key axis, `dim=-2`). The current token's own write is visible to its own query, because the readout uses $S_t$, not $S_{t-1}$.

The code orders these operations as decay first, then a delta-rule write (`:469-475`):

$$
S'=\alpha_t S_{t-1},\qquad r_t=S'^{\top}k_t\ (\texttt{kv\_mem}),\qquad \Delta_t=\beta_t\,(v_t-r_t)\ (\texttt{delta}),\qquad S_t=S'+k_t\Delta_t^{\top}.
$$

In words: decay the memory, look up what it currently returns for key $k_t$, form the prediction error $v_t-r_t$, and add a $\beta_t$-weighted correction along $k_t$. Substituting $r_t=\alpha_t S_{t-1}^\top k_t$ gives the boxed formula exactly. Initial state: $S_0=0$ when there is no cache (`:392-393`, `:458-460`).

**Step 7: gated RMSNorm, then the output projection** (`:643-648`, `Qwen3_5RMSNormGated` at `:203-220`).

$$
\tilde o_{t,h}= w_n\odot\frac{o_{t,h}}{\sqrt{\tfrac1{128}\lVert o_{t,h}\rVert^2+10^{-6}}}\odot\mathrm{SiLU}(z_{t,h}),\qquad
\mathrm{GDN}(u)_t=W_{\rm out}\,[\tilde o_{t,0};\dots;\tilde o_{t,15}]\in\mathbb R^{2048}.
$$

Each head's readout is RMS-normalized over its 128 coordinates and scaled by a learned vector $w_n$. That vector is shared by all heads. Unlike §2.2, it multiplies by $w_n$ itself, initialized to ones (`:207`, `:217`), and is stored in F32. The result is then multiplied elementwise by $\mathrm{SiLU}$ of the matching 128-slice of $z_t$. In the code, normalization happens in fp32, the result is cast to the input dtype before multiplying by $w_n$, and the gate is applied in fp32 (`:212-220`).

Note that $\lVert o_{t,h}\rVert$ is discarded by the normalization: only the *direction* of the readout (and $z$) reaches the residual stream. So the overall scale of $S$, and of $q$ via the $1/\sqrt{128}$, does not affect the output except through $\varepsilon$. *Derived.*

### 4.3 Interpretations

**Delta rule = one online gradient step.** Define the per-token regression loss $\mathcal L_t(S)=\tfrac12\lVert S^\top k_t-v_t\rVert^2$, whose gradient is $\nabla_S\mathcal L_t=k_t\,(S^\top k_t-v_t)^\top$. Then

$$
S_t = S' - \beta_t\,\nabla_S\mathcal L_t(S'),\qquad S'=\alpha_t S_{t-1}.
$$

The update is "weight decay by $\alpha_t$, then one SGD step with learning rate $\beta_t$" on the associative-memory objective "key $k_t$ should retrieve value $v_t$". *Derived* from Step 6. After the step,

$$
S_t^\top k_t=(1-\beta_t\lVert k_t\rVert^2)\,r_t+\beta_t\lVert k_t\rVert^2\,v_t\approx(1-\beta_t)\,r_t+\beta_t v_t .
$$

So the stored answer for $k_t$ moves a fraction $\beta_t$ of the way from the old answer to the new value.

**$\alpha$ is forgetting.** Over $n$ steps with a constant $\alpha$, everything shrinks by $\alpha^n$. The half-life in tokens is

$$
n_{1/2}=\frac{\ln 2}{-g}.
$$

This is what `hid/transport.py:61-63` computes, as a per-head median over tokens. Because $g$ depends on $a_t$, forgetting is input-dependent: a token can choose to retain or flush memory.

**$\beta$ is write strength.** $\beta\to0$ leaves the memory untouched apart from decay. $\beta\to1$ overwrites the key-$k_t$ slot completely.

**Spectral picture** (*derived*). The transition $A_t:=\alpha_t(I-\beta_tk_tk_t^\top)$ acts on the key axis. It is symmetric with:

- eigenvalue $\alpha_t(1-\beta_t\lVert k_t\rVert^2)$ along $k_t$;
- eigenvalue $\alpha_t$ on the 127-dimensional complement $k_t^\perp$.

Since $\beta\in(0,1)$ and $\lVert k\rVert\le1$, all eigenvalues lie in $(0,1)$. So $A_t$ is a positive-definite contraction with $\lVert A_t\rVert_2=\alpha_t$, and it is **invertible**. In exact arithmetic, a fixed input sequence therefore maps the initial state to the final state by an affine bijection. Memory fades but is never exactly annihilated in finite time.

With $\beta=\sigma(\cdot)<1$ there are no negative eigenvalues. Variants that allow $\beta\in(0,2)$ for that purpose exist in the literature **[unverified]**; they are not in this code.

**Capacity** (*derived*). $S_{t,h}$ has rank at most 128. As a linear associative memory it can hold at most 128 key-value pairs without interference, which happens exactly when the keys are orthonormal.

**Convention warning.** Papers commonly write the Gated DeltaNet state as $d_v\times d_k$, with readout $Sq$ and update $S_{t-1}\alpha(I-\beta kk^\top)+\beta vk^\top$ **[unverified]**. The code stores the transpose: $d_k\times d_v$, readout $S^\top q$. All formulas in this note use the code's layout.

### 4.4 Why not plain linear attention

Unrolling the recurrence gives

$$
S_t=\Phi(t,0)S_0+\sum_{j=1}^{t}\Phi(t,j)\,\beta_jk_jv_j^\top,\qquad \Phi(t,j)=A_tA_{t-1}\cdots A_{j+1}.
$$

The state is a sum of past writes, each transported forward by a product of rank-one-corrected, scaled identities. Without the erase term (replace $I-\beta kk^\top$ by $I$), $\Phi(t,j)$ would be the scalar $\prod_{s=j+1}^t\alpha_s$, and the output a decayed kernel sum $\sum_j(\prod\alpha)\beta_j(q^\top k_j)v_j$, i.e. linear attention with a scalar forget gate. Here $\Phi$ is a genuine matrix product, which is why the parallel form needs a triangular solve (§4.6). *Derived.*

### 4.5 The output gate in one line

$$
\mathrm{GDN}(u)_t=W_{\rm out}\big[\;\mathrm{RMSNorm}^{\times w_n}_{128}(S_{t,h}^\top q_{t,h})\odot\mathrm{SiLU}(W_z u_t)_h\;\big]_{h=0}^{15}.
$$

This restates Step 7. The output is the normalized memory readout, modulated by a token-dependent SiLU gate, concatenated over heads and projected. The gate $z_t$ is a function of the current input alone, so it does not carry memory. *Derived.*

### 4.6 The chunked parallel form (`torch_chunk_gated_delta_rule`, `:286-420`)

**Purpose.** In prefill, the sequential loop runs over $\lceil T/C\rceil$ chunks of $C=64$ tokens (`chunk_size=64`, `:293`) instead of over $T$ tokens. Inside a chunk, everything is matrix products.

**Setup.**

- Fix a head and a chunk, with in-chunk positions $r,j\in\{1,\dots,C\}$ and state $S_0$ at the chunk start.
- Let $K,Q,V\in\mathbb R^{C\times d}$ have rows $k_r^\top,q_r^\top,v_r^\top$, and let $D_\beta=\mathrm{diag}(\beta_r)$.
- Cumulative log-decay (`cum_decay`, `:360`):

$$
\gamma_r=\sum_{s=1}^{r}g_s,\qquad \Gamma_r=e^{\gamma_r},\qquad D_\Gamma=\mathrm{diag}(\Gamma_r).
$$

$\Gamma_r$ is the total decay from the start of the chunk up to and including position $r$.

**Pseudo-values.** Write the update as $S_r=\alpha_rS_{r-1}+k_ru_r^\top$ with $u_r=\beta_r(v_r-\alpha_rS_{r-1}^\top k_r)$. This $u_r$ is exactly the code's per-token `delta`, called `v_new` in the chunked code. Unrolling within the chunk gives

$$
S_r=\Gamma_rS_0+\sum_{j=1}^{r}\frac{\Gamma_r}{\Gamma_j}\,k_ju_j^\top. \tag{$\star$}
$$

The state at position $r$ is the decayed chunk-start state plus every in-chunk write, each decayed from its own position to $r$.

**The triangular system.** Substituting $(\star)$ at $r-1$ into the definition of $u_r$ gives a linear system for all the $u$'s at once:

$$
(I+L)\,U=D_\beta V-D_\beta D_\Gamma K S_0,\qquad L_{rj}=\begin{cases}\beta_r\frac{\Gamma_r}{\Gamma_j}\,k_r^\top k_j & j<r\\ 0 & j\ge r\end{cases}.
$$

Each pseudo-value equals its raw $\beta$-weighted value, minus what the chunk-start state already predicts, minus what earlier writes in the same chunk already predict. $I+L$ is unit lower triangular, so it is invertible and the solution is unique.

The code maps onto this as follows:

| Quantity | Code |
|---|---|
| $M_{rj}=\Gamma_r/\Gamma_j$ for $j\le r$, else 0 | `pairwise_decay`, `:365-367` (strictly upper entries masked to $-\infty$ before `exp`) |
| $(D_\beta KK^\top)\odot M$ | `ut_system`, `:370` |
| $D_\beta D_\Gamma K$ | `decayed_k_beta`, `:372` |
| $(I+L)^{-1}D_\beta V$ | `new_values`, `:381` |
| $(I+L)^{-1}D_\beta D_\Gamma K$ | `k_cumdecay`, `:382` |
| $U$ = `new_values` − `k_cumdecay` $\cdot S_0$ | `:407` |

Both solves use `solve_triangular(..., upper=False, unitriangular=True)`. With `unitriangular=True` the diagonal $\beta_r\lVert k_r\rVert^2$ of `ut_system` is ignored and treated as 1, so the matrix actually inverted is exactly $I+L$. The `torch.export` branch makes this explicit: it sets `ut_system = -tril(ut_system, -1)` $=-L$, builds $(I+L)^{-1}$ by row-wise forward substitution, and adds $I$ (`:384-390`). The code comments call this the "UT transform" (`:374-377`). Its relation to the WY representation in the DeltaNet chunkwise literature is **[unverified]** here.

**Outputs.** From $(\star)$, $o_r=S_r^\top q_r$, so

$$
O=D_\Gamma QS_0+\big[(QK^\top)\odot M\big]\,U .
$$

Each output is the read of the decayed chunk-start state plus a causal, decay-weighted attention over the chunk's pseudo-values, including position $r$ itself. In code:

- $D_\Gamma Q$ is `query * cum_decay.exp()` (`:399`); the "inter-chunk" read is `query @ last_recurrent_state` (`:408`).
- $(QK^\top)\odot M$ is `intra_chunk_attn` (`:371`, computed before the rescaling at `:399`). The sum is formed at `:409`.

**Inter-chunk state update.**

$$
S_C=\Gamma_CS_0+\sum_{j=1}^{C}\frac{\Gamma_C}{\Gamma_j}\,k_ju_j^\top=\Gamma_CS_0+\big(\mathrm{diag}(\Gamma_C/\Gamma_j)\,K\big)^\top U .
$$

The state handed to the next chunk is the chunk-start state decayed across the whole chunk, plus every pseudo-value write decayed to the chunk end. In code: `key * exp(cum_decay[-1] - cum_decay)` (`:400`), `chunk_decay` $=\Gamma_C$ (`:401`), and `last_recurrent_state * chunk_decay + key^T @ v_new` (`:411`).

**Why it equals the recurrence.**

- $(\star)$ is exact unrolling.
- The $u$'s are the unique solution of the triangular system.
- The output and end-of-chunk state are $(\star)$ evaluated at $r$ and at $C$.
- Sequence padding to a multiple of 64 uses $q=k=v=0$, $\beta=0$ and $g=0$ (`:337-339`). That makes padded positions identity steps: $\alpha=1$, no write, $u=0$. So they change neither real outputs nor the final state, and they are sliced off at `:417`.

Hence chunked and recurrent kernels agree up to floating-point rounding. Both kernels cast to fp32 internally (`:324-327`, `:444-447`). On random inputs ($T=150$, 3 chunks, 3 heads) the two kernels agreed to $2.5\times10^{-7}$, and both matched a direct implementation of the boxed formula (Appendix A).

### 4.7 Which code path runs, and kernel replacement

| Situation | Conv | Delta rule |
|---|---|---|
| Prefill, empty cache (`hid/model.py:prefill`) | `update_conv_state` stores the last 4 inputs, then `causal_conv1d_fn` (`:571-586`) | `torch_chunk_gated_delta_rule`, $S_0=0$ (`:625-636`) |
| Several tokens on an existing cache (`score`, `extend`, `attention_mass`) | the cached 4 columns are concatenated in front, then `causal_conv1d_fn` (`cache_utils.py:1107`; `:576-586`) | chunked kernel with `initial_state` = cached $S$ (`:610`, `:625`) |
| One token on an existing cache (each `generate` step) | `causal_conv1d_update`, in place (`:560-569`) | `torch_recurrent_gated_delta_rule` (`:611-623`) |

The four functions are wrapped by `use_kernel_func_from_hub_with_fallback` (`:235`, `:255`, `:286`, `:423`). The priority order (`hub_kernels.py:990-1020`) is:

1. a Hugging Face Hub kernel, if requested;
2. the original package: `fla.ops.gated_delta_rule.chunk_gated_delta_rule` / `fused_recurrent_gated_delta_rule` (`hub_kernels.py:70-71`), or `causal_conv1d`;
3. the PyTorch reference.

In the project venv, neither `flash-linear-attention` (`fla`) nor `causal_conv1d` nor `kernels` is installed (no such packages in `site-packages`). Every call therefore uses the PyTorch reference, and transformers logs the fallback warning (`hub_kernels.py:1042-1048`). The class-level `use_kernel_forward_from_hub(...)` and `use_kernelized_func(...)` decorators are no-ops without `kernels` (`hub_kernels.py:749-759`). Whether `fla` is installed on Colab runs is **[unverified]**.

`GateRecorder` (`hid/model.py:240-281`) wraps the module-level names `torch_chunk_gated_delta_rule` and `torch_recurrent_gated_delta_rule` (`hid/model.py:259-269`). Those names are bound to whichever implementation the decorator chose, and the GDN forward looks them up at call time. So the recorder sees $(g,\beta,k)$ on either path. Two details:

- It records `key` **after** the head repeat (`:606-608`, irrelevant for 2B) and **before** L2 normalization, then normalizes it itself with `F.normalize` (`hid/model.py:266`).
- Its keys are therefore exactly unit-norm, whereas the model's keys have $\lVert k\rVert^2=s/(s+10^{-6})$ (§4.2 Step 4).

### 4.8 State size

The two per-layer GDN states, in shapes as cached:

- `recurrent_states[0]`: shape $(B,16,128,128)$, i.e. $H d_k d_v=262{,}144$ numbers per layer. It is always **fp32**. The kernels upcast to fp32 and return the state without casting back (`:325`, `:414`, `:445`, `:480`), and the cache allocates `zeros_like` of what it receives (`cache_utils.py:1074`, `cache_utils.py:1133`). The config key `mamba_ssm_dtype: float32` is not read; the code reaches fp32 on its own.
- `conv_states[0]`: shape $(B,6144,4)$, in the model dtype (`cache_utils.py:1059-1066`, `cache_utils.py:1110-1112`). It holds the last 4 **pre-conv, pre-activation** projections $m_{t-3},\dots,m_t$ (they are stored before the conv, at `:572`).
  - Only the newest 3 columns affect the future. The decode update concatenates 4 stored + 1 new column, convolves without padding, and keeps the last output, which uses columns 2 to 5 (`:246-249`). The multi-token path does the same through left context (`:576-586`).
  - So the oldest stored column is dead: changing it changes no output (Appendix A).
  - The live conv state is $(K-1)\times 6144=18{,}432$ numbers per layer.

Totals for the 18 GDN layers, per sequence, in fp32:

| Piece | Numbers | Bytes (fp32) |
|---|---|---|
| recurrent $S$ | $18\times262{,}144=4{,}718{,}592$ | 18,874,368 B = **18.87 MB** (18.0 MiB) |
| conv, as stored ($\times4$ columns) | $18\times24{,}576=442{,}368$ | 1,769,472 B = 1.77 MB |
| conv, live ($\times3$ columns) | $18\times18{,}432=331{,}776$ | 1,327,104 B = 1.33 MB |
| **total stored** | 5,160,960 | **20.64 MB** (19.69 MiB) |

For scale, the KV cache costs $6\times2\times2\times256=6{,}144$ numbers per token, i.e. 24,576 B per token in fp32 (§5.6). The entire recurrent GDN memory therefore costs the same as the KV cache of exactly $18{,}874{,}368/24{,}576=768$ tokens, or 840 tokens including the stored conv state. *Derived.*

## 5. The full-attention ("gated attention") layer

This section follows `Qwen3_5Attention`, `:735-807`, used at layers 3, 7, 11, 15, 19 and 23.

### 5.1 Heads and shapes

| Parameter | Shape | Role |
|---|---|---|
| `q_proj.weight` | [4096, 2048] | $8$ heads $\times$ (256 query + 256 gate) (`:747-749`) |
| `k_proj.weight`, `v_proj.weight` | [512, 2048] each | $2$ KV heads $\times$ 256 (`:750-755`) |
| `o_proj.weight` | [2048, 2048] | output (`:756-758`) |
| `q_norm.weight`, `k_norm.weight` | [256] each | per-head RMSNorm, $(1+w)$ form (`:759-760`) |

This is grouped-query attention with `num_key_value_groups` $=8/2=4$ (`:743`). Query head $h$ uses KV head $\kappa(h)=\lfloor h/4\rfloor$, because `repeat_kv` expands each KV head 4 times consecutively (`:698-707`). The softmax scale is $1/\sqrt{256}=1/16$ (`:744`).

### 5.2 Query/key normalization

$$
\hat q_{t,h}=\mathrm{RMSNorm}_{w_q}\big(q_{t,h}\big),\qquad \hat k_{t,g}=\mathrm{RMSNorm}_{w_k}\big(k_{t,g}\big)\qquad(\text{over the 256 coordinates of each head}).
$$

Each query and key head vector is RMS-normalized and rescaled by $(1+w)$ *before* RoPE (`:778-779`). One weight vector is shared by all heads. This bounds the attention logits' scale by the learned $(1+w)$.

### 5.3 RoPE: partial, with a degenerate multimodal layout

- **Rotary dimension.** $d_r=\mathrm{int}(256\times0.25)=64$ (`:167-169`).
- **Frequencies.** $\omega_j=\theta^{-2j/64}$ for $j=0,\dots,31$, with $\theta=10^7$ (`:173`).
- **Layout.** cos and sin are built as $[\cos(p\omega);\cos(p\omega)]\in\mathbb R^{64}$ (`:186-199`).
- **Rotation.** `apply_rotary_pos_emb` rotates only the first 64 coordinates and passes the other 192 through unchanged (`:684-694`).

Splitting a head vector as $x=(x_a,x_b,x_c)$ with $x_a,x_b\in\mathbb R^{32}$ and $x_c\in\mathbb R^{192}$:

$$
R_p\,x=\big(x_a\odot\cos p\omega-x_b\odot\sin p\omega,\;\; x_b\odot\cos p\omega+x_a\odot\sin p\omega,\;\; x_c\big).
$$

Coordinates $i$ and $i+32$ of the first 64 are rotated together at angle $p\,\omega_i$ ("rotate-half" pairing, `:652-656`). The remaining 75% of each head carries no position at all. Consequently:

$$
(R_t\hat q)^\top(R_s\hat k)=f\big(t-s;\hat q_{a,b},\hat k_{a,b}\big)+\hat q_c^\top\hat k_c .
$$

The attention logit is a relative-position-dependent term from 64 dimensions plus a purely content-based term from 192 dimensions. *Derived.*

**Multimodal RoPE (mRoPE) reduces to ordinary RoPE for text.**

- Position ids have 4 rows: row 0 holds text positions (used for the mask), and rows 1-3 hold the T/H/W positions (`:1245-1257`).
- For text, all rows equal `arange(past, past+T)` (`:1247-1249`). The project passes 2-D position ids, which are broadcast the same way (`:1250-1251`).
- `recomposition_frequencies` (`:190-199`) assigns frequency slots $\equiv1\pmod 3$ (11 of them) to H and $\equiv2\pmod 3$ (10) to W, keeping T elsewhere. That matches `mrope_section` = [11, 11, 10], which sums to 32.
- Since the three position rows are equal for text, the reassignment changes nothing. The result is standard 1-D RoPE on 64 dimensions.

With the default rope type, `attention_scaling` = 1 (`:171`). No length extrapolation is applied. Whether the model was trained to the nominal `max_position_embeddings` = 262,144 is **[unverified]**.

### 5.4 Causal softmax attention

$$
a_{t,h}=\sum_{s\le t}\frac{\exp\!\big(\tfrac1{16}(R_t\hat q_{t,h})^\top(R_s\hat k_{s,\kappa(h)})\big)}{\sum_{s'\le t}\exp\!\big(\tfrac1{16}(R_t\hat q_{t,h})^\top(R_{s'}\hat k_{s',\kappa(h)})\big)}\;v_{s,\kappa(h)}\in\mathbb R^{256}.
$$

Each query head forms a softmax-weighted average of the values of its KV head over all past and current positions. The mask is causal (`create_causal_mask`, `:1270`). The eager path computes the softmax in fp32 (`:727`). The project uses SDPA by default (`hid/model.py:46`) and switches to eager only to read attention weights (`hid/model.py:216`).

### 5.5 The output gate

$$
\mathrm{Attn}(u)_t=W_o\Big([a_{t,0};\dots;a_{t,7}]\odot\sigma\big(G_t\big)\Big),\qquad [\,\tilde q_{t,h}\,;\,G_{t,h}\,]=(W_q u_t)[512h:512h+512],
$$

where $\tilde q_{t,h}$ is the pre-norm query and $G_{t,h}\in\mathbb R^{256}$ the gate for head $h$. `q_proj` outputs twice the query width, reshaped to $(\ldots,8,512)$ and split in half along the last axis (`:773-776`). So the weight rows are interleaved per head: rows $512h..512h{+}255$ are the query of head $h$ and rows $512h{+}256..512h{+}511$ are its gate.

The concatenated attention output is multiplied elementwise by $\sigma(G_t)\in(0,1)^{2048}$ before $W_o$ (`:803-806`). The gate is therefore **per channel** (256 numbers per head), not one scalar per head. It is computed from the current token's normalized input only. It lets each token scale down, or switch off, what it reads from memory. The flag `attn_output_gate: true` in `config.json` is never consulted; the doubled `q_proj` is unconditional (`:747-749`). In parameters, the gates cost $6\times 4{,}194{,}304=25{,}165{,}824$.

### 5.6 KV cache

`past_key_values.update(key_states, value_states, layer_idx)` (`:785-786`) appends to a `DynamicLayer` by concatenation along the sequence axis (`cache_utils.py:135-136`). What is stored:

- **Keys**: shape $(B,2,t,256)$, *after* `k_norm` and *after* RoPE (RoPE is applied at `:783`, before the cache update).
- **Values**: shape $(B,2,t,256)$.

The query gate and queries are not cached. The cache length used for default positions and masks comes from the first attention layer, layer 3 (`cache_utils.py:1532-1554`; `:1247`). Because stored keys are already rotated, a new query must be rotated by its own absolute position.

## 6. Inference as a dynamical system

### 6.1 State

Let $\mathcal G=\{0,1,2,4,5,6,\dots,22\}$ (18 GDN layers) and $\mathcal A=\{3,7,11,15,19,23\}$ (6 attention layers). After processing token $t$, everything the model carries forward is

$$
x_t=\Big(\big\{S^{(\ell)}_t,\;c^{(\ell)}_t\big\}_{\ell\in\mathcal G},\;\big\{K^{(\ell)}_{\le t},\;V^{(\ell)}_{\le t}\big\}_{\ell\in\mathcal A},\;t\Big),
$$

where:

- $S^{(\ell)}_t\in\mathbb R^{16\times128\times128}$;
- $c^{(\ell)}_t=(m^{(\ell)}_{t-2},m^{(\ell)}_{t-1},m^{(\ell)}_t)\in\mathbb R^{6144\times3}$ is the live conv window of pre-conv projections;
- $K^{(\ell)}_{\le t},V^{(\ell)}_{\le t}\in\mathbb R^{2\times t\times256}$.

This is exactly the content of `DynamicCache` (§4.8, §5.6), plus the position counter $t$. The counter is needed because RoPE rotates the new query by its absolute position against already-rotated cached keys. No other quantity survives between tokens: the residual stream $h^{[\ell]}_t$ is recomputed for each new token.

### 6.2 Transition and closed loop

$$
\big(x_t,\;z_t\big)=\Phi_\theta\big(x_{t-1},\;y_t\big),\qquad y_{t+1}\sim\mathrm{softmax}(z_t/\tau).
$$

One forward pass reads the previous state and the current token, writes the new state, and emits logits. Sampling the next token from those logits and feeding it back closes the loop.

The logits depend on $(x_{t-1},y_t)$, not on $x_t$ alone, because the readouts need the current queries. In automata terms this is a Mealy machine. Teacher forcing (`hid/model.py:score`) runs the same map open-loop on a given reply.

Per GDN layer, the update inside $\Phi_\theta$ is a **linear time-varying system in $S$**, whose coefficients are produced by the input:

$$
S^{(\ell)}_t=A^{(\ell)}_t\,S^{(\ell)}_{t-1}+B^{(\ell)}_t,\qquad A_t=\alpha_t(I-\beta_tk_tk_t^\top),\quad B_t=\beta_tk_tv_t^\top,
$$

with $(\alpha_t,\beta_t,k_t,v_t)$ functions of $u^{[\ell]}_{t-3..t}$. Each attention layer instead appends $(R_t\hat k_t,v_t)$ to an ever-growing list.

**Dimension count.**

- The fixed part has $18\times(262{,}144+18{,}432)=5{,}050{,}368$ numbers.
- The growing part adds $6{,}144$ numbers per token.

So over unbounded horizons the hybrid is not a finite-dimensional system. *Derived.*

### 6.3 Fading memory (GDN) versus eidetic memory (KV)

**GDN: fixed size, fading, and input-selective.** From §4.4, a write made at time $j$ reaches time $t$ multiplied by $\Phi(t,j)=A_t\cdots A_{j+1}$, so that

$$
\Big(\prod_{s=j+1}^{t}\alpha_s(1-\beta_s)\Big)\lVert D\rVert_F\;\le\;\lVert\Phi(t,j)D\rVert_F\;\le\;\Big(\prod_{s=j+1}^{t}\alpha_s\Big)\lVert D\rVert_F .
$$

The influence of an old token decays at least as fast as the product of the $\alpha$'s. It decays faster, by up to a factor $(1-\beta_s)$ per step, when later keys align with what it wrote. It never becomes exactly zero (§4.3). *Derived*: the bounds are $\sigma_{\min}(A_s)\ge\alpha_s(1-\beta_s)$ and $\sigma_{\max}(A_s)=\alpha_s$. The memory's size is fixed regardless of $t$.

**KV: growing and verbatim.** Every past $(R_s\hat k_s,v_s)$ is stored exactly. Whether it is *used* is decided at read time by the softmax, which can put weight close to 1 on a token of any age. There is no forced decay. Position enters only through the 64 rotary dimensions, and the 192 position-free dimensions allow purely content-addressed recall.

**Reference timescales.** This is the only part of the note that reads tensor values: `A_log` and `dt_bias`, 16 numbers each per layer. At zero decay input ($a_t=0$), the half-life is $n_{1/2}=\ln2/(e^{A_{\log}}\mathrm{softplus}(\delta))$:

| GDN layer | 0 | 1 | 2 | 4 | 5 | 6 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|
| median $n_{1/2}$ (tokens) | 369 | 1.2 | 7.8 | 84 | 241 | 6.2 | 12.6 | 46 | 20 |
| max $n_{1/2}$ (tokens) | $5.7\times10^7$ | 6886 | 604 | 2874 | 965 | 776 | 1804 | 1403 | 567 |

| GDN layer | 12 | 13 | 14 | 16 | 17 | 18 | 20 | 21 | 22 |
|---|---|---|---|---|---|---|---|---|---|
| median $n_{1/2}$ (tokens) | 552 | 16 | 16 | 6.6 | 13 | 30 | 16 | 3.8 | 7.9 |
| max $n_{1/2}$ (tokens) | 1638 | 607 | 1180 | 979 | 1024 | 948 | 617 | 452 | 1082 |

"Median" is the lower median of the 16 heads, as `torch.median` returns. The per-head minimum is below 2 tokens in every layer. These numbers describe the gate *at a particular input*, not the actual gates: the realized $\alpha_t$ depend on $a_t=W_au_t$. `GateRecorder` together with `transport.halflife` measures the actual ones. What the table does show is that the 16 heads of a layer span timescales from about one token to hundreds or thousands. Layer 0 has a head that essentially does not decay at $a=0$.

### 6.4 Contrast with a pure sliding-window transformer

A sliding-window attention layer with window $W$ stores only $\{(k_s,v_s)\}_{s=t-W+1}^{t}$. Its state is fixed-size, like GDN's, but it behaves as a **shift register**, i.e. a finite-impulse-response memory:

- a token younger than $W$ is available verbatim;
- a token older than $W$ has exactly zero direct influence at that layer;
- older information survives only if it was re-encoded into in-window keys and values of later tokens, giving a receptive field of at most $L(W-1)+1$ tokens across $L$ layers.

GDN is the opposite trade-off: an **infinite-impulse-response** memory.

- Every past token keeps a nonzero but geometrically fading influence, at an input-dependent rate.
- Writes are compressed into a $128\times128$ matrix per head, so storage is lossy through interference (rank $\le128$) rather than through truncation.

Qwen3.5-2B has no sliding-window layers. Its 6 global-attention layers supply the verbatim, unbounded memory that both a pure GDN stack and a pure sliding-window stack lack.

### 6.5 D1: linear transport of a state difference

Take two runs, $a$ and $b$, of the same GDN head. Subtracting their updates gives the exact identity

$$
\Delta S_t:=S^a_t-S^b_t=A^a_t\,\Delta S_{t-1}+\big(A^a_t-A^b_t\big)S^b_{t-1}+\big(B^a_t-B^b_t\big).
$$

The difference propagates through run $a$'s transition. It also picks up two "input-mismatch" terms whenever the two runs feed this layer different gates, keys or values. *Derived.*

**D1.** If the layer sees the same $(\alpha_t,\beta_t,k_t,v_t)$ in both runs for $t>t_0$, the mismatch terms vanish:

$$
\Delta S_t=\alpha_t\big(I-\beta_tk_tk_t^\top\big)\Delta S_{t-1},\qquad \Delta S_T=\Phi(T,t_0)\,\Delta S_{t_0}.
$$

The difference then evolves *linearly and autonomously*: it is carried by the same matrices that drive the state and does not depend on the values or on either run's actual state. This is the update stated in `hid/transport.py:3-6`.

**When does the D1 hypothesis hold?** $\alpha_t,\beta_t$ depend only on the current layer input $u_t$, while $k_t,v_t$ depend on $u_{t-3..t}$ through the conv (§4.2). So:

- **Matching inputs.** Suppose the layer inputs agree for $t>t_0$ but the conv windows at $t_0$ differ. Then $\alpha,\beta$ agree at once. $k,v$ differ for at most the first $K-1=3$ steps ($t_0+1,\dots,t_0+3$), while old projections are still in the window. D1 holds for every step $t\ge t_0+4$, and for every $t\ge t_0+1$ if the conv windows also agree.
- **Layer 0 is exact under teacher forcing.** Its input is $u_t=\mathrm{RMSNorm}(E_{y_t,:})$, a function of the token alone, so identical reply tokens give identical gates and $v$'s.
  - The project's prompts all end with the same template suffix (`enable_thinking=False`, `hid/model.py:82`; `chat_template.jinja`, last lines).
  - Tokenizing it shows the last four prompt tokens are always `<think>`, `\n\n`, `</think>`, `\n\n`.
  - Layer 0's conv state is a function of those four tokens, so it is *identical* across any two prompts.
  - Hence D1 is exact for layer 0 from the first reply token on. *Derived.*
- **Layers $\ell\ge1$.** Inputs differ after a patch, because upstream GDN outputs change and, in the swapped caches, the attention KVs differ. D1 then describes only the *state-carried* part of the difference. The two mismatch terms are what it leaves out.

### 6.6 D2: splitting the log-norm into decay and erase

Assume $\lVert k_t\rVert=1$. Then $(I-\beta kk^\top)^2=I-\beta(2-\beta)kk^\top$, so

$$
\big\lVert A_tD\big\rVert_F^2=\alpha_t^2\Big(\lVert D\rVert_F^2-\beta_t(2-\beta_t)\,\lVert k_t^\top D\rVert^2\Big).
$$

A step shrinks the Frobenius norm uniformly by $\alpha_t$. It shrinks it further only through the component of $D$ that lies along the current key. Taking logs and summing D1 over $t=t_0+1,\dots,T$:

$$
\log\lVert\Delta S_T\rVert_F-\log\lVert\Delta S_{t_0}\rVert_F=\underbrace{\sum_t g_t}_{\text{decay}}+\underbrace{\sum_t\tfrac12\log\!\big(1-\beta_t(2-\beta_t)\,c_t^2\big)}_{\text{erase}},\qquad c_t=\frac{\lVert k_t^\top\Delta S_{t-1}\rVert}{\lVert\Delta S_{t-1}\rVert_F}\in[0,1].
$$

The log-shrinkage of the difference splits exactly into two parts:

- a **decay** part that depends only on the forget gates and is the same for every perturbation;
- an **erase** part that depends on how well each new key aligns with the perturbation, measured by $c_t$.

$\alpha$ cancels in $c_t$ because it is a scalar. Each erase term lies in $[\log(1-\beta_t),\,0]$, which gives back the two-sided bound of §6.3. *Derived.* This is `hid/transport.py:7-9`.

If keys are only approximately unit-norm, as in the model ($\lVert k\rVert^2=s/(s+10^{-6})$), the exact factor is $1-\beta\lVert k\rVert^2(2-\beta\lVert k\rVert^2)\hat c^2$, with $\hat c$ the alignment to the unit key. That differs from the unit-key formula by $O(10^{-6}/s)$. *Derived.*

**How `hid/transport.py` implements it** (`transport`, `hid/transport.py:21-58`):

- It never forms $\Delta S_t$ directly. It keeps the **direction** $D_t=\Delta S_t/\lVert\Delta S_t\rVert_F$, normalizing it at start (`transport.py:32-35`).
- At each step it:
  - computes $k_t^\top D$ and $c_t=\lVert k_t^\top D\rVert$ (`transport.py:43-44`);
  - applies $I-\beta_tk_tk_t^\top$, omitting the scalar $\alpha_t$ (`transport.py:45`);
  - re-normalizes to unit Frobenius norm (`transport.py:46`);
  - accumulates $g_t$ into `decay` (`transport.py:47`) and $\tfrac12\log(1-\beta_t(2-\beta_t)c_t^2)$ into `erase` via `log1p`, with the argument clamped at $1-10^{-12}$ (`transport.py:48`).
- The final log-norm is $\log n_0+\sum\text{decay}+\sum\text{erase}$ (`transport.py:51`).

By construction, decay + erase equals the exact log-norm change. Renormalizing avoids the underflow a direct fp32 product would hit: in the random check of Appendix A, $\prod\alpha(1-\beta)$ reached $e^{-160}$. Computation is fp64 on CPU and fp32 on GPU (`transport.py:29`). Heads of all 18 GDN layers can be stacked along the head axis ($18\times16=288$ heads) in one pass.

Inputs come from `GateRecorder`: $g=\log\alpha$, $\beta$, and unit-normalized $k$ (`hid/model.py:263-267`). Which run's gates a script feeds in is decided in `scripts/e2_drift.py`, which this note did not audit.

### 6.7 What the patching experiment swaps

`four_caches` (`hid/measure.py:39-44`) builds four caches:

- $F$ and $A$ are full-prompt caches (`prefill`, `hid/model.py:129-137`).
- $G$ = `with_gdn`($A$-cache, $F$'s GDN states).
- $K$ = `with_gdn`($F$-cache, $A$'s GDN states).

`gdn_states` (`hid/model.py:158-160`) takes, for each of the 18 GDN layers, `recurrent_states[0]` (shape $(1,16,128,128)$, fp32) and `conv_states[0]` (shape $(1,6144,4)$, model dtype, i.e. fp32 since the project loads fp32, `hid/model.py:45`). `with_gdn` deep-copies the recipient cache and substitutes those tensors (`hid/model.py:163-168`).

In the notation of §6.1, the $G$ run is restarted from the hybrid state

$$
x^{G}_{n}=\Big(\{S^{(\ell),F}_{n_F},\,c^{(\ell),F}_{n_F}\}_{\ell\in\mathcal G},\;\{K^{(\ell),A}_{\le n_A},V^{(\ell),A}_{\le n_A}\}_{\ell\in\mathcal A},\;n_A\Big).
$$

It continues from $F$'s fading memory, $A$'s verbatim memory, and $A$'s position counter. $n_F$ and $n_A$ are the two prompt lengths.

Facts that follow from the code:

1. **Swapping across different prompt lengths is well defined.** The GDN states carry no position index, and positions for the reply come from the KV owner's cache length (`cache_utils.py:1532-1554`; `score` passes them explicitly, `hid/model.py:182-185`).
2. **What is swapped is the state after the whole prompt.** That is $S_n$ and the pre-conv window $(m_{n-3},\dots,m_n)$ of the last prompt token. Only $(m_{n-2},m_{n-1},m_n)$ can affect the reply (§4.8).
3. **The layer-0 conv swap is a no-op** (§6.5). The layer-0 recurrent state still differs, because it integrates the whole prompt.
4. **The first reply token is never scored.** Its distribution is computed during prefill, before any patch (`hid/model.py:131-135`), so all scored comparisons start at the second reply token.
5. **Which kernel continues from the patch.** Teacher-forced scoring (`score`) feeds the reply as one multi-token call on the patched cache, so the patched $S$ enters the chunked kernel as `initial_state`. Sampling from a patched cache (`sample` with `cache`) goes through `generate`, which runs token by token through `causal_conv1d_update` and the recurrent kernel (§4.7). The two compute the same recurrence (§4.6).

## 7. Parameter count

All counts are from the safetensors header shapes. Total tensor bytes, 4,548,144,832, match `total_size` in `model.safetensors.index.json` exactly.

| Component | Per layer | Layers | Total | Share of text model |
|---|---|---|---|---|
| Embedding $E$ (tied with LM head; counted once) | $248{,}320\times2048$ | 1 | 508,559,360 | 27.02% |
| GDN mixers | 21,061,792 | 18 | 379,112,256 | 20.15% |
| Attention mixers | 14,680,576 | 6 | 88,083,456 | 4.68% |
| MLPs | 37,748,736 | 24 | 905,969,664 | 48.14% |
| Block RMSNorms (input + post-attention) | 4,096 | 24 | 98,304 | 0.005% |
| Final RMSNorm | 2,048 | 1 | 2,048 | 0.0001% |
| **Text model (what runs)** | | | **1,881,825,088** | 100% |
| Vision tower (dropped) | | | 331,416,576 | |
| MTP head (dropped) | | | 60,828,160 | |
| **Everything in the checkpoint** | | | **2,274,069,824** | |

Breakdown of one GDN mixer (21,061,792 parameters):

| Tensor | Count |
|---|---|
| `in_proj_qkv` | 12,582,912 |
| `in_proj_z` | 4,194,304 |
| `out_proj` | 4,194,304 |
| `in_proj_a` | 32,768 |
| `in_proj_b` | 32,768 |
| `conv1d` | 24,576 |
| `norm` | 128 |
| `A_log` | 16 |
| `dt_bias` | 16 |

Breakdown of one attention mixer (14,680,576 parameters):

| Tensor | Count |
|---|---|
| `q_proj` (half of it is the output gate) | 8,388,608 |
| `o_proj` | 4,194,304 |
| `k_proj` | 1,048,576 |
| `v_proj` | 1,048,576 |
| `q_norm` | 256 |
| `k_norm` | 256 |

Breakdown of one MLP (37,748,736 parameters): `gate_proj`, `up_proj` and `down_proj`, each $6144\times2048=12{,}582{,}912$.

Remarks:

- All RMSNorm weights together (block, final, q/k and gated) total 105,728.
- Without the embedding, the text model has 1,373,265,728 parameters.
- In the fp32 the project uses, the text weights occupy $1{,}881{,}825{,}088\times4\ \text{B}\approx7.53$ GB. In bf16 the checkpoint's text tensors take 3,763,655,360 B.
- "2B" corresponds to neither 1.88B (text) nor 2.27B (all); how Qwen rounds the name is **[unverified]**.
- The GDN mixers have 4.3$\times$ the parameters of the attention mixers.
- Almost half of all text parameters sit in the MLPs.

## 8. Glossary and code index

### 8.1 Symbols

| Symbol | Meaning | Size (2B) |
|---|---|---|
| $y_t$ | token at position $t$ | |
| $E$ | embedding = LM head (tied) | $248{,}320\times2048$ |
| $h^{[\ell]}_t$ | residual stream entering layer $\ell$ | 2048 |
| $u^{[\ell]}_t$ | normalized input to layer $\ell$'s mixer | 2048 |
| $\mathcal G,\ \mathcal A$ | GDN layer indices, attention layer indices | 18, 6 |
| $H$ | GDN heads (key = value heads) | 16 |
| $d_k,d_v$ | GDN key and value head widths | 128, 128 |
| $m_t$ | pre-conv projection $W_{qkv}u_t$ | 6144 |
| $c_t$ | conv state: last pre-conv projections | $6144\times3$ live ($\times4$ stored) |
| $q_{t,h},k_{t,h},v_{t,h}$ | GDN query (unit$/\sqrt{128}$), key (unit), value | 128 each |
| $\beta_{t,h}$ | write strength $\sigma(W_bu_t)_h$ | scalar in $(0,1)$ |
| $g_{t,h}$ | log-decay $-e^{A_{\log,h}}\mathrm{softplus}(a_{t,h}+\delta_h)$ | scalar $<0$ |
| $\alpha_{t,h}$ | decay $e^{g_{t,h}}$ | scalar in $(0,1)$ |
| $A_{\log},\ \delta$ | `A_log`, `dt_bias` | 16 each |
| $S_{t,h}$ | GDN state (rows = key, cols = value) | $128\times128$ |
| $A_t,\ B_t$ | transition $\alpha(I-\beta kk^\top)$, input $\beta kv^\top$ | $128\times128$ |
| $\Phi(t,j)$ | state-transition product $A_t\cdots A_{j+1}$ | $128\times128$ |
| $o_{t,h}$ | GDN readout $S^\top q$ | 128 |
| $z_t$ | GDN output gate pre-activation | 2048 |
| $w_n$ | gated-RMSNorm scale (shared across heads) | 128 |
| $C,\ \gamma_r,\ \Gamma_r$ | chunk size; cumulative log-decay; its exponential | 64 |
| $u_r$, $U$ | pseudo-values (`delta` / `v_new`) | 128 / $C\times128$ |
| $L$ | strictly lower part of the UT system | $C\times C$ |
| $\hat q,\hat k$ | RMS-normed attention query/key | 256 |
| $R_p$ | partial RoPE at position $p$ (first 64 dims) | |
| $\omega_j$ | RoPE frequencies $\theta^{-2j/64}$, $\theta=10^7$ | 32 |
| $\kappa(h)$ | KV head of query head $h$: $\lfloor h/4\rfloor$ | |
| $G_t$ | attention output-gate pre-activation | $8\times256$ |
| $K^{(\ell)}_{\le t},V^{(\ell)}_{\le t}$ | KV cache of attention layer $\ell$ | $2\times t\times256$ each |
| $x_t$ | full inference state (§6.1) | $5{,}050{,}368+6{,}144\,t$ numbers, plus the counter $t$ |
| $\Delta S$, $D$, $c_t$ | state difference; its unit direction; key alignment | |

### 8.2 Where things are in the code

| Topic | Location |
|---|---|
| Config defaults, `layer_types` from `full_attention_interval` | `configuration_qwen3_5.py:82-117` |
| Text RoPE (frequencies, mRoPE layout) | `modeling_qwen3_5.py:135-199` |
| Gated RMSNorm ($w$, fp32) | `:203-220` |
| Padding mask for GDN inputs | `:223-232`, `:543`; `masking_utils.py:1443-1473` |
| Causal conv: decode / prefill | `:235-252` / `:255-275` |
| `l2norm` | `:280-283` |
| Chunked delta rule | `:286-420` |
| Recurrent delta rule | `:423-483` |
| GDN module: init / forward | `:490-533` / `:536-649` |
| RoPE application (partial) | `:652-695` |
| GQA expansion, eager attention | `:698-732` |
| Gated attention module | `:735-807` |
| SwiGLU MLP | `:810-823` |
| RMSNorm $(1+w)$ | `:826-844` |
| Decoder block | `:847-900` |
| Init (zeros for RMSNorm, `A_log`, `dt_bias`), ignored `mtp` keys | `:903-931` |
| Text model: embedding, positions, masks, layer loop, final norm | `:1208-1293` |
| `Qwen3_5ForCausalLM`, tied head, ignored keys | `:1661-1734` |
| Auto-class mapping, text-config swap, prefix rename | `modeling_auto.py:875`; `auto_factory.py:399-405`; `conversion_mapping.py:1121` |
| KV cache layer | `cache_utils.py:103-193` |
| GDN cache layer (conv + recurrent) | `cache_utils.py:922-1134` |
| Layer-type to cache-class map; `DynamicCache` | `cache_utils.py:1264-1283`; `cache_utils.py:1770-1858` |
| Kernel fallback order | `hub_kernels.py:990-1050` |
| Project: load, prompt, prefill, swap, score, gate recorder | `hid/model.py:45-62, 81-84, 129-137, 158-168, 175-188, 240-281` |
| Project: four caches | `hid/measure.py:39-44` |
| Project: D1/D2 transport, half-life | `hid/transport.py:21-58, 61-63` |

## Appendix A. Numerical checks run for this note

All checks used small random tensors and the functions from the installed `modeling_qwen3_5.py` and `hid/transport.py`. No model weights were involved, apart from the `A_log`/`dt_bias` read for §6.3.

1. **Chunked vs recurrent kernels.** $T=150$ (3 chunks with padding), 3 heads, $d_k=16$, $d_v=8$, random $S_0$. Max output difference $2.5\times10^{-7}$; max final-state difference $1.8\times10^{-7}$ (fp32 internal precision).
2. **Recurrent kernel vs the boxed formula.** Implemented directly: $S_t=\alpha(I-\beta kk^\top)S_{t-1}+\beta kv^\top$, $o=S^\top q$, with $q,k$ normalized as in Step 4. Agreement to $5\times10^{-8}$.
3. **Dead conv column.** In `causal_conv1d_update`, adding 100 to the oldest stored column changed the output by exactly 0. Adding 1 to the second column changed it by 2.03.
4. **D2 identity.** For 3 heads over 200 steps, direct propagation of $\Delta S$ and `transport(...)` gave the same $\log\lVert\Delta S_T\rVert_F$ to $10^{-14}$.

## Appendix B. What could not be verified from these files

- Training data, objectives, context length actually trained, and the meaning of "2B".
- Why the designers chose the 3:1 GDN-to-attention ratio, partial RoPE, $\theta=10^7$, per-channel output gates, 16/16 GDN heads in this size, or the $(1+w)$ versus $w$ norm conventions.
- The purpose and training of the MTP head; that it serves multi-token prediction or speculative decoding is inferred from names only.
- Correspondence to the notation and algorithms of the Gated DeltaNet / DeltaNet papers (the $d_v\times d_k$ convention, the WY representation, $\beta\in(0,2)$ variants).
- Whether `flash-linear-attention` is installed in Colab runs. In the local venv it is not.
