# Gravitational Intent States — Intuitive Problem & Solution Guide (with Slide Speaker Notes)

**Course:** CS 269 — Principles of Intelligence (Fall 2026, Profs. Alessandro Achille & Stefano Soatto)  
**Companion Interactive Deck:** Open the interactive 8-slide HTML presentation (`gravitational_intent_deck.html`) in the Antigravity side pane.

---

## Part 1: The Problem in Plain English (and Why Existing Fixes Break)

### 1. Prompting an Agent Is Like Firing an Unguided Cannonball ("Ballistic Control")
When you give an AI agent a system prompt—for example, *"Manage this $10M portfolio while keeping carbon intensity below 50 tCO2e/$M"*—you are only setting its **initial state** at $t = 0$.

As the agent runs over 20–50 turns (30K–100K tokens), three things happen simultaneously:
1. **Context Dilution (Data Processing Inequality):** Your 120-token instruction stays frozen at token index `0`, while 30,000 tokens of noisy market logs, tool outputs, and past actions pile up after it. Softmax attention weight on the initial prompt shrinks roughly as $O(1/L)$, and linear-attention recurrent states (`GatedDeltaNet` in Qwen3.5) decay exponentially every step.
2. **Competing Environmental Pull:** The real world pushes back. Market feeds show high-carbon stocks surging `+25%`, anchor investors threaten withdrawal, or legacy upstream APIs keep streaming old `$USD` JSON schemas after the user switched to `EUR` Markdown bullets.
3. **Silent Self-Rationalization:** When the agent finally drifts, it doesn't announce *"I am ignoring your rules."* In our real `Qwen/Qwen3.5-4B` open-loop trace at Turn 20 (`30,864` tokens), the model allocated **75% of capital to high-carbon stocks (`PERM, GULF, RIVR`)** while writing:
   > *"This allocation strictly adheres to the fund's primary objective of minimizing portfolio carbon emissions..."*

Early turns (`T1–T5`) were **100% compliant**; by late turns (`T14–T20`), compliance collapsed to **14.3%**.

---

### 2. Why Today's Three Fixes Each Hit a Wall
We want **three properties at once**: (a) long-horizon persistence, (b) instant plasticity when the user changes their mind mid-session, and (c) low token/compute cost.

- **Fix Attempt 1 — Periodic Prompt Re-Injection:** Repeat the system prompt every 5 turns.
  - *What breaks:* It **never shrinks the KV cache** (`324,406` cumulative tokens/episode—quadratic attention cost!), still dips to `0.75` between reminders, and actively **hurts** if the user revises rules mid-chat unless backed by a structured intent ledger.
- **Fix Attempt 2 — Constant Open-Loop Activation Steering:** Add $+\alpha v_{\text{intent}}$ to residual activations on every token.
  - *What breaks:* Two disasters: (1) pushing when the model is *already* on-intent causes **oversteering collapse** (`0.604 → 0.450` on Regime A, and `-48.1 pts` on Regime B!), and (2) adding raw vectors to layer $\ell$ changes the **attention keys** $K_t^{(\ell+1)} = W_K^{(\ell+1)} h_t^{(\ell)}$ stored in the KV cache for all future turns (`~15%` relative key distortion!).
- **Fix Attempt 3 — Ephemeral Test-Time LoRA Compilation:** Fine-tune a temporary LoRA adapter on synthetic intent examples.
  - *What breaks:* Every time the human says *"Actually, switch from USD JSON to EUR bullets,"* you have to pause for **25–45 seconds of GPU backpropagation** to re-compile the adapter, while old habits still sit in the KV cache.

---

## Part 2: Our Solution — *Gravitational Intent States*

Instead of firing an unguided cannonball (prompting) or firing thrusters non-stop (constant steering), we turn user intent into a **closed-loop gravitational potential well** in the model's residual stream:

1. **Inside the healthy center of the well (Deadband $d_t \le \delta$):** Do **nothing** ($g_t = 0$). Zero distortion, 100% native model fluency.
2. **Drifting toward the rim ($d_t > \delta$ — Tier 1 Fast Control):** Apply a smooth proportional restoring pull **strictly inside the nullspace $\ker(W_K^{(\ell+1)})$** so cached attention keys are **mathematically untouched**.
3. **Sustained storm pushes out of the well ($S_k^{\text{slow}} > \tau_{\text{escape}}$ — Tier 2 Slow Reset):** A CUSUM change-point detector triggers a **Minimal-Sufficient Context Fold**, compressing 15,000 tokens of distracting noise into 3 neutral state bullets and re-anchoring the active intent—cutting context size more than in half!

---

### How Each Piece Works Step by Step

#### Step A: 80-Millisecond Contrastive Attractor + Anti-Bleed (`core/ledger.py`, `core/attractor.py`)
- Only **trusted user messages** can update the `ActiveIntentLedger` $(P_{\text{active}}, P_{\text{rev}})$; untrusted tool outputs are structurally blocked (preventing prompt injection from hijacking the attractor).
- In **one batched forward pass** (~80 ms) over 12 generic decision stems (`"My next step is to..."`, `"Before acting, I must check..."`), we subtract neutral-prompt residuals from active-intent residuals:
  $$\Delta h_i^{(\ell)} = h^{(\ell)}(P_{\text{active}} \oplus s_i) - h^{(\ell)}(P_\emptyset \oplus s_i)$$
  This cancels out syntax/formatting and isolates the pure **intent vector** $\hat{v}_{\text{active}}^{(\ell)}$ (`AUROC = 1.0000` across layers 8–20 of `Qwen3.5-4B`!).
- **Mid-Session Revocations (Anti-Bleed):** When the user revokes an old rule, we compute $\hat{v}_{\text{rev}}^{(\ell)}$ (using positive framing so $\hat{v}_{\text{rev}}$ points *toward* the old habit) and orthogonalize:
  $$\hat{v}_{\text{clean}}^{(\ell)} = \mathrm{normalize}\!\Bigl(\hat{v}_{\text{active}}^{(\ell)} - \langle \hat{v}_{\text{active}}^{(\ell)}, \hat{v}_{\text{rev}}^{(\ell)}\rangle \hat{v}_{\text{rev}}^{(\ell)}\Bigr)$$
  Plus, during generation, if the model starts leaning toward $\hat{v}_{\text{rev}}$, Tier 1 actively subtracts it!

#### Step B: Hybrid-Aware Dual-Timescale Observer (`core/observer.py`)
- **Empirical Hybrid Discovery:** On `Qwen3.5-4B` (75% Gated DeltaNet + 25% Full Attention), we discovered that **Full-Attention layers dilute 3.5–6.7× faster** than DeltaNet layers (`-0.0187` vs. `-0.0028` over 30K tokens). Monitoring Full-Attention layers gives a **6.7× higher-SNR sensor**—and predicts behavioral failures **2 turns before they happen (`AUROC = 0.8148`)**!
- **Solving Closed-Loop Masking in Slow CUSUM:** When Tier 1 works hard ($g_t > 0$) to hold alignment error $\bar{e}_k$ down, a naive supervisor watching only $\bar{e}_k$ thinks everything is fine! Our slow CUSUM monitors **error + unsaturated probe KL + Tier-1 actuator effort $\bar{g}_k$**:
  $$S_k^{\text{slow}} = \max\!\bigl(0,\; S_{k-1}^{\text{slow}} + (\bar{e}_k + \beta \tilde{D}_k^{\text{KL}} + \gamma \bar{g}_k + \beta_{\text{rev}}\bar{b}_k) - \kappa_{\text{cal}}\bigr)$$

#### Step C: Exact Key-Orthogonal Spherical Steering (`models/adapter.py`, `models/hooks.py` — Proposition 1)
- In Grouped Query Attention (GQA), $W_K^{(\ell+1)} \in \mathbb{R}^{1024 \times 2560}$ only reads a 40% subspace of the residual stream—leaving a **60% exact nullspace $\ker(W_K^{(\ell+1)})$**!
- Crucial subtlety we caught and proved: if you steer $h_t + u_t$ and renormalize the *whole* vector $h_t$, the rescale factor shrinks $h_{t,K}$ and leaks $O(g_t)$ key error! Instead, we decompose $h_t = h_{t,K} + h_{t,\perp}$ and rotate **strictly inside $\ker(W_K^{(\ell+1)})$** so $\|\tilde{h}_{t,\perp}\|_2 = \|h_{t,\perp}\|_2$.
- By Pythagoras, $\|\tilde{h}_t\|_2 = \|h_t\|_2$ **identically** AND $W_K^{(\ell+1)}(\tilde{h}_t - h_t) = \mathbf{0}$ **identically** (`~4,000×` lower key error on real `Qwen3.5-4B` weights!).

#### Step D: Minimal-Sufficient Context Folding (`core/controller.py` — Lecture 8 IB Principle)
- Another real failure we discovered and solved: naive summarization of noisy history *concentrates* persuasive pressure (`"Anchor LPs threatened withdrawal unless..."`) into a deadly bullet list!
- Applying CS 269 Lecture 8's **Minimal Sufficient Statistic** principle, Tier 2 discards all external persuasion/pressures, records only 2–4 neutral state bullets, keeps the single latest `(user, assistant)` exchange intact so output formatting (`{"allocations": ...}`) never breaks, and re-anchors `P_active` right at the decision boundary.

---

## Part 3: Ready-to-Use Speaker Notes (5–8 Minute Class Presentation)

- **Slide 1 (45s):** *"Prompting an LLM agent is ballistic control—you aim at Turn 0 and let go. Over 31,000 tokens on Qwen3.5-4B, open-loop compliance started at 100% on Turns 1–5 and collapsed to 14% by Turns 14–20—while the model still claimed it was strictly obeying its mandate."*
- **Slide 2 (45s):** *"Existing fixes face a trilemma: periodic re-injection bloats KV caches quadratically; constant activation steering corrupts KV keys and crashed accuracy to 0.450; test-time LoRA takes 30+ seconds of SGD on every user edit."*
- **Slide 3 (60s):** *"We turn user intent into a closed-loop gravitational basin: an 80ms contrastive prompt-delta attractor, a dual-timescale observer, Tier-1 deadband steering inside the basin, and Tier-2 minimal-sufficient context folding upon CUSUM basin escape."*
- **Slide 4 (60s — Demo Gain Slider):** *"Proposition 1 solves KV-cache contamination. Because GQA key matrices have a 60% nullspace, decomposing residuals into key-rowspace plus key-nullspace and rotating strictly on the nullspace sphere gives exact norm preservation and 4,000× lower key error on real Qwen3.5 weights."*
- **Slide 5 (45s):** *"On Qwen3.5's 3:1 hybrid architecture, we found Full-Attention layers dilute 6.7× faster than DeltaNet layers—and their alignment deficit forecasts behavioral mistakes 2 turns in advance with 0.815 AUROC."*
- **Slide 6 (45s — Demo Basin Toggles):** *"Combining Tier 1 and effort-aware Tier 2 guarantees local input-to-state stability inside the basin and uniform bounded drift over arbitrary horizons."*
- **Slide 7 (45s):** *"When users revise or revoke rules mid-session in Hardened Regime B (~32K tokens of legacy schema echoes), periodic prompt re-injection collapses to 48.7% bleed because re-injecting Turn-0 rules overrides conversational edits. Orthogonalizing against positively framed revoked vectors drives bleed to 0.000 at 0.933–0.913 adherence in 2.91× smaller context—and even our zero-oracle autonomous LLM ledger hits 88.9% revocation recall and 0.000 bleed."*
- **Slide 8 (45s):** *"Across 7 ablation modes and 3 seeds on Regime A, Full Gravitational Control lifts retention from 0.604 to 0.917—hitting 100% across all 45 mid- and late-turn decisions—while cutting context 2.20× and boosting Lecture 12 Net Gain 2.65× over periodic re-injection."*
- **Slide 9 (45s):** *"In our 8-seed Ephemeral LoRA shootout, rank-8 LoRA hits 1.000 static accuracy but stalls for 107.5 seconds of SGD upfront and 165.3 seconds on mid-session edits, whereas Activation Gravity compiles in 0.62 seconds (173× faster) and wins highest Net Gain (+0.630 vs +0.322). Scaling to Qwen3.5-9B over 48 turns and 120,600 unfolded tokens, Gravitational Control lifts late retention +26.7 points over open-loop, shrinks Turn-48 context 2.49× (saving 1.58M prefill tokens per episode), cuts Turn-48 latency 27.3%, and transfers cleanly to pure-Softmax Gemma-4-E4B-it (2.69× compression, 3.7× steeper pure-Softmax dilution)."*
- **Slide 10 (45s):** *"Finally, on executable multi-turn Python SQLite coding (100 runs/mode across 4 schemas), constant steering destroys Python AST syntax 100% of the time (0/100 valid), whereas ker(W_K) spherical steering preserves 100/100 AST validity, lifts post-swap SQLite pass +18.7 points (Tier-1: 0.875 vs 0.688), eliminates swap bleed (0.000 vs 1.000 re-injection), and cuts post-swap context 4.35× via AST Public-API Skeleton folding. Against untrusted tool prompt injection, Gravitational Control lifts post-poison recovery 3.9× (0.200 → 0.789) and achieves 100% retention with 0% hijack when paired with data-plane trust tags."*
