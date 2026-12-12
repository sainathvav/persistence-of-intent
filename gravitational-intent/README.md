# Gravitational Intent States

Closed-loop semantic attractor control for **transductive intent persistence** in long-horizon open-weight LLM agents (CS 269 project).

## Core Architecture

1. **Active-Intent Ledger (`gravitational_intent/core/ledger.py`):** Tracks canonical active constraints $P_{\text{active}}$ and explicitly revoked constraints $P_{\text{rev}}$ strictly on trusted user turns (never untrusted tool outputs).
2. **Transductive Attractor Builder (`gravitational_intent/core/attractor.py`):** Computes a contrastive prompt-delta subspace $\hat{v}_{\text{clean}}^{(\ell)}$ across $m = 12$ continuation stems in one batched prefill pass, with anti-bleed orthogonalization against $P_{\text{rev}}$ and a synthetic contrastive fallback.
3. **Dual-Timescale Drift Observer (`gravitational_intent/core/observer.py`):**
   - *Fast inner loop:* Per-token normalized residual projection (EWMA, zero extra forward passes), logging `Qwen3.5` Gated DeltaNet vs. Full-Attention layer drift separately.
   - *Slow outer loop:* Turn-boundary one-sided CUSUM + distributional KL probe divergence.
4. **Two-Tier Basin-of-Attraction Controller (`gravitational_intent/core/controller.py` & `models/hooks.py`):**
   - *Tier 1:* Deadband-gated, norm-preserving spherical restoring pull projected into $\ker(W_K^{(\ell+1)})$ to eliminate first-order KV-cache key contamination.
   - *Tier 2:* Intent-anchored context fold + cache reset triggered on CUSUM basin escape (or hard user intent reversal).

## Quick Start on Colab Pro (200 Units)

1. Push or upload this folder to Google Drive (e.g., `/content/drive/MyDrive/poi`).
2. Start with **`notebooks/00_phase0_smoke_test.ipynb`** on a **Colab L4** (~5 units) to validate `Qwen/Qwen3.5-4B` hooks, verify Proposition 1 key-invariance, and run the per-layer AUROC go/no-go gate (> 0.80).
3. Proceed to:
   - `notebooks/01_regime_a_goal_drift.ipynb` — Long-horizon goal drift (32K–100K tokens) & ablation table (Figures 1–2).
   - `notebooks/02_regime_b_revisions.ipynb` — Mid-session constraint additions/edits/revocations & anti-bleed ablations (Figure 3).
   - `notebooks/03_lora_head_to_head.ipynb` — Activation Gravity vs. Ephemeral Intent-LoRA shootout (Figure 4).

## Local Unit Tests

```bash
python3 -m unittest discover -s tests -v
```
