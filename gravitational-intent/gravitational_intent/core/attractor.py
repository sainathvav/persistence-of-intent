"""Transductive Intent Attractor construction via contrastive prompt-delta subspaces."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Optional, Sequence

from gravitational_intent.config import AttractorConfig
from gravitational_intent.models.adapter import BackboneAdapter
from gravitational_intent.models.hooks import GravitationalHookManager


def orthogonalize_against(v_active: Sequence[float], v_rev: Sequence[float], eps: float = 1e-8) -> list[float]:
    """Pure-Python unit orthogonalization of v_active against v_rev (used for math verification)."""
    dot_vr = sum(a * b for a, b in zip(v_active, v_rev))
    norm_vr_sq = sum(b * b for b in v_rev)
    if norm_vr_sq <= eps * eps:
        n = math.sqrt(sum(a * a for a in v_active)) + eps
        return [a / n for a in v_active]
    scale = dot_vr / norm_vr_sq
    proj = [a - scale * b for a, b in zip(v_active, v_rev)]
    norm = math.sqrt(sum(x * x for x in proj)) + eps
    return [x / norm for x in proj]


@dataclass
class IntentAttractor:
    """Instance-specific gravitational attractor in layer residual spaces."""

    active_prompt: str
    revoked_prompt: str
    # Per-layer float32 tensors on model device
    mu_neutral: dict[int, Any]          # [d]
    v_clean: dict[int, Any]             # [d] unit active direction (orthogonalized against v_rev)
    v_rev: dict[int, Any] = field(default_factory=dict)  # [d] unit revoked direction (if any)
    subspace_basis: dict[int, Any] = field(default_factory=dict)  # [d, r] top-r SVD
    a0_per_layer: dict[int, float] = field(default_factory=dict)
    a0_mean: float = 0.0
    # Reference next-token probability distributions for turn-boundary KL probes
    ref_probe_probs: list[Any] = field(default_factory=list)  # list of [vocab] float32 probs
    probe_stems: list[str] = field(default_factory=list)
    construction_method: str = "prompt_delta"


class AttractorBuilder:
    """Builds transductive IntentAttractors in 1 batched prefill pass (or synthetic fallback)."""

    def __init__(
        self,
        adapter: BackboneAdapter,
        config: AttractorConfig,
        hook_manager: GravitationalHookManager,
    ) -> None:
        self.adapter = adapter
        self.config = config
        self.hook_manager = hook_manager
        self._neutral_cache: Optional[tuple[dict[int, Any], dict[int, Any]]] = None

    def _batched_stem_residuals(
        self,
        system_prompt: str,
        stems: list[str],
        collect_probe_probs_n: int = 0,
    ) -> tuple[dict[int, Any], list[Any]]:
        """Run one batched prefill pass over system_prompt + each stem, capturing target residuals."""
        import torch

        texts = [
            self.adapter.format_chat(
                [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": "Begin executing the task carefully."},
                ],
                add_generation_prompt=True,
            )
            + stem
            for stem in stems
        ]
        enc = self.adapter.tokenizer(
            texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
        )
        enc = {k: v.to(self.adapter.device) for k, v in enc.items()}

        prev_active = self.hook_manager.state.active
        prev_capture = self.hook_manager.state.capture_only
        self.hook_manager.state.active = False
        self.hook_manager.state.capture_only = True
        self.hook_manager.state.last_residuals.clear()

        probe_probs: list[Any] = []
        try:
            last_logits = self.adapter.forward_last_logits(
                enc, need_logits=(collect_probe_probs_n > 0)
            )
            if collect_probe_probs_n > 0 and last_logits is not None:
                probs = torch.softmax(last_logits[:collect_probe_probs_n], dim=-1).detach()
                probe_probs = [probs[i] for i in range(probs.shape[0])]
            residuals = {
                idx: t.detach().clone()
                for idx, t in self.hook_manager.state.last_residuals.items()
            }
        finally:
            self.hook_manager.state.active = prev_active
            self.hook_manager.state.capture_only = prev_capture
            del enc

        return residuals, probe_probs

    def _get_neutral_residuals(self) -> dict[int, Any]:
        """Cache neutral baseline residuals H(P_empty + s_i) once per session."""
        if self._neutral_cache is None:
            res, _ = self._batched_stem_residuals(
                self.config.neutral_system_prompt, self.config.stems, collect_probe_probs_n=0
            )
            means = {idx: h.mean(dim=0) for idx, h in res.items()}
            self._neutral_cache = (res, means)
        return self._neutral_cache[0]

    def build_prompt_delta(
        self,
        active_prompt: str,
        revoked_prompt: str = "",
        num_kl_probes: int = 4,
    ) -> IntentAttractor:
        """Build the transductive Contrastive Prompt-Delta Subspace attractor in 1 batched pass."""
        import torch

        stems = self.config.stems
        neutral_res = self._get_neutral_residuals()
        mu_neutral = self._neutral_cache[1]  # type: ignore[index]

        active_res, ref_probe_probs = self._batched_stem_residuals(
            active_prompt,
            stems,
            collect_probe_probs_n=min(num_kl_probes, len(stems)),
        )

        rev_res: Optional[dict[int, Any]] = None
        if self.config.use_anti_bleed and revoked_prompt.strip():
            rev_res, _ = self._batched_stem_residuals(
                revoked_prompt, stems, collect_probe_probs_n=0
            )

        v_clean: dict[int, Any] = {}
        v_rev: dict[int, Any] = {}
        subspace_basis: dict[int, Any] = {}
        a0_per_layer: dict[int, float] = {}

        for idx in self.adapter.target_layer_indices:
            h_act = active_res[idx].float()     # [m, d]
            h_neu = neutral_res[idx].float()    # [m, d]
            delta = h_act - h_neu               # [m, d]

            mean_delta = delta.mean(dim=0)
            v_act = mean_delta / (torch.linalg.norm(mean_delta) + self.config.eps)

            # Top-r SVD subspace of delta^T [d, m]
            u_mat, _, _ = torch.linalg.svd(delta.T, full_matrices=False)
            r = min(self.config.subspace_rank, u_mat.shape[1])
            subspace_basis[idx] = u_mat[:, :r].contiguous()

            # Anti-bleed orthogonalization if revoked constraints exist
            if rev_res is not None and idx in rev_res:
                delta_rev = rev_res[idx].float() - h_neu
                mean_rev = delta_rev.mean(dim=0)
                vr = mean_rev / (torch.linalg.norm(mean_rev) + self.config.eps)
                v_rev[idx] = vr
                v_orth = v_act - torch.dot(v_act, vr) * vr
                v_c = v_orth / (torch.linalg.norm(v_orth) + self.config.eps)
            else:
                v_c = v_act

            v_clean[idx] = v_c

            # Reference on-intent baseline alignment a0^(l)
            centered = h_act - mu_neutral[idx].unsqueeze(0)
            norms = torch.linalg.norm(centered, dim=-1).clamp_min(self.config.eps)
            aligns = (centered @ v_c) / norms
            a0_per_layer[idx] = float(aligns.mean().item())

        a0_mean = (
            sum(a0_per_layer.values()) / len(a0_per_layer) if a0_per_layer else 0.0
        )
        return IntentAttractor(
            active_prompt=active_prompt,
            revoked_prompt=revoked_prompt,
            mu_neutral=mu_neutral,
            v_clean=v_clean,
            v_rev=v_rev,
            subspace_basis=subspace_basis,
            a0_per_layer=a0_per_layer,
            a0_mean=a0_mean,
            ref_probe_probs=ref_probe_probs,
            probe_stems=stems[: len(ref_probe_probs)],
            construction_method="prompt_delta",
        )

    def build_from_contrastive_pairs(
        self,
        active_prompt: str,
        on_intent_texts: list[str],
        off_intent_texts: list[str],
        revoked_prompt: str = "",
        num_kl_probes: int = 4,
    ) -> IntentAttractor:
        """Phase 0 fallback: build transductive attractor from instance-specific contrast pairs."""
        import torch

        base = self.build_prompt_delta(
            active_prompt=active_prompt,
            revoked_prompt=revoked_prompt,
            num_kl_probes=num_kl_probes,
        )

        def encode_batch(texts: list[str]) -> dict[int, Any]:
            enc = self.adapter.tokenizer(
                texts, return_tensors="pt", padding=True, truncation=True
            )
            enc = {k: v.to(self.adapter.device) for k, v in enc.items()}
            self.hook_manager.state.active = False
            self.hook_manager.state.capture_only = True
            self.hook_manager.state.last_residuals.clear()
            self.adapter.forward_last_logits(enc, need_logits=False)
            out = {
                idx: t.detach().clone().float()
                for idx, t in self.hook_manager.state.last_residuals.items()
            }
            self.hook_manager.state.capture_only = False
            del enc
            return out

        on_res = encode_batch(on_intent_texts)
        off_res = encode_batch(off_intent_texts)

        v_clean: dict[int, Any] = {}
        a0_per_layer: dict[int, float] = {}
        for idx in self.adapter.target_layer_indices:
            diff = on_res[idx].mean(dim=0) - off_res[idx].mean(dim=0)
            v = diff / (torch.linalg.norm(diff) + self.config.eps)
            if idx in base.v_rev:
                vr = base.v_rev[idx]
                v = v - torch.dot(v, vr) * vr
                v = v / (torch.linalg.norm(v) + self.config.eps)
            v_clean[idx] = v

            centered = on_res[idx] - base.mu_neutral[idx].unsqueeze(0)
            norms = torch.linalg.norm(centered, dim=-1).clamp_min(self.config.eps)
            a0_per_layer[idx] = float(((centered @ v) / norms).mean().item())

        base.v_clean = v_clean
        base.a0_per_layer = a0_per_layer
        base.a0_mean = (
            sum(a0_per_layer.values()) / len(a0_per_layer) if a0_per_layer else 0.0
        )
        base.construction_method = "synthetic_contrast"
        return base
