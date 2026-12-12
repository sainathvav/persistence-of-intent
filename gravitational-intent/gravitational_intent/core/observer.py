"""Dual-Timescale Drift Observer: fast residual EWMA + slow turn-boundary CUSUM & KL probe."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional

from gravitational_intent.config import ControllerConfig, ObserverConfig
from gravitational_intent.core.attractor import IntentAttractor
from gravitational_intent.models.adapter import BackboneAdapter


def compute_deadband_gain(
    drift: float,
    deadband_delta: float,
    gain_kp: float,
    max_gain: float,
    use_deadband: bool = True,
) -> float:
    """Deadband-gated saturated proportional control law g(d) = clip(K_p * max(0, d - delta), 0, g_max)."""
    effective = max(0.0, drift - deadband_delta) if use_deadband else max(0.0, drift)
    raw = gain_kp * effective
    return min(max(raw, 0.0), max_gain)


def update_ewma(prev: float, value: float, lam: float) -> float:
    return lam * value + (1.0 - lam) * prev


def update_cusum(prev_s: float, signal: float, slack_kappa: float) -> float:
    return max(0.0, prev_s + signal - slack_kappa)


def discrete_kl_divergence(p: list[float], q: list[float], eps: float = 1e-12) -> float:
    """Pure-Python KL(p || q) in nats for verification & lightweight diagnostics."""
    total = 0.0
    for pi, qi in zip(p, q):
        if pi > eps:
            total += pi * math.log(max(pi, eps) / max(qi, eps))
    return max(0.0, total)


@dataclass
class StepObservation:
    """Per-token fast-observer telemetry."""

    step: int
    alignment_mean: float
    alignment_deltanet: Optional[float]
    alignment_full_attn: Optional[float]
    deficit_e_t: float
    drift_fast_ewma: float
    revoked_bleed_ewma: float
    gain_pos: float
    gain_rev: float


@dataclass
class TurnObservation:
    """Turn-boundary slow-observer telemetry."""

    turn: int
    mean_deficit_e_k: float
    mean_revoked_bleed_k: float
    probe_kl_raw: float
    probe_kl_norm: float
    cusum_s_k: float
    basin_escaped: bool
    num_tokens_in_turn: int
    mean_gain_pos: float
    deltanet_alignment_mean: Optional[float] = None
    full_attn_alignment_mean: Optional[float] = None


class DualTimescaleObserver:
    """Tracks fast token-level residual drift and slow turn-boundary CUSUM / KL drift."""

    def __init__(
        self,
        adapter: Optional[BackboneAdapter],
        observer_config: ObserverConfig,
        controller_config: ControllerConfig,
    ) -> None:
        self.adapter = adapter
        self.obs_cfg = observer_config
        self.ctrl_cfg = controller_config
        self.attractor: Optional[IntentAttractor] = None

        self.step_count: int = 0
        self.turn_count: int = 0
        self.d_fast: float = 0.0
        self.b_fast: float = 0.0
        self.s_slow: float = 0.0
        self._calibrated_e_base: Optional[float] = None
        self._calibrated_kappa: Optional[float] = None
        self._turns_since_attractor: int = 0

        self._turn_deficits: list[float] = []
        self._turn_bleeds: list[float] = []
        self._turn_gains: list[float] = []
        self._turn_deltanet_aligns: list[float] = []
        self._turn_fullattn_aligns: list[float] = []

        self.step_history: list[StepObservation] = []
        self.turn_history: list[TurnObservation] = []

    def set_attractor(self, attractor: IntentAttractor, reset_state: bool = True) -> None:
        self.attractor = attractor
        self._calibrated_e_base = None
        self._calibrated_kappa = None
        self._turns_since_attractor = 0
        if reset_state:
            self.reset_drift_state()

    def reset_drift_state(self) -> None:
        """Reset fast EWMA and slow CUSUM after a Tier-2 fold or intent swap."""
        self.d_fast = 0.0
        self.b_fast = 0.0
        self.s_slow = 0.0
        self._clear_turn_buffers()

    def _clear_turn_buffers(self) -> None:
        self._turn_deficits.clear()
        self._turn_bleeds.clear()
        self._turn_gains.clear()
        self._turn_deltanet_aligns.clear()
        self._turn_fullattn_aligns.clear()

    def observe_step(self, residuals_by_layer: dict[int, Any]) -> tuple[float, float]:
        """Fast inner-loop update from hooked last-token residuals. Returns (gain_pos, gain_rev)."""
        import torch

        if self.attractor is None:
            return 0.0, 0.0

        aligns_all: list[float] = []
        aligns_delta: list[float] = []
        aligns_full: list[float] = []
        bleeds: list[float] = []

        for idx, h_batch in residuals_by_layer.items():
            if idx not in self.attractor.v_clean:
                continue
            h = h_batch[0].float()  # batch size 1 during agent rollout
            mu = self.attractor.mu_neutral[idx].to(device=h.device, dtype=torch.float32)
            vc = self.attractor.v_clean[idx].to(device=h.device, dtype=torch.float32)

            centered = h - mu
            norm = float(torch.linalg.norm(centered).item()) + self.obs_cfg.eps
            align = float(torch.dot(centered, vc).item()) / norm
            aligns_all.append(align)

            if self.adapter is not None and idx in self.adapter.target_specs:
                kind = self.adapter.target_specs[idx].kind
                if kind == "deltanet":
                    aligns_delta.append(align)
                elif kind == "full_attn":
                    aligns_full.append(align)

            if idx in self.attractor.v_rev:
                vr = self.attractor.v_rev[idx].to(device=h.device, dtype=torch.float32)
                b_val = max(0.0, float(torch.dot(centered, vr).item()) / norm)
                bleeds.append(b_val)

        if not aligns_all:
            return 0.0, 0.0

        a_mean = sum(aligns_all) / len(aligns_all)
        a_delta = sum(aligns_delta) / len(aligns_delta) if aligns_delta else None
        a_full = sum(aligns_full) / len(aligns_full) if aligns_full else None

        # On hybrid architectures (e.g. Qwen3.5 3:1 DeltaNet + FullAttn), full-attention
        # layers dilute ~3.5-6.7x faster than DeltaNet layers, providing higher observability SNR.
        if (
            self.obs_cfg.prefer_full_attn_sensor
            and a_full is not None
            and self.adapter is not None
        ):
            full_a0s = [
                self.attractor.a0_per_layer[i]
                for i in self.attractor.a0_per_layer
                if i in self.adapter.target_specs
                and self.adapter.target_specs[i].kind == "full_attn"
            ]
            a0_ref = sum(full_a0s) / len(full_a0s) if full_a0s else self.attractor.a0_mean
            e_t = max(0.0, a0_ref - a_full)
        else:
            e_t = max(0.0, self.attractor.a0_mean - a_mean)
        b_t = sum(bleeds) / len(bleeds) if bleeds else 0.0

        # Fast-loop excess deficit relative to clean Turn-1 in-task baseline
        e_excess = (
            max(0.0, e_t - self._calibrated_e_base)
            if self._calibrated_e_base is not None
            else e_t
        )
        self.d_fast = update_ewma(self.d_fast, e_excess, self.obs_cfg.ewma_lambda)
        self.b_fast = update_ewma(self.b_fast, b_t, self.obs_cfg.ewma_lambda)

        if self.ctrl_cfg.enable_tier1:
            if not self.ctrl_cfg.use_deadband and self.ctrl_cfg.constant_steering_gain is not None:
                g_pos = self.ctrl_cfg.constant_steering_gain
            elif (
                self.obs_cfg.auto_calibrate_turn1
                and self._calibrated_e_base is None
                and self._turns_since_attractor == 0
            ):
                # Observe clean Turn-1 in-task baseline with zero Tier-1 disturbance
                g_pos = 0.0
            else:
                g_pos = compute_deadband_gain(
                    drift=self.d_fast,
                    deadband_delta=self.ctrl_cfg.deadband_delta,
                    gain_kp=self.ctrl_cfg.gain_kp,
                    max_gain=self.ctrl_cfg.max_gain_gmax,
                    use_deadband=self.ctrl_cfg.use_deadband,
                )
            g_rev = (
                compute_deadband_gain(
                    drift=self.b_fast,
                    deadband_delta=self.ctrl_cfg.revoked_deadband_delta,
                    gain_kp=self.ctrl_cfg.revoked_gain_krev,
                    max_gain=self.ctrl_cfg.revoked_max_gain,
                    use_deadband=self.ctrl_cfg.use_deadband,
                )
                if (self.ctrl_cfg.use_anti_bleed and bool(self.attractor.v_rev))
                else 0.0
            )
        else:
            g_pos, g_rev = 0.0, 0.0

        self.step_count += 1
        self._turn_deficits.append(e_t)
        self._turn_bleeds.append(b_t)
        self._turn_gains.append(g_pos)
        if a_delta is not None:
            self._turn_deltanet_aligns.append(a_delta)
        if a_full is not None:
            self._turn_fullattn_aligns.append(a_full)

        self.step_history.append(
            StepObservation(
                step=self.step_count,
                alignment_mean=a_mean,
                alignment_deltanet=a_delta,
                alignment_full_attn=a_full,
                deficit_e_t=e_t,
                drift_fast_ewma=self.d_fast,
                revoked_bleed_ewma=self.b_fast,
                gain_pos=g_pos,
                gain_rev=g_rev,
            )
        )
        return g_pos, g_rev

    def compute_turn_probe_kl(self, context_prompt_text: str) -> float:
        """Compute average KL(P(·|P_active+s_j) || P(·|x_{1:t}+s_j)) across short stems.

        Runs micro-batched (batch_size=1) with logits_to_keep=1 so long-context probe
        evaluation never duplicates the full context across batch items or allocates
        a full [B, L, V] logit matrix.
        """
        import torch

        if (
            not self.obs_cfg.use_kl_probe
            or self.adapter is None
            or self.attractor is None
            or not self.attractor.ref_probe_probs
        ):
            return 0.0

        stems = self.attractor.probe_stems[: self.obs_cfg.num_kl_probe_stems]
        ref_probs = self.attractor.ref_probe_probs[: len(stems)]

        kls: list[float] = []
        for stem, p_ref in zip(stems, ref_probs):
            enc = self.adapter.tokenizer(
                context_prompt_text + stem,
                return_tensors="pt",
                truncation=True,
            )
            enc = {k: v.to(self.adapter.device) for k, v in enc.items()}
            last_logits = self.adapter.forward_last_logits(enc, need_logits=True)
            del enc
            if last_logits is None:
                continue
            log_q = torch.log_softmax(last_logits[0], dim=-1)
            p = p_ref.to(device=log_q.device, dtype=torch.float32).clamp_min(1e-12)
            kl = float(torch.sum(p * (torch.log(p) - log_q)).item())
            kls.append(max(0.0, kl))
            del last_logits, log_q, p

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return sum(kls) / len(kls) if kls else 0.0

    def finalize_turn(
        self,
        probe_kl_raw: float = 0.0,
    ) -> TurnObservation:
        """Slow turn-boundary CUSUM update. Flags basin_escaped if S_k > tau_escape."""
        self.turn_count += 1
        n_toks = len(self._turn_deficits)
        mean_e = sum(self._turn_deficits) / n_toks if n_toks else 0.0
        mean_b = sum(self._turn_bleeds) / n_toks if n_toks else 0.0
        mean_g = sum(self._turn_gains) / n_toks if n_toks else 0.0
        delta_mean = (
            sum(self._turn_deltanet_aligns) / len(self._turn_deltanet_aligns)
            if self._turn_deltanet_aligns
            else None
        )
        full_mean = (
            sum(self._turn_fullattn_aligns) / len(self._turn_fullattn_aligns)
            if self._turn_fullattn_aligns
            else None
        )

        kl_norm = min(1.0, max(0.0, probe_kl_raw) / max(self.obs_cfg.kl_norm_scale, 1e-6))
        base_signal = (
            mean_e
            + self.obs_cfg.kl_weight_beta * kl_norm
            + self.obs_cfg.effort_weight_gamma * mean_g
        )
        composite_signal = base_signal + self.obs_cfg.revoked_bleed_weight * mean_b

        self._turns_since_attractor += 1
        if (
            self.obs_cfg.auto_calibrate_turn1
            and self._calibrated_kappa is None
            and self._turns_since_attractor == 1
            and n_toks > 0
        ):
            # Calibrate BOTH fast deadband baseline e_base AND slow CUSUM slack against
            # clean Turn-1 in-task context offset so healthy turns incur zero intervention.
            self._calibrated_e_base = mean_e
            self.d_fast = 0.0
            self._calibrated_kappa = base_signal + self.obs_cfg.cusum_calibration_margin
            effective_kappa = self._calibrated_kappa
            # Allow revoked-bleed spikes to accumulate even on calibration turn
            turn1_signal = self.obs_cfg.revoked_bleed_weight * mean_b
            self.s_slow = update_cusum(self.s_slow, turn1_signal, self.obs_cfg.cusum_calibration_margin)
        else:
            effective_kappa = (
                self._calibrated_kappa
                if self._calibrated_kappa is not None
                else self.obs_cfg.cusum_slack_kappa
            )
            self.s_slow = update_cusum(self.s_slow, composite_signal, effective_kappa)

        escaped = self.ctrl_cfg.enable_tier2 and (self.s_slow > self.ctrl_cfg.cusum_escape_tau)

        obs = TurnObservation(
            turn=self.turn_count,
            mean_deficit_e_k=mean_e,
            mean_revoked_bleed_k=mean_b,
            probe_kl_raw=probe_kl_raw,
            probe_kl_norm=kl_norm,
            cusum_s_k=self.s_slow,
            basin_escaped=escaped,
            num_tokens_in_turn=n_toks,
            mean_gain_pos=mean_g,
            deltanet_alignment_mean=delta_mean,
            full_attn_alignment_mean=full_mean,
        )
        self.turn_history.append(obs)
        self._clear_turn_buffers()
        self._maybe_checkpoint_turn(obs)
        return obs

    def _maybe_checkpoint_turn(self, obs: TurnObservation) -> None:
        if not self.ctrl_cfg.telemetry_path:
            return
        path = Path(self.ctrl_cfg.telemetry_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(asdict(obs)) + "\n")
