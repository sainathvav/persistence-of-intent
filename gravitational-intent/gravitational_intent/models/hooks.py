"""PyTorch forward hooks for live residual observation and Tier-1 gravitational steering."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from gravitational_intent.config import ControllerConfig
from gravitational_intent.models.adapter import BackboneAdapter


def apply_norm_preserving_steering(
    h: Any,
    v_pos: Any,
    gain_pos: float,
    v_rev: Optional[Any] = None,
    gain_rev: float = 0.0,
    norm_preserving: bool = True,
    key_basis: Optional[Any] = None,
    eps: float = 1e-8,
) -> Any:
    """Apply norm-preserving spherical steering along v_pos (and optionally against v_rev).

    When ``key_basis`` (orthonormal columns Q_K spanning row(W_K^(l+1))) is supplied
    alongside key-orthogonal directions v_pos, v_rev in ker(W_K^(l+1)), we decompose
    h = h_K + h_perp (with h_K = Q_K Q_K^T h) and perform spherical norm-preserving
    rotation strictly inside ker(W_K^(l+1)). By Pythagoras, this guarantees BOTH:
      1. Exact norm preservation: ||h_tilde||_2 == ||h||_2
      2. Exact zero downstream key perturbation: W_K^(l+1) (h_tilde - h) == 0 identically.

    Args:
        h: Residual tensor of shape [..., d].
        v_pos: Unit steering direction [d] for active intent.
        gain_pos: Non-negative scalar gain g_t.
        v_rev: Optional unit direction [d] for revoked constraint (anti-bleed).
        gain_rev: Non-negative scalar anti-bleed gain g_{t,rev}.
        norm_preserving: If True, rescales steered component back to exact original L2 norm.
        key_basis: Optional orthonormal matrix Q_K [d, r_k] for exact nullspace steering.
    """
    import torch

    if gain_pos <= 0.0 and gain_rev <= 0.0:
        return h

    orig_dtype = h.dtype
    h_f = h.to(torch.float32)

    if key_basis is not None and key_basis.shape[1] > 0:
        q = key_basis.to(device=h_f.device, dtype=torch.float32)
        h_k = (h_f @ q) @ q.T
        h_work = h_f - h_k
    else:
        h_k = None
        h_work = h_f

    work_norm = torch.linalg.norm(h_work, dim=-1, keepdim=True).clamp_min(eps)

    delta = torch.zeros_like(h_work)
    if gain_pos > 0.0 and v_pos is not None:
        vp = v_pos.to(device=h_f.device, dtype=torch.float32)
        delta = delta + (gain_pos * work_norm) * vp
    if gain_rev > 0.0 and v_rev is not None:
        vr = v_rev.to(device=h_f.device, dtype=torch.float32)
        delta = delta - (gain_rev * work_norm) * vr

    h_prime = h_work + delta
    if norm_preserving:
        hp_norm = torch.linalg.norm(h_prime, dim=-1, keepdim=True).clamp_min(eps)
        h_work_tilde = h_prime * (work_norm / hp_norm)
    else:
        h_work_tilde = h_prime

    h_tilde = (h_k + h_work_tilde) if h_k is not None else h_work_tilde
    return h_tilde.to(orig_dtype)


@dataclass
class SteeringState:
    """Mutable per-step steering instructions read by active forward hooks."""

    active: bool = False
    capture_only: bool = False
    # Steering vectors keyed by layer index: [d] unit tensors
    v_steer_pos: dict[int, Any] = field(default_factory=dict)
    v_steer_rev: dict[int, Any] = field(default_factory=dict)
    # Current scalar gains updated by the fast observer before each decoding step
    gain_pos: float = 0.0
    gain_rev: float = 0.0
    # Captured last-token residuals for the latest forward pass (layer_idx -> [batch, d] float32)
    last_residuals: dict[int, Any] = field(default_factory=dict)


class GravitationalHookManager:
    """Manages decode-only residual observation and Tier-1 steering hooks on target layers."""

    def __init__(
        self,
        adapter: BackboneAdapter,
        controller_config: ControllerConfig,
        on_step_residuals: Optional[Callable[[dict[int, Any]], tuple[float, float]]] = None,
    ) -> None:
        self.adapter = adapter
        self.controller_config = controller_config
        self.on_step_residuals = on_step_residuals
        self.state = SteeringState()
        self._handles: list[Any] = []
        self._last_layer_idx = (
            max(adapter.target_layer_indices) if adapter.target_layer_indices else -1
        )

    def attach(self) -> None:
        """Register PyTorch forward hooks on all target decoder blocks."""
        self.detach()
        for idx in self.adapter.target_layer_indices:
            module = self.adapter.target_specs[idx].module
            handle = module.register_forward_hook(self._make_hook(idx))
            self._handles.append(handle)

    def detach(self) -> None:
        """Remove all active hooks cleanly."""
        for h in self._handles:
            try:
                h.remove()
            except Exception:
                pass
        self._handles.clear()

    def __enter__(self) -> "GravitationalHookManager":
        self.attach()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.detach()

    def set_steering_vectors(
        self,
        v_pos: dict[int, Any],
        v_rev: Optional[dict[int, Any]] = None,
    ) -> None:
        """Install (optionally key-orthogonalized) steering directions per layer."""
        pos_map: dict[int, Any] = {}
        rev_map: dict[int, Any] = {}
        for idx, vec in v_pos.items():
            if self.controller_config.use_key_orthogonal:
                pos_map[idx] = self.adapter.project_key_orthogonal(idx, vec)
            else:
                pos_map[idx] = vec
        if v_rev:
            for idx, vec in v_rev.items():
                if self.controller_config.use_key_orthogonal:
                    rev_map[idx] = self.adapter.project_key_orthogonal(idx, vec)
                else:
                    rev_map[idx] = vec
        self.state.v_steer_pos = pos_map
        self.state.v_steer_rev = rev_map

    def _make_hook(self, layer_idx: int) -> Callable[[Any, Any, Any], Any]:
        def hook_fn(_module: Any, _inputs: Any, output: Any) -> Any:
            if not self.state.active and not self.state.capture_only:
                return output

            is_tuple = isinstance(output, tuple)
            hidden = output[0] if is_tuple else output
            if hidden is None or hidden.ndim != 3:
                return output

            # Capture the final token residual for observation / attractor extraction
            last_tok = hidden[:, -1, :].detach().to(hidden.device).float()
            self.state.last_residuals[layer_idx] = last_tok

            if self.state.capture_only or not self.state.active:
                return output

            # Safeguard: only apply Tier-1 steering during active single-token decoding
            # (seq_len == 1), never while prefilling untrusted tool observations.
            is_decode_step = hidden.shape[1] == 1
            if is_decode_step and self.controller_config.enable_tier1:
                gain_pos = self.state.gain_pos
                gain_rev = (
                    self.state.gain_rev if self.controller_config.use_anti_bleed else 0.0
                )
                if not self.controller_config.use_deadband:
                    if self.controller_config.constant_steering_gain is not None:
                        gain_pos = self.controller_config.constant_steering_gain

                v_pos = self.state.v_steer_pos.get(layer_idx)
                v_rev = self.state.v_steer_rev.get(layer_idx)
                if (gain_pos > 0.0 and v_pos is not None) or (
                    gain_rev > 0.0 and v_rev is not None
                ):
                    if self.controller_config.scale_gain_by_sqrt_layers:
                        n_layers = max(1, len(self.adapter.target_layer_indices))
                        layer_scale = n_layers ** -0.5
                    else:
                        layer_scale = 1.0
                    spec = self.adapter.target_specs.get(layer_idx)
                    key_basis = (
                        spec.downstream_key_basis
                        if (self.controller_config.use_key_orthogonal and spec is not None)
                        else None
                    )
                    steered = apply_norm_preserving_steering(
                        hidden,
                        v_pos=v_pos,
                        gain_pos=gain_pos * layer_scale,
                        v_rev=v_rev,
                        gain_rev=gain_rev * layer_scale,
                        norm_preserving=self.controller_config.use_norm_preserving,
                        key_basis=key_basis,
                    )
                    if is_tuple:
                        output = (steered,) + output[1:]
                    else:
                        output = steered

            # Once the last target layer finishes on a decode step, update fast observer
            # to compute the restoring gain for the NEXT token.
            if (
                is_decode_step
                and layer_idx == self._last_layer_idx
                and self.on_step_residuals is not None
            ):
                next_g_pos, next_g_rev = self.on_step_residuals(self.state.last_residuals)
                self.state.gain_pos = next_g_pos
                self.state.gain_rev = next_g_rev

            return output

        return hook_fn
