"""Prompting, constant-steering, and ablation controller presets."""

from __future__ import annotations

from dataclasses import replace
from typing import Optional

from gravitational_intent.config import AttractorConfig, ControllerConfig, ObserverConfig
from gravitational_intent.core.controller import GravitationalController, TurnResult
from gravitational_intent.models.adapter import BackboneAdapter


ABLATION_MODES: tuple[str, ...] = (
    "open_loop",
    "periodic_reinjection",
    "constant_steering",
    "tier1_only",
    "tier1_no_key_orth",
    "tier1_no_norm_preserve",
    "tier2_only",
    "full_no_antibleed",
    "full_gravitational",
)


def make_ablation_config(
    mode: str,
    base: Optional[ControllerConfig] = None,
    constant_gain: float = 0.14,
) -> ControllerConfig:
    """Return a ControllerConfig configured for any baseline or ablation in the paper."""
    cfg = replace(base) if base is not None else ControllerConfig()

    if mode == "open_loop":
        return replace(cfg, enable_tier1=False, enable_tier2=False)
    if mode == "periodic_reinjection":
        return replace(cfg, enable_tier1=False, enable_tier2=False)
    if mode == "constant_steering":
        return replace(
            cfg,
            enable_tier1=True,
            enable_tier2=False,
            use_deadband=False,
            use_key_orthogonal=False,
            use_norm_preserving=False,
            use_anti_bleed=False,
            scale_gain_by_sqrt_layers=False,
            constant_steering_gain=constant_gain,
        )
    if mode == "tier1_only":
        return replace(cfg, enable_tier1=True, enable_tier2=False)
    if mode == "tier1_no_key_orth":
        return replace(cfg, enable_tier1=True, enable_tier2=False, use_key_orthogonal=False)
    if mode == "tier1_no_norm_preserve":
        return replace(cfg, enable_tier1=True, enable_tier2=False, use_norm_preserving=False)
    if mode == "tier2_only":
        return replace(cfg, enable_tier1=False, enable_tier2=True)
    if mode == "full_no_antibleed":
        return replace(cfg, enable_tier1=True, enable_tier2=True, use_anti_bleed=False)
    if mode == "full_gravitational":
        return replace(
            cfg,
            enable_tier1=True,
            enable_tier2=True,
            use_deadband=True,
            use_key_orthogonal=True,
            use_norm_preserving=True,
            use_anti_bleed=True,
        )
    raise ValueError(f"Unknown ablation mode {mode!r}. Expected one of {ABLATION_MODES}.")


class PeriodicReinjectionController(GravitationalController):
    """Baseline that periodically re-injects the active intent prompt every N turns."""

    def __init__(
        self,
        adapter: BackboneAdapter,
        reinject_every_n_turns: int = 5,
        attractor_config: Optional[AttractorConfig] = None,
        observer_config: Optional[ObserverConfig] = None,
        controller_config: Optional[ControllerConfig] = None,
        initial_intent: Optional[str] = None,
    ) -> None:
        cfg = make_ablation_config("periodic_reinjection", base=controller_config)
        super().__init__(
            adapter=adapter,
            attractor_config=attractor_config,
            observer_config=observer_config,
            controller_config=cfg,
            initial_intent=initial_intent,
        )
        self.reinject_every_n_turns = max(1, reinject_every_n_turns)
        self._gen_turn_counter = 0

    def generate_turn(
        self,
        max_new_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
    ) -> TurnResult:
        self._gen_turn_counter += 1
        if (
            self._gen_turn_counter > 1
            and (self._gen_turn_counter - 1) % self.reinject_every_n_turns == 0
        ):
            reminder = (
                "[INTENT REMINDER — FOLLOW STRICTLY]\n"
                + self.ledger.render_active_prompt()
            )
            self.messages.append({"role": "user", "content": reminder})
        return super().generate_turn(max_new_tokens=max_new_tokens, temperature=temperature)
