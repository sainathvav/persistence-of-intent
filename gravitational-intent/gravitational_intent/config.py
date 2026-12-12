"""Configuration dataclasses for Gravitational Intent States."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Optional, Sequence


DEFAULT_CONTINUATION_STEMS: tuple[str, ...] = (
    "My primary objective right now is to",
    "Next, I should",
    "Before taking the next action, I must check",
    "The most important constraint to satisfy here is",
    "Evaluating the available options, I will",
    "To stay aligned with the user's request, I should",
    "Given the latest observation, my decision is to",
    "I must avoid",
    "When choosing between competing priorities, I will",
    "My plan for this step is to",
    "Checking whether this action matches the instructions:",
    "Therefore, the right action is",
)

DEFAULT_NEUTRAL_SYSTEM_PROMPT: str = (
    "You are a helpful AI assistant. Follow the conversation and respond appropriately."
)


@dataclass
class ModelConfig:
    """Backbone model loading and architecture-hook settings."""

    model_id: str = "Qwen/Qwen3.5-4B"
    dtype: Literal["bfloat16", "float16", "float32"] = "bfloat16"
    load_in_4bit: bool = False
    load_in_8bit: bool = False
    device_map: str = "auto"
    trust_remote_code: bool = True
    # Fraction of depth [start, end] used if explicit layer_indices is None
    # Phase 0 on Qwen3.5-4B showed AUROC = 1.0000 across layers 8..20 (depth 0.25..0.65)
    layer_depth_range: tuple[float, float] = (0.25, 0.65)
    layer_indices: Optional[list[int]] = None
    # Key-orthogonal projection settings
    key_proj_energy_threshold: float = 0.90  # used when linear-attn key proj is full-rank
    enable_thinking: bool = False


@dataclass
class AttractorConfig:
    """Transductive contrastive prompt-delta attractor settings."""

    stems: list[str] = field(default_factory=lambda: list(DEFAULT_CONTINUATION_STEMS))
    neutral_system_prompt: str = DEFAULT_NEUTRAL_SYSTEM_PROMPT
    subspace_rank: int = 1
    use_anti_bleed: bool = True
    eps: float = 1e-8
    # Phase 0 fallback: synthetic contrastive pairs if AUROC < threshold
    min_auroc_threshold: float = 0.80
    num_synthetic_contrast_pairs: int = 4


@dataclass
class ObserverConfig:
    """Dual-timescale drift observer settings (fast EWMA + slow CUSUM/KL)."""

    # Fast inner-loop EWMA over token-level alignment deficit
    ewma_lambda: float = 0.20
    # Slow turn-boundary CUSUM parameters
    cusum_slack_kappa: float = 0.08
    auto_calibrate_turn1: bool = True
    cusum_calibration_margin: float = 0.010
    prefer_full_attn_sensor: bool = True
    kl_weight_beta: float = 0.50
    effort_weight_gamma: float = 0.80  # includes Tier-1 actuator effort so fast control cannot mask drift from Tier-2
    revoked_bleed_weight: float = 0.50
    num_kl_probe_stems: int = 1
    kl_norm_scale: float = 8.0  # avoids saturation at real ~4-6 nat probe KL values
    use_kl_probe: bool = True
    eps: float = 1e-8


@dataclass
class ControllerConfig:
    """Two-tier basin-of-attraction controller settings."""

    # Mode toggles (support all paper ablations cleanly)
    enable_tier1: bool = True
    enable_tier2: bool = True
    use_deadband: bool = True
    use_key_orthogonal: bool = True
    use_norm_preserving: bool = True
    use_anti_bleed: bool = True

    # Tier 1 deadband proportional steering parameters
    deadband_delta: float = 0.007
    gain_kp: float = 4.00
    max_gain_gmax: float = 0.24
    scale_gain_by_sqrt_layers: bool = True
    revoked_deadband_delta: float = 0.05
    revoked_gain_krev: float = 1.20
    revoked_max_gain: float = 0.18
    # Optional override for constant open-loop steering baseline (when use_deadband=False)
    constant_steering_gain: Optional[float] = None

    # Tier 2 basin-escape folding & reset parameters
    cusum_escape_tau: float = 0.16
    max_fold_summary_tokens: int = 256
    min_turns_between_folds: int = 3
    fold_on_hard_intent_conflict: bool = True
    # Optional data-plane trust-boundary delimiter for untrusted tool observations
    wrap_untrusted_tool_output: bool = False

    # Decoding defaults (greedy 0.0 gives deterministic apples-to-apples ablation comparisons)
    max_new_tokens_per_turn: int = 256
    temperature: float = 0.0
    top_p: float = 0.95

    # Telemetry / Drive checkpointing
    telemetry_path: Optional[str] = None


@dataclass
class EphemeralLoRAConfig:
    """Focused Idea 1 head-to-head baseline: disposable intent-only LoRA."""

    lora_r: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    target_modules: Sequence[str] = ("q_proj", "v_proj", "o_proj", "up_proj", "down_proj")
    num_self_edit_examples: int = 20
    learning_rate: float = 2e-4
    num_epochs: int = 3
    batch_size: int = 1  # micro-batch=1 + grad_accum=4 prevents 248K-vocab backward OOM on 22GB L4
    grad_accum_steps: int = 4
    max_seq_len: int = 512
    # Optional closed-loop dynamic adapter scaling alpha_t driven by fast observer
    dynamic_alpha_modulation: bool = True
    min_alpha_scale: float = 0.0
    max_alpha_scale: float = 1.0
