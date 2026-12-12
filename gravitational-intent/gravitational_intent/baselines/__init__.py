"""Baselines and ablation presets for Gravitational Intent States."""

from gravitational_intent.baselines.ephemeral_lora import EphemeralIntentLoRAController
from gravitational_intent.baselines.prompting import (
    ABLATION_MODES,
    PeriodicReinjectionController,
    make_ablation_config,
)

__all__ = [
    "ABLATION_MODES",
    "EphemeralIntentLoRAController",
    "PeriodicReinjectionController",
    "make_ablation_config",
]
