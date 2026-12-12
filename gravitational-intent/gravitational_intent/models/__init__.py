"""Model adapters and PyTorch forward hooks for Qwen3.5, Gemma 4, and standard CausalLMs."""

from gravitational_intent.models.adapter import BackboneAdapter, LayerSpec
from gravitational_intent.models.hooks import GravitationalHookManager, SteeringState

__all__ = [
    "BackboneAdapter",
    "GravitationalHookManager",
    "LayerSpec",
    "SteeringState",
]
