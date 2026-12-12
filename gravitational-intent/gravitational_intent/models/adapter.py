"""Unified architecture adapter for Qwen3.5 (hybrid DeltaNet + FullAttn), Gemma 4, and CausalLMs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, Optional, Sequence

from gravitational_intent.config import ModelConfig


LayerKind = Literal["deltanet", "full_attn", "unknown"]


@dataclass
class LayerSpec:
    """Metadata for a single decoder block in the text backbone."""

    index: int
    kind: LayerKind
    module: Any
    downstream_key_basis: Optional[Any] = None  # torch.Tensor [d, r_k], orthonormal columns
    key_subspace_rank: int = 0
    hidden_size: int = 0


def _locate_decoder_layers(model: Any) -> Sequence[Any]:
    """Find the ModuleList of text decoder blocks across multimodal & causal architectures."""
    candidate_paths = (
        ("model", "language_model", "layers"),       # Qwen3_5ForConditionalGeneration / Gemma4
        ("language_model", "model", "layers"),       # Alternative VLM wrapper
        ("language_model", "layers"),                # Direct language_model
        ("model", "layers"),                         # Standard Qwen2/Qwen3/Llama/Gemma CausalLM
        ("transformer", "h"),                        # GPT-style
        ("layers",),                                 # Mock or bare backbone
    )
    for path in candidate_paths:
        obj = model
        ok = True
        for attr in path:
            if hasattr(obj, attr):
                obj = getattr(obj, attr)
            else:
                ok = False
                break
        if ok and obj is not None and hasattr(obj, "__len__") and len(obj) > 0:
            return obj
    raise ValueError(
        "Could not locate decoder layers on model. Checked paths: "
        + ", ".join(".".join(p) for p in candidate_paths)
    )


def _get_text_config(model: Any) -> Any:
    cfg = getattr(model, "config", None)
    if cfg is not None and hasattr(cfg, "text_config") and cfg.text_config is not None:
        return cfg.text_config
    return cfg


def _fold_system_into_first_user(messages: list[dict[str, str]]) -> list[dict[str, str]]:
    """Fallback for chat templates that disallow a standalone 'system' role."""
    if not messages or messages[0].get("role") != "system":
        return messages
    sys_text = messages[0].get("content", "")
    rest = [dict(m) for m in messages[1:]]
    if rest and rest[0].get("role") == "user":
        rest[0]["content"] = f"[SYSTEM INSTRUCTIONS]\n{sys_text}\n\n{rest[0]['content']}"
        return rest
    return [{"role": "user", "content": f"[SYSTEM INSTRUCTIONS]\n{sys_text}"}, *rest]


def _classify_layer(layer: Any, layer_idx: int, text_config: Any) -> LayerKind:
    """Classify decoder layer as 'deltanet' (linear attention) or 'full_attn'."""
    block_type = getattr(layer, "block_type", None)
    if isinstance(block_type, str):
        if "linear" in block_type or "delta" in block_type or "mamba" in block_type:
            return "deltanet"
        if "full" in block_type or "attention" in block_type:
            return "full_attn"

    layer_types = getattr(text_config, "layer_types", None)
    if isinstance(layer_types, (list, tuple)) and layer_idx < len(layer_types):
        lt = str(layer_types[layer_idx]).lower()
        if "linear" in lt or "delta" in lt:
            return "deltanet"
        if "full" in lt or "sliding" in lt or "attention" in lt:
            return "full_attn"

    if hasattr(layer, "linear_attn"):
        return "deltanet"
    if hasattr(layer, "self_attn"):
        return "full_attn"
    return "unknown"


def _extract_weight_float32(linear_module: Any) -> Optional[Any]:
    """Safely extract float32 2D weight matrix [out, in] from dense or quantized Linear."""
    import torch

    if linear_module is None or not hasattr(linear_module, "weight"):
        return None
    w = linear_module.weight
    # Handle bitsandbytes 4-bit / 8-bit quantized weights cleanly if present
    if hasattr(w, "quant_state"):
        try:
            import bitsandbytes.functional as bnb_F  # type: ignore

            return bnb_F.dequantize_4bit(w.data, w.quant_state).detach().to(torch.float32)
        except Exception:
            pass
    if hasattr(w, "CB") and hasattr(w, "SCB"):
        try:
            # 8-bit int8 matrix: weight ~= CB * SCB / 127
            return (w.CB.float() * (w.SCB.float().unsqueeze(1) / 127.0)).detach()
        except Exception:
            pass
    return w.detach().to(torch.float32)


def _extract_key_projection_matrix(layer: Any, kind: LayerKind) -> Optional[Any]:
    """Extract the key projection matrix W_K [d_k, d] of a decoder layer."""
    if kind == "full_attn" and hasattr(layer, "self_attn"):
        attn = layer.self_attn
        if hasattr(attn, "k_proj"):
            return _extract_weight_float32(attn.k_proj)
        if hasattr(attn, "qkv_proj"):
            w = _extract_weight_float32(attn.qkv_proj)
            if w is not None:
                return w

    if kind == "deltanet" and hasattr(layer, "linear_attn"):
        la = layer.linear_attn
        if hasattr(la, "k_proj"):
            return _extract_weight_float32(la.k_proj)
        if hasattr(la, "in_proj_qkv"):
            w = _extract_weight_float32(la.in_proj_qkv)
            if w is not None:
                # Qwen3_5GatedDeltaNet concatenates [Q, K, V]; slice K if dims are exposed
                key_dim = getattr(la, "key_dim", None)
                if key_dim is None:
                    n_k = getattr(la, "num_k_heads", None)
                    d_k = getattr(la, "head_k_dim", None)
                    if n_k is not None and d_k is not None:
                        key_dim = int(n_k) * int(d_k)
                if key_dim is not None and 2 * key_dim <= w.shape[0]:
                    return w[key_dim : 2 * key_dim, :]
                return w
    return None


def compute_row_space_basis(
    weight_matrix: Any,
    energy_threshold: float = 0.90,
    max_rank_ratio: float = 0.50,
) -> Any:
    """Compute orthonormal basis Q_K [d, r_k] for row space of W_K [d_k, d].

    For GQA full-attention layers where d_k <= max_rank_ratio * d, keeps the exact
    full row space (all d_k singular vectors) so W_K @ Pi_ker(W_K) = 0 identically.
    When W_K is high-rank (e.g., fused linear-attention projections), caps rank to
    preserve at least (1 - max_rank_ratio) of the residual space for steering.
    """
    import torch

    if weight_matrix.ndim != 2:
        raise ValueError(f"Expected 2D weight matrix, got shape {tuple(weight_matrix.shape)}")
    d_k, d = weight_matrix.shape
    # Thin SVD: W_K = U S Vh, rows spanned by rows of Vh -> columns of Vh.T
    _, s, vh = torch.linalg.svd(weight_matrix.to(torch.float32), full_matrices=False)

    # Filter numerically zero singular values
    tol = float(s[0].item()) * max(d_k, d) * 1e-6 if s.numel() > 0 else 0.0
    effective_rank = int((s > tol).sum().item())
    if effective_rank == 0:
        return torch.zeros((d, 0), dtype=torch.float32, device=weight_matrix.device)

    max_allowed = max(1, int(d * max_rank_ratio))
    if effective_rank <= max_allowed:
        r_k = effective_rank
    else:
        energy = torch.cumsum(s[:effective_rank] ** 2, dim=0)
        total = float(energy[-1].item()) + 1e-12
        idx = int(torch.searchsorted(energy / total, torch.tensor(energy_threshold, device=s.device)).item()) + 1
        r_k = min(idx, max_allowed)

    basis = vh[:r_k, :].T.contiguous()  # [d, r_k]
    return basis


class BackboneAdapter:
    """Wraps any open-weight HF model (Qwen3.5, Gemma 4, CausalLM, or mock) cleanly."""

    def __init__(
        self,
        model: Any,
        tokenizer_or_processor: Any,
        config: ModelConfig,
    ) -> None:
        self.model = model
        self.tokenizer_or_processor = tokenizer_or_processor
        self.tokenizer = getattr(tokenizer_or_processor, "tokenizer", tokenizer_or_processor)
        self.config = config
        self.text_config = _get_text_config(model)
        self.layers = _locate_decoder_layers(model)
        self.num_layers = len(self.layers)
        self.hidden_size = int(getattr(self.text_config, "hidden_size", 0))

        # Classify every decoder block
        self.all_layer_specs: list[LayerSpec] = []
        for idx, mod in enumerate(self.layers):
            kind = _classify_layer(mod, idx, self.text_config)
            self.all_layer_specs.append(
                LayerSpec(index=idx, kind=kind, module=mod, hidden_size=self.hidden_size)
            )

        # Resolve target hooked layers
        if config.layer_indices is not None:
            self.target_layer_indices = sorted(
                i for i in config.layer_indices if 0 <= i < self.num_layers
            )
        else:
            lo = int(round(config.layer_depth_range[0] * self.num_layers))
            hi = int(round(config.layer_depth_range[1] * self.num_layers))
            lo = max(0, min(lo, self.num_layers - 1))
            hi = max(lo + 1, min(hi, self.num_layers))
            self.target_layer_indices = list(range(lo, hi))

        self.target_specs: dict[int, LayerSpec] = {
            idx: self.all_layer_specs[idx] for idx in self.target_layer_indices
        }
        self._key_bases_built = False

    @classmethod
    def from_pretrained(cls, config: ModelConfig) -> "BackboneAdapter":
        """Load Qwen3.5, Gemma 4, or standard CausalLM from Hugging Face."""
        import torch
        from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

        dtype_map = {
            "bfloat16": torch.bfloat16,
            "float16": torch.float16,
            "float32": torch.float32,
        }
        torch_dtype = dtype_map[config.dtype]

        hf_cfg = AutoConfig.from_pretrained(
            config.model_id, trust_remote_code=config.trust_remote_code
        )
        kwargs: dict[str, Any] = {
            "torch_dtype": torch_dtype,
            "device_map": config.device_map,
            "trust_remote_code": config.trust_remote_code,
        }
        if config.load_in_4bit or config.load_in_8bit:
            from transformers import BitsAndBytesConfig

            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=config.load_in_4bit,
                load_in_8bit=config.load_in_8bit,
                bnb_4bit_compute_dtype=torch_dtype,
                bnb_4bit_quant_type="nf4",
            )

        # Multimodal architectures (Qwen3.5, Gemma 4) use AutoModelForMultimodalLM / AutoModelForImageTextToText
        architectures = getattr(hf_cfg, "architectures", None) or []
        is_vlm = any(
            tag in a for a in architectures for tag in ("ConditionalGeneration", "Multimodal")
        )
        if is_vlm:
            import transformers

            loaded = None
            for cls_name in ("AutoModelForMultimodalLM", "AutoModelForImageTextToText"):
                loader_cls = getattr(transformers, cls_name, None)
                if loader_cls is None:
                    continue
                try:
                    loaded = loader_cls.from_pretrained(config.model_id, **kwargs)
                    break
                except Exception:
                    continue
            model = (
                loaded
                if loaded is not None
                else AutoModelForCausalLM.from_pretrained(config.model_id, **kwargs)
            )
        else:
            model = AutoModelForCausalLM.from_pretrained(config.model_id, **kwargs)

        model.eval()
        tokenizer = AutoTokenizer.from_pretrained(
            config.model_id, trust_remote_code=config.trust_remote_code
        )
        if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
            tokenizer.pad_token = tokenizer.eos_token
        tokenizer.padding_side = "left"

        adapter = cls(model=model, tokenizer_or_processor=tokenizer, config=config)
        adapter.build_key_orthogonal_bases()
        return adapter

    @property
    def device(self) -> Any:
        try:
            return next(self.model.parameters()).device
        except StopIteration:
            return "cpu"

    def build_key_orthogonal_bases(self) -> None:
        """Precompute & cache downstream W_K^(l+1) orthonormal bases once per target layer."""
        for idx in self.target_layer_indices:
            spec = self.target_specs[idx]
            next_idx = idx + 1
            if next_idx >= self.num_layers:
                spec.downstream_key_basis = None
                spec.key_subspace_rank = 0
                continue
            next_spec = self.all_layer_specs[next_idx]
            w_k = _extract_key_projection_matrix(next_spec.module, next_spec.kind)
            if w_k is None:
                spec.downstream_key_basis = None
                spec.key_subspace_rank = 0
                continue
            basis = compute_row_space_basis(
                w_k,
                energy_threshold=self.config.key_proj_energy_threshold,
            )
            spec.downstream_key_basis = basis.to(self.device)
            spec.key_subspace_rank = int(basis.shape[1])
            spec.hidden_size = int(basis.shape[0])
        self._key_bases_built = True

    def project_key_orthogonal(self, layer_idx: int, vec: Any) -> Any:
        """Project vector into ker(W_K^(l+1)) and renormalize to unit L2 norm."""
        import torch

        v = vec.to(torch.float32)
        spec = self.target_specs.get(layer_idx)
        if spec is not None and spec.downstream_key_basis is not None and spec.key_subspace_rank > 0:
            q = spec.downstream_key_basis.to(device=v.device, dtype=torch.float32)
            v = v - q @ (q.T @ v)
        norm = torch.linalg.norm(v)
        if float(norm.item()) < 1e-12:
            return vec / (torch.linalg.norm(vec) + 1e-8)
        return v / norm

    def format_chat(
        self,
        messages: list[dict[str, str]],
        add_generation_prompt: bool = True,
    ) -> str:
        """Format messages with the model's chat template (with system-role & thinking fallbacks)."""
        if hasattr(self.tokenizer, "apply_chat_template") and getattr(
            self.tokenizer, "chat_template", None
        ):
            kwargs: dict[str, Any] = {
                "tokenize": False,
                "add_generation_prompt": add_generation_prompt,
            }
            for candidate_msgs in (messages, _fold_system_into_first_user(messages)):
                try:
                    return self.tokenizer.apply_chat_template(
                        candidate_msgs,
                        enable_thinking=self.config.enable_thinking,
                        **kwargs,
                    )
                except TypeError:
                    try:
                        return self.tokenizer.apply_chat_template(candidate_msgs, **kwargs)
                    except Exception:
                        continue
                except Exception:
                    continue

        # Fallback for mock or non-chat tokenizers
        parts = [f"<{m['role']}>: {m['content']}" for m in messages]
        if add_generation_prompt:
            parts.append("<assistant>:")
        return "\n".join(parts)

    def forward_last_logits(
        self,
        enc: dict[str, Any],
        need_logits: bool = True,
    ) -> Optional[Any]:
        """Memory-safe forward pass requesting only the last-token logits (logits_to_keep=1).

        Avoids materializing the massive [B, L, V] logit tensor (e.g., >8 GiB on Qwen3.5's
        248K vocab at L=4K, B=4) when only the final token distribution or hooked residuals
        are needed.
        """
        import torch

        with torch.no_grad():
            try:
                out = self.model(**enc, use_cache=False, logits_to_keep=1)
            except TypeError:
                out = self.model(**enc, use_cache=False)

            if not need_logits or not hasattr(out, "logits") or out.logits is None:
                del out
                return None
            last_logits = out.logits[:, -1, :].detach().float()
            del out
            return last_logits

    def layer_summary(self) -> dict[str, Any]:
        """Diagnostic summary of layer taxonomy and key-orthogonal nullspace fractions."""
        counts: dict[str, int] = {"deltanet": 0, "full_attn": 0, "unknown": 0}
        for s in self.all_layer_specs:
            counts[s.kind] = counts.get(s.kind, 0) + 1
        target_details = []
        for idx in self.target_layer_indices:
            s = self.target_specs[idx]
            null_frac = (
                1.0 - (s.key_subspace_rank / s.hidden_size)
                if s.hidden_size > 0 and s.key_subspace_rank > 0
                else 1.0
            )
            target_details.append(
                {
                    "layer": idx,
                    "kind": s.kind,
                    "downstream_key_rank": s.key_subspace_rank,
                    "nullspace_fraction": round(null_frac, 4),
                }
            )
        return {
            "model_id": self.config.model_id,
            "num_layers": self.num_layers,
            "hidden_size": self.hidden_size,
            "layer_counts": counts,
            "target_layers": target_details,
        }
