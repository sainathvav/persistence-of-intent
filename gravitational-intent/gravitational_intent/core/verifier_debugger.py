"""Verifier-Guided Gravitational Debugging (VGD) in ker(W_K).

Closes the control loop between a deterministic code verifier (AST + unit tests)
and residual-stream geometry strictly inside the downstream key nullspace
ker(W_K^(l+1)):

1. Online Execution-Contrastive Anti-Loop Repulsion:
   When candidate patch c_t fails verification, extracts its residual signature
   h_fail^(l)(c_t) contrasted against the clean/best reference state and inserts
   the key-nullspace projection into a bounded Gram-Schmidt repulsion bank
   V_fail^(l) subset ker(W_K^(l+1)). Stagnation or repeated failure signatures
   ramp repulsion gain; strict test progress decays/resets it.

2. Syntax-Token-Aware Steering Gate:
   Classifies vocabulary tokens into structural/syntax tokens (indentation,
   punctuation, brackets, quotes, keywords like def/class) vs. semantic logic
   tokens. Steering is gated off (gate=0) on structural tokens so strong
   repulsion never corrupts Python AST grammar.

3. Verifier-Driven Dead-Branch Context Folding:
   Tracks the best-known passing checkpoint (best_code, best_passed_tests) and
   a compact Failure Ledger. On regressions or stagnation loops, folds dead
   branches back to [Spec] + [Best Checkpoint] + [Compact Failure Ledger] +
   [Current Failing Trace] to eliminate failed-hypothesis self-conditioning.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import re
from typing import Any, Callable, Optional, Sequence


# Structural / syntax tokens where residual steering should be gated off
_PYTHON_STRUCTURAL_KEYWORDS = frozenset(
    {
        "def",
        "class",
        "import",
        "from",
        "as",
        "try",
        "except",
        "finally",
        "with",
        "pass",
        "lambda",
        "global",
        "nonlocal",
        "async",
        "await",
        "yield",
    }
)

_PURE_SYNTAX_RE = re.compile(r"^[\s\(\)\[\]\{\}:;,\.\'\"`#\\]+$")


def is_syntax_token_text(token_text: str) -> bool:
    """Return True if a decoded token piece is purely structural/syntax.

    Gating steering off on structural tokens prevents repulsion from nudging
    indentation, brackets, colons, quotes, or `def`/`class` headers off valid
    Python grammar while keeping full semantic repulsion active on identifiers,
    operators, expressions, and control-flow logic.
    """
    if not token_text:
        return True
    if _PURE_SYNTAX_RE.match(token_text):
        return True
    stripped = token_text.strip()
    if not stripped:
        return True
    if stripped in _PYTHON_STRUCTURAL_KEYWORDS:
        return True
    # Markdown code fence tokens
    if stripped.startswith("```"):
        return True
    return False


class SyntaxTokenGate:
    """O(1) per-decode-step vocabulary gate distinguishing syntax vs semantic tokens."""

    def __init__(self, tokenizer: Optional[Any] = None, enabled: bool = True) -> None:
        self.enabled = enabled
        self._syntax_ids: set[int] = set()
        if tokenizer is not None and enabled:
            self._build_vocab_mask(tokenizer)

    def _build_vocab_mask(self, tokenizer: Any) -> None:
        vocab_size = getattr(tokenizer, "vocab_size", 0) or 0
        try:
            vocab = tokenizer.get_vocab()
            for tok_str, tok_id in vocab.items():
                # Normalize common BPE/SentencePiece whitespace markers
                clean = (
                    tok_str.replace("Ġ", " ")
                    .replace("▁", " ")
                    .replace("Ċ", "\n")
                    .replace("ĉ", "\t")
                )
                if is_syntax_token_text(clean):
                    self._syntax_ids.add(int(tok_id))
        except Exception:
            for tid in range(min(vocab_size, 152064)):
                try:
                    piece = tokenizer.decode([tid])
                except Exception:
                    continue
                if is_syntax_token_text(piece):
                    self._syntax_ids.add(tid)

    def gate_multiplier(self, last_token_id: Optional[int]) -> float:
        """Return 0.0 for structural/syntax tokens and 1.0 for semantic tokens."""
        if not self.enabled or last_token_id is None:
            return 1.0
        return 0.0 if int(last_token_id) in self._syntax_ids else 1.0

    @property
    def num_syntax_tokens(self) -> int:
        return len(self._syntax_ids)


def pure_python_gram_schmidt_add(
    basis: list[list[float]],
    vec: Sequence[float],
    avoid_vec: Optional[Sequence[float]] = None,
    max_rank: int = 4,
    eps: float = 1e-8,
) -> list[list[float]]:
    """Pure-Python Gram-Schmidt insertion into a bounded orthonormal repulsion bank.

    Used both for local unit-testing without torch and as the reference math spec.
    """
    v = [float(x) for x in vec]
    if avoid_vec is not None:
        a_norm_sq = sum(x * x for x in avoid_vec)
        if a_norm_sq > eps * eps:
            dot = sum(x * y for x, y in zip(v, avoid_vec)) / a_norm_sq
            v = [x - dot * y for x, y in zip(v, avoid_vec)]

    # Keep only the most recent (max_rank - 1) vectors if bank is full
    working = [list(b) for b in basis[-(max_rank - 1) :]] if max_rank > 1 else []
    for b in working:
        dot = sum(x * y for x, y in zip(v, b))
        v = [x - dot * y for x, y in zip(v, b)]

    norm = math.sqrt(sum(x * x for x in v))
    if norm <= eps:
        return list(basis)
    unit_v = [x / norm for x in v]
    working.append(unit_v)
    return working


@dataclass
class VGDConfig:
    """Configuration for Verifier-Guided Gravitational Debugging."""

    mode: str = "vgd_full"
    # Mode presets:
    # - open_loop: standard iterative edit-test loop
    # - reflexion_summary: prompt-only verbal reflection + history
    # - dead_branch_fold_only: Tier-2 verifier rollback + failure ledger only
    # - repulsion_only: Tier-1 online ker(W_K) repulsion + syntax gate only
    # - vgd_full: Tier-1 repulsion + syntax gate + Tier-2 dead-branch folding
    # - unprojected_repulsion: ablation without ker(W_K) projection or syntax gate
    enable_repulsion: bool = True
    enable_syntax_gate: bool = True
    enable_dead_branch_fold: bool = True
    use_key_orthogonal: bool = True
    use_norm_preserving: bool = True
    # Repulsion bank & adaptive gain schedule
    max_repulsion_rank: int = 4
    base_repulsion_gain: float = 0.08
    stagnation_gain_step: float = 0.07
    max_repulsion_gain: float = 0.28
    recency_decay: float = 0.78
    # Spec attraction (gentle positive anchor in ker(W_K))
    spec_attraction_gain: float = 0.04
    scale_gain_by_sqrt_layers: bool = True
    # Dead-branch folding thresholds
    fold_on_regression: bool = True
    fold_stagnation_threshold: int = 1
    fold_token_budget: int = 6000
    max_failure_ledger_entries: int = 6
    # Generation settings
    max_new_tokens: int = 2048
    temperature: float = 0.0
    eps: float = 1e-8

    @classmethod
    def for_mode(cls, mode: str, **overrides: Any) -> "VGDConfig":
        presets: dict[str, dict[str, Any]] = {
            "open_loop": dict(
                enable_repulsion=False,
                enable_syntax_gate=False,
                enable_dead_branch_fold=False,
            ),
            "reflexion_summary": dict(
                enable_repulsion=False,
                enable_syntax_gate=False,
                enable_dead_branch_fold=False,
            ),
            "dead_branch_fold_only": dict(
                enable_repulsion=False,
                enable_syntax_gate=False,
                enable_dead_branch_fold=True,
            ),
            "repulsion_only": dict(
                enable_repulsion=True,
                enable_syntax_gate=True,
                enable_dead_branch_fold=False,
                use_key_orthogonal=True,
            ),
            "vgd_full": dict(
                enable_repulsion=True,
                enable_syntax_gate=True,
                enable_dead_branch_fold=True,
                use_key_orthogonal=True,
            ),
            "unprojected_repulsion": dict(
                enable_repulsion=True,
                enable_syntax_gate=False,
                enable_dead_branch_fold=False,
                use_key_orthogonal=False,
            ),
        }
        if mode not in presets:
            raise ValueError(f"Unknown VGD mode {mode!r}. Expected one of {sorted(presets)}")
        kw = dict(presets[mode])
        kw.update(overrides)
        return cls(mode=mode, **kw)


def apply_multi_vector_nullspace_steering(
    h: Any,
    v_pos: Optional[Any] = None,
    gain_pos: float = 0.0,
    v_repel_list: Sequence[Any] = (),
    repel_weights: Sequence[float] = (),
    gain_repel: float = 0.0,
    norm_preserving: bool = True,
    key_basis: Optional[Any] = None,
    eps: float = 1e-8,
) -> Any:
    """Norm-preserving spherical steering with multi-vector repulsion strictly in ker(W_K).

    Decomposes h = h_K + h_perp (with h_K = Q_K Q_K^T h) and applies:
        h'_perp = h_perp + ||h_perp|| * (g_pos * v_pos - g_rep * sum_j w_j * u_j)
        h~_perp = (||h_perp|| / ||h'_perp||) * h'_perp
        h~      = h_K + h~_perp

    Guarantees both exact L2 norm preservation (||h~||_2 == ||h||_2) and exact
    zero downstream key perturbation (W_K^(l+1)(h~ - h) == 0).
    """
    import torch

    has_pos = gain_pos > 0.0 and v_pos is not None
    has_rep = gain_repel > 0.0 and len(v_repel_list) > 0
    if not has_pos and not has_rep:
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

    if has_pos and v_pos is not None:
        vp = v_pos.to(device=h_f.device, dtype=torch.float32)
        delta = delta + (gain_pos * work_norm) * vp

    if has_rep:
        # Weighted unit-normalized combined repulsion direction in ker(W_K)
        comb = torch.zeros(h_f.shape[-1], device=h_f.device, dtype=torch.float32)
        for idx, u_vec in enumerate(v_repel_list):
            w = float(repel_weights[idx]) if idx < len(repel_weights) else 1.0
            comb = comb + w * u_vec.to(device=h_f.device, dtype=torch.float32)
        c_norm = torch.linalg.norm(comb)
        if float(c_norm.item()) > eps:
            comb_unit = comb / c_norm
            delta = delta - (gain_repel * work_norm) * comb_unit

    h_prime = h_work + delta
    if norm_preserving:
        hp_norm = torch.linalg.norm(h_prime, dim=-1, keepdim=True).clamp_min(eps)
        h_work_tilde = h_prime * (work_norm / hp_norm)
    else:
        h_work_tilde = h_prime

    h_tilde = (h_k + h_work_tilde) if h_k is not None else h_work_tilde
    return h_tilde.to(orig_dtype)


class NullspaceRepulsionBank:
    """Per-layer bounded Gram-Schmidt bank of failed-hypothesis directions in ker(W_K)."""

    def __init__(self, config: VGDConfig, adapter: Optional[Any] = None) -> None:
        self.config = config
        self.adapter = adapter
        # layer_idx -> list of unit float32 tensors [d]
        self._bank: dict[int, list[Any]] = {}
        # layer_idx -> unit spec direction [d] (kept orthogonal to repulsion)
        self.v_spec: dict[int, Any] = {}
        self.stagnation_count: int = 0
        self.seen_signatures: set[str] = set()

    def set_spec_attractor(self, v_spec: dict[int, Any]) -> None:
        """Install optional spec-attraction directions (projected to ker(W_K) if enabled)."""
        out: dict[int, Any] = {}
        for idx, vec in v_spec.items():
            if self.config.use_key_orthogonal and self.adapter is not None:
                out[idx] = self.adapter.project_key_orthogonal(idx, vec)
            else:
                out[idx] = vec
        self.v_spec = out

    def update_from_verifier(
        self,
        passed_count: int,
        best_passed_before: int,
        failure_signature: str,
        failed_residuals: Optional[dict[int, Any]] = None,
        ref_residuals: Optional[dict[int, Any]] = None,
    ) -> dict[str, Any]:
        """Update stagnation state & repulsion bank from a deterministic verifier outcome."""
        made_progress = passed_count > best_passed_before
        repeated_sig = bool(failure_signature) and (failure_signature in self.seen_signatures)
        if failure_signature:
            self.seen_signatures.add(failure_signature)

        if made_progress:
            # Strict progress: cool down repulsion so we don't destabilize a winning path
            self.stagnation_count = max(0, self.stagnation_count - 1)
        else:
            # No progress or regression: ramp stagnation (extra bump on exact repeat)
            self.stagnation_count += 2 if repeated_sig else 1
            if failed_residuals and self.config.enable_repulsion:
                self._insert_failure_residuals(failed_residuals, ref_residuals)

        gain = self.current_repulsion_gain()
        return {
            "made_progress": made_progress,
            "repeated_signature": repeated_sig,
            "stagnation_count": self.stagnation_count,
            "repulsion_gain": gain,
            "bank_rank": self.current_rank(),
        }

    def _insert_failure_residuals(
        self,
        failed_residuals: dict[int, Any],
        ref_residuals: Optional[dict[int, Any]],
    ) -> None:
        import torch

        eps = self.config.eps
        max_rank = max(1, self.config.max_repulsion_rank)

        for idx, h_fail in failed_residuals.items():
            vec = h_fail.detach().float()
            if vec.ndim > 1:
                vec = vec.mean(dim=0)
            if ref_residuals is not None and idx in ref_residuals:
                ref = ref_residuals[idx].detach().float().to(vec.device)
                if ref.ndim > 1:
                    ref = ref.mean(dim=0)
                vec = vec - ref

            # Project strictly into ker(W_K^(l+1)) if enabled
            if self.config.use_key_orthogonal and self.adapter is not None:
                vec = self.adapter.project_key_orthogonal(idx, vec)

            # Orthogonalize against spec attractor so repulsion never fights invariants
            if idx in self.v_spec:
                vs = self.v_spec[idx].to(device=vec.device, dtype=torch.float32)
                vec = vec - torch.dot(vec, vs) * vs

            existing = self._bank.get(idx, [])
            working = list(existing[-(max_rank - 1) :]) if max_rank > 1 else []
            for b in working:
                b_d = b.to(device=vec.device, dtype=torch.float32)
                vec = vec - torch.dot(vec, b_d) * b_d

            norm = torch.linalg.norm(vec)
            if float(norm.item()) > eps:
                working.append((vec / norm).detach())
                self._bank[idx] = working

    def current_repulsion_gain(self) -> float:
        if not self.config.enable_repulsion or self.stagnation_count <= 0:
            return 0.0
        g = (
            self.config.base_repulsion_gain
            + self.config.stagnation_gain_step * (self.stagnation_count - 1)
        )
        return min(self.config.max_repulsion_gain, max(0.0, g))

    def current_rank(self) -> int:
        if not self.bank_layers():
            return 0
        return max(len(v) for v in self._bank.values())

    def bank_layers(self) -> list[int]:
        return sorted(self._bank.keys())

    def vectors_and_weights(self, layer_idx: int) -> tuple[list[Any], list[float]]:
        vecs = self._bank.get(layer_idx, [])
        if not vecs:
            return [], []
        n = len(vecs)
        decay = self.config.recency_decay
        # Most recent failure gets weight 1.0; older failures decay geometrically
        weights = [decay ** (n - 1 - i) for i in range(n)]
        return vecs, weights


@dataclass
class FailureLedgerEntry:
    turn: int
    passed_count: int
    total_tests: int
    failed_tests: list[str]
    short_diagnosis: str
    signature: str


class DeadBranchContextFolder:
    """Verifier-driven state checkpointer and dead-branch context folder."""

    def __init__(
        self,
        system_prompt: str,
        task_prompt: str,
        initial_code: str,
        config: VGDConfig,
    ) -> None:
        self.system_prompt = system_prompt
        self.task_prompt = task_prompt
        self.config = config
        self.best_code: str = initial_code
        self.best_passed_count: int = -1
        self.best_passed_tests: list[str] = []
        self.best_failed_tests: list[str] = []
        self.failure_ledger: list[FailureLedgerEntry] = []
        self.fold_count: int = 0

    def record_outcome(
        self,
        turn: int,
        candidate_code: str,
        syntax_valid: bool,
        passed_count: int,
        total_tests: int,
        passed_tests: list[str],
        failed_tests: list[str],
        short_diagnosis: str,
        signature: str,
    ) -> dict[str, Any]:
        """Update best-known checkpoint and decide whether to fold dead branches."""
        regressed = (
            self.best_passed_count >= 0 and passed_count < self.best_passed_count
        )
        improved = syntax_valid and (passed_count > self.best_passed_count)

        if improved:
            self.best_code = candidate_code
            self.best_passed_count = passed_count
            self.best_passed_tests = list(passed_tests)
            self.best_failed_tests = list(failed_tests)
        else:
            # Record failed/non-improving attempt in compact ledger
            entry = FailureLedgerEntry(
                turn=turn,
                passed_count=passed_count,
                total_tests=total_tests,
                failed_tests=list(failed_tests[:4]),
                short_diagnosis=short_diagnosis[:220],
                signature=signature,
            )
            self.failure_ledger.append(entry)
            if len(self.failure_ledger) > self.config.max_failure_ledger_entries:
                self.failure_ledger = self.failure_ledger[
                    -self.config.max_failure_ledger_entries :
                ]

        return {
            "improved": improved,
            "regressed": regressed,
            "best_passed_count": self.best_passed_count,
        }

    def should_fold(
        self,
        regressed: bool,
        stagnation_count: int,
        approx_context_tokens: int,
    ) -> bool:
        if not self.config.enable_dead_branch_fold:
            return False
        if regressed and self.config.fold_on_regression:
            return True
        if stagnation_count >= self.config.fold_stagnation_threshold:
            return True
        if approx_context_tokens >= self.config.fold_token_budget:
            return True
        return False

    def build_folded_messages(self, latest_feedback: str) -> list[dict[str, str]]:
        """Construct a clean checkpointed prompt pruning dead failed branches."""
        self.fold_count += 1
        ledger_lines: list[str] = []
        for e in self.failure_ledger:
            ft = ", ".join(e.failed_tests) if e.failed_tests else "syntax/runtime"
            ledger_lines.append(
                f"- Attempt T{e.turn} ({e.passed_count}/{e.total_tests} passed; "
                f"failed: {ft}): {e.short_diagnosis}"
            )
        ledger_block = (
            "\n".join(ledger_lines)
            if ledger_lines
            else "- (no prior failed branches recorded)"
        )
        checkpoint_msg = (
            f"{self.task_prompt}\n\n"
            f"[VERIFIER STATE CHECKPOINT — DEAD BRANCHES PRUNED (Fold #{self.fold_count})]\n"
            f"Best verified code so far ({max(0, self.best_passed_count)} tests passing; "
            f"DO NOT regress these passing tests: {', '.join(self.best_passed_tests) or 'none'}):\n"
            f"```python\n{self.best_code}\n```\n\n"
            f"[FAILED HYPOTHESES LEDGER — DO NOT REPEAT THESE]\n"
            f"{ledger_block}\n\n"
            f"[LATEST VERIFIER FEEDBACK]\n{latest_feedback}\n\n"
            "Analyze the root cause differently from the failed hypotheses above, "
            "preserve all currently passing tests, and output the complete corrected "
            "Python module inside a single ```python ... ``` code block."
        )
        return [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": checkpoint_msg},
        ]


@dataclass
class VGDHookState:
    active: bool = False
    capture_only: bool = False
    last_token_id: Optional[int] = None
    last_residuals: dict[int, Any] = field(default_factory=dict)
    # Streaming mean of decode residuals for capturing failed-attempt signatures
    decode_residual_sum: dict[int, Any] = field(default_factory=dict)
    decode_token_count: int = 0
    gated_off_steps: int = 0
    steered_steps: int = 0


class VerifierDebuggerHookManager:
    """Decode-only hook manager for syntax-gated ker(W_K) repulsion & residual capture."""

    def __init__(
        self,
        adapter: Any,
        config: VGDConfig,
        repulsion_bank: NullspaceRepulsionBank,
        syntax_gate: SyntaxTokenGate,
    ) -> None:
        self.adapter = adapter
        self.config = config
        self.repulsion_bank = repulsion_bank
        self.syntax_gate = syntax_gate
        self.state = VGDHookState()
        self._handles: list[Any] = []

    def attach(self) -> None:
        self.detach()
        for idx in self.adapter.target_layer_indices:
            module = self.adapter.target_specs[idx].module
            handle = module.register_forward_hook(self._make_hook(idx))
            self._handles.append(handle)

    def detach(self) -> None:
        for h in self._handles:
            try:
                h.remove()
            except Exception:
                pass
        self._handles.clear()

    def __enter__(self) -> "VerifierDebuggerHookManager":
        self.attach()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.detach()

    def reset_decode_accumulators(self) -> None:
        self.state.decode_residual_sum.clear()
        self.state.decode_token_count = 0
        self.state.gated_off_steps = 0
        self.state.steered_steps = 0
        self.state.last_token_id = None

    def mean_decode_residuals(self) -> dict[int, Any]:
        if self.state.decode_token_count <= 0:
            return {}
        n = float(self.state.decode_token_count)
        return {
            idx: (acc / n).detach()
            for idx, acc in self.state.decode_residual_sum.items()
        }

    def make_token_tracker_logits_processor(self) -> Any:
        """Return a HuggingFace LogitsProcessor that records the latest token ID for syntax gating."""
        try:
            from transformers import LogitsProcessor  # type: ignore

            base_cls = LogitsProcessor
        except Exception:
            base_cls = object

        hook_state = self.state

        class _TokenTracker(base_cls):  # type: ignore[misc,valid-type]
            def __call__(self, input_ids: Any, scores: Any) -> Any:
                try:
                    if input_ids is not None and input_ids.shape[1] > 0:
                        hook_state.last_token_id = int(input_ids[0, -1].item())
                except Exception:
                    pass
                return scores

        return _TokenTracker()

    def _make_hook(self, layer_idx: int) -> Callable[[Any, Any, Any], Any]:
        first_layer = (
            min(self.adapter.target_layer_indices)
            if self.adapter.target_layer_indices
            else -1
        )

        def hook_fn(_module: Any, _inputs: Any, output: Any) -> Any:
            if not self.state.active and not self.state.capture_only:
                return output

            is_tuple = isinstance(output, tuple)
            hidden = output[0] if is_tuple else output
            if hidden is None or hidden.ndim != 3:
                return output

            last_tok = hidden[:, -1, :].detach().float()
            self.state.last_residuals[layer_idx] = last_tok

            if self.state.capture_only or not self.state.active:
                return output

            is_decode_step = hidden.shape[1] == 1
            if not is_decode_step:
                return output

            # Accumulate decode-step residuals for online failed-hypothesis signature
            vec_1d = last_tok[0]
            if layer_idx not in self.state.decode_residual_sum:
                self.state.decode_residual_sum[layer_idx] = vec_1d.clone()
            else:
                self.state.decode_residual_sum[layer_idx] = (
                    self.state.decode_residual_sum[layer_idx] + vec_1d
                )
            if layer_idx == first_layer:
                self.state.decode_token_count += 1

            # Syntax-token gate
            gate = self.syntax_gate.gate_multiplier(self.state.last_token_id)
            if gate <= 0.0:
                if layer_idx == first_layer:
                    self.state.gated_off_steps += 1
                return output

            g_rep = self.repulsion_bank.current_repulsion_gain() * gate
            v_pos = self.repulsion_bank.v_spec.get(layer_idx)
            g_pos = (
                self.config.spec_attraction_gain * gate
                if (v_pos is not None and self.config.enable_repulsion)
                else 0.0
            )
            v_repel, w_repel = self.repulsion_bank.vectors_and_weights(layer_idx)

            if (g_pos > 0.0 and v_pos is not None) or (g_rep > 0.0 and v_repel):
                if layer_idx == first_layer:
                    self.state.steered_steps += 1
                if self.config.scale_gain_by_sqrt_layers:
                    n_layers = max(1, len(self.adapter.target_layer_indices))
                    layer_scale = n_layers ** -0.5
                else:
                    layer_scale = 1.0
                spec = self.adapter.target_specs.get(layer_idx)
                key_basis = (
                    spec.downstream_key_basis
                    if (self.config.use_key_orthogonal and spec is not None)
                    else None
                )
                steered = apply_multi_vector_nullspace_steering(
                    hidden,
                    v_pos=v_pos,
                    gain_pos=g_pos * layer_scale,
                    v_repel_list=v_repel,
                    repel_weights=w_repel,
                    gain_repel=g_rep * layer_scale,
                    norm_preserving=self.config.use_norm_preserving,
                    key_basis=key_basis,
                    eps=self.config.eps,
                )
                if is_tuple:
                    output = (steered,) + output[1:]
                else:
                    output = steered

            return output

        return hook_fn
