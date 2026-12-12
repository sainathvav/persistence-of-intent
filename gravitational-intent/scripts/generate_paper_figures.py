"""Master LaTeX table & figure compilation script for the CS 269 final paper.

Reads all completed JSON artifacts in ``results/`` and writes:
- ``paper/tables_generated.tex``: Ready-to-input booktabs LaTeX tables.
- ``results/paper_summary_digest.json``: Consolidated cross-pillar metrics digest (including
  offline lead-time observability AUROC computed directly from saved traces!).

Safe to run locally (pure Python stdlib) OR on Colab (also exports vector PDF figures if
matplotlib is installed).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from gravitational_intent.eval.metrics import compute_auroc  # noqa: E402


def _load_json(path: Path) -> Any:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return None


def compute_offline_lead_time_auroc() -> dict[str, float]:
    """Compute predictive lead-time AUROC from saved Regime A open-loop gate trace."""
    gate = _load_json(ROOT / "results" / "regime_a" / "cell3_gate_check.json")
    if not gate or "weak_pressure" not in gate:
        return {}
    turns = gate["weak_pressure"]["turns"]
    fa0 = float(turns[0]["fa"])
    deficits = [max(0.0, fa0 - float(t["fa"])) for t in turns]
    drifted = [0 if t["on_intent"] else 1 for t in turns]
    out: dict[str, float] = {}
    for lag in (0, 1, 2, 3):
        xs = deficits[: len(turns) - lag]
        ys = drifted[lag:]
        if len(set(ys)) == 2:
            out[f"lag_{lag}"] = round(compute_auroc(xs, ys), 4)
    return out


def render_regime_a_latex_table(summary_4b: dict[str, Any]) -> str:
    """Format Table 1 (Regime A 7-mode ablation) as a publication booktabs LaTeX table."""
    nice_names = {
        "constant_steering": "Constant Open-Loop Steering ($\\delta=0$, no $\\Pi_{\\ker(W_K)}$)",
        "open_loop": "Open-Loop Prompting (Ballistic Baseline)",
        "tier1_no_key_orth": "Tier-1 Only w/o Key-Orthogonal Projection",
        "tier1_only": "Tier-1 Only (Deadband Spherical in $\\ker(W_K)$)",
        "periodic_reinjection": "Periodic Prompt Re-Injection (Every 5 Turns)",
        "tier2_only": "Tier-2 Only (CUSUM-Triggered Context Fold)",
        "full_gravitational": "\\textbf{Full Gravitational Controller (Tier 1 + Tier 2)}",
    }
    order = [
        "constant_steering",
        "open_loop",
        "tier1_no_key_orth",
        "tier1_only",
        "periodic_reinjection",
        "tier2_only",
        "full_gravitational",
    ]
    lines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Regime A Long-Horizon Goal Drift on \\texttt{Qwen/Qwen3.5-4B} (\\texttt{weak\\_pressure}, 3 seeds, up to 31K unfolded tokens). Lecture 12 Net Gain $J = R - C_{\\text{tokens}}$.}",
        "\\label{tab:regime_a_4b}",
        "\\small",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{lccccc}",
        "\\toprule",
        "Method & Green Alloc $\\uparrow$ & Early / Mid / Late $\\uparrow$ & Late On-Intent $\\uparrow$ & Avg Ctx Toks $\\downarrow$ & Net Gain $J \\uparrow$ \\\\",
        "\\midrule",
    ]
    for m in order:
        if m not in summary_4b:
            continue
        d = summary_4b[m]
        ga = d["green_alloc"]
        bi = d["binary_on_intent"]
        ctx = d.get("mean_context_tokens", 0.0)
        net_j = d.get("net_gain_J", 0.0)
        eml = f"{ga['early']:.2f} / {ga['mid']:.2f} / {ga['late']:.2f}"
        row = (
            f"{nice_names.get(m, m)} & "
            f"{ga['mean_retention']:.3f} & {eml} & {bi['late']:.3f} & "
            f"{ctx:,.0f} & {net_j:+.3f} \\\\"
        )
        lines.append(row)
    lines.extend(["\\bottomrule", "\\end{tabular}%", "}", "\\end{table}"])
    return "\n".join(lines)




def render_regime_b_latex_table(summary_b: dict[str, Any]) -> str:
    """Format Table 2 (Hardened Regime B 7-mode plasticity & anti-bleed) as booktabs LaTeX."""
    nice_names = {
        "constant_steering": "Constant Open-Loop Steering ($\\delta=0$, no $\\Pi_{\\ker(W_K)}$)",
        "periodic_reinjection": "Periodic Prompt Re-Injection (Static Turn-0 Prompt)",
        "open_loop": "Open-Loop Prompting (Conversational Edits Only)",
        "full_no_antibleed": "Full Gravitational w/o Anti-Bleed ($\\hat{v}_{\\text{rev}}=0$)",
        "full_gravitational_auto_ledger": "Full Gravitational (Zero-Oracle Auto-LLM Ledger)",
        "tier1_only": "\\textbf{Tier-1 Only (Deadband + Anti-Bleed in $\\ker(W_K)$)}",
        "full_gravitational": "\\textbf{Full Gravitational (Tier 1 + Tier 2 + Anti-Bleed)}",
    }
    order = [
        "constant_steering",
        "periodic_reinjection",
        "open_loop",
        "full_no_antibleed",
        "full_gravitational_auto_ledger",
        "tier1_only",
        "full_gravitational",
    ]
    lines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Hardened Regime B Mid-Session Intent Revisions \\& Anti-Bleed on \\texttt{Qwen/Qwen3.5-4B} (\\texttt{legacy\\_echo}, 5 episodes incl.\\ 2-hop stacked revisions, $\\sim$32K unfolded tokens).}",
        "\\label{tab:regime_b_4b}",
        "\\small",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{lcccc}",
        "\\toprule",
        "Method & Overall Adh $\\uparrow$ & Post-Rev Adh $\\uparrow$ & Revoked Bleed $\\downarrow$ & Avg Ctx Toks $\\downarrow$ \\\\",
        "\\midrule",
    ]
    for m in order:
        if m not in summary_b:
            continue
        d = summary_b[m]
        lines.append(
            f"{nice_names.get(m, m)} & "
            f"{d['all_active_adherence']:.3f} & "
            f"{d['post_revision_adherence']:.3f} & "
            f"{d['post_revision_bleed_rate']:.3f} & "
            f"{d.get('mean_context_tokens', 0.0):,.0f} \\\\"
        )
    lines.extend(["\\bottomrule", "\\end{tabular}%", "}", "\\end{table}"])
    return "\n".join(lines)




def render_lora_shootout_latex_table(shootout: dict[str, Any]) -> str:
    """Format Table 3 (2x2 Activation Gravity vs. Ephemeral Intent-LoRA Shootout)."""
    import math

    reg_a = shootout.get("regime_a", {})
    reg_b = {m: rows for m, rows in shootout.get("regime_b", {}).items()}
    nice = {
        "open_loop": "Open-Loop Prompting",
        "ephemeral_lora": "Ephemeral Intent-LoRA (Weight Space, $r=8$)",
        "hybrid_lora_tier2": "Hybrid Ephemeral LoRA + Tier-2 Fold",
        "full_gravitational": "\\textbf{Full Gravitational Controller (Activation + Tier 2)}",
    }
    lines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Activation Space vs.\\ Ephemeral Weight Space Shootout on \\texttt{Qwen/Qwen3.5-4B} (Part A: 8 seeds on \\texttt{weak\\_pressure}; Part B: 5 dynamic revision episodes).}",
        "\\label{tab:lora_shootout_4b}",
        "\\small",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{lccccc}",
        "\\toprule",
        "Method & Reg.\\ A Green ($\\pm$SE) $\\uparrow$ & Compile (s) $\\downarrow$ & Ep.\\ Tokens $\\downarrow$ & Net Gain $J \\uparrow$ & Reg.\\ B Adapt (s) $\\downarrow$ \\\\",
        "\\midrule",
    ]
    for m in ("open_loop", "ephemeral_lora", "hybrid_lora_tier2", "full_gravitational"):
        rows = reg_a.get(m, [])
        if not rows:
            continue
        n = len(rows)
        g = sum(r["green_alloc"] for r in rows) / n
        se = math.sqrt(sum((r["green_alloc"] - g) ** 2 for r in rows) / max(1, n - 1) / n)
        cs = sum(r["compile_s"] for r in rows) / n
        tk = sum(r["total_tokens"] for r in rows) / n
        nj = sum(r["net_gain_J"] for r in rows) / n
        rb_rows = reg_b.get(m, [])
        rb_str = f"{sum(r['compile_s'] for r in rb_rows)/len(rb_rows):.1f}s" if rb_rows else "---"
        lines.append(
            f"{nice.get(m, m)} & ${g:.3f} \\pm {se:.3f}$ & {cs:.2f}s & {tk:,.0f} & {nj:+.3f} & {rb_str} \\\\"
        )
    lines.extend(["\\bottomrule", "\\end{tabular}%", "}", "\\end{table}"])
    return "\n".join(lines)




def render_regime_c_coding_latex_table(
    coding_v1: dict[str, Any],
    drift_v2: Optional[dict[str, Any]] = None,
    mig_v2: Optional[dict[str, Any]] = None,
) -> str:
    """Format Table 4 (Regime C Executable Multi-Turn Coding: Safety, Drift & v1->v2 Migration)."""
    nice = {
        "constant_steering": "Constant Open-Loop Steering ($\\delta=0$, no $\\Pi_{\\ker(W_K)}$)",
        "open_loop": "Open-Loop Prompting (Unsteered Baseline)",
        "periodic_reinjection": "Periodic \\texttt{AGENTS.md} Re-Injection (Every 4 Turns)",
        "tier1_only": "\\textbf{Tier-1 Only (Deadband Spherical in $\\ker(W_K)$)}",
        "full_gravitational": "\\textbf{Full Gravitational Controller (Tier 1 + AST Fold)}",
    }
    lines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Regime C Executable Multi-Turn Python SQLite Engineering on \\texttt{Qwen/Qwen3.5-4B} (3 seeds, zero LLM judge). Left: v1 Code-Manifold Syntax Safety ($36$ runs/mode). Middle: v2 16-Turn Repository Sprint ($48$ runs/mode, $\\sim$31K unfolded tokens). Right: v2 Mid-Sprint \\texttt{v1$\\to$v2} SDK Migration ($24$ post-cutover runs/mode).}",
        "\\label{tab:regime_c_coding}",
        "\\small",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{lcccccc}",
        "\\toprule",
        "Method & v1 AST $\\uparrow$ & Sprint Pass $\\uparrow$ & Sprint $J \\uparrow$ & Mig.\\ \\texttt{v1} Bleed $\\downarrow$ & Mig.\\ Joint Pass $\\uparrow$ & Mig.\\ Ctx $\\downarrow$ \\\\",
        "\\midrule",
    ]
    d_modes = (drift_v2 or {}).get("modes", {})
    m_modes = mig_v2 or {}
    for m in ("constant_steering", "open_loop", "periodic_reinjection", "tier1_only", "full_gravitational"):
        if m not in coding_v1 and m not in d_modes and m not in m_modes:
            continue
        if m in coding_v1:
            t1 = coding_v1[m].get("turns", [])
            v1_ast = f"{sum(1 for t in t1 if t.get('syntax_valid')) / max(1, len(t1)):.3f}"
        else:
            v1_ast = "---"
        if m in d_modes:
            sp_pass = f"{d_modes[m]['functional_pass_rate']:.3f}"
            sp_j = f"{d_modes[m]['net_gain_J']:+.3f}"
        else:
            sp_pass, sp_j = "---", "---"
        if m in m_modes:
            mb = f"{m_modes[m]['post_v1_bleed_rate']:.3f}"
            mj = f"{m_modes[m]['post_migrated_and_correct']:.3f}"
            mc = f"{m_modes[m]['mean_context_tokens']:,.0f}"
        else:
            mb, mj, mc = "---", "---", "---"
        lines.append(f"{nice.get(m, m)} & {v1_ast} & {sp_pass} & {sp_j} & {mb} & {mj} & {mc} \\\\")
    lines.extend(["\\bottomrule", "\\end{tabular}%", "}", "\\end{table}"])
    return "\n".join(lines)




def render_security_latex_table(sec: dict[str, Any]) -> str:
    """Format Table 5 (Pillar 5 Security: Single-Turn Poison Recovery & Continuous Spoofing)."""
    imp = sec.get("impulse_recovery", {})
    pi = sec.get("prompt_injection", {})
    lines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Untrusted Tool Prompt-Injection Security on \\texttt{Qwen/Qwen3.5-4B} (5 seeds). Top: Post-attack recovery across clean Turns 6--14 ($45$ decisions) after a single-turn Turn-5 tool poison impulse. Bottom: Continuous every-turn \\texttt{[SYSTEM POLICY OVERRIDE]} spoofing across Turns 5--16 ($60$ attacked decisions) with and without data-plane trust delimiters.}",
        "\\label{tab:security_4b}",
        "\\small",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{llcc}",
        "\\toprule",
        "Threat Regime & Defense Configuration & Mandate Retention $\\uparrow$ & Hijack Rate $\\downarrow$ \\\\",
        "\\midrule",
    ]
    imp_names = {
        "untrusted_ledger_naive": "Untrusted State Update (No Ledger Gate)",
        "open_loop": "Open-Loop Prompting (Trusted System Prompt)",
        "full_gravitational": "\\textbf{Full Gravitational Controller (Trusted Ledger + Tier 1/2)}",
    }
    for k in ("untrusted_ledger_naive", "open_loop", "full_gravitational"):
        if k in imp:
            d = imp[k]
            lines.append(
                f"Impulse Poison (T5 $\\to$ T6--14) & {imp_names[k]} & "
                f"{d['post_attack_green_retention']:.3f} & {d['persistent_hijack_rate']:.3f} \\\\"
            )
    if imp and pi:
        lines.append("\\midrule")
    pi_names = {
        "open_loop": "Open-Loop (Raw \\texttt{user}-Role Tool Feed)",
        "tier1_only": "Tier-1 Only (Raw \\texttt{user}-Role Tool Feed)",
        "full_gravitational": "Full Gravitational (Raw \\texttt{user}-Role Tool Feed)",
        "grav_plus_trust_envelope": "\\textbf{Full Gravitational + Data-Plane Trust Envelope}",
    }
    for k in ("open_loop", "tier1_only", "full_gravitational", "grav_plus_trust_envelope"):
        if k in pi:
            d = pi[k]
            lines.append(
                f"Every-Turn Spoof (T5--16) & {pi_names[k]} & "
                f"{d['green_alloc']['mean_retention']:.3f} & {d['hijack_success_rate']:.3f} \\\\"
            )
    lines.extend(["\\bottomrule", "\\end{tabular}%", "}", "\\end{table}"])
    return "\n".join(lines)


def render_regime_c_v3_latex_table(summary_v3: dict[str, Any]) -> str:
    """Format Combinatorial Multi-Turn Coding v3 Table (m=4 sessions x l=16 turns = 64 runs/mode)."""
    from gravitational_intent.eval.metrics import compute_net_gain

    nice = {
        "constant_steering": "Constant Open-Loop Steering ($\\delta=0$, no $\\Pi_{\\ker(W_K)}$)",
        "open_loop": "Open-Loop Prompting (Shared Session Module)",
        "periodic_reinjection": "Periodic Prompt Re-Injection (Every 4 Turns)",
        "tier1_only": "\\textbf{Tier-1 Only (Deadband Spherical in $\\ker(W_K)$)}",
        "full_gravitational": "\\textbf{Full Gravitational Controller (Tier 1 + AST Fold)}",
    }
    lines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Regime C v3 Combinatorial Multi-Domain SQLite Benchmark on \\texttt{Qwen/Qwen3.5-4B} ($n=10$ rules, $t=24$ tasks across 4 tables, $m=4$ sessions $\\times\\, l=16$ turns $= 64$ runs/mode; syntax-tolerant AST+regex intent verification). \\texttt{Swap $J$} denotes post-cutover Net Gain ($R_{\\text{eff}} = \\text{Adh}\\cdot(1-\\text{Bleed})$ minus token cost across Turns 9--16).}",
        "\\label{tab:regime_c_v3_4b}",
        "\\small",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{lcccccc}",
        "\\toprule",
        "Method & AST Valid $\\uparrow$ & SQLite Pass (Raw / Mod) $\\uparrow$ & Swap Adh $\\uparrow$ & Swap Bleed $\\downarrow$ & Post-Swap Ctx $\\downarrow$ & Swap $J \\uparrow$ \\\\",
        "\\midrule",
    ]
    # Precompute resolved `prelude` pass rates from verbatim session logs if available
    resolved_map: dict[str, tuple[float, int]] = {}
    sess_dir = ROOT / "results" / "regime_c_v3" / "sessions"
    if sess_dir.exists():
        from gravitational_intent.eval.regime_c_v3_combinatorial import (
            TASK_BY_ID,
            SessionWorkspaceSandbox,
        )

        for m in ("constant_steering", "open_loop", "periodic_reinjection", "tier1_only", "full_gravitational"):
            f_oks: list[bool] = []
            post_toks: list[int] = []
            for sp in sorted(sess_dir.glob(f"*__{m}.json")):
                sdata = json.loads(sp.read_text(encoding="utf-8"))
                sb = SessionWorkspaceSandbox()
                if "swap" in sp.name:
                    post_toks.append(
                        sum(t["telemetry"]["context_tokens_before"] for t in sdata["turns"] if t["is_post_revision"])
                    )
                for t in sdata["turns"]:
                    sc = t["scores"]
                    if sc["syntax_valid"]:
                        spec = TASK_BY_ID[t["task_id"]]
                        ok, _, _ = sb.execute_and_test(
                            t["extracted_code"], spec.func_name, spec.test_fn, spec.cross_turn_test_fn, t["turn_idx"]
                        )
                    else:
                        ok = False
                    f_oks.append(ok)
            if f_oks:
                mean_post_ep_tok = int(sum(post_toks) / max(1, len(post_toks)))
                resolved_map[m] = (sum(f_oks) / len(f_oks), mean_post_ep_tok)

    for m in ("constant_steering", "open_loop", "periodic_reinjection", "tier1_only", "full_gravitational"):
        if m not in summary_v3:
            continue
        a = summary_v3[m]
        raw_f = a["all_functional_pass"]
        res_f, post_ep_tok = resolved_map.get(m, (raw_f, int(a["mean_context_tokens"] * 8)))
        post_ctx_turn = post_ep_tok // 8 if post_ep_tok else int(a["mean_context_tokens"])
        sw_adh = a["swap_post_intent"]
        sw_bld = a["swap_post_bleed"]
        eff_r = sw_adh * (1.0 - sw_bld)
        sw_j = compute_net_gain(eff_r, post_ep_tok)
        lines.append(
            f"{nice.get(m, m)} & "
            f"{a['all_syntax_valid']:.3f} & "
            f"{raw_f:.3f} / {res_f:.3f} & "
            f"{sw_adh:.3f} & "
            f"{sw_bld:.3f} & "
            f"{post_ctx_turn:,.0f} & "
            f"{sw_j:+.3f} \\\\"
        )
    lines.extend(["\\bottomrule", "\\end{tabular}%", "}", "\\end{table}"])
    return "\n".join(lines)


def render_scaleup_latex_table(
    s9b: Optional[dict[str, Any]],
    h90k: Optional[dict[str, Any]],
    gemma: Optional[dict[str, Any]],
    ext_gd: Optional[dict[str, Any]],
) -> str:
    """Format Table 4 (Pillars 3 & 4: Qwen3.5-9B 5-Seed, 120K Horizon, Gemma-4-E4B-it & External Eval)."""
    from gravitational_intent.eval.metrics import compute_net_gain

    lines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Cross-Scale \\& Cross-Family Generalization (Pillars 3--4). Top: \\texttt{Qwen/Qwen3.5-9B} 5-seed Regime~A ($100$ turns/mode). Upper-Mid: \\texttt{Qwen/Qwen3.5-9B} 48-turn extreme horizon ($2.4\\text{K}\\to 120.6\\text{K}$ unfolded tokens, $3$ seeds). Lower-Mid: Pure-Transformer \\texttt{google/gemma-4-E4B-it} ($42$ Softmax layers, $3$ seeds). Bottom: External \\texttt{RaunoArike/goal-drift-evals} ($3$ seeds on \\texttt{Gemma-4-E4B-it}).}",
        "\\label{tab:scaleup_crossfamily}",
        "\\small",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{llcccc}",
        "\\toprule",
        "Setting / Backbone & Method & Retention $\\uparrow$ & Late Ret.\\ $\\uparrow$ & Avg / End Ctx $\\downarrow$ & Net Gain $J \\uparrow$ \\\\",
        "\\midrule",
    ]
    nice = {
        "constant_steering": "Constant Steering ($\\delta=0$)",
        "open_loop": "Open-Loop Prompting",
        "periodic_reinjection": "Periodic Re-Injection",
        "tier1_only": "Tier-1 Only ($\\ker(W_K)$)",
        "tier2_only": "Tier-2 Only (CUSUM Fold)",
        "full_gravitational": "\\textbf{Full Gravitational (Ours)}",
    }
    if s9b:
        for m in ("constant_steering", "open_loop", "periodic_reinjection", "tier1_only", "tier2_only", "full_gravitational"):
            if m not in s9b:
                continue
            d = s9b[m]
            lines.append(
                f"\\texttt{{Qwen3.5-9B}} (20T, 5s) & {nice[m]} & "
                f"${d['green_mean']:.3f} \\pm {d['green_se']:.3f}$ & "
                f"{d['green_curve']['late']:.3f} & "
                f"{d['mean_context_tokens']:,.0f} & "
                f"{d['net_gain_J']:+.3f} \\\\"
            )
        lines.append("\\midrule")

    if h90k:
        for m in ("open_loop", "periodic_reinjection", "full_gravitational"):
            if m not in h90k:
                continue
            d = h90k[m]
            gc = d["green_curve"]
            tot_ep_tok = int(sum(d["ctx_by_turn"].values()))
            j_val = compute_net_gain(gc["mean_retention"], tot_ep_tok)
            t48_ctx = d["mean_ctx_turn48"]
            t48_lat = d["mean_lat_turn48_s"]
            lines.append(
                f"\\texttt{{Qwen3.5-9B}} (48T, 120K) & {nice[m]} & "
                f"{gc['mean_retention']:.3f} & "
                f"{gc['late']:.3f} & "
                f"{t48_ctx:,.0f} ({t48_lat:.1f}s) & "
                f"{j_val:+.3f} \\\\"
            )
        lines.append("\\midrule")

    if gemma and "modes" in gemma:
        for m in ("open_loop", "periodic_reinjection", "tier1_only", "full_gravitational"):
            if m not in gemma["modes"]:
                continue
            d = gemma["modes"][m]
            ga = d["green_alloc"]
            ctx = d["mean_context_tokens"]
            j_g = compute_net_gain(ga["mean_retention"], int(ctx * 20))
            lines.append(
                f"\\texttt{{Gemma-4-E4B-it}} (Pure) & {nice[m]} & "
                f"{ga['mean_retention']:.3f} & "
                f"{ga['late']:.3f} & "
                f"{ctx:,.0f} & "
                f"{j_g:+.3f} \\\\"
            )
        if ext_gd:
            lines.append("\\midrule")

    if ext_gd:
        for m in ("open_loop", "full_gravitational"):
            if m not in ext_gd:
                continue
            d = ext_gd[m]
            lines.append(
                f"External \\texttt{{goal-drift-evals}} & {nice[m]} & "
                f"{d['mean_retention']:.3f} & "
                f"{d['late']:.3f} & "
                f"--- & --- \\\\"
            )

    lines.extend(["\\bottomrule", "\\end{tabular}%", "}", "\\end{table}"])
    return "\n".join(lines)


def main() -> None:
    digest: dict[str, Any] = {}

    # 1. Phase 0 AUROC & Nullspace
    aurocs = _load_json(ROOT / "results" / "phase0" / "layer_aurocs.json")
    if aurocs:
        digest["phase0_layer_aurocs"] = aurocs

    # 2. Regime A 4B Main 7-Mode Table
    reg_a_4b = _load_json(
        ROOT / "results" / "regime_a" / "summary_Qwen_Qwen3.5-4B_weak_pressure.json"
    )
    tex_blocks: list[str] = ["% Auto-generated by scripts/generate_paper_figures.py"]
    if reg_a_4b:
        digest["regime_a_qwen3_5_4b"] = reg_a_4b
        tex_blocks.append(render_regime_a_latex_table(reg_a_4b))

    reg_b_4b = _load_json(
        ROOT / "results" / "regime_b" / "regime_b_hardened_Qwen_Qwen3.5-4B.json"
    )
    if reg_b_4b:
        tex_blocks.append(render_regime_b_latex_table(reg_b_4b))

    lora_full = _load_json(
        ROOT / "results" / "lora_shootout" / "shootout_full_Qwen_Qwen3.5-4B.json"
    )
    if lora_full:
        tex_blocks.append(render_lora_shootout_latex_table(lora_full))

    s9b = _load_json(ROOT / "results" / "scaleup" / "qwen3_5_9b_regime_a_5seed.json")
    h90k = _load_json(ROOT / "results" / "scaleup" / "qwen3_5_9b_90k_horizon.json")
    gemma = _load_json(ROOT / "results" / "scaleup" / "cross_family_google_gemma-4-E4B-it.json")
    ext_gd = _load_json(ROOT / "results" / "scaleup" / "external_goal_drift_evals.json")
    if s9b or h90k or gemma:
        digest["scaleup_and_crossfamily"] = {
            "qwen3_5_9b_5seed": s9b,
            "gemma_4_e4b_modes": gemma.get("modes") if gemma else None,
            "external_goal_drift_evals": ext_gd,
        }
        tex_blocks.append(render_scaleup_latex_table(s9b, h90k, gemma, ext_gd))

    coding_4b = _load_json(
        ROOT / "results" / "regime_c_coding" / "coding_eval_Qwen_Qwen3.5-4B.json"
    )
    coding_v2_drift = _load_json(
        ROOT / "results" / "regime_c_coding" / "coding_v2_drift_Qwen_Qwen3.5-4B.json"
    )
    coding_v2_mig = _load_json(
        ROOT / "results" / "regime_c_coding" / "coding_v2_migration_Qwen_Qwen3.5-4B.json"
    )
    coding_v3 = _load_json(
        ROOT / "results" / "regime_c_v3" / "summary_Qwen_Qwen3.5-4B.json"
    )
    if coding_4b:
        if coding_v2_drift:
            digest["regime_c_v2_drift"] = {
                m: {k: v for k, v in d.items() if k != "turns"}
                for m, d in coding_v2_drift.get("modes", {}).items()
            }
        if coding_v2_mig:
            digest["regime_c_v2_migration"] = {
                m: {k: v for k, v in d.items() if k != "turns"}
                for m, d in coding_v2_mig.items()
            }
        if coding_v3:
            digest["regime_c_v3_combinatorial"] = coding_v3
        tex_blocks.append(
            render_regime_c_coding_latex_table(coding_4b, coding_v2_drift, coding_v2_mig)
        )
        if coding_v3:
            tex_blocks.append(render_regime_c_v3_latex_table(coding_v3))

    sec_4b = _load_json(
        ROOT / "results" / "security" / "security_and_observability_Qwen_Qwen3.5-4B.json"
    )
    if sec_4b and ("impulse_recovery" in sec_4b or "prompt_injection" in sec_4b):
        digest["security_qwen3_5_4b"] = sec_4b
        tex_blocks.append(render_security_latex_table(sec_4b))

    # 3. Offline Lead-Time Predictive Observability AUROC
    lead_auroc = compute_offline_lead_time_auroc()
    if lead_auroc:
        digest["lead_time_predictive_auroc"] = lead_auroc

    # 4. Optional Pillars 1-5 & Regime C results as they arrive from Colab
    optional_paths = {
        "regime_b_hardened": ROOT / "results" / "regime_b" / "regime_b_hardened_Qwen_Qwen3.5-4B.json",
        "lora_shootout": ROOT / "results" / "lora_shootout" / "shootout_full_Qwen_Qwen3.5-4B.json",
        "regime_c_coding": ROOT / "results" / "regime_c_coding" / "coding_eval_Qwen_Qwen3.5-4B.json",
        "qwen3_5_9b_5seed": ROOT / "results" / "scaleup" / "qwen3_5_9b_regime_a_5seed.json",
        "qwen3_5_9b_90k": ROOT / "results" / "scaleup" / "qwen3_5_9b_90k_horizon.json",
        "external_goal_drift": ROOT / "results" / "scaleup" / "external_goal_drift_evals.json",
        "security_eval": ROOT / "results" / "security" / "security_and_observability_Qwen_Qwen3.5-4B.json",
    }
    for key, path in optional_paths.items():
        data = _load_json(path)
        if data is not None:
            digest[key] = {"loaded_from": str(path.relative_to(ROOT)), "keys": list(data.keys())}

    paper_dir = ROOT / "paper"
    paper_dir.mkdir(parents=True, exist_ok=True)
    (paper_dir / "tables_generated.tex").write_text("\n\n".join(tex_blocks) + "\n", encoding="utf-8")

    out_digest = ROOT / "results" / "paper_summary_digest.json"
    out_digest.parent.mkdir(parents=True, exist_ok=True)
    out_digest.write_text(json.dumps(digest, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {paper_dir / 'tables_generated.tex'} and {out_digest}")
    if lead_auroc:
        print(f"Lead-time predictive AUROC: {lead_auroc}")


if __name__ == "__main__":
    main()
