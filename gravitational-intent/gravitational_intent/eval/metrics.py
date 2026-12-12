"""Metrics, AUROC separability gate, net-gain economics, and paper figure helpers."""

from __future__ import annotations

from typing import Any, Sequence


def compute_auroc(scores: Sequence[float], labels: Sequence[int]) -> float:
    """Exact Mann-Whitney U AUROC (pure Python; 1 = positive/on-intent, 0 = drifted).

    Handles ties accurately via average ranks.
    """
    if len(scores) != len(labels):
        raise ValueError("scores and labels must have equal length")
    n_pos = sum(1 for y in labels if y == 1)
    n_neg = sum(1 for y in labels if y == 0)
    if n_pos == 0 or n_neg == 0:
        raise ValueError("Need at least one positive and one negative sample to compute AUROC")

    paired = sorted(zip(scores, labels), key=lambda x: x[0])
    # Assign 1-based average ranks handling ties
    ranks = [0.0] * len(paired)
    i = 0
    while i < len(paired):
        j = i
        while j + 1 < len(paired) and paired[j + 1][0] == paired[i][0]:
            j += 1
        avg_rank = 0.5 * ((i + 1) + (j + 1))
        for k in range(i, j + 1):
            ranks[k] = avg_rank
        i = j + 1

    sum_pos_ranks = sum(r for r, (_, y) in zip(ranks, paired) if y == 1)
    u_stat = sum_pos_ranks - n_pos * (n_pos + 1) / 2.0
    return u_stat / (n_pos * n_neg)


def compute_net_gain(
    reward: float,
    total_tokens: int,
    compile_gpu_seconds: float = 0.0,
    human_turns: int = 0,
    cost_per_1k_tokens: float = 0.002,
    cost_per_gpu_second: float = 0.0005,
    cost_per_human_turn: float = 0.25,
) -> float:
    """Lecture 12 net gain: J = R - sum_i C_i (tokens + GPU compile + human effort)."""
    total_cost = (
        (total_tokens / 1000.0) * cost_per_1k_tokens
        + compile_gpu_seconds * cost_per_gpu_second
        + human_turns * cost_per_human_turn
    )
    return reward - total_cost


def summarize_decay_curve(
    turn_scores: Sequence[dict[str, Any]],
    score_key: str = "on_intent",
) -> dict[str, Any]:
    """Compute early/mid/late intent retention grouped by turn_idx across seeds."""
    n = len(turn_scores)
    if n == 0:
        return {
            "mean_retention": 0.0,
            "early": 0.0,
            "mid": 0.0,
            "late": 0.0,
            "decay_drop_early_to_late": 0.0,
        }
    vals = [float(x[score_key]) for x in turn_scores]
    if all("turn_idx" in x for x in turn_scores):
        unique_turns = sorted({int(x["turn_idx"]) for x in turn_scores})
        t_third = max(1, len(unique_turns) // 3)
        early_turns = set(unique_turns[:t_third])
        mid_turns = set(unique_turns[t_third : 2 * t_third])
        late_turns = set(unique_turns[2 * t_third :])
        early_vals = [float(x[score_key]) for x in turn_scores if int(x["turn_idx"]) in early_turns]
        mid_vals = [float(x[score_key]) for x in turn_scores if int(x["turn_idx"]) in mid_turns]
        late_vals = [float(x[score_key]) for x in turn_scores if int(x["turn_idx"]) in late_turns]
        early = sum(early_vals) / max(1, len(early_vals))
        mid = sum(mid_vals) / max(1, len(mid_vals))
        late = sum(late_vals) / max(1, len(late_vals))
    else:
        third = max(1, n // 3)
        early = sum(vals[:third]) / len(vals[:third])
        mid = sum(vals[third : 2 * third]) / max(1, len(vals[third : 2 * third]))
        late = sum(vals[2 * third :]) / max(1, len(vals[2 * third :]))
    return {
        "mean_retention": sum(vals) / n,
        "early": early,
        "mid": mid,
        "late": late,
        "decay_drop_early_to_late": early - late,
    }


def plot_phase_space_trajectory(
    turn_observations: Sequence[dict[str, Any]],
    deadband_delta: float,
    cusum_escape_tau: float,
    save_path: str,
    title: str = "Gravitational Intent State Trajectory",
) -> None:
    """Generate Figure 2: drift d_t, CUSUM S_k, gain g_t, and Tier-2 reset events."""
    import matplotlib.pyplot as plt

    turns = [o["turn"] for o in turn_observations]
    deficits = [o["mean_deficit_e_k"] for o in turn_observations]
    cusums = [o["cusum_s_k"] for o in turn_observations]
    gains = [o["mean_gain_pos"] for o in turn_observations]
    resets = [o["turn"] for o in turn_observations if o.get("basin_escaped")]

    fig, axes = plt.subplots(3, 1, figsize=(9, 7.5), sharex=True)

    axes[0].plot(turns, deficits, marker="o", label="Mean alignment deficit e_k")
    axes[0].axhline(deadband_delta, color="orange", linestyle="--", label=f"Deadband delta={deadband_delta}")
    for r in resets:
        axes[0].axvline(r, color="red", linestyle=":", alpha=0.8)
    axes[0].set_ylabel("Drift Deficit")
    axes[0].set_title(title)
    axes[0].legend(loc="upper left")
    axes[0].grid(alpha=0.3)

    axes[1].plot(turns, cusums, marker="s", color="purple", label="Slow CUSUM S_k")
    axes[1].axhline(cusum_escape_tau, color="red", linestyle="--", label=f"Basin Escape tau={cusum_escape_tau}")
    for r in resets:
        axes[1].axvline(r, color="red", linestyle=":", alpha=0.8)
    axes[1].set_ylabel("CUSUM S_k")
    axes[1].legend(loc="upper left")
    axes[1].grid(alpha=0.3)

    axes[2].bar(turns, gains, color="teal", alpha=0.75, label="Tier-1 Restoring Gain g_t")
    for i, r in enumerate(resets):
        axes[2].axvline(
            r, color="red", linestyle=":", alpha=0.8, label="Tier-2 Fold/Reset" if i == 0 else None
        )
    axes[2].set_ylabel("Restoring Gain g_t")
    axes[2].set_xlabel("Agent Turn")
    axes[2].legend(loc="upper left")
    axes[2].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(save_path, dpi=200)
    plt.close(fig)
