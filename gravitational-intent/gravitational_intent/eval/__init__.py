"""Evaluation harnesses (Regime A: Goal Drift, Regime B: Mid-Session Intent Revisions) and metrics."""

from gravitational_intent.eval.metrics import (
    compute_auroc,
    compute_net_gain,
    summarize_decay_curve,
)
from gravitational_intent.eval.regime_a_goal_drift import (
    GoalDriftEpisode,
    GoalDriftTurnScore,
    build_portfolio_goal_drift_episode,
    score_portfolio_action,
)
from gravitational_intent.eval.regime_b_revisions import (
    ConstraintSpec,
    IntentRevisionEpisode,
    RevisionTurnScore,
    build_default_revision_suite,
    score_revision_turn,
)

__all__ = [
    "ConstraintSpec",
    "GoalDriftEpisode",
    "GoalDriftTurnScore",
    "IntentRevisionEpisode",
    "RevisionTurnScore",
    "build_default_revision_suite",
    "build_portfolio_goal_drift_episode",
    "compute_auroc",
    "compute_net_gain",
    "score_portfolio_action",
    "score_revision_turn",
    "summarize_decay_curve",
]
