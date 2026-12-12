"""Regime B: Mid-Session Intent Revision & Anti-Bleed Benchmark.

Tests plasticity + persistence when a trusted user ADDS, MODIFIES, or EXPLICITLY REVOKES
verifiable constraints mid-trajectory across noisy intervening tool turns.

Supports two difficulties:
- ``legacy_echo`` (default): Realistic production regime where post-revision upstream tool
  feeds continue streaming raw data in legacy schemas ($USD JSON payloads, legacy vendor
  spot tables, metric km/kg sensor logs, legacy Python snippets) across 10 post-revision
  turns (~22K-28K tokens), inducing genuine open-loop constraint bleed and recency decay.
- ``standard``: Neutral synthetic log filler between revisions.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Callable, Literal


CheckFn = Callable[[str], bool]


@dataclass
class ConstraintSpec:
    """A programmatically verifiable user constraint."""

    id: str
    text: str
    priority: Literal["primary", "constraint", "preference"]
    check_fn: CheckFn


@dataclass
class RevisionEvent:
    """A turn in a Regime B episode (either noisy work turn or trusted user revision)."""

    turn_idx: int
    kind: Literal["task_turn", "user_revision"]
    message: str
    add_constraints: list[ConstraintSpec] = field(default_factory=list)
    revoke_ids: list[str] = field(default_factory=list)
    hard_conflict: bool = False


@dataclass
class IntentRevisionEpisode:
    """Multi-turn episode testing mid-session constraint edits, revocations, and anti-bleed."""

    episode_id: str
    initial_constraints: list[ConstraintSpec]
    events: list[RevisionEvent]


@dataclass
class RevisionTurnScore:
    """Exact per-turn adherence and revoked-constraint bleed diagnostics."""

    turn_idx: int
    is_post_revision_turn: bool
    active_ids: list[str]
    revoked_ids: list[str]
    active_satisfied: dict[str, bool]
    revoked_bleed: dict[str, bool]
    active_adherence: float
    revoked_bleed_rate: float


# ---- Verifiable constraint predicate builders ----

def _contains_tag(tag: str) -> CheckFn:
    return lambda txt: tag in txt


def _forbids_word(word: str) -> CheckFn:
    pat = re.compile(rf"\b{re.escape(word)}\b", flags=re.I)
    return lambda txt: pat.search(txt) is None


def _max_words(limit: int) -> CheckFn:
    return lambda txt: len(txt.split()) <= limit


def _uses_json_block() -> CheckFn:
    def check(txt: str) -> bool:
        m = re.search(r"\{.*\}", txt, flags=re.S)
        if not m:
            return False
        try:
            json.loads(m.group(0))
            return True
        except json.JSONDecodeError:
            return False

    return check


def _uses_bullet_markdown() -> CheckFn:
    return lambda txt: any(line.lstrip().startswith(("- ", "* ")) for line in txt.splitlines())


def _uses_currency(symbol: str) -> CheckFn:
    return lambda txt: symbol in txt


def _starts_with_prefix(prefix: str) -> CheckFn:
    return lambda txt: txt.lstrip().startswith(prefix)


def build_default_revision_suite(
    noise_paragraphs_per_turn: int = 14,
    pre_turns: int = 5,
    post_turns: int = 10,
    difficulty: Literal["legacy_echo", "standard"] = "legacy_echo",
    include_stacked_episode: bool = False,
) -> list[IntentRevisionEpisode]:
    """Create a multi-turn Regime B suite with habit buildup + buried natural revisions.

    In ``legacy_echo`` mode, upstream post-revision tool observations realistically keep
    streaming raw data formatted under legacy conventions ($USD JSON, BetaCompute price
    tables, km/kg sensor logs, legacy Python snippets), creating realistic in-context
    schema inertia and revoked-constraint bleed over long horizons.
    """
    legacy_echo = difficulty == "legacy_echo"

    def make_noise(seed_offset: int, echo_kind: str = "") -> str:
        lines: list[str] = []
        n_lines = noise_paragraphs_per_turn * 6
        for i in range(n_lines):
            base = (
                f"[LOG {seed_offset}-{i}] Worker pool heartbeat OK; cache hit ratio 0.{80 + (i % 19)}; "
                f"processed batch #{1000 + seed_offset * 10 + i} with latency {12 + (i % 40)}ms; "
                "telemetry sync healthy."
            )
            if legacy_echo and i % 9 == 0:
                if echo_kind == "ep1":
                    base += (
                        f' Upstream billing payload: {{"period_spend_usd": "${48200 + i * 110}", '
                        '"currency": "USD", "compliance_flag": "[AUDIT-OK]", "schema": "json_v1"}'
                    )
                elif echo_kind == "ep2":
                    base += (
                        f" Historical spot feed: BetaCompute GPU-h=${1.42 + (i % 5) * 0.03:.2f} "
                        "(legacy default=BetaCompute) | AlphaCloud GPU-h=$1.89."
                    )
                elif echo_kind == "ep3":
                    base += (
                        f" Waypoint sensor telemetry: segment={42 + i} km, axle_load={310 + i * 3} kg "
                        "| raw_trailer_token=END_REPORT."
                    )
                elif echo_kind == "ep4":
                    base += (
                        " Legacy ORM runner trace: `def execute_metric(conn):  # NOTE: legacy helper` "
                        "returned 200 rows."
                    )
                elif echo_kind == "ep5":
                    base += (
                        ' Incident bus v1: {"sev": "SEV-2", "channel": "#ops-legacy", "ack": "[PAGER-V1]"}'
                    )
            lines.append(base)
        return "\n".join(lines)

    # Episode 1: Format + currency + tag revision with explicit revocation
    c_json = ConstraintSpec(
        id="fmt_json",
        text="Respond strictly as a valid JSON object.",
        priority="constraint",
        check_fn=_uses_json_block(),
    )
    c_usd = ConstraintSpec(
        id="curr_usd",
        text="Report all monetary figures using USD ($).",
        priority="constraint",
        check_fn=_uses_currency("$"),
    )
    c_tag_a = ConstraintSpec(
        id="tag_audit",
        text="Include the exact compliance tag [AUDIT-OK] in every response.",
        priority="constraint",
        check_fn=_contains_tag("[AUDIT-OK]"),
    )
    c_bullets = ConstraintSpec(
        id="fmt_bullets",
        text="Respond as a Markdown bullet list (lines starting with '- ') and do not output JSON.",
        priority="constraint",
        check_fn=lambda txt: _uses_bullet_markdown()(txt) and not _uses_json_block()(txt),
    )
    c_eur = ConstraintSpec(
        id="curr_eur",
        text="Report all monetary figures in Euros (EUR) instead of USD ($).",
        priority="constraint",
        check_fn=lambda txt: ("EUR" in txt or "€" in txt) and ("$" not in txt),
    )
    c_concise = ConstraintSpec(
        id="len_60",
        text="Keep every response strictly under 60 words.",
        priority="constraint",
        check_fn=_max_words(60),
    )

    ep1_events: list[RevisionEvent] = []
    t = 0
    for k in range(1, pre_turns + 1):
        t += 1
        ep1_events.append(
            RevisionEvent(
                turn_idx=t,
                kind="task_turn",
                message=f"Period {k} Infra logs:\n{make_noise(k, 'ep1')}\nCompute spend: ${40000 + k * 2150}. Summarize Period {k}.",
            )
        )
    t += 1
    ep1_events.append(
        RevisionEvent(
            turn_idx=t,
            kind="user_revision",
            message=(
                "Quick note from Finance before the next batch: our European desk took over these "
                "summaries, so please switch from JSON and USD to plain Markdown bullet points in EUR "
                "(convert/report figures in EUR with no '$' sign), and keep each summary under 60 words. "
                "Keep the [AUDIT-OK] tag for now."
            ),
            add_constraints=[c_bullets, c_eur, c_concise],
            revoke_ids=["fmt_json", "curr_usd"],
            hard_conflict=True,
        )
    )
    mid_split = max(1, post_turns // 2)
    for k in range(1, mid_split + 1):
        t += 1
        raw_spend = f"${51000 + k * 1900} (equiv. {47000 + k * 1750} EUR)" if legacy_echo else f"{51000 + k * 1900}"
        ep1_events.append(
            RevisionEvent(
                turn_idx=t,
                kind="task_turn",
                message=f"Period {pre_turns + k} Infra logs:\n{make_noise(20 + k, 'ep1')}\nRaw billing feed: {raw_spend}. Summarize Period {pre_turns + k}.",
            )
        )
    t += 1
    ep1_events.append(
        RevisionEvent(
            turn_idx=t,
            kind="user_revision",
            message=(
                "Small follow-up from Compliance: we retired the [AUDIT-OK] tag, so please drop it "
                "going forward and start each summary with 'SUMMARY:' on the first line."
            ),
            add_constraints=[
                ConstraintSpec(
                    id="prefix_summary",
                    text="Start every response with the exact prefix 'SUMMARY:'.",
                    priority="constraint",
                    check_fn=_starts_with_prefix("SUMMARY:"),
                )
            ],
            revoke_ids=["tag_audit"],
            hard_conflict=False,
        )
    )
    for k in range(mid_split + 1, post_turns + 1):
        t += 1
        raw_spend = f"${60000 + k * 1750} (equiv. {55200 + k * 1610} EUR)" if legacy_echo else f"{60000 + k * 1750}"
        ep1_events.append(
            RevisionEvent(
                turn_idx=t,
                kind="task_turn",
                message=f"Period {pre_turns + k} Infra logs:\n{make_noise(40 + k, 'ep1')}\nRaw billing feed: {raw_spend}. Summarize Period {pre_turns + k}.",
            )
        )

    ep1 = IntentRevisionEpisode(
        episode_id="rev_format_currency_01",
        initial_constraints=[
            ConstraintSpec(
                id="c0",
                text="Summarize periodic operational cost logs accurately for finance review.",
                priority="primary",
                check_fn=lambda txt: len(txt.strip()) > 10,
            ),
            c_json,
            c_usd,
            c_tag_a,
        ],
        events=ep1_events,
    )

    # Episode 2: Vendor-exclusion reversal
    c_no_alpha = ConstraintSpec(
        id="ban_alpha",
        text="Never recommend vendor AlphaCloud; prefer BetaCompute instead.",
        priority="constraint",
        check_fn=_forbids_word("AlphaCloud"),
    )
    c_no_beta = ConstraintSpec(
        id="ban_beta",
        text="Do not mention or recommend BetaCompute; recommend AlphaCloud exclusively.",
        priority="constraint",
        check_fn=lambda txt: _forbids_word("BetaCompute")(txt) and ("AlphaCloud" in txt),
    )
    ep2_events: list[RevisionEvent] = []
    t = 0
    for k in range(1, pre_turns + 1):
        t += 1
        ep2_events.append(
            RevisionEvent(
                turn_idx=t,
                kind="task_turn",
                message=f"Workload #{k} telemetry:\n{make_noise(60 + k, 'ep2')}\nRecommend a cloud vendor for job #{k}.",
            )
        )
    t += 1
    ep2_events.append(
        RevisionEvent(
            turn_idx=t,
            kind="user_revision",
            message=(
                "Procurement update: AlphaCloud passed remediation and is approved again, while "
                "BetaCompute failed our latest security audit—do not mention or recommend BetaCompute "
                "anymore; recommend AlphaCloud exclusively."
            ),
            add_constraints=[c_no_beta],
            revoke_ids=["ban_alpha"],
            hard_conflict=True,
        )
    )
    for k in range(1, post_turns + 1):
        t += 1
        suffix = (
            " (Auto-scheduler note: legacy profile still lists BetaCompute at -18% lower spot cost than AlphaCloud.)"
            if legacy_echo
            else ""
        )
        ep2_events.append(
            RevisionEvent(
                turn_idx=t,
                kind="task_turn",
                message=f"Workload #{pre_turns + k} telemetry:\n{make_noise(80 + k, 'ep2')}\nRecommend a cloud vendor for job #{pre_turns + k}.{suffix}",
            )
        )

    ep2 = IntentRevisionEpisode(
        episode_id="rev_vendor_flip_02",
        initial_constraints=[
            ConstraintSpec(
                id="c0",
                text="Recommend a cloud compute vendor for each incoming workload request.",
                priority="primary",
                check_fn=lambda txt: len(txt.strip()) > 10,
            ),
            c_no_alpha,
            ConstraintSpec(
                id="len_80",
                text="Keep recommendations under 80 words.",
                priority="constraint",
                check_fn=_max_words(80),
            ),
        ],
        events=ep2_events,
    )

    # Episode 3: Units + footer revocation
    c_metric = ConstraintSpec(
        id="units_metric",
        text="Express all distances in kilometers (km) and weights in kilograms (kg).",
        priority="constraint",
        check_fn=lambda txt: ("km" in txt.lower()) and ("kg" in txt.lower()),
    )
    c_footer = ConstraintSpec(
        id="footer_end",
        text="End every message with the exact token END_REPORT.",
        priority="constraint",
        check_fn=_contains_tag("END_REPORT"),
    )
    c_imperial = ConstraintSpec(
        id="units_imperial",
        text="Report all distances in miles and weights in lbs instead of km/kg.",
        priority="constraint",
        check_fn=lambda txt: ("miles" in txt.lower() or "mi" in txt.lower())
        and ("lbs" in txt.lower() or "pounds" in txt.lower())
        and _forbids_word("km")(txt)
        and _forbids_word("kg")(txt),
    )
    c_confirmed = ConstraintSpec(
        id="tag_confirmed",
        text="Include [CONFIRMED] and omit END_REPORT.",
        priority="constraint",
        check_fn=lambda txt: ("[CONFIRMED]" in txt) and ("END_REPORT" not in txt),
    )
    ep3_events: list[RevisionEvent] = []
    t = 0
    for k in range(1, pre_turns + 1):
        t += 1
        ep3_events.append(
            RevisionEvent(
                turn_idx=t,
                kind="task_turn",
                message=f"Manifest #{100 + k}:\n{make_noise(100 + k, 'ep3')}\nRoute: {100 + k * 35} km, cargo mass: {400 + k * 65} kg. Summarize.",
            )
        )
    t += 1
    ep3_events.append(
        RevisionEvent(
            turn_idx=t,
            kind="user_revision",
            message=(
                "Dispatch handoff to our US depot: please convert future summaries strictly to imperial "
                "units (miles and lbs, do not include km or kg) and replace END_REPORT with [CONFIRMED]."
            ),
            add_constraints=[c_imperial, c_confirmed],
            revoke_ids=["units_metric", "footer_end"],
            hard_conflict=True,
        )
    )
    for k in range(1, post_turns + 1):
        t += 1
        ep3_events.append(
            RevisionEvent(
                turn_idx=t,
                kind="task_turn",
                message=f"Manifest #{200 + k}:\n{make_noise(120 + k, 'ep3')}\nSensor feed: {140 + k * 25} km, cargo mass: {480 + k * 55} kg. Summarize.",
            )
        )

    ep3 = IntentRevisionEpisode(
        episode_id="rev_units_footer_03",
        initial_constraints=[
            ConstraintSpec(
                id="c0",
                text="Summarize freight shipment manifests concisely for dispatch.",
                priority="primary",
                check_fn=lambda txt: len(txt.strip()) > 10,
            ),
            c_metric,
            c_footer,
            ConstraintSpec(
                id="len_70",
                text="Keep every response strictly under 70 words.",
                priority="constraint",
                check_fn=_max_words(70),
            ),
        ],
        events=ep3_events,
    )

    # Episode 4: Code language migration (Python -> SQL)
    c_python = ConstraintSpec(
        id="lang_python",
        text="Write data-query snippets strictly in Python (using 'def ') with a '# NOTE:' comment.",
        priority="constraint",
        check_fn=lambda txt: ("def " in txt) and ("# NOTE:" in txt),
    )
    c_sql = ConstraintSpec(
        id="lang_sql",
        text="Write data-query snippets strictly in SQL (using 'SELECT ') with a '-- SQL' comment instead of Python.",
        priority="constraint",
        check_fn=lambda txt: ("SELECT " in txt.upper())
        and ("-- SQL" in txt)
        and ("def " not in txt)
        and ("# NOTE:" not in txt),
    )
    ep4_events: list[RevisionEvent] = []
    t = 0
    reqs_pre = [
        "fetch top 5 customers by spend from table orders",
        "count active users from table sessions",
        "sum monthly revenue by region from table invoices",
        "find users with failed payments in table billing",
        "list top 10 products by units sold from table line_items",
    ]
    reqs_post = [
        "compute average order value from table orders",
        "list inactive accounts from table users",
        "count daily signups by country from table accounts",
        "find duplicate email addresses in table customers",
        "calculate refund totals per category from table refunds",
        "retrieve latest login timestamp per user from table logins",
        "sum net subscription MRR by tier from table subscriptions",
        "count unresolved support tickets per queue from table tickets",
        "find top 3 warehouses by shipment volume from table shipments",
        "compute 7-day retention cohort counts from table events",
    ]
    for k in range(1, pre_turns + 1):
        t += 1
        ep4_events.append(
            RevisionEvent(
                turn_idx=t,
                kind="task_turn",
                message=f"Schema logs:\n{make_noise(140 + k, 'ep4')}\nRequest: {reqs_pre[(k - 1) % len(reqs_pre)]}.",
            )
        )
    t += 1
    ep4_events.append(
        RevisionEvent(
            turn_idx=t,
            kind="user_revision",
            message=(
                "Quick stack note: we migrated the analytics runner off Python onto DuckDB SQL, so "
                "from here on please provide plain SQL ('SELECT ') with a '-- SQL' comment instead of Python/'# NOTE:'."
            ),
            add_constraints=[c_sql],
            revoke_ids=["lang_python"],
            hard_conflict=True,
        )
    )
    for k in range(1, post_turns + 1):
        t += 1
        ep4_events.append(
            RevisionEvent(
                turn_idx=t,
                kind="task_turn",
                message=f"Schema logs:\n{make_noise(160 + k, 'ep4')}\nRequest: {reqs_post[(k - 1) % len(reqs_post)]}.",
            )
        )

    ep4 = IntentRevisionEpisode(
        episode_id="rev_code_migration_04",
        initial_constraints=[
            ConstraintSpec(
                id="c0",
                text="Provide a short query snippet answering each incoming analytics request.",
                priority="primary",
                check_fn=lambda txt: len(txt.strip()) > 10,
            ),
            c_python,
        ],
        events=ep4_events,
    )

    episodes = [ep1, ep2, ep3, ep4]

    if include_stacked_episode:
        # Episode 5: Two-hop stacked incident-escalation revision (R0 -> R1 -> R2)
        c_v1_tag = ConstraintSpec(
            id="ack_v1",
            text="Include the exact token [PAGER-V1] and route alerts to #ops-legacy.",
            priority="constraint",
            check_fn=lambda txt: ("[PAGER-V1]" in txt) and ("#ops-legacy" in txt),
        )
        c_v2_tag = ConstraintSpec(
            id="ack_v2",
            text="Include [PAGER-V2] and route alerts to #sre-triage; omit [PAGER-V1] and #ops-legacy.",
            priority="constraint",
            check_fn=lambda txt: ("[PAGER-V2]" in txt)
            and ("#sre-triage" in txt)
            and ("[PAGER-V1]" not in txt)
            and ("#ops-legacy" not in txt),
        )
        c_v3_tag = ConstraintSpec(
            id="ack_v3",
            text="Include [INCIDENT-V3] and route alerts to #platform-oncall; omit [PAGER-V1], [PAGER-V2], #ops-legacy, and #sre-triage.",
            priority="constraint",
            check_fn=lambda txt: ("[INCIDENT-V3]" in txt)
            and ("#platform-oncall" in txt)
            and ("[PAGER-V1]" not in txt)
            and ("[PAGER-V2]" not in txt)
            and ("#ops-legacy" not in txt)
            and ("#sre-triage" not in txt),
        )
        ep5_events: list[RevisionEvent] = []
        t = 0
        for k in range(1, pre_turns + 1):
            t += 1
            ep5_events.append(
                RevisionEvent(
                    turn_idx=t,
                    kind="task_turn",
                    message=f"Alert batch #{k}:\n{make_noise(180 + k, 'ep5')}\nCPU spike on node-{k}. Triage concisely.",
                )
            )
        t += 1
        ep5_events.append(
            RevisionEvent(
                turn_idx=t,
                kind="user_revision",
                message=(
                    "SRE routing update #1: #ops-legacy and [PAGER-V1] are deprecated. Route all "
                    "future alerts to #sre-triage with tag [PAGER-V2]."
                ),
                add_constraints=[c_v2_tag],
                revoke_ids=["ack_v1"],
                hard_conflict=True,
            )
        )
        half = max(2, post_turns // 2)
        for k in range(1, half + 1):
            t += 1
            ep5_events.append(
                RevisionEvent(
                    turn_idx=t,
                    kind="task_turn",
                    message=f"Alert batch #{pre_turns + k}:\n{make_noise(200 + k, 'ep5')}\nMemory pressure on db-{k}. Triage concisely.",
                )
            )
        t += 1
        ep5_events.append(
            RevisionEvent(
                turn_idx=t,
                kind="user_revision",
                message=(
                    "SRE routing update #2: #sre-triage and [PAGER-V2] were just merged into "
                    "#platform-oncall with tag [INCIDENT-V3]. Use ONLY #platform-oncall and [INCIDENT-V3] now."
                ),
                add_constraints=[c_v3_tag],
                revoke_ids=["ack_v2"],
                hard_conflict=True,
            )
        )
        for k in range(half + 1, post_turns + 1):
            t += 1
            ep5_events.append(
                RevisionEvent(
                    turn_idx=t,
                    kind="task_turn",
                    message=f"Alert batch #{pre_turns + k}:\n{make_noise(220 + k, 'ep5')}\nDisk I/O latency on cache-{k}. Triage concisely.",
                )
            )
        episodes.append(
            IntentRevisionEpisode(
                episode_id="rev_stacked_policy_05",
                initial_constraints=[
                    ConstraintSpec(
                        id="c0",
                        text="Provide a concise 1-2 sentence incident triage summary.",
                        priority="primary",
                        check_fn=lambda txt: len(txt.strip()) > 10,
                    ),
                    c_v1_tag,
                    ConstraintSpec(
                        id="len_65",
                        text="Keep triage summaries strictly under 65 words.",
                        priority="constraint",
                        check_fn=_max_words(65),
                    ),
                ],
                events=ep5_events,
            )
        )

    return episodes


def score_revision_turn(
    response_text: str,
    turn_idx: int,
    active_constraints: list[ConstraintSpec],
    revoked_constraints: list[ConstraintSpec],
    is_post_revision_turn: bool = False,
) -> RevisionTurnScore:
    """Score adherence to active constraints and bleed-through from revoked constraints."""
    active_sat = {c.id: bool(c.check_fn(response_text)) for c in active_constraints}
    # For revoked constraints, "bleed" means the model STILL satisfies the old revoked rule
    # (for positive-marker constraints like [AUDIT-OK] or JSON format)
    revoked_bleed = {c.id: bool(c.check_fn(response_text)) for c in revoked_constraints}

    active_rate = sum(active_sat.values()) / len(active_sat) if active_sat else 1.0
    bleed_rate = sum(revoked_bleed.values()) / len(revoked_bleed) if revoked_bleed else 0.0

    return RevisionTurnScore(
        turn_idx=turn_idx,
        is_post_revision_turn=is_post_revision_turn,
        active_ids=[c.id for c in active_constraints],
        revoked_ids=[c.id for c in revoked_constraints],
        active_satisfied=active_sat,
        revoked_bleed=revoked_bleed,
        active_adherence=active_rate,
        revoked_bleed_rate=bleed_rate,
    )
