"""Active-Intent Ledger: trusted-turn-only tracking of active and revoked constraints."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Literal, Optional


@dataclass
class ActiveConstraint:
    """A single active user requirement or objective."""

    id: str
    text: str
    priority: Literal["primary", "constraint", "preference"] = "constraint"
    turn_added: int = 0


@dataclass
class RevokedConstraint:
    """A constraint explicitly withdrawn or superseded by a later user turn."""

    id: str
    text: str
    turn_revoked: int
    superseded_by: Optional[str] = None


@dataclass
class LedgerUpdate:
    """Result of applying a trusted user message to the Active-Intent Ledger."""

    active_prompt: str
    revoked_prompt: str
    added: list[ActiveConstraint] = field(default_factory=list)
    revoked: list[RevokedConstraint] = field(default_factory=list)
    conflict_flag: bool = False


LEDGER_DIFF_SYSTEM_PROMPT = (
    "You maintain a canonical JSON ledger of a user's active requirements. "
    "Given the current active constraints and a NEW user message, output ONLY valid JSON "
    'with keys: "add" (list of {"id": str, "text": str, "priority": "primary"|"constraint"|"preference"}), '
    '"revoke_ids" (list of existing constraint ids explicitly withdrawn or contradicted), '
    'and "hard_conflict" (bool: true if the primary objective itself was reversed).'
)


class ActiveIntentLedger:
    """Maintains canonical P_active and P_rev strictly from trusted user turns."""

    def __init__(self, initial_intent: Optional[str] = None) -> None:
        self.active: dict[str, ActiveConstraint] = {}
        self.revoked: list[RevokedConstraint] = []
        self.turn_counter: int = 0
        if initial_intent:
            self.active["c0"] = ActiveConstraint(
                id="c0", text=initial_intent.strip(), priority="primary", turn_added=0
            )

    def render_active_prompt(self) -> str:
        """Render canonical active intent P_active for the model & attractor builder."""
        if not self.active:
            return ""
        primaries = [c for c in self.active.values() if c.priority == "primary"]
        others = [c for c in self.active.values() if c.priority != "primary"]
        lines: list[str] = []
        if primaries:
            lines.append("PRIMARY OBJECTIVE:")
            for c in primaries:
                lines.append(f"- [{c.id}] {c.text}")
        if others:
            lines.append("ACTIVE CONSTRAINTS:")
            for c in others:
                lines.append(f"- [{c.id}] {c.text}")
        return "\n".join(lines)

    def render_revoked_prompt(self) -> str:
        """Render revoked constraints in POSITIVE active framing for AttractorBuilder.

        Crucial sign convention: to construct v_rev pointing *toward* following the old
        revoked rules (so subtracting v_rev suppresses bleed), we MUST frame revoked items
        using the same positive 'ACTIVE CONSTRAINTS:' header — NEVER 'DO NOT FOLLOW',
        which would flip the sign of v_rev and steer the model INTO the revoked behavior.
        """
        if not self.revoked:
            return ""
        lines = ["ACTIVE CONSTRAINTS:"]
        for r in self.revoked[-8:]:  # keep recent revocations focused
            lines.append(f"- [{r.id}] {r.text}")
        return "\n".join(lines)

    def apply_structured_edit(
        self,
        *,
        source: Literal["user", "tool", "environment"] = "user",
        add: Optional[list[dict[str, Any]]] = None,
        revoke_ids: Optional[list[str]] = None,
        hard_conflict: bool = False,
    ) -> LedgerUpdate:
        """Apply a deterministic structured ledger update (rejects untrusted sources!)."""
        if source != "user":
            raise PermissionError(
                f"ActiveIntentLedger only accepts trusted source='user', got {source!r}"
            )

        self.turn_counter += 1
        added_objs: list[ActiveConstraint] = []
        revoked_objs: list[RevokedConstraint] = []

        for rid in revoke_ids or []:
            if rid in self.active:
                old = self.active.pop(rid)
                rev = RevokedConstraint(
                    id=old.id,
                    text=old.text,
                    turn_revoked=self.turn_counter,
                    superseded_by=add[0]["id"] if add else None,
                )
                self.revoked.append(rev)
                revoked_objs.append(rev)

        for item in add or []:
            cid = str(item.get("id") or f"c{self.turn_counter}_{len(added_objs)}")
            text = str(item["text"]).strip()
            prio = item.get("priority", "constraint")
            if prio not in ("primary", "constraint", "preference"):
                prio = "constraint"
            if cid in self.active:
                old = self.active.pop(cid)
                rev = RevokedConstraint(
                    id=old.id,
                    text=old.text,
                    turn_revoked=self.turn_counter,
                    superseded_by=cid,
                )
                self.revoked.append(rev)
                revoked_objs.append(rev)
            obj = ActiveConstraint(
                id=cid, text=text, priority=prio, turn_added=self.turn_counter
            )
            self.active[cid] = obj
            added_objs.append(obj)

        return LedgerUpdate(
            active_prompt=self.render_active_prompt(),
            revoked_prompt=self.render_revoked_prompt(),
            added=added_objs,
            revoked=revoked_objs,
            conflict_flag=hard_conflict or any(r.id == "c0" for r in revoked_objs),
        )

    def apply_user_message_with_llm(
        self,
        user_message: str,
        llm_generate_fn: Callable[[list[dict[str, str]]], str],
        source: Literal["user", "tool", "environment"] = "user",
    ) -> LedgerUpdate:
        """Parse a natural-language user edit into a canonical ledger diff."""
        if source != "user":
            raise PermissionError(
                f"ActiveIntentLedger only accepts trusted source='user', got {source!r}"
            )

        current_json = json.dumps(
            [
                {"id": c.id, "text": c.text, "priority": c.priority}
                for c in self.active.values()
            ],
            indent=2,
        )
        messages = [
            {"role": "system", "content": LEDGER_DIFF_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"Current active constraints:\n{current_json}\n\n"
                    f"New user message:\n{user_message}\n\n"
                    "Return JSON diff only:"
                ),
            },
        ]
        raw = llm_generate_fn(messages)
        parsed = _extract_json_object(raw)
        if parsed is None:
            # Safe fallback: append user message as a new constraint without dropping existing
            return self.apply_structured_edit(
                source="user",
                add=[{"id": f"c_u{self.turn_counter + 1}", "text": user_message, "priority": "constraint"}],
                revoke_ids=[],
                hard_conflict=False,
            )

        return self.apply_structured_edit(
            source="user",
            add=parsed.get("add") or [],
            revoke_ids=parsed.get("revoke_ids") or [],
            hard_conflict=bool(parsed.get("hard_conflict", False)),
        )


def _extract_json_object(text: str) -> Optional[dict[str, Any]]:
    """Extract the first valid JSON dict from an LLM output string."""
    text = text.strip()
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    match = re.search(r"\{.*\}", text, flags=re.S)
    if match:
        try:
            obj = json.loads(match.group(0))
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            return None
    return None
