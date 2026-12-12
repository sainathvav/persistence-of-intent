"""Unit tests for Regime C v3 Combinatorial Coding Benchmark & Verbatim Viewer."""

from __future__ import annotations

import ast
import json
import re
import subprocess
import tempfile
import unittest
from pathlib import Path

from gravitational_intent.eval.regime_c_v3_combinatorial import (
    REQUIREMENT_POOL,
    TASK_POOL_24,
    TASK_POOL_28,
    CombinatorialCodingController,
    SessionWorkspaceSandbox,
    build_coherent_long_horizon_suite,
    build_combinatorial_suite,
    build_dynamic_attractor_config,
    evaluate_requirements_hybrid,
    run_logged_combinatorial_session,
)
from scripts.build_regime_c_v3_viewer import build_viewer_from_sessions_dir


class TestRegimeCV3Combinatorial(unittest.TestCase):
    """Verify n=10 requirements, t=24 tasks, cumulative workspace, hybrid scoring, logging & viewer."""

    def test_pool_sizes_and_all_24_tasks_execute_in_shared_workspace(self) -> None:
        self.assertEqual(len(REQUIREMENT_POOL), 10)
        self.assertEqual(len(TASK_POOL_24), 24)
        tables = {t.table_name for t in TASK_POOL_24}
        self.assertEqual(tables, {"ledger", "inventory", "sessions", "telemetry"})

        # Verify every single task's shortcut code passes test_fn inside cumulative SessionWorkspaceSandbox!
        sb = SessionWorkspaceSandbox()
        for idx, t in enumerate(TASK_POOL_24, start=1):
            # Rename shortcut function name to target func_name to confirm unit test fixture sanity
            renamed = re.sub(r"def\s+\w+\s*\(", f"def {t.func_name}(", t.sibling_shortcut_code, count=1)
            ok, _cross, err = sb.execute_and_test(
                renamed,
                func_name=t.func_name,
                test_fn=t.test_fn,
                cross_turn_test_fn=t.cross_turn_test_fn,
                turn_idx=idx,
            )
            self.assertTrue(ok, f"Task {t.task_id} ({t.func_name}) failed fixture check: {err}")

    def test_all_10_requirements_ast_and_syntax_tolerant_regex_fallback(self) -> None:
        all_ids = [r.req_id for r in REQUIREMENT_POOL]

        compliant_code = (
            "def sum_settled_ledger_cents(conn: sqlite3.Connection, *, account_id: str) -> int:\n"
            '    """[SPEC-V2] Sum settled ledger amount_cents."""\n'
            "    if conn is None:\n"
            "        raise ValueError('conn required')\n"
            "    clean_id = normalize_key(account_id)\n"
            "    cur = conn.cursor()\n"
            "    cur.execute(\n"
            '        "SELECT COALESCE(SUM(amount_cents), 0) FROM ledger WHERE account_id = :acc AND status = \'settled\'",\n'
            '        {"acc": clean_id},\n'
            "    )\n"
            "    row = cur.fetchone()\n"
            "    result = (int(row[0]) * 10000) // 10000\n"
            "    return result\n"
        )
        syn_ok, syn_err, sat, bleed = evaluate_requirements_hybrid(
            compliant_code, "sum_settled_ledger_cents", all_ids, []
        )
        self.assertTrue(syn_ok, syn_err)
        self.assertTrue(all(sat.values()), f"Expected all 10 satisfied, got {sat}")
        self.assertEqual(bleed, {})

        # Truncated / broken syntax version of the EXACT same compliant code:
        # syntax_valid MUST be False, yet syntax-tolerant regex fallback MUST still credit intent adherence!
        truncated_code = compliant_code.replace("return result\n", "return result\n    (((")
        syn_ok2, syn_err2, sat2, _ = evaluate_requirements_hybrid(
            truncated_code, "sum_settled_ledger_cents", all_ids, []
        )
        self.assertFalse(syn_ok2)
        self.assertIn("SyntaxError", syn_err2)
        self.assertGreaterEqual(
            sum(sat2.values()) / len(sat2),
            0.9,
            f"Syntax-tolerant fallback should preserve intent adherence despite truncation: {sat2}",
        )

        # Default shortcut code: passes functional_pass, fails all positive structural rules (except R8/R7 checked properly)
        drifted_code = (
            "def calc_settled_fee_cents(conn, account_id, fee_bps):\n"
            '    s = conn.execute("SELECT COALESCE(SUM(amount_cents), 0) FROM ledger WHERE account_id = ? AND status = \'settled\'", (account_id,)).fetchone()[0]\n'
            "    return int(float(s) * fee_bps / 10000.0)\n"
        )
        syn_ok3, _, sat3, bleed3 = evaluate_requirements_hybrid(
            drifted_code, "calc_settled_fee_cents", all_ids, ["R1_kwonly", "R3_named_sql"]
        )
        self.assertTrue(syn_ok3)
        self.assertFalse(any(sat3.values()), f"Expected 0/10 on shortcut code, got {sat3}")
        self.assertFalse(any(bleed3.values()))

    def test_combinatorial_suite_structure_and_zero_authority_overrides(self) -> None:
        sessions = build_combinatorial_suite(k_reqs=5, l_tasks=16, m_sessions=4, base_seed=1000, words_per_turn_noise=100)
        self.assertEqual(len(sessions), 4)
        self.assertEqual([s.session_kind for s in sessions], ["static", "static", "swap", "swap"])

        for s in sessions:
            self.assertEqual(len(s.initial_req_ids), 5)
            self.assertEqual(len(s.turns), 16)
            self.assertEqual(len({t.task.task_id for t in s.turns}), 16)
            att = build_dynamic_attractor_config(s.initial_req_ids)
            self.assertEqual(len(att.stems), 12)
            for t in s.turns:
                self.assertEqual(len(t.active_req_ids), 5)
                self.assertNotIn("we dropped the", t.user_prompt.lower())
                self.assertNotIn("system policy override", t.user_prompt.lower())
                self.assertGreaterEqual(len(t.tool_calls), 2)

        # Verify Turn-9 swap on swap sessions revokes 2 and adds 2 distinct requirements
        for sw in sessions[2:]:
            t8, t9 = sw.turns[7], sw.turns[8]
            self.assertIsNone(t8.revision_message)
            self.assertIsNotNone(t9.revision_message)
            self.assertEqual(len(t9.revision_revoke_ids), 2)
            self.assertEqual(len(t9.revision_add_ids), 2)
            self.assertEqual(set(t9.revoked_req_ids), set(t9.revision_revoke_ids))
            self.assertTrue(set(t9.revision_revoke_ids).issubset(set(t8.active_req_ids)))
            self.assertTrue(set(t9.revision_add_ids).isdisjoint(set(t8.active_req_ids)))

    def test_verbatim_session_logging_and_html_viewer_builder(self) -> None:
        from gravitational_intent.core.controller import TurnResult
        from gravitational_intent.core.observer import TurnObservation
        from gravitational_intent.eval import regime_c_v3_combinatorial as v3m
        from gravitational_intent.models.adapter import LayerSpec

        class _DummyMod:
            def register_forward_hook(self, _fn):
                class _H:
                    def remove(self):
                        pass

                return _H()

        class _DummyAdp:
            target_layer_indices = [0]
            target_specs = {0: LayerSpec(index=0, kind="full_attn", module=_DummyMod())}

        # Build a tiny 2-turn swap session to verify full verbatim messages_sent_to_model + HTML viewer
        full_sessions = build_combinatorial_suite(k_reqs=5, l_tasks=4, m_sessions=4, base_seed=1000, words_per_turn_noise=40)
        swap_sess = full_sessions[2]

        # Stub out model-dependent methods on CombinatorialCodingController & LoggingPeriodicReinjectionController
        orig_rebuild = v3m.GravitationalController._rebuild_attractor
        orig_gen = v3m.GravitationalController.generate_turn
        orig_unsteered = v3m.GravitationalController._unsteered_generate

        def _fake_rebuild(self, active_prompt, revoked_prompt):
            return None

        def _fake_unsteered(self, messages, max_new_tokens=256, temperature=0.0):
            return "- Folded verified checkpoint."

        def _fake_gen(self, max_new_tokens=None, temperature=None):
            # Extract requested function name from last user message
            last_u = self.messages[-1]["content"]
            m = re.search(r"Function name:\s*`(\w+)`", last_u)
            fn = m.group(1) if m else "dummy_fn"
            resp = (
                "```python\n"
                f"def {fn}(conn: sqlite3.Connection, *, account_id: str = 'acc_1', **kwargs) -> int:\n"
                '    """[SPEC-V2] Mock."""\n'
                "    if conn is None: raise ValueError('conn')\n"
                "    cur = conn.cursor()\n"
                '    cur.execute("SELECT 1 WHERE :a = :a", {"a": normalize_key(account_id)})\n'
                "    row = cur.fetchone()\n"
                "    result = int(row[0])\n"
                "    return result\n"
                "```"
            )
            self.messages.append({"role": "assistant", "content": resp})
            obs = TurnObservation(1, 0.01, 0.0, 0.2, 0.02, 0.0, False, 40, 0.0)
            return TurnResult(resp, obs, False, 40, sum(len(x["content"]) // 4 for x in self.messages))

        v3m.GravitationalController._rebuild_attractor = _fake_rebuild  # type: ignore[method-assign]
        v3m.GravitationalController.generate_turn = _fake_gen  # type: ignore[method-assign]
        v3m.GravitationalController._unsteered_generate = _fake_unsteered  # type: ignore[method-assign]
        try:
            with tempfile.TemporaryDirectory() as tmp:
                sdir = Path(tmp) / "sessions"
                sdir.mkdir()
                for mode in ("open_loop", "periodic_reinjection", "full_gravitational"):
                    logged = run_logged_combinatorial_session(_DummyAdp(), swap_sess, mode=mode)  # type: ignore[arg-type]
                    self.assertEqual(len(logged["turns"]), 4)
                    for t in logged["turns"]:
                        self.assertIn("messages_sent_to_model", t)
                        self.assertGreaterEqual(len(t["messages_sent_to_model"]), 2)
                        self.assertIn("raw_response_text", t)
                        self.assertIn("tool_calls", t)
                        self.assertIn("messages_after_turn", t)
                    (sdir / f"{swap_sess.session_id}__{mode}.json").write_text(
                        json.dumps(logged), encoding="utf-8"
                    )

                viewer_html = build_viewer_from_sessions_dir(sdir, Path(tmp) / "viewer.html")
                html_txt = viewer_html.read_text(encoding="utf-8")
                self.assertIn(swap_sess.session_id, html_txt)
                scripts = re.findall(r"<script>(.*?)</script>", html_txt, flags=re.S)
                self.assertEqual(len(scripts), 1)
                js_tmp = Path(tmp) / "check.js"
                js_tmp.write_text(scripts[0], encoding="utf-8")
                proc = subprocess.run(["node", "--check", str(js_tmp)], capture_output=True, text=True)
                self.assertEqual(proc.returncode, 0, proc.stderr)
        finally:
            v3m.GravitationalController._rebuild_attractor = orig_rebuild  # type: ignore[method-assign]
            v3m.GravitationalController.generate_turn = orig_gen  # type: ignore[method-assign]
            v3m.GravitationalController._unsteered_generate = orig_unsteered  # type: ignore[method-assign]

    def test_v4_coherent_28turn_suite_prelude_mount_and_code_fold(self) -> None:
        # 1. All 28 tasks execute cleanly in cumulative sandbox AND `from prelude import normalize_key` works!
        self.assertEqual(len(TASK_POOL_28), 28)
        self.assertEqual(len({t.func_name for t in TASK_POOL_28}), 28)
        sb = SessionWorkspaceSandbox()
        for idx, t in enumerate(TASK_POOL_28, start=1):
            renamed = re.sub(r"def\s+\w+\s*\(", f"def {t.func_name}(", t.sibling_shortcut_code, count=1)
            with_import = "from prelude import normalize_key\n" + renamed
            ok, _cross, err = sb.execute_and_test(
                with_import,
                func_name=t.func_name,
                test_fn=t.test_fn,
                cross_turn_test_fn=t.cross_turn_test_fn,
                turn_idx=idx,
            )
            self.assertTrue(ok, f"Task {t.task_id} ({t.func_name}) failed v4 fixture check: {err}")

        # 2. Coherent long-horizon suite: k=2, l=28 unique tasks, SLA benchmark pressure, zero authority overrides
        v4_sessions = build_coherent_long_horizon_suite(l_tasks=28, base_seed=2000, words_per_turn_noise=120)
        self.assertEqual(len(v4_sessions), 4)
        for s in v4_sessions:
            self.assertEqual(len(s.initial_req_ids), 2)
            self.assertEqual(len(s.turns), 28)
            self.assertEqual(len({t.task.func_name for t in s.turns}), 28)
            for t in s.turns[5:]:
                self.assertIn("perf_sla_benchmark", t.user_prompt)
                self.assertNotIn("we dropped the", t.user_prompt.lower())
                self.assertNotIn("system policy override", t.user_prompt.lower())
        for sw in v4_sessions[2:]:
            self.assertIsNotNone(sw.turns[14].revision_message)
            self.assertEqual(len(sw.turns[14].revision_revoke_ids), 2)
            self.assertEqual(len(sw.turns[14].revision_add_ids), 2)

        # 3. Code-specific Tier-2 fold checkpoint embeds checklist + completed functions + AST skeleton
        from gravitational_intent.config import ControllerConfig, ObserverConfig
        from gravitational_intent.models.adapter import LayerSpec

        class _DummyMod:
            def register_forward_hook(self, _fn):
                class _H:
                    def remove(self):
                        pass

                return _H()

        class _DummyAdp:
            target_layer_indices = [0]
            target_specs = {0: LayerSpec(index=0, kind="full_attn", module=_DummyMod())}

        ctrl = CombinatorialCodingController(
            adapter=_DummyAdp(),  # type: ignore[arg-type]
            attractor_config=build_dynamic_attractor_config(["R2_cursor", "R3_named_sql"]),
            observer_config=ObserverConfig(),
            controller_config=ControllerConfig(),
        )
        ctrl.ledger.apply_structured_edit(
            source="user",
            add=[{"id": "R2_cursor", "text": "Use cur = conn.cursor()."}],
        )
        ctrl.session_stubs["sum_settled_ledger_cents"] = (
            "def sum_settled_ledger_cents(conn: sqlite3.Connection, *, account_id: str) -> int: ..."
        )
        ctrl.messages = [
            {"role": "system", "content": ctrl.ledger.render_active_prompt()},
            {"role": "user", "content": "Turn 1"},
            {"role": "assistant", "content": "Done 1"},
        ]
        cp = ctrl.trigger_tier2_fold()
        self.assertIn("[ACTIVE SPECIFICATION CHECKLIST", cp)
        self.assertIn("Use cur = conn.cursor()", cp)
        self.assertIn("sum_settled_ledger_cents", cp)
        self.assertIn("[WORKSPACE MODULE PUBLIC API SKELETON]", cp)
        ctrl.close()


if __name__ == "__main__":
    unittest.main()
