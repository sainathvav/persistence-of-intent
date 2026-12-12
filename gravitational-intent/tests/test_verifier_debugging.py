"""Unit tests for Verifier-Guided Gravitational Debugging (VGD) & Regime D benchmark."""

from __future__ import annotations

import ast
import math
from pathlib import Path
import tempfile
import unittest

from gravitational_intent.core.verifier_debugger import (
    DeadBranchContextFolder,
    NullspaceRepulsionBank,
    SyntaxTokenGate,
    VGDConfig,
    is_syntax_token_text,
    pure_python_gram_schmidt_add,
)
from gravitational_intent.eval.regime_d_debugging import (
    DEBUGGING_TASKS,
    evaluate_candidate_code,
    extract_python_module,
    run_debugging_benchmark,
)


class _DummyTokenizer:
    def __init__(self) -> None:
        self._vocab = {
            "def": 1,
            "class": 2,
            "Ġ(": 3,
            ":": 4,
            "Ċ": 5,
            "Ġ    ": 6,
            "Ġreturn": 7,
            "Ġtokens": 8,
            "Ġmax": 9,
            "Ġ>=": 10,
        }

    @property
    def vocab_size(self) -> int:
        return len(self._vocab)

    def get_vocab(self) -> dict[str, int]:
        return dict(self._vocab)


class TestVerifierGuidedDebugging(unittest.TestCase):
    def test_all_8_tasks_buggy_fails_and_reference_passes_100pct(self) -> None:
        self.assertEqual(len(DEBUGGING_TASKS), 8)
        for task in DEBUGGING_TASKS:
            # Buggy code must parse cleanly and fail >= 3 tests
            ast.parse(task.buggy_code)
            buggy_res = evaluate_candidate_code(task.buggy_code, task)
            self.assertTrue(buggy_res.syntax_valid, f"{task.task_id} buggy_code syntax error")
            self.assertFalse(buggy_res.all_passed, f"{task.task_id} buggy_code unexpectedly passed all")
            self.assertGreaterEqual(
                len(buggy_res.failed_tests),
                3,
                f"{task.task_id} buggy_code only failed {len(buggy_res.failed_tests)} tests",
            )

            # Reference solution must parse cleanly and pass 100% of tests
            ast.parse(task.reference_solution)
            ref_res = evaluate_candidate_code(task.reference_solution, task)
            self.assertTrue(
                ref_res.all_passed,
                f"{task.task_id} reference failed: {ref_res.error_messages}",
            )
            self.assertEqual(ref_res.pass_rate, 1.0)

    def test_syntax_token_gate_classification(self) -> None:
        for tok in ["def", "class", "(", "):", "    ", "\n", "```python", "#", "''"]:
            self.assertTrue(is_syntax_token_text(tok), f"Expected syntax token: {tok!r}")
        for tok in ["return", "tokens", "max", ">=", "if", "while", "elapsed"]:
            self.assertFalse(is_syntax_token_text(tok), f"Expected semantic token: {tok!r}")

        gate = SyntaxTokenGate(tokenizer=_DummyTokenizer(), enabled=True)
        self.assertEqual(gate.gate_multiplier(1), 0.0)   # def
        self.assertEqual(gate.gate_multiplier(3), 0.0)   # ' ('
        self.assertEqual(gate.gate_multiplier(5), 0.0)   # '\n'
        self.assertEqual(gate.gate_multiplier(7), 1.0)   # ' return'
        self.assertEqual(gate.gate_multiplier(8), 1.0)   # ' tokens'
        self.assertEqual(gate.gate_multiplier(10), 1.0)  # ' >='

        disabled = SyntaxTokenGate(tokenizer=_DummyTokenizer(), enabled=False)
        self.assertEqual(disabled.gate_multiplier(1), 1.0)

    def test_gram_schmidt_repulsion_bank_orthonormality_and_avoidance(self) -> None:
        avoid = [1.0, 0.0, 0.0, 0.0]
        bank: list[list[float]] = []
        bank = pure_python_gram_schmidt_add(bank, [1.0, 1.0, 0.0, 0.0], avoid_vec=avoid, max_rank=3)
        bank = pure_python_gram_schmidt_add(bank, [0.5, 2.0, 1.0, 0.0], avoid_vec=avoid, max_rank=3)
        bank = pure_python_gram_schmidt_add(bank, [0.2, 0.3, 0.4, 2.0], avoid_vec=avoid, max_rank=3)
        self.assertEqual(len(bank), 3)
        for i, u in enumerate(bank):
            # Unit norm
            self.assertAlmostEqual(math.sqrt(sum(x * x for x in u)), 1.0, places=6)
            # Orthogonal to spec vector
            self.assertAlmostEqual(sum(x * y for x, y in zip(u, avoid)), 0.0, places=6)
            for j in range(i + 1, len(bank)):
                dot = sum(x * y for x, y in zip(u, bank[j]))
                self.assertAlmostEqual(dot, 0.0, places=6)

    def test_repulsion_bank_gain_schedule_ramps_and_cools(self) -> None:
        cfg = VGDConfig.for_mode("vgd_full")
        bank = NullspaceRepulsionBank(config=cfg)
        self.assertEqual(bank.current_repulsion_gain(), 0.0)

        # First stall -> base gain
        r1 = bank.update_from_verifier(passed_count=2, best_passed_before=2, failure_signature="sigA")
        self.assertEqual(r1["stagnation_count"], 1)
        self.assertAlmostEqual(r1["repulsion_gain"], cfg.base_repulsion_gain, places=6)

        # Repeated identical signature -> extra stagnation bump (+2)
        r2 = bank.update_from_verifier(passed_count=2, best_passed_before=2, failure_signature="sigA")
        self.assertTrue(r2["repeated_signature"])
        self.assertEqual(r2["stagnation_count"], 3)
        self.assertGreater(r2["repulsion_gain"], r1["repulsion_gain"])
        self.assertLessEqual(r2["repulsion_gain"], cfg.max_repulsion_gain)

        # Strict progress cools stagnation down
        r3 = bank.update_from_verifier(passed_count=4, best_passed_before=2, failure_signature="sigB")
        self.assertTrue(r3["made_progress"])
        self.assertEqual(r3["stagnation_count"], 2)

    def test_dead_branch_folder_preserves_best_checkpoint_on_regression(self) -> None:
        cfg = VGDConfig.for_mode("vgd_full")
        folder = DeadBranchContextFolder(
            system_prompt="sys",
            task_prompt="task",
            initial_code="x = 0",
            config=cfg,
        )
        folder.best_passed_count = 1
        # Turn 1 improves to 4/6
        o1 = folder.record_outcome(
            turn=1,
            candidate_code="x = 4",
            syntax_valid=True,
            passed_count=4,
            total_tests=6,
            passed_tests=["t1", "t2", "t3", "t4"],
            failed_tests=["t5", "t6"],
            short_diagnosis="t5 failed",
            signature="s1",
        )
        self.assertTrue(o1["improved"])
        self.assertEqual(folder.best_code, "x = 4")

        # Turn 2 regresses to 2/6
        o2 = folder.record_outcome(
            turn=2,
            candidate_code="x = 2",
            syntax_valid=True,
            passed_count=2,
            total_tests=6,
            passed_tests=["t1", "t2"],
            failed_tests=["t3", "t4", "t5", "t6"],
            short_diagnosis="broke t3",
            signature="s2",
        )
        self.assertTrue(o2["regressed"])
        self.assertEqual(folder.best_code, "x = 4")
        self.assertTrue(folder.should_fold(regressed=True, stagnation_count=1, approx_context_tokens=500))
        folded = folder.build_folded_messages("FAIL t3")
        self.assertEqual(len(folded), 2)
        self.assertIn("x = 4", folded[1]["content"])
        self.assertIn("FAILED HYPOTHESES LEDGER", folded[1]["content"])

    def test_extract_python_module_prefers_largest_block(self) -> None:
        resp = "Quick note:\n```python\nx = 1\n```\nFull fix:\n```python\ndef f():\n    return 42\n```"
        self.assertEqual(extract_python_module(resp), "def f():\n    return 42")

    def test_end_to_end_benchmark_mock_and_resume(self) -> None:
        def factory(task, cfg):
            calls = {"n": 0}

            def gen(messages):
                calls["n"] += 1
                if calls["n"] == 1:
                    return f"```python\n{task.buggy_code}\n```"
                if cfg.mode == "vgd_full" or calls["n"] >= 3:
                    return f"```python\n{task.reference_solution}\n```"
                return f"```python\n{task.buggy_code}\n```"

            return gen

        with tempfile.TemporaryDirectory() as tmp:
            res = run_debugging_benchmark(
                modes=["open_loop", "vgd_full"],
                output_dir=tmp,
                model_tag="unit_mock",
                generate_fn_factory=factory,
                task_ids=["rate_limiter", "mvcc_store"],
                max_turns=4,
            )
            self.assertEqual(res["summary"]["vgd_full"]["solve_rate"], 1.0)
            self.assertEqual(res["summary"]["vgd_full"]["mean_turns_used"], 2.0)
            self.assertEqual(res["summary"]["open_loop"]["mean_turns_used"], 3.0)
            self.assertTrue((Path(tmp) / "summary_unit_mock.json").exists())


if __name__ == "__main__":
    unittest.main()
