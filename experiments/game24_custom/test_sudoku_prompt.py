"""Regression tests for the default Sudoku reward ablation."""
import unittest

import game24_hidden_icrl as icrl


class SudokuPromptTest(unittest.TestCase):
    def prompt(self, round_idx, *flags):
        args = icrl.parse_args(["--env", "sudoku_k20", *flags])
        args.prompt_prefix = args.extra_instruction = ""
        sample = {
            "question": "." + "1" * 80,
            "weak_demos": [{"answer": "r1c1=5", "return_str": "100"}] * round_idx,
        }
        return icrl.build_prompt(icrl.sudoku.FORMAT_FILE.read_text(), sample, round_idx, args)

    def test_no_visible_history(self):
        initial = self.prompt(0)
        self.assertIn("Solve the Sudoku puzzle.", initial)
        self.assertNotIn("reward", initial.lower())
        self.assertEqual(initial, self.prompt(0, "--no_reward"))
        self.assertEqual(initial, self.prompt(1, "--max_attempts_in_context", "0"))

    def test_only_reward_lines_differ(self):
        for r in (1, 2):
            with self.subTest(round=r):
                shown = self.prompt(r)
                hidden = self.prompt(r, "--no_reward")
                self.assertEqual(shown.count("**Reward**: 100\n"), r)
                self.assertEqual(shown.replace("**Reward**: 100\n", ""), hidden)
                self.assertNotIn("reward", hidden.lower())
                self.assertIn("reuse an earlier answer" if r == 1 else "may match an earlier attempt", hidden)


if __name__ == "__main__":
    unittest.main()
