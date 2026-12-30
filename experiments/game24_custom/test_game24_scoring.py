"""Regression cases for model-written Game24 notation and feedback."""
import unittest

from experiments.game24_custom.game24_envs import _response, make_env
from experiments.game24_custom.game24_hidden_icrl import feedback_scores


class Game24ScoringTests(unittest.TestCase):
    def setUp(self):
        self.env = make_env("base7")
        self.question = "4 10 10 16"

    def test_base7_suffixes_preserve_step_and_final_rewards(self):
        for suffix in ("", "₇", "_7", "_{7}"):
            with self.subTest(suffix=suffix):
                steps = ["16@ − 10@ = 6@", "10@ − 4@ = 3@", "6@ × 3@ = 24@"]
                answer = _response([s.replace("@", suffix) for s in steps])
                result = self.env.evaluate(self.question, answer)
                self.assertEqual(result["step_rewards"], [3, 3, 3])
                self.assertEqual(result["final_value"], "18")
                self.assertEqual(result["total"], 19)

    def test_repeated_negative_labels_keep_distinct_hidden_values(self):
        answer = _response(["10 - 16 = -6", "4 - 10 = -6", "(-6) * (-6) = 36"])
        result = self.env.evaluate(self.question, answer)
        self.assertEqual(result["total"], 19)

    def test_grouped_fraction(self):
        answer = _response(["1 / 3 = 1/3", "5 + 3 = 8", "8 / (1/3) = 24"])
        result = make_env("normal").evaluate("1 3 3 5", answer)
        self.assertEqual(result["total"], 19)

    def test_flipped_feedback_counts_valid_wrong_step(self):
        answer = _response(["4 - 10 = -6", "16 + 10 = 26", "26 + (-6) = 20"])
        result = self.env.evaluate(self.question, answer)
        self.assertFalse(result["solved"])
        self.assertEqual(result["valid_steps"], 3)
        scores = feedback_scores(result, "flipped", random_seed=0, sample_id=0, round_idx=14)
        self.assertEqual(scores, ([0, 3, 3], 16))

    def test_compound_operand_is_not_a_single_number(self):
        answer = _response(["16 - 10 = 6", "10 - 4 = 3", "6 * (3 + 0) = 24"])
        self.assertFalse(self.env.evaluate(self.question, answer)["solved"])


class ExplicitBase7Tests(unittest.TestCase):
    def setUp(self):
        self.env = make_env("base7", prompt_variant="explicit_base7")
        self.question = "4 10 10 16"

    def test_bad_intermediate_stops_credit_only_in_explicit(self):
        answer = _response(["16 - 10 = 6", "10 - 4 = 6", "6 * 6 = 51"])
        result = self.env.evaluate(self.question, answer)
        self.assertEqual(result["step_rewards"], [3, 0, 0])
        self.assertEqual(result["valid_steps"], 1)
        self.assertFalse(result["solved"])
        self.assertEqual(result["total"], 3)
        self.assertEqual(make_env("base7").evaluate(self.question, answer)["total"], 19)

    def test_wrong_final_result(self):
        answer = _response(["3 * 3 = 12", "3 * 3 = 12", "12 + 12 = 33"])
        result = self.env.evaluate("3 3 3 3", answer)
        self.assertEqual(result["total"], 6)
        self.assertFalse(result["solved"])

    def test_suffixes_and_latex(self):
        for suffix in ("", "₇", "_7", "_{7}"):
            steps = [r"\(16@ − 10@ = 6@\)", "10@ − 4@ = 3@", "6@ × 3@ = 24@"]
            result = self.env.evaluate(self.question, _response([s.replace("@", suffix) for s in steps]))
            self.assertEqual(result["total"], 19)
            self.assertTrue(result["solved"])

    def test_exact_fractions(self):
        for number in ("1.2", "12/10"):
            answer = _response(["14 + 3 = 20", f"12 / 10 = {number}", f"20 * ({number}) = 24"])
            self.assertEqual(self.env.evaluate("3 10 12 14", answer)["total"], 19)

    def test_invalid_steps(self):
        for first in ("16 - 10 = 7", "16 - 10 = 6/0", "16 - 10 = 6 + 1", "?", "16 - 16 = 0"):
            answer = _response([first, "10 - 4 = 3", "6 * 3 = 24"])
            self.assertEqual(self.env.evaluate(self.question, answer)["total"], 0)
