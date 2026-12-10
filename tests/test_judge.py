import importlib.util
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("judge", ROOT / "experiments" / "guidance" / "judge.py")
judge = importlib.util.module_from_spec(spec)
spec.loader.exec_module(judge)


class QuestionTests(unittest.TestCase):
    def setUp(self):
        self.questions = judge.questions()
        self.benchmark = json.loads(judge.BENCHMARK.read_text())

    def test_every_element_has_one_question_in_order(self):
        for prompt in self.benchmark["prompts"]:
            rows = self.questions["questions"][prompt["id"]]
            self.assertEqual([(r["type"], r["value"]) for r in rows],
                             [(e["type"], e["value"]) for e in prompt["expected_elements"]], prompt["id"])

    def test_questions_are_yes_no_questions_about_the_prompt(self):
        for prompt in self.benchmark["prompts"]:
            main = next(e["value"] for e in prompt["expected_elements"] if e["type"] == "object")
            for row in self.questions["questions"][prompt["id"]]:
                text = row["question"]
                self.assertTrue(text.startswith(("Is ", "Are ", "Does ")) and text.endswith("?"), text)
                if row["type"] in ("object", "emotion", "role", "action", "relation", "position"):
                    self.assertIn(main, text, f"{prompt['id']}: {text}")
        self.assertEqual(self.questions["answer_suffix"], " Answer yes or no.")

    def test_binding_questions_name_the_right_thing(self):
        q = {pid: [r["question"] for r in rows] for pid, rows in self.questions["questions"].items()}
        self.assertIn("Is the robot wearing a yellow hat?", q["attributes_03"])
        self.assertIn("Is the octopus orange?", q["attributes_05"])
        self.assertIn("Is there a blue watering can in the image?", q["relationships_08"])
        self.assertIn("Does the cat look happy?", q["relationships_03"])


class KappaTests(unittest.TestCase):
    def test_kappa(self):
        self.assertAlmostEqual(judge.kappa([(1, 1), (0, 0), (1, 1), (0, 0)]), 1.0)
        self.assertAlmostEqual(judge.kappa([(1, 0), (0, 1), (1, 0), (0, 1)]), -1.0)
        # 3 of 4 agree; human yes 1/2, judge yes 1/4, so chance agreement is 0.5: (0.75 - 0.5) / 0.5 = 0.5
        self.assertAlmostEqual(judge.kappa([(1, 1), (1, 0), (0, 0), (0, 0)]), 0.5)
        self.assertIsNone(judge.kappa([]))


if __name__ == "__main__":
    unittest.main()
