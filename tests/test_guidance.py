import importlib.util
import json
import logging
import tempfile
import unittest
from pathlib import Path

from genmoji.guidance import (
    SAFETY_CHECKER_LOGGER,
    combine_guidance,
    load_conditions,
    merge_conditions,
    safety_verdict,
    weightings,
)

ROOT = Path(__file__).resolve().parents[1]
PROMPTS = ROOT / "benchmarks" / "text-to-emoji-v1" / "prompts.json"
CONDITIONS = ROOT / "experiments" / "guidance" / "conditions.json"
HAS_TORCH = importlib.util.find_spec("torch") is not None
ARTICLES = {"a", "an", "the"}


def words_of(text):
    return text.lower().replace(",", " ").split()


class CombineGuidanceTest(unittest.TestCase):
    def test_identical_conditions_reduce_to_standard_cfg(self):
        eps_u, eps_c, scale = 0.25, 1.5, 7.5
        for weight in (0.0, 0.3, 0.5, 0.7, 1.0):
            guided = combine_guidance(eps_u, [eps_c, eps_c], [weight, 1 - weight], scale)
            self.assertAlmostEqual(guided, eps_u + scale * (eps_c - eps_u))

    def test_weight_selects_condition(self):
        eps_u, eps_a, eps_b, scale = 0.0, 2.0, -1.0, 5.0
        self.assertAlmostEqual(combine_guidance(eps_u, [eps_a, eps_b], [1.0, 0.0], scale), scale * eps_a)
        self.assertAlmostEqual(combine_guidance(eps_u, [eps_a, eps_b], [0.0, 1.0], scale), scale * eps_b)

    def test_work_split_formula(self):
        eps_u, eps_a, eps_b, scale, weight = 0.1, 0.9, -0.4, 7.5, 0.3
        expected = eps_u + scale * (weight * (eps_a - eps_u) + (1 - weight) * (eps_b - eps_u))
        self.assertAlmostEqual(combine_guidance(eps_u, [eps_a, eps_b], [weight, 1 - weight], scale), expected)

    def test_weights_need_not_sum_to_one(self):
        eps_u, eps_a, eps_b, scale = 0.0, 1.0, 2.0, 3.0
        self.assertAlmostEqual(combine_guidance(eps_u, [eps_a, eps_b], [1.0, 1.0], scale), 9.0)

    def test_weightings_list_convex_splits_then_sum(self):
        self.assertEqual(weightings([0.3, 0.5]), [("w0.3", 0.3, 0.7), ("w0.5", 0.5, 0.5)])
        self.assertEqual(weightings([0.7], include_sum=True), [("w0.7", 0.7, 0.3), ("sum", 1.0, 1.0)])
        self.assertEqual(weightings([], include_sum=True), [("sum", 1.0, 1.0)])

    def test_requires_one_weight_per_condition(self):
        with self.assertRaises(ValueError):
            combine_guidance(0.0, [1.0, 2.0], [1.0], 7.5)
        with self.assertRaises(ValueError):
            combine_guidance(0.0, [], [], 7.5)

    @unittest.skipUnless(HAS_TORCH, "PyTorch is not installed")
    def test_single_condition_matches_pipeline_expression_bitwise(self):
        import torch

        generator = torch.Generator().manual_seed(0)
        eps_u = torch.randn(1, 4, 64, 64, generator=generator).half()
        eps_c = torch.randn(1, 4, 64, 64, generator=generator).half()
        expected = eps_u + 7.5 * (eps_c - eps_u)
        self.assertTrue(torch.equal(combine_guidance(eps_u, [eps_c], [1.0], 7.5), expected))


class MergeConditionsTest(unittest.TestCase):
    def test_identical_texts_are_merged_in_order(self):
        merged = merge_conditions([("a", 0.25), ("b", 0.5), ("a", 0.25)])
        self.assertEqual(merged, [("a", 0.5), ("b", 0.5)])

    def test_distinct_texts_are_kept(self):
        self.assertEqual(merge_conditions([("a", 0.3), ("b", 0.7)]), [("a", 0.3), ("b", 0.7)])


class FakeCheckerPipe:
    """Mimics StableDiffusionPipeline.run_safety_checker, which zeroes flagged images in place."""

    def __init__(self, flagged, has_checker=True):
        self.safety_checker = object() if has_checker else None
        self.flagged = flagged

    def run_safety_checker(self, image, device, dtype):
        if self.flagged:
            image[0] = 0
        return image, [self.flagged]


class SafetyVerdictTest(unittest.TestCase):
    @unittest.skipUnless(HAS_TORCH, "PyTorch is not installed")
    def test_flagged_images_are_reported_and_kept(self):
        import torch

        image = torch.ones(1, 3, 4, 4)
        level = logging.getLogger(SAFETY_CHECKER_LOGGER).level
        self.assertEqual(safety_verdict(FakeCheckerPipe(True), image, "cpu", torch.float32), [True])
        self.assertTrue(torch.equal(image, torch.ones(1, 3, 4, 4)))
        self.assertEqual(logging.getLogger(SAFETY_CHECKER_LOGGER).level, level)
        self.assertEqual(safety_verdict(FakeCheckerPipe(False), image, "cpu", torch.float32), [False])

    def test_pipeline_without_checker_gives_no_verdict(self):
        self.assertIsNone(safety_verdict(FakeCheckerPipe(True, has_checker=False), object(), "cpu", None))


class ConditionsFileTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.benchmark = json.loads(PROMPTS.read_text())
        cls.conditions = load_conditions(CONDITIONS, cls.benchmark)

    def test_covers_every_compositional_prompt(self):
        compositional = {prompt["id"] for prompt in self.benchmark["prompts"] if prompt["category"] != "simple"}
        self.assertEqual(set(self.conditions), compositional)

    def test_conditions_carry_the_benchmark_style_suffix(self):
        suffix = f", {self.benchmark['style_suffix']}"
        for prompt_id, entry in self.conditions.items():
            for text in entry.values():
                self.assertTrue(text.endswith(suffix), prompt_id)

    def test_conditions_differ_from_each_other_and_from_the_full_prompt(self):
        full = {prompt["id"]: prompt["prompt"] for prompt in self.benchmark["prompts"]}
        for prompt_id, entry in self.conditions.items():
            self.assertNotEqual(entry["a"], entry["b"], prompt_id)
            self.assertNotIn(full[prompt_id], entry.values(), prompt_id)

    def test_every_expected_element_stays_whole_in_one_condition(self):
        # All words of an element in the same condition, so attributes stay bound to their nouns.
        suffix = f", {self.benchmark['style_suffix']}"
        for prompt in self.benchmark["prompts"]:
            if prompt["category"] == "simple":
                continue
            words = {key: set(words_of(text.removesuffix(suffix)))
                     for key, text in self.conditions[prompt["id"]].items()}
            for element in prompt["expected_elements"]:
                needed = set(words_of(element["value"])) - ARTICLES
                with self.subTest(prompt=prompt["id"], element=element["value"]):
                    self.assertTrue(needed <= words["a"] or needed <= words["b"])

    def test_conditions_name_the_subject_and_add_no_words(self):
        suffix = f", {self.benchmark['style_suffix']}"
        for prompt in self.benchmark["prompts"]:
            if prompt["category"] == "simple":
                continue
            content = set(words_of(prompt["prompt"].removesuffix(suffix)))
            subject = next(element["value"] for element in prompt["expected_elements"] if element["type"] == "object")
            for text in self.conditions[prompt["id"]].values():
                text_words = set(words_of(text.removesuffix(suffix)))
                with self.subTest(prompt=prompt["id"], condition=text):
                    self.assertIn(subject, text_words)
                    self.assertLessEqual(text_words - ARTICLES - {"and"}, content)

    def test_rejects_invalid_entries(self):
        invalid = [
            {"unknown_01": {"a": "x", "b": "y"}},
            {"simple_01": {"a": "A happy face", "b": "An avocado"}},
            {"attributes_01": {"a": "A nervous avocado", "b": ""}},
            {"attributes_01": {"a": "Same", "b": "Same"}},
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "conditions.json"
            for entries in invalid:
                path.write_text(json.dumps({"conditions": entries}))
                with self.subTest(entries=entries), self.assertRaises(ValueError):
                    load_conditions(path, self.benchmark)


if __name__ == "__main__":
    unittest.main()
