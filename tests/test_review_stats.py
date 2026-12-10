import unittest

from genmoji.review_stats import (
    bootstrap_ci,
    cohen_kappa,
    condition_summary,
    element_group,
    group_presence,
    holm,
    image_metrics,
    paired_comparison,
    per_prompt_means,
    sign_flip_test,
    sign_test,
)


def row(scores, style=4, artifacts="no"):
    return {"emoji_style_1_to_5": style, "artifacts": artifacts,
            "expected_elements": [{"type": t, "value": t, "score": s} for t, s in scores]}


class ImageMetricsTest(unittest.TestCase):
    def test_unclear_and_unrated_elements_are_left_out(self):
        metrics = image_metrics(row([("object", 1), ("emotion", 0), ("action", "NA"), ("color", None)]))
        self.assertEqual(metrics["element_rate"], 0.5)
        self.assertFalse(metrics["complete"])
        self.assertIsNone(metrics["all_present"])
        self.assertEqual((metrics["unclear"], metrics["unrated"]), (1, 1))
        self.assertEqual(metrics["elements"], [("object", 1), ("emotion", 0)])

    def test_complete_image(self):
        metrics = image_metrics(row([("object", 1), ("second_emotion", 1)], style=5, artifacts="yes"))
        self.assertEqual(metrics["element_rate"], 1)
        self.assertTrue(metrics["all_present"])
        self.assertEqual(metrics["style"], 5)
        self.assertTrue(metrics["artifacts"])

    def test_invalid_style_is_ignored(self):
        self.assertIsNone(image_metrics(row([("object", 1)], style=None))["style"])

    def test_element_groups(self):
        self.assertEqual([element_group(t) for t in ("object_2", "second_emotion", "count", "position", "?")],
                         ["object", "emotion", "attribute", "action", "other"])


class AggregationTest(unittest.TestCase):
    def test_per_prompt_means_average_seeds_first(self):
        records = [{"prompt_id": "a", "v": 1}, {"prompt_id": "a", "v": 0}, {"prompt_id": "b", "v": 1},
                   {"prompt_id": "b", "v": None}]
        self.assertEqual(per_prompt_means(records, lambda r: r["v"]), {"a": 0.5, "b": 1.0})

    def test_bootstrap_interval_contains_the_mean_and_is_reproducible(self):
        values = [0.2, 0.4, 0.5, 0.9, 1.0, 0.3]
        low, high = bootstrap_ci(values, resamples=2000, seed=3)
        self.assertLess(low, sum(values) / len(values))
        self.assertGreater(high, sum(values) / len(values))
        self.assertEqual((low, high), bootstrap_ci(values, resamples=2000, seed=3))
        self.assertEqual(bootstrap_ci([0.5]), (None, None))


class ConditionAnalysisTest(unittest.TestCase):
    def records(self, rate_by_prompt, label):
        return [{"prompt_id": prompt_id, "seed": seed, "label": label, "element_rate": rate, "style": 4,
                 "all_present": rate == 1, "artifacts": False, "unclear": 0, "unrated": 0,
                 "elements": [("object", 1), ("emotion", int(rate == 1))]}
                for prompt_id, rate in rate_by_prompt.items() for seed in (42, 123, 456)]

    def test_paired_comparison_detects_a_consistent_improvement(self):
        prompts = [f"p{i}" for i in range(12)]
        reference = self.records({p: 0.5 for p in prompts}, "cfg")
        improved = self.records({p: (1.0 if i < 10 else 0.5) for i, p in enumerate(prompts)}, "multi")
        result = paired_comparison(improved, reference, seed=1)
        self.assertAlmostEqual(result["difference"]["mean"], 10 * 0.5 / 12)
        self.assertGreater(result["difference"]["ci95"][0], 0)
        self.assertEqual((result["sign_test"]["positive"], result["sign_test"]["ties"]), (10, 2))
        self.assertAlmostEqual(result["sign_test"]["p"], 2 / 1024)
        self.assertAlmostEqual(result["permutation_p"], 2 / 1024)
        self.assertEqual(result["image_pairs"], {"better": 30, "equal": 6, "worse": 0})

    def test_condition_summary_and_group_presence(self):
        records = self.records({"p0": 1.0, "p1": 0.5}, "cfg")
        result = condition_summary(records, seed=1)
        self.assertEqual((result["images"], result["prompts"]), (6, 2))
        self.assertAlmostEqual(result["element_rate"]["mean"], 0.75)
        self.assertAlmostEqual(result["image_mean_element_rate"], 0.75)
        self.assertAlmostEqual(result["all_present"]["mean"], 0.5)
        self.assertEqual(group_presence(records, "emotion"), {"p0": 1.0, "p1": 0.0})


class TestsTest(unittest.TestCase):
    def test_sign_test_matches_the_binomial_distribution(self):
        # 8 improvements, 2 losses, 1 tie: p = 2 * P(X <= 2), X ~ Binomial(10, 0.5) = 112 / 1024.
        result = sign_test([0.1] * 8 + [-0.2] * 2 + [0.0])
        self.assertEqual((result["positive"], result["negative"], result["ties"]), (8, 2, 1))
        self.assertAlmostEqual(result["p"], 112 / 1024)
        self.assertEqual(sign_test([0, 0])["p"], 1.0)

    def test_sign_flip_test_enumerates_all_patterns(self):
        # Sums over the 8 sign patterns of (1, 2, 3): only +-6 reach |6|, so p = 2 / 8.
        self.assertAlmostEqual(sign_flip_test([1, 2, 3]), 0.25)
        self.assertEqual(sign_flip_test([0.0, 0.0]), 1.0)
        # Monte Carlo branch agrees with the exact value.
        values = [0.3, 0.1, 0.4, -0.1, 0.5, 0.2, 0.3, 0.0, 0.25, 0.15]
        self.assertAlmostEqual(sign_flip_test(values, max_exact=0, resamples=100000, seed=2),
                               sign_flip_test(values), delta=0.005)

    def test_holm_adjustment(self):
        adjusted = holm([0.01, 0.04, 0.03, 0.2])
        self.assertEqual([round(p, 6) for p in adjusted], [0.04, 0.09, 0.09, 0.2])

    def test_cohen_kappa(self):
        # Two raters, 10 binary labels, 8 agreements: po = 0.8, pe = 0.5 -> kappa = 0.6.
        pairs = [(1, 1)] * 4 + [(0, 0)] * 4 + [(1, 0), (0, 1)]
        self.assertAlmostEqual(cohen_kappa(pairs), 0.6)
        self.assertAlmostEqual(cohen_kappa([(1, 1), (3, 3), (5, 5)], weights="quadratic"), 1.0)
        self.assertIsNone(cohen_kappa([(1, 1), (1, 1)]))


if __name__ == "__main__":
    unittest.main()
