"""Statistics for blind review scores of the Text-to-Emoji v1 benchmark.

The benchmark protocol scores each expected element as present (1), absent or
incorrect (0) or unclear ("NA"), rates emoji style from 1 to 5 and aggregates
per prompt, then by category. Prompts are the units of generalization; the
three seeds of a prompt are not independent samples of the benchmark. Interval
estimates therefore resample whole prompts (cluster bootstrap), and paired
tests compare conditions prompt by prompt.
"""

import math
import random
import statistics
from collections import defaultdict

# Element types in prompts.json, grouped by what the guidance has to preserve.
ELEMENT_GROUPS = {
    "object": "object", "second_object": "object", "object_2": "object",
    "emotion": "emotion", "second_emotion": "emotion",
    "accessory": "attribute", "color": "attribute", "role": "attribute", "count": "attribute",
    "action": "action", "relation": "action", "position": "action",
}


def element_group(element_type):
    return ELEMENT_GROUPS.get(element_type, "other")


def image_metrics(row):
    """Summarize one worksheet row; unclear and unrated elements are left out of rates."""
    scores = [element["score"] for element in row["expected_elements"]]
    rated = [score for score in scores if score in (0, 1) and type(score) is int]
    complete = len(rated) == len(scores)
    style = row.get("emoji_style_1_to_5")
    return {
        "element_rate": statistics.mean(rated) if rated else None,
        "all_present": (all(rated) if complete else None),
        "complete": complete,
        "style": style if type(style) is int and 1 <= style <= 5 else None,
        "artifacts": {"yes": True, "no": False}.get(row.get("artifacts")),
        "elements": [(element_group(element["type"]), element["score"])
                     for element in row["expected_elements"] if element["score"] in (0, 1)
                     and type(element["score"]) is int],
        "unclear": sum(score == "NA" for score in scores),
        "unrated": sum(score is None for score in scores),
    }


def per_prompt_means(records, value):
    """Return {prompt_id: mean of value(record) over the prompt's records}, skipping None."""
    groups = defaultdict(list)
    for record in records:
        result = value(record)
        if result is not None:
            groups[record["prompt_id"]].append(float(result))
    return {prompt_id: statistics.mean(values) for prompt_id, values in groups.items()}


def bootstrap_ci(values, resamples=10000, seed=0, level=0.95):
    """Percentile interval of the mean, resampling the given cluster means with replacement."""
    values = list(values)
    if len(values) < 2:
        return (None, None)
    rng = random.Random(seed)
    means = sorted(statistics.fmean(rng.choices(values, k=len(values))) for _ in range(resamples))
    tail = (1 - level) / 2
    return (means[int(math.floor(tail * resamples))], means[int(math.ceil((1 - tail) * resamples)) - 1])


def summary(values, seed=0):
    """Mean, 95% cluster-bootstrap interval and number of clusters."""
    values = list(values)
    low, high = bootstrap_ci(values, seed=seed)
    return {"mean": statistics.fmean(values) if values else None, "ci95": [low, high], "n": len(values)}


def sign_test(differences):
    """Exact two-sided sign test; zero differences are ties and are left out."""
    positive = sum(difference > 0 for difference in differences)
    negative = sum(difference < 0 for difference in differences)
    ties = len(differences) - positive - negative
    n = positive + negative
    if n == 0:
        return {"positive": 0, "negative": 0, "ties": ties, "p": 1.0}
    tail = sum(math.comb(n, k) for k in range(0, min(positive, negative) + 1)) / 2 ** n
    return {"positive": positive, "negative": negative, "ties": ties, "p": min(1.0, 2 * tail)}


def sign_flip_test(differences, max_exact=20, resamples=200000, seed=0):
    """Two-sided paired permutation test of the mean difference (random sign flips).

    Exact enumeration of all 2^n sign patterns for n <= max_exact clusters,
    Monte Carlo otherwise. Valid when differences are symmetric about zero under
    the null hypothesis; unlike the sign test it uses their magnitudes.
    """
    import numpy as np

    values = np.asarray([d for d in differences if d is not None], dtype=float)
    n = len(values)
    if n == 0 or not values.any():
        return 1.0
    observed = abs(values.sum())
    if n <= max_exact:
        patterns = ((np.arange(2 ** n, dtype=np.int64)[:, None] >> np.arange(n)) & 1).astype(np.int8) * 2 - 1
        sums = np.abs(patterns @ values)
        return float(np.mean(sums >= observed - 1e-12))
    rng = np.random.default_rng(seed)
    signs = rng.choice((-1.0, 1.0), size=(resamples, n))
    extreme = np.sum(np.abs(signs @ values) >= observed - 1e-12)
    return float((extreme + 1) / (resamples + 1))


def holm(pvalues):
    """Holm-Bonferroni adjusted p-values, in the input order."""
    order = sorted(range(len(pvalues)), key=lambda i: pvalues[i])
    adjusted, running = [0.0] * len(pvalues), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(pvalues) - rank) * pvalues[i]))
        adjusted[i] = running
    return adjusted


def group_presence(records, group):
    """Per-prompt presence rate of one element group, pooling seeds and elements."""
    per_prompt = defaultdict(list)
    for record in records:
        for element_group_name, score in record["elements"]:
            if element_group_name == group:
                per_prompt[record["prompt_id"]].append(score)
    return {prompt_id: statistics.mean(scores) for prompt_id, scores in per_prompt.items()}


def condition_summary(records, seed=0):
    """Protocol aggregates for one condition: per prompt first, then over prompts."""
    rated = [r["element_rate"] for r in records if r["element_rate"] is not None]
    return {
        "images": len(records),
        "prompts": len({r["prompt_id"] for r in records}),
        "element_rate": summary(per_prompt_means(records, lambda r: r["element_rate"]).values(), seed),
        "all_present": summary(per_prompt_means(records, lambda r: r["all_present"]).values(), seed),
        "style": summary(per_prompt_means(records, lambda r: r["style"]).values(), seed),
        "artifacts": summary(per_prompt_means(records, lambda r: r["artifacts"]).values(), seed),
        # Same definition as score_review.py (mean over images), for cross-checks.
        "image_mean_element_rate": statistics.fmean(rated) if rated else None,
        "unclear_elements": sum(r["unclear"] for r in records),
        "unrated_elements": sum(r["unrated"] for r in records),
    }


def paired_comparison(records, reference, metric=lambda r: r["element_rate"], seed=0):
    """Compare `records` with `reference` on matching (prompt, seed) images.

    Differences are averaged per prompt, then summarized over prompts with a
    cluster-bootstrap interval and an exact sign test over prompts.
    """
    current = {(r["prompt_id"], r["seed"]): metric(r) for r in records}
    baseline = {(r["prompt_id"], r["seed"]): metric(r) for r in reference}
    per_prompt = defaultdict(list)
    better = equal = worse = 0
    for key in sorted(current.keys() & baseline.keys()):
        a, b = current[key], baseline[key]
        if a is None or b is None:
            continue
        per_prompt[key[0]].append(a - b)
        better += a > b
        equal += a == b
        worse += a < b
    differences = {prompt_id: statistics.mean(values) for prompt_id, values in per_prompt.items()}
    return {"difference": summary(differences.values(), seed),
            "permutation_p": sign_flip_test(list(differences.values()), seed=seed),
            "sign_test": sign_test(list(differences.values())),
            "image_pairs": {"better": better, "equal": equal, "worse": worse}, "per_prompt": differences}


def cohen_kappa(pairs, weights=None, categories=None):
    """Cohen's kappa for (rater_a, rater_b) labels; weights="quadratic" for ordinal scales."""
    pairs = list(pairs)
    if not pairs:
        return None
    categories = sorted(categories or {label for pair in pairs for label in pair})
    position = {label: i for i, label in enumerate(categories)}
    k = len(categories)
    if k < 2:
        return None

    def disagreement(a, b):
        if weights == "quadratic":
            return ((position[a] - position[b]) / (k - 1)) ** 2
        return float(a != b)

    total = len(pairs)
    count_a = defaultdict(int)
    count_b = defaultdict(int)
    for a, b in pairs:
        count_a[a] += 1
        count_b[b] += 1
    observed = sum(disagreement(a, b) for a, b in pairs) / total
    expected = sum(count_a[a] * count_b[b] * disagreement(a, b) for a in categories for b in categories) / total ** 2
    return None if expected == 0 else 1 - observed / expected
