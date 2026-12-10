"""Summarize a completed blind worksheet using the benchmark's private key."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import statistics


def mean(values):
    return statistics.mean(values) if values else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("worksheet", type=Path)
    parser.add_argument("key", type=Path)
    args = parser.parse_args()
    worksheet = json.loads(args.worksheet.read_text())
    key = json.loads(args.key.read_text())
    groups = defaultdict(lambda: {"style": [], "element_rates": [], "all_present": 0,
                                 "complete_images": 0, "images": 0, "unknown_elements": 0})
    consistency = {}
    seen = set()
    for image in worksheet["images"]:
        identifier = Path(image["image"]).stem
        if identifier in seen:
            raise ValueError(f"Duplicate review row: {identifier}")
        seen.add(identifier)
        entry = key[identifier]
        label = entry["condition"]
        stats = groups[(image["category"], label)]
        stats["images"] += 1
        style = image["emoji_style_1_to_5"]
        if style is not None:
            if type(style) is not int or not 1 <= style <= 5:
                raise ValueError(f"Invalid style rating: {identifier}")
            stats["style"].append(style)

        elements = image["expected_elements"]
        values = [element["score"] for element in elements]
        if any(value is not None and value != "NA"
               and (type(value) is not int or value not in (0, 1)) for value in values):
            raise ValueError(f"Invalid prompt-detail rating: {identifier}")
        known = [value for value in values if type(value) is int]
        stats["unknown_elements"] += len(values) - len(known)
        if known:
            stats["element_rates"].append(statistics.mean(known))
        if len(known) == len(values):
            stats["complete_images"] += 1
            stats["all_present"] += int(all(known))
        prompt = consistency.setdefault(entry["prompt_id"], {}).setdefault(label, {})
        for element in elements:
            label = f"{element['type']}: {element['value']}"
            scores_by_seed = prompt.setdefault(label, {})
            seed = str(entry["seed"])
            if seed in scores_by_seed:
                raise ValueError(f"Duplicate prompt/seed check: {identifier}, {label}")
            scores_by_seed[seed] = element["score"]
    if seen != key.keys():
        raise ValueError("Worksheet rows do not match the review key")

    result = {
        "reviewer": worksheet.get("reviewer"),
        "categories": [
            {
                "category": category, "condition": condition,
                "images": stats["images"],
                "style_rated_images": len(stats["style"]),
                "mean_style": mean(stats["style"]),
                "mean_prompt_detail_rate_among_rated": mean(stats["element_rates"]),
                "images_with_every_detail_rated": stats["complete_images"],
                "images_with_every_detail_present": stats["all_present"],
                "uncertain_or_unrated_elements": stats["unknown_elements"],
            }
            for (category, condition), stats in sorted(groups.items())
        ],
        "prompt_details_across_seeds": {
            prompt_id: {
                condition: {
                    element: {
                        "scores": scores,
                        "seeds_present": sum(score == 1 for score in scores.values()),
                        "seeds_rated": sum(score in (0, 1) for score in scores.values()),
                    } for element, scores in elements.items()
                } for condition, elements in conditions.items()
            } for prompt_id, conditions in consistency.items()
        },
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
