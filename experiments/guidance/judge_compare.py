"""Compare Stable Diffusion and FLUX on the automatic judge's answers (secondary analysis).

One record per image is built from the judge's cached answers:

- SD base and SD LoRA at s = 7.5: CFG with 30 steps and the convex weightings,
  listed by the guidance-core private keys;
- FLUX.2 Klein Base 4B and Sana 0.6B: standard CFG and the convex weightings,
  from outputs/guidance/{flux,sana}/<condition>/<prompt_id>/seed_<n>.png.

Presence is the share of expected elements the judge answers "yes" to
(p > 0.5), averaged per prompt over seeds and then over prompts, with 95%
bootstrap intervals over prompts. Each weighting is compared with CFG of the
same model on the same prompt and seed: sign-flip test over prompts, unadjusted
(see the analysis plan).

Run it only after the human scoring of Part B is complete.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from genmoji.review_stats import (  # noqa: E402
    condition_summary,
    group_presence,
    image_metrics,
    paired_comparison,
    summary,
)

SEED = 20261206
MODELS = ("SD base", "SD LoRA", "FLUX", "Sana")
LABELS = ("CFG", "multi w0.3", "multi w0.5", "multi w0.7")
GROUPS = ("object", "emotion", "attribute", "action")
FLUX_LABELS = {"cfg": "CFG", "w0.3": "multi w0.3", "w0.5": "multi w0.5", "w0.7": "multi w0.7"}


def load(path):
    return json.loads(Path(path).read_text())


def judged(prompt, digest, spec, answers, threshold):
    rows = spec["questions"][prompt["id"]]
    scores = []
    for element, row in zip(prompt["expected_elements"], rows):
        answer = answers.get((digest, row["question"] + spec["answer_suffix"]))
        if answer is None:
            return None
        scores.append({**element, "score": int(answer["p_yes"] > threshold)})
    return image_metrics({"expected_elements": scores, "emoji_style_1_to_5": None, "artifacts": None})


def build_records(args):
    spec = load(HERE / "judge_questions.json")
    prompts = {p["id"]: p for p in load(ROOT / "benchmarks" / "text-to-emoji-v1" / "prompts.json")["prompts"]}
    answers = {}
    for line in Path(args.cache).read_text().splitlines():
        row = json.loads(line)
        answers[(row["image_sha256"], row["question"])] = row
    records, missing = [], 0
    for key_path in args.key:
        for entry in load(key_path).values():
            if entry.get("weighting") == "sum" or (entry["method"] == "cfg" and entry["steps"] != 30):
                continue
            label = "CFG" if entry["method"] == "cfg" else f"multi w{entry['weights'][0]:g}"
            metrics = judged(prompts[entry["prompt_id"]], entry["source_image_sha256"], spec, answers, args.threshold)
            if metrics is None:
                missing += 1
                continue
            records.append({**metrics, "model": f"SD {entry['variant']}", "label": label, "seed": entry["seed"],
                            "prompt_id": entry["prompt_id"], "category": prompts[entry["prompt_id"]]["category"]})
    for model, folder in (("FLUX", args.flux), ("Sana", args.sana)):
        for png in sorted(Path(folder).rglob("seed_*.png")):
            label = FLUX_LABELS.get(png.parent.parent.name)
            if label is None:
                continue
            prompt = prompts[png.parent.name]
            metrics = judged(prompt, hashlib.sha256(png.read_bytes()).hexdigest(), spec, answers, args.threshold)
            if metrics is None:
                missing += 1
                continue
            records.append({**metrics, "model": model, "label": label, "seed": int(png.stem.split("_")[1]),
                            "prompt_id": prompt["id"], "category": prompt["category"]})
    return records, missing


def select(records, model, label):
    return [r for r in records if r["model"] == model and r["label"] == label]


def analyze(records):
    results = {"conditions": {}, "comparisons": {}}
    for model in MODELS:
        for label in LABELS:
            chosen = select(records, model, label)
            if chosen:
                entry = condition_summary(chosen, SEED)
                entry["groups"] = {g: summary(group_presence(chosen, g).values(), SEED) for g in GROUPS}
                results["conditions"][f"{model} / {label}"] = entry
        reference = select(records, model, "CFG")
        for label in LABELS[1:]:
            chosen = select(records, model, label)
            if chosen and reference:
                row = paired_comparison(chosen, reference, seed=SEED)
                row.pop("per_prompt")
                results["comparisons"][f"{model} / {label} vs CFG"] = row
    return results


def pct(entry):
    if not entry or entry.get("mean") is None:
        return "–"
    low, high = entry["ci95"]
    return f"{100 * entry['mean']:.1f}% [{100 * low:.1f}, {100 * high:.1f}]" if low is not None else \
        f"{100 * entry['mean']:.1f}%"


def report(results, missing, threshold):
    lines = ["# Judge-based comparison of Stable Diffusion and FLUX", "",
             f"Secondary analysis: element presence as judged by Qwen3-VL-4B-Instruct (yes above {threshold}). "
             "Intervals are 95% bootstrap intervals over prompts. p values are unadjusted sign-flip tests over "
             "prompts.", ""]
    if missing:
        lines += [f"**{missing} images had no judge answers and were left out.**", ""]
    lines += ["| Condition | Images | Elements present (judge) | All present | " + " | ".join(GROUPS) + " |",
              "|---|---|---|---|" + "---|" * len(GROUPS)]
    for name, entry in results["conditions"].items():
        lines.append(f"| {name} | {entry['images']} | {pct(entry['element_rate'])} | {pct(entry['all_present'])} | "
                     + " | ".join(pct(entry["groups"][g]) for g in GROUPS) + " |")
    lines += ["", "| Comparison | Difference (points) | p | Prompts better/worse/tied |", "|---|---|---|---|"]
    for name, row in results["comparisons"].items():
        d = row["difference"]
        low, high = d["ci95"]
        test = row["sign_test"]
        lines.append(f"| {name} | {100 * d['mean']:+.1f} [{100 * low:+.1f}, {100 * high:+.1f}] | "
                     f"{row['permutation_p']:.3f} | {test['positive']}/{test['negative']}/{test['ties']} |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    review = ROOT / "outputs" / "guidance" / "review"
    parser.add_argument("--key", action="append", help="guidance-core private keys; defaults to all three")
    parser.add_argument("--flux", default=str(ROOT / "outputs" / "guidance" / "flux"))
    parser.add_argument("--sana", default=str(ROOT / "outputs" / "guidance" / "sana"))
    parser.add_argument("--cache", default=str(ROOT / "outputs" / "guidance" / "judge" / "answers.jsonl"))
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "guidance" / "analysis-judge")
    args = parser.parse_args()
    args.key = args.key or [str(review / f"guidance-core-{name}-private-key.json")
                            for name in ("attributes", "relationships-part1of2", "relationships-part2of2")]
    records, missing = build_records(args)
    results = analyze(records)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "results.json").write_text(json.dumps({**results, "missing": missing}, indent=2) + "\n")
    (args.output / "report.md").write_text(report(results, missing, args.threshold))
    print(f"{len(records)} judged images ({missing} without answers); wrote {args.output}")


if __name__ == "__main__":
    main()
