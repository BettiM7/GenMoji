"""Analyze the blind review of the guidance experiments.

Inputs are exported reviews (genmoji-review-<package>.json from review.html)
paired with the private keys written by pack_review.py, plus the sidecars of
the generated images for the cost table. The analysis follows the plan in
README.md ("Analysis plan"):

- element presence per prompt (seeds averaged), then over prompts, with 95%
  cluster-bootstrap intervals that resample prompts;
- CFG sweep: presence, style and artifacts by scale, base and LoRA, plus paired
  differences between scales and between models (exploratory, added after the
  results were seen);
- guidance at s = 7.5: each multi-condition weighting against CFG with 30 steps,
  paired by prompt and seed, exact sign-flip permutation test over prompts with
  Holm correction over the convex weightings w = 0.3, 0.5 and 0.7 (primary
  family); the sum weighting and CFG with 45 steps (equal network
  evaluations), when scored, are secondary and unadjusted;
- FLUX and Sana, when scored: each convex weighting against the same model's
  CFG with the same paired tests, unadjusted (exploratory), plus the standard
  CFG of every model side by side, from one rater;
- presence by element type (object, emotion, attribute, action);
- runtime and network evaluations per image;
- agreement between raters, and of one rater with themself on images scored twice.

Writes results.json, report.md and PNG figures to --output.
"""

import argparse
import hashlib
import json
import math
import statistics
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from genmoji.review_stats import (
    cohen_kappa,
    condition_summary,
    group_presence,
    holm,
    image_metrics,
    paired_comparison,
    summary,
)

ROOT = Path(__file__).resolve().parents[2]
SEED = 20261206
VARIANTS = ("base", "LoRA")
SWEEP = ("CFG s=3", "CFG s=5", "CFG s=7.5", "CFG s=10")
GUIDANCE = ("CFG 30 steps", "CFG 45 steps", "multi w0.3", "multi w0.5", "multi w0.7", "multi sum")
MULTI = GUIDANCE[2:]
# Holm family of hypothesis 2 (plan amended on 2026-12-07): the required convex weightings.
# Other weightings, when scored, are reported with unadjusted p values as secondary results.
PRIMARY = ("multi w0.3", "multi w0.5", "multi w0.7")
# Paired sweep differences, added on 2026-12-09 after the results were seen: exploratory, unadjusted.
SWEEP_STEPS = (("CFG s=5", "CFG s=3"), ("CFG s=7.5", "CFG s=3"), ("CFG s=10", "CFG s=3"), ("CFG s=10", "CFG s=5"))
SWEEP_METRICS = {
    "presence": lambda r: r["element_rate"],
    "style": lambda r: r["style"],
    "artifacts": lambda r: None if r["artifacts"] is None else float(r["artifacts"]),
}
# Other models (plan of 2026-12-09): each convex weighting against the same model's CFG, unadjusted, exploratory.
MODELS = {"FLUX": "CFG 28 steps", "Sana": "CFG 20 steps"}
MODEL_LABELS = (*MODELS.values(), *PRIMARY)
NAMES = {"base": "SD 1.5 base", "LoRA": "SD 1.5 + LoRA", "FLUX": "FLUX.2 Klein 4B", "Sana": "Sana 0.6B"}
GROUPS = ("object", "emotion", "attribute", "action")
CATEGORIES = ("simple", "attributes", "relationships")


# ---------------------------------------------------------------- loading

def load_reviews(pairs):
    records = []
    for worksheet_path, key_path in pairs:
        worksheet = json.loads(Path(worksheet_path).read_text())
        key = json.loads(Path(key_path).read_text())
        identifiers = [Path(row["image"]).stem for row in worksheet["images"]]
        if len(set(identifiers)) != len(identifiers) or set(identifiers) != set(key):
            raise ValueError(f"{worksheet_path} does not belong to {key_path}")
        package = worksheet.get("package") or Path(key_path).name.removesuffix("-private-key.json")
        rater = (worksheet.get("reviewer") or "").strip().casefold() or "unnamed"  # "Alessio" = "alessio"
        for row in worksheet["images"]:
            entry = key[Path(row["image"]).stem]
            records.append({**entry, **image_metrics(row), "category": row["category"], "package": package,
                            "element_scores": [element["score"] for element in row["expected_elements"]],
                            "family": "guidance" if package.startswith("guidance") else "cfg-sweep",
                            "rater": rater, "label": entry["condition"].split(" / ", 1)[1]})
    return records


def select(records, **criteria):
    return [r for r in records if all(r.get(k) == v if not isinstance(v, (set, tuple)) else r.get(k) in v
                                      for k, v in criteria.items())]


# ---------------------------------------------------------------- analyses

def summaries(records, labels, variants=VARIANTS):
    result = {}
    for variant in variants:
        for label in labels:
            chosen = select(records, variant=variant, label=label)
            if not chosen:
                continue
            entry = {"all": condition_summary(chosen, SEED)}
            for category in CATEGORIES:
                in_category = select(chosen, category=category)
                if in_category:
                    entry[category] = condition_summary(in_category, SEED)
            entry["groups"] = {group: summary(group_presence(chosen, group).values(), SEED) for group in GROUPS}
            result[f"{variant} / {label}"] = entry
    return result


def against(conditions, reference, labels):
    """Each condition against the reference on matching prompt and seed, with intervals by metric and element type."""
    rows = {}
    for label in labels:
        if not conditions[label]:
            continue
        row = paired_comparison(conditions[label], conditions[reference], seed=SEED)
        row.pop("per_prompt")
        row["groups"] = {}
        for group in GROUPS:
            current, base = group_presence(conditions[label], group), group_presence(conditions[reference], group)
            shared = sorted(current.keys() & base.keys())
            row["groups"][group] = summary([current[prompt] - base[prompt] for prompt in shared], SEED)
        for metric in ("style", "artifacts"):
            row[metric] = paired_comparison(conditions[label], conditions[reference],
                                            metric=SWEEP_METRICS[metric], seed=SEED)["difference"]
        rows[label] = row
    return rows


def comparisons(records):
    result = {}
    for variant in VARIANTS:
        conditions = {label: select(records, variant=variant, label=label) for label in GUIDANCE}
        if not conditions["CFG 30 steps"]:
            continue
        families = {"vs CFG 30 steps": "CFG 30 steps", "vs CFG 45 steps (equal evaluations)": "CFG 45 steps"}
        for family, reference in families.items():
            if not conditions[reference]:
                continue
            rows = against(conditions, reference, MULTI)
            primary = [label for label in rows if label in PRIMARY]
            adjusted = dict(zip(primary, holm([rows[label]["permutation_p"] for label in primary])))
            for label, row in rows.items():
                row["permutation_p_holm"] = adjusted.get(label)  # None outside the primary family
            result[f"{variant} {family}"] = rows
        if conditions["CFG 45 steps"]:
            row = paired_comparison(conditions["CFG 45 steps"], conditions["CFG 30 steps"], seed=SEED)
            row.pop("per_prompt")
            result[f"{variant} CFG 45 vs 30 steps"] = {"CFG 45 steps": row}
    return result


def model_comparisons(records):
    """FLUX and Sana: each convex weighting against the same model's standard CFG."""
    result = {}
    for model, reference in MODELS.items():
        conditions = {label: select(records, variant=model, label=label) for label in (reference, *PRIMARY)}
        if conditions[reference]:
            result[model] = against(conditions, reference, PRIMARY)
    return result


def cfg_baselines(sweep, guidance):
    """Standard CFG of every model on the compositional prompts, all scored by the rater of FLUX and Sana.

    SD's images at s = 7.5 come from the sweep packages, because that rater did not score every guidance-core
    package. SD is left out unless they cover the same prompts.
    """
    models = {model: select(guidance, variant=model, label=label) for model, label in MODELS.items()}
    models = {model: chosen for model, chosen in models.items() if chosen}
    raters = {r["rater"] for chosen in models.values() for r in chosen}
    if len(raters) != 1:
        return {}
    rater, prompts = raters.pop(), {r["prompt_id"] for chosen in models.values() for r in chosen}
    sd = {variant: [r for r in select(sweep, variant=variant, label="CFG s=7.5", rater=rater)
                    if r["prompt_id"] in prompts] for variant in VARIANTS}
    chosen = {**{v: rows for v, rows in sd.items() if {r["prompt_id"] for r in rows} == prompts}, **models}
    return {"rater": rater, "models": {
        variant: {"all": condition_summary(rows, SEED),
                  "groups": {group: summary(group_presence(rows, group).values(), SEED) for group in GROUPS}}
        for variant, rows in chosen.items()}}


def sweep_comparisons(records):
    """Paired differences in the CFG sweep on matching prompt and seed (exploratory).

    Within each model, each scale against s = 3 and s = 10 against s = 5; between models, LoRA against base at
    each scale. Every metric gets its own unadjusted permutation p.
    """
    def compare(current, reference):
        rows = {}
        for metric, value in SWEEP_METRICS.items():
            row = paired_comparison(current, reference, metric=value, seed=SEED)
            row.pop("per_prompt")
            rows[metric] = row
        return rows

    short = lambda label: label.removeprefix("CFG ")
    within, between = {}, {}
    for variant in VARIANTS:
        for current, reference in SWEEP_STEPS:
            chosen = select(records, variant=variant, label=current)
            baseline = select(records, variant=variant, label=reference)
            if chosen and baseline:
                within.setdefault(variant, {})[f"{short(current)} − {short(reference)}"] = compare(chosen, baseline)
    for scale in SWEEP:
        lora, base = select(records, variant="LoRA", label=scale), select(records, variant="base", label=scale)
        if lora and base:
            between[short(scale)] = compare(lora, base)
    return {"within": within, "between": between}


def agreement(records):
    by_source = defaultdict(list)
    for record in records:
        by_source[record["source"]].append(record)
    result = {}
    for kind in ("between raters", "same rater, two packages"):
        element_pairs, style_pairs = [], []
        for group in by_source.values():
            for i, first in enumerate(group):
                for second in group[i + 1:]:
                    same_rater = first["rater"] == second["rater"]
                    if same_rater != (kind == "same rater, two packages"):
                        continue
                    if same_rater and first["package"] == second["package"]:
                        continue
                    if not same_rater and first["family"] != second["family"]:
                        continue  # compare raters within one review context only
                    for a, b in zip(first["element_scores"], second["element_scores"]):
                        if a in (0, 1) and b in (0, 1):
                            element_pairs.append((a, b))
                    if first["style"] and second["style"]:
                        style_pairs.append((first["style"], second["style"]))
        if element_pairs or style_pairs:
            result[kind] = {
                "element_pairs": len(element_pairs),
                "element_agreement": statistics.fmean(a == b for a, b in element_pairs) if element_pairs else None,
                "element_kappa": cohen_kappa(element_pairs, categories=[0, 1]),
                "style_pairs": len(style_pairs),
                "style_mean_abs_difference": statistics.fmean(abs(a - b) for a, b in style_pairs) if style_pairs else None,
                "style_weighted_kappa": cohen_kappa(style_pairs, weights="quadratic", categories=[1, 2, 3, 4, 5]),
            }
    return result


def costs(results_root):
    """Runtime per image by run, leaving out the first image of every process."""
    runs = {}
    for root in sorted(p for p in results_root.iterdir() if p.is_dir()):
        if root.name in ("check", "demo", "smoke", "review", "analysis", "sheets"):
            continue
        for directory in [d for d in root.iterdir() if d.is_dir()] if root.name == "timing" else [root]:
            sidecars = [s for s in directory.rglob("seed_*.json") if s.with_suffix(".png").is_file()]
            if not sidecars:
                continue
            rows = []
            for sidecar in sidecars:
                metadata = json.loads(sidecar.read_text())
                rows.append((sidecar.with_suffix(".png").stat().st_mtime, metadata))
            rows.sort(key=lambda item: item[0])
            first_of_process = rows[0][1] if not any("cold_generation" in m for _, m in rows) else None
            grouped = defaultdict(list)
            for _, metadata in rows:
                if metadata.get("cold_generation") or metadata is first_of_process:
                    continue
                name = metadata.get("condition", "?")
                if metadata.get("part"):  # each part ran on its own machine
                    name += f" (part {metadata['part']})"
                nfe = metadata.get("total_nfe") or metadata.get("nfe_per_step", 2) * metadata["steps"]
                grouped[(name, nfe)].append(metadata["elapsed_seconds"])
            for (name, nfe), values in sorted(grouped.items()):
                quartiles = statistics.quantiles(values, n=4) if len(values) > 1 else [values[0]] * 3
                runs[f"{directory.relative_to(results_root)} / {name}"] = {
                    "images": len(values), "nfe": nfe, "median_seconds": statistics.median(values),
                    "iqr_seconds": [quartiles[0], quartiles[2]]}
    return runs


# ---------------------------------------------------------------- report

def pct(entry):
    if not entry or entry.get("mean") is None:
        return "–"
    low, high = entry["ci95"]
    interval = f" [{100 * low:.1f}, {100 * high:.1f}]" if low is not None else ""
    return f"{100 * entry['mean']:.1f}%{interval}"


def num(entry, digits=2):
    if not entry or entry.get("mean") is None:
        return "–"
    low, high = entry["ci95"]
    interval = f" [{low:.{digits}f}, {high:.{digits}f}]" if low is not None else ""
    return f"{entry['mean']:.{digits}f}{interval}"


def points(entry, factor=100, digits=1):
    if not entry or entry.get("mean") is None:
        return "–"
    low, high = entry["ci95"]
    signed = lambda v: f"{factor * (0.0 if abs(v) < 1e-12 else v):+.{digits}f}"  # no "-0.0" from rounding noise
    return f"{signed(entry['mean'])} [{signed(low)}, {signed(high)}]" if low is not None else signed(entry["mean"])


def pval(p):
    return "–" if p is None else "<0.001" if p < 0.001 else f"{p:.3f}"


def condition_table(lines, table, labels, scope, variants=VARIANTS):
    lines.append("| Condition | Images | Elements present | All present | Style (1–5) | Artifacts |")
    lines.append("|---|---|---|---|---|---|")
    for variant in variants:
        for label in labels:
            entry = table.get(f"{variant} / {label}", {}).get(scope)
            if entry:
                lines.append(f"| {variant} · {label} | {entry['images']} | {pct(entry['element_rate'])} | "
                             f"{pct(entry['all_present'])} | {num(entry['style'])} | {pct(entry['artifacts'])} |")
    lines.append("")


def group_table(lines, table, labels, variants=VARIANTS):
    lines.append("| Condition | " + " | ".join(GROUPS) + " |")
    lines.append("|---|" + "---|" * len(GROUPS))
    for variant in variants:
        for label in labels:
            entry = table.get(f"{variant} / {label}")
            if entry:
                lines.append(f"| {variant} · {label} | " + " | ".join(pct(entry["groups"][g]) for g in GROUPS) + " |")
    lines.append("")


def difference_table(lines, rows):
    lines += ["| Condition | Difference | p (Holm) | Sign test +/−/= (p) | Image pairs "
              "better/equal/worse | Style difference | " + " | ".join(GROUPS) + " |",
              "|---|---|---|---|---|---|" + "---|" * len(GROUPS)]
    for label, row in rows.items():
        test = row["sign_test"]
        adjusted = row.get("permutation_p_holm")
        p_text = pval(adjusted) if adjusted is not None else f"{pval(row['permutation_p'])} (unadjusted)"
        pairs = row["image_pairs"]
        groups = " | ".join(points(row["groups"][g]) for g in GROUPS) if "groups" in row else \
            " | ".join("–" for _ in GROUPS)
        style = num(row["style"]) if "style" in row else "–"
        lines.append(f"| {label} | {points(row['difference'])} | {p_text} | "
                     f"{test['positive']}/{test['negative']}/{test['ties']} ({pval(test['p'])}) | "
                     f"{pairs['better']}/{pairs['equal']}/{pairs['worse']} | {style} | {groups} |")
    lines.append("")


def model_sections(lines, results):
    """FLUX and Sana, then the method and standard CFG in every model."""
    lines += [f"## Other models: FLUX and Sana ({results['prompts']['guidance']} compositional prompts)", "",
              "Pretrained models without adapter, each at its own standard settings: FLUX.2 Klein Base 4B with 28 "
              "steps and guidance 4.0, Sana 0.6B with 20 steps and guidance 4.5. Each weighting is compared with the "
              "same model's CFG. Exploratory: every p value is unadjusted.", ""]
    condition_table(lines, results["models"], MODEL_LABELS, "all", MODELS)
    for category in CATEGORIES[1:]:
        lines += [f"### {category.capitalize()} prompts, FLUX and Sana", ""]
        condition_table(lines, results["models"], MODEL_LABELS, category, MODELS)
    lines += ["### Presence by element type, FLUX and Sana", ""]
    group_table(lines, results["models"], MODEL_LABELS, MODELS)
    lines += ["### Paired differences in element presence, FLUX and Sana (percentage points)", ""]
    for model, rows in results["model_comparisons"].items():
        lines += [f"**{model} vs {MODELS[model]}**", ""]
        difference_table(lines, rows)
    every = {**{v: results["comparisons"].get(f"{v} vs CFG 30 steps", {}) for v in VARIANTS},
             **results["model_comparisons"]}
    lines += ["### The method against standard CFG in every model", "",
              "Paired differences from each model's own CFG. Elements present and artifacts in percentage points, "
              "style in points of the 1–5 scale. p: unadjusted permutation test on elements present; the primary, "
              "Holm-adjusted test of Stable Diffusion is in its own section.", "",
              "| Model · weighting | Elements present | p | Style | Artifacts |", "|---|---|---|---|---|"]
    for variant, rows in every.items():
        for label in PRIMARY:
            if label in rows:
                row = rows[label]
                lines.append(f"| {NAMES[variant]} · {label.removeprefix('multi ')} | {points(row['difference'])} | "
                             f"{pval(row['permutation_p'])} | {points(row['style'], 1, 2)} | "
                             f"{points(row['artifacts'])} |")
    lines.append("")
    baselines = results["cfg_baselines"]
    if baselines:
        lines += ["### Standard CFG in every model", "",
                  f"All scores by {baselines['rater']}. The Stable Diffusion images at s = 7.5 come from the sweep "
                  "packages, so their numbers differ from the guidance tables, where the primary rater scored the "
                  "attributes prompts. Each model was scored in its own session, so small differences in style are "
                  "not meaningful.", "",
                  "| Model | Images | Elements present | All present | Style (1–5) | Artifacts | "
                  + " | ".join(GROUPS) + " |", "|---|---|---|---|---|---|" + "---|" * len(GROUPS)]
        for variant, entry in baselines["models"].items():
            row = entry["all"]
            lines.append(f"| {NAMES[variant]} | {row['images']} | {pct(row['element_rate'])} | "
                         f"{pct(row['all_present'])} | {num(row['style'])} | {pct(row['artifacts'])} | "
                         + " | ".join(pct(entry["groups"][g]) for g in GROUPS) + " |")
        lines.append("")


def write_report(path, results):
    lines = ["# Guidance review results", "",
             f"Generated {results['generated']} by `experiments/guidance/analyze_scores.py`. "
             f"Primary rater: **{results['primary_rater']}**; a package that only another rater scored is analyzed "
             f"with that rater's scores (see Inputs). Intervals are 95% cluster-bootstrap intervals over "
             f"prompts (10,000 resamples, seed {SEED}); seeds are averaged within each prompt first."
             + (f" **Seeds left out: {', '.join(map(str, results['excluded_seeds']))}.**" if results["excluded_seeds"] else ""),
             ""]
    lines += ["## Inputs", "", "| Package | Rater | Images | Main analysis | Unclear elements | Unrated elements |",
              "|---|---|---|---|---|---|"]
    for row in results["inputs"]:
        used = "yes" if row["main_analysis"] else "agreement only"
        lines.append(f"| {row['package']} | {row['rater']} | {row['images']} | {used} | {row['unclear']} | "
                     f"{row['unrated']} |")
    lines.append("")
    if results["cfg_sweep"]:
        lines += [f"## CFG sweep (30 steps, {results['prompts']['cfg-sweep']} prompts)", ""]
        condition_table(lines, results["cfg_sweep"], SWEEP, "all")
        for category in CATEGORIES:
            lines += [f"### {category.capitalize()} prompts", ""]
            condition_table(lines, results["cfg_sweep"], SWEEP, category)
        lines += ["### Presence by element type", ""]
        group_table(lines, results["cfg_sweep"], SWEEP)
        paired = results.get("sweep_comparisons") or {}
        rows = [(f"{variant} · {step}", row) for variant, steps in paired.get("within", {}).items()
                for step, row in steps.items()]
        rows += [(f"LoRA − base · {scale}", row) for scale, row in paired.get("between", {}).items()]
        if rows:
            lines += ["### Paired differences between scales and models (exploratory)", "",
                      "Added on 2026-12-09, after the results were seen; not part of the planned tests. Mean over "
                      "prompts of the per-prompt difference on matching prompt and seed, with its 95% interval and "
                      "the unadjusted p of the sign-flip permutation test over prompts (Monte Carlo above 20 "
                      "prompts). Elements present and artifacts in percentage points, style in points of the "
                      "1–5 scale.", "",
                      "| Comparison | Elements present | p | Style | p | Artifacts | p |",
                      "|---|---|---|---|---|---|---|"]
            for name, row in rows:
                lines.append(f"| {name} | {points(row['presence']['difference'])} | {pval(row['presence']['permutation_p'])} | "
                             f"{points(row['style']['difference'], 1, 2)} | {pval(row['style']['permutation_p'])} | "
                             f"{points(row['artifacts']['difference'])} | {pval(row['artifacts']['permutation_p'])} |")
            lines.append("")
    if results["guidance"]:
        lines += [f"## Guidance at s = 7.5 ({results['prompts']['guidance']} compositional prompts)", ""]
        condition_table(lines, results["guidance"], GUIDANCE, "all")
        for category in CATEGORIES[1:]:
            lines += [f"### {category.capitalize()} prompts", ""]
            condition_table(lines, results["guidance"], GUIDANCE, category)
        lines += ["### Presence by element type", ""]
        group_table(lines, results["guidance"], GUIDANCE)
        lines += ["### Paired differences in element presence (percentage points)", "",
                  "Prompt-level mean difference with its 95% interval. p: exact sign-flip permutation test over "
                  "prompts, Holm-adjusted over the convex weightings w0.3, w0.5 and w0.7 (the primary family); "
                  "other rows are secondary and show the unadjusted p. The sign test (prompts improved / worse / "
                  "tied, unadjusted p) is a robustness check.", ""]
        for family, rows in results["comparisons"].items():
            lines += [f"**{family}**", ""]
            difference_table(lines, rows)
    if results["models"]:
        model_sections(lines, results)
    if results["agreement"]:
        lines += ["## Agreement", "", "| Comparison | Element pairs | Agreement | Cohen's κ | Style pairs | "
                  "Mean |Δ style| | Weighted κ |", "|---|---|---|---|---|---|---|"]
        for kind, row in results["agreement"].items():
            fmt = lambda v, d=2: "–" if v is None else f"{v:.{d}f}"
            lines.append(f"| {kind} | {row['element_pairs']} | {fmt(row['element_agreement'])} | "
                         f"{fmt(row['element_kappa'])} | {row['style_pairs']} | {fmt(row['style_mean_abs_difference'])} | "
                         f"{fmt(row['style_weighted_kappa'])} |")
        lines.append("")
    if results["costs"]:
        lines += ["## Runtime per image", "",
                  "Median wall-clock seconds per image, first image of each process left out. Only runs without other "
                  "GPU work at the same time are comparable (see README).", "",
                  "| Run / condition | Images | Network evaluations | Median s | IQR s |", "|---|---|---|---|---|"]
        for name, row in results["costs"].items():
            lines.append(f"| {name} | {row['images']} | {row['nfe']} | {row['median_seconds']:.1f} | "
                         f"{row['iqr_seconds'][0]:.1f}–{row['iqr_seconds'][1]:.1f} |")
        lines.append("")
    path.write_text("\n".join(lines))


# ---------------------------------------------------------------- figures

# Validated categorical slots 1, 2, 3 and 7 (dataviz palette); four models together are drawn in separate panels.
COLORS = {"base": "#257de0", "LoRA": "#f47230", "FLUX": "#00b894", "Sana": "#6a4ce2"}
TEXT, MUTED, GRID = "#191919", "#666666", "#e3e3e3"
SCALE = 2  # draw at twice the size for crisp output


def font(size, bold=False):
    name = "Arial Bold.ttf" if bold else "Arial.ttf"
    try:
        return ImageFont.truetype(f"/System/Library/Fonts/Supplemental/{name}", size * SCALE)
    except OSError:
        return ImageFont.load_default()


def marker(draw, x, y, variant):
    r = 4.5 * SCALE
    if variant in ("base", "FLUX"):
        draw.ellipse([x - r, y - r, x + r, y + r], fill=COLORS[variant], outline="white", width=SCALE)
    else:
        draw.rectangle([x - r, y - r, x + r, y + r], fill=COLORS[variant], outline="white", width=SCALE)


def legend(draw, x, y, variants=VARIANTS):
    for variant in variants:
        marker(draw, x, y + 7 * SCALE, variant)
        draw.text((x + 10 * SCALE, y), variant, fill=TEXT, font=font(12))
        x += 70 * SCALE


def line_panel(draw, box, series, ticks, y_range, title, y_label, y_format):
    left, top, right, bottom = [v * SCALE for v in box]
    draw.text((left, top - 56 * SCALE), title, fill=TEXT, font=font(13, True))
    low, high = y_range
    ypos = lambda v: bottom - (v - low) / (high - low) * (bottom - top)
    xpos = lambda i: left + (i + 0.5) / len(ticks) * (right - left)
    for step in range(5):
        value = low + step * (high - low) / 4
        draw.line([left, ypos(value), right, ypos(value)], fill=GRID, width=SCALE)
        draw.text((left - 8 * SCALE, ypos(value)), y_format(value), fill=MUTED, font=font(10), anchor="rm")
    for i, tick in enumerate(ticks):
        draw.text((xpos(i), bottom + 8 * SCALE), tick, fill=MUTED, font=font(10), anchor="mt")
    draw.text((left - 50 * SCALE, top - 14 * SCALE), y_label, fill=MUTED, font=font(10), anchor="ls")
    ends = {}
    for variant, values in series.items():
        offset = (-4 if variant == "base" else 4) * SCALE
        coords = [(xpos(i) + offset, ypos(v["mean"])) for i, v in enumerate(values) if v and v["mean"] is not None]
        if len(coords) > 1:
            draw.line(coords, fill=COLORS[variant], width=2 * SCALE)
        for i, v in enumerate(values):
            if v and v["mean"] is not None:
                if v["ci95"][0] is not None:
                    draw.line([xpos(i) + offset, ypos(v["ci95"][0]), xpos(i) + offset, ypos(v["ci95"][1])],
                              fill=COLORS[variant], width=SCALE)
                marker(draw, xpos(i) + offset, ypos(v["mean"]), variant)
        if coords:
            ends[variant] = list(coords[-1])
    if len(ends) == 2 and abs(ends["base"][1] - ends["LoRA"][1]) < 16 * SCALE:  # keep end labels apart
        upper, lower = sorted(ends, key=lambda v: ends[v][1])
        middle = (ends[upper][1] + ends[lower][1]) / 2
        ends[upper][1], ends[lower][1] = middle - 8 * SCALE, middle + 8 * SCALE
    for variant, (x, y) in ends.items():
        draw.text((x + 10 * SCALE, y), variant, fill=TEXT, font=font(11), anchor="lm")


def dot_panel(draw, box, rows, series, x_range, title, x_label, x_format, zero=False, labels=True, ticks=5,
              variants=VARIANTS):
    left, top, right, bottom = [v * SCALE for v in box]
    draw.text((8 * SCALE, top - 34 * SCALE), title, fill=TEXT, font=font(13, True))
    low, high = x_range
    xpos = lambda v: left + (v - low) / (high - low) * (right - left)
    row_height = (bottom - top) / len(rows)
    for step in range(ticks):
        value = low + step * (high - low) / (ticks - 1)
        draw.line([xpos(value), top, xpos(value), bottom], fill=GRID, width=SCALE)
        draw.text((xpos(value), bottom + 6 * SCALE), x_format(value), fill=MUTED, font=font(10), anchor="mt")
    if zero and low < 0 < high:
        draw.line([xpos(0), top, xpos(0), bottom], fill=MUTED, width=SCALE)
    draw.text(((left + right) / 2, bottom + 24 * SCALE), x_label, fill=MUTED, font=font(10), anchor="mt")
    for r, row in enumerate(rows):
        y = top + (r + 0.5) * row_height
        if labels:
            draw.text((left - 10 * SCALE, y), row, fill=TEXT, font=font(11), anchor="rm")
        for position, variant in enumerate(variants):
            v = series.get(variant, {}).get(row)
            if not v or v["mean"] is None:
                continue
            offset = 0 if len(variants) == 1 else (5 if position else -5) * SCALE
            if v["ci95"][0] is not None:
                draw.line([xpos(v["ci95"][0]), y + offset, xpos(v["ci95"][1]), y + offset],
                          fill=COLORS[variant], width=2 * SCALE)
            marker(draw, xpos(v["mean"]), y + offset, variant)


def canvas(width, height):
    image = Image.new("RGB", (width * SCALE, height * SCALE), "white")
    return image, ImageDraw.Draw(image)


def figures(results, directory):
    directory.mkdir(parents=True, exist_ok=True)
    written = []
    percent = lambda v: f"{100 * v:.0f}%"
    if results["cfg_sweep"]:
        image, draw = canvas(820, 360)
        legend(draw, 32 * SCALE, 12 * SCALE)
        for column, (metric, title, y_range, fmt, label) in enumerate((
                ("element_rate", "Expected elements present", (0, 1), percent, "per prompt, mean"),
                ("style", "Emoji style", (1, 5), lambda v: f"{v:.0f}", "1–5"))):
            series = {variant: [results["cfg_sweep"].get(f"{variant} / {s}", {}).get("all", {}).get(metric)
                                for s in SWEEP] for variant in VARIANTS}
            line_panel(draw, (60 + column * 400, 90, 400 + column * 400, 320), series,
                       [s.removeprefix("CFG ") for s in SWEEP], y_range, title, label, fmt)
        image.save(directory / "cfg_sweep.png")
        written.append("cfg_sweep.png")
    within = (results.get("sweep_comparisons") or {}).get("within") or {}
    if within:
        rows = list(dict.fromkeys(name for by_step in within.values() for name in by_step))
        bottom = 110 + 45 * len(rows)
        image, draw = canvas(940, bottom + 50)
        legend(draw, 32 * SCALE, 12 * SCALE)
        draw.text((32 * SCALE, 44 * SCALE), "Change vs a lower CFG scale (same prompt and seed)", fill=TEXT,
                  font=font(13, True))
        for column, (metric, title, x_label, step, x_format) in enumerate((
                ("presence", "Elements present", "percentage points", 0.1,
                 lambda v: "0" if abs(v) < 1e-9 else f"{100 * v:+.0f}"),
                ("style", "Emoji style", "points on the 1–5 scale", 0.5,
                 lambda v: "0" if abs(v) < 1e-9 else f"{v:+.1f}"))):
            series = {variant: {row: by_step[row][metric]["difference"] for row in rows if row in by_step}
                      for variant, by_step in within.items()}
            widest = max([abs(x) for values in series.values() for v in values.values()
                          if v["mean"] is not None for x in v["ci95"] if x is not None], default=0)
            span = step * math.ceil((widest + step / 10) / step)  # symmetric around 0, past the widest interval
            box = (130 + column * 430, 110, 470 + column * 430, bottom)
            dot_panel(draw, box, rows, series, (-span, span), "", x_label, x_format, zero=True,
                      labels=column == 0, ticks=2 * round(span / step) + 1)
            draw.text(((box[0] + box[2]) / 2 * SCALE, 88 * SCALE), title, fill=TEXT, font=font(12, True), anchor="mm")
        image.save(directory / "cfg_sweep_differences.png")
        written.append("cfg_sweep_differences.png")
    if results["guidance"]:
        present = [label for label in GUIDANCE if any(f"{v} / {label}" in results["guidance"] for v in VARIANTS)]
        bottom = 90 + 40 * len(present)
        image, draw = canvas(720, bottom + 50)
        legend(draw, 32 * SCALE, 12 * SCALE)
        series = {variant: {label: results["guidance"].get(f"{variant} / {label}", {}).get("all", {}).get("element_rate")
                            for label in present} for variant in VARIANTS}
        dot_panel(draw, (150, 90, 690, bottom), present, series, (0, 1),
                  "Expected elements present, s = 7.5, compositional prompts", "per prompt, mean", percent)
        image.save(directory / "guidance_conditions.png")
        written.append("guidance_conditions.png")
        rows = [label for label in MULTI if label in present]
        differences = {variant: {label: results["comparisons"].get(f"{variant} vs CFG 30 steps", {}).get(label, {})
                                 .get("difference") for label in rows} for variant in VARIANTS}
        values = [v for d in differences.values() for v in d.values() if v and v["mean"] is not None]
        span = max([0.1] + [abs(x) for v in values for x in (v["ci95"][0] or 0, v["ci95"][1] or 0)])
        span = min(1.0, round(span + 0.05, 1))
        bottom = 90 + 45 * len(rows)
        image, draw = canvas(720, bottom + 50)
        legend(draw, 32 * SCALE, 12 * SCALE)
        dot_panel(draw, (150, 90, 690, bottom), rows, differences, (-span, span),
                  "Change in elements present vs CFG 30 steps (same prompt and seed)", "percentage points",
                  lambda v: "0" if abs(v) < 1e-9 else f"{100 * v:+.0f}", zero=True)
        image.save(directory / "guidance_differences.png")
        written.append("guidance_differences.png")
        bottom = 110 + round(260 * len(present) / 6)
        image, draw = canvas(1060, bottom + 70)
        legend(draw, 32 * SCALE, 12 * SCALE)
        draw.text((32 * SCALE, 44 * SCALE), "Presence by element type, s = 7.5", fill=TEXT, font=font(13, True))
        for column, group in enumerate(GROUPS):
            series = {variant: {label: results["guidance"].get(f"{variant} / {label}", {}).get("groups", {}).get(group)
                                for label in present} for variant in VARIANTS}
            box = (130 + column * 235, 110, 320 + column * 235, bottom)
            dot_panel(draw, box, present, series, (0, 1), "", "present", percent, labels=column == 0, ticks=3)
            draw.text(((box[0] + box[2]) / 2 * SCALE, 88 * SCALE), group, fill=TEXT, font=font(12, True), anchor="mm")
        image.save(directory / "guidance_by_type.png")
        written.append("guidance_by_type.png")
    if results["models"]:
        written += model_figures(results, directory, percent)
    return written


def model_figures(results, directory, percent):
    """FLUX and Sana by condition and element type, then the method's effect in every model."""
    rows = ["CFG", *PRIMARY]
    shown = [model for model in MODELS if any(key.startswith(f"{model} / ") for key in results["models"])]
    entry = lambda model, row: results["models"].get(f"{model} / {MODELS[model] if row == 'CFG' else row}", {})
    bottom = 90 + 40 * len(rows)
    image, draw = canvas(720, bottom + 50)
    legend(draw, 32 * SCALE, 12 * SCALE, shown)
    series = {model: {row: entry(model, row).get("all", {}).get("element_rate") for row in rows} for model in shown}
    dot_panel(draw, (150, 90, 690, bottom), rows, series, (0, 1),
              "Expected elements present, FLUX and Sana, compositional prompts", "per prompt, mean", percent,
              variants=shown)
    image.save(directory / "models_conditions.png")

    bottom = 110 + round(260 * len(rows) / 6)
    image, draw = canvas(1060, bottom + 70)
    legend(draw, 32 * SCALE, 12 * SCALE, shown)
    draw.text((32 * SCALE, 44 * SCALE), "Presence by element type, FLUX and Sana", fill=TEXT, font=font(13, True))
    for column, group in enumerate(GROUPS):
        series = {model: {row: entry(model, row).get("groups", {}).get(group) for row in rows} for model in shown}
        box = (130 + column * 235, 110, 320 + column * 235, bottom)
        dot_panel(draw, box, rows, series, (0, 1), "", "present", percent, labels=column == 0, ticks=3,
                  variants=shown)
        draw.text(((box[0] + box[2]) / 2 * SCALE, 88 * SCALE), group, fill=TEXT, font=font(12, True), anchor="mm")
    image.save(directory / "models_by_type.png")

    every = {**{v: results["comparisons"].get(f"{v} vs CFG 30 steps", {}) for v in VARIANTS},
             **results["model_comparisons"]}
    every = {variant: found for variant, found in every.items() if found}
    bounds = [x for found in every.values() for label in PRIMARY if label in found
              for x in found[label]["difference"]["ci95"] if x is not None]
    low = min(-0.1, 0.1 * math.floor((min(bounds) - 0.01) / 0.1))  # 10-point steps past every interval, 0 inside
    high = max(0.1, 0.1 * math.ceil((max(bounds) + 0.01) / 0.1))
    bottom = 110 + 40 * len(PRIMARY)
    image, draw = canvas(70 + 245 * len(every), bottom + 50)
    draw.text((32 * SCALE, 24 * SCALE), "Change in elements present vs each model's own CFG (same prompt and seed)",
              fill=TEXT, font=font(13, True))
    for column, (variant, found) in enumerate(every.items()):
        series = {variant: {label: found[label]["difference"] for label in PRIMARY if label in found}}
        box = (100 + column * 240, 100, 310 + column * 240, bottom)
        dot_panel(draw, box, PRIMARY, series, (low, high), "", "percentage points",
                  lambda v: "0" if abs(v) < 1e-9 else f"{100 * v:+.0f}", zero=True, labels=column == 0,
                  ticks=round((high - low) / 0.1) + 1, variants=(variant,))
        draw.text(((box[0] + box[2]) / 2 * SCALE, 78 * SCALE), NAMES[variant], fill=TEXT, font=font(12, True),
                  anchor="mm")
    image.save(directory / "models_differences.png")
    return ["models_conditions.png", "models_by_type.png", "models_differences.png"]


# ---------------------------------------------------------------- main

def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--review", nargs=2, action="append", required=True, metavar=("REVIEW_JSON", "KEY_JSON"),
                        help="Exported review and its private key; repeat for every package and rater")
    parser.add_argument("--rater", help="Primary rater; defaults to the rater with the most scored images")
    parser.add_argument("--exclude-seed", type=int, action="append", default=[],
                        help="Leave out a seed, for sensitivity analyses (e.g. seed 42, seen unblinded)")
    parser.add_argument("--results", type=Path, default=ROOT / "outputs" / "guidance", help="Generated images")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "guidance" / "analysis")
    args = parser.parse_args()

    records = [r for r in load_reviews(args.review) if r["seed"] not in args.exclude_seed]
    raters = Counter(r["rater"] for r in records)
    primary = args.rater or raters.most_common(1)[0][0]
    if primary not in raters:
        parser.error(f"Unknown rater {primary}; found {', '.join(raters)}")
    # Each package is analyzed with one rater's scores: the primary rater's when they scored it, otherwise
    # those of the only rater who did. Each package holds every condition of its prompts, so paired
    # comparisons never mix raters. Sample packages (e.g. cfg-sweep-sample96) serve agreement only.
    owners = {}
    for package in sorted({r["package"] for r in records}):
        scored_by = {r["rater"] for r in select(records, package=package)}
        if "-sample" in package:
            continue
        if primary in scored_by:
            owners[package] = primary
        elif len(scored_by) == 1:
            owners[package] = scored_by.pop()
        else:
            parser.error(f"{package} was scored by {', '.join(sorted(scored_by))} but not by the primary rater "
                         f"{primary}; choose one with --rater")
    main_records = [r for r in records if owners.get(r["package"]) == r["rater"]]
    # A second scoring of the same image is used for agreement only.
    sweep = select(main_records, family="cfg-sweep")
    guidance = select(main_records, family="guidance")
    for family, chosen in (("cfg-sweep", sweep), ("guidance", guidance)):
        repeated = [source for source, n in Counter(r["source"] for r in chosen).items() if n > 1]
        if repeated:  # e.g. a baseline scored again in a later package: would be counted twice
            parser.error(f"{len(repeated)} images were scored twice within the {family} family "
                         f"(e.g. {repeated[0]}); comparing such packages needs a common-baseline analysis")
    inputs = []
    for package in sorted({(r["package"], r["rater"]) for r in records}):
        chosen = select(records, package=package[0], rater=package[1])
        inputs.append({"package": package[0], "rater": package[1], "images": len(chosen),
                       "main_analysis": owners.get(package[0]) == package[1],
                       "unclear": sum(r["unclear"] for r in chosen), "unrated": sum(r["unrated"] for r in chosen)})
    results = {
        "generated": datetime.now().isoformat(timespec="seconds"),
        "primary_rater": primary,
        "excluded_seeds": args.exclude_seed,
        "inputs": inputs,
        # Reviews live outside Git: the hashes tie these results to the exact files.
        "input_files": [{"review": review, "review_sha256": hashlib.sha256(Path(review).read_bytes()).hexdigest(),
                         "key": key, "key_sha256": hashlib.sha256(Path(key).read_bytes()).hexdigest()}
                        for review, key in args.review],
        "prompts": {"cfg-sweep": len({r["prompt_id"] for r in sweep}),
                    "guidance": len({r["prompt_id"] for r in guidance})},
        "cfg_sweep": summaries(sweep, SWEEP),
        "sweep_comparisons": sweep_comparisons(sweep),
        "guidance": summaries(guidance, GUIDANCE),
        "comparisons": comparisons(guidance),
        "models": summaries(guidance, MODEL_LABELS, MODELS),
        "model_comparisons": model_comparisons(guidance),
        "cfg_baselines": cfg_baselines(sweep, guidance),
        "agreement": agreement(records),
        "costs": costs(args.results) if args.results.is_dir() else {},
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    write_report(args.output / "report.md", results)
    written = figures(results, args.output / "figures")
    print(f"Wrote {args.output / 'results.json'}, {args.output / 'report.md'} and {len(written)} figures")


if __name__ == "__main__":
    main()
