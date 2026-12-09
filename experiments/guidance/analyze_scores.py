"""Analyze the blind review of the guidance experiments.

Inputs are exported reviews (genmoji-review-<package>.json from review.html)
paired with the private keys written by pack_review.py, plus the sidecars of
the generated images for the cost table. The analysis follows the plan in
README.md ("Analysis plan"):

- element presence per prompt (seeds averaged), then over prompts, with 95%
  cluster-bootstrap intervals that resample prompts;
- CFG sweep: presence, style and artifacts by scale, base and LoRA;
- guidance at s = 7.5: each multi-condition weighting against CFG with 30 steps,
  paired by prompt and seed, exact sign-flip permutation test over prompts with
  Holm correction over the convex weightings w = 0.3, 0.5 and 0.7 (primary
  family); the sum weighting and CFG with 45 steps (equal network
  evaluations), when scored, are secondary and unadjusted;
- presence by element type (object, emotion, attribute, action);
- runtime and network evaluations per image;
- agreement between raters, and of one rater with themself on images scored twice.

Writes results.json, report.md and PNG figures to --output.
"""

import argparse
import hashlib
import json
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

def summaries(records, labels):
    result = {}
    for variant in VARIANTS:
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
            rows = {label: paired_comparison(conditions[label], conditions[reference], seed=SEED)
                    for label in MULTI if conditions[label]}
            primary = [label for label in rows if label in PRIMARY]
            adjusted = dict(zip(primary, holm([rows[label]["permutation_p"] for label in primary])))
            for label, row in rows.items():
                row["permutation_p_holm"] = adjusted.get(label)  # None outside the primary family
                row["groups"] = {}
                for group in GROUPS:
                    current, base = group_presence(conditions[label], group), group_presence(conditions[reference], group)
                    shared = sorted(current.keys() & base.keys())
                    row["groups"][group] = summary([current[prompt] - base[prompt] for prompt in shared], SEED)
                row["style"] = paired_comparison(conditions[label], conditions[reference],
                                                 metric=lambda r: r["style"], seed=SEED)["difference"]
                row.pop("per_prompt")
            result[f"{variant} {family}"] = rows
        if conditions["CFG 45 steps"]:
            row = paired_comparison(conditions["CFG 45 steps"], conditions["CFG 30 steps"], seed=SEED)
            row.pop("per_prompt")
            result[f"{variant} CFG 45 vs 30 steps"] = {"CFG 45 steps": row}
    return result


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
                nfe = metadata.get("total_nfe") or 2 * metadata["steps"]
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


def points(entry):
    if not entry or entry.get("mean") is None:
        return "–"
    low, high = entry["ci95"]
    return f"{100 * entry['mean']:+.1f} [{100 * low:+.1f}, {100 * high:+.1f}]" if low is not None else \
        f"{100 * entry['mean']:+.1f}"


def condition_table(lines, table, labels, scope):
    lines.append("| Condition | Images | Elements present | All present | Style (1–5) | Artifacts |")
    lines.append("|---|---|---|---|---|---|")
    for variant in VARIANTS:
        for label in labels:
            entry = table.get(f"{variant} / {label}", {}).get(scope)
            if entry:
                lines.append(f"| {variant} · {label} | {entry['images']} | {pct(entry['element_rate'])} | "
                             f"{pct(entry['all_present'])} | {num(entry['style'])} | {pct(entry['artifacts'])} |")
    lines.append("")


def group_table(lines, table, labels):
    lines.append("| Condition | " + " | ".join(GROUPS) + " |")
    lines.append("|---|" + "---|" * len(GROUPS))
    for variant in VARIANTS:
        for label in labels:
            entry = table.get(f"{variant} / {label}")
            if entry:
                lines.append(f"| {variant} · {label} | " + " | ".join(pct(entry["groups"][g]) for g in GROUPS) + " |")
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
            lines += [f"**{family}**", "", "| Condition | Difference | p (Holm) | Sign test +/−/= (p) | Image pairs "
                      "better/equal/worse | Style difference | " + " | ".join(GROUPS) + " |",
                      "|---|---|---|---|---|---|" + "---|" * len(GROUPS)]
            for label, row in rows.items():
                test = row["sign_test"]
                adjusted = row.get("permutation_p_holm")
                p_text = f"{adjusted:.3f}" if adjusted is not None else f"{row['permutation_p']:.3f} (unadjusted)"
                pairs = row["image_pairs"]
                groups = " | ".join(points(row["groups"][g]) for g in GROUPS) if "groups" in row else \
                    " | ".join("–" for _ in GROUPS)
                style = num(row["style"]) if "style" in row else "–"
                lines.append(f"| {label} | {points(row['difference'])} | {p_text} | "
                             f"{test['positive']}/{test['negative']}/{test['ties']} ({test['p']:.3f}) | "
                             f"{pairs['better']}/{pairs['equal']}/{pairs['worse']} | {style} | {groups} |")
            lines.append("")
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

COLORS = {"base": "#257de0", "LoRA": "#f47230"}  # validated categorical slots 1-2 (dataviz palette)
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
    if variant == "base":
        draw.ellipse([x - r, y - r, x + r, y + r], fill=COLORS[variant], outline="white", width=SCALE)
    else:
        draw.rectangle([x - r, y - r, x + r, y + r], fill=COLORS[variant], outline="white", width=SCALE)


def legend(draw, x, y):
    for variant in VARIANTS:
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


def dot_panel(draw, box, rows, series, x_range, title, x_label, x_format, zero=False, labels=True, ticks=5):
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
        for variant in VARIANTS:
            v = series.get(variant, {}).get(row)
            if not v or v["mean"] is None:
                continue
            offset = (-5 if variant == "base" else 5) * SCALE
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
    return written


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
        "guidance": summaries(guidance, GUIDANCE),
        "comparisons": comparisons(guidance),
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
