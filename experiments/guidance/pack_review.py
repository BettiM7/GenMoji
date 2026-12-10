"""Package guidance results as blinded review sets in Person 2's review format.

Each package is a ZIP with shuffled images named R0001.png, R0002.png, ...,
an offline review page and a worksheet. The private key that maps each image
to its condition is written next to the ZIP and is not part of it. The
worksheet and key formats match Person 2's flow_matching tools
(sana-emoji/pilot/klein/pack_review.py), so their score_review.py can read
the results; analyze_scores.py adds the guidance analysis.

Packages:
  cfg-sweep      standard CFG at scales 3, 5, 7.5 and 10, base and LoRA, 30 prompts
  guidance-core  at s = 7.5: CFG with 30 steps and the convex weightings
                 w = 0.3, 0.5 and 0.7, base and LoRA, 20 compositional prompts
  guidance       at s = 7.5: CFG with 30 and 45 steps and all four weightings
                 (w = 0.3, 0.5, 0.7 and sum), base and LoRA, 20 compositional
                 prompts; superseded by guidance-core, kept for reproducibility
  flux, sana     the conditions of guidance-core on FLUX.2 Klein Base 4B and on
                 Sana 0.6B (generate_flux.py, generate_sana.py), 20 compositional
                 prompts. The packages are named guidance-model-b and
                 guidance-model-c, so that the reviewer is not told the model

--part K/N keeps the K-th of N groups of whole prompts, in benchmark order, so
that a package can be shared between raters while every prompt, with all its
conditions and seeds, stays with one rater.

Every image is checked against its sidecar (prompt, seed, settings) and must
not be a black image left by the safety checker. Pixels are copied into a new
image so that file metadata cannot reveal the condition.
"""

import argparse
import hashlib
import io
import json
import random
from collections import defaultdict
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
BENCHMARK = ROOT / "benchmarks" / "text-to-emoji-v1" / "prompts.json"
MODEL_FOLDER = "stable-diffusion-v1-5--stable-diffusion-v1-5"
VARIANTS = (("base", "base"), ("step-3000", "LoRA"))
SEEDS = (42, 123, 456)
SWEEP_SCALES = ("3", "5", "7.5", "10")
GUIDANCE_SCALE = "7.5"
WEIGHTINGS = {"w0.3": ("convex", (0.3, 0.7)), "w0.5": ("convex", (0.5, 0.5)),
              "w0.7": ("convex", (0.7, 0.3)), "sum": ("sum", (1.0, 1.0))}
# Guidance packages: the CFG baselines (steps) and the weightings they contain, in this order.
GUIDANCE_SETS = {"guidance-core": ((30,), ("w0.3", "w0.5", "w0.7")),
                 "guidance": ((30, 45), ("w0.3", "w0.5", "w0.7", "sum"))}
# Other models, one package each: variant in the key, neutral package name, guidance scale, steps.
MODELS = {"flux": ("FLUX", "guidance-model-b", 4.0, 28), "sana": ("Sana", "guidance-model-c", 4.5, 20)}
README = """Extract the ZIP and open review.html in a browser. It works offline.

For each image:
- Rate emoji style from 1 to 5 using the 64 px preview.
- Score each requested detail as present, absent or incorrect, or unclear.
  For actions and relations, require visual evidence of the action itself:
  a cup next to a penguin does not show drinking.
- Mark visible artifacts (duplicated parts, malformed faces, unreadable scene).

Scoring rules:
- Judge each detail on its own. A detail is present when you would see it
  without reading the prompt; image quality goes into style and artifacts.
- Use U only when you really cannot decide. No visual evidence means absent.
- Colors: the named thing must have the color. When the color lands elsewhere
  (a yellow robot with a gray hat), "yellow hat" is absent.
- Items: the item must be there with the stated color, and a worn item must
  be on the character.
- Second character or object: it must be its own thing, not fused into the
  main one. When it is missing, its emotion is absent too.
- Emotions count only on the right character: swapped emotions fail both.
- Actions and relations need visual evidence of the action with the named
  participants; being next to each other is not enough. Colors inside an
  action (red flower, blue planet) are not required.
- Role (astronaut): a helmet or a space suit. Count (three stars): exactly three.
- Artifacts: visible when you would notice the defect without looking for it:
  duplicated or extra parts, malformed faces or bodies, an unreadable scene,
  noisy or scattered textures, gibberish text, a fake transparency
  checkerboard. A colored background, a missing detail or a simple but
  coherent drawing is not an artifact.

Keyboard, where 1 always means the criterion is met and 2 that it is not:
- style: 1 = clear, clean emoji ... 5 = not emoji-like;
- each detail: 1 = present, 2 = absent or incorrect, U = unclear;
- artifacts: 1 = none, 2 = visible; this opens the next image.
Arrow keys move between fields and images; Backspace clears a field. The
exported file stores style on the protocol scale (5 = clean emoji).

Progress is saved in this browser automatically. Export the review regularly
as a backup, and return the exported JSON when you finish. The key that maps
images to conditions is held separately.
"""


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def plan(package, root):
    """Yield (condition, fields, folder, expected settings) for every condition of a package."""
    if package in MODELS:
        variant, _, scale, steps = MODELS[package]
        fields = {"variant": variant, "method": "cfg", "scale": scale, "steps": steps}
        expected = {"guidance_scale": scale, "steps": steps, "adapted": False}
        yield f"{variant} / CFG {steps} steps", fields, root / package / "cfg", expected
        for name in GUIDANCE_SETS["guidance-core"][1]:
            weighting, weights = WEIGHTINGS[name]
            yield (f"{variant} / multi {name}",
                   {**fields, "method": "multi", "weighting": weighting, "weights": list(weights)},
                   root / package / name, {**expected, "weights": list(weights)})
        return
    for folder, variant in VARIANTS:
        adapted = folder != "base"
        if package == "cfg-sweep":
            for scale in SWEEP_SCALES:
                yield (f"{variant} / CFG s={scale}",
                       {"variant": variant, "method": "cfg", "scale": float(scale), "steps": 30},
                       root / f"cfg-{scale}" / MODEL_FOLDER / folder,
                       {"guidance_scale": float(scale), "steps": 30, "adapted": adapted})
        else:
            scale = float(GUIDANCE_SCALE)
            cfg_steps, weightings = GUIDANCE_SETS[package]
            for steps in cfg_steps:
                directory = f"cfg-{GUIDANCE_SCALE}" + ("" if steps == 30 else f"-steps{steps}")
                yield (f"{variant} / CFG {steps} steps",
                       {"variant": variant, "method": "cfg", "scale": scale, "steps": steps},
                       root / directory / MODEL_FOLDER / folder,
                       {"guidance_scale": scale, "steps": steps, "adapted": adapted})
            for name in weightings:
                weighting, weights = WEIGHTINGS[name]
                yield (f"{variant} / multi {name}",
                       {"variant": variant, "method": "multi", "scale": scale, "steps": 30,
                        "weighting": weighting, "weights": list(weights)},
                       root / "multi" / MODEL_FOLDER / f"{folder}_s{GUIDANCE_SCALE}_{name}",
                       {"guidance_scale": scale, "steps": 30, "adapted": adapted, "weights": list(weights)})


def load_clean(png, prompt, seed, expected):
    """Check an image against its sidecar and return clean PNG bytes and the source hash."""
    sidecar = png.with_suffix(".json")
    if not png.is_file() or not sidecar.is_file():
        raise FileNotFoundError(f"Missing image or sidecar: {png}")
    metadata = json.loads(sidecar.read_text())
    mismatches = []
    if metadata.get("full_prompt") != prompt["prompt"]:
        mismatches.append("full_prompt")
    if metadata.get("seed") != seed:
        mismatches.append("seed")
    if metadata.get("guidance_scale") != expected["guidance_scale"]:
        mismatches.append("guidance_scale")
    if metadata.get("steps") != expected["steps"]:
        mismatches.append("steps")
    if bool(metadata.get("adapter_sha256")) != expected["adapted"]:
        mismatches.append("adapter")
    if "weights" in expected and [c["weight"] for c in metadata.get("conditions", [])] != expected["weights"]:
        mismatches.append("weights")
    if mismatches:
        raise ValueError(f"{png}: sidecar does not match the package plan ({', '.join(mismatches)})")
    if (any(metadata.get("nsfw_content_detected") or []) and metadata.get("mode") in ("baseline", "adapted")
            and "regeneration" not in metadata):
        raise ValueError(f"{png} was replaced by the safety checker; run regenerate_filtered.py first")
    raw = png.read_bytes()
    with Image.open(io.BytesIO(raw)) as image:
        if image.size != (512, 512):
            raise ValueError(f"{png}: expected 512x512, found {image.size}")
        clean = Image.new("RGB", image.size)
        clean.paste(image.convert("RGB"))
    if not np.asarray(clean).any():
        raise ValueError(f"{png} is a black image")
    buffer = io.BytesIO()
    clean.save(buffer, format="PNG")
    return buffer.getvalue(), sha256_bytes(raw)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("package", choices=("cfg-sweep", *GUIDANCE_SETS, *MODELS))
    parser.add_argument("--category", choices=("simple", "attributes", "relationships"),
                        help="Only one prompt category, for shorter review sessions")
    parser.add_argument("--part", metavar="K/N", help="Keep the K-th of N groups of whole prompts, to share a package")
    parser.add_argument("--sample", type=int, help="Same number of images per condition, e.g. for a second rater")
    parser.add_argument("--shuffle-seed", type=int, default=41156, help="Seed of the presentation order")
    parser.add_argument("--results", type=Path, default=ROOT / "outputs" / "guidance", help="Result root")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "guidance" / "review")
    args = parser.parse_args()

    benchmark = json.loads(BENCHMARK.read_text())
    prompts = [p for p in benchmark["prompts"]
               if (args.package == "cfg-sweep" or p["category"] != "simple")
               and (args.category is None or p["category"] == args.category)]
    if not prompts:
        parser.error("No prompts selected: guidance packages have no simple prompts")
    part = ""
    if args.part:
        try:
            k, n = map(int, args.part.split("/"))
        except ValueError:
            parser.error("--part must look like 1/2")
        if not 1 <= k <= n <= len(prompts):
            parser.error(f"--part {args.part} does not fit {len(prompts)} prompts")
        size, extra = divmod(len(prompts), n)
        start = (k - 1) * size + min(k - 1, extra)
        prompts = prompts[start:start + size + (k <= extra)]
        part = f"-part{k}of{n}"
    items = [(prompt, seed, condition, fields, folder / prompt["id"] / f"seed_{seed}.png", expected)
             for condition, fields, folder, expected in plan(args.package, args.results)
             for prompt in prompts for seed in SEEDS]
    rng = random.Random(args.shuffle_seed)
    if args.sample:
        by_condition = defaultdict(list)
        for item in items:
            by_condition[item[2]].append(item)
        per_condition = args.sample // len(by_condition)
        if per_condition < 1:
            parser.error(f"--sample must be at least {len(by_condition)}, one image per condition")
        items = [item for group in by_condition.values() for item in rng.sample(group, per_condition)]
    rng.shuffle(items)

    name = ((MODELS[args.package][1] if args.package in MODELS else args.package)
            + (f"-{args.category}" if args.category else "") + part
            + (f"-sample{len(items)}" if args.sample else ""))
    args.output.mkdir(parents=True, exist_ok=True)
    zip_path = args.output / f"{name}-blind.zip"
    key_path = args.output / f"{name}-private-key.json"
    temporary = zip_path.with_suffix(".tmp")
    rows, key = [], {}
    with ZipFile(temporary, "w", compression=ZIP_DEFLATED) as archive:
        for index, (prompt, seed, condition, fields, png, expected) in enumerate(items, 1):
            identifier = f"R{index:04d}"
            image_name = f"images/{identifier}.png"
            data, source_sha256 = load_clean(png, prompt, seed, expected)
            archive.writestr(image_name, data)
            rows.append({
                "image": image_name, "prompt": prompt["prompt"], "category": prompt["category"],
                "emoji_style_1_to_5": None,
                "expected_elements": [{**element, "score": None} for element in prompt["expected_elements"]],
                "artifacts": None, "notes": "",
            })
            key[identifier] = {"condition": condition, **fields, "seed": seed, "prompt_id": prompt["id"],
                               "source": str(png.relative_to(ROOT)), "source_image_sha256": source_sha256}
        worksheet = {"package": name, "reviewer": "", "images": rows}
        archive.writestr("worksheet.json", json.dumps(worksheet, ensure_ascii=False, indent=2))
        page = (HERE / "review.html").read_text()
        archive.writestr("review.html", page.replace(
            "__WORKSHEET__", json.dumps(worksheet, ensure_ascii=True).replace("<", "\\u003c")))
        archive.writestr("README.txt", README)
    temporary.replace(zip_path)
    key_path.write_text(json.dumps(key, indent=2) + "\n")
    counts = defaultdict(int)
    for entry in key.values():
        counts[entry["condition"]] += 1
    print(f"Packaged {len(rows)} images in {len(counts)} conditions: {zip_path}")
    print(f"Private key (do not share with the reviewer): {key_path}")


if __name__ == "__main__":
    main()
