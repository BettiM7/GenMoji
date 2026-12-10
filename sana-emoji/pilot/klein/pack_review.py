"""Package blinded local emoji images and a scoring worksheet for a reviewer."""
import argparse
import io
import json
from pathlib import Path
import random
import sys
from zipfile import ZipFile

from PIL import Image

HERE = Path(__file__).resolve().parent
SANA = HERE.parents[1]
sys.path.insert(0, str(SANA / "full_training/benchmark"))
from compare_larger_sana import FULL_OUT, reference
from run_comparison import read_inputs, sha256, write_json

RUN = HERE.parent / "runs/klein_base_4b_comparison"
DEST = RUN / "review_packages"


def load_verified(path, prompt, seed):
    metadata = json.loads(path.with_suffix(".json").read_text())
    if (metadata["prompt"], metadata["seed"], metadata["image_sha256"]) != (prompt["prompt"], seed, sha256(path)):
        raise ValueError(f"Invalid image metadata: {path}")
    with Image.open(path) as image:
        if image.size != (512, 512):
            raise ValueError(f"Incorrect image size: {path}")
        # Copy pixels into a clean image so EXIF and model metadata cannot unblind the review.
        clean = Image.new("RGB", image.size)
        clean.paste(image.convert("RGB"))
    buffer = io.BytesIO()
    clean.save(buffer, format="PNG")
    return buffer.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("sana-full", "relationships"), required=True)
    parser.add_argument("--klein", choices=("pretrained", "adapted"))
    parser.add_argument("--seeds", type=int, nargs="+", choices=(42, 123, 456))
    args = parser.parse_args()
    if args.mode == "sana-full" and args.klein:
        parser.error("Klein is available only on the relationship set")

    config, benchmark = read_inputs()
    prompts = benchmark["prompts"]
    seeds = config["seeds"]
    if args.mode == "relationships":
        prompts = [p for p in prompts if p["category"] == "relationships"]
        seeds = [42, 123]
    if args.seeds:
        if any(seed not in seeds for seed in args.seeds) or len(set(args.seeds)) != len(args.seeds):
            parser.error("Seeds must be unique and available for the selected set")
        seeds = args.seeds
    items = []
    for prompt in prompts:
        for seed in seeds:
            relative = Path(prompt["id"]) / f"seed_{seed}.png"
            items.extend([
                (prompt, seed, "sana_0.6b_lora_0.35", reference(prompt, seed, adapted=True)),
                (prompt, seed, "sana_1.6b_lora_1.00", FULL_OUT / relative),
            ])
            if args.klein:
                items.append((prompt, seed, f"klein_{args.klein}", RUN / args.klein / relative))

    random.Random(41156).shuffle(items)
    name = args.mode + (f"-with-klein-{args.klein}" if args.klein else "")
    if args.seeds:
        name += "-" + "-".join(map(str, seeds))
    DEST.mkdir(parents=True, exist_ok=True)
    rows, key = [], {}
    zip_path = DEST / f"{name}-blind.zip"
    temporary = zip_path.with_suffix(".tmp")
    with ZipFile(temporary, "w") as archive:
        for index, (prompt, seed, condition, path) in enumerate(items, 1):
            identifier = f"R{index:03}"
            image_name = f"images/{identifier}.png"
            archive.writestr(image_name, load_verified(path, prompt, seed))
            rows.append({
                "image": image_name, "prompt": prompt["prompt"], "category": prompt["category"],
                "emoji_style_1_to_5": None, "expected_elements": [
                    {**element, "score": None} for element in prompt["expected_elements"]
                ],
                "artifacts": None, "notes": "",
            })
            key[identifier] = {
                "condition": condition, "seed": seed, "prompt_id": prompt["id"],
                "source_image_sha256": sha256(path),
            }
        data = {"reviewer": "", "images": rows}
        archive.writestr("worksheet.json", json.dumps(data, ensure_ascii=False, indent=2))
        html = (HERE / "review.html").read_text()
        archive.writestr("review.html", html.replace("__WORKSHEET__", json.dumps(data, ensure_ascii=True).replace("<", "\\u003c")))
        archive.writestr("README.txt", """Extract the ZIP and open review.html. It works offline.
Score each requested detail as present, absent, or unclear. For actions,
require visual evidence of the action itself. A cup nearby is insufficient
to score drinking. Rate emoji style separately using the 64px preview.
Export the review JSON and return it to the experiment owner.
The model and seed key is held separately for scoring after review.
""")
    temporary.replace(zip_path)
    write_json(DEST / f"{name}-private-key.json", key)
    print(f"Verified and packaged {len(rows)} blinded images: {zip_path}")


if __name__ == "__main__":
    main()
