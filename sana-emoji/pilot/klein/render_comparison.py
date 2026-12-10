"""Create a labeled review contact sheet across the local generators."""
import argparse
from pathlib import Path
import sys

from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
SANA = HERE.parents[1]
sys.path.insert(0, str(SANA / "full_training/benchmark"))
from compare_larger_sana import FULL_OUT, reference
from run_comparison import read_inputs

RUN = HERE.parent / "runs/klein_base_4b_comparison"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 123])
    parser.add_argument("--adapted", action="store_true")
    args = parser.parse_args()
    prompts = [p for p in read_inputs()[1]["prompts"] if p["category"] == "relationships"]
    for seed in args.seeds:
        labels = ["Sana 0.6B LoRA", "Sana 1.6B LoRA", "Klein Base 4B"]
        if args.adapted:
            labels.append("Klein OpenMoji LoRA")
        size, row = 220, 251
        canvas = Image.new("RGB", (size * len(labels), 25 + row * len(prompts)), "white")
        draw = ImageDraw.Draw(canvas)
        for col, label in enumerate(labels):
            draw.text((col * size + 6, 5), f"{label} · seed {seed}", fill="black")
        for i, prompt in enumerate(prompts):
            y = 25 + i * row
            relative = Path(prompt["id"]) / f"seed_{seed}.png"
            paths = [reference(prompt, seed, adapted=True), FULL_OUT / relative, RUN / "pretrained" / relative]
            if args.adapted:
                paths.append(RUN / "adapted" / relative)
            for col, path in enumerate(paths):
                with Image.open(path) as image:
                    canvas.paste(image.convert("RGB").resize((size, size), Image.Resampling.LANCZOS),
                                 (col * size, y))
            draw.text((5, y + size + 4), f"{prompt['id']} | {prompt['content']}", fill="black")
        suffix = "all_conditions" if args.adapted else "pretrained_klein"
        canvas.save(RUN / f"seed_{seed}_{suffix}.png")


if __name__ == "__main__":
    main()
