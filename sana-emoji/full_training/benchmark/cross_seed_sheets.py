"""Show each frozen prompt across matched seeds in one row."""
import textwrap

from PIL import Image, ImageDraw

from run_comparison import BASELINE, CATEGORIES, OUT as SEED42, read_inputs
from run_three_seed import OUT


def main():
    config, benchmark = read_inputs()
    seeds = config["seeds"]
    size, margin, row = 192, 24, 222
    for category in CATEGORIES:
        prompts = [prompt for prompt in benchmark["prompts"] if prompt["category"] == category]
        canvas = Image.new("RGB", (len(seeds) * 2 * size, margin + len(prompts) * row), "white")
        draw = ImageDraw.Draw(canvas)
        for i, seed in enumerate(seeds):
            x = 2 * size * i
            draw.text((x + 5, 5), f"{seed} / pretrained", fill="black")
            draw.text((x + size + 5, 5), f"{seed} / LoRA 0.35", fill="black")
        for index, prompt in enumerate(prompts):
            y = margin + index * row
            for i, seed in enumerate(seeds):
                relative = f"{prompt['id']}/seed_{seed}.png"
                paths = (BASELINE / relative, SEED42 / "adapted" / relative) if seed == 42 else (
                    OUT / "pretrained" / relative, OUT / "adapted" / relative,
                )
                for j, path in enumerate(paths):
                    with Image.open(path) as image:
                        canvas.paste(image.resize((size, size), Image.Resampling.LANCZOS),
                                     ((2 * i + j) * size, y))
            label = f"{prompt['id']} | {prompt['content']}"
            draw.multiline_text((5, y + size), "\n".join(textwrap.wrap(label, 124)), fill="black")
        canvas.save(OUT / f"{category}_across_seeds.png")


if __name__ == "__main__":
    main()
