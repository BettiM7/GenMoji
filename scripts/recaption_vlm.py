"""Write descriptive captions for a prepared OpenMoji dataset with a vision-language model.

Run once on a CUDA GPU (written for one NVIDIA L4, 24 GB) against the curated
512px dataset, then pass the output to `genmoji prepare --captions ...` for
both SD1.5 (512px) and SDXL (1024px). Each caption is a short noun phrase that
describes what is drawn (subject, colors, expression, pose, objects). The OpenMoji name and
tags are given to the model as hints, and the style words come from the caption templates in
`genmoji.data`, not from the model.

The output is JSON Lines, one object per image:

    {"hexcode": "1F600", "caption": "a round yellow face with ...", "model": "...", ...}

The run is resumable: existing hexcodes in the output file are skipped, so an
interrupted session can simply be restarted with the same command.

Default model: Qwen/Qwen2.5-VL-7B-Instruct in bfloat16 (~17 GB of weights,
fits an L4). Use --model Qwen/Qwen2.5-VL-3B-Instruct for a faster, smaller run.
"""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time

DEFAULT_MODEL = "Qwen/Qwen2.5-VL-7B-Instruct"
DEFAULT_OUTPUT = Path("data/captions/openmoji-vlm-captions.jsonl")
PROMPT = """This image is an emoji illustration. Its name is "{annotation}".{hints}
Describe what is drawn as ONE noun phrase of 12 to 35 words that starts with "a" or "an".
Mention the main subject, its main colors, its facial expression if it has a face, its pose or action, \
and any objects it holds or that appear with it.
Do not mention the drawing style, outlines, the background, the word "emoji", or the image itself. \
Do not describe things that are not visible. Answer with the phrase only."""
BANNED = ("emoji", "illustration", "outline", "background", "cartoon", "icon", "image")


def hints(row):
    words = []
    for field in ("tags", "openmoji_tags"):
        value = row.get(field) or ""
        words += [word.strip() for word in value.split(",") if word.strip()]
    words = list(dict.fromkeys(words))[:12]
    return f" Related keywords: {', '.join(words)}." if words else ""


def clean(text):
    text = " ".join(text.strip().strip('"').split()).rstrip(".")
    if text.lower().startswith(("here is", "the image", "this image", "this emoji")):
        return None
    if len(text.split()) < 4:
        return None
    return text


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset", type=Path, help="Prepared dataset root (contains imagefolder/ and provenance/)")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--revision", default="main", help="Hub revision; resolved to a commit and recorded")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=80)
    parser.add_argument("--max-pixels", type=int, default=448 * 448,
                        help="Image size cap passed to the processor; 448x448 is plenty for flat emoji art")
    parser.add_argument("--limit", type=int, help="Caption only the first N images (quick look)")
    args = parser.parse_args()

    records = json.loads((args.dataset / "provenance/records.json").read_text(encoding="utf-8"))
    manifest = json.loads((args.dataset / "provenance/manifest.json").read_text(encoding="utf-8"))
    if not manifest.get("curated"):
        print("Warning: this dataset is not curated; captions will cover the full release.", file=sys.stderr)
    records = sorted(records, key=lambda row: row["hexcode"])[: args.limit]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if args.output.exists():
        for line in args.output.read_text(encoding="utf-8").splitlines():
            if line.strip():
                done.add(json.loads(line)["hexcode"])
    todo = [row for row in records if row["hexcode"] not in done]
    print(f"{len(records)} images, {len(done)} already captioned, {len(todo)} to go -> {args.output}")
    if not todo:
        return

    import torch
    from huggingface_hub import HfApi
    from PIL import Image
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    if not torch.cuda.is_available():
        raise SystemExit("A CUDA GPU is required.")
    revision = HfApi().model_info(args.model, revision=args.revision).sha
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model, revision=revision, torch_dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa")
    processor = AutoProcessor.from_pretrained(args.model, revision=revision, max_pixels=args.max_pixels)
    processor.tokenizer.padding_side = "left"
    model.eval()

    started, written, fallbacks = time.monotonic(), 0, 0
    with args.output.open("a", encoding="utf-8") as handle:
        for start in range(0, len(todo), args.batch_size):
            batch = todo[start:start + args.batch_size]
            images, texts = [], []
            for row in batch:
                with Image.open(args.dataset / "imagefolder" / row["file_name"]) as image:
                    images.append(image.convert("RGB"))
                prompt = PROMPT.format(annotation=row["annotation"], hints=hints(row))
                messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
                texts.append(processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True))
            inputs = processor(text=texts, images=images, padding=True, return_tensors="pt").to(model.device)
            with torch.inference_mode():
                generated = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False,
                                           repetition_penalty=1.05)
            answers = processor.batch_decode(generated[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
            for row, answer in zip(batch, answers):
                caption = clean(answer)
                fallback = caption is None
                if fallback:
                    # Keep the dataset complete; the Unicode name is still a valid caption.
                    caption, fallbacks = f"a {row['annotation']}", fallbacks + 1
                record = {"hexcode": row["hexcode"], "caption": caption, "annotation": row["annotation"],
                          "raw": answer.strip(), "fallback": fallback,
                          "banned_words": [w for w in BANNED if w in caption.lower()],
                          "model": args.model, "model_revision": revision,
                          "created_at": datetime.now(timezone.utc).isoformat()}
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()
            written += len(batch)
            rate = written / (time.monotonic() - started)
            print(f"{len(done) + written}/{len(records)} captioned, {rate:.2f} img/s, "
                  f"~{(len(todo) - written) / rate / 60:.0f} min left; e.g. {batch[0]['hexcode']}: {answers[0].strip()}",
                  flush=True)
    print(f"Done: {written} new captions ({fallbacks} fell back to the Unicode name) in {args.output}")


if __name__ == "__main__":
    main()
