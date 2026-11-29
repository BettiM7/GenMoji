"""Write descriptive captions for a prepared OpenMoji dataset with a vision-language model.

Run once on a CUDA GPU (written for one NVIDIA L4, 24 GB) against the curated
512px dataset, then pass the output to `genmoji prepare --captions ...` for
both SD1.5 (512px) and SDXL (1024px). The model writes a literal visual
description (objects, shapes, colors, face and expression, pose; no mood or
symbolism), guided by few-shot examples. Answers that are vague, colorless or
off-format get one corrective retry. The stored caption blends the Unicode name
with that description. Style words come from the caption templates in
`genmoji.data`, not from the model.

The output is JSON Lines, one object per image:

    {"hexcode": "1F44D", "caption": "thumbs up, a yellow hand closed in a fist with the thumb pointing up",
     "description": "...", "problem": null, "prompt_version": 2, "model": "...", ...}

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
# Bump when the prompt or caption format changes: a resumed run refuses to mix versions.
PROMPT_VERSION = 2
PROMPT = """You write training captions for an image generator. The image is an emoji named "{annotation}".{hints}

Describe only what is literally drawn: the objects, their shapes and colors, any face and its \
expression, body pose, and where things are relative to each other.
Rules:
- One noun phrase of 10 to 30 words, starting with "a" or "an".
- Name at least one color.
- No feelings, mood, meaning or symbolism (never: representing, symbolizing, abstract, concept, \
uplifting, majestic, beautiful, cute, vibrant, stylized).
- Do not mention the art style, line art, the white background, or the words emoji, icon, image or illustration.

Examples:
grinning face -> a round yellow face with wide open eyes and a big open-mouthed smile showing a row of white teeth
thumbs up -> a yellow hand closed in a fist with the thumb pointing straight up
sunrise over mountains -> an orange half sun rising between two gray mountain peaks under a light blue sky with short yellow rays
copyright -> a black capital letter C inside a thin black circle

Answer with the phrase only."""
RETRY = """Your previous answer was: "{answer}". It is too vague or breaks the rules. \
Describe the literal shapes and colors you see, as one noun phrase of 10 to 30 words starting with "a" or "an"."""
COLORS = ("white", "black", "gray", "grey", "red", "orange", "yellow", "green", "blue", "purple", "violet",
          "pink", "brown", "beige", "gold", "silver", "teal", "turquoise", "cyan", "magenta", "tan", "cream")
VAGUE = ("represent", "symboliz", "symbolis", "abstract", "concept", "uplifting", "majestic", "beautiful",
         "cute", "vibrant", "stylized", "stylised", "emoji", "icon", "illustration", "image of", "depict")


def hints(row):
    words = []
    for field in ("tags", "openmoji_tags"):
        value = row.get(field) or ""
        words += [word.strip() for word in value.split(",") if word.strip()]
    words = list(dict.fromkeys(words))[:12]
    return f" Related keywords: {', '.join(words)}." if words else ""


def clean(text):
    """Return (description, problem). problem is None when the phrase passes the checks."""
    text = " ".join(text.strip().strip('"').split()).rstrip(".")
    if "->" in text:
        text = text.split("->", 1)[1].strip()
    lower = text.lower()
    if not lower.startswith(("a ", "an ")):
        return text, "does not start with a/an"
    if not 8 <= len(text.split()) <= 40:
        return text, "length"
    if not any(color in lower for color in COLORS):
        return text, "no color"
    vague = [word for word in VAGUE if word in lower]
    if vague:
        return text, f"vague: {', '.join(vague)}"
    return text, None


def combine(annotation, description):
    """Blend the Unicode name with the visual description, e.g.
    'thumbs up, a yellow hand closed in a fist with the thumb pointing straight up'."""
    return f"{annotation.strip()}, {description[:1].lower()}{description[1:]}"


def generate(model, processor, images, prompts, max_new_tokens, torch):
    texts = []
    for turns in prompts:
        messages, first = [], True
        for role, text in turns:
            content = [{"type": "image"}, {"type": "text", "text": text}] if first else [{"type": "text", "text": text}]
            messages.append({"role": role, "content": content})
            first = False
        texts.append(processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True))
    inputs = processor(text=texts, images=images, padding=True, return_tensors="pt").to(model.device)
    with torch.inference_mode():
        generated = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                                   temperature=None, top_p=None, top_k=None, repetition_penalty=1.05)
    return processor.batch_decode(generated[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)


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
    parser.add_argument("--cudnn", action="store_true",
                        help="Keep cuDNN enabled. Off by default: only the vision patch embedding (one "
                             "small conv3d) uses it, and a system cuDNN on LD_LIBRARY_PATH that does not "
                             "match PyTorch's fails with CUDNN_STATUS_SUBLIBRARY_LOADING_FAILED.")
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
                row = json.loads(line)
                if row.get("prompt_version") != PROMPT_VERSION:
                    raise SystemExit(f"{args.output} holds captions from an older prompt "
                                     f"(version {row.get('prompt_version')}, current {PROMPT_VERSION}). "
                                     "Delete or rename it, then rerun.")
                done.add(row["hexcode"])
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
    # Captioning speed is dominated by the language model, which does not use cuDNN,
    # so disabling it costs almost nothing and avoids cuDNN version clashes.
    torch.backends.cudnn.enabled = args.cudnn
    revision = HfApi().model_info(args.model, revision=args.revision).sha
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model, revision=revision, torch_dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa")
    processor = AutoProcessor.from_pretrained(args.model, revision=revision, max_pixels=args.max_pixels,
                                              use_fast=True)
    processor.tokenizer.padding_side = "left"
    model.eval()

    started, written, fallbacks, retried = time.monotonic(), 0, 0, 0
    with args.output.open("a", encoding="utf-8") as handle:
        for start in range(0, len(todo), args.batch_size):
            batch = todo[start:start + args.batch_size]
            images = []
            for row in batch:
                with Image.open(args.dataset / "imagefolder" / row["file_name"]) as image:
                    images.append(image.convert("RGB"))
            prompts = [[("user", PROMPT.format(annotation=row["annotation"], hints=hints(row)))] for row in batch]
            answers = generate(model, processor, images, prompts, args.max_new_tokens, torch)
            results = [clean(answer) for answer in answers]
            # One corrective turn for answers that are vague, colorless or off-format.
            again = [i for i, (_, problem) in enumerate(results) if problem]
            if again:
                retried += len(again)
                follow_ups = [prompts[i] + [("assistant", answers[i].strip()),
                                            ("user", RETRY.format(answer=answers[i].strip()))] for i in again]
                second = generate(model, processor, [images[i] for i in again], follow_ups,
                                  args.max_new_tokens, torch)
                for i, answer in zip(again, second):
                    answers[i] = f"{answers[i].strip()} || retry: {answer.strip()}"
                    description, problem = clean(answer)
                    # Keep the retry if it passes, or if it is at least better formatted.
                    if problem is None or results[i][1] == "does not start with a/an":
                        results[i] = (description, problem)
            for row, answer, (description, problem) in zip(batch, answers, results):
                fallback = problem is not None and (problem == "length" or problem.startswith("does not"))
                if fallback:
                    # Keep the dataset complete; the Unicode name alone is still a valid caption.
                    description, fallbacks = None, fallbacks + 1
                caption = combine(row["annotation"], description) if description else row["annotation"]
                record = {"hexcode": row["hexcode"], "caption": caption, "description": description,
                          "annotation": row["annotation"], "problem": problem, "fallback": fallback,
                          "raw": answer.strip(), "prompt_version": PROMPT_VERSION,
                          "model": args.model, "model_revision": revision,
                          "created_at": datetime.now(timezone.utc).isoformat()}
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()
            written += len(batch)
            rate = written / (time.monotonic() - started)
            print(f"{len(done) + written}/{len(records)} captioned, {rate:.2f} img/s, "
                  f"~{(len(todo) - written) / rate / 60:.0f} min left, {retried} retried, {fallbacks} fallbacks; "
                  f"e.g. {batch[0]['hexcode']}: {combine(batch[0]['annotation'], results[0][0])}", flush=True)
    print(f"Done: {written} new captions in {args.output}; {retried} needed a retry, "
          f"{fallbacks} fell back to the Unicode name. Check rows with a non-null \"problem\".")


if __name__ == "__main__":
    main()
