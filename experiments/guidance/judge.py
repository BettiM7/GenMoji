"""Automatic judge: a vision-language model answers one yes/no question per expected element.

The questions are in judge_questions.json and were written before the judge saw
any image. For each image and question the model receives the image and
"<question> Answer yes or no.", and the judge keeps the probability of "yes"
over "yes" + "no" at the first answer token. An element counts as present when
that probability is above 0.5. Answers are cached by image hash and question,
so an interrupted run resumes where it stopped.

  run       judge the images listed in private keys (--key) or under folders
            laid out as <prompt_id>/seed_<n>.png (--images)
  export    write the judge's answers for one package as a review JSON, so that
            analyze_scores.py treats the judge as a rater ("judge-qwen3-vl-4b")
  validate  compare the judge with a human review of the same package:
            accuracy and Cohen's kappa, overall and by element group. Prints
            no result by condition, so it can run while scoring is blind.
"""

import argparse
import hashlib
import json
import math
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
QUESTIONS = HERE / "judge_questions.json"
BENCHMARK = ROOT / "benchmarks" / "text-to-emoji-v1" / "prompts.json"
CACHE = ROOT / "outputs" / "guidance" / "judge" / "answers.jsonl"
MODEL = "Qwen/Qwen3-VL-4B-Instruct"
REVISION = "ebb281ec70b05090aa6165b016eac8ec08e71b17"
RATER = "judge-qwen3-vl-4b"
THRESHOLD = 0.5


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def questions():
    return json.loads(QUESTIONS.read_text())


def images_from_args(args):
    """Return [(path, prompt_id)] from private keys and image folders."""
    found = []
    for key_path in args.key or []:
        for entry in json.loads(Path(key_path).read_text()).values():
            found.append((ROOT / entry["source"], entry["prompt_id"]))
    for folder in args.images or []:
        found += [(png, png.parent.name) for png in sorted(Path(folder).rglob("seed_*.png"))]
    unique = dict.fromkeys(found)
    return list(unique)


def load_cache():
    answers = {}
    if CACHE.is_file():
        for line in CACHE.read_text().splitlines():
            row = json.loads(line)
            answers[(row["image_sha256"], row["question"])] = row
    return answers


class Judge:
    def __init__(self, device):
        import torch
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

        self.torch = torch
        self.device = device
        self.processor = AutoProcessor.from_pretrained(MODEL, revision=REVISION)
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            MODEL, revision=REVISION, dtype=torch.bfloat16).to(device).eval()
        tokenizer = self.processor.tokenizer
        ids = lambda words: sorted({tokenizer.encode(w, add_special_tokens=False)[0] for w in words})
        self.yes, self.no = ids(("Yes", "yes", " Yes", " yes")), ids(("No", "no", " No", " no"))

    def p_yes(self, image, question):
        torch = self.torch
        messages = [{"role": "user", "content": [{"type": "image", "image": image},
                                                 {"type": "text", "text": question}]}]
        inputs = self.processor.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                                    return_dict=True, return_tensors="pt").to(self.device)
        with torch.inference_mode():
            logits = self.model(**inputs).logits[0, -1].float()
        log_probs = torch.log_softmax(logits, dim=-1)
        yes = torch.logsumexp(log_probs[self.yes], dim=0).item()
        no = torch.logsumexp(log_probs[self.no], dim=0).item()
        return 1 / (1 + math.exp(no - yes)), math.exp(yes) + math.exp(no)


def run(args):
    from PIL import Image

    spec = questions()
    targets = images_from_args(args)
    answers = load_cache()
    todo = []
    for path, prompt_id in targets:
        digest = sha256(path)
        for index, row in enumerate(spec["questions"][prompt_id]):
            text = row["question"] + spec["answer_suffix"]
            if (digest, text) not in answers:
                todo.append((path, prompt_id, digest, index, row, text))
    print(f"{len(targets)} images, {len(todo)} questions to answer", flush=True)
    if not todo:
        return
    judge = Judge(args.device)
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    with CACHE.open("a") as cache:
        current, image = None, None
        for done, (path, prompt_id, digest, index, row, text) in enumerate(todo, 1):
            if path != current:
                with Image.open(path) as opened:
                    image = opened.convert("RGB")
                current = path
            p, mass = judge.p_yes(image, text)
            cache.write(json.dumps({"image_sha256": digest, "image": str(Path(path).relative_to(ROOT)),
                                    "prompt_id": prompt_id, "element_index": index, "type": row["type"],
                                    "question": text, "p_yes": p, "yes_no_mass": mass,
                                    "model": MODEL, "revision": REVISION}) + "\n")
            if done % 50 == 0 or done == len(todo):
                cache.flush()
                rate = (time.perf_counter() - start) / done
                print(f"{done}/{len(todo)} answered, {rate:.2f} s per question", flush=True)


def judged_rows(key, spec, answers):
    """Yield (identifier, entry, scores) for every image of a package, with 1/0 per element."""
    for identifier, entry in sorted(key.items()):
        digest = entry["source_image_sha256"]
        scores = []
        for row in spec["questions"][entry["prompt_id"]]:
            answer = answers.get((digest, row["question"] + spec["answer_suffix"]))
            if answer is None:
                raise SystemExit(f"No judge answer for {identifier} ({entry['source']}): run the judge first")
            scores.append(int(answer["p_yes"] > THRESHOLD))
        yield identifier, entry, scores


def export(args):
    spec, answers = questions(), load_cache()
    key = json.loads(Path(args.key).read_text())
    prompts = {p["id"]: p for p in json.loads(BENCHMARK.read_text())["prompts"]}
    package = args.package or Path(args.key).name.removesuffix("-private-key.json")
    rows = []
    for identifier, entry, scores in judged_rows(key, spec, answers):
        prompt = prompts[entry["prompt_id"]]
        rows.append({"image": f"images/{identifier}.png", "prompt": prompt["prompt"], "category": prompt["category"],
                     "emoji_style_1_to_5": None, "artifacts": None, "notes": "",
                     "expected_elements": [{**element, "score": score}
                                           for element, score in zip(prompt["expected_elements"], scores)]})
    Path(args.output).write_text(json.dumps({"package": package, "reviewer": RATER, "images": rows}, indent=2) + "\n")
    print(f"Wrote {len(rows)} judged images to {args.output}")


def kappa(pairs):
    n = len(pairs)
    if not n:
        return None
    observed = sum(a == b for a, b in pairs) / n
    p_human, p_judge = sum(a for a, _ in pairs) / n, sum(b for _, b in pairs) / n
    expected = p_human * p_judge + (1 - p_human) * (1 - p_judge)
    return None if expected == 1 else (observed - expected) / (1 - expected)


def validate(args):
    import sys
    sys.path.insert(0, str(ROOT / "src"))
    from genmoji.review_stats import element_group

    spec, answers = questions(), load_cache()
    key = json.loads(Path(args.key).read_text())
    human = {Path(row["image"]).stem: row for row in json.loads(Path(args.review).read_text())["images"]}
    groups = defaultdict(list)
    for identifier, entry, scores in judged_rows(key, spec, answers):
        for element, judged in zip(human[identifier]["expected_elements"], scores):
            if element["score"] in (0, 1) and type(element["score"]) is int:
                groups["all"].append((element["score"], judged))
                groups[element_group(element["type"])].append((element["score"], judged))
    print(f"{'group':10s} {'pairs':>6s} {'agree':>6s} {'kappa':>6s} {'human yes':>9s} {'judge yes':>9s} "
          f"{'judge yes | human yes':>22s} {'judge no | human no':>20s}")
    for name in ("all", "object", "emotion", "attribute", "action"):
        pairs = groups.get(name)
        if not pairs:
            continue
        n = len(pairs)
        k = kappa(pairs)
        positives = [j for h, j in pairs if h == 1]
        negatives = [j for h, j in pairs if h == 0]
        print(f"{name:10s} {n:6d} {sum(h == j for h, j in pairs) / n:6.2f} {k if k is not None else float('nan'):6.2f} "
              f"{sum(h for h, _ in pairs) / n:9.2f} {sum(j for _, j in pairs) / n:9.2f} "
              f"{(sum(positives) / len(positives)) if positives else float('nan'):22.2f} "
              f"{(1 - sum(negatives) / len(negatives)) if negatives else float('nan'):20.2f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    run_parser = commands.add_parser("run")
    run_parser.add_argument("--key", action="append", help="Private key of a review package")
    run_parser.add_argument("--images", action="append", help="Folder with <prompt_id>/seed_<n>.png images")
    run_parser.add_argument("--device", default="mps")
    export_parser = commands.add_parser("export")
    export_parser.add_argument("key")
    export_parser.add_argument("output")
    export_parser.add_argument("--package", help="Package name; defaults to the key's file name")
    validate_parser = commands.add_parser("validate")
    validate_parser.add_argument("review", help="Human review JSON of the package")
    validate_parser.add_argument("key", help="Private key of the package")
    args = parser.parse_args()
    {"run": run, "export": export, "validate": validate}[args.command](args)


if __name__ == "__main__":
    main()
