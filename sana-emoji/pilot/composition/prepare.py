"""Build a matched caption-only pilot from visually checked OpenMoji assets."""
import json
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
DATASET = ROOT / "datasets/openmoji-17.0.0-full"
CAPTIONS = {
    "person running": "A yellow figure running with bent arms and legs in a long stride",
    "person getting massage": "Two hands press the temples of a yellow-faced person in a blue shirt",
    "person getting haircut": "A pair of scissors cuts brown hair beside a smiling person's head",
    "person walking": "A yellow figure walks with one leg forward and one behind",
    "person kneeling": "A yellow figure kneels in profile with its shins resting on the ground",
    "ballet dancer": "A yellow ballet dancer balances on one foot with the other leg raised and both arms spread",
    "person climbing": "A yellow figure climbs a gray rock face with one raised knee and an arm reaching upward",
    "snowboarder": "A yellow figure crouches on a snowboard angled down a slope",
    "person surfing": "A yellow surfer balances on a black board with both arms spread above a blue wave",
    "horse racing": "A yellow jockey rides a brown horse with the horse's legs extended in a gallop",
    "person swimming": "A yellow swimmer reaches one bent arm out of blue water",
    "person lifting weights": "A yellow lifter squats while holding a black barbell above the shoulders",
    "person golfing": "A yellow golfer swings a club up behind the head",
    "person rowing boat": "A yellow rower pulls an oar from inside a gray boat on blue water",
    "person biking": "A yellow rider leans forward on a bicycle with hands on the handlebars",
    "person cartwheeling": "An upside-down yellow figure balances on both hands with the legs spread overhead",
    "person juggling": "A yellow juggler holds both hands open beneath red, blue, and green balls in midair",
    "person fencing": "A yellow fencer extends a sword forward in one hand",
    "people wrestling": "Two yellow wrestlers lean toward each other and grip each other's upper bodies",
    "person playing water polo": "A yellow water polo player holds a red ball up in one hand while standing in blue water",
    "person playing handball": "A yellow handball player leaps with a red ball in one raised hand",
    "person bouncing ball": "A yellow player steps forward beside a red ball with one hand extended toward it",
    "person feeding baby": "An adult cradles a baby in one arm and holds a bottle to the baby's mouth",
    "person bowing": "A person in a blue shirt bows forward with their head lowered and hands in front",
    "person raising hand": "A smiling person in a blue shirt holds one open hand up beside their head",
    "person shrugging": "A smiling person in a blue shirt raises both hands beside their shoulders, palms up",
    "person facepalming": "A yellow hand covers a person's forehead and one eye",
    "people holding hands": "Two standing yellow people hold hands between them",
    "selfie": "A yellow hand holds a blue smartphone upright at the end of an extended purple sleeve",
    "handshake": "Two yellow hands clasp each other in a handshake",
    "writing hand": "A yellow hand grips a pencil with its point touching a horizontal line",
    "clapping hands": "Two yellow hands clap together with small motion lines above them",
}


def main():
    train_path = DATASET / "manifests/train.jsonl"
    val_path = DATASET / "manifests/validation.jsonl"
    train = [json.loads(line) for line in train_path.read_text().splitlines()]
    val = [json.loads(line) for line in val_path.read_text().splitlines()]
    rows = []
    for label, caption in CAPTIONS.items():
        matches = [row for row in train if row["annotation"] == label]
        if len(matches) != 1:
            raise RuntimeError(f"Expected one source row for {label}, got {len(matches)}")
        row = matches[0]
        style = row["caption"].removeprefix(row["description"])
        if not style.startswith(", OpenMoji emoji illustration"):
            raise RuntimeError(f"Unexpected baseline caption template: {label}")
        rows.append((row, {**row, "caption": caption + style}))
    groups = {row["split_group"] for row, _ in rows}
    if len(groups) != len(rows) or groups & {row["split_group"] for row in val}:
        raise RuntimeError("Duplicate visual family or validation overlap")
    benchmark = json.loads((ROOT / "shared/prompts.json").read_text())
    prompts = {prompt[key].casefold() for prompt in benchmark["prompts"] for key in ("content", "prompt")}
    if any(row["caption"].casefold() in prompts for pair in rows for row in pair):
        raise RuntimeError("Exact benchmark prompt overlap")

    base = yaml.safe_load((HERE.parent / "pilot_config_staged.yaml").read_text())
    base.pop("validation", None)
    base.update(max_steps=128, checkpoint_steps=[128])
    for i, arm in enumerate(("original", "descriptive")):
        manifest = HERE / f"{arm}_train.jsonl"
        manifest.write_text("".join(json.dumps(pair[i], ensure_ascii=False) + "\n" for pair in rows))
        config = {
            **base, "train_manifest": str(manifest.relative_to(ROOT)),
            "output_dir": f"sana-emoji/pilot/runs/composition_caption_{arm}_v1",
        }
        (HERE / f"{arm}.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    print(f"{len(rows)} training-only images; matched IDs/order and common style suffix")


if __name__ == "__main__":
    main()
