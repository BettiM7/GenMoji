"""OpenMoji SVGs -> shared RGB PNG + caption ImageFolder for SD 1.5, SDXL and Sana."""

import hashlib
import io
import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from xml.etree.ElementTree import tostring

DEFAULT_VALIDATION_FRACTION = 0.1
DEFAULT_TEST_FRACTION = 0.0

# --- Curation -------------------------------------------------------------
# The full OpenMoji release is dominated by near-duplicates and glyph-like
# entries: 2,030 of 4,495 images are skin-tone variants, and flags, letters,
# keycaps, clock faces, logos and UI glyphs add ~700 more. They teach the LoRA
# "OpenMoji person/flag" rather than "OpenMoji style", and their captions carry
# no visual description. Curation keeps one image per skin-tone family and
# drops these categories. Groups/subgroups are OpenMoji metadata names.
EXCLUDED_GROUPS = ("flags", "component")
EXCLUDED_SUBGROUPS = (
    "flags", "subdivision-flag", "regional-indicator",   # flags and flag letters
    "symbol-other", "keycap", "alphanum", "punctuation", "math", "currency",
    "arrow", "av-symbol", "geometric",                    # text-like glyphs
    "time",                                               # clock faces ("five-thirty")
    "ui-element", "brand",                                # UI icons and logos
)
DEFAULT_PEOPLE_FRACTION = 0.25

# --- Captions -------------------------------------------------------------
CAPTION_TEMPLATE = "OpenMoji style emoji of {annotation}, on a white background."
# Same phrase the Text-to-Emoji v1 benchmark appends to every prompt, so the
# adapter also responds to the evaluation phrasing.
STYLE_SUFFIX = "flat vector emoji style, simple shapes, clean outlines, white background"
DEFAULT_CAPTION_DROPOUT = 0.1
CAPTION_SLOTS = 20  # caption lists use 20 entries, so weights are multiples of 5%


def prepare_svg(svg: bytes) -> tuple[bytes, list[dict]]:
    """Remove dangling local marker attributes that crash CairoSVG.

    OpenMoji 17.0.0 includes a flag with marker-end="url(#Dot)" but no
    corresponding marker definition. Undefined references cannot draw a marker;
    discard only those references and retain every defined marker and path.
    """
    from defusedxml.ElementTree import fromstring

    tree = fromstring(svg)
    marker_ids = {element.get("id") for element in tree.iter()
                  if element.tag == "{http://www.w3.org/2000/svg}marker"}
    adjustments = []
    for element in tree.iter():
        for attribute in ("marker", "marker-start", "marker-mid", "marker-end"):
            value = element.get(attribute, "")
            reference = re.fullmatch(r"url\(\s*['\"]?#([^\s'\")]+)['\"]?\s*\)", value)
            if reference and reference[1] not in marker_ids:
                adjustments.append({"attribute": attribute, "value": value})
                del element.attrib[attribute]
    return (tostring(tree) if adjustments else svg), adjustments


def family_key(row: dict) -> str:
    """Keep skin-tone variants and their base in the same split."""
    code = row.get("skintone_base_hexcode") or row["hexcode"]
    return "-".join(part for part in code.upper().split("-")
                    if part not in {"FE0F", "1F3FB", "1F3FC", "1F3FD", "1F3FE", "1F3FF"})


def curation_reason(row: dict, present: set[str], kept_orphans: set[str],
                    exclude_groups=EXCLUDED_GROUPS, exclude_subgroups=EXCLUDED_SUBGROUPS) -> str | None:
    """Return why a metadata row is excluded from the curated set, or None to keep it.

    Skin-tone variants are dropped when their toneless base exists. If a family
    has no toneless entry, its first variant (by hexcode) is kept instead.
    """
    base = row.get("skintone_base_hexcode")
    if row.get("skintone") not in (None, "", 0) or (base and base != row["hexcode"]):
        family = family_key(row)
        if base and base in present:
            return "skin-tone variant"
        if family in kept_orphans:
            return "skin-tone variant"
        kept_orphans.add(family)
    if row.get("group") in exclude_groups:
        return f"group:{row['group']}"
    if row.get("subgroups") in exclude_subgroups:
        return f"subgroup:{row['subgroups']}"
    return None


def curate_rows(rows: list[dict], seed: int, people_fraction: float = DEFAULT_PEOPLE_FRACTION):
    """Deduplicate and filter sorted metadata rows; return (kept, {hexcode: reason})."""
    if not 0 < people_fraction <= 1:
        raise ValueError("people fraction must be in (0, 1]")
    present = {row["hexcode"] for row in rows}
    kept_orphans: set[str] = set()
    kept, excluded = [], {}
    for row in rows:
        reason = curation_reason(row, present, kept_orphans)
        if reason:
            excluded[row["hexcode"]] = reason
        else:
            kept.append(row)
    people = [row for row in kept if row.get("group") == "people-body"]
    others = len(kept) - len(people)
    limit = len(people) if people_fraction >= 1 else int(people_fraction * others / (1 - people_fraction))
    if len(people) > limit:
        # Deterministic subsample, independent of metadata order.
        ranked = sorted(people, key=lambda row: hashlib.sha256(f"{seed}:people:{row['hexcode']}".encode()).digest())
        dropped = {row["hexcode"] for row in ranked[limit:]}
        kept = [row for row in kept if row["hexcode"] not in dropped]
        excluded.update(dict.fromkeys(dropped, "people cap"))
    return kept, excluded


def load_captions(path: Path) -> tuple[dict[str, str], list[str]]:
    """Read VLM captions: one JSON object per line with "hexcode" and "caption"."""
    captions, models = {}, set()
    for number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        code, caption = row.get("hexcode"), row.get("caption")
        if not isinstance(code, str) or not isinstance(caption, str) or not caption.strip():
            raise ValueError(f"Invalid caption line {number} in {path}")
        captions[code] = clean_caption(caption)
        if row.get("model"):
            models.add(row["model"])
    if not captions:
        raise ValueError(f"No captions in {path}")
    return captions, sorted(models)


# Phrases the VLM sometimes adds despite its prompt. The background and outline are the
# same in every image (the caption templates already say "on a white background"), and
# "resembling ..." / "forming ..." tails restate the name instead of describing pixels.
CAPTION_NOISE = (
    r",?\s*(?:set )?(?:against|on) (?:a|the) (?:plain |solid )?white background",
    r",?\s*(?:with|and) (?:a |thick |thin )?black outlines?",
    r",?\s*outlined in black",
    r",?\s*no face or expression",
    r",?\s*(?:resembling|forming|representing|symbolizing) [^,]*$",
    r"^a black and white drawing of ",
)


def clean_caption(caption: str) -> str:
    """Normalize a model caption into a lowercase-initial noun phrase without a final period."""
    caption = " ".join(caption.strip().strip('"').split()).rstrip(".").strip()
    for pattern in CAPTION_NOISE:
        caption = re.sub(pattern, "", caption, flags=re.IGNORECASE).strip(" ,")
    if len(caption) > 1 and caption[0].isupper() and caption[1].isupper():  # keep acronyms ("UFO")
        return caption
    return caption[:1].lower() + caption[1:]


def build_captions(annotation: str, description: str | None = None,
                   dropout: float = 0.0) -> str | list[str]:
    """Return the trainer caption for one image.

    Without a description and dropout this is the legacy single template string.
    Otherwise it is a list; the Diffusers LoRA trainers pick one entry with
    random.choice() each time the image is drawn, so repeated entries act as
    weights. With a VLM description: 40% trigger phrasing, 40% benchmark style
    phrasing, 10% short Unicode-name phrasing, `dropout` empty (for CFG).
    """
    short = CAPTION_TEMPLATE.format(annotation=annotation.strip())
    drop = round(dropout * CAPTION_SLOTS)
    if not 0 <= drop < CAPTION_SLOTS:
        raise ValueError("caption dropout must be in [0, 1)")
    if description is None:
        return short if drop == 0 else [short] * (CAPTION_SLOTS - drop) + [""] * drop
    trigger = CAPTION_TEMPLATE.format(annotation=description)
    styled = f"{description[:1].upper()}{description[1:]}, {STYLE_SUFFIX}"
    short_n = min(2, CAPTION_SLOTS - drop)
    rest = CAPTION_SLOTS - drop - short_n
    return [trigger] * (rest - rest // 2) + [styled] * (rest // 2) + [short] * short_n + [""] * drop


def split_for(key: str, seed: int, validation: float, test: float) -> str:
    # Stable across machines, input ordering, and subset selection.
    value = int.from_bytes(hashlib.sha256(f"{seed}:{key}".encode()).digest()[:8], "big") / 2**64
    if value < test:
        return "test"
    if value < test + validation:
        return "validation"
    return "train"


def write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def prepare_dataset(
    source: Path, output: Path, resolution: int = 512, seed: int = 42,
    validation_fraction: float = DEFAULT_VALIDATION_FRACTION, test_fraction: float = DEFAULT_TEST_FRACTION,
    limit: int | None = None, curate: bool = False,
    people_fraction: float = DEFAULT_PEOPLE_FRACTION, captions: Path | None = None,
    caption_dropout: float = 0.0, save_rgba: bool = False,
) -> dict:
    """Build in a temporary directory; publish only when every SVG succeeds.

    Existing output directories are deliberately refused to avoid stale images
    and accidental mixing of training and held-out examples on reruns.
    """
    import cairosvg
    from PIL import Image

    source, output = Path(source).resolve(), Path(output).resolve()
    if resolution < 1 or (limit is not None and limit < 1):
        raise ValueError("Resolution and limit must be positive")
    if not (0 <= validation_fraction < 1 and 0 <= test_fraction < 1
            and validation_fraction + test_fraction < 1):
        raise ValueError("Split fractions must be nonnegative and sum to less than one")
    if output.exists():
        raise ValueError(f"Output already exists: {output}; choose a new output path")
    metadata_path = source / "data/openmoji.json"
    metadata_bytes = metadata_path.read_bytes()
    rows = json.loads(metadata_bytes)
    if not isinstance(rows, list) or not rows:
        raise ValueError("Expected a nonempty OpenMoji metadata list")
    # Sort before selecting a smoke-test subset, independently of upstream order.
    rows = sorted(rows, key=lambda row: row["hexcode"])
    seen = set()
    for row in rows:
        code = row["hexcode"]
        if not re.fullmatch(r"[0-9A-F]+(?:-[0-9A-F]+)*", code) or code in seen:
            raise ValueError(f"Invalid or duplicate hexcode: {code}")
        seen.add(code)
        if not isinstance(row.get("annotation"), str) or not row["annotation"].strip():
            raise ValueError(f"Missing caption: {code}")
    excluded = {}
    if curate:
        rows, excluded = curate_rows(rows, seed, people_fraction)
    if limit is not None:
        rows = rows[:limit]
    descriptions, caption_models, captions_sha256 = {}, [], None
    if captions is not None:
        captions = Path(captions).resolve()
        descriptions, caption_models = load_captions(captions)
        captions_sha256 = hashlib.sha256(captions.read_bytes()).hexdigest()
        missing = [row["hexcode"] for row in rows if row["hexcode"] not in descriptions]
        if missing:
            raise ValueError(f"{len(missing)} selected images have no caption in {captions} "
                             f"(first: {', '.join(missing[:5])}); caption the same curated selection")
    build_captions("check", None, caption_dropout)  # validate the dropout value early
    for row in rows:
        if not (source / "color/svg" / f"{row['hexcode']}.svg").is_file():
            raise ValueError(f"Missing color SVG: {row['hexcode']}")
    license_path = source / "LICENSE.txt"
    if not license_path.is_file():
        raise ValueError("Source must include OpenMoji LICENSE.txt")
    revision = None
    if (source / ".git").exists():
        revision = subprocess.check_output(
            ["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
        if subprocess.check_output(
            ["git", "-C", str(source), "status", "--porcelain"], text=True).strip():
            raise ValueError("OpenMoji checkout has local changes; use a clean source for provenance")
    counts = dict.fromkeys(("train", "validation", "test"), 0)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".openmoji-", dir=output.parent) as staging:
        root = Path(staging)
        records = []
        for split in counts:
            (root / split).mkdir()
            (root / split / "metadata.jsonl").touch()
            if save_rgba:
                (root / "rgba" / split).mkdir(parents=True)
        for row in rows:
            code = row["hexcode"]
            family = family_key(row)
            split = split_for(family, seed, validation_fraction, test_fraction)
            svg = (source / "color/svg" / f"{code}.svg").read_bytes()
            # Composite explicitly: converting transparent pixels directly to RGB
            # can create a black background. Preserve the full SVG canvas.
            try:
                render_svg, adjustments = prepare_svg(svg)
                png = cairosvg.svg2png(bytestring=render_svg, output_width=resolution, output_height=resolution)
            except Exception as error:
                raise ValueError(f"Could not render {code}.svg: {error}") from error
            with Image.open(io.BytesIO(png)) as image:
                rgba = image.convert("RGBA")
                rgb = Image.new("RGB", rgba.size, "white")
                rgb.paste(rgba, mask=rgba.getchannel("A"))
                rgb.save(root / split / f"{code}.png")
                if save_rgba:
                    # Transparent copy for background-removal or alpha experiments;
                    # kept outside imagefolder/ so trainers never see it.
                    rgba.save(root / "rgba" / split / f"{code}.png")
            caption = build_captions(row["annotation"], descriptions.get(code), caption_dropout)
            with (root / split / "metadata.jsonl").open("a", encoding="utf-8") as handle:
                handle.write(json.dumps({"file_name": f"{code}.png", "text": caption}, ensure_ascii=False) + "\n")
            records.append({
                **row, "family": family, "split": split,
                "file_name": f"{split}/{code}.png", "text": caption,
                "svg_sha256": hashlib.sha256(svg).hexdigest(),
                "svg_adjustments": adjustments,
                "vlm_caption": descriptions.get(code),
            })
            counts[split] += 1
        manifest = {
            "source": "https://github.com/hfg-gmuend/openmoji", "source_revision": revision,
            "metadata_sha256": hashlib.sha256(metadata_bytes).hexdigest(),
            "resolution": resolution, "mode": "RGB", "background": "white", "seed": seed,
            "validation_fraction": validation_fraction, "test_fraction": test_fraction,
            "limit": limit, "counts": counts, "license": "CC-BY-SA-4.0",
            "caption_template": CAPTION_TEMPLATE,
            "caption_mode": "vlm" if captions is not None else "template",
            "caption_dropout": caption_dropout,
            "captions_file": str(captions) if captions is not None else None,
            "captions_sha256": captions_sha256,
            "caption_models": caption_models,
            "style_suffix": STYLE_SUFFIX if captions is not None else None,
            "curated": curate,
            "curation": {
                "excluded_groups": list(EXCLUDED_GROUPS), "excluded_subgroups": list(EXCLUDED_SUBGROUPS),
                "people_fraction": people_fraction, "excluded_count": len(excluded),
                "excluded_by_reason": dict(sorted(
                    {reason: list(excluded.values()).count(reason) for reason in set(excluded.values())}.items())),
            } if curate else None,
            "rgba_copies": save_rgba,
            "split_method": "sha256(seed:skin-tone-family), approximate fractions",
            "adjusted_svg_count": sum(bool(record["svg_adjustments"]) for record in records),
        }
        # Keep metadata outside the ImageFolder so its JSON isn't loaded as captions.
        provenance = root / "provenance"
        provenance.mkdir()
        write_json(provenance / "manifest.json", manifest)
        write_json(provenance / "records.json", records)
        if curate:
            write_json(provenance / "excluded.json", excluded)
        shutil.copyfile(license_path, provenance / "LICENSE.txt")
        (provenance / "ATTRIBUTION.md").write_text(
            "Emoji artwork by OpenMoji (https://openmoji.org), CC BY-SA 4.0\n"
            "https://creativecommons.org/licenses/by-sa/4.0/\n\n"
            "Changes: SVG rasterization to RGB PNG, white background, captions (templated and/or "
            "model-generated descriptions), curated subset, dataset splits.\n"
            "Undefined local SVG marker references removed during rendering; details in records.json.\n"
            "Individual authors and source hashes are in records.json.\n", encoding="utf-8")
        # Do not place provenance JSON inside the dataset tree: move images into
        # a dedicated ImageFolder and leave provenance alongside it.
        dataset = root / "imagefolder"
        dataset.mkdir()
        for split, count in counts.items():
            if count:
                (root / split).rename(dataset / split)
        root.rename(output)
    return manifest
