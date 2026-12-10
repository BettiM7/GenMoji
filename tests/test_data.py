"""Exercise actual SVG rendering, split isolation, and ImageFolder ingestion."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from PIL import Image

from genmoji.data import build_captions, clean_caption, curate_rows, family_key, prepare_dataset, prepare_svg


class DatasetTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.source = self.root / "source"
        (self.source / "data").mkdir(parents=True)
        (self.source / "color/svg").mkdir(parents=True)
        (self.source / "LICENSE.txt").write_text("Test fixture, not OpenMoji artwork")
        self.rows = [{"hexcode": f"{code:X}", "annotation": f"test shape {code}",
                      "openmoji_author": "Fixture author"} for code in range(0x1F600, 0x1F640)]
        self.rows.append({"hexcode": "1F600-1F3FB", "annotation": "variant",
                          "skintone_base_hexcode": "1F600"})
        self.write_metadata()
        for row in self.rows:
            (self.source / "color/svg" / f"{row['hexcode']}.svg").write_text(
                '<svg xmlns="http://www.w3.org/2000/svg" width="72" height="72">'
                '<rect x="18" y="18" width="36" height="36" fill="red"/></svg>')

    def write_metadata(self):
        (self.source / "data/openmoji.json").write_text(json.dumps(self.rows))

    def test_conversion_and_both_trainers_imagefolder_contract(self):
        output = self.root / "prepared"
        manifest = prepare_dataset(self.source, output, resolution=32)
        self.assertEqual(sum(manifest["counts"].values()), len(self.rows))
        self.assertGreater(manifest["counts"]["train"], 0)
        self.assertGreater(manifest["counts"]["validation"], 0)
        self.assertEqual(manifest["counts"]["test"], 0)
        self.assertFalse((output / "imagefolder/test").exists())
        records = json.loads((output / "provenance/records.json").read_text())
        by_code = {row["hexcode"]: row for row in records}
        self.assertEqual(by_code["1F600"]["split"], by_code["1F600-1F3FB"]["split"])
        with Image.open(output / "imagefolder" / records[0]["file_name"]) as image:
            self.assertEqual(image.mode, "RGB")
            self.assertEqual(image.size, (32, 32))
            self.assertEqual(image.getpixel((0, 0)), (255, 255, 255))
            self.assertEqual(image.getpixel((16, 16)), (255, 0, 0))
        # This executes the exact local-imagefolder loader used by both trainers,
        # and independently checks provenance against every decoded example.
        check_script = Path(__file__).resolve().parents[1] / "scripts/check_dataset.py"
        result = subprocess.run([sys.executable, str(check_script), str(output)],
                                text=True, capture_output=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("Verified 65 examples", result.stdout)
        from datasets import load_dataset
        splits = load_dataset("imagefolder", data_dir=str(output / "imagefolder"))
        self.assertEqual(set(splits), {"train", "validation"})
        self.assertEqual(len(splits["train"]), manifest["counts"]["train"])

    def test_sdxl_renders_svg_directly_at_1024(self):
        output = self.root / "sdxl"
        manifest = prepare_dataset(self.source, output, resolution=1024, limit=1,
                                   validation_fraction=0, test_fraction=0)
        self.assertEqual(manifest["resolution"], 1024)
        image_path = next((output / "imagefolder/train").glob("*.png"))
        with Image.open(image_path) as image:
            self.assertEqual(image.size, (1024, 1024))
            self.assertEqual(image.mode, "RGB")
            self.assertEqual(image.getpixel((0, 0)), (255, 255, 255))

    def test_repeatable_splits_independent_of_metadata_order(self):
        prepare_dataset(self.source, self.root / "first", resolution=8)
        self.rows.reverse()
        self.write_metadata()
        prepare_dataset(self.source, self.root / "second", resolution=8)
        for split in ("train", "validation"):
            first = self.root / "first/imagefolder" / split / "metadata.jsonl"
            second = self.root / "second/imagefolder" / split / "metadata.jsonl"
            self.assertEqual(first.read_bytes(), second.read_bytes())

    def test_reject_overwrite_and_missing_assets(self):
        output = self.root / "existing"
        output.mkdir()
        with self.assertRaisesRegex(ValueError, "already exists"):
            prepare_dataset(self.source, output)
        (self.source / "color/svg/1F600.svg").unlink()
        with self.assertRaisesRegex(ValueError, "Missing color SVG"):
            prepare_dataset(self.source, self.root / "missing")
        self.assertFalse((self.root / "missing").exists())

    def test_failed_render_does_not_publish_partial_dataset(self):
        (self.source / "color/svg/1F600.svg").write_text("broken SVG")
        output = self.root / "broken"
        with self.assertRaises(Exception):
            prepare_dataset(self.source, output, resolution=8)
        self.assertFalse(output.exists())
        self.assertFalse(list(self.root.glob(".openmoji-*")))

    def test_invalid_fractions_and_family_normalization(self):
        with self.assertRaisesRegex(ValueError, "fractions"):
            prepare_dataset(self.source, self.root / "invalid", validation_fraction=0.8, test_fraction=0.3)
        self.assertEqual(family_key({"hexcode": "270D-1F3FD-FE0F"}), "270D")

    def test_dangling_marker_renders_and_records_adjustment(self):
        path = self.source / "color/svg/1F600.svg"
        original = (
            '<svg xmlns="http://www.w3.org/2000/svg" width="72" height="72">'
            '<path d="M 10 36 L 62 36" stroke="red" stroke-width="4" '
            'marker-end="url(#Dot)"/></svg>'
        )
        path.write_text(original)
        output = self.root / "markers"
        manifest = prepare_dataset(self.source, output, resolution=72)
        self.assertEqual(manifest["adjusted_svg_count"], 1)
        records = json.loads((output / "provenance/records.json").read_text())
        row = next(row for row in records if row["hexcode"] == "1F600")
        self.assertEqual(row["svg_adjustments"], [{"attribute": "marker-end", "value": "url(#Dot)"}])
        with Image.open(output / "imagefolder" / row["file_name"]) as image:
            self.assertEqual(image.getpixel((36, 36)), (255, 0, 0))
        self.assertEqual(path.read_text(), original)

    def test_curation_dedupes_skin_tones_filters_glyphs_and_caps_people(self):
        rows = [
            {"hexcode": "1F44D", "group": "people-body", "subgroups": "hand-fingers-closed"},
            {"hexcode": "1F44D-1F3FB", "skintone": 1, "skintone_base_hexcode": "1F44D", "group": "people-body"},
            {"hexcode": "1F1E6-1F1E8", "group": "flags", "subgroups": "country-flag"},
            {"hexcode": "1F1E6", "group": "extras-unicode", "subgroups": "regional-indicator"},
            {"hexcode": "1F550", "group": "travel-places", "subgroups": "time"},
            # A toned family without a toneless base keeps exactly one variant.
            {"hexcode": "1FAAA-1F3FB", "skintone": 1, "skintone_base_hexcode": "1FAAA", "group": "animals-nature"},
            {"hexcode": "1FAAA-1F3FC", "skintone": 2, "skintone_base_hexcode": "1FAAA", "group": "animals-nature"},
            {"hexcode": "1F436", "group": "animals-nature", "subgroups": "animal-mammal"},
        ]
        kept, excluded = curate_rows(rows, seed=42, people_fraction=0.5)
        self.assertEqual([row["hexcode"] for row in kept], ["1F44D", "1FAAA-1F3FB", "1F436"])
        self.assertEqual(excluded["1F44D-1F3FB"], "skin-tone variant")
        self.assertEqual(excluded["1FAAA-1F3FC"], "skin-tone variant")
        self.assertEqual(excluded["1F1E6-1F1E8"], "group:flags")
        self.assertEqual(excluded["1F550"], "subgroup:time")
        kept, excluded = curate_rows(rows, seed=42, people_fraction=0.25)
        self.assertNotIn("1F44D", [row["hexcode"] for row in kept])
        self.assertEqual(excluded["1F44D"], "people cap")

    def test_caption_lists_weight_phrasings_and_dropout(self):
        self.assertEqual(build_captions("robot"), "OpenMoji style emoji of robot, on a white background.")
        captions = build_captions("robot", "a gray robot with a sad face", dropout=0.1)
        self.assertEqual(len(captions), 20)
        self.assertEqual(captions.count(""), 2)
        self.assertEqual(captions.count("OpenMoji style emoji of a gray robot with a sad face, on a white background."), 8)
        self.assertTrue(any(c.startswith("A gray robot") and c.endswith("white background") for c in captions))
        self.assertEqual(build_captions("robot", None, 0.1).count(""), 2)

    def test_clean_caption_strips_background_outline_and_symbolism(self):
        self.assertEqual(clean_caption("sheaf of rice, a sheaf with six yellow grains on a black stalk against a white background."),
                         "sheaf of rice, a sheaf with six yellow grains on a black stalk")
        self.assertEqual(clean_caption("fried shrimp, a curled orange shrimp, outlined in black, against a white background"),
                         "fried shrimp, a curled orange shrimp")
        self.assertEqual(clean_caption("reminder ribbon, a red ribbon with a small triangle, forming a reminder symbol"),
                         "reminder ribbon, a red ribbon with a small triangle")
        self.assertEqual(clean_caption("UFO, a gray saucer"), "UFO, a gray saucer")

    def test_curated_vlm_dataset_records_captions_and_rgba(self):
        captions = self.root / "captions.jsonl"
        captions.write_text("".join(json.dumps({"hexcode": row["hexcode"], "caption": f"A red square {i}.",
                                                "model": "fixture-vlm"}) + "\n"
                                    for i, row in enumerate(self.rows)))
        output = self.root / "vlm"
        manifest = prepare_dataset(self.source, output, resolution=16, curate=True, people_fraction=1.0,
                                   captions=captions, caption_dropout=0.1, save_rgba=True)
        self.assertEqual(manifest["curation"]["excluded_by_reason"], {"skin-tone variant": 1})
        self.assertEqual(manifest["caption_models"], ["fixture-vlm"])
        self.assertTrue((output / "provenance/excluded.json").is_file())
        row = json.loads((output / "imagefolder/train/metadata.jsonl").read_text().splitlines()[0])
        self.assertIsInstance(row["text"], list)
        self.assertIn("OpenMoji style emoji of a red square", row["text"][0])
        self.assertTrue(next((output / "rgba/train").glob("*.png")).is_file())
        check_script = Path(__file__).resolve().parents[1] / "scripts/check_dataset.py"
        result = subprocess.run([sys.executable, str(check_script), str(output)], text=True, capture_output=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_missing_vlm_caption_is_rejected(self):
        captions = self.root / "partial.jsonl"
        captions.write_text(json.dumps({"hexcode": "1F600", "caption": "a red square"}) + "\n")
        with self.assertRaisesRegex(ValueError, "no caption"):
            prepare_dataset(self.source, self.root / "partial", resolution=8, curate=True, captions=captions)

    def test_defined_markers_are_preserved(self):
        svg = (
            b'<svg xmlns="http://www.w3.org/2000/svg" width="72" height="72">'
            b'<defs><marker id="Dot"><circle r="1"/></marker></defs>'
            b'<path d="M 10 36 L 62 36" marker-end="url(#Dot)"/></svg>'
        )
        self.assertEqual(prepare_svg(svg), (svg, []))


if __name__ == "__main__":
    unittest.main()
