# Shared OpenMoji dataset report — full collection

The main Sana dataset is now the **full OpenMoji 17.0.0 collection**. The earlier curated dataset remains an optional experimental subset, unchanged. Its original report is retained in [CURATED_DATASET_REPORT.md](CURATED_DATASET_REPORT.md).

## Exact counts

| Measure | Count |
| --- | ---: |
| Official metadata entries | 4,495 |
| Source PNGs available and valid | 4,495 |
| Excluded missing/corrupted/unusable entries | **0** |
| Training images | **4,045** |
| Validation images | **450** |
| Pilot training images | **192** |
| Previous pilot IDs preserved | **192 of 192** |

Validation is 10.011% of the collection (450/4495); 450 is the nearest integer to 10%. All whole related families stay together. No flags, symbols, skin-tone/gender/direction variants, brand illustrations, abstract icons or legitimate duplicate designs are excluded merely because of their category. All 4,495 PNG assets decoded successfully and produced nonblank training images. Missing upstream assets (HTTP 404/410), decoding failures, empty annotations or blank/unusable renderings would be recorded individually in exclusions.json. Network/time-out/server failures abort preparation rather than silently excluding an image. This build has an empty exclusion list.

## Collection and preprocessing

[Official pinned source](https://github.com/hfg-gmuend/openmoji/tree/17.0.0): color/618x618/<hexcode>.png, data/openmoji.json and LICENSE.txt from the same release. The full builder reuses local source bytes by copying them into the new full-collection directory, downloads only missing assets and never edits the curated originals. New original PNGs and the full original metadata are preserved under originals/.

Images are composited over white, aspect-preserving resized/padded to **512×512**, and saved as RGB PNG using the same Lanczos preprocessing as the curated pipeline. Source artwork is not recolored, distorted or replaced. Flags and symbols retain their original design. Every selected record contains its original source ID, source URL, author and metadata, release, original/processed SHA-256, pixel SHA-256, perceptual hash, caption, category and split-group ID. report.json records source metadata hash, preparation/helper script hashes and software versions.

Caption template remains:

```text
{official annotation}, OpenMoji emoji illustration, clean outlines, white background
```

Official annotations are used verbatim for every full-collection entry; no attributes are inferred and no metadata tags are expanded into captions. Unlike the legacy curated version, E148 uses its official annotation kehrwoche rather than that subset's reviewed broom-and-dustpan override. This changes that caption in the full-version pilot, not its image selection. The legacy pilot file remains unchanged.

## Variant/duplicate grouping and deterministic split

Seed: **42**. Each image is joined into connected components through:

1. The official skin-tone base hexcode, or the code with tone modifiers/variation selectors removed.
2. Existing normalized annotation-family logic, extended to remove explicit skin-tone qualifiers; gender, color, size and facing variants are related conservatively.
3. Exact processed-pixel SHA-256 equality.
4. Foreground-cropped perceptual similarity: 63-bit DCT hash Hamming distance ≤8 AND 32px foreground RGB mean absolute difference ≤12.

All valid source IDs are retained, including exact duplicates. The result contains **207 exact-duplicate pixel groups**, representing **247 repeated-design entries beyond one representative**, and **8,417 visual-similarity links**. These links are conservative grouping heuristics, not proof of semantic equivalence. There are **2,066 connected families**; the largest contains **144 images**.

Every family containing an existing pilot ID is forced into training (**189 anchored families**). The remaining families are ordered by SHA-256(seed:family-ID). A deterministic subset-sum selection chooses whole validation families to reach the nearest attainable 10% count without violating pilot anchors. This build reaches exactly the rounded target, **450**, with the remaining **4,045** in train. The 192 pilot entries retain their old ID order and all eight original category counts of 24. This intentionally constrains the holdout selection; it is not an unconstrained random split.

No detected base family, normalized annotation family, exact duplicate group or recorded similarity edge crosses train/validation. General semantic concepts can still appear in both sets, and undetected similarity remains possible. Do not interpret this as an unseen-concept benchmark. Grouping may overmerge related but distinct designs, which reduces independence and should be disclosed.

## Category distribution

| Category | Full | Train | Validation | Pilot |
| --- | ---: | ---: | ---: | ---: |
| activities | 85 | 71 | 14 | 24 |
| animals-nature | 160 | 145 | 15 | 24 |
| component | 9 | 8 | 1 | 0 |
| extras-openmoji | 405 | 353 | 52 | 24 |
| extras-unicode | 137 | 120 | 17 | 0 |
| flags | 270 | 244 | 26 | 0 |
| food-drink | 131 | 112 | 19 | 24 |
| objects | 266 | 227 | 39 | 24 |
| people-body | 2418 | 2222 | 196 | 24 |
| smileys-emotion | 171 | 151 | 20 | 24 |
| symbols | 224 | 202 | 22 | 0 |
| travel-places | 219 | 190 | 29 | 24 |

The full collection is dominated by people/body variants (2,418 images). The preserved pilot is deliberately balanced over its original eight illustration categories, not representative of all twelve full-collection groups: it does not test the newly retained flags/symbols/skin-tone breadth. Duplicates and variants can upweight common visual structures in full-data training. These are now explicit experimental choices rather than hidden filtering.

## Paths and manifests

Active full dataset root: **datasets/openmoji-17.0.0-full/**.

- originals/openmoji.json and originals/png/: preserved upstream metadata and PNGs.
- images/: all 4,495 processed inputs.
- manifests/all.jsonl, train.jsonl, validation.jsonl, pilot_train.jsonl: full schema compatible with the existing Sana manifest loader.
- manifests/curated_all.jsonl, curated_train.jsonl, curated_validation.jsonl: optional views of the original 1,131 selected IDs using the **new full-collection captions and split assignments**. Use these when comparing full versus curated training under the same holdout. They contain 1,131 / 992 / 139 entries respectively and do not overwrite the legacy manifests.
- visualizations/train.png, validation.png, pilot_train.png: deterministic 64-image representative contact sheets; accompanying JSONs contain the complete displayed records/captions.
- report.json, exclusions.json, near_duplicate_pairs.json, sample_pairs.json: counts, provenance, exclusions, grouping links and caption examples.
- LICENSE.txt and ATTRIBUTION.md: source license and attribution/change notice.

Legacy curated root: **datasets/openmoji-17.0.0/**. Its 1,131 images, 1,018/113 split, 192 pilot selection, metadata and manifests remain unchanged. Its historic split differs from the full split. Never train from a legacy split and then claim the new validation split was held out. Use the reindexed curated views above for a matched future subset comparison.

All image paths are relative to the chosen dataset root; no Sana-specific latent tensors are stored here. Person 1 can reuse the same images, captions and assignments via these manifests. This task does not add an ImageFolder exporter or adopt main's different caption template/split logic. Derived PNG directories are ignored by Git; code, metadata, manifests, reports and visualizations remain available to commit.

## Reproduction and validation

From the repository root on flow_matching:

```bash
sana-emoji/.venv/bin/python datasets/tools/prepare_openmoji_full.py --download
sana-emoji/.venv/bin/python datasets/tools/prepare_openmoji_full.py --validate-only
sana-emoji/.venv/bin/python datasets/tools/test_openmoji_full.py
```

Without --download, preparation uses cached originals and refuses uncached entries instead of silently shrinking the collection. The builder relies on the existing curated metadata/license and pilot manifest to preserve the established pilot. To reproduce on a fresh clone, prepare the optional curated dataset first using its original documented command; then run the full builder. No dependency changes are required (existing Pillow, NumPy and standard-library code).

Validation covers all source/image checksums, RGB dimensions, nonblank processing, caption-to-official-metadata equality, complete valid/excluded accounting, duplicate IDs, disjoint/complete split membership, family and similarity-link isolation, optional curated views and pilot containment. Three control tests cover variant/duplicate grouping, pilot anchoring, input-order independence and indivisible-family behavior. An offline rebuild is checked against prior full-manifest SHA-256 values. Contact sheets are representative visual QA, not an exhaustive manual review of 4,495 caption/image pairs.

## Training compatibility and limits

**The existing pilot trainer needs no Python code changes.** The new `sana-emoji/pilot/pilot_config_full.yaml` points at the new root, preserved 192-image pilot manifest and full validation manifest, with a separate output directory. The old pilot configuration and its fixed validation plan remain unchanged. A dry run with the new configuration validates inputs and succeeds without loading Sana or performing optimizer updates:

```bash
sana-emoji/.venv/bin/python sana-emoji/pilot/train_pilot.py   --config sana-emoji/pilot/pilot_config_full.yaml
```

The new configuration still selects **192**, not 4,045, training images. For a future full-data experiment, point train_manifest at the full train.jsonl in a separately reviewed run configuration. The trainer currently imposes a hard maximum of **200 updates**. At batch size 1 that is only about 4.9% of the full train set, so a meaningful longer full-data experiment needs a separately authorized budget/code review. Do not start that run by assuming the pilot config trains the full collection.

Frozen feature caching over 4,045 captions would require roughly **10.5 GiB disk** in fp32, plus preprocessing time; the 192-image pilot remains around 0.5 GiB. Frozen encoders are still used sequentially on MPS. No full-data cache, model loading, inference, training or sampling experiment was executed here. Multi-step pilot runtime/resume limitations from PILOT_PLAN.md still apply.

Full-collection validation prompts are selected deterministically by the existing validation script from the new manifest when passed the new config. They differ from the legacy four-prompt validation plan. The shared 30 evaluation prompts and baseline results remain unchanged. Do not resume an old pilot with new manifests: fingerprints intentionally reject that mismatch; use the new isolated output path.

## Licensing and preservation

Emojis designed by [OpenMoji](https://openmoji.org/), HfG Schwäbisch Gmünd and contributors. Graphics and derived assets retain [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) attribution. Full original license and per-item authors/source URLs are preserved. This is not a legal determination of trained-adapter licensing.

The expansion preservation manifest hashes the legacy curated dataset, shared evaluation inputs, baseline/feasibility results, existing pilot code/configuration and documentation. No main-branch files are edited; no branch switch, commit or push is performed. Validation outcomes are recorded in datasets/full_expansion_checks.json.

Local Git visibility note: existing .git/info/exclude rules ignore entire /datasets/ and /sana-emoji/ directories. Newly created full-builder scripts, manifests and configuration therefore do not appear as untracked files in ordinary git status. These local rules were left unchanged. Review them before a future authorized commit so source/metadata are included while image payloads remain excluded. No files were staged or committed here.
