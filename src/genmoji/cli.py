"""Prepare shared emoji data and run generation experiments."""

import argparse
from argparse import BooleanOptionalAction
from pathlib import Path
import subprocess

from genmoji.data import (DEFAULT_CAPTION_DROPOUT, DEFAULT_PEOPLE_FRACTION,
                          DEFAULT_TEST_FRACTION, DEFAULT_VALIDATION_FRACTION)
from genmoji.models import PROFILES, dataset_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare", help="Rasterize OpenMoji into ImageFolder")
    prepare.add_argument("--architecture", choices=PROFILES, default="sd15",
                         help="Select PNG resolution and default dataset path")
    prepare.add_argument("--source", type=Path, default=Path("data/raw/openmoji"))
    prepare.add_argument("--output", type=Path, default=None)
    prepare.add_argument("--resolution", type=int, default=None)
    prepare.add_argument("--seed", type=int, default=42)
    prepare.add_argument("--validation-fraction", type=float, default=DEFAULT_VALIDATION_FRACTION)
    prepare.add_argument("--test-fraction", type=float, default=DEFAULT_TEST_FRACTION)
    prepare.add_argument("--limit", type=int, help="Small smoke-test subset; use a separate output")
    prepare.add_argument("--curate", action=BooleanOptionalAction, default=True,
                         help="Drop skin-tone duplicates, flags, glyph-like symbols and cap people "
                              "(default); --no-curate reproduces the original full 90-10 set")
    prepare.add_argument("--people-fraction", type=float, default=DEFAULT_PEOPLE_FRACTION,
                         help="Maximum share of people-body images after curation")
    prepare.add_argument("--captions", type=Path, default=None,
                         help="VLM captions JSONL from scripts/recaption_vlm.py (hexcode, caption)")
    prepare.add_argument("--caption-dropout", type=float, default=None,
                         help=f"Share of empty captions; default {DEFAULT_CAPTION_DROPOUT} when "
                              "curating, 0 with --no-curate")
    prepare.add_argument("--rgba", dest="save_rgba", action=BooleanOptionalAction, default=True,
                         help="Also save transparent PNGs under <output>/rgba/ (not used for training)")
    diffusion = commands.add_parser("diffusion", help="Stable Diffusion experiments")
    diffusion_commands = diffusion.add_subparsers(dest="diffusion_command", required=True)
    train = diffusion_commands.add_parser("train", help="Train an SD 1.5 or SDXL LoRA adapter")
    from genmoji.train_lora import add_arguments

    add_arguments(train)
    args = parser.parse_args()
    if args.command == "prepare":
        from genmoji.data import prepare_dataset

        variant = "curated-vlm" if args.captions else "curated" if args.curate else "90-10"
        if args.captions and not args.curate:
            parser.error("--captions is meant for the curated selection; drop --no-curate")
        if args.caption_dropout is None:
            args.caption_dropout = DEFAULT_CAPTION_DROPOUT if args.curate else 0.0
        args.output = args.output or Path(dataset_path(args.architecture, variant))
        if args.resolution is None:
            args.resolution = PROFILES[args.architecture]["resolution"]
        try:
            result = prepare_dataset(**{k: v for k, v in vars(args).items()
                                        if k not in {"command", "architecture"}})
        except (ValueError, OSError) as error:
            parser.exit(1, f"Preparation failed: {error}\n")
        print(f"Prepared {sum(result['counts'].values())} images in {args.output}")
        print(f"Split counts: {result['counts']}")
    elif args.command == "diffusion" and args.diffusion_command == "train":
        from genmoji.train_lora import train

        try:
            train(args)
        except (ValueError, OSError, RuntimeError, ImportError, KeyError, subprocess.CalledProcessError) as error:
            parser.exit(1, f"Training failed: {error}\n")


if __name__ == "__main__":
    main()
