"""CLI entry point for the subtitle generator."""

import argparse
import sys
from pathlib import Path

current_dir = Path(__file__).parent.resolve()
sys.path.insert(0, str(current_dir))
sys.path.insert(1, str(current_dir.parent.resolve()))

import config
from app_pipeline import ProcessingOptions, collect_tasks, run_batch


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Automated Subtitle Generator")
    models = parser.add_mutually_exclusive_group()
    models.add_argument("--model", help="Whisper model name or local directory")
    models.add_argument("--turbo", action=argparse.BooleanOptionalAction,
                        help="Use large-v3-turbo, or large-v3 with --no-turbo")
    parser.add_argument("--batch-size", type=int, help="1 disables batching (Turbo default 4, otherwise 1)")
    parser.add_argument("--recheck", action=argparse.BooleanOptionalAction,
                        help="Review low confidence dialogue (default on for non-Turbo movie mode)")
    parser.add_argument(
        "--mode",
        type=str,
        default=config.DEFAULT_MODE,
        choices=["movie", "music"],
        help="Processing mode",
    )
    parser.add_argument(
        "--skip-translate",
        action="store_true",
        default=config.SKIP_TRANSLATION,
        help="Skip translation",
    )
    parser.add_argument(
        "--translate-only",
        action="store_true",
        help="Translate existing segments JSON without transcription",
    )
    parser.add_argument(
        "--rescue",
        action=argparse.BooleanOptionalAction,
        default=config.ENABLE_GAP_RESCUE,
        help="Enable high-recall gap rescue analysis",
    )
    parser.add_argument(
        "target",
        type=str,
        nargs="?",
        help="Specific video, JSON, or directory to process (default: configured folder)",
    )
    return parser


def parse_options(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    model = args.model or config.MODEL_NAME
    if args.turbo is not None:
        model = "large-v3-turbo" if args.turbo else "large-v3"
    turbo = model in ("turbo", "large-v3-turbo")
    if args.batch_size is not None and args.batch_size < 1:
        parser.error("--batch-size must be positive")
    dialogue = args.mode == "movie"
    return args.target, ProcessingOptions(
        model_name=model,
        batch_size=args.batch_size or (4 if turbo and dialogue and config.USE_VAD_FILTER else 1),
        recheck=args.recheck if args.recheck is not None else dialogue and not turbo,
        mode=args.mode,
        skip_translate=args.skip_translate,
        translate_only=args.translate_only,
        enable_rescue=args.rescue,
    )


def main() -> None:
    target, options = parse_options()
    tasks = collect_tasks(target, options.translate_only)
    if not tasks:
        if options.translate_only:
            print(f"[INFO] No segment JSON files found in '{config.OUTPUT_DIR}'.")
        else:
            target_dir = target or config.INPUT_DIR
            print(f"[INFO] No video files found in '{target_dir}'.")
        return
    run_batch(tasks, options)


if __name__ == "__main__":
    main()
