#!/usr/bin/env python3
"""
scripts/train.py
================
Command-line interface for training the face recognition model.

Usage::

    python scripts/train.py [--dataset PATH] [--output PATH] [--model hog|cnn]

The script encodes all face images found under the dataset directory and
writes a ``encodings.pkl`` file used by the live recognition pipeline.

Dataset layout::

    dataset/
        Alice Smith/
            photo1.jpg
            photo2.png
        Bob Jones/
            portrait.jpeg

Each sub-directory name is used as the person's display name.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Ensure project root is on sys.path when called as a script
_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.core.face_trainer import DATASET_DIR, ENCODINGS_PATH, FaceTrainer, TrainingError
from src.core.logger import get_logger, setup_logging


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train the AI Attendance face recognition model.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DATASET_DIR,
        help=f"Root of the labelled image dataset (default: {DATASET_DIR})",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ENCODINGS_PATH,
        help=f"Destination for encodings.pkl (default: {ENCODINGS_PATH})",
    )
    parser.add_argument(
        "--model",
        choices=["hog", "cnn"],
        default="hog",
        help="Face detection model: 'hog' (CPU, default) or 'cnn' (GPU-accelerated)",
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Enable DEBUG-level console output",
    )
    return parser.parse_args()


def progress_callback(current: int, total: int, name: str) -> None:
    bar_len = 40
    filled = int(bar_len * current / total)
    bar = "█" * filled + "░" * (bar_len - filled)
    print(f"\r[{bar}] {current}/{total} — {name:<30}", end="", flush=True)


def main() -> int:
    args = parse_args()

    import logging
    setup_logging(
        console_level=logging.DEBUG if args.verbose else logging.INFO
    )
    log = get_logger(__name__)

    log.info("=" * 60)
    log.info("AI Attendance System — Face Recognition Training")
    log.info("=" * 60)
    log.info("Dataset:  %s", args.dataset)
    log.info("Output:   %s", args.output)
    log.info("Model:    %s", args.model)

    trainer = FaceTrainer(
        dataset_dir=args.dataset,
        encodings_path=args.output,
        detection_model=args.model,
        progress_callback=progress_callback,
    )

    try:
        data = trainer.train()
    except TrainingError as exc:
        print()  # newline after progress bar
        log.error("Training failed: %s", exc)
        return 1

    print()  # newline after progress bar
    n_enc  = len(data.get("encodings", []))
    n_ppl  = len(set(data.get("names", [])))
    ts     = data.get("trained_at", "N/A")

    log.info("-" * 60)
    log.info("Training complete!")
    log.info("  Encodings : %d", n_enc)
    log.info("  People    : %d", n_ppl)
    log.info("  Saved to  : %s", args.output)
    log.info("  Timestamp : %s", ts)
    log.info("")
    log.info("Start the application and recognition will load automatically.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
