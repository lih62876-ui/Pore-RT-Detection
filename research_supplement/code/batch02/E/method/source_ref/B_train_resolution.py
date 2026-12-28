"""Run the original N15 D-FINE-N pipeline at 256 or 384 pixels."""

import argparse
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
SCALES = {256: 2, 384: 3}


def configure_trainer(size):
    sys.path.insert(0, str(ROOT / "engine"))
    import train_ablation as trainer

    # The same two values govern image scale, labels, and inverse box mapping.
    # The trainer also uses SIZE for the encoder's and decoder's evaluation grids.
    trainer.SIZE = size
    trainer.SCALE = SCALES[size]
    return trainer


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--size", type=int, choices=SCALES, required=True)
    args, original = parser.parse_known_args()
    if any(flag.split("=", 1)[0] in {"--stride8", "--sqrt-quality"} for flag in original):
        parser.error("This comparison fixes the original model and loss")
    if args.size != 256 and any(flag.split("=", 1)[0] in {"--reuse-model", "--reuse-summary"}
                                for flag in original):
        parser.error("Archived weights are valid only at the original resolution")
    sys.argv[1:] = original
    configure_trainer(args.size).main()


if __name__ == "__main__":
    main()
