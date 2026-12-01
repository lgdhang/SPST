"""Deprecated compatibility entry point. Use train.py --variant B for DGSA without DINO loss."""

import sys

from train import main


if __name__ == "__main__":
    if "--variant" not in sys.argv:
        sys.argv.extend(["--variant", "B"])
    main()
