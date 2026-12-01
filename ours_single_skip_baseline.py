"""Deprecated compatibility entry point. Use train.py --variant A for the VGG+AdaIN baseline."""

import sys

from train import main


if __name__ == "__main__":
    if "--variant" not in sys.argv:
        sys.argv.extend(["--variant", "A"])
    main()
