"""Compatibility entry point for the full model (Variant C).

The historical filename is retained only for compatibility. Skip connections
and residual fusion have been removed. Prefer: python train.py --variant C ...
"""

import sys

from train import main


if __name__ == "__main__":
    if "--variant" not in sys.argv:
        sys.argv.extend(["--variant", "C"])
    main()
