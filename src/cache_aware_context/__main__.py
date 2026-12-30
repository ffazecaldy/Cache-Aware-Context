"""``python -m cache_aware_context <report|deploy|path>``."""

import sys

from .cli import main

if __name__ == "__main__":
    sys.exit(main())
