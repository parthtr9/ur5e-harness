import os
import sys

# numpy on every core can starve the links to the arms; the sums here are small
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

from .cli import main

sys.exit(main())
