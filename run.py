"""Reproduce every result of the study: `python run.py`."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from triage.run import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main(["--all", *sys.argv[1:]]))
