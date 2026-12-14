#!/usr/bin/env python3
"""Convenience entry point for running HiRS-Agent from a source checkout.

Examples:
    python main.py validate
    python main.py run --data-root /path/to/data --question "List raster files."
"""

from pathlib import Path
import sys


REPOSITORY_ROOT = Path(__file__).resolve().parent
SOURCE_ROOT = REPOSITORY_ROOT / "src"

if str(SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(SOURCE_ROOT))

from hirs_agent.cli import main


if __name__ == "__main__":
    raise SystemExit(main())
