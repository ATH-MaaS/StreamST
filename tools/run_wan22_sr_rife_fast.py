#!/usr/bin/env python3
"""Legacy launcher for commands that supply the model and reference options."""

from pathlib import Path
import sys


def main():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from stream_stvsr.__main__ import main as run

    run(runtime_only=True)


if __name__ == "__main__":
    main()
