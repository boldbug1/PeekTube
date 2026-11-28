"""Module entry point for `python -m yt_frames`."""

import sys

from yt_frames.cli import main

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
