"""Module entry point for `python -m video_search`."""

import sys

from video_search.cli import main

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
