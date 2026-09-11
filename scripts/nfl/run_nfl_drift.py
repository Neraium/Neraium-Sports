"""Compatibility wrapper for the point-in-time NFL analyze command."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from neraium_sports.nfl.cli import main

if __name__ == "__main__":
    main(["analyze", *sys.argv[1:]])
