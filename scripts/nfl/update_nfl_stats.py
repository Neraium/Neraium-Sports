import subprocess
import sys

STEPS = [
    "scripts/nfl/pull_nfl_teams.py",
    "scripts/nfl/run_nfl_drift.py",
    "scripts/nfl/nfl_signal_board.py",
]


def main() -> None:
    for script in STEPS:
        print(f"\n[RUN] {script}")
        subprocess.run([sys.executable, script], check=True)

    print("\nNFL update complete.")


if __name__ == "__main__":
    main()
